"""Offline tests only: synthetic credentials and no transport calls."""
import json
import os
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

import decision_eval as d


def reply(tokens=420):
    probs = dict.fromkeys(d.CRITERIA, 0.01)
    probs["cash_atm"] = 0.91
    return {"answers": {"queue": {"type": "choice", "choice": "cash_atm", "probabilities": probs, "confidence": 0.95}},
            "usage": {"total_input_tokens": tokens, "total_output_tokens": 0, "total_tokens": tokens}}


class DecisionEvalTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.journal = Path(tmp.name) / "journal.jsonl"
        self.rows = [(7, d.payload("ATM issue")), (9, d.payload("ATM issue again"))]

    def events(self):
        return [json.loads(line) for line in self.journal.read_text().splitlines()]

    def test_frozen_same_split_and_no_labels_in_payload(self):
        rows = d.workload()
        self.assertEqual(len(rows), 1000)
        self.assertEqual([i for i, _ in rows[:4]], [0, 6, 7, 9])
        p = json.loads(rows[0][1])
        self.assertEqual(set(p), {"model", "input", "questions"})
        self.assertEqual(p["questions"]["queue"]["criteria"], d.CRITERIA)
        self.assertLess(Decimal(d.estimate(rows)["workload_usd_estimate"]), 2)

    def test_default_never_reads_key_or_requests(self):
        with patch("sys.argv", ["decision_eval.py"]), patch("builtins.print"), patch.object(d, "post_decision") as post, \
                patch.object(d, "load_benchmark_key") as key, patch.object(d.os.environ, "get") as env_get:
            d.main()
            post.assert_not_called()
            key.assert_not_called()
            self.assertTrue({"DECISION_BENCH_API_KEY", "DECISION_BENCH_API_KEY_FILE", "GEMINI_API_KEY"}.isdisjoint(
                c.args[0] for c in env_get.call_args_list))

    def test_dedicated_env_key_precedes_file(self):
        with patch.object(os, "environ", {"DECISION_BENCH_API_KEY": "fixture-env_key"}), \
                patch.object(d.os, "open") as open_file:
            self.assertEqual(d.load_benchmark_key(), "fixture-env_key")
            open_file.assert_not_called()

    def test_default_and_overridden_key_file(self):
        root = self.journal.parent
        default = root / ".config" / "next27" / "decision-bench.key"
        default.parent.mkdir(parents=True)
        override = root / "override.key"
        for path, key in ((default, "fixture-default"), (override, "fixture.authorization-key")):
            path.write_text(key + "\n", encoding="ascii")
            path.chmod(0o600)
        with patch.object(os, "environ", {"HOME": str(root)}):
            self.assertEqual(d.load_benchmark_key(), "fixture-default")
            with patch.dict(os.environ, {"DECISION_BENCH_API_KEY": "", "DECISION_BENCH_API_KEY_FILE": "~/override.key"}):
                self.assertEqual(d.load_benchmark_key(), "fixture.authorization-key")

    def test_unsafe_key_files_are_rejected_before_reading(self):
        root = self.journal.parent
        path = root / "key"
        path.write_text("fixture-key", encoding="ascii")
        link = root / "link"
        link.symlink_to(path)
        fifo = root / "fifo"
        os.mkfifo(fifo, 0o600)
        with patch.object(os, "environ", {"DECISION_BENCH_API_KEY_FILE": str(path)}), \
                patch.object(d.os, "fdopen") as read_file:
            for mode in (0o644, 0o400, 0o4600):
                path.chmod(mode)
                with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "mode 0600"):
                    d.load_benchmark_key()
            path.chmod(0o600)
            with patch.object(d.os, "getuid", return_value=os.getuid() + 1), self.assertRaisesRegex(ValueError, "owned"):
                d.load_benchmark_key()
            for bad_path in (link, fifo, root):
                with self.subTest(path=bad_path), patch.object(os, "environ", {"DECISION_BENCH_API_KEY_FILE": str(bad_path)}), \
                        self.assertRaises(ValueError):
                    d.load_benchmark_key()
            read_file.assert_not_called()

    def test_reads_validated_descriptor_not_replacement_path(self):
        path = self.journal.parent / "key"
        replacement = self.journal.parent / "replacement"
        for fixture, key in ((path, "fixture-original"), (replacement, "fixture-replacement")):
            fixture.write_text(key, encoding="ascii")
            fixture.chmod(0o600)
        fstat = os.fstat

        def replace_path(fd):
            info = fstat(fd)
            replacement.replace(path)
            return info

        with patch.object(os, "environ", {"DECISION_BENCH_API_KEY_FILE": str(path)}), \
                patch.object(os, "fstat", side_effect=replace_path):
            self.assertEqual(d.load_benchmark_key(), "fixture-original")

    def test_missing_key_file_never_falls_back_to_ambient_key(self):
        with patch.object(os, "environ", {"HOME": str(self.journal.parent), "GEMINI_API_KEY": "fixture-gemini"}), \
                self.assertRaisesRegex(ValueError, "cannot open the benchmark key file"):
            d.load_benchmark_key()

    def test_invalid_credentials_never_appear_in_errors(self):
        path = self.journal.parent / "key"
        path.touch(mode=0o600)
        path.chmod(0o600)
        with patch.object(os, "environ", {"DECISION_BENCH_API_KEY_FILE": str(path)}):
            for blob in (b"\n", b"fixture with spaces", b"fixture\xff"):
                path.write_bytes(blob)
                with self.subTest(blob=blob), self.assertRaisesRegex(ValueError, "benchmark key") as exc:
                    d.load_benchmark_key()
                self.assertNotIn("fixture", str(exc.exception))
            with patch.object(os, "environ", {"DECISION_BENCH_API_KEY": "fixture invalid"}), \
                    patch.object(d.os, "open") as open_file, self.assertRaisesRegex(ValueError, "invalid benchmark key") as exc:
                d.load_benchmark_key()
            self.assertNotIn("fixture", str(exc.exception))
            open_file.assert_not_called()

    def test_paid_cli_requires_exclusivity_before_accessing_spend_or_key(self):
        args = ["decision_eval.py", "--paid-run", "--cap-usd", "2", "--extra-cfp-spend-usd", "0"]
        with patch("sys.argv", args), patch("sys.stderr") as stderr, patch.object(d, "run") as run, \
                patch.object(d, "logged_cfp_spend") as spend, patch.object(d, "load_benchmark_key") as key, \
                patch.object(d, "post_decision") as post:
            with self.assertRaises(SystemExit) as exc:
                d.main()
            self.assertEqual(exc.exception.code, 2)
            self.assertIn("--ack-exclusive-cfp-spend", "".join(c.args[0] for c in stderr.write.call_args_list))
            spend.assert_not_called()
            key.assert_not_called()
            run.assert_not_called()
            post.assert_not_called()

    def test_fixture_completion_and_no_overwrite(self):
        def call(_):
            return reply()
        self.assertTrue(d.run(self.rows, self.journal, Decimal(2), Decimal(4), call, pace=0))
        events = self.events()
        self.assertEqual([e["event"] for e in events], ["start", "reserve", "result", "reserve", "result", "complete"])
        self.assertEqual(Decimal(events[-1]["priced_input_usd"]), Decimal("0.000084"))
        self.assertEqual(events[2]["confidence"], 0.91)
        with self.assertRaises(FileExistsError):
            d.run(self.rows, self.journal, Decimal(2), Decimal(4), lambda _: self.fail("must not rerun"), pace=0)

    def test_preflight_blocks_invalid_or_too_high_caps(self):
        for cap, prior in (("2.01", "4"), ("2", "19.99"), ("NaN", "4"), ("2", "Infinity")):
            with self.subTest(cap=cap, prior=prior), self.assertRaises(ValueError):
                d.run(self.rows, self.journal, Decimal(cap), Decimal(prior), lambda _: self.fail("must not call"), pace=0)
        self.assertFalse(self.journal.exists())

    def test_rolling_ceiling_refuses_second_reservation(self):
        self.assertFalse(d.run(self.rows, self.journal, Decimal("0.03"), Decimal(4), lambda _: reply(d.MAX_INPUT), pace=0))
        self.assertEqual(self.events()[-1], {"event": "stop", "reason": "budget", "completed": 1})

    def test_unknown_billing_aborts_and_sanitizes(self):
        def fail(_):
            raise TimeoutError("do not persist this")
        self.assertFalse(d.run(self.rows, self.journal, Decimal(2), Decimal(4), fail, pace=0))
        self.assertEqual(self.events()[-1], {"event": "error", "row_id": 7, "reason": "TimeoutError"})
        self.assertNotIn("do not persist this", self.journal.read_text())

    def test_invalid_choice_retains_known_usage(self):
        fixture = reply()
        fixture["answers"]["queue"]["choice"] = "transfers"
        self.assertFalse(d.run(self.rows, self.journal, Decimal(2), Decimal(4), lambda _: fixture, pace=0))
        self.assertEqual(self.events()[-1]["input_tokens"], 420)
        self.assertEqual(self.events()[-1]["reason"], "invalid_choice")

    def test_report_scores_fixture_and_rejects_incomplete_or_wrong_split(self):
        import pandas as pd
        from report import managed_metrics

        held = pd.DataFrame({"queue": {7: "cash_atm", 9: "transfers"}})
        with patch.object(d, "workload", return_value=self.rows):
            self.assertNotIn("accuracy", managed_metrics(held, self.journal))
            self.assertTrue(d.run(self.rows, self.journal, Decimal(2), Decimal(4), lambda _: reply(), pace=0))
            metrics = managed_metrics(held, self.journal)
            self.assertEqual(metrics["status"], "Measured")
            self.assertEqual(metrics["accuracy"], 0.5)
            self.assertAlmostEqual(metrics["macro_f1"], 2 / 30)
            self.assertAlmostEqual(metrics["ece"], 0.41)
            self.assertAlmostEqual(metrics["cost_per_1k_usd"], 0.042)
            events = self.events()
            self.journal.write_text("\n".join(json.dumps(e) for e in events[:-1]))
            self.assertNotIn("accuracy", managed_metrics(held, self.journal))
            events[0]["protocol_sha256"] = "mismatched"
            self.journal.write_text("\n".join(json.dumps(e) for e in events))
            self.assertNotIn("accuracy", managed_metrics(held, self.journal))

    def test_truncated_journal_tail_retains_reserve_and_known_charges(self):
        import pandas as pd
        from report import managed_metrics

        held = pd.DataFrame({"queue": {7: "cash_atm", 9: "transfers"}})
        self.assertTrue(d.run(self.rows, self.journal, Decimal(2), Decimal(4), lambda _: reply(), pace=0))
        events = self.events()
        prefix = b"".join(json.dumps(e).encode() + b"\n" for e in events[:4])
        for tail in (b'{"event": "res', b'\xff', json.dumps(events[4]).encode()):
            with self.subTest(tail=tail), patch.object(d, "workload", return_value=self.rows):
                self.journal.write_bytes(prefix + tail)
                m = managed_metrics(held, self.journal)
                self.assertNotIn("accuracy", m)
                self.assertTrue(m["requires_reconciliation"])
                self.assertEqual(m["attempted"], 2)
                self.assertEqual(Decimal(m["known_priced_input_usd"]), 420 * d.RATE)
                self.assertEqual(Decimal(m["outstanding_reserve_usd"]), d.MAX_REQUEST_USD)

    def test_completed_line_must_match_tokens_and_strict_event_order(self):
        import pandas as pd
        from report import managed_metrics

        held = pd.DataFrame({"queue": {7: "cash_atm", 9: "transfers"}})
        self.assertTrue(d.run(self.rows, self.journal, Decimal(2), Decimal(4), lambda _: reply(), pace=0))
        start, reserve, result, reserve2, result2, complete = self.events()
        for events, known, outstanding in (
            ([start, reserve, result, reserve2, result2, {**complete, "priced_input_usd": "0"}], 840, Decimal(0)),
            ([start, reserve, result, reserve2, result2, {**complete, "completed": 2.0}], 840, Decimal(0)),
            ([start, reserve, result, reserve2, result2, complete, complete], 840, Decimal(0)),
            ([start, reserve, reserve2, result, result2, complete], 0, d.MAX_REQUEST_USD),
            ([start, reserve, {**result, "input_tokens": 420.0}], 0, d.MAX_REQUEST_USD),
            ([start, reserve, {**result, "event": "error", "reason": "invalid_choice"}], 420, Decimal(0)),
        ):
            with self.subTest(events=events), patch.object(d, "workload", return_value=self.rows):
                self.journal.write_text("".join(json.dumps(e) + "\n" for e in events))
                m = managed_metrics(held, self.journal)
                self.assertNotIn("accuracy", m)
                self.assertTrue(m["requires_reconciliation"])
                self.assertEqual(Decimal(m["known_priced_input_usd"]), known * d.RATE)
                self.assertEqual(Decimal(m["outstanding_reserve_usd"]), outstanding)

    def test_historical_cache_refuses_missing_extra_duplicate_or_wrong_labels(self):
        import pandas as pd
        import report

        expected = pd.Series({7: "cash_atm", 9: "transfers"})
        a = {"row_id": 7, "true_queue": "cash_atm"}
        b = {"row_id": 9, "true_queue": "transfers"}
        root = self.journal.parent
        (root / "api").mkdir()
        cache = root / "api" / "fixture.jsonl"
        with patch.object(report, "RESULTS", root):
            cache.write_text("\n".join(map(json.dumps, [b, a])))
            self.assertEqual(report.load_api("fixture", expected).index.tolist(), [7, 9])
            for rows in ([a], [a, b, a], [a, b, {**b, "row_id": 11}],
                         [a, {**b, "row_id": 9.0}], [a, {**b, "true_queue": "cash_atm"}]):
                with self.subTest(rows=rows), self.assertRaises(ValueError):
                    cache.write_text("\n".join(map(json.dumps, rows)))
                    report.load_api("fixture", expected)

    def test_missing_or_invalid_usage_is_not_zero_cost(self):
        for fixture in ({}, reply(0), reply(d.MAX_INPUT + 1), reply(True)):
            with self.assertRaises((ValueError, KeyError)):
                d.parse_usage(fixture)


if __name__ == "__main__":
    unittest.main()
