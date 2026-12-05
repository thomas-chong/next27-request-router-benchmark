"""Fresh offline CPU training in a disposable directory; never overwrite frozen evidence."""
import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from decimal import Decimal

ROOT = Path(__file__).resolve().parents[1]
INPUTS = ("data/train.csv", "data/calib.csv", "data/heldout.csv",
          "src/config.py", "src/train.py", "src/decision_model.py",
          "requirements.txt", "deploy/model-identity.json", "deploy/encoder.sha256")
HISTORICAL = "results/predictions_gemma.csv"
OUTPUTS = ("predictions_gemma.csv", "abstained_ids.csv", "train_info.json")
FROZEN_SHA256 = {
    "data/train.csv": "98053f1aa9e66ed938a71c42f68768ef8e8c4358714670ac1ba5a6500ca9d830",
    "data/calib.csv": "d012f9f8d60df24f53e30aa936bbc3d973b6bdc3e7355b375b937ba1221e2405",
    "data/heldout.csv": "9abf0d2f9f59993986837ea95a35de60c991f83c82180eb6b9007629b811c87c",
    HISTORICAL: "7c3b4111433c7152a721960932f382afae8f2282797f37f910b8a9f8a1893e4b",
}


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as f:
        rows = {}
        for row in csv.DictReader(f):
            key = row["row_id"]
            if not key or key in rows:
                raise ValueError(f"Empty or duplicate row ID in {path}: {key}")
            rows[key] = row
    if not rows:
        raise ValueError(f"No rows in {path}")
    return rows


def check_inputs(heldout, predictions):
    if heldout.keys() != predictions.keys():
        raise ValueError("Prediction row IDs differ from heldout split")
    for key, row in heldout.items():
        pred = predictions[key]
        if (row["queue"], row["intent"]) != (pred["true_queue"], pred["intent"]):
            raise ValueError(f"Gold queue or intent mismatch for row {key}")


def compare_predictions(heldout, historical, fresh):
    check_inputs(heldout, historical)
    check_inputs(heldout, fresh)
    differences = {"pred_queue": 0, "confidence": 0, "abstain": 0}
    max_confidence_delta = Decimal(0)
    for key, old in historical.items():
        new = fresh[key]
        differences["pred_queue"] += old["pred_queue"] != new["pred_queue"]
        differences["abstain"] += old["abstain"] != new["abstain"]
        delta = abs(Decimal(old["confidence"]) - Decimal(new["confidence"]))
        differences["confidence"] += delta != 0
        max_confidence_delta = max(max_confidence_delta, delta)
    return {"rows": len(heldout), "mismatched_rows_by_field": differences,
            "max_absolute_confidence_delta": str(max_confidence_delta)}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=ROOT / "results/local-reproduction",
                    help="New output directory (must not already exist)")
    args = ap.parse_args()
    output = args.output.resolve()
    if output.exists():
        ap.error(f"Output already exists: {output}; choose a new directory")
    with tempfile.TemporaryDirectory(prefix="router-reproduction-") as tmp:
        work = Path(tmp)
        for name in (*INPUTS, HISTORICAL):
            dest = work / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, dest)
        heldout = read_rows(work / "data/heldout.csv")
        historical = read_rows(work / HISTORICAL)
        check_inputs(heldout, historical)
        hashes = {name: sha256(work / name) for name in (*INPUTS, HISTORICAL)}
        for name, expected in FROZEN_SHA256.items():
            if hashes[name] != expected:
                raise ValueError(f"Frozen input hash mismatch: {name}")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1",
                   TRANSFORMERS_OFFLINE="1")
        # Remove the copied baseline so a missing training output cannot pass as fresh.
        (work / HISTORICAL).unlink()
        subprocess.run([sys.executable, "-B", str(work / "src/train.py")],
                       cwd=work, env=env, check=True)
        fresh = read_rows(work / HISTORICAL)
        comparison = compare_predictions(heldout, historical, fresh)
        output.mkdir(parents=True, exist_ok=False)
        for name in OUTPUTS:
            shutil.copyfile(work / "results" / name, output / name)
        (output / "comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")
        manifest = {
            "input_sha256": hashes,
            "output_sha256": {name: sha256(output / name) for name in (*OUTPUTS, "comparison.json")},
            "encoder_revision": json.loads((work / "deploy/model-identity.json").read_text())["encoder_revision"],
            "python": sys.version,
            "packages": {name: importlib.metadata.version(name) for name in (
                "torch", "sentence-transformers", "transformers", "huggingface-hub",
                "tokenizers", "scikit-learn", "numpy", "scipy", "pandas")},
        }
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(comparison, indent=2))
    print(f"Fresh reproduction saved in {output}; historical files unchanged.")


if __name__ == "__main__":
    main()
