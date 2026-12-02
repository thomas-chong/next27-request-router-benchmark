# Spike (2026-11-07): EmbeddingGemma + head + calibration + abstain + Gemini fallback

Command: `python src/train.py --spike` (1,500 train / 500 calibration / 500 held-out rows, CPU only),
then `python src/api_eval.py flash_lite_zero --ids results/spike/abstained_ids.csv --out results/spike/fallback_flash_lite.jsonl`.
Raw outputs: `results/spike/train_info.json`, `results/spike/predictions_gemma.csv`, `results/spike/fallback_flash_lite.jsonl`.

## Data change before the spike
The brief named CFPB complaint narratives. CFPB removed all consumer complaint narratives from its database in
September 2026 (https://cfpb.github.io/api/ccdb/release-notes.html, "Release 24"). The live API and bulk file no
longer contain any narrative text. With the coordinator's approval the demo uses BANKING77 (PolyAI, CC BY 4.0) instead,
with 77 intents grouped into 10 routing queues (`src/config.py`).

## What worked
- EmbeddingGemma-300m loads from the local Hugging Face cache on CPU (`local_files_only=True`, `CUDA_VISIBLE_DEVICES=""`).
  Embedding throughput on gx10 CPU (all cores): about 15 short texts per second (1,500 texts in 101 s).
- Logistic-regression head, C chosen by 3-fold CV on train (C=16): held-out accuracy 0.958 on 500 rows.
- Temperature fit on the calibration split: T = 0.41. Gemini structured JSON output (enum label + confidence)
  works on all four API runs; hosted Gemma 4 26B A4B also honours the response schema.
- Fallback path: the 5 abstained held-out rows went to `gemini-3.5-flash-lite`; it got 3 of 5 right
  where the Gemma model got 2 of 5 right.

## What did not work (and the fix)
- With a 0.95 target, the threshold chosen on calibration was 0.00: the calibration split (carved from the official
  train split) scored 0.988, so nothing abstained. Target raised to 0.99 before the full run (threshold 0.61).
- Calibration is optimistic: on held-out the calibrated model is over-confident (mean confidence 0.986 vs accuracy
  0.958; ECE 0.029 calibrated vs 0.035 uncalibrated). A calibration split drawn from the training distribution
  is easier than the official test split, so the abstain rate on held-out (1.0%) is lower than intended and kept
  accuracy (0.964) misses the 0.99 target. This is a finding for the talk: calibrate on data that looks like
  production traffic.
- `gemini-3.8-flash` rejects `thinkingLevel: minimal`; it runs with `low`.

## Go / no-go
GO for the full build. Projected API spend for the full run (1,000-row subsample per API model, token counts
measured in this spike): about USD 1.5, under the USD 6 stop line. Spike spend: see `results/spend.jsonl`.
