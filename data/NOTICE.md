# Data notice

`data/train.csv`, `data/calib.csv`, `data/heldout.csv` and `results/tuning/*.jsonl` are derived from
BANKING77 by PolyAI (Casanueva et al. 2020, arXiv:2003.04807),
https://huggingface.co/datasets/PolyAI/banking77, licensed under CC BY 4.0
(https://creativecommons.org/licenses/by/4.0/).

Changes: the 77 intents are mapped to 10 routing queues, and the official train split is re-split into train and
calibration sets. The official test split is used unchanged as the held-out set.
