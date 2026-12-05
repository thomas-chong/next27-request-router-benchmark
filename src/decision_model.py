"""The Gemma decision model: EmbeddingGemma-300m (CPU) + logistic-regression head + temperature + abstain.

decide(text) returns the typed contract: {"queue", "confidence", "abstain"}.
"""
import json
import os
import pickle

import numpy as np

from config import EMBED_MODEL, MODELS, QUEUE_NAMES

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

EMBED_PROMPT = "task: classification | query: "
BENCHMARK_ENCODER_REVISION = "57c266a740f537b4dc058e1b0cda161fd15afa75"


def load_encoder(threads=None, *, device="cpu", model=EMBED_MODEL):
    import torch
    from sentence_transformers import SentenceTransformer
    if threads:
        torch.set_num_threads(threads)
    # A fresh cache populated with the documented revision need not have refs/main.
    # Explicit filesystem paths (the rehearsal image) already bundle the pinned asset.
    options = {"revision": BENCHMARK_ENCODER_REVISION} if model == EMBED_MODEL else {}
    return SentenceTransformer(model, device=device, local_files_only=True, **options)


def embed(encoder, texts, batch_size=64):
    return encoder.encode([EMBED_PROMPT + t for t in texts], batch_size=batch_size,
                          normalize_embeddings=True, convert_to_numpy=True)


def softmax_t(logits, temperature):
    z = logits / temperature
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class DecisionModel:
    def __init__(self, head, temperature, threshold, encoder=None):
        self.head, self.temperature, self.threshold = head, temperature, threshold
        self.encoder = encoder

    def probs_from_emb(self, emb):
        return softmax_t(self.head.decision_function(emb), self.temperature)

    def decide(self, text):
        p = self.probs_from_emb(embed(self.encoder, [text]))[0]
        k = int(p.argmax())
        conf = float(p[k])
        return {"queue": QUEUE_NAMES[k], "confidence": round(conf, 4), "abstain": conf < self.threshold}

    def save(self, path=MODELS / "decision_model.pkl"):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"head": self.head, "temperature": self.temperature, "threshold": self.threshold}, f)
        (path.parent / "decision_model.json").write_text(json.dumps(
            {"embed_model": EMBED_MODEL, "temperature": self.temperature, "threshold": self.threshold,
             "queues": QUEUE_NAMES}, indent=2))

    @classmethod
    def load(cls, path=MODELS / "decision_model.pkl", threads=None, *, device="cpu", model=EMBED_MODEL):
        with open(path, "rb") as f:
            d = pickle.load(f)
        return cls(d["head"], d["temperature"], d["threshold"],
                   encoder=load_encoder(threads, device=device, model=model))
