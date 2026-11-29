#!/usr/bin/env python3
"""
A real sentence encoder, run through ONNX Runtime.

This replaces the TF-IDF/LSA representation used for RQ3 with
sentence-transformers/all-MiniLM-L6-v2 (22M parameters, 384-dim output). ONNX is
used rather than torch because it needs ~15 MB of runtime instead of a
multi-gigabyte install, and the CPU path is fast enough for 8,000 short
synopses.

The pooled output is mean-pooled over tokens (masking padding) and L2
normalised, which is what the sentence-transformers model card prescribes.

Usage:
    enc = MiniLMEncoder("models/minilm")
    Z = enc.encode(["a boy fights demons", ...])     # (n, 384), unit length
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

DEFAULT_DIR = Path(__file__).resolve().parent.parent / "models" / "minilm"


class MiniLMEncoder:
    """all-MiniLM-L6-v2 with mean pooling and L2 normalisation."""

    def __init__(self, model_dir: str | Path = DEFAULT_DIR, max_len: int = 256,
                 batch_size: int = 64, threads: int | None = None):
        model_dir = Path(model_dir)
        onnx_path = model_dir / "model.onnx"
        tok_path = model_dir / "tokenizer.json"
        if not onnx_path.exists() or not tok_path.exists():
            raise FileNotFoundError(
                f"encoder weights not found in {model_dir}; download model.onnx "
                f"and tokenizer.json from sentence-transformers/all-MiniLM-L6-v2")

        self.tok = Tokenizer.from_file(str(tok_path))
        self.tok.enable_truncation(max_length=max_len)
        self.max_len = max_len
        self.batch_size = batch_size

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if threads:
            opts.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(
            str(onnx_path), sess_options=opts,
            providers=["CPUExecutionProvider"])
        self.dim = int(self.sess.get_outputs()[0].shape[-1])

    def encode(self, texts: list[str], verbose: bool = False) -> np.ndarray:
        """Return an (n, 384) float32 array of unit-length embeddings."""
        out = np.empty((len(texts), self.dim), dtype=np.float32)
        self.tok.enable_padding(pad_id=0, pad_token="[PAD]")
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start:start + self.batch_size]
            encs = self.tok.encode_batch(batch)
            ids = np.array([e.ids for e in encs], dtype=np.int64)
            mask = np.array([e.attention_mask for e in encs], dtype=np.int64)
            feeds = {
                "input_ids": ids,
                "attention_mask": mask,
                "token_type_ids": np.zeros_like(ids),
            }
            hidden = self.sess.run(["last_hidden_state"], feeds)[0]
            # mean pooling over real tokens only
            m = mask[..., None].astype(np.float32)
            pooled = (hidden * m).sum(axis=1) / np.maximum(m.sum(axis=1), 1e-9)
            # L2 normalise so dot product == cosine similarity
            norm = np.linalg.norm(pooled, axis=1, keepdims=True)
            out[start:start + len(batch)] = pooled / np.maximum(norm, 1e-9)
            if verbose and (start // self.batch_size) % 20 == 0:
                print(f"    encoded {start + len(batch)}/{len(texts)}", flush=True)
        return out


def _selftest() -> None:
    enc = MiniLMEncoder()
    docs = [
        "a boy fights demons with a sword",
        "a young man battles monsters using a blade",
        "two students fall in love by the sea",
    ]
    Z = enc.encode(docs)
    sim = Z @ Z.T
    print("dim:", Z.shape, "| row norms:", np.round(np.linalg.norm(Z, axis=1), 4))
    print("cos(demons, battle) =", round(float(sim[0, 1]), 3), " <- paraphrase")
    print("cos(demons, romance)=", round(float(sim[0, 2]), 3), " <- unrelated")
    assert sim[0, 1] > sim[0, 2], "paraphrase should be closer"
    print("SELFTEST PASSED")


if __name__ == "__main__":
    _selftest()
