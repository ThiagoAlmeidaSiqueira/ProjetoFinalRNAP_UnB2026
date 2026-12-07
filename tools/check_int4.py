#!/usr/bin/env python3
"""Reconstroi o modelo fp32 a partir de model.bin (int4) e roda o teste-ouro.

Serve para separar erro de quantizacao de erro do firmware em C.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from train_hier_mem import ModelConfig, TinyLM

ROOT = Path(__file__).resolve().parents[1]
EXPORT = ROOT / "runs/fixed/export"


def dequant(packed: np.ndarray, scales: np.ndarray, n: int, group: int) -> torch.Tensor:
    q = np.empty(packed.size * 2, dtype=np.int16)
    q[0::2] = packed & 0x0F
    q[1::2] = (packed >> 4) & 0x0F
    q = q.astype(np.float32) - 8.0
    q = q.reshape(-1, group) * scales.astype(np.float32)[:, None]
    return torch.from_numpy(q.reshape(-1)[:n].copy())


def main() -> None:
    meta = json.loads((EXPORT / "model_index.json").read_text(encoding="utf-8"))
    blob = np.fromfile(EXPORT / "model.bin", dtype=np.uint8)
    state = {}
    for name, t in meta["index"].items():
        off, packed_n, group, n = t["offset"], t["packed_bytes"], t["group"], t["n"]
        scales_n = ((n + group - 1) // group) * 2
        packed = blob[off:off + packed_n]
        scales = blob[off + packed_n:off + packed_n + scales_n].view(np.float16)
        state[name] = dequant(packed, scales, n, group).reshape(t["shape"])

    cfg = ModelConfig(**meta["model"])
    model = TinyLM(cfg)
    state["head.weight"] = state["embed.weight"]
    model.load_state_dict(state)
    model.eval()

    golden = json.loads((EXPORT / "golden.json").read_text(encoding="utf-8"))
    ids = torch.tensor([golden["tokens"]])
    with torch.no_grad():
        hidden = model(ids)
        logits = model.logits(hidden)[0, -1, :len(golden["logits"])]
    ref = torch.tensor(golden["logits"])
    d = (logits - ref).abs()
    print(f"[int4] max|dif|={d.max():.5f} media|dif|={d.mean():.5f}")
    print(f"[int4] top-1 ref={int(ref.argmax())} int4={int(logits.argmax())}")
    print("[int4] amostra ref/int4: " + " ".join(f"{float(ref[i]):.4f}/{float(logits[i]):.4f}"
                                               for i in range(4)))


if __name__ == "__main__":
    main()
