#!/usr/bin/env python3
"""NLL/perplexidade em fp32 para os mesmos documentos enviados ao ESP32."""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]

DOCS = [
    [1780, 4007, 925, 22, 2167, 17, 700, 79, 2343, 2090, 1736, 2858, 4019, 92, 1419, 44],
    [194, 4038, 542, 64, 3953, 234, 3068, 1937, 244, 92, 85, 339, 639, 518, 625, 4005],
    [697, 836, 23, 68, 2269, 748, 3504, 3777, 3434, 2456, 518, 2880, 79, 3366, 176, 2030],
]


def main() -> None:
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    from train_hier_mem import build_model, config_from_simulator

    cfg, _ = config_from_simulator(Path("config_sim.json"))
    model, _, cfg = build_model(cfg, torch.device("cpu"), Path("runs/fixed/mem/final.pt"))
    model.eval()

    with torch.no_grad():
        for d in DOCS:
            ids = torch.tensor([d])
            hidden = model(ids)
            logits = model.logits(hidden)[0]
            logp = torch.log_softmax(logits[:-1].float(), dim=-1)
            tgt = ids[0, 1:]
            nll = -logp[range(len(tgt)), tgt].mean().item()
            hits = int((logp.argmax(-1) == tgt).sum())
            print(f"[fp32] NLL={nll:.5f} ppl={math.exp(nll):.3f} top1={hits}/{len(tgt)}")


if __name__ == "__main__":
    main()
