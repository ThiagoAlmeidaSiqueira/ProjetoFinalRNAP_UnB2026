#!/usr/bin/env python3
"""Top-5 do modelo fp32 (checkpoint do run corrigido) para comparar com o ESP32."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import sentencepiece as spm
import torch

from train_hier_mem import build_model, config_from_simulator

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/fixed/mem/final.pt")
    ap.add_argument("--config", default="config_sim.json")
    ap.add_argument("--tokenizer", default="data/dclm/tokenizer/tokenizer.model")
    ap.add_argument("--text", default="The capital of France is")
    args = ap.parse_args()
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))

    cfg, _ = config_from_simulator(Path(args.config))
    model, _, cfg = build_model(cfg, torch.device("cpu"), Path(args.ckpt))
    model.eval()

    sp = spm.SentencePieceProcessor(model_file=args.tokenizer)
    ids = sp.encode(args.text, out_type=int)
    print(f"[fp32] {len(ids)} tokens: {ids}")
    with torch.no_grad():
        hidden = model(torch.tensor([ids]))
        logits = model.logits(hidden)[0, -1]
    top = torch.topk(logits, 5)
    for score, tid in zip(top.values.tolist(), top.indices.tolist()):
        print(f"       {tid:5d}  {score:8.4f}  {sp.id_to_piece(tid)!r}")


if __name__ == "__main__":
    main()
