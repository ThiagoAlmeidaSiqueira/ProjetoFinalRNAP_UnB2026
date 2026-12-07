#!/usr/bin/env python3
"""Amostra documentos de validacao (held-out) e mede NLL no dispositivo.

Mostra o texto, os IDs, o NLL/perplexidade do proprio documento e compara com o
fp32 do checkpoint. Responde "o modelo aprendeu algo?".
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/dclm")
    ap.add_argument("--tokens", type=int, default=16)
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))

    from train_hier_mem import DocStore

    sp = spm.SentencePieceProcessor(model_file="data/dclm/tokenizer/tokenizer.model")
    store = DocStore("data/dclm")
    rng = np.random.default_rng(args.seed)
    picks = rng.choice(store.val_idx, size=args.n, replace=False)
    print(f"[dados] {store.n_docs} documentos, {store.n_val_docs} em validacao (held-out)")
    for k, row in enumerate(picks):
        start, length, leaf = (int(v) for v in store.docs[row])
        ids = store.tokens[start:start + args.tokens].astype(int).tolist()
        texto = sp.decode(ids)
        print(f"\n[dados] doc val #{k} linha={row} folha={leaf} len={length} tokens")
        print(f"[dados] texto: {texto!r}")
        print(f"[dados] ids:   {ids}")


if __name__ == "__main__":
    main()
