#!/usr/bin/env python3
"""Copia o cartao de conhecimento (runs/fixed/card) para a raiz do SD.

Uso: python tools/copy_card.py --dest E:            (leitor de cartao no PC)
     python tools/copy_card.py --dest E: --verify   (confere SHA-256 depois)
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CARD = ROOT / "runs/fixed/card"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", required=True, help="raiz do cartao (ex.: E:)")
    ap.add_argument("--src", default=str(CARD))
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()

    src = Path(args.src)
    dest = Path(args.dest if args.dest.endswith(("\\", "/")) else args.dest + "\\")
    if not src.is_dir():
        sys.exit(f"origem inexistente: {src}")

    files = sorted(p for p in src.iterdir() if p.is_file())
    total = sum(p.stat().st_size for p in files)
    print(f"[copia] {len(files)} arquivos, {total / 1e6:.1f} MB -> {dest}")

    for p in files:
        target = dest / p.name
        shutil.copyfile(p, target)
        print(f"[copia] {p.name:24s} {p.stat().st_size:>10d} bytes")

    if args.verify:
        print("[copia] verificando SHA-256...")
        bad = 0
        for p in files:
            a, b = sha256(p), sha256(dest / p.name)
            ok = a == b
            bad += 0 if ok else 1
            print(f"[copia] {p.name:24s} {'ok' if ok else 'DIVERGE'}")
        print(f"[copia] resultado: {'todos conferem' if bad == 0 else f'{bad} divergencias'}")
    print("[copia] ejete o cartao com seguranca antes de remove-lo")


if __name__ == "__main__":
    main()
