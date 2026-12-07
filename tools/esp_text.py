#!/usr/bin/env python3
"""Envia texto para o firmware de inferencia no ESP32-S3 e mostra o top-5.

O PC tokeniza (SentencePiece do corpus), manda os IDs e decodifica a resposta.
"""
from __future__ import annotations

import argparse
import sys
import time

import serial
import sentencepiece as spm

ROOT = None


def wait_ready(ser: serial.Serial, limit: float) -> bool:
    end = time.time() + limit
    buf = ""
    while time.time() < end:
        chunk = ser.read(4096)
        if chunk:
            text = chunk.decode("utf-8", "replace")
            buf += text
            sys.stdout.write(text)
            sys.stdout.flush()
            if "READY" in buf:
                return True
    return "READY" in buf


def run_cmd(ser: serial.Serial, cmd: str, limit: float = 60.0) -> list[str]:
    ser.write((cmd + "\n").encode())
    ser.flush()
    lines: list[str] = []
    end = time.time() + limit
    while time.time() < end:
        raw = ser.readline()
        if not raw:
            continue
        line = raw.decode("utf-8", "replace").strip()
        if not line:
            continue
        print(f"  > {line}")
        lines.append(line)
        if line.startswith("END") or line.startswith("ERRO"):
            break
    return lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM13")
    ap.add_argument("--tokenizer", default="data/dclm/tokenizer/tokenizer.model")
    ap.add_argument("--text", default="The capital of France is")
    ap.add_argument("--boot-wait", type=float, default=60.0)
    ap.add_argument("--cmd", default="")
    ap.add_argument("--gen", type=int, default=0, help="gera n tokens greedy (comando P)")
    ap.add_argument("--prompt-only", action="store_true", help="so mostra o top-5 do prompt")
    args = ap.parse_args()

    sp = spm.SentencePieceProcessor(model_file=args.tokenizer)
    ids = sp.encode(args.text, out_type=int)
    print(f"[host] {len(ids)} tokens: {ids}")
    print(f"[host] pecas: {[sp.id_to_piece(i) for i in ids]}")

    ser = serial.Serial(args.port, 115200, timeout=0.3)
    ser.dtr = False
    ser.rts = False
    time.sleep(0.2)
    print("[host] aguardando READY...")
    if not wait_ready(ser, args.boot_wait):
        print("[host] firmware nao respondeu READY")
        ser.close()
        return

    if args.cmd:
        for cmd in args.cmd.split(";"):
            if cmd.strip():
                run_cmd(ser, cmd.strip())
    elif args.gen:
        lines = run_cmd(ser, "P %d %s" % (args.gen, " ".join(str(i) for i in ids)), limit=180.0)
        gen_ids = [int(l.split()[1]) for l in lines if l.startswith("GEN")]
        print(f"[host] gerado ({len(gen_ids)} tokens): {gen_ids}")
        if gen_ids:
            continuacao = sp.decode(gen_ids)
            completo = args.text + continuacao
            print(f"[host] continuacao: {continuacao!r}")
            print(f"[host] texto completo: {completo!r}")
        for line in lines:
            if line.startswith("MS"):
                _, total, per_tok = line.split()
                print(f"[host] {int(total)} ms ({float(per_tok):.0f} ms/token gerado)")
    else:
        lines = run_cmd(ser, "T " + " ".join(str(i) for i in ids))
        print("[host] top-5 no dispositivo:")
        for line in lines:
            if line.startswith("TOK"):
                _, tid, logit = line.split()
                piece = sp.id_to_piece(int(tid))
                print(f"       {int(tid):5d}  {float(logit):8.4f}  {piece!r}")
        for line in lines:
            if line.startswith("MS"):
                _, total, per_tok = line.split()
                print(f"[host] {int(total)} ms ({float(per_tok):.0f} ms/token)")
    ser.close()

if __name__ == "__main__":
    main()
