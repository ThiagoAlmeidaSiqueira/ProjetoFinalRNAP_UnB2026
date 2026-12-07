#!/usr/bin/env python3
"""Regenera as figuras do artigo a partir de um diretório de execução.

    python paper/make_figs.py --run runs/fixed --out paper/figs
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

INK = "#1f2933"
BLUE = "#1f4e79"
RED = "#b5544f"
GRAY = "#8a8a8a"
plt.rcParams.update({
    "font.size": 13,
    "axes.edgecolor": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
})


def read_metrics(path: Path) -> list:
    if not path.exists():
        raise FileNotFoundError(path)
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def ema(values: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    out = np.empty_like(values, dtype=float)
    acc = float(values[0])
    for i, v in enumerate(values):
        acc = (1 - alpha) * acc + alpha * float(v)
        out[i] = acc
    return out


def fig_loss(run: Path, out: Path) -> None:
    anchor = read_metrics(run / "anchor" / "metrics.jsonl")
    mem = read_metrics(run / "mem" / "metrics.jsonl")
    fig, ax = plt.subplots(figsize=(6.4, 4.1))
    for rows, color, label in ((anchor, BLUE, "âncora"), (mem, RED, "co-treino + banco")):
        tok = np.array([r["tokens"] for r in rows], dtype=float) / 1e6
        loss = np.array([r["loss"] for r in rows], dtype=float)
        ax.plot(tok, loss, color=GRAY, alpha=0.45, linewidth=0.7)
        ax.plot(tok, ema(loss), color=color, linewidth=2.2, label=label)
    ax.set_xlabel("Tokens processados (milhões)")
    ax.set_ylabel("Perda de treino (nats)")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(True, color="#e5e7eb", linewidth=0.8)
    fig.tight_layout()
    fig.savefig(out / "fig1_loss.png")
    fig.savefig(out / "fig1_loss.pdf")
    plt.close(fig)


def fig_effects(run: Path, out: Path, figsize=(6.4, 4.1), name="fig2_effects") -> None:
    res = json.loads((run / "stat_eval.json").read_text(encoding="utf-8"))
    keys = [("cotrain_effect", "co-treino", GRAY),
            ("memory_effect", "memória", RED),
            ("total_effect", "total", BLUE)]
    vals, lo, hi, labels = [], [], [], []
    for key, label, _ in keys:
        item = res[key]
        delta = 100 * (math.exp(item["delta_nats"]) - 1)
        a, b = item["ci95_nats"]
        vals.append(delta)
        lo.append(delta - 100 * (math.exp(a) - 1))
        hi.append(100 * (math.exp(b) - 1) - delta)
        labels.append(label)
    fig, ax = plt.subplots(figsize=figsize)
    x = np.arange(len(vals))
    ax.bar(x, vals, color=[c for _, _, c in keys], width=0.55,
           yerr=np.array([lo, hi]), capsize=5, ecolor=INK)
    for xi, v, up in zip(x, vals, hi):
        ax.annotate(f"{v:.2f}%", (xi, v + up), textcoords="offset points", xytext=(0, 8),
                    ha="center", fontsize=13)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Redução de perplexidade (%)")
    ax.set_title("maior = melhor (IC 95%)", loc="left", fontstyle="italic", fontsize=12)
    ax.set_ylim(bottom=0)
    ax.grid(True, axis="y", color="#e5e7eb", linewidth=0.8)
    fig.tight_layout()
    fig.savefig(out / f"{name}.png")
    fig.savefig(out / f"{name}.pdf")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", default="runs/fixed")
    ap.add_argument("--out", default="paper/figs")
    ap.add_argument("--deck-out", default="",
                    help="se dado, grava também uma versão da fig. 2 na proporção do slide")
    args = ap.parse_args()
    run, out = Path(args.run), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fig_loss(run, out)
    fig_effects(run, out)
    if args.deck_out:
        fig_effects(run, Path(args.deck_out).parent, figsize=(6.5, 3.85),
                    name=Path(args.deck_out).stem)
    print(f"[figs] fig1_loss e fig2_effects atualizadas em {out}")


if __name__ == "__main__":
    main()
