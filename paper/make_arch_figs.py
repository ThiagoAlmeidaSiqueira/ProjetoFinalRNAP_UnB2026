#!/usr/bin/env python3
"""Gera os dois grafos comparativos (sem banco / com banco) em faixas horizontais.

Saidas:
  paper/figs/fig3_sem_banco.{png,svg}
  paper/figs/fig4_com_banco.{png,svg}
  apresentacao/fig3_arquiteturas.png   (as duas faixas empilhadas)
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
FIGS = ROOT / "paper/figs"
DECK = ROOT / "apresentacao"

AZUL = "#1f4e79"
AZUL_CLARO = "#dce9f5"
LARANJA = "#b35c00"
LARANJA_CLARO = "#fbe6cc"
CINZA = "#5f6b76"
CINZA_CLARO = "#eef1f4"
VERDE = "#1e6b45"


def caixa(ax, x, y, w, h, texto, cor, face, fs=8.4, weight="normal", ls="-"):
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.6,rounding_size=1.2",
            linewidth=1.2, edgecolor=cor, facecolor=face, linestyle=ls, zorder=2,
        )
    )
    ax.text(x + w / 2, y + h / 2, texto, ha="center", va="center", fontsize=fs,
            color=cor, fontweight=weight, zorder=3, linespacing=1.25)


def seta(ax, x0, y0, x1, y1, cor=CINZA, ls="-", lw=1.3, style="-|>"):
    ax.add_patch(
        FancyArrowPatch(
            (x0, y0), (x1, y1), arrowstyle=style, mutation_scale=11,
            linewidth=lw, color=cor, linestyle=ls, shrinkA=1.5, shrinkB=1.5, zorder=1,
        )
    )


def faixa(ax, com_banco: bool) -> None:
    ax.set_xlim(-2.0, 102.0)
    ax.set_ylim(-3.0, 103.0)
    ax.axis("off")

    top, h = 62, 26
    ys = top + h / 2

    # ---- trilha principal: texto -> inferencia -> token ----
    caixa(ax, 0.5, top, 9.0, h, "texto\nde entrada", CINZA, CINZA_CLARO)
    caixa(ax, 11.5, top, 11.0, h, "tokenizador\nBPE · 4.096", CINZA, CINZA_CLARO)
    caixa(ax, 24.5, top, 10.0, h, "embedding\n224 dims", AZUL, AZUL_CLARO)

    ax.add_patch(FancyBboxPatch((36.5, top - 3), 33.0, h + 6,
                                boxstyle="round,pad=0.6,rounding_size=1.4",
                                linewidth=1.4, edgecolor=AZUL, facecolor="#f7fafd", zorder=1))
    ax.text(38.5, top + h + 4.5, "âncora: 18 blocos idênticos · 15,4M parâmetros", fontsize=7.6,
            color=AZUL, style="italic", va="bottom")
    caixa(ax, 38.0, top + 2, 14.0, h - 4, "RMSNorm → atenção\ncausal (7×32) → +", AZUL, AZUL_CLARO, fs=7.8)
    caixa(ax, 54.5, top + 2, 13.5, h - 4,
          "RMSNorm → SwiGLU\n(896) → +" + ("\n+ memória" if com_banco else ""),
          AZUL if not com_banco else VERDE, AZUL_CLARO if not com_banco else "#e2f3ea", fs=7.8)

    caixa(ax, 71.5, top, 10.5, h, "RMSNorm\nfinal", AZUL, AZUL_CLARO)
    caixa(ax, 84.0, top, 10.0, h, "cabeçote\namarrado", AZUL, AZUL_CLARO)
    caixa(ax, 95.5, top - 0, 4.0, h, "top-\n5", CINZA, CINZA_CLARO, fs=8.0)

    for x0, x1 in ((9.5, 11.5), (22.5, 24.5), (34.5, 36.5), (52.0, 54.5), (68.0, 71.5),
                   (82.0, 84.0), (94.0, 95.5)):
        seta(ax, x0, ys, x1, ys, AZUL if x0 > 34 else CINZA)

    if not com_banco:
        ax.add_patch(FancyBboxPatch((24.5, 18), 67.0, 28,
                                    boxstyle="round,pad=0.9,rounding_size=1.4",
                                    linewidth=1.2, edgecolor=CINZA, facecolor="#fafbfc",
                                    linestyle=(0, (4, 3)), zorder=1))
        ax.text(58.0, 38, "sem memória: nenhuma consulta, cartão de 230 MiB não usado",
                ha="center", va="center", fontsize=9.0, color=CINZA, fontweight="bold")
        ax.text(58.0, 28, "a FFN SwiGLU de cada bloco é a única fonte de parâmetros — "
                          "custo por token: 15,4M de parâmetros da âncora",
                ha="center", va="center", fontsize=7.8, color=CINZA, style="italic")
        return

    # ---- trilha do banco, abaixo, com encontro na FFN ----
    yb, hb = 20, 24

    caixa(ax, 24.5, yb, 12.0, hb, "MiniLM\n384 dims", LARANJA, LARANJA_CLARO, fs=7.8)
    caixa(ax, 39.5, yb, 15.5, hb, "árvore k=16 · 3 níveis\n1 de 16 → 1 de 256\n→ 1 de 4.096",
          LARANJA, LARANJA_CLARO, fs=7.4)
    caixa(ax, 58.0, yb, 15.0, hb, "cartão SD\n3 blocos int4\ngrupo 64 · fp16", LARANJA, LARANJA_CLARO, fs=7.4)
    caixa(ax, 76.0, yb, 15.5, hb, "FFN-Mem (g,u,d)\nSwiGLU + soma\nno bloco", VERDE, "#e2f3ea", fs=7.4)

    seta(ax, 36.5, yb + hb / 2, 39.5, yb + hb / 2, LARANJA)
    seta(ax, 55.0, yb + hb / 2, 58.0, yb + hb / 2, LARANJA)
    seta(ax, 73.0, yb + hb / 2, 76.0, yb + hb / 2, LARANJA)
    # encontro: do bloco FFN-Mem sobe, atravessa e entra na soma da SwiGLU
    ax.plot([83.7, 83.7], [yb + hb, 52], color=VERDE, lw=1.6, zorder=1)
    ax.plot([83.7, 61.2], [52, 52], color=VERDE, lw=1.6, zorder=1)
    seta(ax, 61.2, 52, 61.2, top + 2.5, VERDE, lw=1.6)
    ax.plot([61.2], [top + 2.5], marker="o", markersize=4.2, color=VERDE, zorder=4)
    ax.text(72.5, 48.2, "54 conexões (18 camadas × 3 níveis)", ha="center", va="center",
            fontsize=7.2, color=VERDE)
    # embedding do documento alimenta a árvore
    seta(ax, 30.5, top, 30.5, yb + hb, LARANJA, ls=(0, (3, 2)))
    ax.text(18.5, 46.5, "documento\n(prefixo)", fontsize=6.9, color=LARANJA, va="center")

    ax.text(50, 6, "memória inerte no passo 0 (down = 0): sem treino, a saída é idêntica à da âncora",
            ha="center", va="center", fontsize=7.8, color=CINZA, style="italic")


def make(com_banco: bool, destino: Path, titulo: str, altura: float) -> None:
    fig, ax = plt.subplots(figsize=(13.0, altura))
    fig.subplots_adjust(left=0.012, right=0.988, top=0.86, bottom=0.03)
    ax.set_title(titulo, fontsize=9.6, color="#22303c", loc="left", pad=6)
    faixa(ax, com_banco)
    fig.savefig(destino, dpi=220 if destino.suffix == ".png" else None,
                facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"[fig] {destino}")


def main() -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    DECK.mkdir(parents=True, exist_ok=True)
    for ext, h in (("png", 2.25), ("svg", 2.25)):
        make(False, FIGS / f"fig3_sem_banco.{ext}", "(a) sem banco hierárquico", h)
        make(True, FIGS / f"fig4_com_banco.{ext}",
             "(b) com banco hierárquico", 2.75)

    # versão empilhada para o slide
    fig, axes = plt.subplots(2, 1, figsize=(13.0, 4.9), gridspec_kw={"height_ratios": [1, 1.34]})
    fig.subplots_adjust(left=0.012, right=0.988, top=0.95, bottom=0.02, hspace=0.16)
    for ax, com, titulo in zip(axes, (False, True),
                               ("(a) sem banco hierárquico", "(b) com banco hierárquico")):
        ax.set_title(titulo, fontsize=9.4, color="#22303c", loc="left", pad=4)
        faixa(ax, com)
    saida = DECK / "fig3_arquiteturas.png"
    fig.savefig(saida, dpi=240, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"[fig] {saida}")


if __name__ == "__main__":
    main()
