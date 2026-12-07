#!/usr/bin/env python3
"""
Avaliação estatística pareada do efeito da memória hierárquica.

Motivo: o `eval` do train_hier_mem.py usa 20 lotes (~82 k tokens) e um único seed,
o que não distingue um ganho de 0,6% de ppl de ruído amostral.

Este script:
  1. gera N lotes FIXOS por folha (os mesmos para todas as condições) no split de
     validação do shard (por padrão `--split auto` -> val; sem held-out cai no treino
     com aviso), sem repetir documento dentro do lote;
  2. avalia 3 condições nesses mesmos lotes:
        A) âncora, sem banco            (baseline)
        B) pesos do co-treino, sem banco (efeito do co-treino na âncora)
        C) pesos do co-treino + banco    (efeito da memória)
  3. faz bootstrap pareado por lote, ponderando pelo número de alvos válidos -> IC 95%.

Como os lotes são idênticos, as diferenças são pareadas. A reamostragem continua sendo
por lote: ela não corrige dependência entre documentos repetidos nem mede variância entre seeds.

Uso:
    python3 stat_eval.py --batches 400
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch

import train_hier_mem as T


@torch.no_grad()
def per_batch_nll(model, batches, device, bank=None, mem=None) -> tuple[np.ndarray, np.ndarray]:
    """NLL por lote e número de alvos válidos (os lotes são pareados)."""
    model.eval()
    means, counts = [], []
    for x, lengths, leaf in batches:
        mems = None
        if bank is not None:
            path = T.unflatten_path(leaf, mem.k, mem.levels)
            mems = bank.to_device(bank.fetch(path), device)
        xt = x.to(device)
        targets = T.DocStore.targets(xt, lengths)
        hidden = model(xt[:, :-1], mems)
        count = int((targets != -100).sum().item())
        means.append(T.lm_loss(hidden, targets, model.head.weight).item())
        counts.append(count)
    return np.array(means, dtype=np.float64), np.array(counts, dtype=np.float64)


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n_boot: int = 20000,
                     seed: int = 1, weights: np.ndarray | None = None) -> dict:
    """IC 95% da diferença token-ponderada, reamostrando lotes em pares."""
    weights = np.ones_like(a) if weights is None else weights
    valid = weights > 0
    a, b, weights = a[valid], b[valid], weights[valid]
    d = a - b
    if not len(d):
        raise ValueError("não há lotes com alvos válidos para o bootstrap")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boot_weights = weights[idx]
    boot = (d[idx] * boot_weights).sum(axis=1) / boot_weights.sum(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    # p-valor bicaudal por bootstrap (proporção de reamostragens com sinal trocado)
    p = 2 * min((boot <= 0).mean(), (boot >= 0).mean())
    mean_a = float(np.average(a, weights=weights))
    mean_b = float(np.average(b, weights=weights))
    return {
        "delta_nats": float(np.average(d, weights=weights)),
        "ci95_nats": [float(lo), float(hi)],
        "p_boot": float(min(p, 1.0)),
        "ppl_a": math.exp(mean_a),
        "ppl_b": math.exp(mean_b),
        "ppl_delta": math.exp(mean_a) - math.exp(mean_b),
        "ppl_delta_pct": 100 * (math.exp(mean_a) / math.exp(mean_b) - 1),
        "significant": bool(lo > 0 or hi < 0),
        "n_batches": int(len(d)),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config_sim.json")
    ap.add_argument("--data", default="data/dclm")
    ap.add_argument("--anchor", default="runs/real/anchor/final.pt")
    ap.add_argument("--mem", default="runs/real/mem/final.pt")
    ap.add_argument("--bank", default="runs/real/mem/bank")
    ap.add_argument("--batches", type=int, default=400, help="nº de lotes pareados")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--split", default="auto", choices=["auto", "val", "train"],
                    help="auto = val se o shard tiver held-out, senão train")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="runs/real/stat_eval.json")
    args = ap.parse_args()

    device = torch.device(args.device)
    cfg, _ = T.config_from_simulator(args.config)
    store = T.DocStore(args.data)

    # lotes fixos, idênticos para as 3 condições (pareamento)
    split = args.split
    if split == "auto":
        split = "val" if store.has_val else "train"
        if not store.has_val:
            print("[stat] AVISO: shard sem split de validação — avaliando no TREINO. "
                  "Reprocesse com --val-frac > 0 para um held-out real.")
    elif split == "val" and not store.has_val:
        raise SystemExit("--split val pedido, mas o shard não tem documentos de validação")
    print(f"[stat] split={split} · {store.split_size(split):,} docs")

    rng = np.random.default_rng(args.seed)
    # validação: sem repetir documento dentro do lote (o lote pode ficar menor que --batch)
    batches = []
    for _ in range(args.batches):
        (x, lengths), leaf = store.sample_from_leaf(
            args.batch, rng, split=split, replace=False
        )
        batches.append((x, lengths, leaf))
    n_tok = int(sum((lengths - 1).clamp_min(0).sum().item()
                    for _, lengths, _ in batches))
    if n_tok == 0:
        raise RuntimeError("os lotes de validação não contêm alvos válidos")
    print(f"[stat] {args.batches} lotes × ≤{args.batch} seqs × {cfg.ctx} tok "
          f"= {n_tok:,} tokens por condição")

    # A) âncora sem banco
    model_a, n_a, cfg_a = T.build_model(cfg, device, args.anchor)
    print(f"[stat] A) âncora {T.human(n_a)} params (sem banco)")
    a, nll_weights = per_batch_nll(model_a, batches, device)
    del model_a
    torch.cuda.empty_cache()

    # B) e C) pesos do co-treino
    model_b, n_b, cfg_b = T.build_model(cfg_a, device, args.mem)
    print(f"[stat] B) co-treino {T.human(n_b)} params (sem banco)")
    b, _ = per_batch_nll(model_b, batches, device)

    bank, mem = T.load_bank(args.bank, cfg_b, device)
    print(f"[stat] C) co-treino + banco |W|={T.human(bank.num_params())}")
    c, _ = per_batch_nll(model_b, batches, device, bank=bank, mem=mem)

    def weighted_mean_se(values):
        mean = float(np.average(values, weights=nll_weights))
        variance = float(np.average((values - mean) ** 2, weights=nll_weights))
        return mean, math.sqrt(variance / len(values))

    res = {
        "n_batches": args.batches,
        "batch": args.batch,
        "split": split,
        "n_docs_split": store.split_size(split),
        "ctx": cfg.ctx,
        "tokens_per_condition": n_tok,
        "seed": args.seed,
        "A_anchor_noBank": {"ppl": math.exp(weighted_mean_se(a)[0]),
                            "nats": weighted_mean_se(a)[0], "se_nats": weighted_mean_se(a)[1]},
        "B_cotrain_noBank": {"ppl": math.exp(weighted_mean_se(b)[0]),
                             "nats": weighted_mean_se(b)[0], "se_nats": weighted_mean_se(b)[1]},
        "C_cotrain_bank": {"ppl": math.exp(weighted_mean_se(c)[0]),
                           "nats": weighted_mean_se(c)[0], "se_nats": weighted_mean_se(c)[1]},
        # efeito do co-treino na âncora (A -> B)
        "cotrain_effect": paired_bootstrap(a, b, weights=nll_weights),
        # efeito da memória adicional, com pesos idênticos (B -> C)
        "memory_effect": paired_bootstrap(b, c, weights=nll_weights),
        # efeito total (A -> C)
        "total_effect": paired_bootstrap(a, c, weights=nll_weights),
    }

    print("\n=== RESULTADO (lotes pareados) ===")
    for tag, d in (("co-treino (A->B)", res["cotrain_effect"]),
                   ("memória   (B->C)", res["memory_effect"]),
                   ("total     (A->C)", res["total_effect"])):
        sig = "SIGNIFICATIVO" if d["significant"] else "NÃO significativo"
        print(f"{tag}: ppl {d['ppl_b']:.4f} (de {d['ppl_a']:.4f}) "
              f"Δ={d['ppl_delta']:+.4f} ppl ({d['ppl_delta_pct']:+.2f}%) "
              f"IC95 nats [{d['ci95_nats'][0]:+.5f}, {d['ci95_nats'][1]:+.5f}] "
              f"p={d['p_boot']:.4f} -> {sig}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    T.save_json(res, out)
    print(f"\n[stat] salvo em {out}")


if __name__ == "__main__":
    main()
