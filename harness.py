#!/usr/bin/env python3
"""
Adaptador do modelo (âncora + banco hierárquico) para o lm-evaluation-harness.

Roda os 13 benchmarks do paper (ICLR 2026) direto no nosso TinyLM, sem converter para
HuggingFace:

    Avg-CK (Common-Knowledge)  lambada_openai · boolq · squad · winograd · coqa · winogrande
    Avg-SK (Specific-Knowledge) hellaswag · arc_easy · arc_challenge · triviaqa · nq_open ·
                               piqa · openbookqa

Como o paper, as memórias são buscadas **pelo texto da pergunta** (o contexto do request):
embedding → travessia gulosa da árvore → blocos do nível 1..p concatenados ao FFN.

Uso:
    # os 13 benchmarks do paper (com memórias, se houver banco)
    python harness.py --ckpt runs/mem/final.pt --data data/dclm --bank runs/mem/bank --tasks all

    # só o grupo que o paper chama de Avg-SK, poucas amostras para fumaça
    python harness.py ... --tasks sk --limit 8

    # valida a matemática do loglikelihood sem precisar do lm-eval instalado
    python harness.py --ckpt ... --data ... --selftest

Saída: harness.json no diretório de --out (e a tabela no stdout). O `report` do
train_hier_mem.py incorpora Avg-CK/Avg-SK se encontrar esse arquivo.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

from train_hier_mem import (ModelConfig, Tokenizer, Embedder, build_model, load_bank,
                            traverse, unflatten_path, MemConfig, save_json)

# ------------------------------------------------------------------ grupos do paper
TASKS_CK = ["lambada_openai", "boolq", "squad", "winograd", "coqa", "winogrande"]
TASKS_SK = ["hellaswag", "arc_easy", "arc_challenge", "triviaqa", "nq_open", "piqa", "openbookqa"]
GROUPS = {"ck": TASKS_CK, "sk": TASKS_SK, "all": TASKS_CK + TASKS_SK}
# o lm-eval 0.4.x não registra `squad` nem `winograd` com esses nomes; usamos o equivalente
# mais próximo disponível no pacote (registrado no harness.json para não virar substituição oculta)
ALIASES = {"squad": "squad_completion", "winograd": "xwinograd_en"}
# métrica primária por tarefa (ordem de preferência)
METRIC_PREF = ["acc,none", "acc_norm,none", "exact_match,none", "contains,none", "f1,none",
               "pass@1,none", "em,none", "rouge1,none"]


def resolve_tasks(spec: str) -> list:
    out = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        out.extend(GROUPS.get(part, [part]))
    return out


def apply_aliases(tasks: list) -> list:
    """Troca nomes do paper ausentes no lm-eval pelo equivalente mais próximo."""
    return [ALIASES.get(t, t) for t in tasks]


# ======================================================================================
# Núcleo: probabilidades do nosso modelo, com memórias por request
# ======================================================================================

class TinyLMWrapper:
    """
    Faz o trabalho que o lm-eval espera de um LM, mas em cima do TinyLM:
    tokenização própria, loglikelihood com/sem memórias e geração gulosa.
    Separado da classe LM do lm-eval para poder ser testado sem ele instalado.
    """

    def __init__(self, ckpt: str, data: str, bank: str = "", device: str = "cpu",
                 max_length: int | None = None, max_gen_toks: int = 64, verbose: bool = True):
        self.device = torch.device(device)
        cfg = ModelConfig()
        self.model, n, self.cfg = build_model(cfg, self.device, ckpt)
        self.model.eval()
        self.n_params = n
        self.data = Path(data)
        self.tok = Tokenizer.load(data)
        self.max_length = int(max_length or self.cfg.ctx)
        self.max_gen_toks = int(max_gen_toks)
        self.eot = self.tok.eos

        self.bank = None
        self.mem = None
        self.centroids, self.k, self.embedder = None, 0, None
        if bank:
            self.bank, self.mem = load_bank(bank, self.cfg, self.device)
            self._load_tree()
        if verbose:
            extra = (f" · banco {self.mem.bank_size(self.cfg.c0)/1e6:.1f}M · fetch "
                     f"{self.mem.fetch_size(self.cfg.c0)/1e6:.2f}M") if self.bank else " · sem memórias"
            print(f"[harness] {n/1e6:.2f}M params · ple_dim={self.cfg.ple_dim} · ctx={self.max_length}{extra}")
        self._cache: dict[str, list[int]] = {}
        self._last_path = None
        self._last_mems = None
        self.fetch_calls = 0

    # ---- retriever ------------------------------------------------------------------
    def _load_tree(self):
        z = np.load(self.data / "centroids.npz")
        self.centroids = [z[f"l{i+1}"] for i in range(len(z.files))]
        self.k = int(round(self.centroids[0].shape[0]))
        man = json.loads((self.data / "manifest.json").read_text(encoding="utf-8"))
        self.embedder = Embedder(man.get("embedder", "hash"))
        if self.mem.levels != len(self.centroids):
            print(f"[harness] aviso: banco com {self.mem.levels} níveis, árvore com "
                  f"{len(self.centroids)} — usando min()")

    def path_for(self, text: str) -> list:
        query = text[:4000]
        p = self._cache.get(query)
        if p is None:
            gid = traverse(self.embedder.encode([query])[0], self.centroids, self.k)
            p = unflatten_path(gid, self.k, self.mem.levels)
            if len(self._cache) > 8192:
                self._cache.clear()
            self._cache[query] = p
        return p

    def mems_for(self, text: str):
        if self.bank is None:
            return None
        p = self.path_for(text)
        if p != self._last_path:
            self._last_mems = self.bank.to_device(self.bank.fetch(p), self.device)
            self._last_path = p
            self.fetch_calls += 1
        return self._last_mems

    # ---- tokenização ----------------------------------------------------------------
    def encode(self, s: str) -> list:
        return [int(t) for t in self.tok.encode(s, add_eos=False)]

    def decode(self, ids) -> str:
        return self.tok.decode(ids)

    # ---- forward --------------------------------------------------------------------
    def logits(self, ids: np.ndarray, mems) -> torch.Tensor:
        x = torch.from_numpy(ids.astype(np.int64))[None].to(self.device)
        with torch.no_grad():
            return self.model.logits(self.model(x, mems))[0].float()      # [T, V]

    # ---- o que o lm-eval usa --------------------------------------------------------
    def loglikelihood(self, ctx: str, cont: str):
        """(logprob da continuação, is_greedy) com memórias buscadas pelo contexto."""
        full = self.encode(ctx + cont)
        n_ctx = len(self.encode(ctx)) if ctx else 0
        n_ctx = min(n_ctx, max(0, len(full) - 1))
        if len(full) > self.max_length:                     # trunca o contexto pela esquerda
            drop = len(full) - self.max_length
            n_ctx = max(0, n_ctx - drop)
            full = full[drop:]
        if len(full) < 2 or n_ctx >= len(full):
            return -float("inf"), False
        logits = self.logits(np.asarray(full[:-1]), self.mems_for(ctx))
        lp = torch.log_softmax(logits[max(n_ctx - 1, 0):], dim=-1)
        tgt = torch.tensor(full[n_ctx:], device=self.device)
        total = float(lp.gather(1, tgt[:, None]).sum())
        greedy = bool((logits[max(n_ctx - 1, 0):].argmax(-1) == tgt).all())
        return total, greedy

    def loglikelihood_rolling(self, text: str):
        """Soma de logprob token a token (janelas de max_length)."""
        ids = self.encode(text)
        if len(ids) < 2:
            return 0.0
        mems = self.mems_for(text)
        total, win = 0.0, self.max_length
        for start in range(0, len(ids) - 1, win):
            chunk = ids[start:start + win + 1]
            logits = self.logits(np.asarray(chunk[:-1]), mems)
            lp = torch.log_softmax(logits, dim=-1)
            tgt = torch.tensor(chunk[1:], device=self.device)
            total += float(lp.gather(1, tgt[:, None]).sum())
        return total

    def generate_until(self, ctx: str, until=(), max_gen_toks: int | None = None) -> str:
        max_new = int(max_gen_toks or self.max_gen_toks)
        ids = self.encode(ctx)[-self.max_length:]
        mems = self.mems_for(ctx)
        out_ids = []
        for _ in range(max_new):
            logits = self.logits(np.asarray(ids[-self.max_length:]), mems)
            nxt = int(logits[-1].argmax())
            if nxt == self.eot:
                break
            ids.append(nxt)
            out_ids.append(nxt)
            s = self.decode(out_ids)
            if until and any(u and s.endswith(u) for u in until):
                break
        self.last_gen_ids = out_ids
        return self.decode(out_ids)

    def clear_cache(self):
        self._cache.clear()
        self._last_path = None
        self._last_mems = None


# ======================================================================================
# Classe LM do lm-eval (importada só quando disponível)
# ======================================================================================

class HierMemLM:
    """Subclasse de lm_eval.api.model.LM construída em tempo de execução."""

    @classmethod
    def build(cls, **kw):
        from lm_eval.api.model import LM

        class _LM(LM):
            def __init__(self, **kw_):
                super().__init__()
                self.w = TinyLMWrapper(**kw_)

            # ---- propriedades obrigatórias ----
            @property
            def eot_token_id(self):
                return self.w.eot

            @property
            def max_length(self):
                return self.w.max_length

            @property
            def max_gen_toks(self):
                return self.w.max_gen_toks

            @property
            def batch_size(self):
                return 1

            @property
            def device(self):
                return self.w.device

            def tok_encode(self, string, add_special_tokens=None, **kwargs):
                return self.w.encode(string)

            def tok_decode(self, tokens, skip_special_tokens=True):
                return self.w.decode(tokens)

            # ---- API de avaliação ----
            def loglikelihood(self, requests, **kwargs):
                return [self.w.loglikelihood(ctx, cont) for ctx, cont in (r.args for r in requests)]

            def loglikelihood_rolling(self, requests, **kwargs):
                return [self.w.loglikelihood_rolling(r.args[0]) for r in requests]

            def generate_until(self, requests, **kwargs):
                res = []
                for r in requests:
                    ctx, gen_kwargs = r.args
                    res.append(self.w.generate_until(
                        ctx, until=gen_kwargs.get("until", []),
                        max_gen_toks=gen_kwargs.get("max_gen_toks")))
                return res

        return _LM(**kw)


# ======================================================================================
# Selftest (não precisa de lm-eval)
# ======================================================================================

def selftest(ckpt: str, data: str, bank: str, device: str) -> int:
    import copy
    w = TinyLMWrapper(ckpt, data, bank, device)
    ctx = "The atomic number of Silicon is"
    cont = " 14"
    full = w.encode(ctx + cont)
    n_ctx = len(w.encode(ctx))
    mems = w.mems_for(ctx)
    logits = w.logits(np.asarray(full[:-1]), mems)
    lp = torch.log_softmax(logits[n_ctx - 1:], dim=-1)
    tgt = torch.tensor(full[n_ctx:], dtype=torch.long, device=logits.device)
    manual = float(lp.gather(1, tgt[:, None]).sum())
    got, greedy = w.loglikelihood(ctx, cont)
    ce = torch.nn.functional.cross_entropy(logits[n_ctx - 1:], tgt).item() * len(tgt)
    ok = abs(got - manual) < 1e-5 and abs(got + ce) < 1e-4
    print(f"[selftest] loglikelihood={got:.6f} (manual={manual:.6f}, -CE={-ce:.6f}) "
          f"greedy={greedy} -> {'OK' if ok else 'FALHOU'}")

    if w.bank is not None:
        # quantos blocos realmente saíram do init: olha só a fatia 'down' (a última de cada camada)
        touched = 0
        for i, lv in enumerate(w.bank.levels):
            if lv is None:
                continue
            r, d = w.mem.r[i], w.cfg.d_model
            blk = lv.view(lv.shape[0], w.cfg.n_layers, 3 * r * d)
            touched += int((blk[:, :, 2 * r * d:].abs().sum(dim=(1, 2)) > 0).sum())
        path = w.path_for(ctx)
        l_trained = w.loglikelihood(ctx, cont)[0]

        snapshot = [None if lv is None else lv.clone() for lv in w.bank.levels]
        for lv in w.bank.levels:                     # zera -> memória inerte (init, down=0)
            if lv is not None:
                lv.zero_()
        w._last_path = None
        l_inerte = w.loglikelihood(ctx, cont)[0]

        # injeta 0.01 nos três blocos (gate, up E down) do path: silu(gate)·up precisa ser ≠ 0
        # para o produto com 'down' aparecer — é a mesma razão pela qual down=0 no init zera tudo
        for i, lv in enumerate(w.bank.levels):
            if lv is None:
                continue
            row = lv[path[i]].clone()                       # lv[idx] é cópia
            row += 0.01
            lv[path[i]] = row
        w._last_path = None
        l_inj = w.loglikelihood(ctx, cont)[0]

        for lv, snap in zip(w.bank.levels, snapshot):
            if lv is not None:
                lv.copy_(snap)
        w._last_path = None

        d_inj = abs(l_inj - l_inerte)
        print(f"[selftest] blocos com memória treinada: {touched} · path da query={path}")
        print(f"[selftest] logprob: banco treinado={l_trained:.6f} · inerte={l_inerte:.6f} · "
              f"down +0,01={l_inj:.6f} (Δ={d_inj:.2e})")
        if touched == 0:
            print("[selftest] (o banco ainda está no init: rode mais passos de memory)")
        ok = ok and d_inj > 1e-6                 # a injeção prova que a memória está ligada

    # geração: mesma regra do generate_until (inclusive parar no eos)
    ids = w.encode("Once upon a time")[-w.max_length:]
    mm = w.mems_for("Once upon a time")
    expected = []
    for _ in range(6):
        lg = w.logits(np.asarray(ids[-w.max_length:]), mm)
        nxt = int(lg[-1].argmax())
        if nxt == w.eot:
            break
        ids.append(nxt)
        expected.append(nxt)
    g = w.generate_until("Once upon a time", max_gen_toks=6)
    print(f"[selftest] greedy esperado={expected} · obtido={w.last_gen_ids} · decode={g!r} "
          f"(eos={w.eot})")
    ok = ok and w.last_gen_ids == expected
    print(f"[selftest] {'OK' if ok else 'FALHOU'}")
    return 0 if ok else 1


# ======================================================================================
# CLI
# ======================================================================================

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True, help="diretório do prepare (tokenizer + centróides)")
    ap.add_argument("--bank", default="", help="diretório do banco (usa memórias se dado)")
    ap.add_argument("--tasks", default="all", help="all | ck | sk | lista separada por vírgula")
    ap.add_argument("--limit", type=float, default=None, help="nº de amostras por tarefa (fumaça)")
    ap.add_argument("--num-fewshot", type=int, default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--max-length", type=int, default=None)
    ap.add_argument("--max-gen-toks", type=int, default=64)
    ap.add_argument("--out", default="", help="diretório para harness.json")
    ap.add_argument("--selftest", action="store_true", help="valida a matemática e sai")
    args = ap.parse_args()

    if args.selftest:
        sys.exit(selftest(args.ckpt, args.data, args.bank, args.device))

    try:
        from lm_eval import simple_evaluate
    except ImportError:
        sys.exit("lm-eval ausente: pip install lm-eval  (ou rode --selftest)")

    tasks = resolve_tasks(args.tasks)
    paper_tasks = list(tasks)
    tasks = apply_aliases(tasks)
    subs = {p: a for p, a in zip(paper_tasks, tasks) if p != a}
    if subs:
        print("[harness] substitutos (tarefa do paper -> registro do lm-eval): "
              + ", ".join(f"{p}->{a}" for p, a in subs.items()))
    lm = HierMemLM.build(ckpt=args.ckpt, data=args.data, bank=args.bank, device=args.device,
                         max_length=args.max_length, max_gen_toks=args.max_gen_toks)
    print(f"[harness] tarefas: {', '.join(tasks)}" + (f" · limit={args.limit}" if args.limit else ""))

    results = simple_evaluate(model=lm, tasks=tasks, limit=args.limit,
                              num_fewshot=args.num_fewshot, bootstrap_iters=0,
                              log_samples=False)
    res = results["results"]

    def primary(task: str):
        scores = res.get(task, {})
        for pref in METRIC_PREF:
            if pref in scores:
                v = scores[pref]
                if isinstance(v, (int, float)) and not math.isnan(v):
                    return pref, float(v)
            name = pref.split(",")[0]
            for k, v in scores.items():
                if k.split(",")[0] != name or "stderr" in k:
                    continue
                if isinstance(v, (int, float)) and not math.isnan(v):
                    return k, float(v)
        return None, None

    rows, group_vals = {}, {"ck": [], "sk": []}
    for paper_t, t in zip(paper_tasks, tasks):
        metric, val = primary(t)
        if val is None:
            print(f"[harness] {t}: métrica não encontrada em {list(res.get(t, {}))}")
            continue
        group = "ck" if paper_t in TASKS_CK else "sk"
        rows[paper_t] = {"metric": metric, "value": val, "lm_eval_task": t}
        group_vals[group].append(val)

    summary = {g: (100 * sum(v) / len(v) if v else None) for g, v in group_vals.items()}
    counts = {g: len(v) for g, v in group_vals.items()}
    expected = {"ck": len(TASKS_CK), "sk": len(TASKS_SK)}
    out = {"tasks": rows, "avg_ck": summary["ck"], "avg_sk": summary["sk"],
           "n_tasks": counts, "n_expected": expected,
           "group_complete": {g: counts[g] == expected[g] for g in counts},
           "substitutions": subs,
           "limit": args.limit, "num_fewshot": args.num_fewshot,
           "params": lm.w.n_params, "with_bank": bool(args.bank),
           "fetch_calls": lm.w.fetch_calls, "ple_dim": lm.w.cfg.ple_dim}

    print("\n| tarefa | grupo | métrica | valor | tarefa no lm-eval |")
    print("|---|---|---|---|---|")
    for t, r in rows.items():
        alt = "" if r["lm_eval_task"] == t else r["lm_eval_task"]
        print(f"| {t} | {'CK' if t in TASKS_CK else 'SK'} | {r['metric']} | {r['value']*100:.2f} "
              f"| {alt} |")
    if summary["ck"] is not None:
        print(f"\n**Avg-CK** = {summary['ck']:.2f}% ({counts['ck']}/{expected['ck']} tarefas)")
    if summary["sk"] is not None:
        print(f"**Avg-SK** = {summary['sk']:.2f}% ({counts['sk']}/{expected['sk']} tarefas)")

    if args.out:
        save_json(out, Path(args.out) / "harness.json")
        print(f"[harness] salvo em {Path(args.out) / 'harness.json'}")
    else:
        print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
