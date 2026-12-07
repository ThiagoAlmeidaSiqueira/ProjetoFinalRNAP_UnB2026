#!/usr/bin/env python3
"""
Pretraining with Hierarchical Memories (ICLR 2026) — reprodução em escala tiny,
alvo final: ESP32-S3-WROOM-2-N32R16V.

O script cobre as três fases do paper e o pipeline que as alimenta:

    1. prepare   passe único no corpus: tokeniza, clusteriza cada documento na
                 árvore hierárquica e grava shard binário + índice de docs.
    2. anchor    pré-treino da âncora (conhecimento comum + raciocínio).
    3. memory    treino do banco hierárquico FFN-Mem — co-treino (padrão) ou
                 post-hoc com a âncora congelada (--freeze-anchor).
    4. eval      perplexidade + sonda de conhecimento específico (nº atômico).
    5. export    quantização int4 + artefato para o firmware do ESP32.
    b. budget    imprime o orçamento de parâmetros (confere com o simulador).

Configuração default = a de máxima fidelidade ao paper, linha A2 da Tabela 1, dentro do
ESP32-S3-WROOM-2-N32R16V (ver config_sim.json):
    âncora  vocab 4096 · d_model 192 · d_ff 768 (4·d) · 18 camadas · 6 Q / 6 KV (MHA, hd=32)
            ctx 512 · sem PLE · cabeçote amarrado        = 11,4 M params
    banco   k=16 · p=3 · r=(92, 23, 6)  [A2 tem (256,64,16,0), mesma proporção 16:4:1]
            |W| = 331 M (166 MB @4-bit)   = 29,0× a âncora   (A2: 28,8×)
            |R| = 1,30 M (11,0% da âncora)                  (A2: 11,05%)
            |W|/|R| = 264×                                  (A2: 256×)

Fórmulas do paper implementadas (Appendix I):
    c0        = 3 · L · d            (SwiGLU: gate, up, down)
    |W|       = Σ_l s_l · k^l        com s_l = c0 · r_l
    |R(x;W)|  = Σ_l s_l
    R(x;W)    = [W_{1,i1}, ..., W_{p,ip}]   (travessia gulosa na árvore)

Exemplos
--------
Smoke test (CPU, corpus sintético, tudo pequeno):
    python train_hier_mem.py prepare --corpus data_smoke --vocab 256 --k 8 --levels 2 \
        --d-model 64 --layers 3 --d-ff 128 --heads 4 --kv-heads 2 --ctx 128 --ple-dim 32 \
        --embedder hash --cluster-docs 400 --tokenizer-docs 200 --max-docs 800 \
        --val-frac 0.05 --out runs/smoke
    python train_hier_mem.py anchor --config runs/smoke/config.json --data runs/smoke \
        --tokens 200K --batch 8 --accum 1 --warmup 5 --log-every 5 --out runs/smoke/anchor
    python train_hier_mem.py memory --config runs/smoke/config.json --data runs/smoke \
        --anchor runs/smoke/anchor/final.pt --bank-params 200K --tokens 100K \
        --batch 4 --accum 1 --log-every 5 --out runs/smoke/mem
    python train_hier_mem.py eval  --config runs/smoke/config.json --data runs/smoke \
        --ckpt runs/smoke/mem/final.pt --ppl-batches 2 --atomic
    python train_hier_mem.py export --config runs/smoke/config.json \
        --ckpt runs/smoke/mem/final.pt --out runs/smoke/export

`--val-frac` (default 0,05) reserva uma fração dos documentos para validação: o `eval`
usa esse split por padrão (`--split auto`), então a perplexidade deixa de ser medida em
documentos vistos no treino. Use `--val-frac 0` para desligar.

Run real (A100/H100 80 GB, DCLM-Baseline em inglês — mantém os benchmarks do paper):
    python train_hier_mem.py prepare --hf-dataset mlfoundations/dclm-baseline-1.0 \
        --max-docs 1500000 --vocab 4096 --k 32 --levels 3 --out data/dclm
    python train_hier_mem.py anchor --config data/dclm/config.json --data data/dclm \
        --tokens 20B --batch 32 --accum 4 --out runs/anchor
    python train_hier_mem.py memory --config data/dclm/config.json --data data/dclm \
        --anchor runs/anchor/final.pt --bank-params 1B --tokens 2B --out runs/mem
    python train_hier_mem.py eval --config data/dclm/config.json --data data/dclm \
        --ckpt runs/mem/final.pt --atomic
    python train_hier_mem.py export --config data/dclm/config.json \
        --ckpt runs/mem/final.pt --out artifacts/esp32
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import time
from dataclasses import dataclass, asdict, field
from pathlib import Path

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover
    sys.exit("PyTorch ausente: pip install torch --index-url https://download.pytorch.org/whl/cpu")


# ======================================================================================
# Configuração
# ======================================================================================

@dataclass
class ModelConfig:
    """Espelha os sliders 'Parâmetros Arquiteturais' do simulador (default = config A2-like)."""
    vocab_size: int = 4096
    d_model: int = 192
    n_layers: int = 18
    d_ff: int = 768          # dimensão interna do SwiGLU (= 4·d, como o OpenLM-160M)
    n_heads: int = 6         # Q heads (head_dim = 32, como o paper)
    n_kv_heads: int = 6      # KV heads = Q heads -> MHA
    ctx: int = 512
    ple_dim: int = 0         # 0 desliga o Per-Layer Embedding (o paper não usa)
    rope_theta: float = 10000.0
    rms_eps: float = 1e-5

    @property
    def head_dim(self) -> int:
        assert self.d_model % self.n_heads == 0, "d_model deve ser múltiplo de n_heads"
        assert self.n_heads % self.n_kv_heads == 0, "n_heads deve ser múltiplo de n_kv_heads"
        return self.d_model // self.n_heads

    @property
    def c0(self) -> int:
        """Constante do paper para FFN-Mem: 3 matrizes SwiGLU por camada."""
        return 3 * self.n_layers * self.d_model


@dataclass
class MemConfig:
    """Banco hierárquico. r = [r1, r2, r3, r4] (índice 0 -> nível 1)."""
    k: int = 16
    levels: int = 3
    r: list = field(default_factory=lambda: [92, 23, 6, 0])
    bank_params: int = 335_000_000
    fetch_ratio: float = 0.11     # |R| / |theta| — A2 usa 11,05% (ótimo 1:10, Fig. 4b)

    def bank_size(self, c0: int) -> int:
        return sum(c0 * self.r[l] * (self.k ** (l + 1)) for l in range(self.levels))

    def fetch_size(self, c0: int) -> int:
        return sum(c0 * self.r[l] for l in range(self.levels))


def core_params(cfg: ModelConfig) -> int:
    """Núcleo denso + cabeçote amarrado: o que fica residente na PSRAM."""
    d, hd, kv = cfg.d_model, cfg.head_dim, cfg.n_kv_heads
    attn = d * d + 2 * (d * hd * kv) + d * d
    ffn = 3 * d * cfg.d_ff
    ple_proj = (cfg.ple_dim * d + d) if cfg.ple_dim else 0
    norms = 3 * d
    return (attn + ffn + ple_proj + norms) * cfg.n_layers + d * cfg.vocab_size


def ple_table_params(cfg: ModelConfig) -> int:
    return cfg.vocab_size * cfg.n_layers * cfg.ple_dim


def solve_r(cfg: ModelConfig, mem: MemConfig, max_blocks: int = 4096, shape: str = "paper") -> list:
    """
    Resolve (r1..rp). Dois modos:

      paper : replica a proporção do paper, r_l ≈ r1/4^(l-1)  — A2 (256,64,16), B2 (512,128,32),
              i.e. o nível seguinte tem 1/4 das unidades do anterior. Escolhe o maior r1 que
              caiba no orçamento de fetch E no teto do banco.
      deep  : enche o banco de trás para frente (maximiza |W| para um dado |R|; foi a regra do
              simulador antes, gera r não monotônico).
    """
    c0 = cfg.c0
    cap = float(mem.bank_params)
    budget = max(1, int(round(mem.fetch_ratio * core_params(cfg) / c0)))
    p = mem.levels
    rs = [0, 0, 0, 0]

    if shape == "paper":
        for r1 in range(budget, 0, -1):
            cand = [max(1, int(round(r1 / (4 ** i)))) for i in range(p)]
            if sum(cand) > budget:
                continue
            bank = sum(c0 * cand[i] * (mem.k ** (i + 1)) for i in range(p))
            if bank <= cap and all(r <= max_blocks for r in cand):
                rs[:p] = cand
                return rs
        rs[0] = budget                                   # fallback: só nível 1
        return rs

    for l in range(p, 0, -1):
        u = c0 * (mem.k ** l)
        u_min = c0 * mem.k
        if l == 1:
            x = budget
        else:
            denom = u - u_min
            by_cap = int(cap // u)
            by_budget = int((cap - u_min * budget) // denom) if denom > 0 else budget
            x = max(0, min(budget, by_cap, by_budget, max_blocks))
        rs[l - 1] = int(x)
        cap -= u * x
        budget -= x
    return rs


def config_from_simulator(path: str | None) -> tuple:
    """Carrega config_sim.json (exportado do simulador) ou usa o default."""
    if path and Path(path).exists():
        j = json.loads(Path(path).read_text(encoding="utf-8"))
        model_kw = {k: v for k, v in j.get("model", {}).items() if k in ModelConfig.__annotations__}
        mem_kw = {k: v for k, v in j.get("memory", {}).items() if k in MemConfig.__annotations__}
        return ModelConfig(**model_kw), MemConfig(**mem_kw)
    return ModelConfig(), MemConfig()


# ---- braços experimentais: desenho 2x2 (memória FFN-Mem × PLE) ------------------------
ARMS = {
    "base":    {"ple": False, "mem": False},   # âncora pura (A1 do paper)
    "ple":     {"ple": True,  "mem": False},   # âncora + PLE (Gemma 3n / slvDev)
    "mem":     {"ple": False, "mem": True},    # âncora + memórias (A2 do paper)
    "ple+mem": {"ple": True,  "mem": True},    # os dois juntos (o paper não tem esse braço)
}


def apply_arm(cfg: ModelConfig, arm: str | None, ple_dim: int) -> ModelConfig:
    """Liga/desliga o PLE conforme o braço, mantendo todo o resto idêntico."""
    if arm:
        cfg.ple_dim = int(ple_dim) if ARMS[arm]["ple"] else 0
    return cfg


def ple_flash_mb(cfg: ModelConfig, bits: float = 4) -> float:
    return ple_table_params(cfg) * bits / 8 / (1024 * 1024)


# ======================================================================================
# Utilidades
# ======================================================================================

def parse_count(s) -> int:
    if isinstance(s, (int, float)):
        return int(s)
    t = str(s).strip().lower().replace("_", "").replace(",", "")
    mult = 1
    if t.endswith("k"):
        mult, t = 1_000, t[:-1]
    elif t.endswith("m"):
        mult, t = 1_000_000, t[:-1]
    elif t.endswith("b"):
        mult, t = 1_000_000_000, t[:-1]
    elif t.endswith("t"):
        mult, t = 1_000_000_000_000, t[:-1]
    return int(float(t) * mult)


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def human(n: float) -> str:
    n = float(n)
    for unit in ("", "K", "M", "B", "T"):
        if abs(n) < 1000:
            return f"{n:,.1f}{unit}".replace(",", " ")
        n /= 1000
    return f"{n:,.1f}P"


class Logger:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.fh = open(path, "a", encoding="utf-8")

    def log(self, **kw):
        kw["t"] = round(time.time(), 2)
        line = json.dumps(kw, ensure_ascii=False)
        self.fh.write(line + "\n")
        self.fh.flush()
        print(line, flush=True)


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def write_run_meta(out: Path, **kw) -> None:
    """Metadados do braço experimental — o que o `report` lê para montar a tabela."""
    kw.setdefault("t", round(time.time(), 2))
    save_json(kw, out / "run.json")


def device_estimate(cfg: ModelConfig, mem: MemConfig) -> dict:
    """Throughput/fetch estimados no N32R16V a partir das constantes medidas."""
    MB = 1024 * 1024
    core = core_params(cfg) - cfg.d_model * cfg.vocab_size
    head = cfg.d_model * cfg.vocab_size
    fetch = mem.fetch_size(cfg.c0) if mem.levels else 0
    kv = 2 * cfg.n_layers * cfg.n_kv_heads * cfg.head_dim * cfg.ctx
    traffic = core * 0.5 + head * 1.0 + fetch * 0.5 + kv * 0.5
    psram = (core * 0.5 + head * 1.0 + fetch * 0.5 + kv + 1.0 * MB) / MB
    return {"tok_s": 60.7 * MB / max(traffic, 1), "traffic_mb": traffic / MB,
            "psram_mb": psram, "fetch_kb": fetch * 0.5 / 1024,
            "fetch_ms": (fetch * 0.5 / 512) * 20.3 / 1000 if fetch else 0.0,
            "ple_flash_mb": ple_flash_mb(cfg)}


# ======================================================================================
# Tokenizer
# ======================================================================================

def tokenizer_file(dirpath) -> Path | None:
    """Resolve o .model do tokenizer em <data>/tokenizer/tokenizer.model ou <data>/tokenizer.model."""
    root = Path(dirpath or ".")
    for p in (root / "tokenizer" / "tokenizer.model", root / "tokenizer.model"):
        if p.exists():
            return p
    return None


class Tokenizer:
    def __init__(self, sp=None):
        self.sp = sp
        self.vocab_size = sp.get_piece_size() if sp else 256
        self.eos = sp.eos_id() if sp else 2

    def encode(self, text: str, add_eos: bool = True) -> np.ndarray:
        ids = list(text.encode("utf-8")) if self.sp is None else self.sp.encode(text, out_type=int)
        if add_eos:
            ids.append(self.eos)
        return np.asarray(ids, dtype=np.uint16)

    def decode(self, ids) -> str:
        if self.sp is None:
            return bytes(int(i) & 0xFF for i in ids).decode("utf-8", "ignore")
        return self.sp.decode([int(i) for i in ids])

    @staticmethod
    def load(dirpath: str) -> "Tokenizer":
        p = tokenizer_file(dirpath)
        if p is not None:
            try:
                import sentencepiece as spm
                return Tokenizer(spm.SentencePieceProcessor(model_file=str(p)))
            except ImportError:
                raise SystemExit(
                    f"[tokenizer] {p} existe mas o pacote `sentencepiece` não está instalado — "
                    "instale-o (pip install sentencepiece); cair para byte-level corromperia "
                    "bpb/decodificação de um corpus tokenizado com SPM")
        return Tokenizer(None)


def train_tokenizer(texts, vocab_size: int, out: Path) -> Tokenizer:
    out.mkdir(parents=True, exist_ok=True)
    try:
        import sentencepiece as spm
    except ImportError:
        print("[tokenizer] sentencepiece ausente -> byte-level (vocab efetivo 256)")
        save_json({"type": "byte", "vocab_size": 256}, out / "tokenizer.json")
        return Tokenizer(None)
    tmp = out / "sample.txt"
    with open(tmp, "w", encoding="utf-8") as fh:
        for t in texts:
            fh.write(t.replace("\n", " ") + "\n")
    spm.SentencePieceTrainer.train(
        input=str(tmp), model_prefix=str(out / "tokenizer"), vocab_size=vocab_size,
        model_type="bpe", character_coverage=0.9995, bos_id=1, eos_id=2, unk_id=0, pad_id=3,
        num_threads=os.cpu_count() or 1,
    )
    tmp.unlink(missing_ok=True)
    return Tokenizer.load(str(out))


# ======================================================================================
# k-means hierárquico (numpy, sem faiss)
# ======================================================================================

def _sqdist(x: np.ndarray, c: np.ndarray, chunk: int = 4096) -> np.ndarray:
    out = np.empty((len(x), len(c)), dtype=np.float32)
    cn = (c ** 2).sum(1)
    for i in range(0, len(x), chunk):
        xb = x[i:i + chunk]
        out[i:i + chunk] = (xb ** 2).sum(1)[:, None] - 2.0 * xb @ c.T + cn[None, :]
    return out


def kmeans(x: np.ndarray, k: int, iters: int = 12, seed: int = 0) -> np.ndarray:
    """Lloyd + init k-means++: devolve centroides [k, dim]."""
    n = len(x)
    k = max(1, min(k, n))
    rng = np.random.default_rng(seed)
    c = [x[rng.integers(n)]]
    for _ in range(1, k):
        d = np.maximum(_sqdist(x, np.stack(c)).min(1), 0.0)
        s = d.sum()
        p = d / s if s > 1e-12 else None
        c.append(x[rng.choice(n, p=p)])
    c = np.stack(c).astype(np.float32)
    for _ in range(iters):
        a = _sqdist(x, c).argmin(1)
        for j in range(k):
            m = a == j
            if m.any():
                c[j] = x[m].mean(0)
    return c


def build_tree(E: np.ndarray, k: int, levels: int, iters: int, seed: int):
    """
    Árvore do paper: nível 1 com k clusters; cada cluster pai é subdividido em k filhos.
    Devolve (assign [n, levels] com ids globais, lista de centroides por nível).
    """
    n, dim = E.shape
    k = max(1, min(k, n))
    assign = np.zeros((n, levels), dtype=np.int64)
    centroids = []
    C = kmeans(E, k, iters, seed)
    centroids.append(C)
    assign[:, 0] = _sqdist(E, C).argmin(1)
    for l in range(2, levels + 1):
        parent = assign[:, l - 2]
        Cl = np.zeros((k ** l, dim), dtype=np.float32)
        for p in range(k ** (l - 1)):
            m = parent == p
            if m.sum() < 2:
                Cl[p * k:(p + 1) * k] = centroids[-1][p]
                continue
            Cp = kmeans(E[m], k, iters, seed + l)
            if len(Cp) < k:
                Cp = np.concatenate([Cp, np.repeat(Cp[-1:], k - len(Cp), axis=0)])
            Cl[p * k:(p + 1) * k] = Cp
            assign[m, l - 1] = p * k + _sqdist(E[m], Cp).argmin(1)
        centroids.append(Cl)
    return assign, centroids


def traverse(e: np.ndarray, centroids: list, k: int) -> int:
    """Travessia gulosa O(p·k) do paper: devolve o id global da folha."""
    gid = 0
    for C in centroids:
        child = C[gid * k:(gid + 1) * k]
        gid = gid * k + int(_sqdist(e[None, :], child)[0].argmin())
    return gid


def unflatten_path(leaf_key: int, k: int, levels: int) -> list:
    if k < 1 or levels < 1:
        raise ValueError("k and levels must be positive")
    leaf_key = int(leaf_key)
    if not 0 <= leaf_key < k ** levels:
        raise ValueError(f"leaf_key must be in [0, {k ** levels})")
    digits = [0] * levels
    x = leaf_key
    for l in range(levels - 1, -1, -1):
        digits[l] = x % k
        x //= k
    path = []
    node_id = 0
    for digit in digits:
        node_id = node_id * k + digit
        path.append(node_id)
    return path


# ======================================================================================
# Embedder
# ======================================================================================

def hash_embed(text: str, dim: int = 384) -> np.ndarray:
    """Embedder determinístico, só para smoke test (não usar em run real)."""
    v = np.zeros(dim, dtype=np.float32)
    for w in text.lower().split():
        v[(hash(w) & 0x7FFFFFFF) % dim] += 1.0
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


class Embedder:
    def __init__(self, kind: str = "minilm", dim: int = 384):
        self.kind, self.model = kind, None
        if kind == "hash":
            self.dim = dim
            return
        try:
            from sentence_transformers import SentenceTransformer
            name = "all-MiniLM-L6-v2" if kind == "minilm" else kind
            self.model = SentenceTransformer(name)
            self.dim = self.model.get_sentence_embedding_dimension()
            print(f"[embedder] SentenceTransformer({name}) dim={self.dim}")
        except Exception as exc:  # noqa: BLE001
            raise SystemExit(f"[embedder] '{kind}' indisponível ({exc}). "
                             "Instale sentence-transformers ou use --embedder hash.")

    def encode(self, texts: list) -> np.ndarray:
        if self.model is None:
            return np.stack([hash_embed(t, self.dim) for t in texts])
        return np.asarray(self.model.encode(texts, normalize_embeddings=True,
                                            batch_size=128, show_progress_bar=False),
                          dtype=np.float32)


# ======================================================================================
# Modelo
# ======================================================================================

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        return self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)


def rope_tables(seq_len: int, head_dim: int, theta: float, device, dtype):
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    freqs = torch.outer(torch.arange(seq_len, device=device, dtype=torch.float32), inv)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos().to(dtype)[None, :, None, :], emb.sin().to(dtype)[None, :, None, :]


def rotate_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        d, hd = cfg.d_model, cfg.head_dim
        self.wq = nn.Linear(d, cfg.n_heads * hd, bias=False)
        self.wk = nn.Linear(d, cfg.n_kv_heads * hd, bias=False)
        self.wv = nn.Linear(d, cfg.n_kv_heads * hd, bias=False)
        self.wo = nn.Linear(cfg.n_heads * hd, d, bias=False)

    def forward(self, x, cos, sin):
        B, T, _ = x.shape
        hd, nh, nkv = self.cfg.head_dim, self.cfg.n_heads, self.cfg.n_kv_heads
        q = self.wq(x).view(B, T, nh, hd)
        k = self.wk(x).view(B, T, nkv, hd)
        v = self.wv(x).view(B, T, nkv, hd)
        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin
        if nkv != nh:
            k = k.repeat_interleave(nh // nkv, dim=2)
            v = v.repeat_interleave(nh // nkv, dim=2)
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))          # [B,H,T,hd]
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.wo(o.transpose(1, 2).reshape(B, T, nh * hd))


class SwiGLU(nn.Module):
    """FFN do paper com as memórias FFN-Mem concatenadas na dim interna (Fig. 18)."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d, f = cfg.d_model, cfg.d_ff
        self.w_gate = nn.Linear(d, f, bias=False)
        self.w_up = nn.Linear(d, f, bias=False)
        self.w_down = nn.Linear(f, d, bias=False)

    def forward(self, x, mems=None):
        h = F.silu(self.w_gate(x)) * self.w_up(x)
        out = self.w_down(h)
        if mems:
            # mems: lista de níveis; cada nível contribui com r_l unidades internas (Fig. 18)
            for m in mems:
                hm = F.silu(x @ m["g"].t()) * (x @ m["u"].t())
                out = out + hm @ m["d"].t()
        return out


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n1 = RMSNorm(cfg.d_model, cfg.rms_eps)
        self.attn = Attention(cfg)
        self.n2 = RMSNorm(cfg.d_model, cfg.rms_eps)
        self.ffn = SwiGLU(cfg)
        self.ple_proj = nn.Linear(cfg.ple_dim, cfg.d_model, bias=False) if cfg.ple_dim else None

    def forward(self, x, cos, sin, mems=None, ple=None):
        if ple is not None and self.ple_proj is not None:
            x = x + self.ple_proj(ple)
        x = x + self.attn(self.n1(x), cos, sin)
        x = x + self.ffn(self.n2(x), mems)
        return x


class TinyLM(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.norm_f = RMSNorm(cfg.d_model, cfg.rms_eps)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.head.weight = self.embed.weight                 # amarrado (paper: tied)
        self.ple_table = nn.Parameter(
            torch.randn(cfg.vocab_size, cfg.n_layers, cfg.ple_dim) * 0.02
        ) if cfg.ple_dim else None
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx, mems=None):
        B, T = idx.shape
        x = self.embed(idx)
        cos, sin = rope_tables(T, self.cfg.head_dim, self.cfg.rope_theta, idx.device, x.dtype)
        for i, blk in enumerate(self.blocks):
            ple = self.ple_table[idx, i] if self.ple_table is not None else None
            x = blk(x, cos, sin, None if mems is None else mems[i], ple)
        return self.norm_f(x)

    def logits(self, hidden):
        return hidden @ self.head.weight.t()


def lm_loss(hidden, targets, head_weight, chunk: int = 2048) -> torch.Tensor:
    """Cross-entropy em chunks, ignorando alvos marcados como padding (-100)."""
    hf = hidden.reshape(-1, hidden.size(-1))
    tf = targets.reshape(-1)
    total, count = 0.0, 0
    for i in range(0, hf.size(0), chunk):
        logits = hf[i:i + chunk] @ head_weight.t()
        chunk_targets = tf[i:i + chunk]
        total = total + F.cross_entropy(
            logits.float(), chunk_targets, reduction="sum", ignore_index=-100
        )
        count += int((chunk_targets != -100).sum().item())
    return total / max(count, 1)


# ======================================================================================
# Banco de memórias esparso
# ======================================================================================

class SparseBank:
    """
    Banco FFN-Mem fora do grafo autograd: guarda os blocos como tensores crus, entrega
    ao forward só os blocos buscados (folhas diferenciáveis) e aplica AdamW apenas nas
    linhas que receberam gradiente — é o gradiente esparso que o paper explora.
    """

    def __init__(self, cfg: ModelConfig, mem: MemConfig, device, dtype=torch.float32, seed: int = 0):
        self.cfg, self.mem, self.device = cfg, mem, torch.device(device)
        self.d = cfg.d_model
        self.levels = []
        L = cfg.n_layers
        g = torch.Generator().manual_seed(seed)
        for l in range(1, mem.levels + 1):
            r = mem.r[l - 1]
            if r == 0:
                self.levels.append(None)
                continue
            nb = mem.k ** l
            per_layer = 3 * r * self.d                     # c0·r_l = 3·L·d·r_l por bloco
            buf = torch.zeros(nb, L * per_layer, dtype=dtype)
            # gate/up: normal truncada; down: zeros -> memória sem efeito no init (App. I)
            buf.view(nb, L, per_layer)[:, :, : 2 * r * self.d] = \
                torch.empty(nb, L, 2 * r * self.d, dtype=dtype).normal_(0, 0.02, generator=g)
            self.levels.append(buf.to(self.device))
        self.state = [dict() for _ in range(mem.levels)]      # block_id -> [m, v, t]
        self.touched = 0
        self.updates_by_level = [0 for _ in range(mem.levels)]
        self.touched_blocks_by_level = [set() for _ in range(mem.levels)]

    def split(self, w, level: int):
        r, d = self.mem.r[level - 1], self.d
        return (w[: r * d].view(r, d), w[r * d: 2 * r * d].view(r, d), w[2 * r * d:].view(d, r))

    def fetch(self, path):
        """path contém o índice global do prefixo da folha em cada nível."""
        if len(path) != self.mem.levels:
            raise ValueError(f"path precisa conter {self.mem.levels} índices")
        out = []
        for l in range(self.mem.levels):
            buf = self.levels[l]
            if buf is None:
                out.append(None)
                continue
            idx = int(path[l])
            if not 0 <= idx < buf.shape[0]:
                raise IndexError(f"índice {idx} fora do nível {l + 1} ({buf.shape[0]} blocos)")
            w = buf[idx].detach().clone().requires_grad_(True)
            w._block_id = idx                              # type: ignore[attr-defined]
            out.append({"w": w, "idx": idx, "level": l + 1})
        return out

    def to_device(self, mems, device):
        """
        Fatia cada bloco em (gate, up, down) por camada — o bloco de um nível contém
        c0·r_l = 3·L·d·r_l parâmetros, isto é, memória para todas as L camadas — e move
        para o device do modelo preservando o grafo.
        """
        L = self.cfg.n_layers
        out = [[] for _ in range(L)]
        for m in mems:
            if m is None:
                continue
            lv = m["level"]
            r, d = self.mem.r[lv - 1], self.d
            block = m["w"].view(L, 3 * r * d)
            for i in range(L):
                g, u, dn = self.split(block[i], lv)
                out[i].append({"g": g.to(device), "u": u.to(device), "d": dn.to(device)})
        return out

    def step(self, microbatch_mems, lr: float, betas=(0.9, 0.95),
             eps: float = 1e-8, wd: float = 0.0):
        grads = {}
        for mems in microbatch_mems:
            for l, m in enumerate(mems):
                if m is None or m["w"].grad is None:
                    continue
                key = (l, m["idx"])
                grad = m["w"].grad.detach().float()
                if key in grads:
                    grads[key].add_(grad)
                else:
                    grads[key] = grad.clone()

        b1, b2 = betas
        for (l, idx), grad in grads.items():
            st = self.state[l].get(idx)
            if st is None:
                st = [torch.zeros_like(grad), torch.zeros_like(grad), 0]
            st[0].mul_(b1).add_(grad, alpha=1 - b1)
            st[1].mul_(b2).addcmul_(grad, grad, value=1 - b2)
            st[2] += 1
            m_hat = st[0] / (1 - b1 ** st[2])
            v_hat = st[1] / (1 - b2 ** st[2])
            row = self.levels[l][idx].clone().float()
            if wd:
                row.mul_(1 - lr * wd)
            row.addcdiv_(m_hat, v_hat.sqrt().add_(eps), value=-lr)
            self.levels[l].index_copy_(0, torch.tensor([idx], device=self.device),
                                       row.to(self.levels[l].dtype).unsqueeze(0))
            self.state[l][idx] = st
            self.touched += 1
            self.updates_by_level[l] += 1
            self.touched_blocks_by_level[l].add(idx)

    def num_params(self) -> int:
        return sum(0 if b is None else b.numel() for b in self.levels)

    def save(self, out: Path):
        out.mkdir(parents=True, exist_ok=True)
        for l, buf in enumerate(self.levels):
            if buf is not None:
                torch.save({"level": l + 1, "r": self.mem.r[l], "k": self.mem.k, "blocks": buf.cpu()},
                           out / f"bank_l{l + 1}.pt")
        save_json({"k": self.mem.k, "levels": self.mem.levels, "r": self.mem.r,
                   "bank_params": self.mem.bank_size(self.cfg.c0),
                   "fetch_params": self.mem.fetch_size(self.cfg.c0),
                   "updates": self.touched,
                   "block_update_events": self.touched,
                   "updates_by_level": self.updates_by_level,
                   "unique_blocks_touched": sum(map(len, self.touched_blocks_by_level)),
                   "unique_blocks_touched_by_level":
                       [len(blocks) for blocks in self.touched_blocks_by_level]},
                  out / "bank.json")


# ======================================================================================
# Dados
# ======================================================================================

class DocStore:
    """Shard de tokens + índice de documentos com split treino/validação.

    O split é uma permutação determinística das linhas de `docs.npy`, semeada por
    `split_seed` (gravada no manifesto pelo `prepare`). Assim nenhum documento de
    validação é visto pelo treino da âncora nem pelo co-treino do banco, sem precisar
    reescrever `tokens.bin`.
    """

    def __init__(self, root: str):
        root = Path(root)
        man = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        self.root = root
        self.ctx = man["ctx"]
        self.vocab_size = man["vocab_size"]
        self.tokens = np.memmap(root / "tokens.bin", dtype=np.uint16, mode="r")
        self.docs = np.load(root / "docs.npy")               # [n, 3] = (start, len, leaf)
        self.n_docs = len(self.docs)
        self.val_frac = float(man.get("val_frac", 0.0) or 0.0)
        self.split_seed = int(man.get("split_seed", 0) or 0)
        n_val = int(man.get("n_val_docs", -1))
        if n_val < 0:
            n_val = int(round(self.val_frac * self.n_docs))
        self.n_val_docs = min(max(n_val, 0), self.n_docs)
        if self.n_val_docs:
            perm = np.random.default_rng(self.split_seed).permutation(self.n_docs)
            self.val_idx = np.sort(perm[: self.n_val_docs]).astype(np.int64)
            mask = np.ones(self.n_docs, dtype=bool)
            mask[self.val_idx] = False
            self.train_idx = np.nonzero(mask)[0].astype(np.int64)
        else:
            self.val_idx = np.empty(0, dtype=np.int64)
            self.train_idx = np.arange(self.n_docs, dtype=np.int64)
        self._split_cache = {}

    @property
    def has_val(self) -> bool:
        return self.n_val_docs > 0

    def split_size(self, split: str = "val") -> int:
        return self.n_val_docs if split == "val" else len(self.train_idx)

    def _index(self, split: str):
        """(linhas de docs, ids de folha, início e contagem por folha, folhas usáveis)."""
        if split in self._split_cache:
            return self._split_cache[split]
        if split == "val" and not self.has_val:
            raise ValueError("este shard não tem documentos de validação")
        idx = self.val_idx if split == "val" else self.train_idx
        if len(idx) == 0:
            raise ValueError(f"split '{split}' vazio")
        key = self.docs[idx, 2].astype(np.int64)
        order = np.argsort(key, kind="stable")
        leaf_ids, starts, counts = np.unique(key[order], return_index=True, return_counts=True)
        data = (idx[order], leaf_ids, starts, counts, np.nonzero(counts >= 1)[0])
        self._split_cache[split] = data
        return data

    def _pack(self, picks, rng):
        x = np.full((len(picks), self.ctx + 1), 3, dtype=np.int64)
        lengths = np.empty(len(picks), dtype=np.int64)
        for j, di in enumerate(picks):
            s, ln = int(self.docs[di, 0]), int(self.docs[di, 1])
            take = min(ln, self.ctx + 1)
            start = int(rng.integers(0, ln - take + 1)) if ln > take else 0
            x[j, :take] = self.tokens[s + start:s + start + take]
            lengths[j] = take
        return torch.from_numpy(x), torch.from_numpy(lengths)

    @staticmethod
    def targets(x, lengths):
        targets = x[:, 1:].clone()
        positions = torch.arange(targets.size(1), device=x.device).unsqueeze(0)
        valid = (lengths.to(x.device) - 1).clamp_min(0).unsqueeze(1)
        return targets.masked_fill(positions >= valid, -100)

    def sample_from_leaf(self, batch: int, rng, leaf: int | None = None,
                         split: str = "train", replace: bool = True):
        rows, leaf_ids, starts, counts, usable = self._index(split)
        if leaf is None:
            li = int(leaf_ids[rng.choice(usable)])
        else:
            li = int(leaf)
            pos = int(np.searchsorted(leaf_ids, li))
            if pos >= len(leaf_ids) or int(leaf_ids[pos]) != li:
                raise KeyError(f"folha {li} não existe no split '{split}'")
        pos = int(np.searchsorted(leaf_ids, li))
        start, cnt = int(starts[pos]), int(counts[pos])
        if replace:
            picks = rows[start + rng.integers(0, cnt, size=batch)]
        else:                                  # validação: sem repetir documento no lote
            n = min(batch, cnt)
            picks = rows[start + rng.choice(cnt, size=n, replace=False)]
        return self._pack(picks, rng), li

    def sample_from_doc(self, batch: int, rng, split: str = "train"):
        """Sorteia um documento (uniforme, como no paper) e amostra o lote na folha dele."""
        idx = self.val_idx if split == "val" else self.train_idx
        di = int(idx[rng.integers(0, len(idx))])
        return self.sample_from_leaf(batch, rng, leaf=int(self.docs[di, 2]), split=split)

    def sample_random(self, batch: int, rng, split: str = "train"):
        idx = self.val_idx if split == "val" else self.train_idx
        return self._pack(idx[rng.integers(0, len(idx), size=batch)], rng)

    def held_out(self, n_batches: int, batch: int, seed: int = 1234):
        if not self.has_val:
            raise RuntimeError("shard sem split de validação — reprocesse com --val-frac > 0")
        rng = np.random.default_rng(seed)
        return [self.sample_random(batch, rng, split="val") for _ in range(n_batches)]


def read_documents(path: Path, limit: int | None = None):
    files = sorted(p for p in Path(path).rglob("*") if p.suffix.lower() in (".txt", ".jsonl", ".json"))
    n = 0
    for f in files:
        with open(f, "r", encoding="utf-8", errors="ignore") as fh:
            if f.suffix.lower() == ".jsonl":
                for line in fh:
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    txt = row.get("text") or row.get("content") or row.get("raw_content") or ""
                    if txt:
                        yield txt
                        n += 1
                        if limit and n >= limit:
                            return
            else:
                buf, size = [], 0
                for line in fh:
                    buf.append(line)
                    size += len(line)
                    if size > 12_000:
                        yield "".join(buf)
                        n += 1
                        buf, size = [], 0
                        if limit and n >= limit:
                            return
                if buf:
                    yield "".join(buf)
                    n += 1
                    if limit and n >= limit:
                        return


def hf_documents(name: str, limit: int | None, split: str = "train", text_key: str = ""):
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError:
        raise SystemExit("pip install datasets  (necessário para --hf-dataset)")
    ds = load_dataset(name, split=split, streaming=True)
    for i, row in enumerate(ds):
        txt = row.get(text_key) if text_key else (
            row.get("text") or row.get("content") or row.get("raw_content") or "")
        if txt:
            yield txt
        if limit and i + 1 >= limit:
            return


# ======================================================================================
# Comandos
# ======================================================================================

def cmd_prepare(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = ModelConfig(vocab_size=args.vocab, d_model=args.d_model, n_layers=args.layers,
                      d_ff=args.d_ff, n_heads=args.heads, n_kv_heads=args.kv_heads,
                      ctx=args.ctx, ple_dim=args.ple_dim)
    mem = MemConfig(k=args.k, levels=args.levels, bank_params=parse_count(args.bank_params))

    def source(limit):
        if args.hf_dataset:
            return hf_documents(args.hf_dataset, limit, text_key=args.text_key)
        if not args.corpus:
            raise SystemExit("informe --corpus <dir> ou --hf-dataset <nome>")
        return read_documents(Path(args.corpus), limit)

    # ---- 1) amostra: tokenizer + árvore
    n_sample = max(args.tokenizer_docs, args.cluster_docs)
    print(f"[prepare] amostrando até {n_sample:,} docs para tokenizer + clustering ...")
    tok_texts, emb_texts = [], []
    for i, txt in enumerate(source(n_sample)):
        if i < args.tokenizer_docs:
            tok_texts.append(txt[:4000])
        if i < args.cluster_docs:
            emb_texts.append(txt[:4000])
    print(f"[prepare] {len(tok_texts):,} docs p/ tokenizer · {len(emb_texts):,} p/ embeddings")
    tok = train_tokenizer(tok_texts, args.vocab, out / "tokenizer")
    cfg.vocab_size = tok.vocab_size
    print(f"[prepare] tokenizer vocab={cfg.vocab_size}")

    emb = Embedder(args.embedder)
    E = emb.encode(emb_texts)
    _, centroids = build_tree(E, args.k, args.levels, args.kmeans_iters, seed=args.seed)
    np.savez(out / "centroids.npz", **{f"l{l + 1}": c for l, c in enumerate(centroids)})
    print(f"[prepare] árvore k={args.k} p={args.levels}: "
          f"{[c.shape[0] for c in centroids]} centróides por nível")

    # ---- 2) passe único: clusteriza + tokeniza + grava
    tokens_fh = open(out / "tokens.bin", "wb")
    docs_meta, pos, n_docs, t0 = [], 0, 0, time.time()
    buf_texts, buf_ids = [], []

    def flush():
        nonlocal pos, n_docs
        if not buf_texts:
            return
        Eb = emb.encode(buf_texts)
        for j, ids in enumerate(buf_ids):
            if len(ids) < 8:
                continue
            leaf = traverse(Eb[j], centroids, args.k)
            tokens_fh.write(ids.tobytes())
            docs_meta.append((pos, len(ids), leaf))
            pos += len(ids)
            n_docs += 1
        buf_texts.clear()
        buf_ids.clear()

    limit = args.max_docs if args.max_docs else None
    for txt in source(limit):
        buf_texts.append(txt[:4000])
        buf_ids.append(tok.encode(txt))
        if len(buf_texts) >= 256:
            flush()
            print(f"[prepare] {n_docs:,} docs · {pos/1e6:.1f} M tokens · {time.time()-t0:.0f}s")
    flush()
    tokens_fh.close()
    np.save(out / "docs.npy", np.asarray(docs_meta, dtype=np.int64))
    n_val = min(n_docs, int(round(args.val_frac * n_docs))) if args.val_frac > 0 else 0
    save_json({"ctx": cfg.ctx, "vocab_size": cfg.vocab_size, "tokens": pos, "docs": n_docs,
               "k": args.k, "levels": len(centroids), "embedder": args.embedder,
               "centroid_dim": int(centroids[0].shape[1]),
               "val_frac": float(args.val_frac), "n_val_docs": n_val,
               "n_train_docs": n_docs - n_val, "split_seed": int(args.split_seed),
               "split": "permutação semeada das linhas de docs.npy; tokenizer e árvore de "
                        "retrieval foram ajustados no prefixo do stream (não supervisionado)"},
              out / "manifest.json")
    save_json({"model": asdict(cfg), "memory": asdict(mem)}, out / "config.json")
    print(f"[prepare] OK: {n_docs:,} docs / {pos/1e6:.1f} M tokens em {out}")
    print(f"[prepare] split: treino={n_docs - n_val:,} docs · validação={n_val:,} docs "
          f"({100*n_val/max(n_docs,1):.1f} %) · split_seed={args.split_seed}")


def build_model(cfg: ModelConfig, device, ckpt: str | None = None):
    """Instancia o modelo; se houver --ckpt, a config gravada nele tem precedência
    (é o que garante que os braços com e sem PLE tenham arquiteturas diferentes)."""
    state = None
    if ckpt:
        state = torch.load(ckpt, map_location=device, weights_only=False)
        saved = state.get("cfg")
        if saved:
            cfg = ModelConfig(**{k: v for k, v in saved.items() if k in ModelConfig.__annotations__})
    model = TinyLM(cfg).to(device)
    if state:
        model.load_state_dict(state["model"])
        print(f"[model] carregado de {ckpt} · ple_dim={cfg.ple_dim}")
    return model, sum(p.numel() for p in model.parameters()), cfg


def cmd_budget(args):
    cfg, mem = config_from_simulator(args.config)
    mem.bank_params = parse_count(args.bank_params)
    mem.r = solve_r(cfg, mem, max_blocks=args.max_blocks, shape=args.r_shape)
    n_core = core_params(cfg)
    fetch, bank = mem.fetch_size(cfg.c0), mem.bank_size(cfg.c0)
    print(f"âncora (runtime) : {human(n_core)} params  (core + cabeçote amarrado)")
    print(f"tabela PLE       : {human(ple_table_params(cfg))} params")
    print(f"c0 = 3·L·d       : {cfg.c0}")
    print(f"hierarquia       : k={mem.k}  p={mem.levels}  r={mem.r[:mem.levels]}")
    print(f"|W|              : {human(bank)} params  ({bank*0.5/1e6:.0f} MB @4-bit)")
    print(f"|R(x;W)|         : {human(fetch)} params  ({100*fetch/n_core:.1f}% da âncora, "
          f"{fetch*0.5/1e6:.2f} MB @4-bit)")
    print(f"banco/fetch      : {bank/max(fetch,1):.0f}x")
    print("blocos           : " + " · ".join(
        f"L{l+1}: {mem.k**(l+1)} × {human(cfg.c0*mem.r[l])}"
        for l in range(mem.levels) if mem.r[l]))


def cmd_anchor(args):
    cfg, _ = config_from_simulator(args.config)
    cfg = apply_arm(cfg, args.arm, args.arm_ple_dim)
    device = torch.device(args.device)
    seed_all(args.seed)
    model, n, cfg = build_model(cfg, device, args.init)
    store = DocStore(args.data)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = Logger(out / "metrics.jsonl")
    write_run_meta(out, phase="anchor", arm=args.arm, ple_dim=cfg.ple_dim, seed=args.seed,
                   tokens=args.tokens, params=n,
                   batch=args.batch, accum=args.accum, lr=args.lr, warmup=args.warmup,
                   n_train_docs=store.split_size("train"), n_val_docs=store.n_val_docs,
                   split_seed=store.split_seed,
                   ple_flash_mb=round(ple_flash_mb(cfg), 3), config=asdict(cfg))
    print(f"[data] {store.n_docs:,} docs · treino={store.split_size('train'):,} · "
          f"validação={store.n_val_docs:,} (split_seed={store.split_seed})")
    if cfg.ple_dim:
        print(f"[arm] PLE ligado: ple_dim={cfg.ple_dim} · tabela "
              f"{human(ple_table_params(cfg))} params = {ple_flash_mb(cfg):.1f} MB @4-bit na flash")
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=args.lr, betas=(0.9, 0.95), weight_decay=0.05)
    total = parse_count(args.tokens)
    train_lengths = np.minimum(store.docs[store.train_idx, 1], cfg.ctx + 1) - 1
    tokens_per_sample = max(float(train_lengths.mean()), 1.0)
    per_step = args.batch * args.accum * tokens_per_sample
    steps = max(1, math.ceil(total / per_step))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, args.warmup)) *
        (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps)))))
    rng = np.random.default_rng(args.seed)
    print(f"[anchor] {human(n)} params · {steps:,} steps · {human(total)} tokens · "
          f"batch {args.batch}x{args.accum}x{cfg.ctx} em {device}")

    start_step, seen, t0 = 0, 0, time.time()
    resume_path = out / "last.pt"
    if args.resume and resume_path.exists():
        st = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        start_step = int(st.get("step", 0))
        seen = int(st.get("tokens", 0))
        rng.bit_generator.state = st["rng"]
        torch.set_rng_state(st["torch_rng"].cpu().to(torch.uint8))
        if torch.cuda.is_available() and "cuda_rng" in st:
            torch.cuda.set_rng_state(st["cuda_rng"].cpu().to(torch.uint8), device)
        if int(st.get("steps", steps)) != steps:
            print(f"[anchor] AVISO: o checkpoint foi treinado para {st['steps']:,} steps e "
                  f"agora o orçamento é {steps:,} — o scheduler coseno não é contínuo")
        print(f"[anchor] retomando de {resume_path} no step {start_step:,} "
              f"({human(seen)} tokens já vistos)")
        write_run_meta(out, phase="anchor", arm=args.arm, ple_dim=cfg.ple_dim, seed=args.seed,
                       tokens=args.tokens, params=n,
                       batch=args.batch, accum=args.accum, lr=args.lr, warmup=args.warmup,
                       n_train_docs=store.split_size("train"), n_val_docs=store.n_val_docs,
                       split_seed=store.split_seed, resumed_at_step=start_step,
                       ple_flash_mb=round(ple_flash_mb(cfg), 3), config=asdict(cfg))

    def save_state(path: Path, next_step: int) -> None:
        """`next_step` = primeiro passo a executar ao retomar (o passo gravado já terminou)."""
        tmp = path.with_name(path.name + ".tmp")
        torch.save({"model": model.state_dict(), "cfg": asdict(cfg), "step": next_step,
                    "steps": steps, "tokens": seen, "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "rng": rng.bit_generator.state,
                    "torch_rng": torch.get_rng_state(),
                    **({"cuda_rng": torch.cuda.get_rng_state(device)}
                       if torch.cuda.is_available() else {})}, tmp)
        os.replace(tmp, path)

    model.train()
    last_ckpt = start_step
    step = start_step
    while seen < total:
        opt.zero_grad(set_to_none=True)
        acc = 0.0
        microbatches = [store.sample_random(args.batch, rng) for _ in range(args.accum)]
        valid_tokens = sum(int((lengths - 1).clamp_min(0).sum())
                           for _, lengths in microbatches)
        if valid_tokens == 0:
            raise RuntimeError("o lote de treino não contém alvos válidos")
        for x, lengths in microbatches:
            x = x.to(device)
            targets = store.targets(x, lengths)
            loss = lm_loss(model(x[:, :-1]), targets, model.head.weight)
            micro_tokens = int((targets != -100).sum().item())
            weight = micro_tokens / valid_tokens
            if micro_tokens:
                (loss * weight).backward()
            acc += loss.item() * weight
        seen += valid_tokens
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % args.log_every == 0:
            log.log(phase="anchor", step=step, loss=round(acc, 4),
                    lr=round(sched.get_last_lr()[0], 6), tokens=seen,
                    tok_s=round(seen / max(time.time() - t0, 1e-9)))
        if args.save_every and step and step % args.save_every == 0:
            torch.save({"model": model.state_dict(), "cfg": asdict(cfg), "step": step},
                       out / f"step{step}.pt")
        if args.ckpt_every and step and step % args.ckpt_every == 0:
            save_state(resume_path, step + 1)
            last_ckpt = step
        step += 1
    save_state(resume_path, step)
    torch.save({"model": model.state_dict(), "cfg": asdict(cfg), "step": step}, out / "final.pt")
    print(f"[anchor] salvo em {out / 'final.pt'} (checkpoint retomável em {resume_path}, "
          f"último passo concluído: {max(last_ckpt, step - 1)})")


def cmd_memory(args):
    cfg, mem = config_from_simulator(args.config)
    cfg = apply_arm(cfg, args.arm, args.arm_ple_dim)
    mem.bank_params = parse_count(args.bank_params)
    mem.r = solve_r(cfg, mem, max_blocks=args.max_blocks, shape=args.r_shape)
    device = torch.device(args.device)
    seed_all(args.seed)
    model, n_anchor, cfg = build_model(cfg, device, args.anchor)
    if args.freeze_anchor:
        for p in model.parameters():
            p.requires_grad_(False)
        model.eval()
    bank = SparseBank(cfg, mem, args.bank_device, seed=args.seed)
    store = DocStore(args.data)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = Logger(out / "metrics.jsonl")
    print(f"[data] {store.n_docs:,} docs · treino={store.split_size('train'):,} · "
          f"validação={store.n_val_docs:,} (split_seed={store.split_seed})")
    write_run_meta(out, phase="memory", arm=args.arm, ple_dim=cfg.ple_dim, seed=args.seed,
                   tokens=args.tokens, params=n_anchor, freeze_anchor=args.freeze_anchor,
                   batch=args.batch, accum=args.accum, lr_anchor=args.lr_anchor,
                   lr_bank=args.lr_bank, r_shape=args.r_shape,
                   n_train_docs=store.split_size("train"), n_val_docs=store.n_val_docs,
                   split_seed=store.split_seed,
                   bank_params=mem.bank_size(cfg.c0), fetch_params=mem.fetch_size(cfg.c0),
                   r=mem.r, k=mem.k, levels=mem.levels,
                   ple_flash_mb=round(ple_flash_mb(cfg), 3), config=asdict(cfg))

    fetch = mem.fetch_size(cfg.c0)
    print(f"[memory] c0={cfg.c0} · k={mem.k} p={mem.levels} r={mem.r[:mem.levels]}")
    print(f"[memory] |W|={human(mem.bank_size(cfg.c0))} params · |R|={human(fetch)} "
          f"({100*fetch/max(n_anchor,1):.1f}% da âncora) · banco em {args.bank_device}")
    print(f"[memory] âncora {human(n_anchor)} params · congelada={args.freeze_anchor}")

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr_anchor, betas=(0.9, 0.95), weight_decay=0.0) \
        if trainable else None
    total = parse_count(args.tokens)
    rng = np.random.default_rng(args.seed)
    t0, seen, mems, leaf, path = time.time(), 0, None, 0, []
    step = 0
    while seen < total:
        if opt is not None:
            opt.zero_grad(set_to_none=True)
        acc = 0.0
        microbatches = []
        valid_tokens = 0
        for _ in range(args.accum):
            if args.leaf_sampling == "leaf":
                (x, lengths), leaf = store.sample_from_leaf(args.batch, rng)
            else:
                (x, lengths), leaf = store.sample_from_doc(args.batch, rng)
            path = unflatten_path(leaf, mem.k, mem.levels)
            mems = bank.fetch(path)                       # blocos crus (bank_device)
            microbatches.append((x, lengths, mems))
            valid_tokens += int((lengths - 1).clamp_min(0).sum())
        if valid_tokens == 0:
            raise RuntimeError("o lote de treino não contém alvos válidos")
        for x, lengths, mems in microbatches:
            x = x.to(device)
            targets = store.targets(x, lengths)
            hidden = model(x[:, :-1], bank.to_device(mems, device))
            loss = lm_loss(hidden, targets, model.head.weight)
            micro_tokens = int((targets != -100).sum().item())
            weight = micro_tokens / valid_tokens
            if micro_tokens:
                (loss * weight).backward()
            acc += loss.item() * weight
        if opt is not None:
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
        bank.step([mems for _, _, mems in microbatches],
                  lr=args.lr_bank, betas=(0.9, 0.95), wd=0.0)
        seen += valid_tokens
        if step % args.log_every == 0:
            log.log(phase="memory", step=step, loss=round(acc, 4), leaf=int(leaf), path=path,
                    block_update_events=bank.touched,
                    block_update_events_by_level=bank.updates_by_level,
                    unique_blocks_touched=sum(map(len, bank.touched_blocks_by_level)),
                    unique_blocks_touched_by_level=[
                        len(blocks) for blocks in bank.touched_blocks_by_level
                    ],
                    tokens=seen,
                    tok_s=round(seen / max(time.time() - t0, 1e-9)))
        if args.save_every and step and step % args.save_every == 0:
            bank.save(out / f"bank_step{step}")
            torch.save({"model": model.state_dict(), "cfg": asdict(cfg)}, out / f"model_step{step}.pt")
        step += 1
    bank.save(out / "bank")
    torch.save({"model": model.state_dict(), "cfg": asdict(cfg), "mem": asdict(mem)}, out / "final.pt")
    print(f"[memory] salvo em {out}")


def load_bank(dirpath: str, cfg: ModelConfig, device) -> tuple:
    """Reconstrói o SparseBank a partir de um diretório salvo por SparseBank.save()."""
    meta = json.loads((Path(dirpath) / "bank.json").read_text(encoding="utf-8"))
    mem = MemConfig(k=meta["k"], levels=meta["levels"], r=list(meta["r"]),
                    bank_params=meta.get("bank_params", 0))
    bank = SparseBank(cfg, mem, torch.device("cpu"))
    for l in range(1, mem.levels + 1):
        f = Path(dirpath) / f"bank_l{l}.pt"
        if f.exists():
            bank.levels[l - 1] = torch.load(f, map_location="cpu", weights_only=False)["blocks"]
    print(f"[bank] carregado de {dirpath}: " +
          ", ".join(f"L{l+1}:{bank.levels[l].shape[0]} blocos" for l in range(mem.levels)
                    if bank.levels[l] is not None))
    return bank, mem


@torch.no_grad()
def cmd_eval(args):
    cfg, _ = config_from_simulator(args.config)
    device = torch.device(args.device)
    model, n, cfg = build_model(cfg, device, args.ckpt)
    model.eval()
    store = DocStore(args.data)
    bank, mem = (load_bank(args.bank, cfg, device) if args.bank else (None, None))
    rng = np.random.default_rng(args.seed)
    tok = Tokenizer.load(args.data) if (args.bpb or args.atomic) else None

    split = args.split
    if split == "auto":
        split = "val" if store.has_val else "train"
        if not store.has_val:
            print("[eval] AVISO: shard sem split de validação — avaliando no TREINO "
                  "(reprocesse com --val-frac > 0 para um held-out real)")
    elif split == "val" and not store.has_val:
        raise SystemExit("--split val pedido, mas o shard não tem documentos de validação")
    print(f"[eval] split={split} · {store.split_size(split):,} docs")
    total_bytes = 0

    tot, cnt = 0.0, 0
    for _ in range(args.ppl_batches):
        if bank is not None or args.leaf_sampling:
            (x, lengths), leaf = store.sample_from_leaf(
                args.batch, rng, split=split, replace=False
            )
            if bank is not None:
                path = unflatten_path(leaf, mem.k, mem.levels)
                mems = bank.to_device(bank.fetch(path), device)
            else:
                mems = None
        else:
            (x, lengths), mems = store.sample_random(args.batch, rng, split=split), None
        if tok is not None:
            for row, length in zip(x.numpy(), lengths.numpy()):
                total_bytes += len(tok.decode(row[1:int(length)]).encode("utf-8"))
        x = x.to(device)
        targets = store.targets(x, lengths)
        loss = lm_loss(model(x[:, :-1], mems), targets, model.head.weight)
        valid_tokens = int((targets != -100).sum().item())
        tot += loss.item() * valid_tokens
        cnt += valid_tokens
    mean_nats = tot / max(cnt, 1)
    ppl = math.exp(min(mean_nats, 50))
    tag = "+memórias" if bank is not None else "sem memórias"
    msg = f"[eval] params={human(n)} · {tag} · split={split} · ppl={ppl:.3f}"
    result = {"ppl": ppl, "params": n, "with_bank": bank is not None, "split": split,
              "mean_nats": mean_nats, "tokens": cnt}
    if args.bpb and total_bytes:
        bpb = mean_nats / math.log(2) * cnt / total_bytes
        result["bpb"] = bpb
        msg += f" · bpb={bpb:.4f}"
    print(msg)
    if args.atomic:
        tok = Tokenizer.load(args.data)
        at = eval_atomic(model, cfg, tok, device, args.data, bank, mem, device,
                         max_new=args.atomic_max_new)
        result["atomic_em"] = at["em"]
        result["atomic_fc"] = at["forced_choice"]
        result["atomic_examples"] = at["examples"]
        print(f"[eval] nº atômico ({at['n_elements']} elementos) · "
              f"EM geração={at['em']*100:.1f}% · escolha forçada (log-prob da sequência)="
              f"{at['forced_choice']*100:.1f}%")
    if args.out:
        save_json(result, Path(args.out) / "eval.json")
    return result


ELEMENTS = """Hydrogen Helium Lithium Beryllium Boron Carbon Nitrogen Oxygen Fluorine Neon Sodium
Magnesium Aluminium Silicon Phosphorus Sulfur Chlorine Argon Potassium Calcium Scandium Titanium
Vanadium Chromium Manganese Iron Cobalt Nickel Copper Zinc Gallium Germanium Arsenic Selenium Bromine
Krypton Rubidium Strontium Yttrium Zirconium Niobium Molybdenum Technetium Ruthenium Rhodium Palladium
Silver Cadmium Indium Tin Antimony Tellurium Iodine Xenon Caesium Barium Lanthanum Cerium Praseodymium
Neodymium Promethium Samarium Europium Gadolinium Terbium Dysprosium Holmium Erbium Thulium Ytterbium
Lutetium Hafnium Tantalum Tungsten Rhenium Osmium Iridium Platinum Gold Mercury Thallium Lead Bismuth
Polonium Astatine Radon Francium Radium Actinium Thorium Protactinium Uranium Neptunium Plutonium
Americium Curium Berkelium Californium Einsteinium Fermium Mendelevium Nobelium Lawrencium Rutherfordium
Dubnium Seaborgium Bohrium Hassium Meitnerium Darmstadtium Roentgenium Copernicium Nihonium Flerovium
Moscovium Livermorium Tennessine Oganesson""".split()


def _answer_ids(tok: Tokenizer, prompt: str, answer: str) -> list:
    """Ids só da resposta; tokeniza prompt+resposta porque o BPE pode fundir a junção."""
    full = tok.encode(prompt + answer, add_eos=False)
    n_ctx = len(tok.encode(prompt, add_eos=False))
    return [int(t) for t in full[n_ctx:]]


@torch.no_grad()
def _sequence_logprob(model, prompt_ids: list, candidates: list, mems, device) -> list:
    """Log-prob média por token de cada resposta candidata (um único forward em lote)."""
    seqs = [prompt_ids + c for c in candidates]
    T = max(len(s) for s in seqs)
    X = torch.zeros((len(seqs), T), dtype=torch.long, device=device)
    for j, s in enumerate(seqs):
        X[j, :len(s)] = torch.tensor(s, dtype=torch.long, device=device)
    logp = torch.log_softmax(model.logits(model(X, mems)).float(), dim=-1)
    n = len(prompt_ids)
    out = []
    for j, c in enumerate(candidates):
        rows = logp[j].index_select(0, torch.arange(n - 1, n - 1 + len(c), device=device))
        lp = rows.gather(-1, torch.tensor(c, dtype=torch.long, device=device)[:, None])
        out.append(float(lp.sum()) / len(c))
    return out


def _extract_int(text: str):
    """Primeiro inteiro da continuação gerada; colapsa espaço entre dígitos ("9 2" -> 92)."""
    t = text.strip()
    if t and re.fullmatch(r"[\d\s]+", t):
        t = re.sub(r"\s+", "", t)
    m = re.search(r"\d+", t)
    return int(m.group()) if m else None


@torch.no_grad()
def _greedy_number(model, prompt_ids: list, mems, tok: Tokenizer, device,
                   max_new: int = 8) -> str:
    out = list(prompt_ids)
    for _ in range(max_new):
        x = torch.tensor([out], dtype=torch.long, device=device)
        nxt = int(model.logits(model(x, mems))[0, -1].argmax())
        if nxt == tok.eos:
            break
        out.append(nxt)
    return tok.decode(out[len(prompt_ids):]).strip()


@torch.no_grad()
def eval_atomic(model, cfg: ModelConfig, tok: Tokenizer, device, data_dir: str | None = None,
                bank=None, mem=None, bank_device=None, max_new: int = 8) -> dict:
    """
    Análogo da Fig. 1: acerta o número atômico a partir do nome do elemento.

    A versão anterior comparava só o `argmax` do **primeiro** token com
    `startswith(str(i))`, então nunca poderia acertar números com mais de um token
    (ex.: "92" = "9"+"2") e tinha teto estrutural de ~22 %. Aqui a **sequência de
    dígitos** é pontuada de duas formas:
      em             geração gulosa (até `max_new` tokens) + extração do 1º inteiro —
                     protocolo do paper ("accepted if it matches the atomic number");
      forced_choice  argmax da log-prob média por token entre os 118 números candidatos.
    Se houver banco, as memórias são buscadas pelo texto da pergunta (como no paper).
    """
    centroids, k, emb = None, 0, None
    cpath = Path(data_dir or ".") / "centroids.npz"
    if bank is not None and cpath.exists():
        z = np.load(cpath)
        levels = len(z.files)
        k = int(round(z["l1"].shape[0]))
        centroids = [z[f"l{l + 1}"] for l in range(levels)]
        man = json.loads((Path(data_dir) / "manifest.json").read_text(encoding="utf-8"))
        emb = Embedder(man.get("embedder", "hash"))

    answers = [str(i) for i in range(1, len(ELEMENTS) + 1)]
    hit_gen = hit_fc = 0
    examples = []
    for i, name in enumerate(ELEMENTS, start=1):
        prompt = f"The atomic number of {name} is"
        prompt_ids = [int(t) for t in tok.encode(prompt, add_eos=False)]
        if not prompt_ids:
            continue
        mems = None
        if centroids is not None:
            path = unflatten_path(traverse(emb.encode([prompt])[0], centroids, k), k, mem.levels)
            mems = bank.to_device(bank.fetch(path), device)

        text = _greedy_number(model, prompt_ids, mems, tok, device, max_new)
        pred = _extract_int(text)
        hit_gen += int(pred == i)

        cand = [_answer_ids(tok, prompt, " " + a) or [tok.eos] for a in answers]
        lps = _sequence_logprob(model, prompt_ids, cand, mems, device)
        best = int(answers[int(np.argmax(lps))])
        hit_fc += int(best == i)

        if len(examples) < 6:
            examples.append({"element": name, "gold": i, "gen": text, "pred": pred,
                             "forced": best})

    n = len(ELEMENTS)
    return {"em": hit_gen / n, "forced_choice": hit_fc / n, "n_elements": n,
            "max_new_tokens": max_new, "examples": examples}


def quant_int4(w: torch.Tensor, group: int = 64):
    """int4 simétrico por grupo: devolve (nibbles empacotados uint8, escalas fp16)."""
    flat = w.detach().float().reshape(-1)
    pad = (-flat.numel()) % group
    if pad:
        flat = torch.cat([flat, torch.zeros(pad)])
    g = flat.view(-1, group)
    scale = (g.abs().amax(1) / 7.0).clamp_min(1e-8)
    q = torch.clamp(torch.round(g / scale[:, None]), -8, 7).to(torch.int8) + 8
    q8 = q.to(torch.uint8).view(-1, 2)
    packed = (q8[:, 0] + q8[:, 1] * 16).contiguous().to(torch.uint8)
    return packed, scale.to(torch.float16)


def sha256_file(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cmd_export(args):
    cfg, mem = config_from_simulator(args.config)
    model, n, cfg = build_model(cfg, torch.device("cpu"), args.ckpt)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    chunks, index, offset, seen = [], {}, 0, set()

    for name, p in model.named_parameters():
        if id(p) in seen:                                    # pesos amarrados (embed/head)
            continue
        seen.add(id(p))
        packed, scales = quant_int4(p, args.group)
        index[name] = {"offset": offset, "n": int(p.numel()), "group": args.group,
                       "packed_bytes": int(packed.numel()), "shape": list(p.shape)}
        chunks.append(packed.view(torch.uint8))
        chunks.append(scales.view(torch.uint8))
        offset += int(packed.numel()) + int(scales.numel() * 2)

    blob = torch.cat(chunks)
    (out / "model.bin").write_bytes(blob.numpy().tobytes())
    model_sha256 = sha256_file(out / "model.bin")
    save_json({"model": asdict(cfg), "memory": asdict(mem), "index": index,
               "bytes": int(blob.numel()), "params": n,
               "sha256": model_sha256,
               "source_checkpoint_sha256": sha256_file(Path(args.ckpt)),
               "layout": f"int4 simétrico grupo-{args.group}, escalas fp16, nibble baixo primeiro"},
              out / "model_index.json")

    ids = np.array([[1, 5, 9, 12, 20, 4, 7, 11]], dtype=np.int64)
    with torch.no_grad():
        gold = model.logits(model(torch.from_numpy(ids)))[0, -1]
    save_json({"tokens": ids[0].tolist(),
               "logits": [round(float(v), 5) for v in gold[:64].tolist()]}, out / "golden.json")
    print(f"[export] {out/'model.bin'} = {blob.numel()/1e6:.2f} MB · int4 grupo-{args.group} · "
          f"{human(n)} params · golden.json para validar o runtime C")


def cmd_report(args):
    """Monta a tabela comparativa dos braços (lê runs/**/run.json + eval.json)."""
    runs = Path(args.runs)
    metas = sorted(runs.rglob("run.json"))
    if not metas:
        raise SystemExit(f"nenhum run.json em {runs}")
    cards = {"base": "base", "ple": "PLE", "mem": "memória", "ple+mem": "PLE+memória"}
    rows = []
    for m in metas:
        meta = json.loads(m.read_text(encoding="utf-8"))
        cfg = ModelConfig(**{k: v for k, v in meta.get("config", {}).items()
                             if k in ModelConfig.__annotations__})
        mem = MemConfig(k=meta.get("k", 0), levels=meta.get("levels", 0),
                        r=list(meta.get("r", [0, 0, 0, 0])),
                        bank_params=int(meta.get("bank_params", 0)))
        dev = device_estimate(cfg, mem if meta.get("bank_params") else MemConfig(levels=0, k=1, r=[0, 0, 0, 0]))
        ev_path = m.parent / "eval.json"
        ev = json.loads(ev_path.read_text(encoding="utf-8")) if ev_path.exists() else {}
        hz_path = m.parent / "harness.json"
        hz = json.loads(hz_path.read_text(encoding="utf-8")) if hz_path.exists() else {}
        last = None
        mf = m.parent / "metrics.jsonl"
        if mf.exists():
            lines = mf.read_text(encoding="utf-8").strip().splitlines()
            if lines:
                last = json.loads(lines[-1]).get("loss")
        rows.append({"run": str(m.parent), "arm": meta.get("arm") or "custom",
                     "card": cards.get(meta.get("arm") or "", meta.get("arm") or "custom"),
                     "params": meta.get("params", 0), "ple_dim": meta.get("ple_dim", 0),
                     "ple_mb": meta.get("ple_flash_mb", 0.0),
                     "bank": meta.get("bank_params", 0), "fetch": meta.get("fetch_params", 0),
                     "loss": last, "ppl": ev.get("ppl"), "bpb": ev.get("bpb"),
                     "atomic": ev.get("atomic_em"), "atomic_fc": ev.get("atomic_fc"),
                     "split": ev.get("split"),
                     "avg_ck": hz.get("avg_ck"), "avg_sk": hz.get("avg_sk"),
                     "n_ck": (hz.get("n_tasks") or {}).get("ck"),
                     "n_sk": (hz.get("n_tasks") or {}).get("sk"),
                     "exp_ck": (hz.get("n_expected") or {}).get("ck"),
                     "exp_sk": (hz.get("n_expected") or {}).get("sk"), **dev})

    fmt = lambda v, d=2: "—" if v is None else (f"{v:,.{d}f}".replace(",", " "))
    out = ["| braço | split | params | ple_dim | \\|W\\| | fetch | loss treino | ppl (held-out) | bpb "
           "| atômico EM | atômico FC | **Avg-CK** | **Avg-SK** | tok/s | PSRAM | PLE flash |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        atomic = "—" if r["atomic"] is None else f"{r['atomic']*100:.1f}%"
        atomic_fc = "—" if r["atomic_fc"] is None else f"{r['atomic_fc']*100:.1f}%"
        bank = human(r["bank"]) if r["bank"] else "—"
        fetch = human(r["fetch"]) if r["fetch"] else "—"
        ple = f"{r['ple_dim']}" if r["ple_dim"] else "—"
        plemb = f"{fmt(r['ple_mb'], 1)} MB" if r["ple_mb"] else "—"
        ck = "—" if r["avg_ck"] is None else f"{r['avg_ck']:.1f}%"
        sk = "—" if r["avg_sk"] is None else f"{r['avg_sk']:.1f}%"
        n_ck, n_sk = r["n_ck"], r["n_sk"]
        if ck != "—" and n_ck:
            ck += f" ({n_ck}/{r['exp_ck'] or n_ck})"
        if sk != "—" and n_sk:
            sk += f" ({n_sk}/{r['exp_sk'] or n_sk})"
        out.append(f"| {r['card']} | {r['split'] or '—'} | {human(r['params'])} | {ple} | {bank} | "
                   f"{fetch} | {fmt(r['loss'], 3)} | {fmt(r['ppl'], 2)} | {fmt(r['bpb'], 4)} | "
                   f"{atomic} | {atomic_fc} | "
                   f"{ck} | {sk} | {fmt(r['tok_s'], 1)} | {fmt(r['psram_mb'], 2)} MB | {plemb} |")
    table = "\n".join(out)
    print(table)
    if args.out:
        Path(args.out).write_text(table + "\n", encoding="utf-8")
        print(f"\n[eval] tabela salva em {args.out}")


def cmd_card(args):
    """
    Empacota o CARTÃO DE CONHECIMENTO: árvore de centróides + banco quantizado + manifesto.
    O manifesto identifica o model.bin efetivamente exportado e registra se a âncora foi
    congelada durante o treino do banco.
    """
    cfg, _ = config_from_simulator(args.config)
    model_bin = Path(args.model_bin)
    if not model_bin.is_file():
        raise FileNotFoundError(f"modelo int4 implantável não encontrado: {model_bin}")
    model_index_path = model_bin.with_name("model_index.json")
    if not model_index_path.is_file():
        raise FileNotFoundError(f"índice do modelo exportado não encontrado: {model_index_path}")
    model_index = json.loads(model_index_path.read_text(encoding="utf-8"))
    if model_index.get("sha256") != sha256_file(model_bin):
        raise ValueError("model.bin não corresponde ao SHA-256 registrado em model_index.json")
    if model_index.get("source_checkpoint_sha256") != sha256_file(Path(args.ckpt)):
        raise ValueError("--ckpt não corresponde ao checkpoint usado para gerar model.bin")
    if model_index.get("model") != asdict(cfg):
        raise ValueError("a configuração do modelo exportado não corresponde a --config")

    bank_dir = Path(args.bank)
    meta = json.loads((bank_dir / "bank.json").read_text(encoding="utf-8"))
    mem = MemConfig(k=meta["k"], levels=meta["levels"], r=list(meta["r"]),
                    bank_params=meta.get("bank_params", 0))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tok_path = tokenizer_file(args.data)
    run_meta_path = Path(args.ckpt).parent / "run.json"
    run_meta = json.loads(run_meta_path.read_text(encoding="utf-8")) if run_meta_path.exists() else {}
    anchor_frozen = bool(run_meta.get("freeze_anchor", False))

    # ---- árvore (centróides em fp16, um arquivo por nível) ----
    z = np.load(Path(args.data) / "centroids.npz")
    keys = sorted(z.files, key=lambda s: int(s[1:]))
    cent_index, cent_bytes = {}, 0
    for i, key in enumerate(keys):
        c = z[key].astype(np.float16)
        (out / f"centroids_l{i + 1}.bin").write_bytes(c.tobytes())
        cent_index[f"l{i + 1}"] = {"centroids": int(c.shape[0]), "dim": int(c.shape[1]),
                                   "bytes": int(c.nbytes)}
        cent_bytes += int(c.nbytes)

    # ---- banco (int4 por grupo, uma linha por bloco) ----
    bank_index, bank_bytes, total_params = {}, 0, 0
    for l in range(1, mem.levels + 1):
        f = bank_dir / f"bank_l{l}.pt"
        if not f.exists():
            continue
        blocks = torch.load(f, map_location="cpu", weights_only=False)["blocks"]
        packed, scales = quant_int4(blocks, args.group)
        nb, row_dim = blocks.shape
        (out / f"bank_l{l}.bin").write_bytes(packed.numpy().tobytes())
        (out / f"bank_l{l}_scales.bin").write_bytes(scales.numpy().tobytes())
        bank_index[f"l{l}"] = {
            "blocks": int(nb), "row_params": int(row_dim), "r": int(mem.r[l - 1]),
            "params": int(blocks.numel()),
            "row_nibbles": int(packed.numel() // max(nb, 1)),
            "row_scales": int(scales.numel() // max(nb, 1)),
        }
        bank_bytes += int(packed.numel()) + int(scales.numel() * 2)
        total_params += int(blocks.numel())

    manifest = {
        "format": "hier-mem-card/v1",
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "anchor": {
            "source_ckpt": Path(args.ckpt).as_posix(),
            "source_ckpt_sha256": sha256_file(Path(args.ckpt)),
            "fingerprint_file": model_bin.name,
            "fingerprint_sha256": sha256_file(model_bin),
            "params": core_params(cfg), "c0": cfg.c0,
            "d_model": cfg.d_model, "n_layers": cfg.n_layers, "ple_dim": cfg.ple_dim,
            "frozen": anchor_frozen,
        },
        "tokenizer_sha256": sha256_file(tok_path) if tok_path else None,
        "tokenizer_path": tok_path.as_posix() if tok_path else None,
        "embedder": json.loads((Path(args.data) / "manifest.json").read_text(encoding="utf-8")).get("embedder"),
        "tree": {"k": mem.k, "levels": len(cent_index), "centroids": cent_index,
                 "bytes": cent_bytes},
        "bank": {"k": mem.k, "levels": mem.levels, "r": list(mem.r)[:mem.levels],
                 "quant": f"int4 grupo-{args.group} + escalas fp16",
                 "blocks": bank_index, "params": total_params, "bytes": bank_bytes},
        "totals": {"bytes": cent_bytes + bank_bytes,
                   "MiB": round((cent_bytes + bank_bytes) / (1024 * 1024), 2)},
        "contract": [
            "o firmware recusa o cartão se anchor.fingerprint_sha256 != SHA-256 do model.bin gravado na flash",
            "o firmware recusa o cartão se tokenizer_sha256 != hash do tokenizer da flash",
            "centróides são lidos por nível (k registros de 384 fp16) sob demanda — não vão p/ PSRAM",
        ],
    }
    save_json(manifest, out / "manifest.json")

    print(f"[card] {out} · {manifest['totals']['MiB']:.2f} MiB "
          f"(centróides {cent_bytes / 1024:.0f} KB + banco {bank_bytes / 1e6:.1f} MB)")
    print(f"[card] âncora congelada={anchor_frozen}: "
          f"model.bin SHA-256 {manifest['anchor']['fingerprint_sha256'][:16]}… · "
          f"{human(manifest['anchor']['params'])} params")
    for l, b in bank_index.items():
        print(f"[card]   {l}: {b['blocks']} blocos × {b['row_nibbles']} B + {b['row_scales'] * 2} B de escalas")
    print("[card] grave o conteúdo em setores crus e valide o fingerprint no boot")


# ======================================================================================
# CLI
# ======================================================================================

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, data=True):
        p.add_argument("--config", default="config_sim.json")
        if data:
            p.add_argument("--data", required=True, help="diretório gerado pelo prepare")
        p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
        p.add_argument("--seed", type=int, default=0)

    p = sub.add_parser("prepare")
    p.add_argument("--corpus", default="", help="diretório com .txt/.jsonl")
    p.add_argument("--hf-dataset", default="", help="ex.: mlfoundations/dclm-baseline-1.0")
    p.add_argument("--text-key", default="")
    p.add_argument("--max-docs", type=int, default=0, help="0 = sem limite")
    p.add_argument("--tokenizer-docs", type=int, default=100_000)
    p.add_argument("--cluster-docs", type=int, default=200_000)
    p.add_argument("--embedder", default="minilm", help="minilm | hash | <modelo ST>")
    p.add_argument("--vocab", type=int, default=4096)
    p.add_argument("--k", type=int, default=16)
    p.add_argument("--levels", type=int, default=3)
    p.add_argument("--kmeans-iters", type=int, default=12)
    p.add_argument("--d-model", type=int, default=224)
    p.add_argument("--layers", type=int, default=18)
    p.add_argument("--d-ff", type=int, default=896)
    p.add_argument("--heads", type=int, default=7)
    p.add_argument("--kv-heads", type=int, default=7)
    p.add_argument("--ctx", type=int, default=512)
    p.add_argument("--ple-dim", type=int, default=0)
    p.add_argument("--bank-params", default="448M")
    p.add_argument("--val-frac", type=float, default=0.05,
                   help="fração dos documentos reservada para validação (0 desliga)")
    p.add_argument("--split-seed", type=int, default=0,
                   help="semente da permutação que define o split treino/validação")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)

    p = sub.add_parser("anchor"); common(p)
    p.add_argument("--tokens", default="20B")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=5e-3)
    p.add_argument("--warmup", type=int, default=10_000)
    p.add_argument("--init", default="")
    p.add_argument("--arm", default="", choices=["", "base", "ple", "mem", "ple+mem"])
    p.add_argument("--arm-ple-dim", type=int, default=256)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--save-every", type=int, default=0)
    p.add_argument("--ckpt-every", type=int, default=0,
                   help="grava last.pt (retomável, com AdamW+scheduler+RNG) a cada N steps")
    p.add_argument("--resume", action="store_true",
                   help="retoma de <out>/last.pt se existir")
    p.add_argument("--out", required=True)

    p = sub.add_parser("memory"); common(p)
    p.add_argument("--anchor", required=True)
    p.add_argument("--tokens", default="2B")
    p.add_argument("--bank-params", default="448M")
    p.add_argument("--max-blocks", type=int, default=4096)
    p.add_argument("--r-shape", default="paper", choices=["paper", "deep"])
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--accum", type=int, default=2)
    p.add_argument("--lr-anchor", type=float, default=5e-4)
    p.add_argument("--lr-bank", type=float, default=5e-3)
    p.add_argument("--bank-device", default="cpu")
    p.add_argument("--leaf-sampling", default="doc", choices=["doc", "leaf"],
                   help="doc = documento uniforme e lote na folha dele (paper); leaf = folha uniforme")
    p.add_argument("--freeze-anchor", action="store_true")
    p.add_argument("--arm", default="", choices=["", "base", "ple", "mem", "ple+mem"])
    p.add_argument("--arm-ple-dim", type=int, default=256)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--save-every", type=int, default=0)
    p.add_argument("--out", required=True)

    p = sub.add_parser("eval"); common(p)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--bank", default="", help="diretório do banco (runs/mem/bank) p/ avaliar COM memórias")
    p.add_argument("--leaf-sampling", action="store_true",
                   help="amostra o lote numa folha mesmo sem banco (isola o efeito da memória)")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--ppl-batches", type=int, default=20)
    p.add_argument("--split", default="auto", choices=["auto", "val", "train"],
                   help="auto = val se o shard tiver held-out, senão train")
    p.add_argument("--atomic", action="store_true")
    p.add_argument("--atomic-max-new", type=int, default=8,
                   help="tokens gerados por elemento na métrica EM")
    p.add_argument("--bpb", type=bool, default=True, help="bits por byte (default: on)")
    p.add_argument("--out", default="")

    p = sub.add_parser("export"); common(p, data=False)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--group", type=int, default=64)
    p.add_argument("--out", required=True)

    p = sub.add_parser("budget")
    p.add_argument("--config", default="config_sim.json")
    p.add_argument("--bank-params", default="448M")
    p.add_argument("--max-blocks", type=int, default=4096)
    p.add_argument("--r-shape", default="paper", choices=["paper", "deep"])

    p = sub.add_parser("report")
    p.add_argument("--runs", default="runs", help="diretório com **/run.json")
    p.add_argument("--out", default="", help="salva a tabela em Markdown")

    p = sub.add_parser("card")
    p.add_argument("--config", default="config_sim.json")
    p.add_argument("--ckpt", required=True,
                   help="checkpoint de origem do model.bin")
    p.add_argument("--model-bin", required=True,
                   help="model.bin int4 produzido por export; seu hash identifica o modelo implantado")
    p.add_argument("--bank", required=True, help="diretório do banco (runs/mem/bank)")
    p.add_argument("--data", required=True, help="diretório do prepare (centróides/tokenizer)")
    p.add_argument("--group", type=int, default=64)
    p.add_argument("--out", required=True)

    args = ap.parse_args()
    {"prepare": cmd_prepare, "anchor": cmd_anchor, "memory": cmd_memory,
     "eval": cmd_eval, "export": cmd_export, "budget": cmd_budget, "report": cmd_report, "card": cmd_card}[args.cmd](args)


if __name__ == "__main__":
    main()
