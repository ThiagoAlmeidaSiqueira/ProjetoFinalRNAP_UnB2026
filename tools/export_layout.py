#!/usr/bin/env python3
"""Gera firmware/infer/main/model_layout.h a partir do model_index.json."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "runs/fixed/export/model_index.json"
OUT = ROOT / "firmware/infer/main/model_layout.h"

ORDER = ["n1.weight", "attn.wq.weight", "attn.wk.weight", "attn.wv.weight",
         "attn.wo.weight", "n2.weight", "ffn.w_gate.weight", "ffn.w_up.weight",
         "ffn.w_down.weight"]


def main() -> None:
    meta = json.loads(INDEX.read_text(encoding="utf-8"))
    index = meta["index"]
    layers = 18
    rows = [("embed.weight", index["embed.weight"])]
    for i in range(layers):
        for suffix in ORDER:
            name = f"blocks.{i}.{suffix}"
            rows.append((name, index[name]))
    rows.append(("norm_f.weight", index["norm_f.weight"]))

    lines = [
        "// gerado por tools/export_layout.py - nao editar",
        "#pragma once",
        "#define MODEL_BYTES %du" % meta["bytes"],
        "#define LAYER_COUNT %d" % layers,
        "#define TENSORS_PER_LAYER %d" % len(ORDER),
        "#define LAYOUT_COUNT %d" % len(rows),
        "#define IDX_EMBED 0",
        "#define IDX_NORMF %d" % (len(rows) - 1),
        "#define IDX_LAYER(i, k) (1 + (i) * TENSORS_PER_LAYER + (k))",
        "",
        "static const tensor_t LAYOUT[LAYOUT_COUNT] = {",
    ]
    for name, t in rows:
        shape = t["shape"]
        if len(shape) == 1:
            rows_n, cols_n = 1, shape[0]
        else:
            rows_n, cols_n = shape[0], shape[1]
        lines.append(
            '    {"%s", %du, %du, %du, %du, %du},'
            % (name, t["offset"], t["packed_bytes"], t["n"], rows_n, cols_n)
        )
    lines.append("};")
    lines.append("")
    cfg = meta["model"]
    lines += [
        "#define CFG_VOCAB %du" % cfg["vocab_size"],
        "#define CFG_D_MODEL %du" % cfg["d_model"],
        "#define CFG_D_FF %du" % cfg["d_ff"],
        "#define CFG_N_HEADS %du" % cfg["n_heads"],
        "#define CFG_HEAD_DIM %du" % (cfg["d_model"] // cfg["n_heads"]),
        "#define CFG_ROPE_THETA %.1ff" % cfg["rope_theta"],
        "#define CFG_RMS_EPS %.1ef" % cfg["rms_eps"],
        "",
    ]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"[layout] {OUT} ({len(rows)} tensores, {meta['bytes']} bytes)")

    golden = json.loads((ROOT / "runs/fixed/export/golden.json").read_text(encoding="utf-8"))
    g = ["// gerado por tools/export_layout.py - nao editar", "#pragma once",
         "#define GOLDEN_N %d" % len(golden["tokens"]),
         "static const int GOLDEN_TOKENS[GOLDEN_N] = {%s};"
         % ", ".join(str(t) for t in golden["tokens"]),
         "#define GOLDEN_LOGITS_N %d" % len(golden["logits"]),
         "static const float GOLDEN_LOGITS[GOLDEN_LOGITS_N] = {"]
    g += ["    %.5ff," % v for v in golden["logits"]]
    g += ["};", ""]
    ref = ROOT / "firmware/infer/main/golden_ref.h"
    ref.write_text("\n".join(g), encoding="utf-8")
    print(f"[layout] {ref} ({len(golden['logits'])} logits de referencia)")


if __name__ == "__main__":
    main()
