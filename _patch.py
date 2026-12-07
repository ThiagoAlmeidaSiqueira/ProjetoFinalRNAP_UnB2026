from pathlib import Path
p = Path("PLANO_REPRODUCAO_HIER_MEM_ESP32.md")
t = p.read_text(encoding="utf-8")
i = t.index("### 3.7 CONFIGURA")
j = t.index("### 3.8 PLE como bra")
novo = t[i:j]
novo = novo.replace("### 3.7 CONFIGURAÇÃO FINAL: máxima fidelidade ao paper (linha A2)",
                    "### 3.7 CONFIGURAÇÃO FINAL: máxima capacidade da âncora, conhecimento no cartão")
p.write_text(t[:i] + novo + t[j:], encoding="utf-8")
print("heading ok | len", len(novo))