# Reprodução em escala Tiny do paper ICLR-2026 *Pretraining with Hierarchical Memories* → porte para ESP32-S3-WROOM-2-N32R16V

**Objetivo:** (i) reduzir o paper a uma escala treinável por uma pessoa, (ii) dimensionar no
simulador [calculadora_de_mem_ria_tinyllm_esp32_s3.html](./calculadora_de_mem_ria_tinyllm_esp32_s3.html)
o **maior modelo-âncora que coexiste com o banco de memórias** dentro do ESP32-S3-WROOM-2-N32R16V,
(iii) planejar o porte do binário resultante para o módulo.

> Ferramenta usada: a calculadora foi estendida (v1.3) com o módulo **Banco de Memórias Hierárquico
> (FFN-Mem)**, orçamento de PSRAM/Flash, modelo de tráfego/latência calibrado em medições reais do
> ESP32-S3 e uma **varredura automática** que devolve a fronteira capacidade × velocidade.

---

## 1. Resumo executivo (resposta direta)

| Papel | Âncora (PSRAM) | Banco \|W\| (Flash) | Fetch \|R(x;W)\| | Flash | PSRAM | Throughput |
|---|---|---|---|---|---|---|---|
| **Máximo absoluto que cabe** | **22,7 M params** (d=448, L=16, ffn=896, V=4096) | 57,1 M params (4-bit) | 2,28 M (10,0%) | 29,73 MB | 14,23 MB | **≈4,7 tok/s** |
| **Recomendado (equilíbrio)** | **13,1 M params** (d=384, L=12, ffn=768, V=4096) | 58,0 M params (4-bit) | 1,13 M (8,7%) | 30,13 MB | 8,81 MB | **≈7,9 tok/s** |
| **Enxuto (folga p/ 2 bancos ou PLE)** | 5,3 M params (d=256, L=10, ffn=512, V=4096) | 27,0 M … 58,4 M | 0,54 M (10,1%) | 15,4 MB | 4,45 MB | **≈18 tok/s** |

Leitura do resultado:

* **O teto não é a Flash, é a PSRAM.** A Flash de 32 MB comporta ~58 M parâmetros de banco a 4-bit
  (~29 MB). Quem limita o tamanho do modelo-âncora é a PSRAM de 16 MB: âncora (4-bit) + cabeçote
  (int8) + bloco de memória buscado + KV cache + 1 MB de scratch ⇒ **~14,5 MB utilizáveis**.
* **A razão 1:10 do paper (fetch : âncora) é respeitável em silício** — o bloco buscado consome
  8–10% dos parâmetros da âncora e cabe na PSRAM sem estourar.
* A razão banco/fetch cai para **25×–50×** (o paper opera em 138×–256×) porque 32 MB de Flash não
  pagam o mesmo exagero de um banco de 4,6 B. Ainda assim o banco é **~4,4× maior que o modelo
  inteiro** — exatamente o regime que o paper argumenta ser o vantajoso (Fig. 3d: acurácia cresce
  monotonicamente com o banco).
* **A latência de fetch é 22,5 ms** no config recomendado: praticamente o mesmo custo de *fetch from
  DRAM* (23 ms) que o paper mede na Tabela 3 em H100. É um one-time por documento/pergunta.
* **O banco pode ir para um microSD** (seletor novo na calculadora): a âncora não muda (é limitada
  pela PSRAM), mas o banco salta de 57 M para **8,6 B de parâmetros** sem perder throughput, e um
  híbrido L1–L2/Flash + L3–L4/SD reproduz o regime do paper (razão banco/fetch ≈ 490×) com
  **fetch de 18 ms** — ver §3.6.

---

## 0. Como reproduzir os números no simulador

1. Abrir `calculadora_de_mem_ria_tinyllm_esp32_s3.html`.
2. **Preset Hier-Mem (ICLR 2026)** → config B (âncora 13,1 M + banco 58 M na Flash).
3. Para testar o cartão: **Backend do Banco → microSD (SDMMC 4-bit)** e **alocação por nível →
   Híbrido: níveis 1–2 na Flash, 3–4 no SD**; ajuste `p` e `r1..r4` nos sliders.
4. **▶ Varredura automática** compara os três backends (Flash / SD / híbrido) linha a linha.

Escolha: **config B (13,1 M + banco de 58,0 M)**. O máximo absoluto (22,7 M) custa 40% de throughput
e consome 14,2/14,5 MB de PSRAM, sem margem para variação de alocador — inviável de estabilizar.

> **Com microSD** (ver §3.6) a âncora não muda — o gargalo continua sendo a PSRAM — mas o banco pode
> ir a **8,6 B de parâmetros** (4 GB) ou, no config B híbrido, a **391 M de parâmetros (186 MB)** com
> 162 MB de SD e 25 MB de Flash, `|R| = 0,80 M` e fetch de 18 ms.

---

## 2. O paper reduzido a fórmulas portáveis

### 2.1 Componentes

* **Âncora θ** (sempre residente): captura conhecimento comum e raciocínio.
* **Banco W** (só na Flash): memórias hierárquicas indexadas por cluster.
* **Retriever R(x;W)**: árvore de clustering (k-means hierárquico, fator `k`, profundidade `p`),
  travessia gulosa por distância L2 sobre centróides de embedding.
  `R(x;W) = [W_{1,i1}, W_{2,i2}, …, W_{p,ip}]` e `I(x) = (i1,…,ip)`.

### 2.2 Contabilidade de parâmetros (o que a calculadora implementa)

```
|W|        = Σ_l s_l · k^l          (tamanho do banco)
|R(x;W)|   = Σ_l s_l                (parâmetros buscados por contexto)
s_l        = c0 · r_l
c0 (FFN-Mem, SwiGLU) = 3 · L · d    (três matrizes por camada)
```

Verificação com o paper (Tabela 1, linha A2): `c0 = 3·35·512 = 53.760`;
`(r1,r2,r3,r4) = (256,64,16,0)` ⇒ fetch `53.760·336 = 18,06 M` ✔ e
banco `53.760·(256·16 + 64·256 + 16·4096) = 4,62 B` ✔ — bate com os 18 M / 4,6 B publicados.

### 2.3 O que precisa ser reproduzido (e é reprodutível em escala tiny)

| Claim do paper | Experimento tiny equivalente | Fig/Tab |
|---|---|---|
| FFN-Mem > LoRA-Mem > KV-Mem | 3 tipos de memória, mesma âncora congelada, mesmo `s` | Fig. 3a/b |
| Níveis mais profundos são melhores com fetch fixo | `(0,s,0,0)` vs `(0,0,s,0)` vs `(0,0,0,s)` | Fig. 3c |
| Acurácia cresce com o banco e com o fetch | grade de tamanho do banco × tamanho do fetch | Fig. 3d, 4a |
| Ótimo em fetch:âncora ≈ 1:10 | âncoras de tamanhos diferentes com orçamento de runtime fixo | Fig. 4b |
| Separação *long-tail* × conhecimento comum | tarefa factual "número atômico" em PT com buckets de frequência | Fig. 1 |
| Bloqueio de memórias derruba a acurácia | remover 1/16 do banco na busca | Fig. 6b |
| Ganho *post-hoc* com âncora congelada | memórias adicionadas a um checkpoint já treinado | Tab. 4 |

**Aviso de honestidade científica:** em escala tiny esperamos reproduzir a **ordem e a
monotonicidade** dos efeitos, não as magnitudes (45,9 → 40,3 pp etc.). A extrapolação que se
pretende levar ao ESP32 é a *direção* do ganho e o *ponto ótimo de alocação* (fetch:âncora),
não o número absoluto de Avg-SK.

---

## 3. Dimensionamento no ESP32-S3-WROOM-2-N32R16V

### 3.1 Ficha e orçamentos

| Recurso | Total | Reserva | Utilizável | Observação |
|---|---|---|---|---|
| Flash octal | 32 MB | 2,5 MB (app, bootloader, tabela de partições, tokenizer) | ~29,5 MB | exige `CONFIG_ESPTOOLPY_FLASHSIZE_32MB` + partição custom |
| PSRAM octal | 16 MB | 1,5 MB (heap IDF, pilhas, MMU) + 1 MB scratch | ~14,5 MB | âncora + cabeçote + fetch + KV |
| SRAM interna | 512 KB | ~294 KB livres no esp32-ai | ~220 KB | só o *hot set* (ativações, normas, logits parciais) |

Restrição de arquitetura que **precisa** entrar no projeto: a janela de dados de memória externa do
ESP32-S3 tem 32 MB **compartilhados entre PSRAM e flash mapeada como dado**. Com 16 MB de PSRAM
sobram 16 MB para `mmap` de constantes ⇒ o banco **não** deve ser mapeado inteiro; ele vive em
partição crua e só os blocos buscados (`≤ 1,2 MB`) são mapeados/lidos. É o mesmo desenho da Fig. 5
do paper (carregar o nível, não o banco).

### 3.2 Constantes de calibração (medidas em silício, slvDev/esp32-ai, 2026-07-21)

| Medida | Valor | Uso no modelo |
|---|---|---|
| PSRAM leitura sequencial | 60,7 MB/s | `tok/s ≈ 60,7 MB/s ÷ tráfego_por_token` |
| SRAM leitura sequencial | 240 MB/s | hot set |
| Flash leitura aleatória 512 B | 20,3 µs | `latência_fetch ≈ (bytes_fetch/512)·20,3 µs` |
| Teto de banda do esp32-ai | ~58 tok/s | sanity check |

O N32R16V usa PSRAM **octal** (até 120 MHz) contra a quad 80 MHz do N16R8 medido ⇒ as estimativas
acima são **piso**, não teto.

### 3.3 Rodando a varredura (como reproduzir o número)

1. Abrir `calculadora_de_mem_ria_tinyllm_esp32_s3.html` no navegador.
2. Clicar em **Preset Hier-Mem (ICLR 2026)** → carrega o config B.
3. Clicar em **▶ Varredura automática: maior âncora viável no N32R16V**.

A varredura enumera `d ∈ {96…512}`, `L ∈ {4…20}`, `V ∈ {4096, 8192, 16384}`, `k=16`, `p=2`,
núcleo 4-bit, banco 4-bit, `ctx=128`, e impõe:
`fetch = 0,10·âncora`, `PSRAM ≤ 14,5 MB`, `Flash ≤ 32 MB`, `bank = max` dentro da Flash.

Saída (545 combinações viáveis): fronteira completa em `#sweepJson`.
Pontos da fronteira (âncora / banco / forma):
`0,6 M/16 M (96×4) @114` · `2,2 M/57 M (128×16) @40` · `4,9 M/60 M (192×17) @20` ·
`8,3 M/60 M (256×17) @12` · `12,7 M/59 M (352×14) @8,1` · `17,6 M/58 M (352×20) @6,0` ·
`22,7 M/57 M (448×16) @4,7`.

### 3.4 Configuração escolhida (B) — números fechados

```
Âncora:  d=384, L=12, ffn=768, V=4096, qHeads=8, kvHeads=2 (GQA 4:1), ctx=128
         atenção 368.640 + FFN 589.824 + normas 768 = 959.232 / camada
         núcleo 11,51 M + cabeçote 1,57 M (tied, int8) = 13,08 M params  → 7,26 MB @4-bit
Banco:   c0 = 3·12·384 = 13.824 ; k=16, p=2 ; (r1,r2) = (70,12)
         |W| = 13.824·(16·70 + 256·12) = 57,95 M params → 27,63 MB @4-bit
         |R| = 13.824·82 = 1,13 M params → 0,54 MB @4-bit  (8,7% da âncora)
         blocos: L1 = 967 K params (~484 KB), L2 = 166 K params (~83 KB)
Flash:   27,63 (banco) + 2,50 (app/partições) = 30,13 / 32 MB
PSRAM:   5,76 (núcleo) + 1,50 (head int8) + 0,28 (KV) + 0,54 (fetch) + 1,00 (scratch) = 8,81 / 14,5 MB
Tráfego: 7,67 MB/token  →  ≈7,9 tok/s ;  fetch = 22,5 ms por documento
```

Margem de PSRAM: **5,7 MB livres** — espaço para `ctx` maior (512 tokens ≈ +0,8 MB de KV), para o
logits buffer ou para dobrar o fetch (vira ~5,5 tok/s).

### 3.5 Alternativas de alocação

* **Banco a 2–3 bits:** o próprio paper mostra que tabelas de memória degradam *menos* sob PTQ
  (o braço `ple` retém 124–128% do ganho a 4-bit). A 2-bit o banco vai a **~116 M params** com os
  mesmos 29 MB. Se o experimento tiny confirmar robustez, é o maior ganho de capacidade disponível.
* **PLE + Hier-Mem:** per-layer embeddings atacam o *long-tail lexical* (vocabulário), hier-mem o
  *long-tail factual* (documento). Competem pela mesma Flash: 25 M de tabela PLE + 30 M de banco
  não coexistem. Alocar no máximo ~12 MB de PLE e ~17 MB de banco.
* **Dois bancos alternáveis** (A/B em partições separadas) usando os 27–29 MB: permite trocar de
  domínio (ex.: jurídico × científico) por reflash de partição sem trocar o modelo.

### 3.6 Banco no microSD (sim — e muda o jogo)

**Resposta curta: sim, e é a única forma de chegar ao regime do paper (banco ≫ âncora).**
A calculadora agora tem o seletor **Backend do Banco**: `Flash interna (mmap)` · `microSD — SDMMC
4-bit` · `microSD — SPI` + tamanho do cartão + **alocação por nível** (`flat` ou `híbrido`).

Por que o SD resolve: com a Flash interna, `|W|` satura em ~58 M params e a razão banco/fetch fica em
25–51× (o paper opera em 138–256×). Com cartão, a capacidade deixa de ser restrição e quem manda é
`|R(x;W)| = c₀·Σrₗ` (limitado pela PSRAM). Resultado medido na varredura:

| Armazenamento | Âncora máx. | Banco \|W\| | Fetch | Flash usada | SD usado | Latência fetch | tok/s |
|---|---|---|---|---|---|---|---|
| Flash interna 32 MB | 22,7 M | 57,1 M | 2,28 M (10%) | 29,7 MB | — | **45,3 ms** | 4,7 |
| microSD 4 GB (flat) | 22,7 M | **8.588 M** | 2,28 M (10%) | 2,5 MB | 4.096 MB | 95,6 ms | 4,7 |
| **Híbrido L1–L2 Flash + L3–L4 SD** | 22,7 M | **8.593 M** | 2,28 M (10%) | 26,1 MB | 4.074 MB | **91,0 ms** | 4,7 |

*(MB = MiB nesta seção; saída literal da varredura.)*

Ou seja: **o banco cresce 150× (57 M → 8,6 B) sem custo nenhum de throughput** (o fetch é 1× por
documento) e a razão banco/fetch sobe para **≈ 3.700×**, muito além dos 256× do paper.

**Configuração híbrida recomendada (config B + SD)** — a Fig. 5 do paper literalmente:
`c0 = 13.824`, `p = 3`, `(r1,r2,r3) = (40,12,6)`

```
L1:  553 K params/bloco × 16    =   8,9 M params →  4,4 MiB  (Flash, mmap, ~0,3 ms)
L2:  166 K params/bloco × 256   =  42,5 M params → 21,2 MiB  (Flash, mmap, ~16,4 ms)
L3:   83 K params/bloco × 4096  = 340,0 M params → 162 MiB   (microSD, ~1,6 ms+req)
                                    ─────────────────────────
|W| = 391 M params (186 MiB @4-bit)  |R| = 0,80 M (6,1% da âncora)   fetch = 18,0 ms
Flash 25,0 MiB (sobra 7 MiB p/ PLE) · SD 162 MiB · PSRAM 8,65 MiB · 8,1 tok/s
razão banco/fetch = 488× (paper: 138–256×)
```

Compare com a alternativa "tudo na Flash" (58 M, 22,5 ms): o híbrido entrega **6,7× mais banco com
latência 20% menor** — porque os blocos nível 1 (que carregam a maior parte do fetch) ficam na Flash.

**Custo e riscos do SD (o que o seletor não mostra):**

| Questão | Detalhe | Mitigação |
|---|---|---|
| Pinos | No **WROOM-2** os GPIO 33–37 são do flash/PSRAM octal — os pinos padrão do exemplo SDMMC (36/35/37/38/33/34) **não existem** aqui. Use a GPIO matrix: ex. CLK=39, CMD=38, D0=40, D1=41, D2=42, D3=45 | validar no `menuconfig` + 10 kΩ de pull-up em CMD/D0–D3 |
| Throughput | SDMMC 4-bit @40 MHz = teto teórico 20 MB/s; 12 MB/s é estimativa conservadora (validar com benchmark no cartão real) | subir para 8-line se usar cartão UHS; `sdmmc_read_sectors` (setores crus) em vez de FATFS |
| Buffer | `sdmmc_read_sectors` exige alinhamento (DMA) em SRAM interna; blocos de 83 KB passam por *bounce buffer* de 4–16 KB | double-buffering + `esp_partition_read` equivalente; medir o custo de cópia |
| Fragmentação/FAT | FATFS adiciona ~10–20% de overhead e não garante blocos contíguos | gravar o banco em **setores crus** (offsets fixos) no cartão, layout próprio |
| Confiabilidade | cartão removido/ruim no meio da inferência | fallback: se o fetch de L3 falhar, usa só L1–L2 (degradação graciosa) |
| Energia | picos de 100–200 mA no cartão | capacitor de 100 µF + escrita só no deploy |

**Consequência de projeto:** com SD, a decisão deixa de ser "quanto cabe na Flash" e passa a ser
"quantos níveis da hierarquia eu ponho em cada mídia". A regra prática que sai da varredura:
**L1 na Flash** (é o nível com maior `r` e portanto o que domina a latência de fetch),
**L2 na Flash até encher**, **L3–L4 no cartão** (grandes em número de blocos, pequenos por bloco).

### 3.7 CONFIGURAÇÃO FINAL: máxima capacidade da âncora, conhecimento no cartão

Critérios, na ordem em que foram aplicados:

1. **maximizar os parâmetros da âncora** — é a capacidade de entendimento; o conhecimento vai para o banco;
2. **piso de 5,5 tok/s** (queda máxima de 2 tok/s em relação aos 7,5 do config anterior);
3. **manter os invariantes da publicação** (linha A2 da Tabela 1);
4. **conhecimento 100% no microSD**, para o cartão ser o módulo intercambiável.

| Invariante do A2 | Paper | **Nosso** | Desvio |
|---|---|---|---|
| `\|W\| / âncora` | 28,8× | **29,0×** | +0,7% |
| `\|R\| / âncora` | 11,05% | **10,9%** | −1,3% |
| `\|W\| / \|R\|` | 256× | **266×** | +3,9% |
| forma de `r` | (256, 64, 16) = 16:4:1 | **(106, 26, 7)** = 16:3,9:1 | +2,5% |
| `head_dim` | 32 | **32** (7 cabeças em d=224) | 0% |
| `d_ff / d` | 4 (2048/512) | **4** (896/224) | 0% |
| `L / d` | 0,068 (35/512) | **0,080** (18/224) | +18% |

```
âncora   d=224 · L=18 · heads 7/7 (MHA, hd=32) · d_ff=896 · ctx 512 · vocab 4096
         SwiGLU · RoPE 10k · RMSNorm · cabeçote amarrado · SEM PLE
         14,46 M núcleo + 0,92 M cabeçote = 15,38 M params
c0 = 3·L·d = 12.096
banco    k=16 · p=3 · r=(106,26,7)  ->  |W| = 447,8 M params (213,6 MiB @4-bit)
         L1    16 blocos × 1,28 M params =  10,3 MB
         L2   256 blocos × 314 K params =  40,2 MB
         L3  4.096 blocos ×  85 K params = 173,1 MB
         |R| = 139 unidades de c0 = 1,68 M params (10,9%) = 0,80 MB -> banco/fetch 266×
```

**Por que este ponto e não o de maior contagem de parâmetros.** A fronteira (tok/s ≥ 5,5) é:

| d | L | âncora | tok/s | L/d (paper: 0,068) |
|---|---|---|---|---|
| 288 | 11 | 15,79 M | 5,80 | 0,038 (raso demais) |
| **224** | **18** | **15,38 M** | **5,76** | **0,080** |
| 256 | 14 | 15,74 M | 5,74 | 0,055 |
| 192 | 25 | 15,55 M | 5,55 | 0,130 (profundo demais) |

Todos os candidatos caem dentro de 2,6% em parâmetros — a diferença é desprezível. `d=224/L=18` é
o que preserva a **profundidade relativa do paper** (0,080 contra 0,068), e profundidade é o que
sustenta raciocínio em modelo pequeno. Pagar 0,4 M de params por um modelo de 11 camadas (d=288)
seria trocar entendimento por largura.

**Layout no N32R16V** (medido no simulador v1.5):

| Recurso | Uso | Folga |
|---|---|---|
| PSRAM | **13,51 MB** = núcleo 8,07 + cabeçote 0,92 + fetch 0,80 + **KV 3,94** + 1,0 scratch | 1,0 MB |
| Flash | **2,50 MB** = firmware + tokenizer. **Zero conhecimento** | 29,5 MB |
| microSD | **216,8 MB** = centróides 3,2 + banco 213,6 -> **20,9% de um cartão de 1 GB** | 810 MB |
| Fetch | **70,7 ms** por documento (821 KB vindos do SD a 12 MB/s) | — |
| Throughput | **5,8 tok/s** (10,54 MB/token) — queda de 1,7 tok/s vs 7,5 | — |

A âncora e o KV cache são os únicos residentes em memória rápida; a Flash fica praticamente toda
livre, o que abre espaço para OTA/A-B de firmware sem tocar no conhecimento.

### 3.7.1 O cartão como módulo de conhecimento

O comando `card` empacota centróides e banco num diretório para gravação em setores crus. O
fingerprint identifica o `model.bin` int4 exportado; o manifesto informa se a âncora foi congelada
durante o co-treino. Um cartão só é intercambiável quando essa condição e a compatibilidade da
tokenização forem satisfeitas:

```bash
python train_hier_mem.py export --config config_sim.json --ckpt runs/mem/final.pt --out runs/export
python train_hier_mem.py card --config config_sim.json --ckpt runs/mem/final.pt \
  --model-bin runs/export/model.bin --bank runs/mem/bank --data data/dclm --out artifacts/card_pt
```

```
artifacts/card_pt/
  manifest.json            -> fingerprint de model.bin, estado frozen, hash do tokenizer, k/p/r
  centroids_l1..l3.bin     -> k^l centróides fp16 (12 KB / 192 KB / 3 MB)
  bank_l1..l3.bin          -> int4 grupo-64, uma linha por bloco
  bank_l1..l3_scales.bin   -> escalas fp16
```

Contrato do firmware (gravado no próprio manifesto):

1. recusa o cartão se `anchor.fingerprint_sha256` != SHA-256 do `model.bin` int4 na flash;
2. recusa se `tokenizer_sha256` != hash do tokenizer da flash;
3. os centróides são lidos **por nível, sob demanda** (`k` registros de 384 fp16 = 12 KB por nível),
   então a árvore não ocupa PSRAM.

Consequência pretendida: **o firmware pode ser gravado uma vez**; trocar o domínio de conhecimento =
trocar o cartão, desde que cada cartão tenha sido construído com o **mesmo tokenizer e o mesmo
`model.bin`**. Para isso, treine o banco com `--freeze-anchor`; um banco co-treinado com âncora
atualizada não é intercambiável com o modelo-base. O código Python empacota e valida hashes, mas
isso, por si só, não demonstra um firmware/runtime C nem a troca funcional do cartão no dispositivo. É o argumento de
privacidade/edição do paper, com um cartão SD no papel do "external disk" da Fig. 5.

**Desvios que restam:** âncora 15,4 M contra 160 M (10,6× menor — teto da PSRAM), `ctx` 512 contra
8.192, vocab 4.096 (por isso a métrica de língua é **bits/byte**, não ppl). O PLE fica **desligado**
nesta config: o `ple_proj` entraria na PSRAM (1 MB de folga) e custaria ~0,8 tok/s — ele segue como
braço experimental do §3.8, na config menor.

### 3.8 PLE como braço extra (desenho 2×2)

O PLE (Per-Layer Embedding, do Gemma 3n via slvDev) **não existe no paper**, então não pode entrar na
configuração principal sem contaminar a comparação. Mas a Flash de 32 MB tem 22 MB ociosos, e o PLE é
a única forma de converter essa sobra em capacidade sem gastar banda — então ele entra como **braço
experimental**, num desenho 2×2 fatorial em que só o PLE varia:

| braço | memória FFN-Mem | PLE | papel |
|---|---|---|---|
| `base` | — | — | âncora pura = **A1** do paper |
| `mem` | ✔ | — | âncora + memórias = **A2** do paper (o alvo da comparação) |
| `ple` | — | ✔ | controle: ganho lexical sem memória factual |
| `ple+mem` | ✔ | ✔ | **o paper não tem** — testa se os dois ganhos somam |

Medido no simulador com a âncora do §3.7 (11,4 M):

| braço | PLE (flash) | core | PSRAM | tok/s | Flash total |
|---|---|---|---|---|---|
| `base` / `mem` | — | 11,4 M | 10,79 MB | **7,5** | 2,5 + 7,2 (L1) |
| `ple` / `ple+mem` | **9,0 MB** (18,9 M params) | **12,3 M** | 11,21 MB | 7,1 | 11,5 + 7,2 |

Custo: **+0,9 M params** no núcleo (o `ple_proj` por camada), **−5% de throughput** e 9 MB de Flash.
Ganho esperado: o slvDev mediu **+0,098 nats / 9,3% de ppl** com vocab 32 k; com vocab 4 k o ganho
dele cai para **+0,025 nats** — e é justamente por isso que este braço é interessante: ele mede o
quanto do ganho do PLE sobrevive ao nosso vocab pequeno, *somado* ao ganho do FFN-Mem.

**Restrição de hardware:** `ple_dim=512` gera tabela de 18,0 MB, que **não cabe na janela de dados de
16 MB** (a PSRAM de 16 MB consome o resto dos 32 MB de espaço de dados do S3). Use `ple_dim=256`
(9,0 MB) — é o default do braço — ou quantize o PLE a 2-bit.

Como rodar (o `--arm` liga/desliga PLE e grava `run.json`, e `report` monta a tabela):

```bash
python train_hier_mem.py prepare ... --out data/dclm
for A in base ple; do
  python train_hier_mem.py anchor --config data/dclm/config.json --data data/dclm \
      --arm $A --arm-ple-dim 256 --tokens 20B --out runs/$A/anchor
done
for A in mem ple+mem; do
  SRC=$([ $A = mem ] && echo base || echo ple)
  python train_hier_mem.py memory --config data/dclm/config.json --data data/dclm \
      --arm $A --arm-ple-dim 256 --anchor runs/$SRC/anchor/final.pt \
      --freeze-anchor --tokens 2B --out runs/$A/mem
done
# avaliação + export por braço (--bank nos braços com memória)
python train_hier_mem.py eval --config data/dclm/config.json --data data/dclm \
    --ckpt runs/ple+mem/mem/final.pt --bank runs/ple+mem/mem/bank --atomic --out runs/ple+mem/mem
python train_hier_mem.py report --runs runs --out runs/report.md
```

`report` gera:

```
| braço | params | ple_dim | |W| | fetch | loss treino | ppl (held-out) | bpb | atômico | tok/s | PSRAM | PLE flash |
```

Critério de decisão do braço (fixado antes de rodar, para não virar pesca):
1. `mem` tem de vencer `base` em **Avg-SK** (a tese do paper);
2. `ple` tem de vencer `base` em **BPB** (a tese do PLE);
3. `ple+mem` só é adotado se `ple+mem > max(ple, mem)` em pelo menos 2 das 3 métricas — senão os
   ganhos são o mesmo fenômeno (memória lexical) e o PLE é redundante.

---

## 4. Plano de reprodução em escala tiny (antes do porte)

### 4.1 Dados e retriever

* **Corpus PT:** 2–5 B tokens de GigaVerbo-v2 / CulturaX-pt / Wikipedia-PT (~1,5–3 M documentos
  após dedup) — precisa de ≥ 10⁵ documentos por cluster folha para `k=16, p=2` não degenerar.
  Guardar *held-out* de 5 M tokens + split de validação por documento (não por chunk).
* **Embedding:** `all-MiniLM-L6-v2` do paper é **só inglês**. Usar
  `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (c=384) ou `BAAI/bge-m3` (c=1024,
  melhor silhueta, 3× custo de clustering). Registrar a troca como desvio do paper.
* **Clustering:** FAISS `kmeans` hierárquico, `k=16`, `p=2` (256 clusters folha) — igual ao config
  B. Guardar centróides em fp16 (16·384 + 256·384 = 104 K valores = 208 KB) para embarcar no ESP32.

### 4.2 Treino (o que cabe em 1 GPU)

| Fase | Tokens | O que atualiza | Custo estimado (1× A100-40GB / 4090) |
|---|---|---|---|
| 1. Âncora baseline | 20 B | θ (13,1 M) | ~4–8 h A100 (≈1,6·10¹⁸ FLOPs) |
| 2. Âncora + memórias co-treino | +2 B | θ + R(x;W) | ~1 h |
| 3. Memórias *post-hoc* (θ congelado) | 2–5 B | só R(x;W) | ~0,5–1 h |
| 4. Ablações (mem type, p, banco, fetch) | 10 × 0,5 B | — | ~1 dia |

Gradiente esparso: só os blocos de `I(x)` recebem gradiente ⇒ FSDP/DDP simples, `bucket_cap_mb`
pequeno, sem infra de MoE. O paper reporta < 1,7× o custo da âncora sozinha (aqui, ~1,1× porque o
fetch é 8,7%).

**Escolha do tamanho do banco no treino:** o banco só pesa no *armazenamento* (GPU/SSD no treino,
Flash/SD no dispositivo), não no compute por token. Por isso vale treinar já no regime alvo:
`|W| = 391 M` (config B + híbrido, 186 MB) ou até `1–4 B` se houver disco — o que alinha a
reprodução tiny com a razão banco/fetch de 138–256× do paper e torna a extrapolação para o ESP32
mais defensável.

### 4.3 Tarefas de avaliação (análogas, em PT)

* **Avg-CK:** ARC-easy, HellaSwag, PIQA, WinoGrande traduzidos/adaptados ou benchmarks PT nativos
  (ex.: `assin2`, `tweetSentBR`) — o importante é o *split* entre conhecimento comum e específico.
* **Avg-SK:** construir o análogo do "número atômico": 200–400 fatos de cauda longa com contagem de
  frequência no corpus PT (ex.: "O número atômico de X é", "A capital de Y é", "Z foi fundado em"),
  agrupados em **5 buckets de frequência × ~50 itens**. Métrica: exact match.
* **Pplx:** held-out do corpus PT (equivalente ao Wiki-En pplx).
* **Bloqueio de memória:** para cada pergunta, remover o bloco do cluster vencedor ⇒ medir a queda.

### 4.4 Pré-requisitos para o porte (feitos no host)

1. PTQ grupo-64/128 (4-bit núcleo, 4-bit banco, int8 cabeçote, int8 ativações) + validação de pplx.
2. Export do artefato **exatamente** no layout do firmware (linhas *ragged* + escalas fp16).
3. Runtime C portátil no PC vs. golden PyTorch: `max|Δlogits| < 1e-4` em 32 k logits (esp32-ai usa
   esse gate antes de gravar a Flash).
4. Replay do retriever no host (mesmos `I(x)` do FAISS) para garantir que o firmware não diverge.

---

## 5. Porte para o ESP32-S3-WROOM-2-N32R16V

### 5.1 Estrutura de firmware

Base recomendada: **esp32-ai** (slvDev — runtime C, layout int4/int8, gates de deploy, partições
custom) + as *dot products* ESP-DSP de **esp32-llm** (DaveBben) para o cabeçote.

```
main/
  model/        kernels int4/int8 (matvec, RoPE, attention GQA, SwiGLU)
  bank/         retriever (centróides → I(x)), fetch (esp_partition_mmap), cache LRU de blocos
  tokenizer/    SentencePiece 4096 (tabela em Flash)
firmware/partitions_32mb.csv
```

Tabela de partições (32 MB):

```
nvs,      data, nvs,     0x9000,   0x6000
otadata,  data, ota,     ...
factory,  app,  factory, 0x20000,  0x180000   # 1,5 MB
bank,     data, 0x40,    0x1A0000, 0x1C80000  # 28,5 MB  (subtype 0x40 = dados crus)
tokenizer,data, 0x40,    0x1E20000,0x20000
```

Com microSD, a partição `bank` guarda só **L1–L2** (~25 MB) e o cartão guarda **L3–L4** em setores
crus a partir de um offset fixo (sem FATFS na leitura — só um FAT mínimo para o host gravar o banco
no deploy). O mesmo firmware funciona nos dois modos; a presença do cartão é detectada no boot.

### 5.2 Fluxo de inferência (alinhado à hierarquia de memória)

```
boot
 └─ âncora (7,26 MB 4-bit) → PSRAM ; head int8 → PSRAM ; centróides (208 KB) → PSRAM
 └─ SRAM: ativações, normas, KV hot set, buffers de logits parciais

nova pergunta/documento (1×)
 └─ embedding da pergunta (retriever destilado ~2–4 M params, ~1 MB @4-bit — ver risco R3)
 └─ travessia gulosa: 16 + 256 comparações L2  (~0,2 ms)
 └─ fetch L1–L2: esp_partition_mmap (484 KB + 83 KB)                 → ~22 ms  [Flash]
 └─ fetch L3–L4: sdmmc_read_sectors de offsets fixos (41 KB)          →  ~2 ms  [microSD]
 └─ concatena à dimensão interna do FFN de cada camada (SwiGLU expandido)

por token
 └─ ~7,67 MB lidos de PSRAM (âncora + head + fetch) → ~126 ms → 7,9 tok/s
```

Pontos de engenharia que decidem o sucesso:

1. **Zero-copy no fetch.** Alinhar cada bloco a 64 KB (granularidade da MMU) e usar
   `esp_partition_mmap`; alternativamente `esp_partition_read` direto para PSRAM. Evitar copiar
   bloco→SRAM→PSRAM.
2. **Fetch 1× por documento, não por token** — é o que mantém o custo em 22,5 ms/consulta em vez de
   22,5 ms/token.
3. **Cache LRU de blocos nível 2** (32 blocos de 83 KB em PSRAM = 2,7 MB): perguntas do mesmo
   domínio reaproveitam o fetch (é a "compositionalidade" da Fig. 5 direita).
4. **Cabeçote é o gargalo de banda** (1,50 MB/token). Manter int8 staged em PSRAM e usar os dois
   núcleos; alternativa futura: head fatorado (d→128→V) que corta 40% do tráfego.
5. **Otimizar só o que resta:** com 13,1 M de âncora, atenção + FFN já são banda-limitados;
   SIMD (`esp-dsp`) rende < 15%.
6. **Compilar `-O3`** e manter `matvec_i8_range` fora de linha (regressão documentada 95→155 ms/token
   se inlinado).

### 5.3 Metas de aceitação do porte

| Métrica | Meta | Origem |
|---|---|---|
| Flash usada | ≤ 31,5 MB | partições acima |
| PSRAM livre após alocação | ≥ 3 MB | config B deixa 5,7 MB |
| Paridade de logits vs. PyTorch | ≤ 1e-4 | gate do esp32-ai |
| Pplx held-out (host vs. device) | Δ ≤ 1% | gate de quantização |
| Throughput | ≥ 6 tok/s | 7,9 estimado, −25% de folga |
| Latência de fetch | ≤ 40 ms | 22,5 estimado |

---

## 6. Riscos e mitigações

| # | Risco | Impacto | Mitigação |
|---|---|---|---|
| R1 | Banco a 4-bit com blocos de 967 K params não cabe em `d`/layout do kernel | retrabalho de export | fixar layout (grupo-64, ragged) **antes** do treino final; congelar `r_l` no início |
| R2 | Clusters degenerados no corpus PT (cauda longa curta) | memória inútil | validar silhueta; se cair, usar `k=64, p=1` ou `k=16, p=3` |
| R3 | Embedding da pergunta: `paraphrase-multilingual-MiniLM-L12-v2` tem ~118 M params (~59 MB a 4-bit) — **não cabe** no chip ao lado do modelo | retriever precisa rodar no host ou ser destilado | destilar para 4 camadas / 128 dim (~2–4 M params, ~1–2 MB) e aceitar −1 a −2 pp de retrieval@1; alternativa: modo *fixed-domain* com `I(x)` pré-computado no host |
| R4 | Janela de dados de 32 MB (PSRAM + flash mmap) | fetch grande falha | fetch ≤ 1,2 MB (config B), mmap por bloco, nunca o banco inteiro |
| R5 | Ganho tiny não se sustenta (memória "aprende" o corpus, não o fato) | conclusão inválida | rodar o controle *post-hoc* com θ congelado (Tab. 4) e o bloqueio (Fig. 6b) — se o bloqueio não doer, o ganho é espúrio |
| R6 | PSRAM octal a 120 MHz não documentada no arranque do IDF | instabilidade | fixar 80 MHz primeiro, subir depois medindo com o benchmark de banda |
| R7 | microSD: pinos do exemplo colidem com o flash octal do WROOM-2 + overhead de DMA/FAT | fetch lento, cartão não sobe | remapear via GPIO matrix (33–37 são do PSRAM/flash), setores crus, buffers alinhados de 4 KB, benchmark no cartão real antes de fixar 12 MB/s |
| R8 | latência de fetch do SD (~95 ms) em consultas interativas | UX ruim se trocar de documento a cada turno | híbrido (L1–L2 na Flash) + cache LRU de blocos L3 + prefetch em background durante a geração |

---

## 7. Ordem de execução sugerida

1. [ ] Congelar o config B e gerar `config_b.json` (âncora + `(k=16,p=2,(70,12))`).
2. [ ] Clustering PT + centróides fp16 + dataset de fatos long-tail com buckets de frequência.
3. [ ] Treinar baseline (20 B tokens) e âncora+memória (+2 B) — comparar Avg-CK/Avg-SK/Pplx.
4. [ ] Ablações de tipo de memória e de profundidade (Fig. 3a/c) para confirmar a direção.
5. [ ] PTQ + export no layout do firmware + gate de logits no host.
6. [ ] Firmware: partições 32 MB, fetch por mmap, kernel int4, tokenizer, medição de tok/s.
7. [ ] Validar as metas da seção 5.3 e coletar o log de boot para o relatório.

---

## 9. Script de treino

[`train_hier_mem.py`](./train_hier_mem.py) implementa o paper na configuração de máxima fidelidade
do §3.7 ([`config_sim.json`](./config_sim.json)): âncora SwiGLU + MHA (head_dim 32) + RoPE + RMSNorm,
banco FFN-Mem hierárquico com gradiente esparso, as três fases, avaliação e export int4 para o firmware.

```bash
# 0) confere o orçamento — deve bater com o A2 do paper em banco/âncora, fetch/âncora e banco/fetch
python train_hier_mem.py budget
#   âncora 15,4M · c0 12096 · r=[106,26,7] · |W|=447,8M (29,0x) · |R|=1,7M (10,9%) · banco/fetch 266x

# 1) passe único: tokenizer SPM + árvore k=16 p=3 + shard binário
python train_hier_mem.py prepare --hf-dataset mlfoundations/dclm-baseline-1.0 \
    --max-docs 1500000 --vocab 4096 --k 16 --levels 3 --out data/dclm

# 2) âncora (baseline)                             3) memórias
python train_hier_mem.py anchor --config data/dclm/config.json --data data/dclm \
    --tokens 20B --batch 32 --accum 4 --out runs/anchor
python train_hier_mem.py memory --config data/dclm/config.json --data data/dclm \
    --anchor runs/anchor/final.pt --tokens 2B --out runs/mem      # --freeze-anchor p/ post-hoc

# 4) avaliação com memória buscada por pergunta + export
python train_hier_mem.py eval --data data/dclm --ckpt runs/mem/final.pt \
    --bank runs/mem/bank --atomic
python train_hier_mem.py export --config data/dclm/config.json \
    --ckpt runs/mem/final.pt --out artifacts/esp32
# 5) cartão de conhecimento (troca de domínio sem reflashar o modelo)
python train_hier_mem.py card --config data/dclm/config.json --ckpt runs/mem/final.pt \
    --model-bin artifacts/esp32/model.bin --bank runs/mem/bank \
    --data data/dclm --out artifacts/card_pt
```

`r` é resolvido por `--r-shape paper` (default), que impõe `r_l ≈ r1/4^(l-1)` como no A2;
`--r-shape deep` volta à regra do simulador (enche o banco de trás para frente, `r` não monotônico).

**Held-out e métrica atômica.** `prepare` grava um split por documento (`--val-frac`, default
0,05, permutação semeada por `--split-seed`), e `anchor`/`memory` só amostram do lado de treino.
`eval --split auto` usa a validação quando ela existe (senão avisa que está medindo no treino);
em validação os lotes não repetem documento. Para a tabela comparativa, `eval` deve rodar com
`--leaf-sampling` nas **três** condições (âncora, co-treino sem banco, co-treino com banco),
senão a linha com banco usa lotes agrupados por folha e as outras usam documentos uniformes —
distribuições diferentes. O número pareado com IC 95% vem de `stat_eval.py --split val`.

A sonda de número atômico pontua a **sequência de dígitos**, não o primeiro token:
`atomic_em` gera até `--atomic-max-new` tokens e extrai o inteiro (protocolo do paper) e
`atomic_fc` compara a log-prob média por token entre os 118 números. A métrica antiga
(`argmax` do 1º token + `startswith`) tinha teto estrutural de ~22 % com o vocabulário de 4 K.

### 9.1 Os 13 benchmarks do paper via lm-eval-harness

[`harness.py`](./harness.py) roda o `lm-evaluation-harness` **direto no nosso modelo**, sem converter
para HuggingFace: ele implementa `loglikelihood`, `loglikelihood_rolling` e `generate_until` sobre o
`TinyLM` + banco.

Desvios observados na execução real (registrados no `harness.json` de cada braço):

| item | situação |
|---|---|
| `squad` | não registrado no lm-eval 0.4.13 → usa `squad_completion` (métrica `contains`) |
| `winograd` | não registrado → usa `xwinograd_en` (métrica `acc`) |
| `coqa` | **não roda**: o task do lm-eval importa `transformers.data.metrics.squad_metrics`, removido no transformers 5.x. Por isso `Avg-CK` sai como **(5/6 tarefas)** — o `report` anota a contagem na célula |
| `triviaqa`/`nq_open` | geração; `exact_match,remove_whitespace`; com 15 M params o resultado é 0 % |
| amostragem | `--limit 200` por tarefa (≈ ±3 p.p. de erro padrão em `acc`): suficiente para ordem de grandeza, **não** para comparar braços com diferença < 3 p.p. |

```bash
python harness.py --ckpt runs/mem/final.pt --data data/dclm --bank runs/mem/bank --tasks all
python harness.py ... --tasks sk --limit 8          # fumaça
python harness.py ... --selftest                    # valida a matemática (não precisa do lm-eval)
```

| grupo | tarefas | métrica usada |
|---|---|---|
| **Avg-CK** | `lambada_openai` · `boolq` · `squad` · `winograd` · `coqa` · `winogrande` | `acc` → `exact_match` → `f1` |
| **Avg-SK** | `hellaswag` · `arc_easy` · `arc_challenge` · `triviaqa` · `nq_open` · `piqa` · `openbookqa` | idem |

Como no paper, **as memórias são buscadas pelo texto da pergunta** (o contexto do request):
embedding → travessia gulosa → blocos de L1..Lp, com cache por pergunta (`fetch_calls` no JSON mostra
quantas buscas aconteceram). Três decisões que precisam estar no relatório:

1. **Tokenização do continuation:** `full = encode(ctx+cont)`, `n_ctx = len(encode(ctx))`,
   continuação = `full[n_ctx:]` — garante o limite correto mesmo quando o BPE funde tokens na junção.
2. **Truncamento:** contextos maiores que `ctx` são cortados **pela esquerda** (padrão do lm-eval).
   Com `ctx=512` contra 8.192 do paper, tarefas de contexto longo (`coqa`, `squad`) ficam penalizadas.
3. **Geração:** gulosa (argmax) até `eos`, `max_gen_toks` ou string de parada — igual para todos os braços.

`--selftest` valida sem o lm-eval instalado: compara o `loglikelihood` com o cálculo manual e com a
cross-entropy (`loglikelihood == manual == -CE`), confere que o banco treinado muda o resultado
(−15,56 → −17,04 nats no teste), que a injeção de 0,01 nos blocos muda o logprob, e que a geração
respeita `max_gen_toks`/eos.

Saída: `harness.json` com `tasks`, `avg_ck`, `avg_sk`, `fetch_calls`; o comando `report` do
`train_hier_mem.py` incorpora as duas colunas na tabela dos braços.

Decisões de implementação que seguem o paper:

| Item | Implementação |
|---|---|
| `c0 = 3·L·d` | cada bloco de nível `l` guarda **memória para todas as L camadas** (`3·L·d·r_l` params) |
| memória sem efeito no init | `W_gate/W_up` normal truncada, `W_down = 0` (App. I) |
| injeção | expande a dim interna do SwiGLU e soma na saída (= concatenação, Fig. 18) |
| gradiente esparso | só as linhas dos blocos buscados recebem AdamW (`SparseBank`); o resto não é tocado |
| batch | documentos amostrados **da mesma folha**, para todos compartilharem `R(x;W)` |
| ratios | `|R| = 10%` da âncora e `|W|` = orçamento, com `r_l` resolvido por [deep-first] como no simulador |

Validado em CPU no corpus sintético (`data_smoke/`, 4,3 MB de artefatos em `runs/smoke/`):
`prepare → anchor → memory (co-treino e post-hoc) → eval → export` rodam; o banco recém-inicializado
reproduz **exatamente** a loss sem memória (1,0466 = 1,0466) e o banco treinado já reduz para 1,0415
em 190 passos — a propriedade de "memória inerte no init" e o aprendizado estão confirmados.

---

## 10. Artefatos alterados nesta etapa

* [calculadora_de_mem_ria_tinyllm_esp32_s3.html](./calculadora_de_mem_ria_tinyllm_esp32_s3.html) — v1.9:
  * **painel "Métricas de Capacidade"** (v1.9) na coluna 3 — traduz a arquitetura em três números, com
    comparativo contra GPT-2 / TinyLlama / Llama-3-8B:
    * `N` funcional = contagem exata do simulador (atenção GQA `2d²(1+KV/Q)` + FFN + `V·d` amarrado),
      com `N` sem embedding;
    * `CO/token ≈ 2N + 4·L·d·CTX` (FLOPs por token e por documento de `CTX` tokens);
    * `I_doc = L·d·√d_ffn·log₂(CTX)`.
  * **validação da equação do texto** (`L·[4d²·(KV/Q) + 3·d·d_ffn] + V·d`) contra a contagem real, com
    o desvio em % e a explicação dinâmica de cada divergência:
    * **GQA**: `4d²·(KV/Q)` só é exato em MHA — com 7Q/2KV ela subestima 2,25× (o correto é
      `2d²(1+KV/Q)`, porque só K e V encolhem);
    * **FFN**: `3·d·d_ffn` é a convenção SwiGLU, mas o slider `d_ffn` já é o equivalente de 2 matrizes
      (SwiGLU com `d_ff = ⅔·d_ffn`) — daí o checkbox "FFN SwiGLU", que reproduz o `+50%` da fórmula.
    Na config final as duas convenções coincidem: **N = 15,38 M**, `CO = 39,0 MFLOP/token`
    (20,0 GFLOP/documento de 512), `I_doc = 1,33 M` = **×0,26 do GPT-2** com 8× menos parâmetros.
  * **layout em 3 colunas largas** (v1.8): o container passou de `max-w-7xl` (1280 px) para
    **até 2000 px** — na tela de 2668 px as colunas ficam com 651 px cada (antes 411 px) e a
    varredura ocupa 2000 px.
  * **cartões adaptativos por container query** (v1.8): dentro de cada coluna os cartões voltam a
    ficar 2-up (arquitetura, banco) / 3-up (quantização) / 4-up (`r₁..r₄`) **quando a coluna tem
    ≥ 560 px**, e empilham quando ela é estreita. Como a decisão usa `container-type: inline-size`
    (e não a largura da janela), o layout continua correto em 1280 px — onde as colunas têm 384 px
    e os cartões ficam um por linha. `minmax(0, 1fr)` nas trilhas evita que o `min-content` de um
    `<select>` estoure a coluna.
  * **colunas**: **1 · Modelo Âncora** (arquitetura, toggles de runtime e quantização PLE/núcleo/KV)
    · **2 · Banco de Memórias Hierárquico** (k/p, quantização do banco, `r_l`,
    backend/cartão/alocação + painel de fetch e a varredura) · **3 · Consolidação de Tamanhos**
    (total de parâmetros, eixos Flash/PSRAM/microSD, diagnóstico de implantação e discriminação de
    bytes). A tabela da varredura ocupa a **largura total** abaixo das três; em telas < 1024 px as
    colunas empilham.
  * novo bloco **Banco de Memórias Hierárquico (FFN-Mem)**: `k`, `p`, `r1..r4`, quantização do banco;
  * **seletor de backend do banco**: Flash interna (mmap) · microSD SDMMC 4-bit · microSD SPI, com
    tamanho do cartão e **alocação por nível** (flat ou híbrido L1–L2 Flash / L3–L4 SD), incluindo
    latência de fetch por mídia (Flash 20,3 µs/512 B medidos; SD a 12 MB/s + 0,2 ms/requisição);
  * contabilidade de Flash somando banco + PLE + app, e de PSRAM somando fetch + scratch;
  * painel de fetch, razão fetch/âncora, razão banco/fetch, ocupação por mídia, tráfego por token,
    latência de fetch e tok/s;
  * **varredura automática** comparando os três backends (Flash 32 MB / microSD 4 GB / híbrido),
    escolhendo a profundidade `p` que maximiza o banco mantendo `fetch = 10%` da âncora;
  * **barra de uso do microSD** (v1.5): ocupação relativa ao cartão selecionado, percentual com 4
    casas quando o banco é pequeno diante do cartão, espaço livre, cor por faixa (ok / >80% / estouro)
    e nota dinâmica com quantas vezes o banco ainda caberia;
  * **código de cores por mídia** (v1.6): cada slider e cada barra de ocupação usa a cor da memória
    que consome — **Flash = verde**, **PSRAM = roxo**, **microSD = amarelo** (vermelho reservado a
    estouro de teto). O trilho do slider é preenchido até o valor atual nessa cor e o badge do valor
    herda a mesma cor; sliders que estressam duas mídias (vocabulário: cabeçote em PSRAM + tabela PLE
    em Flash) usam degradê verde→roxo. Os sliders do banco (`r1..r4`, níveis) **trocam de cor
    dinamicamente** conforme o backend ativo (amarelo com microSD, verde com Flash interna).
  * presets: TinyLex-PT (PLE), esp32-ai (28,9 M — valida 14,50 MB/28,9 M do repositório original)
    e **Hier-Mem (ICLR 2026)** = config B.
* [`train_hier_mem.py`](./train_hier_mem.py) — pipeline de treino completo (prepare/anchor/memory/
  eval/export/budget/report) com a configuração do simulador, os 4 braços (`--arm`) e bits/byte.
* [`harness.py`](./harness.py) — adaptador do `lm-evaluation-harness` para o modelo (os 13 benchmarks
  do paper, com memórias buscadas pelo texto da pergunta) + `--selftest` sem dependências.
* [`config_sim.json`](./config_sim.json) — a configuração final (§3.7): âncora 15,4 M · banco 447,8 M
  no cartão · r=(106,26,7) · k=16 · p=3, com os invariantes do A2 e o layout de mídia do N32R16V.
* `data_smoke/` + `runs/smoke/` + `runs/paper/` — corpus sintético e artefatos dos testes de fumaça
  em CPU (âncora 11,4 M / p=3 rodou ponta a ponta). Podem ser apagados; o pipeline os regenera.
* Este documento.
