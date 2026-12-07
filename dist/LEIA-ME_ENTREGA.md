# Entrega — Projeto Individual 2 (RNAP/UnB 2026/2)

**Aluno:** Thiago Almeida Siqueira — 262114616
**Repositório:** https://github.com/ThiagoAlmeidaSiqueira/ProjetoFinalRNAP_UnB2026

## Arquivos a submeter no Aprender3

| # | Arquivo | Requisito do enunciado | Situação |
|---|---|---|---|
| 1 | `01_artigo_IEEE_262114616.pdf` | Artigo modelo IEEE conferência, dupla coluna, 6–8 páginas com figuras e referências | 8 páginas |
| 2 | `02_relatorio_uso_IA_262114616.pdf` | Relatório listando e especificando os modelos de IA usados, 2 páginas | 2 páginas |
| 3 | `03_apresentacao_4_slides_262114616.pdf` | Apresentação oral de 5 minutos, 4 slides | 4 slides |

## Checagem dos requisitos do enunciado

- [x] Título, pergunta de pesquisa e objetivos.
- [x] Introdução com motivação e explicação do propósito.
- [x] Trabalhos relacionados com estado da arte da ICLR 2026 (Pouransari et al., 2026;
      Herrmann et al., 2026).
- [x] Metodologia com hipótese, técnicas base e propostas de inovação.
- [x] GitHub pessoal indicado no artigo, com o diretório `/ProjetoFinalRNAP_UnB2026`.
- [x] Experimentos organizados e análise dos resultados.
- [x] Conclusões respondendo à pergunta de pesquisa.
- [x] Referências completas em ABNT (AUTOR, ano).
- [x] Artigo em LaTeX IEEEtran, dupla coluna, 8 páginas.
- [x] Relatório de IA separado, com ferramenta, versão, etapas e verificação.
- [x] Apresentação com 4 slides.

## Roteiro da fala (5 minutos, ~1 min por slide)

1. **Problema, pergunta e inovação** (60 s): conhecimento de cauda longa disputa parâmetros com o
   conhecimento comum; a proposta do artigo; a pergunta de borda e as três contribuições.
2. **Arquitetura e metodologia** (75 s): as duas arquiteturas lado a lado; custo `c0·rℓ`; árvore
   `k=16, p=3`; memória inerte; invariantes de orçamento preservados; corpus e orçamento de treino.
3. **Resultados** (90 s): tabela de perplexidade; gráfico de efeitos com IC; benchmarks e sonda
   atômica; números medidos no ESP32-S3.
4. **Discussão e conclusão** (75 s): 1,04% contra 17,4% do artigo; a explicação por orçamento
   (3,4 atualizações por bloco no L3); o teto da âncora pequena; o que está no chip e o que falta.

## Se perguntarem

- **Por que 1,04% e não 17,4%?** Quatro ordens de grandeza menos orçamento de memória (48 M contra
  1,1 T alvos); 19,1% dos blocos do nível 3 nunca foram atualizados; a âncora está próxima do acaso.
- **A memória está no firmware?** Não. O banco é montado e validado (formato, hashes, 16/256/4096
  blocos), mas o `forward` executa só a âncora; latência e tráfego do banco são estimativas.
- **Por que o cartão de 230 MiB?** É o banco int4 (grupo 64, escalas fp16) mais os centróides; a
  âncora fica em 7,79 MiB na flash.
- **O resultado é significativo?** Sim entre lotes (IC 95% 0,86%–1,23%), com um único `seed`; não
  cobre variância entre treinos.

## Fonte

`fontes/` contém os arquivos `.tex` do artigo, do relatório de IA e dos slides.
