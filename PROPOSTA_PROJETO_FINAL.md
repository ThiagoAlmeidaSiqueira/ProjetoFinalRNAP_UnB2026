# Proposta de projeto final

## Título

**Memórias hierárquicas para conhecimento de cauda longa em modelos de linguagem compactos: reprodução em pequena escala e avaliação para dispositivos de borda**

## Pergunta de pesquisa

**Uma memória paramétrica hierárquica, acoplada a um modelo de linguagem compacto, melhora a recuperação de fatos raros em relação a uma âncora sem memória, preservando o desempenho geral e respeitando as limitações de memória e armazenamento de um ESP32-S3?**

## Resumo

O projeto investigará uma arquitetura que separa o conhecimento comum, mantido nos parâmetros de uma pequena rede-âncora, do conhecimento de cauda longa, armazenado em uma memória paramétrica hierárquica. Será implementada uma reprodução em escala reduzida do método *Pretraining with Hierarchical Memories*, com seleção de blocos de memória por agrupamento hierárquico e comparação entre a âncora isolada e a versão aumentada com memória.

A avaliação medirá a perplexidade em dados reservados e a acurácia exata em uma tarefa factual (número atômico dos elementos), analisando também o desempenho por faixas de frequência dos fatos. Serão variados o tamanho e a profundidade da memória e a quantidade de parâmetros consultados por exemplo. Por fim, serão estimados o espaço de armazenamento, a memória de inferência e o custo de consulta para verificar a viabilidade da configuração em um ESP32-S3. O objetivo é observar se a memória favorece fatos menos frequentes e caracterizar os compromissos entre acurácia e recursos; por ser uma reprodução em pequena escala, os resultados não serão tratados como replicação das magnitudes do artigo original.

## Referência

Pouransari, H., Grangier, D., Thomas, C., Kirchhof, M., & Tuzel, O. (2026). **Pretraining with hierarchical memories: Separating long-tail and common knowledge.** *Proceedings of the Fourteenth International Conference on Learning Representations (ICLR 2026).* https://proceedings.iclr.cc/paper_files/paper/2026/file/a3cc50126338b175e56bb3cad134db0b-Paper-Conference.pdf
