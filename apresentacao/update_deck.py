#!/usr/bin/env python3
"""Atualiza os textos da apresentação (.odp) com os resultados finais.

Uso (a partir da raiz do projeto):
    python apresentacao/update_deck.py

Faz backup do .odp/.pdf originais em apresentacao/backup/, substitui a figura 2
embutida e reconverte o PDF com o LibreOffice.
"""
from __future__ import annotations

import html
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

DECK = Path("apresentacao/262114616 - Thiago A Siqueira - Projeto Individual 2.odp")
PDF = DECK.with_suffix(".pdf")
FIG2 = Path("apresentacao/fig2_deck.png")
FIG2_MEMBER = "Pictures/10000001000003D400000244BD3A931F.png"
FIG3 = Path("apresentacao/fig3_arquiteturas.png")
FIG3_MEMBER = "Pictures/fig3_arquiteturas.png"
TITULO_ARQ = "Arquitetura comparada: sem e com banco hierárquico"
SOFFICE = Path(r"C:\Program Files\LibreOffice\program\soffice.exe")

REPLACEMENTS = [
    ("Discussão, viabilidade de borda e conclusão",
     "Viabilidade de borda e conclusão"),
    ("A métrica corrigida já lê respostas de dois tokens (\"9\"+\"2\" = 92)",
     "A métrica soma a sequência de dígitos: \"9\"+\"2\" é lido como 92"),
    ("Sem esse corte a perplexidade mede memorização: 14,55 → 16,40",
     "Janelas aleatórias no documento + padding mascarado (436,6 alvos por 512 posições)"),
    ("Treino: âncora com 7.263 passos (4h45) · banco com 48M tokens (56 min) · RTX 3060 Laptop 6 GB",
     "Treino: âncora 8.521 passos (5h53) · banco 48M alvos (1h24) · RTX 3060 Laptop 6 GB"),
    ("Avaliação: 3 condições pareadas nos mesmos lotes, bootstrap 20.000, 12 tarefas no lm-eval e sonda atômica",
     "Avaliação: 3 condições pareadas, 1,69M alvos/condição, bootstrap 20.000, 12 tarefas e sonda atômica"),
    ("Perplexidade cai de 16,400 para 16,282",
     "Perplexidade cai de 27,913 para 27,460"),
    ("A memória responde por 0,53% e o co-treino por 0,16%",
     "A memória responde por 1,04% e o co-treino por 0,57%"),
    ("Queda de perplexidade por efeito (1,96M tokens por condição, IC 95% por bootstrap)",
     "Queda por efeito (1,69M alvos por condição, IC 95% por bootstrap de lotes)"),
    ("Efeito pequeno em magnitude, mas inequívoco: o IC 95% não cruza zero (p < 0,001)",
     "Efeito pequeno, porém consistente entre lotes; um único seed (p < 0,001)"),
    ("16,400", "27,913"),
    ("1,4121", "1,4173"),
    ("16,365", "27,722"),
    ("1,4111", "1,4144"),
    ("16,282", "27,460"),
    ("1,4085", "1,4104"),
    ("Avg-CK 34,3% → 34,7% (5 de 6) · Avg-SK 21,4% → 20,3% (7 de 7)",
     "Avg-CK 29,9% → 31,2% (5 de 6) · Avg-SK 21,9% → 21,6% (7 de 7)"),
    ("Erro padrão ≈ 2,8 p.p.: nenhuma diferença distinguível de ruído",
     "Erro padrão ≈ 3,1 p.p.: nenhuma diferença distinguível de ruído"),
    ("Sonda atômica: EM 0% · escolha forçada 0,85% → 1,69%",
     "Sonda atômica: EM 0% · escolha forçada 0,85% (1/118) nas três"),
    ("Engenharia verificada: memória inerte, gradiente esparso (4.383 toques em 4.368 blocos)",
     "Engenharia verificada: 3.584 de 4.368 blocos atualizados (82,1%); 19,1% do nível 3 intocado"),
    ("ESP32-S3-WROOM-2: 16 MB de PSRAM e cartão microSD — não cabe uma âncora de 160M, muito menos um banco de 4,6B",
     "ESP32-S3-WROOM-2: 16 MB de PSRAM e microSD — o firmware roda a âncora a 656 ms/token e valida o cartão de 230 MiB"),
    ("Contribuição: reprodução 10× menor, na GPU de um laptop de 6 GB, com held-out real e teste pareado",
     "Contribuição: reprodução 10× menor, held-out real, teste pareado e inferência medida no ESP32-S3"),
    ("PSRAM (âncora + KV)", "Latência por token (medida)"),
    ("13,51 MB", "656 ms"),
    ("Geração no ESP32-S3", "Vazão da âncora no chip"),
    ("5,8 tok/s", "1,53 tok/s"),
    ("Viabilidade no ESP32-S3-N32R16V: tamanhos medidos; PSRAM e latência estimadas",
     "ESP32-S3 medido · int4: +8,22% de ppl · banco aceito, mas ainda fora do firmware"),
    ("O efeito é real (p < 0,001), mas 33× menor que no artigo: −0,53% contra −17,4%",
     "Efeito da memória: −1,04% (total −1,62%), 16,7× menor que os −17,4% do artigo"),
    ("A diferença é aritmética, não de implementação:",
     "A diferença é de orçamento, não de arquitetura:"),
    ("48M de tokens ÷ (4.368 blocos × 32.768) ≈ 0,34 → cerca de 1 atualização por bloco",
     "aqui: 48M de alvos → 682 / 53 / 3,4 atualizações por bloco (L1/L2/L3)"),
    ("Pré-treino: 15 tokens por parâmetro aqui, ≈6.700 na âncora do artigo",
     "19,1% dos blocos L3 nunca atualizados; 77,4% dos parâmetros estão no L3"),
    ("Reproduzido: invariantes de orçamento (desvio ≤ 4%), inércia da memória, gradiente esparso e direção do efeito",
     "No chip: ppl 1,14 em documento memorizado e 16,5–300 em validação — decora e generaliza mal"),
    ("Futuro: 10 a 50× mais orçamento de memória, controle denso, banco pós-hoc e medição no firmware",
     "Futuro: portar o banco para o firmware, controle denso e 10 a 50× mais orçamento"),
]

PARA = re.compile(r"(<text:p\b[^>]*(?<!/)>)(.*?)(</text:p>)", re.S)

# Anotações do apresentador (uma lista de parágrafos por slide, na ordem final do deck).
# Escritas sem siglas e sem fórmulas, para servir de fala pronta.
NOTES: list[list[str]] = [
    # 1. Capa
    [
        "Abra dizendo o título e a pergunta central do trabalho: em vez de treinar um modelo "
        "de linguagem maior, investigamos se uma memória externa pode guardar o conhecimento "
        "raro e deixar o modelo principal pequeno.",
        "Avise desde já que é uma reprodução em escala menor de um artigo recente, com o alvo "
        "sendo um microcontrolador de placa única, e que a conclusão é honesta: a direção do "
        "efeito aparece, mas com magnitude muito menor.",
        "Deixe claro que a apresentação leva cerca de quinze minutos e que as limitações ficam "
        "concentradas no último bloco.",
    ],
    # 2. Roteiro
    [
        "Percorra esta lista em quinze segundos, sem detalhes: por que o problema existe, como "
        "a arquitetura separa conhecimento comum de conhecimento raro, como foi implementada, "
        "o que aconteceu com a perplexidade, o que aconteceu nas tarefas de conhecimento e, por "
        "fim, o que foi medido no aparelho e o que ficou em aberto.",
        "Antecipe que o último bloco concentra as limitações e a comparação com o artigo. Isso "
        "prepara quem assiste para não esperar números iguais aos do trabalho original.",
    ],
    # 3. Motivação e problema
    [
        "Explique a ideia sem matemática: um modelo comum guarda fatos frequentes e fatos raros "
        "nos mesmos pesos, então os raros acabam mal aprendidos, porque aparecem pouco.",
        "O artigo separa as duas coisas: um modelo menor aprende o que é comum e um banco de "
        "blocos de memória guarda o que é raro, escolhido por semelhança com o texto de entrada. "
        "Cite os dois números do artigo: ganho de 6,2 pontos percentuais em conhecimento "
        "específico e redução de 17,4 por cento na perplexidade.",
        "Faça então a pergunta do nosso trabalho: o que sobra dessa ideia quando o alvo é um "
        "microcontrolador com dezesseis megabytes de memória e um cartão removível?",
        "Feche com a contribuição: uma reprodução dez vezes menor, com divisão honesta entre "
        "treino e validação, comparação pareada e medição no próprio aparelho.",
    ],
    # 4. Arquitetura comparada
    [
        "Use as duas figuras como mapa. À esquerda, o caminho de sempre: o texto entra, atravessa "
        "as camadas e sai a distribuição de probabilidades para a próxima palavra.",
        "À direita, o mesmo modelo com um acréscimo: em cada camada, três matrizes vindas do "
        "banco são somadas ao resultado da rede de avanço. São cinquenta e quatro ligações no "
        "total, três por camada.",
        "Diga que nada mais muda: a atenção, as normalizações e o cabeçote de saída continuam "
        "iguais. O banco é lido do cartão pelo caminho indicado pela árvore de centros de "
        "documentos.",
        "Este slide serve para a banca entender que o efeito medido adiante vem apenas dessa soma.",
    ],
    # 5. Arquitetura hierárquica
    [
        "Explique o bloco de memória em palavras: cada bloco guarda três matrizes por camada e "
        "aumenta a largura interna da rede de avanço; o tamanho do bloco é proporcional à "
        "dimensão extra escolhida.",
        "A árvore tem dezesseis ramos por nó e três níveis, o que dá quatro mil trezentos e "
        "sessenta e oito blocos. Para responder, o modelo percorre um único caminho: uma escolha "
        "por nível, seguindo o centro mais parecido com o documento.",
        "Destaque a propriedade mais elegante: no início a última matriz é zero, então o modelo "
        "é idêntico ao original; só os blocos visitados recebem atualização, e é por isso que o "
        "banco pode ser vinte e nove vezes maior sem custo proporcional de treino.",
        "Feche com as razões de orçamento: banco perto de vinte e nove vezes o modelo e consulta "
        "perto de onze por cento dele, as mesmas proporções do artigo.",
    ],
    # 6. Metodologia
    [
        "Descreva o fluxo em quatro etapas, sem entrar em nomes de arquivos: preparar os dados e "
        "a árvore, treinar o modelo principal, treinar o banco junto e, por fim, avaliar e "
        "exportar.",
        "Os números que importam: cento e cinquenta mil documentos, duzentos e trinta e oito "
        "milhões de palavras processadas e cinco por cento dos documentos separados para "
        "validação, sem nunca aparecer no treino.",
        "Explique que cada exemplo é uma janela sorteada no meio do documento, e não o começo, e "
        "que o preenchimento artificial é ignorado na conta. Treino do principal em cinco horas e "
        "cinquenta e três minutos; banco em uma hora e vinte e quatro.",
        "Na avaliação, três versões veem exatamente os mesmos lotes. Na exportação, cada peso "
        "passa a ocupar quatro bits, com uma escala a cada sessenta e quatro valores.",
    ],
    # 7. Resultados de perplexidade
    [
        "Leia a tabela de cima para baixo: o modelo original mede 27,913; depois do treino "
        "conjunto sem o banco, 27,722; com o banco, 27,460. Lembre que números menores são "
        "melhores e que a diferença é pequena.",
        "Atribua 1,04 por cento de queda ao banco e 0,57 por cento ao treino conjunto. Como as "
        "três versões veem os mesmos lotes, a comparação é justa.",
        "Explique o intervalo de confiança: ele ficou inteiro acima de zero, o que mostra "
        "consistência entre lotes, mas com um único treino; portanto não mede variação entre "
        "treinos diferentes. Diga isso antes que alguém pergunte.",
    ],
    # 8. Benchmarks, sonda e aparelho
    [
        "Comece pelo resultado desconfortável: doze tarefas, duzentas amostras cada, e as médias "
        "ficam perto do acaso. O erro esperado é de três pontos percentuais, então nenhuma "
        "diferença entre com e sem banco é distinguível de ruído.",
        "Na sonda de números atômicos, o acerto exato é zero e a escolha forçada acerta um entre "
        "cento e dezoito, igual nas três versões: a métrica é válida, mas a tarefa não foi "
        "aprendida.",
        "Passe para a tabela do aparelho: 7,79 megabytes para o modelo, 230 para o cartão, 4.368 "
        "blocos, 656 milissegundos por palavra e 1,53 palavras por segundo. Diga o custo da "
        "compressão: a perplexidade sobe 8,22 por cento.",
        "Termine com a verificação de engenharia: 82 por cento dos blocos foram atualizados, e o "
        "cartão é aceito apenas se a impressão digital do modelo conferir.",
    ],
    # 9. Discussão e conclusão
    [
        "Resuma em três frases. Primeira: o efeito existe e está medido, mas é 16,7 vezes menor "
        "que o do artigo.",
        "Segunda: a explicação mais provável é orçamento, não arquitetura. O artigo treina a "
        "memória com um trilhão e cem bilhões de palavras; aqui são quarenta e oito milhões, o "
        "que dá 3,4 atualizações por bloco no nível mais profundo, com dezenove por cento dos "
        "blocos nunca tocados.",
        "Terceira: existe um teto, porque o modelo principal já está perto do acaso e o contexto "
        "é curto em comparação com o do artigo.",
        "No aparelho o comportamento é coerente: perplexidade 1,14 em documento decorado e entre "
        "dezesseis e trezentos em textos novos.",
        "Feche com o que falta: levar o banco para o programa embarcado, incluir um controle "
        "denso de mesmo custo e repetir com mais orçamento e mais sementes.",
    ],
]


def fill_notes(xml: str) -> tuple[str, int]:
    """Preenche a área de anotações de cada slide, na ordem em que aparecem."""
    paginas = list(re.finditer(r"<draw:page\b.*?</draw:page>", xml, re.S))
    edits: list[tuple[int, int, str]] = []
    for idx, pagina in enumerate(paginas):
        if idx >= len(NOTES) or not NOTES[idx]:
            continue
        corpo = "".join(f"<text:p>{html.escape(p, quote=False)}</text:p>" for p in NOTES[idx])
        bloco = re.search(r"<presentation:notes\b.*?</presentation:notes>", pagina.group(0), re.S)
        if bloco:
            notas = bloco.group(0)
            if "<draw:text-box/>" in notas:
                novo = notas.replace("<draw:text-box/>", f"<draw:text-box>{corpo}</draw:text-box>", 1)
            else:
                novo = re.sub(r"<draw:text-box>.*?</draw:text-box>",
                              f"<draw:text-box>{corpo}</draw:text-box>", notas, count=1, flags=re.S)
            ini = pagina.start() + bloco.start()
            fim = pagina.start() + bloco.end()
        else:
            novo = (
                '<presentation:notes draw:style-name="dp2"><draw:frame '
                'presentation:style-name="pr3" draw:text-style-name="P5" draw:layer="layout" '
                'svg:width="16.799cm" svg:height="13.364cm" svg:x="2.1cm" svg:y="14.107cm" '
                'presentation:class="notes" presentation:placeholder="true">'
                f"<draw:text-box>{corpo}</draw:text-box></draw:frame></presentation:notes>"
            )
            ini = fim = pagina.end() - len("</draw:page>")
        edits.append((ini, fim, novo))

    for ini, fim, novo in reversed(edits):
        xml = xml[:ini] + novo + xml[fim:]
    return xml, len(edits)


def rewrite_content(xml: str) -> tuple[str, int]:
    used = set()

    def repl(match: re.Match) -> str:
        opening, inner, closing = match.groups()
        text = html.unescape(re.sub(r"<[^>]+>", "", inner))
        for i, (old, new) in enumerate(REPLACEMENTS):
            if text == old and i not in used:
                used.add(i)
                style = re.search(r'<text:span text:style-name="([^"]+)"', inner)
                body = html.escape(new, quote=False)
                if style:
                    body = f'<text:span text:style-name="{style.group(1)}">{body}</text:span>'
                return opening + body + closing
        return match.group(0)

    xml = PARA.sub(repl, xml)
    missing = [old for i, (old, _) in enumerate(REPLACEMENTS) if i not in used]
    if missing:
        raise SystemExit("trechos não encontrados:\n  " + "\n  ".join(missing))
    return xml, len(used)


def add_arch_slide(xml: str) -> str | None:
    """Insere o slide dos dois fluxos antes de 'A arquitetura: banco FFN-Mem'."""
    if TITULO_ARQ in xml:
        return None
    marca = 'draw:name="Arquitetura"'
    i = xml.find(marca)
    if i < 0:
        raise SystemExit("slide 'Arquitetura' nao encontrado")
    ini = xml.rfind("<draw:page", 0, i)

    titulo = (
        '<draw:frame presentation:style-name="pr4" draw:layer="layout" svg:width="25.199cm" '
        'svg:height="1.6cm" svg:x="1.4cm" svg:y="1.4cm" presentation:class="title">'
        f'<draw:text-box><text:p>{TITULO_ARQ}</text:p></draw:text-box></draw:frame>'
    )
    imagem = (
        '<draw:frame draw:style-name="gr2" draw:text-style-name="P6" draw:layer="layout" '
        'svg:width="25cm" svg:height="9.43cm" svg:x="1.5cm" svg:y="3.3cm">'
        f'<draw:image xlink:href="{FIG3_MEMBER}" xlink:type="simple" xlink:show="embed" '
        'xlink:actuate="onLoad" draw:mime-type="image/png"><text:p/></draw:image></draw:frame>'
    )
    legenda = (
        '<draw:frame draw:style-name="gr3" draw:text-style-name="P8" draw:layer="layout" '
        'svg:width="25cm" svg:height="1.2cm" svg:x="1.5cm" svg:y="13cm"><draw:text-box>'
        '<text:p text:style-name="P8">A diferença é só a soma FFN-Mem: três blocos por camada '
        '(54 conexões), vindos do cartão SD pelo caminho da árvore.</text:p>'
        "</draw:text-box></draw:frame>"
    )
    pagina = (
        '<draw:page draw:name="Arquitetura comparada" draw:style-name="dp1" '
        'draw:master-page-name="Normal" presentation:presentation-page-layout-name="AL2T1">'
        '<office:forms form:automatic-focus="false" form:apply-design-mode="false"/>'
        f"{titulo}{imagem}{legenda}</draw:page>"
    )
    return xml[:ini] + pagina + xml[ini:]


def main() -> None:
    if not DECK.exists() or not FIG2.exists():
        sys.exit("deck ou figura ausente")

    backup = Path("apresentacao/backup")
    backup.mkdir(exist_ok=True)
    if not (backup / DECK.name).exists():
        shutil.copy2(DECK, backup / DECK.name)
    if PDF.exists() and not (backup / PDF.name).exists():
        shutil.copy2(PDF, backup / PDF.name)
    shutil.copy2(backup / DECK.name, DECK)

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "deck"
        with zipfile.ZipFile(DECK) as zf:
            names = zf.namelist()
            zf.extractall(root)

        content_path = root / "content.xml"
        xml = content_path.read_text(encoding="utf-8")
        xml, count = rewrite_content(xml)
        novo = add_arch_slide(xml)
        if novo is not None:
            xml = novo
        xml, n_notas = fill_notes(xml)
        content_path.write_text(xml, encoding="utf-8")
        shutil.copy2(FIG2, root / FIG2_MEMBER)
        shutil.copy2(FIG3, root / FIG3_MEMBER)

        # o manifesto precisa listar a imagem nova, senão o LibreOffice recusa o arquivo
        man_path = root / "META-INF/manifest.xml"
        man = man_path.read_text(encoding="utf-8")
        if "fig3_arquiteturas.png" not in man:
            entrada = (' <manifest:file-entry manifest:full-path="Pictures/fig3_arquiteturas.png"'
                       ' manifest:media-type="image/png"/>\n')
            man = man.replace("</manifest:manifest>", entrada + "</manifest:manifest>")
            man_path.write_text(man, encoding="utf-8")

        tmp_out = Path(tmp) / DECK.name
        with zipfile.ZipFile(tmp_out, "w") as zf:
            zf.write(root / "mimetype", "mimetype", compress_type=zipfile.ZIP_STORED)
            for name in names:
                if name == "mimetype":
                    continue
                zf.write(root / name, name, compress_type=zipfile.ZIP_DEFLATED)
            if FIG3_MEMBER not in names:
                zf.write(root / FIG3_MEMBER, FIG3_MEMBER, compress_type=zipfile.ZIP_DEFLATED)

        shutil.copy2(tmp_out, DECK)
        print(f"[deck] {count} parágrafos atualizados; figura 2 substituída; "
              f"slide de arquiteturas {'inserido' if novo is not None else 'já presente'}; "
              f"anotações em {n_notas} slides")

    if SOFFICE.exists():
        subprocess.run([str(SOFFICE), "--headless", "--convert-to", "pdf",
                        "--outdir", str(PDF.parent.resolve()), str(DECK.resolve())],
                       check=True)
        print(f"[deck] PDF regerado em {PDF}")
    else:
        print("[deck] LibreOffice não encontrado; PDF não regerado")


if __name__ == "__main__":
    main()
