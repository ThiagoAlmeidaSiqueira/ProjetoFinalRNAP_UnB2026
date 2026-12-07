#!/usr/bin/env python3
"""Analisa PDFs do ICLR com OpenCode Go e grava resultados incrementais em JSONL."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import uuid
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

try:
    import pymupdf
except ImportError:
    sys.exit("Dependência ausente. Instale com: pip install PyMuPDF")

try:
    from tqdm import tqdm
except ImportError:
    sys.exit("Dependência ausente. Instale com: pip install tqdm")

DEFAULT_ENDPOINT = "https://opencode.ai/inference/openai/v1/chat/completions"
DEFAULT_MODEL = "claude-haiku-5-5"
MAX_TEXT_CHARS = 100_000


def extract_pdf_text(path: Path) -> str:
    """Extrai texto do PDF até o limite, mantendo a ordem das páginas."""
    pieces: list[str] = []
    length = 0
    with pymupdf.open(path) as document:
        for page in document:
            remaining = MAX_TEXT_CHARS - length
            if remaining <= 0:
                break
            text = page.get_text("text")
            pieces.append(text[:remaining])
            length += min(len(text), remaining)
    return "\n".join(pieces).strip()[:MAX_TEXT_CHARS]


def completed_files(output: Path) -> set[str]:
    """Carrega IDs concluídos; linhas inválidas/incompletas não impedem retomada."""
    done: set[str] = set()
    if not output.exists():
        return done
    with output.open("r", encoding="utf-8") as file:
        for line in file:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if record.get("status") == "ok" and isinstance(record.get("file"), str):
                done.add(record["file"])
    return done


def append_jsonl(output: Path, record: dict[str, object]) -> None:
    with output.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")
        file.flush()
        os.fsync(file.fileno())


def request_analysis(
    text: str, filename: str, api_key: str, endpoint: str, model: str
) -> dict[str, object]:
    system_prompt = (
        "Você é um avaliador acadêmico. Analise o texto de um artigo científico e "
        "avalie a dificuldade técnica para um leitor de pós-graduação em aprendizado "
        "de máquina. Não confunda dificuldade de implementação com qualidade. "
        "Responda exclusivamente em JSON válido, sem markdown, com as chaves: "
        '"complexidade" (exatamente "fácil", "médio" ou "difícil"), '
        '"justificativa" (string concisa), "resumo" (string), '
        '"melhorias" (array de sugestões específicas e construtivas). '
        "Baseie a avaliação apenas no conteúdo fornecido; indique limitações quando "
        "o texto estiver incompleto."
    )
    payload = {
        "model": model,
        "temperature": 0.2,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": f"Arquivo: {filename}\n\nConteúdo extraído do PDF:\n{text}",
            },
        ],
    }
    session_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"iclr-paper:{filename}"))
    request = Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "iclr-paper-reviewer/1.0",
            "x-opencode-session": session_id,
        },
        method="POST",
    )
    with urlopen(request, timeout=300) as response:
        body = json.loads(response.read().decode("utf-8"))
    content = body["choices"][0]["message"]["content"]
    if isinstance(content, list):
        content = "".join(
            part.get("text", "") for part in content if isinstance(part, dict)
        )
    result = json.loads(content)
    complexity = result.get("complexidade")
    if complexity not in {"fácil", "médio", "difícil"}:
        raise ValueError(f"Complexidade inválida retornada pelo modelo: {complexity!r}")
    if not isinstance(result.get("melhorias"), list):
        raise ValueError("A resposta do modelo não contém 'melhorias' como lista.")
    if not isinstance(result.get("justificativa"), str) or not isinstance(
        result.get("resumo"), str
    ):
        raise ValueError("A resposta do modelo não contém justificativa/resumo textuais.")
    return result


def analyze_one(
    path: Path, api_key: str, endpoint: str, model: str, retries: int
) -> dict[str, object]:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    base: dict[str, object] = {
        "file": path.name,
        "sha256": digest,
        "model": model,
        "analyzed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    try:
        text = extract_pdf_text(path)
        if len(text) < 200:
            raise ValueError(
                "Pouco texto extraído. O PDF pode ser digitalizado; aplique OCR antes."
            )
        for attempt in range(retries + 1):
            try:
                result = request_analysis(text, path.name, api_key, endpoint, model)
                return {**base, **result, "status": "ok"}
            except HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")[:2000]
                if exc.code == 403 and model.endswith("-free"):
                    raise RuntimeError(
                        "HTTP 403: a API do OpenCode não permite modelos gratuitos "
                        "para clientes externos. Use o modelo dentro do OpenCode ou "
                        "configure um modelo Go/pago compatível com a API."
                    ) from exc
                if exc.code not in {429, 500, 502, 503, 504} or attempt == retries:
                    raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc
            except (URLError, TimeoutError) as exc:
                if attempt == retries:
                    raise RuntimeError(f"Falha de conexão: {exc}") from exc
            time.sleep(min(2**attempt, 30))
        raise RuntimeError("Todas as tentativas da API falharam.")
    except Exception as exc:
        return {**base, "status": "error", "error": str(exc)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf-dir", type=Path, default=Path("iclr2026_pdfs"))
    parser.add_argument("--output", type=Path, default=Path("iclr_analises.jsonl"))
    parser.add_argument("--endpoint", default=os.getenv("OPENCODE_API_URL", DEFAULT_ENDPOINT))
    parser.add_argument("--model", default=os.getenv("OPENCODE_MODEL", DEFAULT_MODEL))
    parser.add_argument("--limit", type=int, default=0, help="Limita artigos (teste).")
    parser.add_argument("--retries", type=int, default=3)
    args = parser.parse_args()

    api_key = os.getenv("OPENCODE_API_KEY")
    if not api_key:
        print(
            "Defina OPENCODE_API_KEY no ambiente. Não grave a chave no código-fonte.",
            file=sys.stderr,
        )
        return 2
    if not args.pdf_dir.is_dir():
        print(f"Pasta de PDFs não encontrada: {args.pdf_dir}", file=sys.stderr)
        return 2
    if args.retries < 0:
        parser.error("--retries não pode ser negativo")

    paths = sorted(args.pdf_dir.glob("*.pdf"))
    if not paths:
        print(f"Nenhum PDF encontrado em {args.pdf_dir}", file=sys.stderr)
        return 1

    done = completed_files(args.output)
    pending = [path for path in paths if path.name not in done]
    if args.limit:
        pending = pending[: args.limit]

    print(f"{len(done)} concluídos; {len(pending)} serão analisados.", flush=True)
    failures = 0
    for path in tqdm(pending, desc="Analisando artigos", unit="pdf"):
        record = analyze_one(path, api_key, args.endpoint, args.model, args.retries)
        append_jsonl(args.output, record)
        if record["status"] == "error":
            failures += 1
            tqdm.write(f"Falha em {path.name}: {record['error']}")
    print(f"Finalizado. Novos erros: {failures}. Resultado: {args.output.resolve()}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
