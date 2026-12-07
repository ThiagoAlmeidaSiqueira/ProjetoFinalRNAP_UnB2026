#!/usr/bin/env python3
"""Baixa os PDFs dos artigos listados nos anais do ICLR 2026."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import re
import sys
import time
from html.parser import HTMLParser
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin, urlparse
from urllib.request import Request, urlopen

try:
    from tqdm import tqdm
except ImportError:
    sys.exit("Falta a dependência tqdm. Instale com: pip install tqdm")

BASE_URL = "https://proceedings.iclr.cc"
INDEX_URL = f"{BASE_URL}/paper_files/paper/2026"
HASH_RE = re.compile(r"/paper_files/paper/2026/hash/([0-9a-f]{32})-Abstract-([A-Za-z0-9]+)\.html$")


class LinkParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: list[tuple[str, str, dict[str, str]]] = []
        self._href: str | None = None
        self._attrs: dict[str, str] = {}
        self._text: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() == "a":
            self._attrs = {key: value or "" for key, value in attrs}
            self._href = self._attrs.get("href")
            self._text = []

    def handle_data(self, data: str) -> None:
        if self._href is not None:
            self._text.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "a" and self._href is not None:
            self.links.append((self._href, " ".join(" ".join(self._text).split()), self._attrs))
            self._href = None


def fetch(url: str, timeout: int = 60) -> bytes:
    request = Request(url, headers={"User-Agent": "iclr-proceedings-downloader/1.0"})
    for attempt in range(5):
        try:
            with urlopen(request, timeout=timeout) as response:
                return response.read()
        except HTTPError as exc:
            if exc.code not in (429, 500, 502, 503, 504) or attempt == 4:
                raise
        except (URLError, TimeoutError):
            if attempt == 4:
                raise
        time.sleep(2**attempt)
    raise RuntimeError(f"Falha ao buscar {url}")


def collect_papers() -> dict[tuple[str, str], tuple[str, str]]:
    """Retorna hash/track -> título e página do artigo, seguindo a paginação."""
    papers: dict[tuple[str, str], tuple[str, str]] = {}
    visited: set[str] = set()
    queue = [INDEX_URL]
    while queue:
        page_url = queue.pop(0)
        if page_url in visited:
            continue
        visited.add(page_url)
        parser = LinkParser()
        parser.feed(fetch(page_url).decode("utf-8", errors="replace"))
        for href, title, attrs in parser.links:
            absolute = urljoin(page_url, href)
            match = HASH_RE.search(urlparse(absolute).path)
            if match:
                key = (match.group(1), match.group(2))
                papers.setdefault(key, (title or attrs.get("title", "") or key[0], absolute))
            elif urlparse(absolute).netloc == urlparse(BASE_URL).netloc:
                label = title.strip().lower()
                rel = attrs.get("rel", "").lower().split()
                if "next" in rel or label in {"next", "next »", "»", "seguinte"}:
                    if absolute not in visited:
                        queue.append(absolute)
    return papers


def safe_filename(value: str, max_length: int = 70) -> str:
    value = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "", value)
    value = re.sub(r"\s+", " ", value).strip(" .")
    return value[:max_length].rstrip(" .") or "artigo"


def existing_pdf(output: Path, paper_hash: str) -> Path | None:
    """Find downloads from both the old title-long naming and the shorter naming."""
    for candidate in output.glob(f"{paper_hash[:8]}_*.pdf"):
        if candidate.is_file() and candidate.stat().st_size > 0:
            return candidate
    return None


def session_fetch(url: str) -> bytes:
    return fetch(url, timeout=180)


def download_one(
    item: tuple[tuple[str, str], tuple[str, str]], output: Path, overwrite: bool
) -> tuple[str, str]:
    (paper_hash, _track), (title, abstract_url) = item
    try:
        parser = LinkParser()
        parser.feed(fetch(abstract_url).decode("utf-8", errors="replace"))
        pdf_url = next(
            (urljoin(abstract_url, href) for href, _, _ in parser.links
             if urlparse(href).path.lower().endswith(".pdf")
             and "-paper-" in urlparse(href).path.lower()),
            None,
        )
        if not pdf_url:
            return title, "PDF não encontrado na página do artigo"

        filename = f"{paper_hash[:8]}_{safe_filename(title)}.pdf"
        destination = output / filename
        previous = existing_pdf(output, paper_hash)
        if previous is not None and not overwrite:
            return previous.name, "já existe"

        data = session_fetch(pdf_url)
        if not data.startswith(b"%PDF-"):
            return filename, "resposta recebida não parece ser PDF"
        temporary = destination.with_suffix(".pdf.part")
        temporary.write_bytes(data)
        temporary.replace(destination)
        return filename, "baixado"
    except (HTTPError, URLError, TimeoutError, OSError, RuntimeError) as exc:
        return title, f"falha: {exc}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-o", "--output", type=Path, default=Path("iclr2026_pdfs"))
    parser.add_argument("-w", "--workers", type=int, default=60)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--list-only", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers deve ser pelo menos 1")
    print(f"Consultando {INDEX_URL} ...", flush=True)
    try:
        papers = collect_papers()
    except (HTTPError, URLError, TimeoutError, OSError, RuntimeError) as exc:
        print(f"Não foi possível ler o índice: {exc}", file=sys.stderr)
        return 1
    if not papers:
        print("Nenhum artigo encontrado; confira se o site está acessível.", file=sys.stderr)
        return 1
    print(f"{len(papers)} artigos encontrados.", flush=True)
    if args.list_only:
        for (paper_hash, track), (title, _) in papers.items():
            print(f"{paper_hash}-{track}\t{title}")
        return 0

    args.output.mkdir(parents=True, exist_ok=True)
    failures: list[str] = []
    counts = {"baixado": 0, "já existe": 0}
    pending = []
    for item in papers.items():
        (paper_hash, _track), (title, _) = item
        if not args.overwrite and existing_pdf(args.output, paper_hash) is not None:
            counts["já existe"] += 1
        else:
            pending.append(item)

    skipped = len(papers) - len(pending)
    if skipped:
        print(f"Retomada: {skipped} PDFs já existentes serão ignorados.", flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(download_one, item, args.output, args.overwrite): item
            for item in pending
        }
        with tqdm(total=len(papers), initial=skipped, desc="Baixando PDFs", unit="pdf") as progress:
            for future in as_completed(futures):
                name, status = future.result()
                if status in counts:
                    counts[status] += 1
                else:
                    failures.append(f"{name}\t{status}")
                progress.set_postfix(
                    baixados=counts["baixado"],
                    falhas=len(failures),
                    refresh=False,
                )
                progress.update(1)

    if failures:
        (args.output / "_falhas.txt").write_text("\n".join(failures), encoding="utf-8")
    print(
        f"Concluído: {counts['baixado']} baixados, {counts['já existe']} já existentes, "
        f"{len(failures)} falhas. Pasta: {args.output.resolve()}"
    )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
