#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Baixa TODOS os resultados de uma pesquisa do Google Acadêmico, seguindo a
paginação até o fim, e grava os dados em JSONL (incremental) e CSV.

O Google bloqueia requisições HTTP simples (CAPTCHA / "tráfego incomum"),
por isso o script usa um navegador real via Playwright com perfil
persistente. Quando aparece o CAPTCHA, ele pausa e espera você resolvê-lo
uma única vez; depois disso a sessão fica salva no perfil e não incomoda mais.

Uso:
    python scholar_download.py                     # usa a URL padrão (ICLR 2026)
    python scholar_download.py --headed            # mostra o navegador (recomendado)
    python scholar_download.py "https://scholar.google.com.br/scholar?q=..."
    python scholar_download.py --max-pages 5 --delay 8
    python scholar_download.py --pdf               # baixa também os PDFs encontrados
    python scholar_download.py --resume            # continua de onde parou

Cookies do seu navegador (evita o "não sou um robô" em muitos casos):
    python scholar_download.py --list-cookies                 # só lista o que existe
    python scholar_download.py --cookies-from-browser edge
    python scholar_download.py --cookies-from-browser chrome --browser-profile "Profile 8"

Requisitos:
    pip install playwright beautifulsoup4 lxml cryptography
    Usa o Chrome/Edge já instalado na máquina (não precisa baixar navegador).
"""

from __future__ import annotations

import argparse
import base64
import csv
import ctypes
import ctypes.wintypes as wintypes
import json
import os
import random
import re
import shutil
import sqlite3
import sys
import tempfile
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urljoin, urlparse, urlunparse

try:
    from bs4 import BeautifulSoup
except ImportError:  # pragma: no cover
    sys.exit("Falta a dependência: pip install beautifulsoup4 lxml")

DEFAULT_URL = (
    "https://scholar.google.com.br/scholar"
    "?start=0&q=site%3Aproceedings.iclr.cc%2Fpaper_files%2Fpaper%2F2026"
    "&hl=pt-BR&as_sdt=0%2C5"
)

RESULT_SEL = "div.gs_ri"

# Marcadores de bloqueio / CAPTCHA (pt-BR e en)
BLOCK_MARKERS = (
    "tráfego incomum",
    "trafego incomum",
    "unusual traffic",
    "não é um robô",
    "nao e um robo",
    "not a robot",
    "recaptcha",
    "detectamos tráfego",
    "our systems have detected",
    "sorry/index",
)

NO_RESULTS_MARKERS = (
    "não encontrou nenhum documento",
    "nao encontrou nenhum documento",
    "did not match any articles",
    "não correspondem a nenhum",
)

CSV_FIELDS = [
    "page_start",
    "position",
    "title",
    "authors_venue",
    "year",
    "snippet",
    "link",
    "pdf_link",
    "cited_by",
    "cited_by_url",
    "versions_url",
    "cluster_id",
    "scraped_at",
]


# --------------------------------------------------------------------------- #
# Cookies do navegador (Windows/Chromium: Edge, Chrome, Brave...)
# --------------------------------------------------------------------------- #
BROWSER_USER_DATA = {
    "edge": Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "Edge" / "User Data",
    "chrome": Path(os.environ.get("LOCALAPPDATA", "")) / "Google" / "Chrome" / "User Data",
    "brave": Path(os.environ.get("LOCALAPPDATA", "")) / "BraveSoftware" / "Brave-Browser" / "User Data",
}

# Cookies que caracterizam sessão Google logada (apenas os nomes são exibidos).
GOOGLE_SESSION_COOKIES = ("SID", "HSID", "SSID", "APISID", "SAPISID", "NID", "__Secure-1PSID", "__Secure-3PSID")

CHROMIUM_EPOCH_OFFSET = 11644473600  # segundos entre 1601-01-01 e 1970-01-01


class CookieError(RuntimeError):
    """Falha ao ler/decifrar cookies, com mensagem pronta para o usuário."""


class _DataBlob(ctypes.Structure):
    _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_char))]


def _dpapi_unprotect(data: bytes) -> bytes:
    """Descriptografa um blob protegido pelo DPAPI do usuário atual (Windows)."""
    blob_in = _DataBlob(
        len(data), ctypes.cast(ctypes.create_string_buffer(data), ctypes.POINTER(ctypes.c_char))
    )
    blob_out = _DataBlob()
    ok = ctypes.windll.crypt32.CryptUnprotectData(
        ctypes.byref(blob_in), None, None, None, None, 0, ctypes.byref(blob_out)
    )
    if not ok:
        raise CookieError(f"CryptUnprotectData falhou (erro {ctypes.get_last_error()})")
    out = ctypes.string_at(blob_out.pbData, blob_out.cbData)
    ctypes.windll.kernel32.LocalFree(blob_out.pbData)
    return out


def _master_key(user_data_dir: Path) -> bytes:
    """Obtém a chave AES (v10/v11) do 'Local State', descriptografada via DPAPI."""
    local_state = user_data_dir / "Local State"
    if not local_state.exists():
        raise CookieError(f"'Local State' não encontrado em {user_data_dir}")
    os_crypt = json.loads(local_state.read_text(encoding="utf-8")).get("os_crypt", {})
    encrypted_key = os_crypt.get("encrypted_key")
    if not encrypted_key:
        raise CookieError("'os_crypt.encrypted_key' ausente no Local State")
    raw = base64.b64decode(encrypted_key)
    if not raw.startswith(b"DPAPI"):
        raise CookieError("formato de chave não suportado (esperado prefixo DPAPI)")
    return _dpapi_unprotect(raw[5:])


def _decrypt_cookie(value: bytes, key: bytes) -> str | None:
    """Decifra encrypted_value de um cookie de navegador Chromium."""
    if not value:
        return None
    if value[:3] in (b"v10", b"v11"):
        nonce, payload = value[3:15], value[15:]
        try:
            from cryptography.hazmat.primitives.ciphers.aead import AESGCM

            plain = AESGCM(key).decrypt(nonce, payload, None)
        except ImportError:
            raise CookieError("Instale 'cryptography': pip install cryptography")
        except Exception:
            try:
                from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

                # Chrome antigo (< 80): AES-256-CBC com chave derivada de "peanuts".
                import hashlib

                legacy = hashlib.pbkdf2_hmac("sha1", b"peanuts", b"saltysalt", 1, 16)
                dec = Cipher(algorithms.AES(legacy), modes.CBC(b" " * 16)).decryptor()
                plain = dec.update(payload) + dec.finalize()
                pad = plain[-1] if plain else 0
                plain = plain[:-pad] if 0 < pad <= 16 else plain
            except Exception:
                return None
        return plain[32:].decode("utf-8", "replace")  # 32 B = hash do domínio
    if value[:3] == b"v20":
        raise CookieError(
            "os cookies usam criptografia v20 (app-bound): só o próprio navegador "
            "consegue decifrá-los.\n"
            "Alternativas: use --browser-profile com um perfil que use v10 (ex.: "
            "\"Profile 8\" do Chrome) ou rode sem importar cookies, deixando o script "
            "resolver o CAPTCHA uma vez com --headed."
        )
    try:
        return value.decode("utf-8")
    except UnicodeDecodeError:
        return None


def _copy_locked_sqlite(src: Path) -> Path:
    """Copia um banco SQLite que pode estar em uso pelo navegador."""
    dest = Path(tempfile.gettempdir()) / f"scholar_cookies_{os.getpid()}_{abs(hash(str(src))) % 9999}.db"
    try:
        shutil.copy2(src, dest)
        return dest
    except PermissionError:
        pass

    kernel32 = ctypes.windll.kernel32
    generic_read, open_existing = 0x80000000, 3
    share = 0x1 | 0x2 | 0x4  # READ | WRITE | DELETE
    handle = kernel32.CreateFileW(str(src), generic_read, share, None, open_existing, 0, None)
    if handle in (-1, ctypes.c_void_p(-1).value):
        raise CookieError(
            f"O navegador está usando '{src.name}' com exclusividade.\n"
            "Feche o navegador por completo (ou use outro perfil) e tente de novo."
        )
    try:
        chunks, buf = [], ctypes.create_string_buffer(1 << 16)
        while True:
            read = wintypes.DWORD(0)
            if not kernel32.ReadFile(handle, buf, len(buf), ctypes.byref(read), None) or not read.value:
                break
            chunks.append(buf.raw[: read.value])
        dest.write_bytes(b"".join(chunks))
        return dest
    finally:
        kernel32.CloseHandle(handle)


def available_profiles(user_data_dir: Path) -> list[str]:
    if not user_data_dir.exists():
        return []
    return sorted(
        p.name
        for p in user_data_dir.iterdir()
        if p.is_dir() and ((p / "Network" / "Cookies").exists() or (p / "Cookies").exists())
    )


def load_browser_cookies(
    browser: str = "auto",
    profile: str | None = None,
    domains: tuple[str, ...] = ("google.com", "google.com.br", "googleusercontent.com"),
    user_data_dir: Path | None = None,
) -> tuple[list[dict], dict]:
    """
    Lê e decifra os cookies do navegador para os domínios pedidos.

    Retorna (cookies no formato do Playwright, info) — os valores NUNCA são
    impressos nem gravados pelo script, só usados na sessão do navegador.
    """
    if os.name != "nt":
        raise CookieError("a importação de cookies é suportada apenas no Windows")

    candidates: list[tuple[str, Path]] = []
    if user_data_dir is not None:
        name = user_data_dir.name
        candidates.append((name, user_data_dir))
    else:
        names = ["edge", "chrome", "brave"] if browser == "auto" else [browser]
        for name in names:
            base = BROWSER_USER_DATA.get(name.lower())
            if base and base.exists():
                candidates.append((name, base))
    if not candidates:
        raise CookieError("nenhum navegador Chromium encontrado (Edge/Chrome/Brave)")

    info: dict = {"browser": "", "profile": "", "total": 0, "google": 0, "session": [], "skipped": []}

    for name, base in candidates:
        profiles = [profile] if profile else available_profiles(base)
        if not profiles:
            info["skipped"].append(f"{name}: nenhum perfil encontrado")
            continue

        # perfis com sessão Google primeiro (o ativo normalmente é o que interessa)
        scored: list[tuple[int, str, Path]] = []
        for prof in profiles:
            db = base / prof / "Network" / "Cookies"
            if not db.exists():
                db = base / prof / "Cookies"
            if not db.exists():
                continue
            try:
                tmp = _copy_locked_sqlite(db)
            except CookieError as exc:
                info["skipped"].append(f"{name}/{prof}: {str(exc).splitlines()[0]}")
                continue
            try:
                con = sqlite3.connect(f"file:{tmp}?mode=ro", uri=True)
                try:
                    n = con.execute(
                        "SELECT COUNT(*) FROM cookies WHERE host_key LIKE '%google%'"
                    ).fetchone()[0]
                finally:
                    con.close()
            finally:
                tmp.unlink(missing_ok=True)
            scored.append((n, prof, db))

        scored.sort(key=lambda t: -t[0])
        for n_google, prof, db in scored:
            if n_google == 0 and profile is None:
                continue
            try:
                key = _master_key(base)
            except CookieError as exc:
                info["skipped"].append(f"{name}/{prof}: {exc}")
                continue

            tmp = _copy_locked_sqlite(db)
            cookies: list[dict] = []
            try:
                con = sqlite3.connect(f"file:{tmp}?mode=ro", uri=True)
                try:
                    con.row_factory = sqlite3.Row
                    rows = con.execute(
                        "SELECT host_key, name, value, CAST(encrypted_value AS BLOB) AS enc,"
                        " path, expires_utc, is_secure, is_httponly, samesite FROM cookies"
                    ).fetchall()
                finally:
                    con.close()
            finally:
                for _ in range(5):  # Windows pode segurar o handle por instantes
                    try:
                        tmp.unlink(missing_ok=True)
                        break
                    except PermissionError:
                        time.sleep(0.1)

            seen_keys: set[tuple[str, str, str]] = set()
            for row in rows:
                host = row["host_key"] or ""
                if not any(d in host for d in domains):
                    continue
                key_dup = (host, row["name"], row["path"] or "/")
                if key_dup in seen_keys:
                    continue
                value = row["value"] or ""
                if not value:
                    try:
                        decrypted = _decrypt_cookie(row["enc"] or b"", key)
                    except CookieError as exc:
                        if "v20" in str(exc):
                            info["skipped"].append(f"{name}/{prof}: cookies v20 (app-bound)")
                            cookies = []
                            break
                        raise
                    if decrypted is None:  # não foi possível decifrar
                        continue
                    value = decrypted
                expires = row["expires_utc"] or 0
                same_site = {0: "None", 1: "Lax", 2: "Strict"}.get(row["samesite"])
                cookie = {
                    "name": row["name"],
                    "value": value,
                    "domain": host,
                    "path": row["path"] or "/",
                    "secure": bool(row["is_secure"]),
                    "httpOnly": bool(row["is_httponly"]),
                    "expires": -1 if not expires else expires / 1_000_000 - CHROMIUM_EPOCH_OFFSET,
                }
                if same_site:
                    cookie["sameSite"] = same_site
                cookies.append(cookie)
                seen_keys.add(key_dup)

            if not cookies:
                continue

            names = {c["name"] for c in cookies}
            info.update(
                browser=name,
                profile=prof,
                total=len(cookies),
                google=sum(1 for c in cookies if "google" in c["domain"]),
                session=[n for n in GOOGLE_SESSION_COOKIES if n in names],
            )
            return cookies, info

    detail = ("\n  " + "\n  ".join(info["skipped"])) if info["skipped"] else ""
    raise CookieError(
        "não foi possível importar cookies de sessão do Google."
        f"{detail}\n"
        "Dicas: feche o navegador e tente de novo, ou escolha explicitamente o perfil "
        "com sessão Google usando --browser-profile (veja --list-cookies)."
    )


def describe_cookies(cookies: list[dict], info: dict) -> str:
    """Resumo seguro (somente nomes/contagens, sem expor valores)."""
    hosts: dict[str, int] = {}
    for c in cookies:
        hosts[c["domain"]] = hosts.get(c["domain"], 0) + 1
    lines = [
        f"Cookies importados de {info['browser']}/{info['profile']}: "
        f"{info['total']} ({info['google']} de domínios Google)",
        "  domínios: " + ", ".join(f"{h} ({n})" for h, n in sorted(hosts.items())),
        "  sessão Google detectada: " + (", ".join(info["session"]) or "nenhuma"),
    ]
    if info["skipped"]:
        lines.append("  ignorados: " + "; ".join(info["skipped"]))
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Parsing (função pura: testável sem navegador)
# --------------------------------------------------------------------------- #
def _abs_url(href: str | None, base: str) -> str:
    """Normaliza hrefs relativos do Scholar para URL absoluta."""
    if not href:
        return ""
    href = href.strip()
    if href.startswith(("http://", "https://")):
        return href
    return urljoin(base, href)


def _text(node) -> str:
    if node is None:
        return ""
    return re.sub(r"\s+", " ", node.get_text(" ", strip=True)).strip()


def _extract_start(url: str) -> int:
    qs = parse_qs(urlparse(url).query)
    try:
        return int(qs.get("start", ["0"])[0])
    except (TypeError, ValueError):
        return 0


def with_start(url: str, start: int) -> str:
    """Devolve a mesma URL da pesquisa com o parâmetro start=N."""
    parts = urlparse(url)
    qs = parse_qs(parts.query, keep_blank_values=True)
    qs["start"] = [str(start)]
    return urlunparse(parts._replace(query=urlencode(qs, doseq=True)))


def parse_page(html: str, current_start: int = 0, base: str = "https://scholar.google.com.br/"):
    """
    Extrai os resultados de uma página do Scholar.

    Retorna (records, next_url, next_start). next_url é None quando não há
    próxima página (fim da paginação).
    """
    try:
        soup = BeautifulSoup(html, "lxml")
    except Exception:  # lxml ausente/quebrado
        soup = BeautifulSoup(html, "html.parser")

    scraped_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    records: list[dict] = []

    for pos, node in enumerate(soup.select(RESULT_SEL), start=1):
        h3 = node.select_one("h3.gs_rt")
        title = _text(h3)
        # remove os rótulos que o Scholar antepõe ao título: [PDF] [HTML] [B] [C] ...
        title = re.sub(
            r"^\s*(?:\[(?:PDF|HTML|DOC|DOCX|B|C|CITAÇÃO|CITACAO|CITATION|LIVRO|BOOK|"
            r"POSTER|SLIDES|VÍDEO|VIDEO)\]\s*)+",
            "",
            title,
            flags=re.IGNORECASE,
        )

        anchor = h3.find("a", href=True) if h3 else None
        link = _abs_url(anchor["href"], base) if anchor else ""

        meta = _text(node.select_one("div.gs_a"))
        years = re.findall(r"\b(?:19|20)\d{2}\b", meta)
        year = years[-1] if years else ""

        snippet = _text(node.select_one("div.gs_rs"))

        pdf_link = ""
        for a in node.select("div.gs_ggs a[href]"):
            href = _abs_url(a["href"], base)
            if ".pdf" in href.lower() or "pdf" in _text(a).lower():
                pdf_link = href
                break

        cited_by = ""
        cited_by_url = ""
        versions_url = ""
        cluster_id = ""
        for a in node.select("div.gs_fl a[href]"):
            label = _text(a).lower()
            href = _abs_url(a["href"], base)
            if not cluster_id:
                m = re.search(r"(?:cluster|cites)=(\d+)", href)
                if m:
                    cluster_id = m.group(1)
            if ("citado por" in label or "cited by" in label) and not cited_by_url:
                cited_by_url = href
                m = re.search(r"(\d[\d.,]*)", _text(a))
                if m:
                    cited_by = re.sub(r"\D", "", m.group(1)) or ""
            elif ("vers" in label) and not versions_url:
                versions_url = href

        records.append(
            {
                "page_start": current_start,
                "position": pos,
                "title": title,
                "authors_venue": meta,
                "year": year,
                "snippet": snippet,
                "link": link,
                "pdf_link": pdf_link,
                "cited_by": cited_by,
                "cited_by_url": cited_by_url,
                "versions_url": versions_url,
                "cluster_id": cluster_id,
                "scraped_at": scraped_at,
            }
        )

    # --- paginação: menor "start" maior que o atual dentro da barra de navegação
    next_url, next_start = None, None
    nav = soup.select_one("#gs_n") or soup.select_one("div.gs_r.gs_pg") or soup
    for a in nav.find_all("a", href=True):
        m = re.search(r"[?&](?:amp;)?start=(\d+)", a["href"])
        if not m:
            continue
        start = int(m.group(1))
        if start > current_start and (next_start is None or start < next_start):
            next_start, next_url = start, _abs_url(a["href"], base)

    # fallback: link "Próxima / Next" (algumas variantes de layout não usam start=)
    if next_url is None:
        for a in nav.find_all("a", href=True):
            label = (_text(a) + " " + (a.get("aria-label") or "")).strip().lower()
            if re.fullmatch(r"[>\u203a\u00bb]|pr[oó]xim[ao]|next|seguinte|mais", label):
                next_url = _abs_url(a["href"], base)
                next_start = current_start + 10
                break

    return records, next_url, next_start


def page_is_blocked(html: str) -> bool:
    low = html.lower()
    return any(m in low for m in BLOCK_MARKERS)


def block_kind(html: str) -> str | None:
    """
    Classifica o bloqueio:
      'ip'      -> "tráfego incomum na sua rede": bloqueio por IP, não há
                   CAPTCHA para resolver e cookies não ajudam;
      'captcha' -> desafio "não sou um robô", resolvível manualmente.
    """
    low = html.lower()
    if any(m in low for m in ("tráfego incomum", "trafego incomum", "unusual traffic",
                              "our systems have detected", "sorry/index")):
        return "ip"
    if any(m in low for m in ("não é um robô", "nao e um robo", "not a robot", "recaptcha")):
        return "captcha"
    return None


def blocked_ip(html: str) -> str:
    m = re.search(r"Endere[çc]o IP:\s*([0-9a-fA-F.:]+)", html)
    return m.group(1) if m else ""


def page_has_results(html: str) -> bool:
    return RESULT_SEL in html or 'class="gs_rt"' in html


def page_is_empty(html: str) -> bool:
    low = html.lower()
    return any(m in low for m in NO_RESULTS_MARKERS)


# --------------------------------------------------------------------------- #
# Navegador
# --------------------------------------------------------------------------- #
def launch_browser(p, args):
    """Abre um contexto persistente; tenta Chrome, Edge e por fim o Chromium do Playwright."""
    kwargs = dict(
        headless=not args.headed,
        locale="pt-BR",
        viewport={"width": 1366, "height": 900},
        ignore_default_args=["--enable-automation"],
        args=["--disable-blink-features=AutomationControlled"],
    )

    profile = Path(args.profile).expanduser().resolve()
    profile.mkdir(parents=True, exist_ok=True)

    last_error = None
    for channel in ([args.channel] if args.channel else ["chrome", "msedge", None]):
        try:
            ctx = p.chromium.launch_persistent_context(str(profile), channel=channel, **kwargs)
            if channel:
                print(f"  navegador: {channel}")
            return ctx
        except Exception as exc:  # canal não instalado
            last_error = exc
    raise SystemExit(f"Nao foi possivel abrir o navegador: {last_error}")


def goto(page, url: str, args, attempts: int = 3) -> None:
    for i in range(attempts):
        try:
            page.goto(url, wait_until="domcontentloaded", timeout=args.timeout * 1000)
            return
        except Exception as exc:
            if i == attempts - 1:
                raise SystemExit(f"Falha ao abrir {url}: {exc}")
            time.sleep(2 * (i + 1))


def wait_for_page(page, args) -> str:
    """
    Espera a página ficar pronta: resultados, "nenhum resultado" ou bloqueio.
    Em modo headed, pede ao usuário para resolver o CAPTCHA.
    """
    deadline = time.time() + args.timeout
    tries = 0
    while time.time() < deadline:
        html = page.content()
        if page_has_results(html) or page_is_empty(html):
            return html
        if page_is_blocked(html):
            tries += 1
            if tries > 4:
                raise SystemExit("Bloqueio persistente do Google Scholar. Tente mais tarde.")
            kind = block_kind(html)
            if kind == "ip":
                ip = blocked_ip(html)
                raise SystemExit(
                    "O Google bloqueou o IP desta rede por 'trafego incomum'"
                    + (f" (IP {ip})" if ip else "")
                    + ".\n"
                    "Nao ha CAPTCHA para resolver e cookies de sessao NAO contornam esse bloqueio:\n"
                    "  - aguarde de 15 a 60 minutos (o bloqueio e temporario) e rode de novo com --resume;\n"
                    "  - ou troque de rede (hotspot do celular / VPN) e rode de novo."
                )
            if not args.headed:
                raise SystemExit(
                    "O Google bloqueou esta sessão (CAPTCHA).\n"
                    "Rode novamente com --headed e resolva o CAPTCHA manualmente;\n"
                    "a sessão fica salva no perfil e nas próximas execuções não pede mais."
                )
            print("\n  >>> CAPTCHA / bloqueio detectado.")
            print("  >>> Resolva no navegador que abriu e volte aqui.")
            try:
                input("  >>> Pressione ENTER quando a lista de resultados aparecer... ")
            except EOFError:
                raise SystemExit(
                    "Nao foi possivel aguardar a resolucao do CAPTCHA (terminal sem entrada interativa)."
                )
            page.reload(wait_until="domcontentloaded")
            deadline = time.time() + args.timeout
            continue
        page.wait_for_timeout(1000)
    return page.content()


# --------------------------------------------------------------------------- #
# PDFs (opcional)
# --------------------------------------------------------------------------- #
def slugify(text: str, max_len: int = 90) -> str:
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    text = re.sub(r"[^\w\s.-]", "", text).strip()
    return re.sub(r"[\s_]+", "-", text)[:max_len] or "artigo"


def download_pdf(ctx, url: str, dest: Path, existing: set[str]) -> str:
    name = slugify(url.rsplit("/", 1)[-1].replace(".pdf", "")) + ".pdf"
    path = dest / name
    n = 2
    while path.name in existing or path.exists():
        path = dest / f"{name[:-4]}-{n}.pdf"
        n += 1
    try:
        resp = ctx.request.get(url, timeout=120_000, headers={"Referer": "https://scholar.google.com/"})
        if not resp.ok:
            return ""
        body = resp.body()
        if b"%PDF" not in body[:2048]:
            return ""
        path.write_bytes(body)
        existing.add(path.name)
        return str(path)
    except Exception:
        return ""


# --------------------------------------------------------------------------- #
# Persistência
# --------------------------------------------------------------------------- #
def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return out


def write_csv(path: Path, records: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)


def record_key(rec: dict) -> str:
    return (rec.get("title") or "").strip().lower() or (rec.get("link") or "").strip().lower()


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Baixa todos os resultados de uma pesquisa do Google Acadêmico (com paginação).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("url", nargs="?", default=DEFAULT_URL, help="URL da pesquisa (padrão: ICLR 2026)")
    p.add_argument("-o", "--out-dir", default="dados_scholar", help="pasta de saída")
    p.add_argument("--headed", dest="headed", action="store_true", help="mostra o navegador (recomendado)")
    p.add_argument("--headless", dest="headed", action="store_false", help="sem janela (pode ser bloqueado)")
    p.set_defaults(headed=True)
    p.add_argument("--profile", default=".scholar_profile", help="perfil persistente do navegador")
    p.add_argument("--channel", default=None, help="chrome | msedge (padrão: detecta)")
    p.add_argument("--delay", type=float, default=4.0, help="pausa base entre páginas (s)")
    p.add_argument("--jitter", type=float, default=2.5, help="variação aleatória da pausa (s)")
    p.add_argument("--max-pages", type=int, default=800, help="limite de páginas (Scholar para em ~100)")
    p.add_argument("--limit", type=int, default=0, help="limite aproximado de resultados únicos (0 = todos)")
    p.add_argument("--timeout", type=int, default=60, help="timeout por página (s)")
    p.add_argument("--pdf", action="store_true", help="baixa também os PDFs encontrados")
    p.add_argument("--resume", action="store_true", help="continua a partir do último estado salvo")
    p.add_argument("--quiet", action="store_true", help="não lista cada resultado")

    g = p.add_argument_group("cookies do navegador")
    g.add_argument(
        "--cookies-from-browser",
        nargs="?",
        const="auto",
        default=None,
        metavar="NAVEGADOR",
        help="importa cookies de sessão do Google (auto|edge|chrome|brave)",
    )
    g.add_argument("--browser-profile", default=None, help="perfil do navegador (ex.: 'Profile 8')")
    g.add_argument(
        "--cookies-dirs",
        default="google.com,google.com.br,googleusercontent.com",
        help="domínios cujos cookies serão importados (separados por vírgula)",
    )
    g.add_argument("--list-cookies", action="store_true", help="apenas lista os cookies encontrados e sai")
    return p


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    args = build_parser().parse_args(argv)

    # --list-cookies: só inspeciona o armazenamento do navegador e sai.
    if args.list_cookies:
        domains = tuple(d.strip() for d in args.cookies_dirs.split(",") if d.strip())
        try:
            cookies, info = load_browser_cookies(
                args.cookies_from_browser or "auto", args.browser_profile, domains
            )
        except CookieError as exc:
            print(f"Nao foi possivel ler os cookies: {exc}")
            return 1
        print(describe_cookies(cookies, info))
        return 0

    cookies: list[dict] = []
    cookies_info: dict = {}
    if args.cookies_from_browser or args.browser_profile:
        domains = tuple(d.strip() for d in args.cookies_dirs.split(",") if d.strip())
        try:
            cookies, cookies_info = load_browser_cookies(
                args.cookies_from_browser or "auto", args.browser_profile, domains
            )
            print(describe_cookies(cookies, cookies_info))
        except CookieError as exc:
            print(f"Nao foi possivel importar cookies: {exc}")
            return 1

    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        sys.exit("Falta o Playwright: pip install playwright")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "resultados.jsonl"
    csv_path = out_dir / "resultados.csv"
    state_path = out_dir / "estado.json"
    pdf_dir = out_dir / "pdfs"

    seen: dict[str, dict] = {}
    records: list[dict] = []
    if jsonl_path.exists():
        for rec in load_jsonl(jsonl_path):
            key = record_key(rec)
            if key and key not in seen:
                seen[key] = rec
                records.append(rec)
        print(f"Retomando: {len(records)} registros já existentes em {jsonl_path}")

    url = args.url
    start = _extract_start(url)
    pages_done = 0

    if args.resume and state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state.get("finished") and records:
            print(f"Execução anterior já concluída ({len(records)} registros). Nada a fazer.")
            return 0
        if state.get("next_url"):
            url, start = state["next_url"], state.get("next_start", 0)
            print(f"Retomando da página start={start}")

    started = time.time()
    with sync_playwright() as p:
        ctx = launch_browser(p, args)

        if cookies:
            try:
                ctx.add_cookies(cookies)
            except Exception as exc:
                # alguns cookies vazios (HSID/SSID) podem ser recusados pelo protocolo
                usable = [c for c in cookies if c.get("value")]
                if len(usable) == len(cookies):
                    raise
                ctx.add_cookies(usable)
                print(f"  aviso: {len(cookies) - len(usable)} cookie(s) vazio(s) ignorado(s) ({exc})")
            print(f"  {len(cookies)} cookies aplicados na sessao do navegador")

        page = ctx.pages[0] if ctx.pages else ctx.new_page()

        goto(page, url, args)
        html = wait_for_page(page, args)

        while True:
            recs, next_url, next_start = parse_page(html, _extract_start(page.url) or start, base=page.url)
            pages_done += 1

            new = 0
            with jsonl_path.open("a", encoding="utf-8") as fh:
                for rec in recs:
                    key = record_key(rec)
                    if not key or key in seen:
                        continue
                    seen[key] = rec
                    records.append(rec)
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    new += 1
                    if not args.quiet:
                        print(f"  [{len(records):3d}] {rec['title'][:95]}")

            print(
                f"Pagina {pages_done} (start={_extract_start(page.url)}): "
                f"{len(recs)} resultados, {new} novos, total {len(records)}"
            )

            if not recs:
                print("Pagina sem resultados - fim da busca.")
                break
            if pages_done > 1 and new == 0:
                print("Pagina sem registros novos (possivel repeticao) - fim da busca.")
                break
            if args.limit and len(records) >= args.limit:
                print(f"Limite de {args.limit} resultados atingido.")
                break
            if pages_done >= args.max_pages:
                print(f"Limite de {args.max_pages} paginas atingido.")
                break
            if next_url is None:
                print("Nao ha proxima pagina - paginacao concluida.")
                break
            if next_start is not None and next_start > 990:
                print("Google Scholar limita a busca aos 1000 primeiros resultados.")
                break

            state_path.write_text(
                json.dumps(
                    {"query": args.url, "next_url": next_url, "next_start": next_start,
                     "pages_done": pages_done, "records": len(records)},
                    ensure_ascii=False, indent=2,
                ),
                encoding="utf-8",
            )

            if args.pdf:
                pdf_dir.mkdir(exist_ok=True)
                names = {f.name for f in pdf_dir.glob("*.pdf")}
                for rec in recs:
                    if rec["pdf_link"]:
                        saved = download_pdf(ctx, rec["pdf_link"], pdf_dir, names)
                        if saved:
                            print(f"    PDF salvo: {Path(saved).name}")

            pause = args.delay + random.uniform(0, max(args.jitter, 0))
            print(f"  aguardando {pause:.1f}s ...")
            time.sleep(pause)
            goto(page, next_url, args)
            html = wait_for_page(page, args)

        ctx.close()

    write_csv(csv_path, records)
    state_path.write_text(
        json.dumps(
            {"query": args.url, "next_url": None, "next_start": None,
             "pages_done": pages_done, "records": len(records), "finished": True},
            ensure_ascii=False, indent=2,
        ),
        encoding="utf-8",
    )

    elapsed = time.time() - started
    print("\n" + "=" * 70)
    print(f"Pronto: {len(records)} resultados unicos em {pages_done} pagina(s), {elapsed:.0f}s")
    print(f"  JSONL: {jsonl_path.resolve()}")
    print(f"  CSV  : {csv_path.resolve()}")
    if args.pdf and pdf_dir.exists():
        print(f"  PDFs : {pdf_dir.resolve()} ({len(list(pdf_dir.glob('*.pdf')))} arquivos)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
