# VeriLoop authorship header
# Authors: Willie Matombo, Tino Abel Tembo, Thelma Munyuki (joint)
# AI disclosure: this file was generated with an AI assistant (Claude, Anthropic) following our instructions.
# Human contribution: we chose the cascade-plus-guarantee direction, asked that API verification be used only where needed with a measurable error bound, reviewed the thresholds and the guarantee, and reported the escalation and cost behaviour that led to the long-page windows and the Haiku-only tiers.
"""Fetch cited pages robustly, with a disk cache.

Real sources fail in many ways, and each failure needs a different verdict: a dead link (404/410) means the
citation points nowhere; a blocked page (401/403/429) or a page whose text is rendered by JavaScript means we
could not check, which is different from the source not supporting the claim. The fetcher reports which case
happened so the verifier can say "unverifiable" instead of "refuted".

* HTML -> main text with trafilatura (tables kept), falling back to a tag stripper.
* PDF -> text with pypdf (first 40 pages).
* Retries with exponential backoff on 429/5xx and timeouts; per-host and global concurrency limits.
* Cache keyed by URL with a TTL; a stale cached copy is used when a refetch fails.
"""
from __future__ import annotations

import asyncio
import hashlib
import html as htmllib
import io
import json
import logging
import random
import re
import time
from pathlib import Path
from urllib.parse import urlsplit

from .types import Page

log = logging.getLogger(__name__)
UA = "Mozilla/5.0 (compatible; VeriLoop/2.0; +https://github.com/veriloop) research-verification"
MAX_BYTES = 6_000_000


def _strip_html(raw: str) -> str:
    raw = re.sub(r"(?is)<(script|style|noscript|svg|nav|footer|header)\b.*?</\1>", " ", raw)
    raw = re.sub(r"(?i)<br\s*/?>|</p>|</div>|</li>|</h\d>|</tr>", "\n", raw)
    raw = re.sub(r"(?s)<[^>]+>", " ", raw)
    text = htmllib.unescape(raw)
    return "\n".join(" ".join(line.split()) for line in text.splitlines() if line.strip())


def html_to_text(raw: str, url: str = "") -> tuple[str, str]:
    title = ""
    m = re.search(r"(?is)<title[^>]*>(.*?)</title>", raw)
    if m:
        title = " ".join(htmllib.unescape(m.group(1)).split())[:300]
    text = ""
    try:
        import trafilatura

        text = trafilatura.extract(raw, url=url or None, include_tables=True, include_comments=False,
                                   favor_recall=True) or ""
    except Exception as e:  # pragma: no cover - library edge cases
        log.debug("trafilatura failed on %s: %s", url, e)
    if len(text) < 200:
        fallback = _strip_html(raw)
        if len(fallback) > len(text):
            text = fallback
    return text, title


def pdf_to_text(data: bytes, max_pages: int = 40) -> str:
    from pypdf import PdfReader

    # Real-world PDFs are often damaged (broken /Pages trees, bad xref tables). pypdf raises on them in
    # several places, so every step is guarded: whatever text can be read is kept, and a PDF that cannot
    # be opened at all yields "" and the page is reported as unreadable instead of failing the job.
    try:
        reader = PdfReader(io.BytesIO(data), strict=False)
        pages = reader.pages
        n = len(pages)
    except Exception as e:
        log.info("unreadable PDF: %s", e)
        return ""
    parts = []
    for i in range(min(n, max_pages)):
        try:
            parts.append(pages[i].extract_text() or "")
        except Exception:
            continue
    return "\n".join(parts)


class PageCache:
    def __init__(self, root: str | Path, ttl_s: float = 7 * 86400):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.ttl = ttl_s

    def _path(self, url: str) -> Path:
        return self.root / (hashlib.sha256(url.encode()).hexdigest()[:32] + ".json")

    def get(self, url: str, allow_stale: bool = False) -> Page | None:
        p = self._path(url)
        if not p.exists():
            return None
        try:
            d = json.loads(p.read_text())
        except (OSError, ValueError):
            return None
        if not allow_stale and time.time() - d.get("fetched_at", 0) > self.ttl:
            return None
        return Page(**d, from_cache=True)

    def put(self, page: Page) -> None:
        d = {k: getattr(page, k) for k in ("url", "text", "status", "title", "fetched_at", "content_hash", "error")}
        tmp = self._path(page.url).with_suffix(".tmp")
        tmp.write_text(json.dumps(d))
        tmp.replace(self._path(page.url))


class PageFetcher:
    def __init__(self, cache_dir: str | Path = "data/page_cache", timeout_s: float = 20.0, retries: int = 2,
                 max_concurrency: int = 8, per_host: int = 2, ttl_s: float = 7 * 86400, client=None):
        self.cache = PageCache(cache_dir, ttl_s)
        self.timeout, self.retries = timeout_s, retries
        self._global = asyncio.Semaphore(max_concurrency)
        self._hosts: dict[str, asyncio.Semaphore] = {}
        self._per_host = per_host
        self._client = client

    def _host_sem(self, url: str) -> asyncio.Semaphore:
        host = urlsplit(url).netloc.lower()
        if host not in self._hosts:
            self._hosts[host] = asyncio.Semaphore(self._per_host)
        return self._hosts[host]

    async def _client_get(self):
        if self._client is None:
            import httpx

            self._client = httpx.AsyncClient(follow_redirects=True, timeout=self.timeout, headers={
                "User-Agent": UA, "Accept": "text/html,application/xhtml+xml,application/pdf,text/plain;q=0.9,*/*;q=0.5",
                "Accept-Language": "en;q=0.9"})
        return self._client

    async def fetch(self, url: str) -> Page:
        cached = self.cache.get(url)
        if cached:
            return cached
        async with self._global, self._host_sem(url):
            try:
                page = await self._fetch_live(url)
            except Exception as e:  # last line of defence: report the page, keep the job alive
                log.warning("fetch failed for %s: %s: %s", url, type(e).__name__, e)
                page = Page(url, status="unreachable", error=type(e).__name__, fetched_at=time.time())
        if page.status in ("ok",):
            self.cache.put(page)
            return page
        stale = self.cache.get(url, allow_stale=True)
        if stale and stale.readable:
            stale.error = f"live fetch failed ({page.status}); using cached copy"
            return stale
        if page.status in ("dead", "empty", "unsupported"):
            self.cache.put(page)  # remember permanent failures too
        return page

    async def _fetch_live(self, url: str) -> Page:
        import httpx

        client = await self._client_get()
        err = ""
        for attempt in range(self.retries + 1):
            try:
                r = await client.get(url)
                if r.status_code in (404, 410):
                    return Page(url, status="dead", error=f"HTTP {r.status_code}", fetched_at=time.time())
                if r.status_code in (401, 403, 451):
                    return Page(url, status="blocked", error=f"HTTP {r.status_code}", fetched_at=time.time())
                if r.status_code == 429 or r.status_code >= 500:
                    err = f"HTTP {r.status_code}"
                    raise httpx.HTTPStatusError(err, request=r.request, response=r)
                ctype = r.headers.get("content-type", "").lower()
                data = r.content[:MAX_BYTES]
                if "pdf" in ctype or url.lower().endswith(".pdf") or data[:5] == b"%PDF-":
                    text, title = await asyncio.to_thread(pdf_to_text, data), ""
                elif "html" in ctype or "xml" in ctype or data.lstrip()[:1] == b"<":
                    text, title = await asyncio.to_thread(html_to_text, r.text, str(r.url))
                elif ctype.startswith("text/") or "json" in ctype:
                    text, title = r.text, ""
                else:
                    return Page(url, status="unsupported", error=f"content-type {ctype}", fetched_at=time.time())
                text = text.strip()
                status = "ok" if len(text) >= 200 else "empty"
                if not text and data[:5] == b"%PDF-":
                    return Page(url, status="unsupported", error="PDF could not be read (damaged or scanned)",
                                fetched_at=time.time())
                return Page(url, text=text, status=status, title=title, fetched_at=time.time(),
                            content_hash=hashlib.sha256(text.encode()).hexdigest()[:16],
                            error=None if status == "ok" else "little or no text (page may need JavaScript)")
            except (httpx.TimeoutException, httpx.TransportError, httpx.HTTPStatusError) as e:
                err = err or type(e).__name__
                if attempt < self.retries:
                    await asyncio.sleep(min(8.0, 2 ** attempt + random.random()))
            except Exception as e:  # a parser or decoder failure on one page must never fail the whole job
                log.warning("could not read %s: %s: %s", url, type(e).__name__, e)
                return Page(url, status="unsupported", error=f"could not read content ({type(e).__name__})",
                            fetched_at=time.time())
        status = "blocked" if err.startswith("HTTP 429") else "unreachable"
        return Page(url, status=status, error=err, fetched_at=time.time())

    async def get_many(self, urls: list[str]) -> dict[str, Page]:
        urls = list(dict.fromkeys(urls))
        pages = await asyncio.gather(*(self.fetch(u) for u in urls))
        return dict(zip(urls, pages))

    async def aclose(self) -> None:
        if self._client is not None and hasattr(self._client, "aclose"):
            await self._client.aclose()


class StaticPages:
    """A fetcher over provided texts (user-supplied sources, tests, the offline demo)."""

    def __init__(self, texts: dict[str, str], titles: dict[str, str] | None = None):
        self.texts, self.titles = texts, titles or {}

    async def get_many(self, urls: list[str]) -> dict[str, Page]:
        out = {}
        for u in dict.fromkeys(urls):
            t = self.texts.get(u)
            out[u] = Page(u, text=t or "", status="provided" if t else "unreachable", title=self.titles.get(u, ""),
                          fetched_at=time.time(), error=None if t else "no text provided")
        return out

    async def aclose(self) -> None:
        return None
