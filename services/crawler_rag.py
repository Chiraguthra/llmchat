"""
Production-ready-ish single-file pipeline for:
Frontier → Fetcher (+robots, per-domain politeness) → optional JS render (Playwright)
→ Extractor (trafilatura) → Parser/Sectionizer (BS4) → Deduper (SHA256)
→ Chunk/Embed (SentenceTransformers) → Upsert to Milvus → Recrawl scheduler.

⚠️ Notes
- This is a minimal, opinionated starter focused on clarity. Harden for your env (retries, metrics, etc.).
- Works with Milvus Standalone or Distributed (set MILVUS_HOST/PORT/USER/PASS).
- Renderer requires `playwright install chromium` run once.

Deps (pip):
  pip install httpx[http2] trafilatura beautifulsoup4 lxml feedparser pymilvus
  pip install sentence-transformers numpy tenacity aiolimiter
  pip install playwright && playwright install chromium
  pip install PyPDF2 python-docx requests

Env:
  MILVUS_HOST=127.0.0.1
  MILVUS_PORT=19530
  MILVUS_USER= # optional
  MILVUS_PASS= # optional

Run:
  python crawler_milvus_rag.py
"""
from __future__ import annotations
import asyncio
import contextlib
import dataclasses
import hashlib
import json
import os
import random
import re
import time
import tempfile
import mimetypes
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Iterable, List, Optional, Tuple
from urllib.parse import urlparse, urljoin, unquote

import httpx
import trafilatura
from bs4 import BeautifulSoup, NavigableString, Tag
from urllib.parse import urlparse, urljoin
from urllib import robotparser
import feedparser
from aiolimiter import AsyncLimiter
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from pymilvus import (
    connections, FieldSchema, CollectionSchema, DataType, Collection,
    utility
)
import numpy as np
from sentence_transformers import SentenceTransformer
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import Config

# Document processing imports
import PyPDF2
import docx
import requests
from io import BytesIO

# ---------------------------- Config ----------------------------
MILVUS_COLLECTION = os.environ.get("MILVUS_COLLECTION", Config.MILVUS_CRAWLER_COLLECTION_NAME)
EMBED_MODEL_NAME = os.environ.get("EMBED_MODEL", Config.EMBEDDING_MODEL)
CHUNK_TOKENS = int(os.environ.get("CHUNK_TOKENS", 400))
CHUNK_OVERLAP = int(os.environ.get("CHUNK_OVERLAP", 80))
TOPICS_LANG_WHITELIST = set(os.environ.get("LANG_WHITELIST", "en,hi").split(","))
MAX_CONCURRENCY = int(os.environ.get("MAX_CONCURRENCY", 2))
REQUEST_TIMEOUT = float(os.environ.get("REQUEST_TIMEOUT", 25))
PER_DOMAIN_RPS = float(os.environ.get("PER_DOMAIN_RPS", 1.0))  # polite default: 1 req/sec/domain
RENDER_JS_HEURISTIC_SCRIPT_RATIO = float(os.environ.get("RENDER_JS_RATIO", 0.35))
USER_AGENT = os.environ.get("CRAWLER_UA", "RAGUser/1.0")

# Seeds from env or Config; comma-separated URLs
_seeds_env = os.environ.get("CRAWLER_SEEDS", Config.CRAWLER_SEEDS)
SEEDS = [s.strip() for s in _seeds_env.split(",") if s.strip()] or [
    "https://www.fcc.gov/",
    "https://www.fcc.gov/document/fcc-proposes-improvements-wireless-e911-location-accuracy-rules",
]

# Optional max pages to crawl in a single run (useful when called from API)
MAX_PAGES_DEFAULT = int(os.environ.get("CRAWLER_MAX_PAGES", 0))  # 0 means unlimited

# ---------------------------- Utilities ----------------------------

def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def sha256_hex(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8", errors="ignore")).hexdigest()


def normalize_whitespace(text: str) -> str:
    text = re.sub(r"\u00A0", " ", text)
    text = re.sub(r"[ \t\r\f]+", " ", text)
    text = re.sub(r"\n{2,}", "\n\n", text)
    return text.strip()


# ---------------------------- Document Processing ----------------------------

@dataclasses.dataclass
class DocumentInfo:
    url: str
    filename: str
    mime_type: str
    content: bytes
    size: int
    last_modified: Optional[str] = None
    etag: Optional[str] = None


class DocumentProcessor:
    """Handles downloading and processing of documents from web URLs"""
    
    SUPPORTED_MIME_TYPES = {
        'application/pdf': '.pdf',
        'application/vnd.openxmlformats-officedocument.wordprocessingml.document': '.docx',
        'application/msword': '.doc',
        'text/plain': '.txt',
        'text/html': '.html',
        'text/csv': '.csv',
        'application/vnd.ms-excel': '.xls',
        'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet': '.xlsx',
        'application/vnd.ms-powerpoint': '.ppt',
        'application/vnd.openxmlformats-officedocument.presentationml.presentation': '.pptx'
    }
    
    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': USER_AGENT,
            'Accept': '*/*'
        })
    
    def is_supported_document(self, url: str, mime_type: Optional[str] = None) -> bool:
        """Check if the URL points to a supported document type"""
        if mime_type:
            return mime_type in self.SUPPORTED_MIME_TYPES
        
        # Try to guess from URL extension
        parsed = urlparse(url)
        path = parsed.path.lower()
        for ext in self.SUPPORTED_MIME_TYPES.values():
            if path.endswith(ext):
                return True
        
        return False
    
    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=10))
    def download_document(self, url: str) -> Optional[DocumentInfo]:
        """Download a document from a web URL"""
        try:
            response = self.session.get(url, timeout=30, stream=True)
            response.raise_for_status()
            
            # Get content
            content = response.content
            size = len(content)
            
            # Determine filename
            filename = self._get_filename(url, response.headers.get('content-disposition'))
            
            # Get MIME type
            mime_type = response.headers.get('content-type', '').split(';')[0].strip()
            
            # Check if it's a supported document
            if not self.is_supported_document(url, mime_type):
                return None
            
            return DocumentInfo(
                url=url,
                filename=filename,
                mime_type=mime_type,
                content=content,
                size=size,
                last_modified=response.headers.get('last-modified'),
                etag=response.headers.get('etag')
            )
            
        except Exception as e:
            print(f"Error downloading document from {url}: {e}")
            return None
    
    def _get_filename(self, url: str, content_disposition: Optional[str]) -> str:
        """Extract filename from URL or Content-Disposition header"""
        if content_disposition:
            # Parse Content-Disposition header
            import re
            filename_match = re.search(r'filename[^;=\n]*=(([\'"]).*?\2|[^;\n]*)', content_disposition)
            if filename_match:
                filename = filename_match.group(1).strip('"\'')
                if filename:
                    return filename
        
        # Fallback to URL path
        parsed = urlparse(url)
        path = unquote(parsed.path)
        filename = os.path.basename(path)
        
        if not filename or '.' not in filename:
            # Generate filename from URL
            domain = parsed.netloc.replace('.', '_')
            filename = f"{domain}_{hashlib.md5(url.encode()).hexdigest()[:8]}"
        
        return filename
    
    def extract_text_from_document(self, doc_info: DocumentInfo) -> str:
        """Extract text content from a downloaded document"""
        try:
            if doc_info.mime_type == 'application/pdf':
                return self._extract_pdf_text(doc_info.content)
            elif doc_info.mime_type == 'application/vnd.openxmlformats-officedocument.wordprocessingml.document':
                return self._extract_docx_text(doc_info.content)
            elif doc_info.mime_type == 'text/plain':
                return self._extract_txt_text(doc_info.content)
            elif doc_info.mime_type == 'text/html':
                return self._extract_html_text(doc_info.content)
            elif doc_info.mime_type == 'text/csv':
                return self._extract_csv_text(doc_info.content)
            else:
                print(f"Unsupported MIME type: {doc_info.mime_type}")
                return ""
                
        except Exception as e:
            print(f"Error extracting text from {doc_info.filename}: {e}")
            return ""
    
    def _extract_pdf_text(self, content: bytes) -> str:
        """Extract text from PDF content"""
        try:
            pdf_file = BytesIO(content)
            pdf_reader = PyPDF2.PdfReader(pdf_file)
            text = ""
            for page in pdf_reader.pages:
                text += page.extract_text() + "\n"
            return text.strip()
        except Exception as e:
            print(f"Error extracting PDF text: {e}")
            return ""
    
    def _extract_docx_text(self, content: bytes) -> str:
        """Extract text from DOCX content"""
        try:
            docx_file = BytesIO(content)
            doc = docx.Document(docx_file)
            text = ""
            for paragraph in doc.paragraphs:
                text += paragraph.text + "\n"
            return text.strip()
        except Exception as e:
            print(f"Error extracting DOCX text: {e}")
            return ""
    
    def _extract_txt_text(self, content: bytes) -> str:
        """Extract text from plain text content"""
        try:
            # Try different encodings
            for encoding in ['utf-8', 'latin-1', 'cp1252']:
                try:
                    return content.decode(encoding).strip()
                except UnicodeDecodeError:
                    continue
            return content.decode('utf-8', errors='ignore').strip()
        except Exception as e:
            print(f"Error extracting text: {e}")
            return ""
    
    def _extract_html_text(self, content: bytes) -> str:
        """Extract text from HTML content"""
        try:
            # Try different encodings
            for encoding in ['utf-8', 'latin-1', 'cp1252']:
                try:
                    html_text = content.decode(encoding)
                    break
                except UnicodeDecodeError:
                    continue
            else:
                html_text = content.decode('utf-8', errors='ignore')
            
            # Use trafilatura for better text extraction
            extracted = trafilatura.extract(html_text, include_comments=False, include_tables=True,
                                          include_images=False, with_metadata=True, output="json")
            if extracted:
                meta = json.loads(extracted)
                return meta.get("text", "").strip()
            
            # Fallback to BeautifulSoup
            soup = BeautifulSoup(html_text, "lxml")
            for tag in soup(["script", "style", "noscript", "iframe", "svg"]):
                tag.decompose()
            return soup.get_text("\n", strip=True)
            
        except Exception as e:
            print(f"Error extracting HTML text: {e}")
            return ""
    
    def _extract_csv_text(self, content: bytes) -> str:
        """Extract text from CSV content"""
        try:
            # Try different encodings
            for encoding in ['utf-8', 'latin-1', 'cp1252']:
                try:
                    csv_text = content.decode(encoding)
                    break
                except UnicodeDecodeError:
                    continue
            else:
                csv_text = content.decode('utf-8', errors='ignore')
            
            # Simple CSV to text conversion
            lines = csv_text.split('\n')
            text_lines = []
            for line in lines:
                if line.strip():
                    # Remove quotes and split by comma, then join with spaces
                    cells = [cell.strip().strip('"\'') for cell in line.split(',')]
                    text_lines.append(' '.join(cells))
            
            return '\n'.join(text_lines)
            
        except Exception as e:
            print(f"Error extracting CSV text: {e}")
            return ""


# ---------------------------- Frontier ----------------------------
@dataclasses.dataclass(order=True)
class FrontierItem:
    url: str
    tenant_id: str = "default"
    depth: int = 0
    priority: int = 0
    discovered_from: Optional[str] = None


class Frontier:
    """In-memory + per-run frontier. Swap with Redis/PG for persistence in prod."""
    def __init__(self):
        self.q: asyncio.PriorityQueue[Tuple[int, float, FrontierItem]] = asyncio.PriorityQueue()
        self.seen: set[str] = set()

    def seed(self, urls: Iterable[str], tenant_id: str = "default"):
        for u in urls:
            self.enqueue(FrontierItem(u, tenant_id=tenant_id))

    def enqueue(self, item: FrontierItem):
        if item.url in self.seen:
            return
        self.seen.add(item.url)
        # lower priority number → earlier; tie-breaker is time
        self.q.put_nowait((item.priority, time.time(), item))

    async def next(self) -> FrontierItem:
        _prio, _t, item = await self.q.get()
        return item


# ---------------------------- Robots + Politeness ----------------------------
class RobotsCache:
    def __init__(self):
        self.cache: Dict[str, robotparser.RobotFileParser] = {}

    async def allowed(self, url: str, user_agent: str) -> bool:
        domain = urlparse(url).netloc
        rp = self.cache.get(domain)
        if rp is None:
            robots_url = urljoin(f"https://{domain}", "/robots.txt")
            rp = robotparser.RobotFileParser()
            # robotparser works synchronously on content; fetch it:
            try:
                async with httpx.AsyncClient(timeout=10) as client:
                    r = await client.get(robots_url, headers={"User-Agent": user_agent})
                    if r.status_code == 200:
                        rp.parse(r.text.splitlines())
                    else:
                        rp.parse("")
            except Exception:
                rp.parse("")
            self.cache[domain] = rp
        return rp.can_fetch(user_agent, url)


class DomainLimiter:
    """Per-domain AsyncLimiter wrapper for politeness."""
    def __init__(self, rps: float):
        self.rps = max(rps, 0.1)
        self.limiters: Dict[str, AsyncLimiter] = {}

    def for_domain(self, url: str) -> AsyncLimiter:
        netloc = urlparse(url).netloc
        if netloc not in self.limiters:
            # rps → tokens per second, capacity 1
            self.limiters[netloc] = AsyncLimiter(max_rate=self.rps, time_period=1)
        return self.limiters[netloc]


# ---------------------------- Fetcher / Renderer ----------------------------
class FetchError(Exception):
    pass


class Fetcher:
    def __init__(self, robots: RobotsCache, limiter: DomainLimiter):
        self.robots = robots
        self.limiter = limiter
        self.client = httpx.AsyncClient(http2=True, headers={"User-Agent": USER_AGENT}, timeout=REQUEST_TIMEOUT, follow_redirects=True)

    def _needs_js(self, html: str) -> bool:
        if not html:
            return False
        soup = BeautifulSoup(html, "lxml")
        scripts = len(soup.find_all("script"))
        text_len = len(soup.get_text(" ", strip=True)) + 1
        return (scripts / max(text_len, 1)) > RENDER_JS_HEURISTIC_SCRIPT_RATIO

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=0.5, min=0.5, max=6), reraise=True,
           retry=retry_if_exception_type((httpx.HTTPError, FetchError)))
    async def fetch(self, url: str) -> Tuple[str, Dict[str, str]]:
        if not await self.robots.allowed(url, USER_AGENT):
            raise FetchError(f"Robots disallow: {url}")
        async with self.limiter.for_domain(url):
            r = await self.client.get(url)
        if r.status_code >= 400:
            raise FetchError(f"HTTP {r.status_code} for {url}")
        html = r.text
        headers = {k.lower(): v for k, v in r.headers.items()}
        # Heuristic: render if little readable text and many scripts
        if self._needs_js(html):
            rendered = await self.render_js(url)
            if rendered:
                html = rendered
        return html, headers

    async def render_js(self, url: str) -> Optional[str]:
        try:
            from playwright.async_api import async_playwright
        except ImportError:
            return None
        try:
            async with async_playwright() as p:
                browser = await p.chromium.launch(headless=True)
                context = await browser.new_context(user_agent=USER_AGENT)
                page = await context.new_page()
                await page.goto(url, timeout=REQUEST_TIMEOUT * 1000)
                # Let network settle a bit, capped
                with contextlib.suppress(Exception):
                    await page.wait_for_load_state("networkidle", timeout=5000)
                html = await page.content()
                await context.close()
                await browser.close()
                return html
        except Exception:
            return None

    async def close(self):
        await self.client.aclose()


# ---------------------------- Extractor / Parser ----------------------------
@dataclasses.dataclass
class Extracted:
    url: str
    canonical_url: Optional[str]
    title: Optional[str]
    text: str
    raw_html: Optional[str]
    published_at: Optional[datetime]
    lang: Optional[str]
    etag: Optional[str]
    last_modified: Optional[str]
    content_hash: str


def extract_readable(url: str, html: str, headers: Dict[str, str]) -> Extracted:
    # Trafilatura can also fetch; we supply html to keep a single client.
    meta_json = trafilatura.extract(html, include_comments=False, include_tables=True,
                                    include_images=False, with_metadata=True, output="json")
    canonical_url = None
    title = None
    text = ""
    lang = None
    published_at = None
    if meta_json:
        meta = json.loads(meta_json)
        canonical_url = meta.get("source") or url
        title = meta.get("title")
        text = meta.get("text") or ""
        lang = (meta.get("language") or "").lower() or None
        # Try published time from Trafilatura or HTTP headers
        dt = meta.get("date")
        if dt:
            with contextlib.suppress(Exception):
                published_at = datetime.fromisoformat(dt.replace("Z", "+00:00")).astimezone(timezone.utc)
    if not text:
        # Fallback: strip boilerplate manually
        soup = BeautifulSoup(html, "lxml")
        for tag in soup(["script", "style", "noscript", "iframe", "svg"]):
            tag.decompose()
        for tag in soup.find_all(True, {"class": re.compile(r"(nav|footer|header|ads?|promo)"), "id": re.compile(r"(nav|footer|header|ads?)")}):
            tag.decompose()
        text = soup.get_text("\n", strip=True)
        title = title or (soup.title.string.strip() if soup.title else None)
    text = normalize_whitespace(text)
    if lang and TOPICS_LANG_WHITELIST and lang not in TOPICS_LANG_WHITELIST:
        # Language filter: keep only whitelisted
        text = ""
    etag = headers.get("etag")
    last_modified = headers.get("last-modified")
    content_hash = sha256_hex(text) if text else sha256_hex(html or "")
    return Extracted(
        url=url,
        canonical_url=canonical_url,
        title=title,
        text=text,
        raw_html=None,
        published_at=published_at,
        lang=lang,
        etag=etag,
        last_modified=last_modified,
        content_hash=content_hash,
    )


# ---------------------------- Sectionizer / Chunker ----------------------------

def sectionize(html_text: str) -> List[Tuple[str, str]]:
    """Return [(section_path, section_text)] using headings. Input is plain text; best results with HTML.
    Here we assume we only have text; for HTML, you'd feed the HTML and preserve tables/pre.
    For simplicity, split by H1/H2 markers if present; else paragraph blocks.
    """
    # If the text still contains headings markers added by Trafilatura (e.g., \n# ), we can split.
    sections: List[Tuple[str, str]] = []
    blocks = re.split(r"\n(?=# )", html_text)
    if len(blocks) > 1:
        for i, b in enumerate(blocks):
            lines = b.splitlines()
            head = lines[0].lstrip("# ")[:120] if lines else f"Section {i+1}"
            body = "\n".join(lines[1:]) if len(lines) > 1 else ""
            if body.strip():
                sections.append((head, body))
    else:
        # Fallback: paragraphs grouped
        paras = [p.strip() for p in html_text.split("\n\n") if len(p.strip().split()) >= 5]
        chunk = []
        for p in paras:
            if sum(len(x.split()) for x in chunk) > 200:
                sections.append(("Paragraphs", "\n\n".join(chunk)))
                chunk = []
            chunk.append(p)
        if chunk:
            sections.append(("Paragraphs", "\n\n".join(chunk)))
    return sections


def chunk_text(text: str, max_tokens: int = CHUNK_TOKENS, overlap: int = CHUNK_OVERLAP) -> List[str]:
    # Crude token estimate by words (MiniLM ~ 1 token ≈ 0.75 word); good enough to bound
    words = text.split()
    max_words = int(max_tokens * 0.75)
    ov_words = int(overlap * 0.75)
    chunks = []
    i = 0
    while i < len(words):
        j = min(i + max_words, len(words))
        chunk = " ".join(words[i:j])
        if chunk:
            chunks.append(chunk)
        if j == len(words):
            break
        i = j - ov_words
        if i < 0:
            i = 0
    return chunks


# ---------------------------- Embeddings ----------------------------
class Embedder:
    def __init__(self, model_name: str = EMBED_MODEL_NAME):
        self.model = SentenceTransformer(model_name)
        self.dim = self.model.get_sentence_embedding_dimension()

    async def embed_batch(self, texts: List[str]) -> np.ndarray:
        loop = asyncio.get_running_loop()
        # Run blocking encode in thread pool
        vecs = await loop.run_in_executor(None, lambda: self.model.encode(texts, show_progress_bar=False, normalize_embeddings=True))
        return np.asarray(vecs, dtype="float32")


# ---------------------------- Milvus ----------------------------
class MilvusClient:
    def __init__(self):
        host = Config.MILVUS_HOST or os.environ.get("MILVUS_HOST", "127.0.0.1")
        port = Config.MILVUS_PORT or os.environ.get("MILVUS_PORT", "19530")
        user = os.environ.get("MILVUS_USER")
        password = os.environ.get("MILVUS_PASS")
        connections.connect(alias="default", host=host, port=port, user=user, password=password)
        self.collection = self._ensure_collection()

    def _ensure_collection(self) -> Collection:
        fields = [
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
            FieldSchema(name="tenant_id", dtype=DataType.VARCHAR, max_length=64),
            FieldSchema(name="url", dtype=DataType.VARCHAR, max_length=2048),
            FieldSchema(name="canonical_url", dtype=DataType.VARCHAR, max_length=2048),
            FieldSchema(name="title", dtype=DataType.VARCHAR, max_length=512),
            FieldSchema(name="section_path", dtype=DataType.VARCHAR, max_length=512),
            FieldSchema(name="published_at", dtype=DataType.INT64),  # epoch ms
            FieldSchema(name="lang", dtype=DataType.VARCHAR, max_length=8),
            FieldSchema(name="content_hash", dtype=DataType.VARCHAR, max_length=64),
            FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=Embedder().dim),
            FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=8192),
        ]
        schema = CollectionSchema(fields, description="Web chunks for RAG")
        if not utility.has_collection(MILVUS_COLLECTION):
            coll = Collection(MILVUS_COLLECTION, schema, consistency_level="Eventually")
            # Scalar indexes
            coll.create_index("content_hash", {"index_type": "Trie"})
            coll.create_index("tenant_id", {"index_type": "Trie"})
            # Vector index
            coll.create_index(
                field_name="embedding",
                index_params={"index_type": "HNSW", "metric_type": "COSINE", "params": {"M": 16, "efConstruction": 200}},
            )
        coll = Collection(MILVUS_COLLECTION)
        return coll

    def upsert(self, rows: List[Dict[str, Any]]):
        if not rows:
            return
        # Convert published_at to epoch ms
        def to_ms(dt: Optional[datetime]) -> Optional[int]:
            return int(dt.timestamp()*1000) if dt else None
        insert_data = [
            [r.get("tenant_id", "default") for r in rows],
            [r.get("url") for r in rows],
            [r.get("canonical_url") for r in rows],
            [r.get("title") for r in rows],
            [r.get("section_path") for r in rows],
            [to_ms(r.get("published_at")) if r.get("published_at") else 0 for r in rows],
            [r.get("lang") or "" for r in rows],
            [r.get("content_hash") for r in rows],
            [r.get("embedding").tolist() for r in rows],
            [r.get("text")[:8000] for r in rows],
        ]
        self.collection.insert(insert_data)
        # Load for search
        if not self.collection.is_empty:
            self.collection.load()

    def exists_hash(self, content_hash: str) -> bool:
        expr = f"content_hash == '{content_hash}'"
        res = self.collection.query(expr=expr, output_fields=["id"], limit=1)
        return len(res) > 0
    
    def upsert_document(self, document_data: Dict[str, Any], chunks: List[Dict[str, Any]]):
        """Insert document chunks with document metadata"""
        if not chunks:
            return
        
        # Convert published_at to epoch ms
        def to_ms(dt: Optional[datetime]) -> Optional[int]:
            return int(dt.timestamp()*1000) if dt else None
        
        insert_data = [
            [r.get("tenant_id", "default") for r in chunks],
            [r.get("url") for r in chunks],
            [r.get("canonical_url") for r in chunks],
            [r.get("title") for r in chunks],
            [r.get("section_path") for r in chunks],
            [to_ms(r.get("published_at")) if r.get("published_at") else 0 for r in chunks],
            [r.get("lang") or "" for r in chunks],
            [r.get("content_hash") for r in chunks],
            [r.get("embedding").tolist() for r in chunks],
            [r.get("text")[:8000] for r in chunks],
        ]
        
        self.collection.insert(insert_data)
        # Load for search
        if not self.collection.is_empty:
            self.collection.load()


# ---------------------------- Recrawl policy ----------------------------
@dataclasses.dataclass
class CrawlState:
    etag: Optional[str] = None
    last_modified: Optional[str] = None
    content_hash: Optional[str] = None
    last_ok: Optional[datetime] = None
    error_count: int = 0


def next_recrawl_delay(prev: Optional[CrawlState], changed: bool) -> timedelta:
    if prev is None or prev.last_ok is None:
        return timedelta(hours=6)
    # Exponential backoff for stable pages; faster for volatile
    if changed:
        return timedelta(hours=6)
    # unchanged → backoff up to 7 days
    base = 12  # hours
    mult = min(14, 1 + (utcnow() - prev.last_ok).days)
    hours = min(24*7, base * mult)
    return timedelta(hours=hours)


# ---------------------------- RSS/Sitemaps seeding ----------------------------
async def discover_from_seed(seed: str) -> List[str]:
    urls: List[str] = []
    if seed.endswith(".xml"):
        # assume RSS or sitemap
        if "sitemap" in seed.lower():
            async with httpx.AsyncClient(timeout=15) as client:
                r = await client.get(seed, headers={"User-Agent": USER_AGENT})
                if r.status_code == 200:
                    soup = BeautifulSoup(r.text, "xml")
                    for loc in soup.find_all("loc"):
                        u = loc.get_text(strip=True)
                        if u:
                            urls.append(u)
        else:
            fp = feedparser.parse(seed)
            for e in fp.entries:
                if e.get("link"):
                    urls.append(e.link)
    else:
        urls.append(seed)
    return urls


# ---------------------------- Crawler Orchestrator ----------------------------
class Pipeline:
    def __init__(self):
        self.frontier = Frontier()
        self.robots = RobotsCache()
        self.limiter = DomainLimiter(PER_DOMAIN_RPS)
        self.fetcher = Fetcher(self.robots, self.limiter)
        self.embedder = Embedder()
        self.milvus = MilvusClient()
        self.document_processor = DocumentProcessor()
        self.crawl_state: Dict[str, CrawlState] = {}
        self.processed_pages: int = 0
        self.processed_documents: int = 0

    async def seed(self, seeds: Optional[List[str]] = None):
        seed_urls: List[str] = []
        to_seed = seeds if seeds is not None else SEEDS
        for s in to_seed:
            discovered = await discover_from_seed(s)
            seed_urls.extend(discovered)
        self.frontier.seed(seed_urls)

    async def handle_url(self, item: FrontierItem):
        url = item.url
        
        # Check if this is a document URL
        if self.document_processor.is_supported_document(url):
            await self.handle_document_url(item)
            return
        
        # Regular web page processing
        prev = self.crawl_state.get(url)
        try:
            html, headers = await self.fetcher.fetch(url)
        except Exception as e:
            st = prev or CrawlState()
            st.error_count += 1
            self.crawl_state[url] = st
            return

        extracted = extract_readable(url, html, headers)
        changed = (extracted.content_hash != (prev.content_hash if prev else None))

        if not extracted.text:
            # nothing to store; schedule recrawl later
            delay = next_recrawl_delay(prev, changed=False)
            await self.schedule(url, delay, item.tenant_id)
            self.crawl_state[url] = CrawlState(
                etag=extracted.etag, last_modified=extracted.last_modified,
                content_hash=extracted.content_hash, last_ok=utcnow(), error_count=0
            )
            return

        if self.milvus.exists_hash(extracted.content_hash):
            # unchanged; schedule next
            delay = next_recrawl_delay(prev, changed=False)
            await self.schedule(url, delay, item.tenant_id)
            self.crawl_state[url] = CrawlState(
                etag=extracted.etag, last_modified=extracted.last_modified,
                content_hash=extracted.content_hash, last_ok=utcnow(), error_count=0
            )
            return

        # Sectionize → Chunk → Embed → Upsert
        sections = sectionize(extracted.text)
        rows: List[Dict[str, Any]] = []
        for section_title, section_text in sections:
            for chunk in chunk_text(section_text):
                rows.append({
                    "tenant_id": item.tenant_id,
                    "url": extracted.url,
                    "canonical_url": extracted.canonical_url or extracted.url,
                    "title": extracted.title or "",
                    "section_path": section_title,
                    "published_at": extracted.published_at or utcnow(),
                    "lang": extracted.lang or "",
                    "content_hash": sha256_hex(chunk)[:64],
                    "text": chunk,
                })
        if rows:
            embeddings = await self.embedder.embed_batch([r["text"] for r in rows])
            for r, vec in zip(rows, embeddings):
                r["embedding"] = vec
            self.milvus.upsert(rows)
            self.processed_pages += 1

        # Schedule recrawl
        delay = next_recrawl_delay(prev, changed=True)
        await self.schedule(url, delay, item.tenant_id)
        self.crawl_state[url] = CrawlState(
            etag=extracted.etag, last_modified=extracted.last_modified,
            content_hash=extracted.content_hash, last_ok=utcnow(), error_count=0
        )

        # Also enqueue discovered links (same domain; shallow)
        discovered = await self._discover_links(url, html)
        for u in discovered:
            self.frontier.enqueue(FrontierItem(u, tenant_id=item.tenant_id, depth=item.depth + 1, priority=item.priority+1, discovered_from=url))
    
    async def handle_document_url(self, item: FrontierItem):
        """Handle document URLs by downloading, parsing, and storing in Milvus"""
        url = item.url
        prev = self.crawl_state.get(url)
        
        try:
            # Download document
            doc_info = self.document_processor.download_document(url)
            if not doc_info:
                print(f"Failed to download document from {url}")
                return
            
            # Extract text from document
            text = self.document_processor.extract_text_from_document(doc_info)
            if not text:
                print(f"No text extracted from document {doc_info.filename}")
                return
            
            # Create content hash
            content_hash = sha256_hex(text)
            changed = (content_hash != (prev.content_hash if prev else None))
            
            # Check if document already exists
            if self.milvus.exists_hash(content_hash):
                print(f"Document {doc_info.filename} already exists in database")
                # Schedule recrawl
                delay = next_recrawl_delay(prev, changed=False)
                await self.schedule(url, delay, item.tenant_id)
                self.crawl_state[url] = CrawlState(
                    etag=doc_info.etag, last_modified=doc_info.last_modified,
                    content_hash=content_hash, last_ok=utcnow(), error_count=0
                )
                return
            
            # Chunk the document text
            chunks = chunk_text(text)
            if not chunks:
                print(f"No chunks created from document {doc_info.filename}")
                return
            
            # Prepare rows for insertion
            rows: List[Dict[str, Any]] = []
            for i, chunk in enumerate(chunks):
                rows.append({
                    "tenant_id": item.tenant_id,
                    "url": url,
                    "canonical_url": url,
                    "title": doc_info.filename,
                    "section_path": f"Page/Section {i+1}",
                    "published_at": utcnow(),
                    "lang": "en",  # Default to English, could be detected later
                    "content_hash": sha256_hex(chunk)[:64],
                    "text": chunk,
                })
            
            # Generate embeddings and insert
            if rows:
                embeddings = await self.embedder.embed_batch([r["text"] for r in rows])
                for r, vec in zip(rows, embeddings):
                    r["embedding"] = vec
                
                # Insert into Milvus
                self.milvus.upsert_document({
                    "url": url,
                    "filename": doc_info.filename,
                    "mime_type": doc_info.mime_type,
                    "size": doc_info.size
                }, rows)
                
                self.processed_documents += 1
                print(f"Successfully processed document {doc_info.filename} with {len(chunks)} chunks")
            
            # Schedule recrawl
            delay = next_recrawl_delay(prev, changed=True)
            await self.schedule(url, delay, item.tenant_id)
            self.crawl_state[url] = CrawlState(
                etag=doc_info.etag, last_modified=doc_info.last_modified,
                content_hash=content_hash, last_ok=utcnow(), error_count=0
            )
            
        except Exception as e:
            print(f"Error processing document {url}: {e}")
            st = prev or CrawlState()
            st.error_count += 1
            self.crawl_state[url] = st

    async def _discover_links(self, base_url: str, html: str) -> List[str]:
        soup = BeautifulSoup(html, "lxml")
        base = urlparse(base_url)
        urls = []
        for a in soup.find_all("a", href=True):
            href = a["href"].strip()
            if href.startswith("#"):
                continue
            absu = urljoin(base_url, href)
            u = urlparse(absu)
            if u.scheme in ("http", "https") and u.netloc == base.netloc:
                urls.append(absu)
        # de-dup
        return list(dict.fromkeys(urls))[:50]

    async def schedule(self, url: str, delay: timedelta, tenant_id: str):
        when = utcnow() + delay
        # Re-enqueue with time-based priority
        prio = int(when.timestamp())
        self.frontier.enqueue(FrontierItem(url=url, tenant_id=tenant_id, priority=prio))

    async def run(self, max_pages: Optional[int] = None, seeds: Optional[List[str]] = None):
        await self.seed(seeds)
        workers = [asyncio.create_task(self.worker(i, max_pages)) for i in range(MAX_CONCURRENCY)]
        await asyncio.gather(*workers)

    async def worker(self, wid: int, max_pages: Optional[int]):
        while True:
            if max_pages and self.processed_pages >= max_pages:
                break
            item = await self.frontier.next()
            await self.handle_url(item)


# ---------------------------- Entry ----------------------------
def run_crawler_sync(seeds: Optional[List[str]] = None, max_pages: Optional[int] = None):
    target_pages = max_pages if max_pages is not None else (MAX_PAGES_DEFAULT if MAX_PAGES_DEFAULT > 0 else None)
    asyncio.run(Pipeline().run(max_pages=target_pages, seeds=seeds))


def process_document_url(url: str, tenant_id: str = "default") -> bool:
    """Process a single document URL and insert into Milvus database"""
    try:
        # Create document processor
        doc_processor = DocumentProcessor()
        
        # Check if URL is a supported document
        if not doc_processor.is_supported_document(url):
            print(f"URL {url} is not a supported document type")
            return False
        
        # Download document
        doc_info = doc_processor.download_document(url)
        if not doc_info:
            print(f"Failed to download document from {url}")
            return False
        
        # Extract text
        text = doc_processor.extract_text_from_document(doc_info)
        if not text:
            print(f"No text extracted from document {doc_info.filename}")
            return False
        
        # Create chunks
        chunks = chunk_text(text)
        if not chunks:
            print(f"No chunks created from document {doc_info.filename}")
            return False
        
        # Initialize Milvus and embedder
        milvus = MilvusClient()
        embedder = Embedder()
        
        # Prepare rows for insertion
        rows = []
        for i, chunk in enumerate(chunks):
            rows.append({
                "tenant_id": tenant_id,
                "url": url,
                "canonical_url": url,
                "title": doc_info.filename,
                "section_path": f"Page/Section {i+1}",
                "published_at": utcnow(),
                "lang": "en",
                "content_hash": sha256_hex(chunk)[:64],
                "text": chunk,
            })
        
        # Generate embeddings
        embeddings = asyncio.run(embedder.embed_batch([r["text"] for r in rows]))
        for r, vec in zip(rows, embeddings):
            r["embedding"] = vec
        
        # Insert into Milvus
        milvus.upsert_document({
            "url": url,
            "filename": doc_info.filename,
            "mime_type": doc_info.mime_type,
            "size": doc_info.size
        }, rows)
        
        print(f"Successfully processed document {doc_info.filename} with {len(chunks)} chunks")
        return True
        
    except Exception as e:
        print(f"Error processing document {url}: {e}")
        return False


def process_document_urls(urls: List[str], tenant_id: str = "default") -> Dict[str, bool]:
    """Process multiple document URLs and return results"""
    results = {}
    for url in urls:
        print(f"Processing document: {url}")
        results[url] = process_document_url(url, tenant_id)
    return results


if __name__ == "__main__":
    try:
        run_crawler_sync()
    except KeyboardInterrupt:
        print("Stopped.")
