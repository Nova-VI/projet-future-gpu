"""Corpus download, DOCX parsing and structural chunking.

3GPP specifications are distributed as zipped Word files. Their clause
headings use the styles Heading1..Heading9 (and H1..H9 variants) with the
clause number and title separated by a tab ("5.5.1.2.4\tRegistration
procedure ..."). We walk the document body in order, keep paragraphs and
tables, cut at every heading, then split each clause into word-bounded
chunks that never cross a clause boundary.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import re
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

from lxml import etree

from .config import PROCESSED, RAW, Document, registry

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
HEADING_STYLE = re.compile(r"^(?:Heading|H)(\d)$")
ANNEX = re.compile(r"^Annex\s+([A-Z]+)\s*\(([^)]*)\)\s*:?\s*(.*)$", re.S)
NUMBERED = re.compile(r"^([0-9A-Z]+(?:\.[0-9A-Za-z]+)*)\s*\t\s*(.*)$", re.S)
# Clauses without technical content for question answering.
SKIP_TITLES = re.compile(r"^(Foreword|References|Change history|Modal verbs terminology)\b", re.I)

CHUNK_WORDS = 300  # soft target
MAX_WORDS = 420  # hard cap for a single chunk
OVERLAP_WORDS = 60  # trailing context carried into the next chunk of the same clause


# --------------------------------------------------------------------------- download


def download(doc: Document) -> Path:
    """Fetch the archive (if absent), extract the .docx, record its SHA-256."""
    RAW.mkdir(parents=True, exist_ok=True)
    zpath = RAW / doc.archive_name
    if not zpath.exists() or not zipfile.is_zipfile(zpath):
        url = f"{registry()['base_url']}/{doc.archive}"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        partial = zpath.with_suffix(".zip.part")
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    payload = r.read()
                partial.write_bytes(payload)
                with zipfile.ZipFile(partial) as archive:
                    if archive.testzip() is not None:
                        raise zipfile.BadZipFile(f"corrupt archive: {url}")
                partial.replace(zpath)
                break
            except (OSError, http.client.HTTPException, urllib.error.URLError, zipfile.BadZipFile):
                partial.unlink(missing_ok=True)
                if attempt == 2:
                    raise
                time.sleep(attempt + 1)
    with zipfile.ZipFile(zpath) as z:
        names = [n for n in z.namelist() if n.lower().endswith(".docx")]
        if len(names) != 1:
            raise RuntimeError(f"{zpath}: expected one .docx, found {names}")
        docx = RAW / f"{doc.docx_stem}.docx"
        if not docx.exists():
            docx.write_bytes(z.read(names[0]))
    manifest_path = RAW / "MANIFEST.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    manifest[doc.doc_id] = {
        "spec": doc.spec,
        "version": doc.version,
        "release": doc.release,
        "archive": doc.archive,
        "sha256": hashlib.sha256(zpath.read_bytes()).hexdigest(),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    return docx


# --------------------------------------------------------------------------- parsing


@dataclass
class Clause:
    number: str
    title: str
    level: int
    path: list[str]  # ancestor headings, "number title"
    blocks: list[str] = field(default_factory=list)


def _text(el) -> str:
    parts = []
    for node in el.iter(f"{W}t", f"{W}tab", f"{W}br"):
        if node.tag == f"{W}t":
            parts.append(node.text or "")
        elif node.tag == f"{W}tab":
            parts.append("\t")
        else:
            parts.append("\n")
    return "".join(parts)


def _clean(s: str) -> str:
    s = s.replace("\xa0", " ")
    s = re.sub(r"[ \t]+", " ", s)
    return s.strip()


def _table_rows(tbl) -> list[str]:
    rows = []
    for tr in tbl.iter(f"{W}tr"):
        cells = [_clean(_text(tc)) for tc in tr.iter(f"{W}tc")]
        # Vertically merged continuation cells are empty in OOXML; drop empties only.
        # (No value dedup: bit-pattern columns legitimately repeat "0 | 0 | 1".)
        dedup = [c for c in cells if c]
        if dedup:
            rows.append(" | ".join(dedup))
    return rows


def _style(p) -> str:
    st = p.find(f"{W}pPr/{W}pStyle")
    return st.get(f"{W}val") if st is not None else ""


def _parse_heading(text: str, style_level: int) -> tuple[str, str, int] | None:
    text = text.replace("\xa0", " ").strip()
    if m := ANNEX.match(text):
        return m.group(1), _clean(m.group(3)) or f"Annex {m.group(1)}", 1
    if m := NUMBERED.match(text):
        number = m.group(1)
        return number, _clean(m.group(2)), number.count(".") + 1
    if text:  # unnumbered heading such as "Foreword"
        return "", _clean(text), style_level
    return None


def parse_docx(path: Path) -> list[Clause]:
    with zipfile.ZipFile(path) as z:
        root = etree.fromstring(z.read("word/document.xml"))
    body = root.find(f"{W}body")
    clauses: list[Clause] = []
    stack: list[tuple[int, str]] = []  # (level, "number title")
    current: Clause | None = None
    skipping = False
    for el in body:
        if el.tag == f"{W}p":
            style = _style(el)
            if style.startswith("TOC") or style == "TT":
                continue
            raw = _text(el)
            if m := HEADING_STYLE.match(style):
                parsed = _parse_heading(raw, int(m.group(1)))
                if parsed is None:
                    continue
                number, title, level = parsed
                while stack and stack[-1][0] >= level:
                    stack.pop()
                label = f"{number} {title}".strip()
                # Skipped clauses swallow their sub-clauses too.
                if SKIP_TITLES.match(title):
                    skipping, skip_level = True, level
                elif skipping and level <= skip_level:
                    skipping = False
                current = None
                if not skipping and number:
                    current = Clause(number, title, level, [s for _, s in stack])
                    clauses.append(current)
                stack.append((level, label))
                continue
            if current is not None and (t := _clean(raw)):
                current.blocks.append(t)
        elif el.tag == f"{W}tbl" and current is not None:
            current.blocks.extend(_table_rows(el))
    return clauses


# --------------------------------------------------------------------------- chunking


def _split_long(block: str) -> list[str]:
    words = block.split()
    if len(words) <= MAX_WORDS:
        return [block]
    step = MAX_WORDS - OVERLAP_WORDS
    return [" ".join(words[i : i + MAX_WORDS]) for i in range(0, len(words) - OVERLAP_WORDS, step)]


def chunk_clause(clause: Clause) -> list[str]:
    blocks = [piece for b in clause.blocks for piece in _split_long(b)]
    chunks: list[list[str]] = []
    cur: list[str] = []
    n = 0
    for b in blocks:
        bw = len(b.split())
        if cur and n + bw > CHUNK_WORDS:
            chunks.append(cur)
            # carry trailing blocks (up to OVERLAP_WORDS) as context
            carry, cw = [], 0
            for prev in reversed(cur):
                pw = len(prev.split())
                if cw + pw > OVERLAP_WORDS:
                    break
                carry.insert(0, prev)
                cw += pw
            cur, n = carry, cw
        cur.append(b)
        n += bw
    if cur:
        chunks.append(cur)
    return ["\n".join(c) for c in chunks]


def build_chunks(doc: Document, docx: Path) -> list[dict]:
    out = []
    for clause in parse_docx(docx):
        if not clause.blocks:
            continue
        for i, body in enumerate(chunk_clause(clause)):
            header = f"{doc.spec} (Rel-{doc.release}) §{clause.number} {clause.title}"
            if clause.path:
                header += "\nIn: " + " > ".join(clause.path)
            out.append(
                {
                    "id": f"{doc.doc_id}:{clause.number}:{i}",
                    "doc_id": doc.doc_id,
                    "spec": doc.spec,
                    "release": doc.release,
                    "version": doc.version,
                    "section": clause.number,
                    "title": clause.title,
                    "path": clause.path,
                    "part": i,
                    "text": f"{header}\n\n{body}",
                    "n_words": len(body.split()),
                }
            )
    return out


def ingest(doc: Document) -> Path:
    docx = download(doc)
    chunks = build_chunks(doc, docx)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    out = PROCESSED / f"{doc.doc_id}.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    return out


def load_chunks(doc_id: str) -> list[dict]:
    with open(PROCESSED / f"{doc_id}.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def stats(chunks: list[dict]) -> dict:
    words = [c["n_words"] for c in chunks]
    return {
        "chunks": len(chunks),
        "sections": len({c["section"] for c in chunks}),
        "words": sum(words),
        "mean_words": round(sum(words) / max(len(words), 1), 1),
        "max_words": max(words, default=0),
    }
