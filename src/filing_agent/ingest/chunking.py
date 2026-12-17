"""Split one filing section into chunks. Pure functions: No network, no database.

Pipeline for one section:
    make_units      one unit per line, each with its exact offsets in the filing
    split_oversized cut any paragraph bigger than the target into sentence-sized pieces
    make_blocks     group units: a heading/bullet travels with its paragraph, and a table
                    (caption + header lines + rows) is one atomic block
    split_table     the rare table bigger than the target is cut by rows
    chunk_section   pack blocks into chunks of about TARGET_TOKENS; each chunk after the first
                    starts with the last sentence or two of the one before (the overlap)

Two texts per chunk: `text` is an exact slice of the filing (what gets cited), and
`embed_body` is what gets embedded: no page furniture, and for a table that was cut,
the header lines repeated on every piece. make_header() builds the one-line prefix
("MSFT FY2024 10-K, Item 1A Risk Factors:") that goes in front of embed_body for the embedder
and never into the citation.
"""

import logging
import pathlib
import re
from dataclasses import dataclass, field

import semchunk

log = logging.getLogger(__name__)

TARGET_TOKENS = 350      # budget for the NEW content of a chunk body
OVERLAP_TOKENS = 50      # repeated from the previous chunk, on top of the budget: body <= ~400
MAX_EMBED_TOKENS = 512   # bge-base truncates here: anything past it is invisible to dense search
MAX_GLUE = 3     # heading/bullet lines that may be glued to the paragraph after them
MAX_HEADER = 3   # short lines directly above a table that count as its caption / column headers
MAX_HEADER_ROWS = 4  # leading rows with no real numbers (column headers) that join the header
ROW_SEP = " | "  # how html_to_txt writes the cells of a table row
MODEL = "BAAI/bge-base-en-v1.5"
# The tokenizer is saved here once (data/ is gitignored) and loaded from disk afterwards, so a run
# never contacts Hugging Face. Delete the folder to force a fresh download.
TOKENIZER_DIR = pathlib.Path(__file__).resolve().parents[3] / "data" / "models" / "bge-base-en-v1.5"

ITEM_TITLES = {"1A": "Risk Factors", "7": "Management's Discussion and Analysis"}

# Lines that are page furniture: "28", "PART I", "Item 1A", and the running page headers some
# filers repeat on every page (seen in CRM, ADBE, ORCL, NOW, NVDA). Whole line, nothing else.
FURNITURE_RE = re.compile(
    r"\d{1,3}|PART [IVX]+|ITEM \d+[A-C]?(?:, ?\d+[A-C]?)*|TABLE OF CONTENTS|INDEX TO FINANCIAL STATEMENTS",
    re.IGNORECASE,
)

# ORCL lays out bullet lists and footnotes as two-cell tables: "• | text" or "* | text".
# That is prose with a bullet in its own cell, not a table.
BULLET_ROW_RE = re.compile(r"^[•*·●■▪] \| ")

_tok = None


def load_tokenizer():
    """The embedding model's tokenizer, from the local copy; downloaded and saved only once."""
    from transformers import AutoTokenizer
    if TOKENIZER_DIR.exists():
        return AutoTokenizer.from_pretrained(str(TOKENIZER_DIR))      # a local folder: no network
    log.info("downloading the %s tokenizer once, into %s", MODEL, TOKENIZER_DIR)
    tok = AutoTokenizer.from_pretrained(MODEL)
    TOKENIZER_DIR.parent.mkdir(parents=True, exist_ok=True)
    tok.save_pretrained(str(TOKENIZER_DIR))
    return tok


def n_tokens(text: str, special: bool = False) -> int:
    """Token count using the embedding model's own tokenizer (loaded once).
    special=True also counts the [CLS]/[SEP] tokens the model adds: what it really sees."""
    global _tok
    if _tok is None:
        _tok = load_tokenizer()
    return len(_tok.encode(text, add_special_tokens=special))


@dataclass
class Unit:
    start: int  # offset into the WHOLE filing text
    end: int
    text: str
    kind: str   # "body" | "heading" | "bullet" | "row" | "furniture"


@dataclass
class Block:
    """A group of units that is never split apart (except an oversized table)."""
    units: list[Unit]                 # the lines inside the cited span
    kind: str = "prose"               # "prose" | "table"
    n_header: int = 0                 # tables: how many leading units are caption / header lines
    repeat: list[Unit] = field(default_factory=list)  # header lines repeated in the embedded text only
    is_overlap: bool = False          # copied from the end of the previous chunk


@dataclass
class Chunk:
    char_start: int
    char_end: int
    text: str        # exact slice of the filing: this is what gets cited
    embed_body: str  # same content without page furniture: this is what gets embedded
    tokens: int
    has_table: bool = False


def classify(line: str) -> str:
    if line == "•":
        return "bullet"
    if FURNITURE_RE.fullmatch(line):
        return "furniture"
    if BULLET_ROW_RE.match(line):
        return "body"
    if ROW_SEP in line:
        return "row"
    if len(line) < 60 and not line.endswith("."):
        return "heading"
    return "body"


def make_units(section_text: str, base_offset: int) -> list[Unit]:
    """One unit per non-empty line, each remembering its exact position in the filing."""
    units = []
    pos = 0
    for raw in section_text.splitlines(keepends=True):   # keepends: so pos stays exact
        line = raw.strip()
        if line:
            start = base_offset + pos + (len(raw) - len(raw.lstrip()))
            units.append(Unit(start, start + len(line), line, classify(line)))
        pos += len(raw)
    return units


_splitters: dict[int, object] = {}


def _split(text: str, size: int) -> list[tuple[str, int]]:
    """Cut text into sentence-ish pieces of at most `size` tokens: (piece, offset in text)."""
    if size not in _splitters:
        _splitters[size] = semchunk.chunkerify(n_tokens, chunk_size=size)
    pieces, spans = _splitters[size](text, offsets=True)
    return [(p, s) for p, (s, _) in zip(pieces, spans)]


def split_unit(unit: Unit) -> list[Unit]:
    """Split one oversized body line into sentence-sized pieces, keeping exact offsets."""
    return [
        Unit(unit.start + s, unit.start + s + len(p), p, "body")
        for p, s in _split(unit.text, TARGET_TOKENS)
    ]


def split_oversized(units: list[Unit]) -> list[Unit]:
    """Replace every body line bigger than the target with its pieces."""
    out = []
    for u in units:
        if u.kind == "body" and n_tokens(u.text) > TARGET_TOKENS:
            out.extend(split_unit(u))
        else:
            out.append(u)
    return out


def _continues_table(content: list[Unit], i: int) -> bool:
    """Is content[i] part of the table that is being collected?"""
    u = content[i]
    if u.kind == "row":
        return True
    # One short line between two rows (e.g. "($ in millions)") stays inside the table.
    return u.kind == "heading" and i + 1 < len(content) and content[i + 1].kind == "row"


_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
_DATE_RE = re.compile(r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2},?",
                      re.IGNORECASE)


def _is_header_like(u: Unit) -> bool:
    """A short caption line, or a row that holds only words, years and dates (no real figures)."""
    if u.kind == "heading":
        return True
    if u.kind != "row":
        return False
    stripped = _YEAR_RE.sub("", _DATE_RE.sub("", u.text))
    return not any(ch.isdigit() for ch in stripped)


def _header_len(table: list[Unit], n_above: int) -> int:
    """Lines above the first row, plus any column-header rows that start the table.
    At least one data row always remains. A table with no figures at all (a glossary of
    definitions, say) has no column headers, so only the lines above it count."""
    if all(_is_header_like(u) for u in table[n_above:]):
        return n_above
    n = n_above
    while n < len(table) - 1 and n - n_above < MAX_HEADER_ROWS and _is_header_like(table[n]):
        n += 1
    return n


def make_blocks(units: list[Unit]) -> list[Block]:
    """Group units into blocks.

    Prose: a heading or bullet travels with the paragraph after it.
    Table: a run of rows, plus up to MAX_HEADER short lines directly above it (caption,
    unit of measure, column headers), is one atomic block.
    Furniture is dropped here: it stays inside a chunk's span but is never embedded.
    """
    content = [u for u in units if u.kind != "furniture"]
    blocks, pending, i = [], [], 0
    while i < len(content):
        u = content[i]
        if u.kind == "row":
            header, older = pending[-MAX_HEADER:], pending[:-MAX_HEADER]
            if older:
                blocks.append(Block(older))
            pending = []
            table = list(header)
            while i < len(content) and _continues_table(content, i):
                table.append(content[i])
                i += 1
            blocks.append(Block(table, "table", n_header=_header_len(table, len(header))))
            continue
        pending.append(u)
        i += 1
        if u.kind == "body" or len(pending) > MAX_GLUE:
            blocks.append(Block(pending))
            pending = []
    if pending:                      # a heading with nothing after it
        blocks.append(Block(pending))
    return blocks


def block_text(block: Block) -> str:
    """What gets embedded for this block."""
    return "\n".join(u.text for u in block.repeat + block.units)


def split_table(block: Block) -> list[Block]:
    """Cut an oversized table by rows. Every piece after the first repeats the header
    lines in the embedded text (not in the cited span, which stays an exact slice)."""
    header, rows = block.units[:block.n_header], block.units[block.n_header:]
    header_tokens = n_tokens("\n".join(u.text for u in header)) if header else 0
    pieces, current, used = [], [], header_tokens
    for row in rows:
        t = n_tokens(row.text)
        if current and used + t > TARGET_TOKENS:
            pieces.append(current)
            current, used = [], header_tokens
        current.append(row)
        used += t
    if current:
        pieces.append(current)
    return [
        Block(header + rs, "table", n_header=len(header)) if k == 0
        else Block(rs, "table", repeat=header)
        for k, rs in enumerate(pieces)
    ]


def make_chunk(blocks: list[Block], section_text: str, base_offset: int) -> Chunk:
    units = [u for block in blocks for u in block.units]
    start, end = units[0].start, units[-1].end
    body = "\n".join(block_text(b) for b in blocks)
    return Chunk(
        char_start=start,
        char_end=end,
        text=section_text[start - base_offset : end - base_offset],
        embed_body=body,
        tokens=n_tokens(body),
        has_table=any(b.kind == "table" and len(b.units) - b.n_header >= 2 for b in blocks),
    )


def make_header(ticker: str, fiscal_year: int, item: str, form: str = "10-K") -> str:
    """The line put in front of a chunk for the embedder, so "we depend on a limited number
    of suppliers" is tied to whose filing it came from. Embedded, never cited."""
    title = ITEM_TITLES.get(item)
    return f"{ticker} FY{fiscal_year} {form}, Item {item}{' ' + title if title else ''}:\n"


def overlap_tail(blocks: list[Block]) -> Block | None:
    """The last sentence or two (up to OVERLAP_TOKENS) of a finished chunk, to start the next
    one with. Prose only: a table is never partly repeated. Offsets stay exact, so the next
    chunk's span simply begins a little earlier."""
    last = blocks[-1]
    if last.kind != "prose" or last.units[-1].kind != "body":
        return None
    unit = last.units[-1]
    pieces = _split(unit.text, OVERLAP_TOKENS)
    take, total = [], 0
    for piece, offset in reversed(pieces):
        t = n_tokens(piece)
        if take and total + t > OVERLAP_TOKENS:
            break
        if t > OVERLAP_TOKENS:          # an indivisible run longer than the budget: no overlap
            return None
        take.append((piece, offset))
        total += t
    first_piece, first_off = take[-1]
    last_piece, last_off = take[0]
    start, end = first_off, last_off + len(last_piece)
    tail = Unit(unit.start + start, unit.start + end, unit.text[start:end], "body")
    if tail.start <= blocks[0].units[0].start:   # would be the whole chunk: nothing new to say
        return None
    return Block([tail], is_overlap=True)


def chunk_section(section_text: str, base_offset: int) -> list[Chunk]:
    """base_offset = the section's char_start in the filing."""
    blocks = []
    for b in make_blocks(split_oversized(make_units(section_text, base_offset))):
        if b.kind == "table" and n_tokens(block_text(b)) > TARGET_TOKENS:
            blocks.extend(split_table(b))
        else:
            blocks.append(b)

    chunks, current, total = [], [], 0
    for block in blocks:
        t = n_tokens(block_text(block))
        if any(not b.is_overlap for b in current) and total + t > TARGET_TOKENS:
            chunks.append(make_chunk(current, section_text, base_offset))
            tail = overlap_tail(current)
            current, total = ([tail] if tail else []), 0   # the overlap does not use up the budget
        current.append(block)
        total += t
    if current:
        chunks.append(make_chunk(current, section_text, base_offset))
    return chunks
