"""Stream-extract and clean medical articles from a Wikipedia XML dump.

Produces JSONL documents compatible with ``src.chunking.fixed`` and
``src.chunking.structure`` while keeping memory usage constant on full
``frwiki-latest-pages-articles.xml.bz2`` dumps.

Usage:
    python -m src.ingestion.wiki_extract data/raw/frwiki-latest-pages-articles.xml.bz2 \
        --output data/processed/wiki_docs.jsonl --version 2026-11
"""
from __future__ import annotations

import argparse
import bz2
import html
import json
import re
import unicodedata
import xml.etree.ElementTree as ET
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import TextIO
from urllib.parse import quote

from pydantic import BaseModel, Field

from src.common.schemas import Lang

# Sections that carry references or navigation rather than medical facts.
_IGNORED_SECTIONS = {
    "notes et references",
    "references",
    "voir aussi",
    "articles connexes",
    "liens externes",
    "bibliographie",
    "annexes",
    "notes",
    "sources",
    "see also",
    "external links",
    "further reading",
}

MEDICAL_CATEGORY_KEYWORDS = (
    "médecine",
    "medecine",
    "maladie",
    "syndrome",
    "pathologie",
    "médicament",
    "medicament",
    "pharmacolog",
    "thérapeutique",
    "therapeutique",
    "chirurgi",
    "cardiolog",
    "pneumolog",
    "neurolog",
    "néphrolog",
    "nephrolog",
    "endocrinolog",
    "diabète",
    "diabete",
    "gastro",
    "hépatolog",
    "hepatolog",
    "infectiolog",
    "hématolog",
    "hematolog",
    "pédiatri",
    "pediatri",
    "gynécolog",
    "gynecolog",
    "obstétri",
    "obstetri",
    "psychiatri",
    "dermatolog",
    "ophtalmolog",
    "oto-rhino",
    "rhumatolog",
    "oncolog",
    "cancer",
    "tumeur",
    "urgence",
    "réanimation",
    "reanimation",
    "anatomie",
    "physiolog",
    "sémiologie",
    "semiologie",
    "diagnostic",
    "clinique",
    "épidémiolog",
    "epidemiolog",
    "immunolog",
    "urolog",
    "orthopéd",
    "orthoped",
    "antibiotique",
    "vaccin",
    "medicine",
    "disease",
    "drug",
)

# Keyword map for Tunisian résidanat specialties (normalized, accent-free).
MODULE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "cardiologie": (
        "cardiolog",
        "cardiaque",
        "hypertension",
        "infarctus",
        "insuffisance cardiaque",
        "arythmie",
        "coronarien",
        "fibrillation",
        "valvulopathie",
        "endocardite",
        "pericardite",
        "embolie pulmonaire",
        "thrombose veineuse",
    ),
    "pneumologie": (
        "pneumolog",
        "pulmonaire",
        "asthme",
        "bpco",
        "pneumonie",
        "tuberculose",
        "pleuresie",
        "pneumothorax",
        "bronchite",
        "respiratoire",
        "apnee du sommeil",
    ),
    "endocrinologie": (
        "endocrinolog",
        "diabete",
        "thyroide",
        "hyperthyroidie",
        "hypothyroidie",
        "surrenale",
        "cushing",
        "addison",
        "hypophyse",
        "dyslipidemie",
        "metabolique",
        "insuline",
        "glycemie",
    ),
    "neurologie": (
        "neurolog",
        "avc",
        "accident vasculaire cerebral",
        "epilepsie",
        "parkinson",
        "alzheimer",
        "sclerose en plaques",
        "meningite",
        "migraine",
        "neuropathie",
        "cephal",
        "coma",
    ),
    "nephrologie": (
        "nephrolog",
        "renal",
        "insuffisance renale",
        "glomerulo",
        "nephrotique",
        "dialyse",
        "hemodialyse",
        "hyponatremie",
        "hyperkaliemie",
        "urolog",
        "lithiase",
    ),
    "gastro_enterologie": (
        "gastro",
        "hepatolog",
        "cirrhose",
        "hepatite",
        "ulcere",
        "pancreatite",
        "crohn",
        "rectocolite",
        "appendicite",
        "peritonite",
        "digestif",
        "biliaire",
        "colorectal",
    ),
    "infectiologie": (
        "infectiolog",
        "infectieux",
        "bacterie",
        "virus",
        "vih",
        "sida",
        "paludisme",
        "sepsis",
        "septicemie",
        "antibiotique",
        "antiviral",
        "mycos",
        "parasit",
        "covid",
    ),
    "hematologie": (
        "hematolog",
        "anemie",
        "leucemie",
        "lymphome",
        "myelome",
        "hemophilie",
        "thrombopenie",
        "coagulation",
        "transfusion",
        "drepanocytose",
        "thalassemie",
    ),
    "pediatrie": (
        "pediatri",
        "nouveau-ne",
        "nourrisson",
        "neonat",
        "enfant",
        "bronchiolite",
        "rougeole",
        "coqueluche",
        "vaccination",
        "kawasaki",
    ),
    "gynecologie_obstetrique": (
        "gynecolog",
        "obstetri",
        "grossesse",
        "accouchement",
        "preeclampsie",
        "eclampsie",
        "endometriose",
        "uterus",
        "ovaire",
        "contraception",
        "cesarienne",
    ),
    "psychiatrie": (
        "psychiatri",
        "depression",
        "schizophrenie",
        "bipolaire",
        "anxiet",
        "trouble panique",
        "suicide",
        "psychose",
        "addiction",
        "antidepresseur",
    ),
    "dermatologie": (
        "dermatolog",
        "eczema",
        "psoriasis",
        "melanome",
        "urticaire",
        "acne",
        "zona",
        "cutane",
        "dermatose",
        "prurit",
    ),
    "ophtalmologie": (
        "ophtalmolog",
        "glaucome",
        "cataracte",
        "retine",
        "conjonctivite",
        "uveite",
        "keratite",
        "maculopathie",
    ),
    "orl": (
        "oto-rhino",
        "orl",
        "otite",
        "sinusite",
        "angine",
        "laryngite",
        "pharyngite",
        "vertige",
        "surdite",
        "epistaxis",
    ),
    "rhumatologie": (
        "rhumatolog",
        "polyarthrite",
        "arthrose",
        "spondylarthrite",
        "goutte",
        "osteoporose",
        "lupus",
        "arthrite",
        "sciatique",
    ),
    "urgences_reanimation": (
        "urgence",
        "reanimation",
        "choc",
        "arret cardiaque",
        "intoxication",
        "brulure",
        "traumatisme",
        "detresse respiratoire",
        "anaphylaxie",
        "acidocetose",
    ),
    "chirurgie": (
        "chirurgi",
        "orthoped",
        "fracture",
        "hernie",
        "occlusion intestinale",
        "cholecystite",
        "greffe",
        "anesthesie",
    ),
}

_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_REF_PAIRED_RE = re.compile(r"<ref\b[^>]*>.*?</ref>", re.DOTALL | re.IGNORECASE)
_REF_SELF_RE = re.compile(r"<ref\b[^>]*/>", re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_CATEGORY_RE = re.compile(
    r"\[\[(?:Catégorie|Categorie|Category)\s*:\s*([^\]|]+)(?:\|[^\]]*)?\]\]",
    re.IGNORECASE,
)
_FILE_LINK_RE = re.compile(
    r"\[\[(?:Fichier|Image|File|Media)\s*:[^\]]*\]\]",
    re.IGNORECASE,
)
_WIKILINK_RE = re.compile(r"\[\[([^\]|]+)(?:\|([^\]]+))?\]\]")
_EXTERNAL_LINK_RE = re.compile(r"\[https?://[^\s\]]+(?:\s+([^\]]+))?\]")
_HEADING_RE = re.compile(r"^[ \t]*(={2,6})\s*(.+?)\s*\1[ \t]*$", re.MULTILINE)
_BOLD_ITALIC_RE = re.compile(r"'{2,5}")
_TABLE_RE = re.compile(r"\{\|.*?\|\}", re.DOTALL)
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_ACCENT_RE = re.compile(r"[\u0300-\u036f]")


class RawDocument(BaseModel):
    """Normalized document produced by ingestion before chunking."""

    id: str                      # ex: "wiki:Diabète_de_type_2"
    title: str
    text: str
    source: str = "wikipedia_fr"
    lang: Lang = "fr"
    version: str | None = None
    url: str | None = None
    module: str | None = None
    categories: list[str] = Field(default_factory=list)
    pages: list[tuple[int, str]] | None = None  # optional (page_no, text) for PDFs


def _normalize_ascii(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text.lower())
    return _ACCENT_RE.sub("", decomposed).strip()


def slugify_title(title: str) -> str:
    """Convert a Wikipedia title to its canonical URL/ID slug."""
    return re.sub(r"\s+", "_", title.strip())


def extract_categories(wikitext: str) -> list[str]:
    """Extract unique category names from raw wikitext."""
    seen: list[str] = []
    for match in _CATEGORY_RE.findall(wikitext):
        cat = match.strip()
        if cat and cat not in seen:
            seen.append(cat)
    return seen


def is_medical_article(
    title: str,
    categories: Sequence[str],
    keywords: Sequence[str] = MEDICAL_CATEGORY_KEYWORDS,
) -> bool:
    """Return True if any category or title matches medical keywords."""
    norm_keywords = [_normalize_ascii(k) for k in keywords]
    haystack = " ".join(_normalize_ascii(c) for c in categories)
    if any(kw in haystack for kw in norm_keywords):
        return True
    norm_title = _normalize_ascii(title)
    return any(kw in norm_title for kw in ("maladie ", "syndrome ", "diabete", "cancer"))


def infer_module(
    title: str,
    categories: Sequence[str],
    text: str = "",
) -> str | None:
    """Classify a document into a Tunisian résidanat module via keyword scoring."""
    title_norm = _normalize_ascii(title)
    cat_norm = _normalize_ascii(" ".join(categories))
    text_norm = _normalize_ascii(text[:1500])

    best_module: str | None = None
    best_score = 0
    for module, keywords in MODULE_KEYWORDS.items():
        score = 0
        for kw in keywords:
            if kw in title_norm:
                score += 4
            if kw in cat_norm:
                score += 2
            if text_norm and kw in text_norm:
                score += 1
        if score > best_score:
            best_score = score
            best_module = module
    return best_module


def _strip_balanced_templates(text: str) -> str:
    """Remove ``{{...}}`` templates including nested ones without regex blow-up."""
    out: list[str] = []
    depth = 0
    i = 0
    n = len(text)
    while i < n:
        if i + 1 < n and text[i] == "{" and text[i + 1] == "{":
            depth += 1
            i += 2
        elif i + 1 < n and text[i] == "}" and text[i + 1] == "}" and depth > 0:
            depth -= 1
            i += 2
        else:
            if depth == 0:
                out.append(text[i])
            i += 1
    return "".join(out)


def _strip_nested_file_links(text: str) -> str:
    """Strip ``[[File:...]]`` / ``[[Fichier:...]]`` blocks that may contain inner links."""
    prefix_re = re.compile(r"\[\[(?:Fichier|Image|File|Media)\s*:", re.IGNORECASE)
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        m = prefix_re.match(text, i)
        if m:
            depth = 1
            i = m.end()
            while i < n and depth > 0:
                if i + 1 < n and text[i : i + 2] == "[[":
                    depth += 1
                    i += 2
                elif i + 1 < n and text[i : i + 2] == "]]":
                    depth -= 1
                    i += 2
                else:
                    i += 1
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


def _replace_wikilink(match: re.Match[str]) -> str:
    target, label = match.group(1), match.group(2)
    if target.lower().startswith(("catégorie:", "categorie:", "category:")):
        return ""
    return (label or target).strip()


def _drop_ignored_sections(text: str) -> str:
    """Remove bibliography, external links, and navigation sections."""
    lines = text.splitlines()
    kept: list[str] = []
    skip_level: int | None = None

    for line in lines:
        heading_match = re.match(r"^(#{2,6})\s+(.+?)\s*$", line)
        if heading_match:
            level = len(heading_match.group(1))
            title_norm = _normalize_ascii(heading_match.group(2))
            if skip_level is not None and level <= skip_level:
                skip_level = None
            if title_norm in _IGNORED_SECTIONS:
                skip_level = level
                continue
        if skip_level is None:
            kept.append(line)
    return "\n".join(kept)


def clean_wikitext(raw: str) -> str:
    """Convert raw Wikipedia markup to clean Markdown-like plain text.

    Preserves ``##`` / ``###`` section headings and list items so structure-aware
    chunking can retain section metadata.
    """
    text = html.unescape(raw)
    text = _COMMENT_RE.sub("", text)
    # Strip self-closing <ref/> first so it never swallows text up to a later </ref>.
    text = _REF_SELF_RE.sub("", text)
    text = _REF_PAIRED_RE.sub("", text)
    text = _TABLE_RE.sub("", text)
    text = _strip_balanced_templates(text)
    text = _strip_nested_file_links(text)
    text = _CATEGORY_RE.sub("", text)
    text = _WIKILINK_RE.sub(_replace_wikilink, text)
    text = _EXTERNAL_LINK_RE.sub(lambda m: m.group(1) or "", text)
    text = _HTML_TAG_RE.sub(" ", text)
    text = _BOLD_ITALIC_RE.sub("", text)
    text = _HEADING_RE.sub(lambda m: "#" * len(m.group(1)) + " " + m.group(2).strip(), text)
    text = _drop_ignored_sections(text)

    cleaned_lines: list[str] = []
    for line in text.splitlines():
        line = _MULTI_SPACE_RE.sub(" ", line).strip()
        if line.startswith(("*", ":")):
            stripped = line.lstrip("*: ").strip()
            line = f"- {stripped}" if stripped else ""
        cleaned_lines.append(line)

    result = "\n".join(cleaned_lines)
    result = _MULTI_NEWLINE_RE.sub("\n\n", result).strip()
    return result


def _open_dump(dump_path: Path) -> TextIO:
    if dump_path.suffix == ".bz2":
        return bz2.open(dump_path, "rt", encoding="utf-8", errors="replace")
    return open(dump_path, encoding="utf-8", errors="replace")


def _local_tag(tag: str) -> str:
    if "}" in tag:
        return tag.rsplit("}", 1)[1]
    return tag


def iter_wiki_dump(
    dump_path: str | Path,
    lang: Lang = "fr",
    version: str | None = None,
    min_chars: int = 200,
    max_articles: int | None = None,
    medical_only: bool = True,
) -> Iterator[RawDocument]:
    """Stream Wikipedia pages from an XML or ``.xml.bz2`` dump."""
    path = Path(dump_path)
    source = f"wikipedia_{lang}"
    emitted = 0

    with _open_dump(path) as handle:
        for _event, elem in ET.iterparse(handle, events=("end",)):
            if _local_tag(elem.tag) != "page":
                continue

            ns_text = ""
            title = ""
            wikitext = ""
            is_redirect = False

            for child in elem:
                name = _local_tag(child.tag)
                if name == "title" and child.text:
                    title = child.text.strip()
                elif name == "ns" and child.text:
                    ns_text = child.text.strip()
                elif name == "redirect":
                    is_redirect = True
                elif name == "revision":
                    for rev_child in child:
                        if _local_tag(rev_child.tag) == "text" and rev_child.text:
                            wikitext = rev_child.text
                            break

            elem.clear()

            if ns_text != "0" or is_redirect or not title or not wikitext:
                continue

            categories = extract_categories(wikitext)
            if medical_only and not is_medical_article(title, categories):
                continue

            cleaned = clean_wikitext(wikitext)
            if len(cleaned) < min_chars:
                continue

            slug = slugify_title(title)
            doc = RawDocument(
                id=f"wiki:{slug}",
                title=title,
                text=cleaned,
                source=source,
                lang=lang,
                version=version,
                url=f"https://{lang}.wikipedia.org/wiki/{quote(slug)}",
                module=infer_module(title, categories, cleaned),
                categories=categories,
            )
            yield doc
            emitted += 1
            if max_articles is not None and emitted >= max_articles:
                break


def save_documents(docs: Iterable[RawDocument], out_path: str | Path) -> int:
    """Write ``RawDocument`` objects as JSONL and return the count written."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(path, "w", encoding="utf-8") as f:
        for doc in docs:
            f.write(doc.model_dump_json() + "\n")
            count += 1
    return count


def load_documents(path: str | Path) -> list[RawDocument]:
    """Read ``RawDocument`` objects from a JSONL file."""
    with open(path, encoding="utf-8") as f:
        return [RawDocument.model_validate_json(line) for line in f if line.strip()]


def coverage_report(docs: Sequence[RawDocument]) -> dict[str, int]:
    """Count extracted documents per résidanat module."""
    counts = Counter(doc.module or "unclassified" for doc in docs)
    return dict(counts.most_common())


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract medical articles from a Wikipedia dump.")
    parser.add_argument("dump", type=Path, help="Path to .xml or .xml.bz2 dump")
    parser.add_argument("--output", "-o", type=Path, default=Path("data/processed/wiki_docs.jsonl"))
    parser.add_argument("--lang", default="fr", choices=["fr", "en", "ar"])
    parser.add_argument("--version", default=None, help="Dump date/version tag (ex: 2026-11)")
    parser.add_argument("--min-chars", type=int, default=200)
    parser.add_argument("--max-articles", type=int, default=None)
    parser.add_argument("--report", type=Path, default=None, help="Optional JSON coverage report")
    args = parser.parse_args()

    docs = list(
        iter_wiki_dump(
            args.dump,
            lang=args.lang,
            version=args.version,
            min_chars=args.min_chars,
            max_articles=args.max_articles,
        )
    )
    count = save_documents(docs, args.output)
    report = coverage_report(docs)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Extracted {count} medical articles to {args.output}")
    for module, n in report.items():
        print(f"  {module}: {n}")


if __name__ == "__main__":
    main()
