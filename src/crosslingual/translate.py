"""Query translation into the corpus language with the local LLM, cached on disk.

The cache makes runs reproducible and cheap: a query is translated once per model.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from src.common import config

LANG_NAMES = {"fr": "French", "en": "English", "ar": "Arabic"}

SYSTEM_TRANSLATE = """You translate medical exam questions into {target}.
Rules:
- Keep drug names, abbreviations, eponyms, numbers and units exactly as written.
- Use the standard medical term in {target} (e.g. "sickle cell disease" -> "drépanocytose").
- Reply with the translated question only: no quotes, no explanation."""

_PREFIX_RE = re.compile(r"^(traduction|translation|question)\s*:\s*", re.I)


class QueryTranslator:
    def __init__(
        self,
        llm,
        target: str = "fr",
        cache_path: Path | None = config.INDEX_DIR / "translations.json",
    ):
        self.llm = llm
        self.target = target
        self.cache_path = cache_path
        self._cache: dict[str, str] = {}
        if cache_path is not None and Path(cache_path).exists():
            self._cache = json.loads(Path(cache_path).read_text(encoding="utf-8"))

    def _key(self, text: str) -> str:
        raw = f"{self.llm.model}\0{self.target}\0{text}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:20]

    def translate(self, text: str) -> str:
        key = self._key(text)
        if key not in self._cache:
            system = SYSTEM_TRANSLATE.format(target=LANG_NAMES[self.target])
            resp = self.llm.generate(system, text, max_tokens=200)
            self._cache[key] = clean_translation(resp.text) or text
            self._save()
        return self._cache[key]

    def _save(self) -> None:
        if self.cache_path is None:
            return
        path = Path(self.cache_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self._cache, ensure_ascii=False, indent=0), encoding="utf-8")


def clean_translation(text: str) -> str:
    """First line, without a "Traduction:" prefix or surrounding quotes."""
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    if not lines:
        return ""
    line = _PREFIX_RE.sub("", lines[0])
    return line.strip().strip("\"'«»“”").strip()
