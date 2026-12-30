"""Query translation into the corpus language with the local LLM, cached on disk.

The cache makes runs reproducible and cheap: a query is translated once per model.

A small LLM sometimes answers the question instead of translating it ("Le numéro du
SAMU en Tunisie est le 190."), or leaves it in the source language. A translation must
therefore still be a question, in the target language; otherwise the LLM is asked once
more with a stricter instruction, and if that fails too the original query is kept.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Literal

from src.common import config
from src.crosslingual.arabic_norm import detect_lang

LANG_NAMES = {"fr": "French", "en": "English", "ar": "Arabic"}

SYSTEM_TRANSLATE = """You translate medical exam questions into {target}.
Rules:
- Translate the question; never answer it.
- Keep drug names, abbreviations, eponyms, numbers and units exactly as written.
- Use the standard medical term in {target} (e.g. "sickle cell disease" -> "drépanocytose").
- Reply with the translated question only: no quotes, no explanation."""

RETRY_USER = (
    "Translate the following question into {target}. Do NOT answer it. "
    "Your reply must be a single question ending with a question mark.\n\n{text}"
)

Status = Literal["ok", "retried", "fallback"]
_PREFIX_RE = re.compile(r"^(traduction|translation|question)\s*:\s*", re.I)
_QUESTION_END_RE = re.compile(r"[?؟]\s*$")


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
        self._cache: dict[str, dict | str] = {}
        if cache_path is not None and Path(cache_path).exists():
            self._cache = json.loads(Path(cache_path).read_text(encoding="utf-8"))
        self.last_status: Status = "ok"

    def _key(self, text: str) -> str:
        raw = f"{self.llm.model}\0{self.target}\0{text}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:20]

    def translate(self, text: str) -> str:
        key = self._key(text)
        entry = self._cache.get(key)
        if isinstance(entry, str):  # older cache format: keep it only if it passes the checks
            entry = {"translation": entry, "status": "ok"} if self.is_valid(text, entry) else None
        if entry is None:
            entry = self._translate_checked(text)
            self._cache[key] = entry
            self._save()
        self.last_status = entry["status"]
        return entry["translation"]

    def is_valid(self, source: str, translation: str) -> bool:
        if not translation or detect_lang(translation) != self.target:
            return False
        return bool(_QUESTION_END_RE.search(translation)) or not _QUESTION_END_RE.search(source)

    def _translate_checked(self, text: str) -> dict:
        target = LANG_NAMES[self.target]
        system = SYSTEM_TRANSLATE.format(target=target)
        first = clean_translation(self.llm.generate(system, text, max_tokens=200).text)
        if self.is_valid(text, first):
            return {"translation": first, "status": "ok"}
        retry = RETRY_USER.format(target=target, text=text)
        second = clean_translation(self.llm.generate(system, retry, max_tokens=200).text)
        if self.is_valid(text, second):
            return {"translation": second, "status": "retried", "rejected": first}
        return {"translation": text, "status": "fallback", "rejected": [first, second]}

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
