"""Arabic normalisation and language detection.

Each normalisation step can be switched off, because some of them remove information
(``ة``/``ه`` or ``ى``/``ي`` can distinguish two words): the steps are compared, not assumed.
"""

from __future__ import annotations

import re
import unicodedata

ARABIC_CHAR_RE = re.compile(r"[\u0600-\u06ff\u0750-\u077f]")
_HARAKAT_RE = re.compile(r"[\u064b-\u065f\u0670]")  # fatha, damma, kasra, shadda, sukun...
_HAMZA_SEATS = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا"})
_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹٫", "01234567890123456789.")

_FR_HINTS = set(
    "le la les des du de un une est et en dans pour quel quelle quels quelles qui que "
    "au aux sur par avec chez quoi comment sous moins plus entre après avant selon chaque "
    "son sa ses leur cette ces ou".split()
)
_EN_HINTS = set(
    "the of and is are what which who how in for with to a an does do by below above than "
    "after before between under each its their this these or from at".split()
)
_WORD_RE = re.compile(r"[a-zàâçéèêëîïôûùüÿœ]+")


def normalize_arabic(
    text: str,
    diacritics: bool = True,
    alef: bool = True,
    ya: bool = True,
    ta_marbuta: bool = False,
    tatweel: bool = True,
    digits: bool = True,
) -> str:
    """Remove diacritics and tatweel, unify alef and ya variants, use Latin digits.

    ``ta_marbuta`` (ة -> ه) is off by default: it merges different words.
    """
    text = unicodedata.normalize("NFC", text)
    if diacritics:
        text = _HARAKAT_RE.sub("", text)
    if alef:
        text = text.translate(_HAMZA_SEATS)
    if ya:
        text = text.replace("ى", "ي")
    if ta_marbuta:
        text = text.replace("ة", "ه")
    if tatweel:
        text = text.replace("ـ", "")
    if digits:
        text = text.translate(_DIGITS)
    return text


def detect_lang(text: str, default: str | None = "fr") -> str | None:
    """'ar', 'fr' or 'en' from the script and a few function words.

    Without evidence either way, returns ``default``: French for routing a query (the
    corpus language), ``None`` when a metric should not guess.
    """
    letters = [ch for ch in text if ch.isalpha()]
    if letters and sum(bool(ARABIC_CHAR_RE.match(ch)) for ch in letters) / len(letters) > 0.3:
        return "ar"
    words = _WORD_RE.findall(text.lower())
    fr = sum(w in _FR_HINTS for w in words) + 2 * bool(re.search(r"[àâçéèêëîïôûùœ]", text))
    en = sum(w in _EN_HINTS for w in words)
    if en == fr:
        return default
    return "en" if en > fr else "fr"
