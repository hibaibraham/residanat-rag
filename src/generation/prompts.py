"""Prompts that force grounded answers: cite chunk ids, refuse when unsupported."""

from __future__ import annotations

import re

from src.common.schemas import Lang, RetrievedChunk

REFUSAL_TOKEN = "[NO_ANSWER]"
CITATION_RE = re.compile(r"\[([^\[\]\s]+#\d+)\]")

_LANG_NAME = {
    "fr": "French",
    "en": "English",
    "ar": "Arabic (Modern Standard)",
    "darija": "Arabic (Modern Standard)",
}

SYSTEM_OPEN = """You are a study assistant for the Tunisian medical residency exam (résidanat).
Rules:
1. First check whether the CONTEXT explicitly answers the QUESTION. Passages about another disease, drug or topic do not count.
2. If it does not, reply with exactly {refusal} and nothing else: no explanation, no citation.
3. Otherwise answer ONLY with information stated in the CONTEXT. Never use outside knowledge.
4. End every sentence that states a fact with the id of its source passage in square brackets, copied exactly, e.g. [wiki:Asthme#2]. Use only ids that appear in the CONTEXT.
5. Copy numbers, doses, thresholds and units exactly as written in the CONTEXT.
6. Be concise: at most 6 sentences.
7. Answer in {lang_name}.

Example of a question the CONTEXT does not cover:
CONTEXT: [wiki:Asthme#2] Asthme > Traitement
Le salbutamol inhalé est le traitement de la crise d'asthme.
QUESTION: Quelle est la dose d'amoxicilline dans l'otite moyenne aiguë ?
ANSWER: {refusal}"""

SYSTEM_MCQ = """You are a study assistant for the Tunisian medical residency exam (résidanat).
You answer multiple-choice questions where ONE OR SEVERAL options may be correct.
Rules:
1. Base your choice on the CONTEXT passages. Never invent facts.
2. Return ONLY a JSON object: {{"answer": ["A", "C"], "justification": "short explanation with citations like [wiki:Asthme#2]"}}
3. {insufficient}
4. Write the justification in {lang_name}."""

MCQ_MAY_REFUSE = (
    "If the CONTEXT is not sufficient to decide, return "
    '{{"answer": [], "justification": "{refusal}"}}.'
)
# An exam answer sheet is never left blank: this variant compares fairly with B0.
MCQ_FORCED = (
    "If the CONTEXT is not sufficient, still choose the most likely option(s), and start the "
    'justification with "Not covered by the CONTEXT:".'
)

SYSTEM_MCQ_NO_CONTEXT = """You are a study assistant for the Tunisian medical residency exam (résidanat).
You answer multiple-choice questions where ONE OR SEVERAL options may be correct.
Return ONLY a JSON object: {{"answer": ["A", "C"], "justification": "short explanation"}}
Write the justification in {lang_name}."""


def format_context(chunks: list[RetrievedChunk], max_chars: int = 1200) -> str:
    blocks = []
    for rc in chunks:
        c = rc.chunk
        head = f"[{c.id}] {c.doc_title}" + (f" > {c.section}" if c.section else "")
        blocks.append(f"{head}\n{c.text[:max_chars]}")
    return "\n\n".join(blocks) if blocks else "(no passages)"


def language_reminder(lang: Lang, what: str = "your answer") -> str:
    """Repeated after the passages: the system prompt alone did not stop answers in French
    to English questions once the CONTEXT was French (lang_match 69 % on the EN dev set)."""
    name = _LANG_NAME[lang]
    return f"Write {what} in {name}, the language of the QUESTION, even if the CONTEXT is not."


def open_prompt(question: str, chunks: list[RetrievedChunk], lang: Lang) -> tuple[str, str]:
    system = SYSTEM_OPEN.format(refusal=REFUSAL_TOKEN, lang_name=_LANG_NAME[lang])
    user = (
        f"CONTEXT:\n{format_context(chunks)}\n\nQUESTION: {question}\n\n{language_reminder(lang)}"
    )
    return system, user


def _mcq_user(question: str, options: dict[str, str], single: bool | None) -> str:
    opts = "\n".join(f"{k}. {v}" for k, v in sorted(options.items()))
    count = {True: "\nExactly one option is correct.", False: "", None: ""}[single]
    return f"QUESTION: {question}\nOPTIONS:\n{opts}{count}"


def mcq_prompt(
    question: str,
    options: dict[str, str],
    chunks: list[RetrievedChunk],
    lang: Lang,
    single: bool | None = None,
    allow_refusal: bool = True,
) -> tuple[str, str]:
    """``single``: the exam states that one option is correct (MediQAl mcqu)."""
    rule = (MCQ_MAY_REFUSE if allow_refusal else MCQ_FORCED).format(refusal=REFUSAL_TOKEN)
    system = SYSTEM_MCQ.format(insufficient=rule, lang_name=_LANG_NAME[lang])
    user = (
        f"CONTEXT:\n{format_context(chunks)}\n\n{_mcq_user(question, options, single)}"
        f"\n\n{language_reminder(lang, 'the justification')}"
    )
    return system, user


def mcq_no_context_prompt(
    question: str, options: dict[str, str], lang: Lang, single: bool | None = None
) -> tuple[str, str]:
    """Baseline B0 for MCQ."""
    system = SYSTEM_MCQ_NO_CONTEXT.format(lang_name=_LANG_NAME[lang])
    return system, _mcq_user(question, options, single)


def no_context_prompt(question: str, lang: Lang) -> tuple[str, str]:
    """Baseline B0 (LLM only, no retrieval)."""
    system = (
        "You are a study assistant for the Tunisian medical residency exam. "
        f"Answer concisely in {_LANG_NAME[lang]}. If you do not know, reply {REFUSAL_TOKEN}."
    )
    return system, f"QUESTION: {question}"


def extract_citations(text: str, allowed_ids: set[str] | None = None) -> list[str]:
    """Ordered, de-duplicated chunk ids cited in the answer (filtered to allowed ids)."""
    seen: list[str] = []
    for cid in CITATION_RE.findall(text):
        if cid not in seen and (allowed_ids is None or cid in allowed_ids):
            seen.append(cid)
    return seen


# Models sometimes refuse in words instead of the token, mostly in Arabic
# ("لا يوجد ذكر ... في النص"). A first sentence that holds a negation, a word about
# information and a word about the passages counts as a refusal.
_REFUSAL_CUES = [
    (  # French
        r"\b(?:ne|n'|aucun\w*|pas d\w*|absence)\b",
        r"\b(?:mentionn\w*|contien\w*|précis\w*|fourni\w*|évoqu\w*|abord\w*|trouv\w*"
        r"|information\w*|indication\w*|donnée\w*|mention\w*|parle\w*)",
        r"\b(?:contextes?|passages?|textes?|sources?|documents?|extraits?)\b",
    ),
    (  # English
        r"\b(?:no|not|none|n't|nothing)\b|n't\b",
        r"\b(?:mention\w*|contain\w*|provide\w*|specif\w*|information|found|say\w*|state\w*)",
        r"\b(?:context|passages?|texts?|sources?|documents?|excerpts?)\b",
    ),
    (  # Arabic
        r"(?:^|\s)(?:لا|ليس|ليست|لم|عدم)(?:\s|$)",
        r"(?:ذكر|معلوم|يوجد|توجد|يتوفر|تتوفر|إشارة|يشير|تشير|يتضمن|تتضمن)",
        r"(?:النص|النصوص|السياق|المصادر|المقاطع|الفقرات|المقدمة)",
    ),
]
_REFUSAL_RES = [tuple(re.compile(p, re.I) for p in cues) for cues in _REFUSAL_CUES]
_FIRST_SENTENCE_RE = re.compile(r"[.!?؟]\s|\n")


def is_refusal(text: str) -> bool:
    """The refusal token, an empty answer, citations alone, or a refusal in words."""
    if REFUSAL_TOKEN in text:
        return True
    body = CITATION_RE.sub(" ", text).strip()
    if not re.search(r"\w", body):
        return True
    first = _FIRST_SENTENCE_RE.split(body, maxsplit=1)[0]
    return any(all(r.search(first) for r in cues) for cues in _REFUSAL_RES)
