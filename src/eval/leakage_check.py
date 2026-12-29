"""Data leakage detection between evaluation questions and corpus chunks.

Detects:
1. Exact normalized substring overlap (question text inside a chunk).
2. Word n-gram containment overlap (configurable ``ngram_size`` and threshold).
3. High TF-IDF cosine similarity (optional, uses ``scikit-learn`` when installed
   or a lightweight pure-Python TF-IDF fallback).

Usage:
    python -m src.eval.leakage_check \
        --chunks data/processed/chunks_structure.jsonl \
        --questions data/samples/sample_questions.jsonl \
        --output results/leakage_report.json
"""

from __future__ import annotations

import argparse
import json
import math
import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from src.common.schemas import Chunk, Question
from src.eval.retrieval_metrics import load_questions
from src.retrieval.corpus import load_chunks

_ACCENT_RE = re.compile(r"[\u0300-\u036f]")
_TOKEN_RE = re.compile(r"[\w\u064b-\u065f\u0670]+")


def normalize_text(text: str) -> str:
    """Lowercase, strip Latin accents, collapse punctuation and whitespace."""
    decomposed = unicodedata.normalize("NFD", text.lower())
    stripped = _ACCENT_RE.sub("", decomposed)
    recomposed = unicodedata.normalize("NFC", stripped)
    return " ".join(_TOKEN_RE.findall(recomposed))


def _word_ngrams(tokens: Sequence[str], n: int) -> set[tuple[str, ...]]:
    if n <= 0 or len(tokens) < n:
        return set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def _build_question_text(q: Question, include_options: bool = True) -> str:
    if include_options and q.options:
        opts = " ".join(q.options.values())
        return f"{q.text} {opts}"
    return q.text


def _tfidf_top_matches(
    q_texts: list[str],
    c_texts: list[str],
    threshold: float,
) -> list[list[tuple[int, float]]]:
    """Return ``(chunk_idx, cosine_sim)`` above threshold for each question."""
    if not q_texts or not c_texts:
        return [[] for _ in q_texts]

    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity

        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
        matrix = vec.fit_transform(c_texts + q_texts)
        c_mat = matrix[: len(c_texts)]
        q_mat = matrix[len(c_texts) :]
        sims = cosine_similarity(q_mat, c_mat)
        results: list[list[tuple[int, float]]] = []
        for row in sims:
            flagged = [(idx, float(score)) for idx, score in enumerate(row) if score >= threshold]
            flagged.sort(key=lambda pair: -pair[1])
            results.append(flagged)
        return results
    except ImportError:
        return _pure_python_tfidf_matches(q_texts, c_texts, threshold)


def _pure_python_tfidf_matches(
    q_texts: list[str],
    c_texts: list[str],
    threshold: float,
) -> list[list[tuple[int, float]]]:
    all_docs = [t.split() for t in c_texts] + [t.split() for t in q_texts]
    n_docs = len(all_docs)
    df: Counter[str] = Counter()
    for tokens in all_docs:
        df.update(set(tokens))
    idf = {term: math.log((n_docs + 1) / (freq + 1)) + 1.0 for term, freq in df.items()}

    def vectorize(tokens: list[str]) -> tuple[dict[str, float], float]:
        tf = Counter(tokens)
        vec = {term: count * idf[term] for term, count in tf.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return vec, norm

    c_vecs = [vectorize(t.split()) for t in c_texts]
    results: list[list[tuple[int, float]]] = []
    for q_text in q_texts:
        q_vec, q_norm = vectorize(q_text.split())
        flagged: list[tuple[int, float]] = []
        for idx, (c_vec, c_norm) in enumerate(c_vecs):
            if len(q_vec) < len(c_vec):
                dot = sum(w * c_vec.get(term, 0.0) for term, w in q_vec.items())
            else:
                dot = sum(w * q_vec.get(term, 0.0) for term, w in c_vec.items())
            sim = dot / (q_norm * c_norm)
            if sim >= threshold:
                flagged.append((idx, sim))
        flagged.sort(key=lambda pair: -pair[1])
        results.append(flagged)
    return results


def check_leakage(
    questions: Sequence[Question],
    chunks: Sequence[Chunk],
    ngram_size: int = 8,
    ngram_threshold: float = 0.5,
    tfidf_threshold: float = 0.75,
    min_exact_chars: int = 25,
    include_options: bool = True,
) -> dict[str, object]:
    """Detect exact, n-gram, and TF-IDF overlap between questions and chunks."""
    q_norms = [normalize_text(_build_question_text(q, include_options)) for q in questions]
    c_norms = [normalize_text(c.text) for c in chunks]
    q_tokens = [t.split() for t in q_norms]
    c_tokens = [t.split() for t in c_norms]

    # Inverted index over chunk n-grams so checks stay fast on large corpora.
    ngram_index: dict[tuple[str, ...], list[int]] = {}
    for c_idx, tokens in enumerate(c_tokens):
        for ng in _word_ngrams(tokens, ngram_size):
            ngram_index.setdefault(ng, []).append(c_idx)

    tfidf_hits = _tfidf_top_matches(q_norms, c_norms, threshold=tfidf_threshold)

    flagged_pairs: list[dict[str, object]] = []
    flagged_question_ids: set[str] = set()

    for q_idx, q in enumerate(questions):
        q_norm = q_norms[q_idx]
        q_tok = q_tokens[q_idx]
        q_ngrams = _word_ngrams(q_tok, ngram_size)
        best_reason: dict[int, tuple[str, float]] = {}

        # 1. Exact normalized substring match
        if len(q_norm) >= min_exact_chars:
            for c_idx, c_norm in enumerate(c_norms):
                if q_norm in c_norm:
                    best_reason[c_idx] = ("exact_substring", 1.0)

        # 2. Word n-gram containment overlap
        if q_ngrams:
            candidate_hits: Counter[int] = Counter()
            for ng in q_ngrams:
                for c_idx in ngram_index.get(ng, ()):
                    candidate_hits[c_idx] += 1
            for c_idx, overlap_count in candidate_hits.items():
                score = overlap_count / len(q_ngrams)
                if score >= ngram_threshold:
                    prev = best_reason.get(c_idx)
                    if prev is None or score > prev[1]:
                        best_reason[c_idx] = ("ngram_overlap", round(score, 4))

        # 3. TF-IDF cosine similarity
        for c_idx, sim in tfidf_hits[q_idx]:
            if c_idx not in best_reason:
                best_reason[c_idx] = ("tfidf_cosine", round(sim, 4))

        if best_reason:
            flagged_question_ids.add(q.id)
            for c_idx, (method, score) in sorted(best_reason.items(), key=lambda item: -item[1][1]):
                flagged_pairs.append(
                    {
                        "question_id": q.id,
                        "chunk_id": chunks[c_idx].id,
                        "method": method,
                        "score": score,
                        "question_lang": q.lang,
                        "doc_title": chunks[c_idx].doc_title,
                    }
                )

    total_q = len(questions)
    flagged_q = len(flagged_question_ids)
    return {
        "total_questions": total_q,
        "total_chunks": len(chunks),
        "flagged_questions": flagged_q,
        "leakage_rate": round(flagged_q / total_q, 6) if total_q else 0.0,
        "flagged_pairs": flagged_pairs,
        "params": {
            "ngram_size": ngram_size,
            "ngram_threshold": ngram_threshold,
            "tfidf_threshold": tfidf_threshold,
            "min_exact_chars": min_exact_chars,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Check for eval-to-corpus data leakage.")
    parser.add_argument("--chunks", type=Path, required=True, help="Corpus chunks JSONL")
    parser.add_argument("--questions", type=Path, required=True, help="Questions JSONL")
    parser.add_argument("--ngram-size", type=int, default=8)
    parser.add_argument("--ngram-threshold", type=float, default=0.5)
    parser.add_argument("--tfidf-threshold", type=float, default=0.75)
    parser.add_argument("--output", "-o", type=Path, default=None)
    args = parser.parse_args()

    chunks = load_chunks(args.chunks)
    questions = load_questions(args.questions)
    report = check_leakage(
        questions,
        chunks,
        ngram_size=args.ngram_size,
        ngram_threshold=args.ngram_threshold,
        tfidf_threshold=args.tfidf_threshold,
    )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"Checked {report['total_questions']} questions against {report['total_chunks']} chunks: "
        f"{report['flagged_questions']} flagged ({report['leakage_rate']:.1%})"
    )


if __name__ == "__main__":
    main()
