#!/usr/bin/env python3
"""Validate question files format and completeness.
Owner: Rihem (R4), depends on H2 (Question schema by Hiba)

Usage:
    python scripts/validate_questions.py data/eval/open_questions/fr_rihem.jsonl
    python scripts/validate_questions.py data/eval/open_questions/*.jsonl
"""
import sys
import json
from pathlib import Path
from collections import Counter

from pydantic import ValidationError
from src.schemas.question import Question


def validate_question_file(filepath: Path) -> tuple[bool, list[str]]:
    """Validate a single question file.
    
    Returns:
        (is_valid, errors) where errors is a list of error messages
    """
    errors = []
    
    if not filepath.exists():
        return False, [f"File not found: {filepath}"]
    
    if filepath.suffix != ".jsonl":
        errors.append(f"File must be .jsonl format, got: {filepath.suffix}")
    
    questions = []
    line_num = 0
    
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                    
                try:
                    data = json.loads(line)
                    question = Question(**data)
                    questions.append(question)
                    
                    # Validate MCQ has options
                    if question.type == "mcq" and not question.options:
                        errors.append(f"Line {line_num}: MCQ question '{question.id}' has no options")
                    
                    # Validate MCQ has gold options
                    if question.type == "mcq" and not question.gold_options:
                        errors.append(f"Line {line_num}: MCQ question '{question.id}' has no gold_options")
                    
                    # Validate open question has gold answer
                    if question.type == "open" and not question.gold_answer and question.answerable:
                        errors.append(f"Line {line_num}: Open question '{question.id}' is answerable but has no gold_answer")
                    
                except json.JSONDecodeError as e:
                    errors.append(f"Line {line_num}: Invalid JSON - {e}")
                except ValidationError as e:
                    errors.append(f"Line {line_num}: Schema validation failed - {e}")
                    
    except Exception as e:
        return False, [f"Error reading file: {e}"]
    
    # Check for duplicate IDs
    ids = [q.id for q in questions]
    duplicates = [qid for qid, count in Counter(ids).items() if count > 1]
    if duplicates:
        errors.append(f"Duplicate question IDs: {duplicates}")
    
    # Check unanswerable percentage (should be 15-20%)
    total = len(questions)
    unanswerable = sum(1 for q in questions if not q.answerable)
    unanswerable_pct = (unanswerable / total * 100) if total > 0 else 0
    
    if total > 0 and not (15 <= unanswerable_pct <= 20):
        errors.append(
            f"Unanswerable questions: {unanswerable}/{total} ({unanswerable_pct:.1f}%). "
            f"Should be 15-20% per plan."
        )
    
    # Summary
    if not errors:
        lang_counts = Counter(q.lang for q in questions)
        type_counts = Counter(q.type for q in questions)
        split_counts = Counter(q.split for q in questions)
        
        print(f"✅ {filepath.name}")
        print(f"   Total questions: {total}")
        print(f"   Languages: {dict(lang_counts)}")
        print(f"   Types: {dict(type_counts)}")
        print(f"   Splits: {dict(split_counts)}")
        print(f"   Unanswerable: {unanswerable} ({unanswerable_pct:.1f}%)")
        return True, []
    else:
        return False, errors


def main():
    if len(sys.argv) < 2:
        print("Usage: python scripts/validate_questions.py <question_file.jsonl> [...]")
        print("\nExample:")
        print("  python scripts/validate_questions.py data/eval/open_questions/fr_rihem.jsonl")
        sys.exit(1)
    
    filepaths = [Path(arg) for arg in sys.argv[1:]]
    
    all_valid = True
    for filepath in filepaths:
        is_valid, errors = validate_question_file(filepath)
        
        if not is_valid:
            print(f"❌ {filepath.name}")
            for error in errors:
                print(f"   {error}")
            all_valid = False
        
        print()
    
    if all_valid:
        print("✅ All question files are valid!")
        sys.exit(0)
    else:
        print("❌ Some files have errors. Please fix them.")
        sys.exit(1)


if __name__ == "__main__":
    main()
