"""Numeric, named-entity, and repetition checks for translation outputs."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import sys
import unicodedata

NUMBER_PATTERN = re.compile(r"(?<!\w)\d+(?:(?:[.,:]|\s)\d+)*(?!\w)")
WORD_PATTERN = re.compile(r"\b\w+\b", re.UNICODE)


def canonical_number(token):
    token = token.strip().replace(" ", "")
    if "," in token and "." in token:
        decimal = max(token.rfind(","), token.rfind("."))
        return token[:decimal].replace(".", "").replace(",", "") + "." + token[decimal + 1:]
    if "," in token:
        if token.count(",") == 1 and len(token.rsplit(",", 1)[1]) == 3:
            return token.replace(",", "")
        return token.replace(",", ".")
    if "." in token:
        if token.count(".") == 1 and len(token.rsplit(".", 1)[1]) == 3:
            return token.replace(".", "")
    return token


def normalize_for_match(text):
    text = unicodedata.normalize("NFKD", text).casefold()
    return "".join(char for char in text if char.isalnum())


def numeric_consistency(source, hypothesis):
    source_numbers = Counter(canonical_number(value) for value in NUMBER_PATTERN.findall(source))
    hypothesis_numbers = Counter(canonical_number(value) for value in NUMBER_PATTERN.findall(hypothesis))
    missing = source_numbers - hypothesis_numbers
    extra = hypothesis_numbers - source_numbers
    return {
        "consistent": not missing and not extra,
        "source_numbers": dict(source_numbers),
        "hypothesis_numbers": dict(hypothesis_numbers),
        "missing": dict(missing),
        "extra": dict(extra),
    }


def adjacent_duplicates(text):
    words = [word.casefold() for word in WORD_PATTERN.findall(text)]
    return [words[index] for index in range(1, len(words)) if words[index] == words[index - 1]]


def entity_consistency(source, hypothesis, nlp):
    document = nlp(source)
    hypothesis_normalized = normalize_for_match(hypothesis)
    entities = []
    missing = []
    location_missing = []
    for ent in document.ents:
        if ent.label_ not in {"PER", "ORG", "LOC", "MISC"}:
            continue
        record = {"text": ent.text, "label": ent.label_}
        entities.append(record)
        if normalize_for_match(ent.text) not in hypothesis_normalized:
            if ent.label_ == "LOC":
                location_missing.append(record)
            else:
                missing.append(record)
    return {
        "entities": entities,
        "missing_per_org": missing,
        "missing_locations": location_missing,
        "per_org_consistent": not missing,
    }


def align_samples(samples, baseline):
    baseline_by_index = {row["dataset_index"]: row for row in baseline}
    sample_indices = {row["dataset_index"] for row in samples}
    if len(baseline_by_index) != len(baseline) or sample_indices != set(baseline_by_index):
        raise ValueError("sample indices differ")
    return [baseline_by_index[row["dataset_index"]] for row in samples]


def evaluate_system(name, samples, nlp):
    rows = []
    numeric_denominator = 0
    numeric_consistent = 0
    entity_denominator = 0
    entity_consistent = 0
    repetition_count = 0
    for sample in samples:
        numeric = numeric_consistency(sample["source"], sample["hypothesis"])
        entities = entity_consistency(sample["source"], sample["hypothesis"], nlp)
        duplicates = adjacent_duplicates(sample["hypothesis"])
        if numeric["source_numbers"]:
            numeric_denominator += 1
            numeric_consistent += int(numeric["consistent"])
        if entities["entities"]:
            entity_denominator += 1
            entity_consistent += int(entities["per_org_consistent"])
        repetition_count += int(bool(duplicates))
        rows.append({
            "dataset_index": sample["dataset_index"],
            "source": sample["source"],
            "reference": sample["reference"],
            "hypothesis": sample["hypothesis"],
            "numeric": numeric,
            "entities": entities,
            "adjacent_duplicates": duplicates,
        })
    return {
        "system": name,
        "sample_count": len(samples),
        "numeric_consistency": numeric_consistent / max(numeric_denominator, 1),
        "numeric_sentences": numeric_denominator,
        "per_org_consistency": entity_consistent / max(entity_denominator, 1),
        "entity_sentences": entity_denominator,
        "adjacent_duplication_rate": repetition_count / max(len(samples), 1),
        "samples": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ncm", type=Path, default=Path("artifacts/wmt14/evaluation-500.json"))
    parser.add_argument("--baseline", type=Path, default=Path("artifacts/wmt14/nllb-baseline.json"))
    parser.add_argument("--spacy-model", default="de_core_news_sm")
    parser.add_argument("--out", type=Path, default=Path("artifacts/wmt14/consistency.json"))
    args = parser.parse_args()
    os.environ.setdefault("PYDANTIC_DISABLE_PLUGINS", "1")
    import spacy
    nlp = spacy.load(args.spacy_model)
    ncm = json.loads(args.ncm.read_text(encoding="utf-8"))
    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    baseline_samples = align_samples(ncm["samples"], baseline["samples"])
    result = {
        "ncm": evaluate_system("NCM", ncm["samples"], nlp),
        "baseline": evaluate_system("NLLB", baseline_samples, nlp),
    }
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    for system in ("ncm", "baseline"):
        data = result[system]
        print(system, json.dumps({key: value for key, value in data.items() if key != "samples"}, indent=2))


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
