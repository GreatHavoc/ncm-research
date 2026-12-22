"""Score completed blinded WMT14 review labels against the separate system key."""

import argparse
import json
from pathlib import Path
import random
import statistics


def score_rows(labels, key):
    key_by_index = {row["dataset_index"]: row for row in key}
    if len(key_by_index) != len(key):
        raise ValueError("duplicate dataset index in key")
    label_by_index = {row["dataset_index"]: row for row in labels}
    if len(label_by_index) != len(labels):
        raise ValueError("duplicate dataset index in labels")
    if set(label_by_index) != set(key_by_index):
        raise ValueError("label and key dataset indices differ")
    systems = {"nim": [], "nllb": []}
    severe = {"nim": [], "nllb": []}
    outcomes = {"nim_win": 0, "nllb_win": 0, "tie": 0, "both_bad": 0}
    for index, label in label_by_index.items():
        mapping = key_by_index[index]
        for system, slot in (("nim", "A" if mapping["A"] == "nim" else "B"), ("nllb", "A" if mapping["A"] == "nllb" else "B")):
            systems[system].append(label[f"adequacy_{slot}"])
            severe[system].append(bool(label[f"severe_error_{slot}"]))
        preference = label["preference"]
        if preference == "Tie":
            outcomes["tie"] += 1
        elif preference == "Both bad":
            outcomes["both_bad"] += 1
        else:
            chosen_system = mapping[preference]
            outcomes[f"{chosen_system}_win"] += 1
    paired = list(zip(systems["nim"], systems["nllb"]))
    rng = random.Random(42)
    deltas = []
    for _ in range(1000):
        sample = [paired[rng.randrange(len(paired))] for _ in paired]
        deltas.append(statistics.mean(a - b for a, b in sample))
    deltas.sort()
    result = {
        "sample_count": len(labels),
        "mean_adequacy": {system: statistics.mean(values) for system, values in systems.items()},
        "severe_error_rate": {system: statistics.mean(values) for system, values in severe.items()},
        "preference_counts": outcomes,
        "nim_win_rate": outcomes["nim_win"] / len(labels),
        "nim_minus_nllb_mean_adequacy": statistics.mean(systems["nim"]) - statistics.mean(systems["nllb"]),
        "bootstrap_95_interval_for_mean_difference": [deltas[24], deltas[974]],
        "gates": {
            "mean_adequacy_at_least_4": statistics.mean(systems["nim"]) >= 4.0,
            "severe_error_rate_at_most_5_percent": statistics.mean(severe["nim"]) <= 0.05,
            "mean_difference_at_least_minus_0_2": statistics.mean(systems["nim"]) - statistics.mean(systems["nllb"]) >= -0.2,
            "nim_win_rate_at_least_45_percent": outcomes["nim_win"] / len(labels) >= 0.45,
        },
    }
    result["passed"] = all(result["gates"].values())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--key", type=Path, default=Path("artifacts/wmt14/blinded-review-key.json"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/wmt14/blinded-review-score.json"))
    args = parser.parse_args()
    labels_payload = json.loads(args.labels.read_text(encoding="utf-8"))
    labels = labels_payload["labels"]
    key = json.loads(args.key.read_text(encoding="utf-8"))
    result = score_rows(labels, key)
    result["reviewer"] = labels_payload.get("reviewer", "anonymous")
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
