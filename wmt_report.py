"""Build the final NCM versus NLLB WMT14 comparison report."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ncm", type=Path, default=Path("artifacts/wmt14/summary.json"))
    parser.add_argument("--baseline", type=Path, default=Path("artifacts/wmt14/nllb-baseline.json"))
    parser.add_argument("--comet", type=Path, default=Path("artifacts/wmt14/comet.json"))
    parser.add_argument("--consistency", type=Path, default=Path("artifacts/wmt14/consistency.json"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/wmt14/comparison.json"))
    args = parser.parse_args()
    ncm = json.loads(args.ncm.read_text(encoding="utf-8"))
    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    comet = json.loads(args.comet.read_text(encoding="utf-8"))
    consistency = json.loads(args.consistency.read_text(encoding="utf-8"))
    systems = {
        "NCM": {
            "bleu": ncm["bleu"],
            "chrf": ncm["chrf"],
            "comet": comet["ncm"]["mean"],
            "numeric_consistency": consistency["ncm"]["numeric_consistency"],
            "per_org_consistency": consistency["ncm"]["per_org_consistency"],
            "adjacent_duplication_rate": consistency["ncm"]["adjacent_duplication_rate"],
            "generation_seconds": ncm["generation_seconds"],
        },
        "NLLB": {
            "bleu": baseline["bleu"],
            "chrf": baseline["chrf"],
            "comet": comet["baseline"]["mean"],
            "numeric_consistency": consistency["baseline"]["numeric_consistency"],
            "per_org_consistency": consistency["baseline"]["per_org_consistency"],
            "adjacent_duplication_rate": consistency["baseline"]["adjacent_duplication_rate"],
            "generation_seconds": baseline["generation_seconds"],
        },
    }
    result = {
        "sample_count": ncm["sample_count"],
        "systems": systems,
        "baseline_minus_ncm": {
            key: systems["NLLB"][key] - systems["NCM"][key] for key in systems["NCM"]
        },
    }
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    lines = [
        "# WMT14 system comparison",
        "",
        f"Same {result['sample_count']} seeded source and reference pairs.",
        "",
        "| Metric | NCM | NLLB | NLLB minus NCM |",
        "| --- | --- | --- | --- |",
    ]
    for key in systems["NCM"]:
        lines.append(
            f"| {key} | {systems['NCM'][key]:.4f} | {systems['NLLB'][key]:.4f} | "
            f"{result['baseline_minus_ncm'][key]:.4f} |"
        )
    args.out.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
