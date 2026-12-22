"""Score NCM and NLLB WMT14 outputs with Unbabel COMET."""

import argparse
import functools
import json
from pathlib import Path
import statistics
import sys
import time

import torch


if not hasattr(functools, "_HashedSeq"):
    class _HashedSeq(list):
        __slots__ = ("hashvalue",)

        def __init__(self, values=()):
            self.hashvalue = hash(values)
            super().__init__(values)

    functools._HashedSeq = _HashedSeq

from comet import download_model, load_from_checkpoint

from consistency import align_samples


def score_system(model, name, samples):
    data = [
        {"src": row["source"], "mt": row["hypothesis"], "ref": row["reference"]}
        for row in samples
    ]
    prediction = model.predict(
        data, batch_size=16, gpus=0, devices=1, accelerator="cpu", progress_bar=False
    )
    scores = [float(value) for value in prediction.scores]
    return {
        "system": name,
        "mean": float(prediction.system_score),
        "median": statistics.median(scores),
        "std": statistics.pstdev(scores),
        "min": min(scores),
        "max": max(scores),
        "scores": scores,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ncm", type=Path, default=Path("artifacts/wmt14/evaluation-500.json"))
    parser.add_argument("--baseline", type=Path, default=Path("artifacts/wmt14/nllb-baseline.json"))
    parser.add_argument("--comet-model", default="Unbabel/wmt22-comet-da")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--system", choices=["ncm", "baseline", "both"], default="both")
    parser.add_argument("--out", type=Path, default=Path("artifacts/wmt14/comet.json"))
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    ncm = json.loads(args.ncm.read_text(encoding="utf-8"))
    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    baseline_samples = align_samples(ncm["samples"], baseline["samples"])
    checkpoint = download_model(args.comet_model)
    model = load_from_checkpoint(checkpoint)
    started = time.perf_counter()
    result = {
        "model": args.comet_model,
        "sample_count": len(ncm["samples"]),
        "scoring_seconds": time.perf_counter() - started,
    }
    if args.system in {"ncm", "both"}:
        result["ncm"] = score_system(model, "NCM", ncm["samples"])
    if args.system in {"baseline", "both"}:
        result["baseline"] = score_system(model, "NLLB", baseline_samples)
    result["scoring_seconds"] = time.perf_counter() - started
    if args.system == "both":
        result["baseline_minus_ncm"] = result["baseline"]["mean"] - result["ncm"]["mean"]
        result["samples"] = [
            {
                "dataset_index": ncm_row["dataset_index"],
                "source": ncm_row["source"],
                "reference": ncm_row["reference"],
                "ncm_hypothesis": ncm_row["hypothesis"],
                "baseline_hypothesis": baseline_row["hypothesis"],
                "ncm_comet": result["ncm"]["scores"][index],
                "baseline_comet": result["baseline"]["scores"][index],
            }
            for index, (ncm_row, baseline_row) in enumerate(zip(ncm["samples"], baseline_samples))
        ]
    for system in ("ncm", "baseline"):
        if system in result:
            result[system].pop("scores")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "samples"}, indent=2))


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
