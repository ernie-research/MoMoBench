#!/usr/bin/env python3
"""Aggregate MoMoBench per-task verification outputs into summary statistics."""
import argparse
import json
import os


def main():
    parser = argparse.ArgumentParser(description="Summarize MoMoBench verification outputs.")
    parser.add_argument("--outputs-dir", required=True, help="Directory containing per-task verifier outputs.")
    parser.add_argument("--out-json", default=None, help="Optional path to save aggregated JSON.")
    args = parser.parse_args()

    totals, raws = [], []
    layers = {k: [] for k in ("L1", "L2", "L3", "L4", "L6", "L7")}
    scored = unscored = 0

    for qid in sorted(os.listdir(args.outputs_dir)):
        if not qid.startswith("q"):
            continue
        p = os.path.join(args.outputs_dir, qid, "case", "score_v3.json")
        if not os.path.exists(p):
            unscored += 1
            continue
        d = json.load(open(p, encoding="utf-8"))
        scored += 1
        totals.append(float(d.get("total", 0.0)))
        raws.append(float(d.get("total_raw", 0.0)))
        ls = d.get("layer_scores") or {}
        for k in layers:
            if ls.get(k) is not None:
                layers[k].append(float(ls[k]))

    summary = {
        "scored": scored,
        "unscored": unscored,
        "mean_final_T": round(sum(totals) / len(totals), 4) if totals else 0.0,
        "mean_base_R": round(sum(raws) / len(raws), 4) if raws else 0.0,
        "retention_T_over_R": round((sum(totals) / sum(raws)) * 100.0, 2) if sum(raws) > 0 else 0.0,
        "layer_means": {k: round(sum(v) / len(v), 4) for k, v in layers.items() if v},
    }
    print(json.dumps(summary, indent=2))
    if args.out_json:
        json.dump(summary, open(args.out_json, "w", encoding="utf-8"), indent=2)


if __name__ == "__main__":
    main()
