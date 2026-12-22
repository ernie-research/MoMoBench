#!/usr/bin/env python3
"""Aggregate MoMoBench per-task verification outputs into summary statistics."""
import argparse
import json
import os


def load_domains(dataset_dir):
    """Optional mapping qid -> level1 domain from data/tasks.jsonl or tasks/qXXXXX/task.json."""
    if not dataset_dir:
        return {}
    domains = {}
    jsonl_path = os.path.join(dataset_dir, "data", "tasks.jsonl")
    if os.path.isfile(jsonl_path):
        with open(jsonl_path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    if row.get("task_id") and row.get("level1"):
                        domains[row["task_id"]] = row["level1"]
    return domains


def main():
    parser = argparse.ArgumentParser(description="Summarize MoMoBench verification outputs.")
    parser.add_argument("--outputs-dir", required=True, help="Directory containing per-task qXXXXX verifier outputs.")
    parser.add_argument("--dataset-dir", default=None, help="Optional dataset root for per-domain breakdown.")
    parser.add_argument("--out-json", default=None, help="Optional path to save aggregated JSON.")
    args = parser.parse_args()

    domains = load_domains(args.dataset_dir)
    totals, raws = [], []
    layers = {k: [] for k in ("L1", "L2", "L3", "L4", "L6", "L7")}
    domain_scores = {}
    scored = unscored = 0
    unscored_reasons = {}

    for qid in sorted(os.listdir(args.outputs_dir)):
        if not qid.startswith("q"):
            continue
        qdir = os.path.join(args.outputs_dir, qid)
        if not os.path.isdir(qdir):
            continue
        detail_path = os.path.join(qdir, "detail.json")
        if not os.path.isfile(detail_path):
            unscored += 1
            unscored_reasons[qid] = "missing detail.json"
            continue
        detail = json.load(open(detail_path, encoding="utf-8"))
        if detail.get("status") != "scored":
            unscored += 1
            unscored_reasons[qid] = detail.get("reason", "unscored")
            continue

        sc = detail.get("score") or {}
        t_val = float(sc.get("total", detail.get("reward", 0.0)))
        r_val = float(sc.get("total_raw", 0.0))
        scored += 1
        totals.append(t_val)
        raws.append(r_val)
        ls = sc.get("layer_scores") or {}
        for k in layers:
            if ls.get(k) is not None:
                layers[k].append(float(ls[k]))
        dom = domains.get(qid)
        if dom:
            domain_scores.setdefault(dom, []).append(t_val)

    summary = {
        "scored": scored,
        "unscored": unscored,
        "mean_final_T": round(sum(totals) / len(totals), 4) if totals else 0.0,
        "mean_base_R": round(sum(raws) / len(raws), 4) if raws else 0.0,
        "retention_T_over_R": round((sum(totals) / sum(raws)) * 100.0, 2) if sum(raws) > 0 else 0.0,
        "layer_means": {k: round(sum(v) / len(v), 4) for k, v in layers.items() if v},
    }
    if domain_scores:
        summary["domain_means"] = {k: round(sum(v) / len(v), 4) for k, v in sorted(domain_scores.items())}
    if unscored_reasons:
        summary["unscored_tasks"] = unscored_reasons

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
