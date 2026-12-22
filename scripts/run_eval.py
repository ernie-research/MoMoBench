#!/usr/bin/env python3
"""Batch runner for MoMoBench verifier containers."""
import argparse
import concurrent.futures
import os
import subprocess
import sys


def run_one(qid, dataset_dir, submissions_dir, output_dir, docker_image):
    ds_path = os.path.abspath(os.path.join(dataset_dir, qid))
    sub_path = os.path.abspath(os.path.join(submissions_dir, qid))
    out_path = os.path.abspath(os.path.join(output_dir, qid))
    os.makedirs(out_path, exist_ok=True)

    cmd = [
        "docker", "run", "--rm",
        "-e", "MOMOBENCH_JUDGE_BASE_URL",
        "-e", "MOMOBENCH_JUDGE_API_KEY",
        "-e", "MOMOBENCH_JUDGE_MODEL",
        "-e", "MOMOBENCH_VOTES",
        "-e", "MOMOBENCH_WORKERS",
        "-e", "MOMOBENCH_JUDGE_TIMEOUT",
        "-v", f"{ds_path}:/tests/dataset:ro",
        "-v", f"{sub_path}:/workspace/exports:ro",
        "-v", f"{out_path}:/logs/verifier",
        docker_image,
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    with open(os.path.join(out_path, "runner.log"), "w", encoding="utf-8") as f:
        f.write(res.stdout)
    reward_file = os.path.join(out_path, "reward.txt")
    score = open(reward_file).read().strip() if os.path.exists(reward_file) else "UNSCORED"
    return qid, res.returncode, score


def main():
    parser = argparse.ArgumentParser(description="Run MoMoBench verification across tasks.")
    parser.add_argument("--dataset-dir", required=True, help="Directory containing qXXXXX task folders.")
    parser.add_argument("--submissions-dir", required=True, help="Directory containing qXXXXX/final.blend submissions.")
    parser.add_argument("--output-dir", required=True, help="Directory to write verification outputs.")
    parser.add_argument("--docker-image", default="ghcr.io/ernie-research/momobench-verifier:latest")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--tasks", nargs="*", help="Optional subset of task IDs to evaluate.")
    args = parser.parse_args()

    for ev in ("MOMOBENCH_JUDGE_BASE_URL", "MOMOBENCH_JUDGE_API_KEY"):
        if not os.environ.get(ev):
            sys.exit(f"Missing required environment variable: {ev}")

    ds_root = os.path.join(args.dataset_dir, "tasks") if os.path.isdir(os.path.join(args.dataset_dir, "tasks")) else args.dataset_dir
    qids = sorted(args.tasks or [d for d in os.listdir(args.submissions_dir) if d.startswith("q") and os.path.isdir(os.path.join(ds_root, d))])
    print(f"Evaluating {len(qids)} tasks with {args.workers} workers...")

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_one, q, ds_root, args.submissions_dir, args.output_dir, args.docker_image) for q in qids]
        for fut in concurrent.futures.as_completed(futs):
            qid, rc, score = fut.result()
            print(f"[{qid}] rc={rc} score={score}", flush=True)


if __name__ == "__main__":
    main()
