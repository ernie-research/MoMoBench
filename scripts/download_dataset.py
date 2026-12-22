#!/usr/bin/env python3
"""Download MoMoBench tasks and rubrics from Hugging Face."""
import argparse
import os
from huggingface_hub import snapshot_download


def main():
    parser = argparse.ArgumentParser(description="Download MoMoBench tasks from Hugging Face.")
    parser.add_argument("--repo-id", default="ernie-research/MoMoBench", help="Hugging Face dataset repo ID.")
    parser.add_argument("--out", default="./data/momobench_tasks", help="Local target directory.")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    local_dir = snapshot_download(
        repo_id=args.repo_id,
        repo_type="dataset",
        allow_patterns=["tasks/**", "data/tasks.jsonl"],
        local_dir=args.out,
    )
    tasks_dir = os.path.join(local_dir, "tasks")
    n_tasks = len([d for d in os.listdir(tasks_dir) if d.startswith("q")]) if os.path.isdir(tasks_dir) else 0
    print(f"Downloaded {n_tasks} MoMoBench tasks to {local_dir}")


if __name__ == "__main__":
    main()
