#!/usr/bin/env python3
"""Render the standardized MoMoBench agent prompt for any task ID."""
import argparse
import os
import sys

TEMPLATE = """# MoMoBench {qid}

## Task

{brief}

## Deliverables

Save the editable project as `{exports_dir}/final.blend`. Put every other file the request asks for
(preview images, renders, videos, model exports, texture dependencies) under `{exports_dir}/` as well.
Pack textures into the .blend or keep relative paths inside that directory, so the project opens in a fresh
environment. Only what is under `{exports_dir}/` is handed to the evaluator.

## Animation

If the request above includes motion, store all of it in the saved .blend: keyframes, actions, drivers,
modifiers, constraints, and any physics must live in the file, and the scene's frame range
(`frame_start`..`frame_end`) must cover the whole animation. The evaluator opens your .blend, steps through
the timeline, and renders frames on its own, so the project must play without any external script. Set a
scene camera that keeps the subject in view while it moves, and render the showcase animation as an `.mp4`
under `{exports_dir}/`.

## Tools

Blender 5.0.1 is installed as `blender` (headless: `blender -b --python script.py`); write for the 5.0 Python
API. Inspect your result (for example render a few frames) and save your work before finishing.
"""


def main():
    parser = argparse.ArgumentParser(description="Format a MoMoBench task prompt with the standard delivery contract.")
    parser.add_argument("--dataset-dir", required=True, help="Dataset directory (containing tasks/qXXXXX/query_en.txt).")
    parser.add_argument("--task", required=True, help="Task ID such as q00081.")
    parser.add_argument("--exports-dir", default="/workspace/exports", help="Submission export directory path in prompt.")
    args = parser.parse_args()

    tasks_root = os.path.join(args.dataset_dir, "tasks") if os.path.isdir(os.path.join(args.dataset_dir, "tasks")) else args.dataset_dir
    qpath = os.path.join(tasks_root, args.task, "query_en.txt")
    if not os.path.isfile(qpath):
        sys.exit(f"Task brief not found: {qpath}")

    brief = open(qpath, encoding="utf-8").read().strip()
    print(TEMPLATE.format(qid=args.task, brief=brief, exports_dir=args.exports_dir.rstrip("/")))


if __name__ == "__main__":
    main()
