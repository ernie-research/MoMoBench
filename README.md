<div align="center">
  <img src="assets/logo.svg" alt="MoMoBench Logo" width="84" />
  <h1>MoMoBench</h1>
  <p><b>Benchmarking Agentic 3D Modeling and Motion in Native Blender</b></p>

  <p>
    <a href="https://ernie-research.github.io/MoMoBench/"><img src="https://img.shields.io/badge/Project_Page-MoMoBench-112532?style=for-the-badge" alt="Project Page" /></a>
    <a href="https://huggingface.co/datasets/ernie-research/MoMoBench"><img src="https://img.shields.io/badge/Hugging_Face-Dataset-E0680E?style=for-the-badge&logo=huggingface&logoColor=white" alt="Hugging Face Dataset" /></a>
    <img src="https://img.shields.io/badge/Blender-5.0.1-F4B044?style=for-the-badge&logo=blender&logoColor=112532" alt="Blender 5.0.1" />
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-284B63?style=for-the-badge" alt="License" /></a>
  </p>

  <p>
    <b><a href="https://github.com/ShawnJoeng">Xiaowen Yang</a></b> &nbsp;·&nbsp; <b>Xiangkun Hu</b> &nbsp;·&nbsp; <b>Zhengfan Wu</b><br/>
    <sub>Baidu &nbsp;|&nbsp; Correspondence: <code>yangxiaowen03@baidu.com</code></sub>
  </p>

  <p>
    <a href="#why-momobench">Why MoMoBench</a> &nbsp;·&nbsp;
    <a href="#task-taxonomy--3d-craft-coverage">Taxonomy</a> &nbsp;·&nbsp;
    <a href="#verification-pipeline">Pipeline</a> &nbsp;·&nbsp;
    <a href="#leaderboard">Leaderboard</a> &nbsp;·&nbsp;
    <a href="#human-alignment">Human Alignment</a> &nbsp;·&nbsp;
    <a href="#quick-start">Quick Start</a> &nbsp;·&nbsp;
    <a href="#citation">Citation</a>
  </p>
</div>

<br/>

<div align="center">

| 303 | 101 | 14,064 | 15 | 5,292 |
| :---: | :---: | :---: | :---: | :---: |
| **Client Briefs** | **Balanced Subcategories** | **Grading Criteria** | **Physical Defect Probes** | **Blind Expert Votes** |

</div>

<br/>

<p align="center">
  <img src="assets/teaser.png" alt="MoMoBench Domain Showcase" width="100%" />
  <br/>
  <sub><i>Representative autonomous 3D agent deliveries across Environments &amp; Spaces, Objects &amp; Vehicles, and Characters &amp; Creatures.</i></sub>
</p>

---

## Why MoMoBench?

Leading 3D agents can now generate Blender Python scripts that look convincing from a single curated camera angle. Yet when those native `.blend` files are opened and played across their full animation timelines, **70.7% of 4,545 deliveries** across 15 frontier systems trigger at least one severe production defect—such as bus tires tumbling sideways off-axis, offshore rig steel lattices piercing moving top-drives, detached rigid hoses floating in mid-air, vehicle hoods flickering with coplanar z-fighting, hands poking into thighs, or humanoid elbows bending backward during motion.

<p align="center">
  <img src="assets/failures_overview.png" alt="Six Real Caught Engineering Failures" width="84%" />
  <br/>
  <sub><i>Static high-<code>R</code> renders vs. caught probe states and multi-angle / multi-frame proof across all three domains.</i></sub>
</p>

> **MoMoBench** evaluates real 3D production readiness—opening native `.blend` scenes and `.mp4` videos directly without assuming a single reference mesh, auditing editability alongside terminal geometry and sequential frame-1 physics playback.

---

## Task Taxonomy & 3D Craft Coverage

MoMoBench consists of **303 real-world natural-language client briefs**, strictly macro-balanced with **3 tasks per leaf** across **3 domains**, **29 mid-level categories**, and **101 fine-grained leaf subcategories**, spanning all **16 dominant native Blender craft skills** and **14,064 task-specific grading criteria**.

<p align="center">
  <img src="assets/taxonomy_overview.png" alt="MoMoBench Taxonomy and 16 Craft Skills" width="100%" />
</p>

---

## Verification Pipeline

Every valid delivery passes an **L0 asset gate** and splits into two read-only copies: a **terminal-state copy** stepped to the final frame for structural, multi-view, and static overlap audits, and an **unedited timeline copy** simulated sequentially from frame 1 for faithful cloth, rigid-body, and rigging physics. Six continuous quality layers combine via a weighted geometric mean $R$, then multiply by seven family-merged defect factors $P_1 \cdots P_7$ so severe failures cannot be masked by lighting polish.

<p align="center">
  <img src="assets/pipeline_architecture.png" alt="Four-Stage Verification Pipeline" width="100%" />
</p>

<details>
<summary><b>View Exact Six-Layer Weights &amp; Seven Multiplicative Defect Factors</b></summary>

<br/>

| Layer | Share | Primary Verification Scope |
| :--- | :---: | :--- |
| **L1 · Geometry** | `7.2%` | Mesh hygiene, watertightness, manifold topology |
| **L2 · Visual** | `20.0%` | Chunked SigLIP-2 coverage, cross-view DINOv2 consistency, aesthetics, form integrity |
| **L3 · Compliance** | `21.6%` | Programmatic scene-graph criteria and controlled multi-view visual criteria |
| **L4 · Editability** | `15.2%` | Material slots & variants, naming hierarchy, exposed parameters, rigging infrastructure |
| **L6 · Space & Craft** | `16.0%` | BVH-grounded contact support, spatial layout, metric scale, shading, craft quality |
| **L7 · Motion & Video** | `20.0%` | Full-timeline 4D realism, smoothness, physical causality, temporal criteria, camera framing |

| Defect Factor | Symbol | Multipliers | Caught Production Failures |
| :--- | :---: | :---: | :--- |
| **Usability** | $P_{\text{use}}$ | `1.00 / 0.85 / 0.60` | Unrecognizable assets, collapsed/detached parts, $\ge 50\times$ skin tears, accessory drift, inverted joints, blackout dips |
| **Clipping** | $P_{\text{clip}}$ | `1.00 / 0.90 / 0.75 / 0.55` | Static overlap, differential animation clipping, 3-ray hand poking, cloth roof-piercing |
| **Action Completion** | $P_{\text{act}}$ | `1.00 / 0.92 / 0.80 / 0.65` | Truncated or stalled requested motions verified via velocity timelines and 24-frame densification |
| **Z-Fight / Flicker** | $P_{\text{zf/fl}}$ | `1.00 / 0.98 / 0.94 / 0.88` | Same-facing coplanar face overlap and high-frequency temporal brightness flicker |
| **Video Sync** | $P_{\text{vid}}$ | `1.00 / 0.95 / 0.85` | Mismatch or $<50\%$ active motion duration coverage between `.mp4` and `.blend` timeline |
| **Video Quality** | $P_{\text{vq}}$ | `1.00 / 0.98 / 0.95` | Render resolution degradation and Immerkaer high-frequency noise artifacts |
| **Gait / Pose** | $P_{\text{gait}}$ | `1.00 / 0.90 / 0.80` | Backward walking, reversed head/body orientation, and abnormal locomotion vectors |

</details>

---

## Leaderboard

Full 303-task benchmark results across **15 frontier model-agent systems** and **4,545 valid deliveries** evaluated in isolated **Blender 5.0.1** containers with the 5-vote `DeepSeek-V4.1-Flash-1017` evaluator.

<p align="center">
  <img src="assets/leaderboard_layers.png" alt="MoMoBench 15-System Leaderboard and Six-Layer Profile" width="100%" />
</p>

<br/>

<div align="center">

| Rank | Model | Tier | Final $T$ | Base $R$ | Retention $T/R$ | Environments | Objects | Characters |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 🥇 | **GPT-6.2-Astra** | ![T1](https://img.shields.io/badge/-Tier_1-112532?style=flat-square) | **0.7602** | 0.8369 | **90.8%** | 0.7518 | **0.7693** | 0.7645 |
| 🥈 | **GPT-6.2-Sol** | ![T1](https://img.shields.io/badge/-Tier_1-112532?style=flat-square) | **0.7572** | **0.8438** | 89.7% | 0.7468 | 0.7488 | **0.7880** |
| 🥉 | **GPT-6.1-Sol** | ![T1](https://img.shields.io/badge/-Tier_1-112532?style=flat-square) | **0.7460** | 0.8418 | 88.6% | **0.7572** | 0.7222 | 0.7551 |
| 4 | **Claude Opus 5.5** | ![T1](https://img.shields.io/badge/-Tier_1-112532?style=flat-square) | **0.7411** | 0.8311 | 89.2% | 0.7336 | 0.7327 | 0.7664 |
| 5 | **DeepSeek-V4.1-Flash-1214** | ![T2](https://img.shields.io/badge/-Tier_2-E0680E?style=flat-square) | **0.7260** | 0.8341 | 87.0% | 0.7404 | 0.7026 | 0.7285 |
| 6 | **MiniMax-M4** | ![T2](https://img.shields.io/badge/-Tier_2-E0680E?style=flat-square) | **0.7175** | 0.8203 | 87.5% | 0.7065 | 0.7124 | 0.7451 |
| 7 | **Hy4** | ![T2](https://img.shields.io/badge/-Tier_2-E0680E?style=flat-square) | **0.7071** | 0.8262 | 85.6% | 0.7152 | 0.7019 | 0.6985 |
| 8 | **DeepSeek-V4.1-Flash-1017** | ![T2](https://img.shields.io/badge/-Tier_2-E0680E?style=flat-square) | **0.6973** | 0.8240 | 84.6% | 0.7098 | 0.6793 | 0.6964 |
| 9 | **ERNIE-5.5-Flash-Preview** | ![T2](https://img.shields.io/badge/-Tier_2-E0680E?style=flat-square) | **0.6959** | 0.8129 | 85.6% | 0.6878 | 0.6775 | 0.7352 |
| 10 | **MiMo-V2.6-Flash** | ![T3](https://img.shields.io/badge/-Tier_3-7B8E9B?style=flat-square) | **0.6563** | 0.7927 | 82.8% | 0.6849 | 0.6490 | 0.6109 |
| 11 | **GLM-5.3-Flash** | ![T3](https://img.shields.io/badge/-Tier_3-7B8E9B?style=flat-square) | **0.6376** | 0.7771 | 82.0% | 0.6555 | 0.6263 | 0.6178 |
| 12 | **Grok-4.7** | ![T3](https://img.shields.io/badge/-Tier_3-7B8E9B?style=flat-square) | **0.6076** | 0.7740 | 78.5% | 0.6603 | 0.5721 | 0.5525 |
| 13 | **Kimi-K3** | ![T3](https://img.shields.io/badge/-Tier_3-7B8E9B?style=flat-square) | **0.5980** | 0.7598 | 78.7% | 0.6144 | 0.6018 | 0.5616 |
| 14 | **GLM-5.3** | ![T3](https://img.shields.io/badge/-Tier_3-7B8E9B?style=flat-square) | **0.5893** | 0.7452 | 79.1% | 0.6211 | 0.5801 | 0.5401 |
| 15 | **Gemini-3.8-Flash** | ![T3](https://img.shields.io/badge/-Tier_3-7B8E9B?style=flat-square) | **0.5583** | 0.7284 | 76.6% | 0.5932 | 0.5562 | 0.4941 |

</div>

<details>
<summary><b>View Full Six-Layer Score Breakdown (L1 · L2 · L3 · L4 · L6 · L7)</b></summary>

<br/>

| # | Model | Final $T$ | Base $R$ | L1 Geom | L2 Visual | L3 Compl | L4 Edit | L6 Craft | L7 Motion |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | GPT-6.2-Astra | **0.7602** | 0.8369 | 0.850 | **0.714** | 0.908 | 0.893 | 0.891 | 0.846 |
| 2 | GPT-6.2-Sol | 0.7572 | **0.8438** | 0.872 | 0.704 | 0.914 | 0.911 | **0.896** | **0.856** |
| 3 | GPT-6.1-Sol | 0.7460 | 0.8418 | 0.899 | 0.703 | 0.919 | 0.913 | 0.889 | 0.832 |
| 4 | Claude Opus 5.5 | 0.7411 | 0.8311 | 0.878 | 0.682 | 0.907 | 0.910 | 0.874 | 0.846 |
| 5 | DeepSeek-V4.1-Flash-1214 | 0.7260 | 0.8341 | 0.885 | 0.689 | **0.920** | **0.925** | 0.877 | 0.820 |
| 6 | MiniMax-M4 | 0.7175 | 0.8203 | 0.853 | 0.678 | 0.908 | 0.894 | 0.877 | 0.830 |
| 7 | Hy4 | 0.7071 | 0.8262 | 0.897 | 0.686 | 0.917 | 0.897 | 0.841 | 0.832 |
| 8 | DeepSeek-V4.1-Flash-1017 | 0.6973 | 0.8240 | 0.892 | 0.672 | 0.907 | 0.912 | 0.861 | 0.826 |
| 9 | ERNIE-5.5-Flash-Preview | 0.6959 | 0.8129 | 0.878 | 0.677 | 0.902 | 0.885 | 0.848 | 0.813 |
| 10 | MiMo-V2.6-Flash | 0.6563 | 0.7927 | 0.889 | 0.646 | 0.886 | 0.860 | 0.787 | 0.826 |
| 11 | GLM-5.3-Flash | 0.6376 | 0.7771 | 0.895 | 0.634 | 0.867 | 0.863 | 0.754 | 0.800 |
| 12 | Grok-4.7 | 0.6076 | 0.7740 | 0.899 | 0.622 | 0.869 | 0.876 | 0.740 | 0.798 |
| 13 | Kimi-K3 | 0.5980 | 0.7598 | **0.899** | 0.608 | 0.849 | 0.870 | 0.740 | 0.776 |
| 14 | GLM-5.3 | 0.5893 | 0.7452 | 0.889 | 0.580 | 0.831 | 0.861 | 0.717 | 0.792 |
| 15 | Gemini-3.8-Flash | 0.5583 | 0.7284 | 0.872 | 0.574 | 0.820 | 0.853 | 0.697 | 0.752 |

</details>

<p align="center">
  Explore interactive 3D models, animations, and side-by-side failure inspections on the <a href="https://ernie-research.github.io/MoMoBench/"><b>MoMoBench Project Page</b></a>.
</p>

---

## Human Alignment

We validated automated scoring against **5,292 blind expert votes** over **756 anonymous pairs** covering **189 deliveries**, where seven domain experts inspected each submission's animation video alongside an interactive 360° GLB model.

<p align="center">
  <img src="assets/human_alignment.png" alt="Human Alignment Study" width="100%" />
</p>

---

## Quick Start

### 1. Download the Benchmark Dataset

Pull all 303 pure-English task briefs, 14,064 grading criteria, and 3 / 2 / 1 importance weights from [`ernie-research/MoMoBench`](https://huggingface.co/datasets/ernie-research/MoMoBench):

```bash
pip install huggingface_hub
python scripts/download_dataset.py --out ./data/momobench_tasks
```

### 2. Build the Reproducible Verifier Container

The evaluator is pinned to **Blender 5.0.1** with CPU PyTorch, SigLIP-2, and DINOv2 baked into the image for offline reproducibility:

```bash
docker build -f docker/Dockerfile -t momobench-verifier:latest .
```

### 3. Configure a Visual Judge Endpoint

MoMoBench uses an Anthropic Messages API compatible endpoint (`/v1/messages`) for multi-vote visual judging:

```bash
export MOMOBENCH_JUDGE_BASE_URL="https://your-messages-api-endpoint"
export MOMOBENCH_JUDGE_API_KEY="your-api-key"
export MOMOBENCH_JUDGE_MODEL="deepseek-v4.1-flash-1017"
export MOMOBENCH_VOTES=5
```

### 4. Evaluate Submissions & Summarize Scores

Each task submission directory should contain the agent's native `final.blend` file and accompanying `.mp4` showcase video:

```bash
# Single task inside the verifier container
docker run --rm \
  -e MOMOBENCH_JUDGE_BASE_URL \
  -e MOMOBENCH_JUDGE_API_KEY \
  -e MOMOBENCH_JUDGE_MODEL \
  -v "$(pwd)/data/momobench_tasks/tasks/q00081:/tests/dataset:ro" \
  -v "$(pwd)/submissions/my_agent/q00081:/workspace/exports:ro" \
  -v "$(pwd)/outputs/my_agent/q00081:/logs/verifier" \
  momobench-verifier:latest

# Batch evaluation across all 303 tasks
python scripts/run_eval.py \
  --dataset-dir ./data/momobench_tasks \
  --submissions-dir ./submissions/my_agent \
  --output-dir ./outputs/my_agent \
  --docker-image momobench-verifier:latest \
  --workers 4

# Aggregate results into summary JSON
python scripts/summarize_results.py --outputs-dir ./outputs/my_agent
```

---

## Repository Layout

```text
MoMoBench/
├── momobench/
│   ├── verify.py                  # Single-task verification entrypoint
│   └── eval_env/                  # Dual-copy rendering, 15 physical probes, VLM judge, score engine
├── docker/
│   ├── Dockerfile                 # Reproducible Blender 5.0.1 + SigLIP-2 + DINOv2 verifier image
│   ├── install_blender.sh         # SHA-256 verified Blender 5.0.1 installer
│   ├── fetch_models.py            # Offline-cache fetcher for SigLIP-2 and DINOv2
│   └── requirements-verifier.txt
├── scripts/
│   ├── download_dataset.py        # Download 303 tasks & rubrics from Hugging Face
│   ├── run_eval.py                # Single-task or batch evaluation runner
│   └── summarize_results.py       # Aggregate scored outputs into leaderboard stats
├── docs/                          # Static Project Page hosted on GitHub Pages
└── assets/                        # Brand logo and unified editorial charts
```

---

## Contributors & License

- **Maintainers**: [@ShawnJoeng](https://github.com/ShawnJoeng) · MoMoBench Team at Baidu
- **Code & Scripts**: [Apache License 2.0](LICENSE)
- **Benchmark Dataset & Rubrics**: [CC-BY-4.0](https://huggingface.co/datasets/ernie-research/MoMoBench)

## Citation

```bibtex
@article{yang2026momobench,
  title   = {MoMoBench: Benchmarking Agentic 3D Modeling and Motion},
  author  = {Yang, Xiaowen and Hu, Xiangkun and Wu, Zhengfan},
  journal = {arXiv preprint},
  year    = {2026},
  url     = {https://ernie-research.github.io/MoMoBench/}
}
```
