<div align="center">
  <img src="assets/logo.svg" alt="MoMoBench Logo" width="68" />
  <h1>MoMoBench</h1>
  <p><b>Benchmarking LLMs on 3D Modeling and Motion in Native Blender</b></p>

  <p>
    <a href="https://ernie-research.github.io/MoMoBench/"><img src="https://img.shields.io/badge/Project_Page-MoMoBench-112532?style=flat-square" alt="Project Page" /></a>
    <a href="https://ernie.baidu.com/momobench/"><img src="https://img.shields.io/badge/CN-Mirror-E0680E?style=flat-square" alt="CN Mirror" /></a>
    <a href="https://github.com/ernie-research/MoMoBench/blob/main/paper/MoMoBench.pdf"><img src="https://img.shields.io/badge/Paper-PDF-B31B1B?style=flat-square" alt="Paper PDF" /></a>
    <a href="https://huggingface.co/datasets/ernie-research/MoMoBench"><img src="https://img.shields.io/badge/Hugging_Face-Dataset-E0680E?style=flat-square&logo=huggingface&logoColor=white" alt="Hugging Face Dataset" /></a>
    <a href="https://github.com/ernie-research/MoMoBench/pkgs/container/momobench-verifier"><img src="https://img.shields.io/badge/Docker-GHCR_Verifier-112532?style=flat-square&logo=docker&logoColor=white" alt="Docker Image" /></a>
    <a href="https://www.blender.org/"><img src="https://img.shields.io/badge/Blender-5.0.1-F4B044?style=flat-square&logo=blender&logoColor=112532" alt="Blender 5.0.1" /></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-284B63?style=flat-square" alt="License" /></a>
  </p>

  <p>
    <b><a href="https://github.com/ShawnJoeng">Xiaowen Yang</a></b> &nbsp;·&nbsp; <b>Xiangkun Hu</b> &nbsp;·&nbsp; <b>Zhengfan Wu</b><br/>
    <sub>Baidu &nbsp;|&nbsp; Correspondence: <code>yangxiaowen03@baidu.com</code></sub>
  </p>

  <p>
    <a href="#why-momobench">Why MoMoBench</a> &nbsp;·&nbsp;
    <a href="#taxonomy--3d-production-techniques">Taxonomy</a> &nbsp;·&nbsp;
    <a href="#multi-layer-verifier">Verifier</a> &nbsp;·&nbsp;
    <a href="#leaderboard">Leaderboard</a> &nbsp;·&nbsp;
    <a href="#human-calibration">Calibration</a> &nbsp;·&nbsp;
    <a href="#quick-start">Quick Start</a> &nbsp;·&nbsp;
    <a href="#citation">Citation</a>
  </p>
</div>

<p align="center">
  <img src="assets/stats_strip.png" alt="MoMoBench At A Glance" width="100%" />
</p>

<p align="center">
  <img src="assets/teaser.jpg" alt="MoMoBench Three-Domain Showcase" width="100%" />
  <br/>
  <sub><i>Representative deliverables across all three MoMoBench domains: Environments &amp; Spaces, Objects &amp; Vehicles, and Characters &amp; Creatures.</i></sub>
</p>

---

## Why MoMoBench?

Tool-using LLMs can now write Blender Python scripts that look close to studio-grade assets from a single curated camera angle. Yet when those native `.blend` projects are opened and played across their animation timelines, **70.7% of 4,545 deliveries** across 15 frontier LLMs fail at least one defect check—even among top-tier LLMs, where high aesthetic scores routinely hide severe rigid-body interpenetration, 82× skeletal skinning tears, or backward-bending joints.

<table>
  <tr>
    <td align="center" width="50%">
      <img src="assets/fail_01_astra_g35_clip.gif" alt="GPT-6.2-Astra Infiniti G35 Rigid-Body Clipping" width="100%" /><br/>
      <sub><b>GPT-6.2-Astra · Rigid-Body Interpenetration</b> · <code>R = 0.820 → T = 0.615</code><br/>X-ray PiP reveals Car A's hood piercing straight through Car B's cabin and windshield.</sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/fail_02_sol_l200_clip.gif" alt="GPT-6.2-Sol Mitsubishi L200 Side Clipping" width="100%" /><br/>
      <sub><b>GPT-6.2-Sol · Side-by-Side Seam Clipping</b> · <code>R = 0.876 → T = 0.482</code><br/>X-ray PiP exposes mirrors, A-pillars, doors, and fenders slicing along the centerline.</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="assets/fail_03_opus55_skin_tear.gif" alt="Claude Opus 5.5 Armor 82x Skinning Tear" width="100%" /><br/>
      <sub><b>Claude Opus 5.5 · 82× Belt Skinning Tear</b> · <code>R = 0.902 → T = 0.575</code><br/>Crouch close-up exposes waist belt straps exploding into spikes at 82× edge stretch.</sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/fail_04_sol_elbow_inv.gif" alt="GPT-6.2-Sol Bronze Hunter Elbow Inversion" width="100%" /><br/>
      <sub><b>GPT-6.2-Sol · Backward Elbow Inversion</b> · <code>R = 0.837 → T = 0.569</code><br/>Anatomy probe catches the hunter's right elbow bending backward &gt;35° across all 120 frames.</sub>
    </td>
  </tr>
</table>

<p align="center">
  <img src="assets/failures_overview.png" alt="Six Real Caught Production Failures" width="76%" />
  <br/>
  <sub><i>Six additional visually plausible deliveries caught across all three domains where high base quality scores <code>R</code> drop sharply to final scores <code>T</code> after defect penalties.</i></sub>
</p>

> **MoMoBench** evaluates LLMs' capability to build animated native Blender projects from natural-language briefs strictly from submitted deliverables—native *final.blend* scenes and `.mp4` showcase videos—without assuming a reference mesh or reading execution traces.

---

## Taxonomy & 3D Production Techniques

MoMoBench comprises **303 real-world production briefs**, strictly macro-balanced with **3 complementary tasks per leaf class** across **3 domains**, **29 mid-level categories**, and **101 leaf classes**, covering all **16 dominant 3D production techniques** and **14,064 task-specific rubrics**.

<p align="center">
  <img src="assets/taxonomy_overview.png" alt="MoMoBench Taxonomy and 16 Production Techniques" width="100%" />
</p>

---

## Multi-Layer Verifier

Every delivery first passes an **L0 asset validity gate** and splits into two read-only copies: a **terminal-state copy** stepped to the final frame for structural, multi-view, and static overlap audits, and an **unedited timeline copy** simulated sequentially from frame 1 for cloth, rigid-body, and rigging physics. Six continuous quality layers combine via a weighted geometric mean $R$, then multiply by seven family-merged defect multipliers $P_1 \cdots P_7$ so severe defects cannot be diluted by lighting polish.

<p align="center">
  <img src="assets/pipeline_architecture.png" alt="Four-Stage Multi-Layer Verifier" width="100%" />
</p>

<details>
<summary><b>View Six Quality Layer Weights &amp; Seven Multiplicative Defect Factors</b></summary>

<br/>

| Layer | Weight | Verification Scope |
| :--- | :---: | :--- |
| **L1 · Geometry** | `7.2%` | Mesh hygiene, watertightness, manifold topology |
| **L2 · Visual** | `20.0%` | Chunked SigLIP-2 coverage, cross-view DINOv2 consistency, aesthetics, form integrity |
| **L3 · Compliance** | `21.6%` | Programmatic scene-graph rubrics and controlled multi-view visual rubrics |
| **L4 · Scene Structure** | `15.2%` | Material slots & variants, naming hierarchy, exposed parameters, rigging infrastructure |
| **L6 · Space & Craft** | `16.0%` | BVH-grounded contact support, spatial layout, metric scale, shading, craft quality |
| **L7 · Motion & Video** | `20.0%` | Full-timeline 4D realism, smoothness, physical causality, temporal rubrics, camera framing |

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

Full 303-task evaluation across **15 frontier models with dedicated agent harnesses** and **4,545 valid deliveries** in isolated **Blender 5.0.1** containers, scored by the default 5-vote `DeepSeek-V4.1-Flash-1017` verifier.

<p align="center">
  <img src="assets/leaderboard_table.png" alt="MoMoBench Overall and Capability Leaderboard" width="100%" />
</p>

<p align="center">
  <img src="assets/leaderboard_layers.png" alt="MoMoBench Defect Retention and Six-Layer Capability Profile" width="100%" />
</p>

<details>
<summary><b>View Copy-Paste Markdown Table · All 15 Models, Domains, and Six Quality Layers</b></summary>

<br/>

| # | Model | Effort | Final $T$ | Base $R$ | $T/R$ | Env | Obj | Char | L1 Geom | L2 Visual | L3 Compl | L4 Struct | L6 Craft | L7 Motion |
| ---: | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | GPT-6.2-Astra | xhigh | **0.7602** | 0.8369 | **90.8%** | 0.7518 | **0.7693** | 0.7645 | 0.850 | **0.714** | 0.908 | 0.893 | 0.891 | 0.846 |
| 2 | GPT-6.2-Sol | xhigh | 0.7572 | **0.8438** | 89.7% | 0.7468 | 0.7488 | **0.7880** | 0.872 | 0.704 | 0.914 | 0.911 | **0.896** | **0.856** |
| 3 | GPT-6.1-Sol | xhigh | 0.7460 | 0.8418 | 88.6% | **0.7572** | 0.7222 | 0.7551 | 0.899 | 0.703 | 0.919 | 0.913 | 0.889 | 0.832 |
| 4 | Claude Opus 5.5 | xhigh | 0.7411 | 0.8311 | 89.2% | 0.7336 | 0.7327 | 0.7664 | 0.878 | 0.682 | 0.907 | 0.910 | 0.874 | 0.846 |
| 5 | DeepSeek-V4.1-Flash-1214 | max | 0.7260 | 0.8341 | 87.0% | 0.7404 | 0.7026 | 0.7285 | 0.885 | 0.689 | **0.920** | **0.925** | 0.877 | 0.820 |
| 6 | MiniMax-M4 | max | 0.7175 | 0.8203 | 87.5% | 0.7065 | 0.7124 | 0.7451 | 0.853 | 0.678 | 0.908 | 0.894 | 0.877 | 0.830 |
| 7 | Hy4 | max | 0.7071 | 0.8262 | 85.6% | 0.7152 | 0.7019 | 0.6985 | 0.897 | 0.686 | 0.917 | 0.897 | 0.841 | 0.832 |
| 8 | DeepSeek-V4.1-Flash-1017 | max | 0.6973 | 0.8240 | 84.6% | 0.7098 | 0.6793 | 0.6964 | 0.892 | 0.672 | 0.907 | 0.912 | 0.861 | 0.826 |
| 9 | ERNIE-5.5-Flash-Preview | max | 0.6959 | 0.8129 | 85.6% | 0.6878 | 0.6775 | 0.7352 | 0.878 | 0.677 | 0.902 | 0.885 | 0.848 | 0.813 |
| 10 | MiMo-V2.6-Flash | max | 0.6563 | 0.7927 | 82.8% | 0.6849 | 0.6490 | 0.6109 | 0.889 | 0.646 | 0.886 | 0.860 | 0.787 | 0.826 |
| 11 | GLM-5.3-Flash | max | 0.6376 | 0.7771 | 82.0% | 0.6555 | 0.6263 | 0.6178 | 0.895 | 0.634 | 0.867 | 0.863 | 0.754 | 0.800 |
| 12 | Grok-4.7 | max | 0.6076 | 0.7740 | 78.5% | 0.6603 | 0.5721 | 0.5525 | 0.899 | 0.622 | 0.869 | 0.876 | 0.740 | 0.798 |
| 13 | Kimi-K3 | default | 0.5980 | 0.7598 | 78.7% | 0.6144 | 0.6018 | 0.5616 | **0.899** | 0.608 | 0.849 | 0.870 | 0.740 | 0.776 |
| 14 | GLM-5.3 | max | 0.5893 | 0.7452 | 79.1% | 0.6211 | 0.5801 | 0.5401 | 0.889 | 0.580 | 0.831 | 0.861 | 0.717 | 0.792 |
| 15 | Gemini-3.8-Flash | max | 0.5583 | 0.7284 | 76.6% | 0.5932 | 0.5562 | 0.4941 | 0.872 | 0.574 | 0.820 | 0.853 | 0.697 | 0.752 |

</details>

<p align="center">
  Explore interactive 360° 3D models, animations, and side-by-side failure inspections on the <a href="https://ernie-research.github.io/MoMoBench/"><b>Project Page</b></a> or <a href="https://ernie.baidu.com/momobench/"><b>CN Mirror</b></a>.
</p>

---

## Human Calibration

We calibrated the multi-layer verifier against **5,292 blind human annotator votes** over **756 anonymous pairs** covering **189 deliveries**, where seven human annotators inspected each submission's animation video alongside an interactive 360° GLB model. Automated scoring reaches **81.8%** pairwise agreement and **0.911 ROC-AUC** against human consensus, with **Pearson $r = 0.961$** against annotator Bradley-Terry scores.

<p align="center">
  <img src="assets/human_alignment.png" alt="Human Annotator Calibration Study" width="100%" />
</p>

---

## Quick Start

### 1. Download the Benchmark Dataset

Pull all 303 production briefs, 14,064 task-specific rubrics, and 3 / 2 / 1 importance weights from [`ernie-research/MoMoBench`](https://huggingface.co/datasets/ernie-research/MoMoBench):

```bash
pip install huggingface_hub
python scripts/download_dataset.py --out ./data/momobench_tasks
```

### 2. Format Task Prompts & Generate Submissions

Use `scripts/format_prompt.py` to generate the exact standardized prompt with the Deliverables, Animation, and Blender 5.0.1 tool contract for any task:

```bash
python scripts/format_prompt.py --dataset-dir ./data/momobench_tasks --task q00081
```

Save each task's outputs under `submissions/my_model/<task_id>/` containing at least *final.blend* and the rendered `.mp4` showcase video.

### 3. Pull or Build the Verifier Container

The official verifier image comes preinstalled with **Blender 5.0.1**, CPU PyTorch, **SigLIP-2**, and **DINOv2** for zero-setup offline reproducibility:

```bash
# Recommended: pull the prebuilt image from GitHub Container Registry
docker pull ghcr.io/ernie-research/momobench-verifier:latest

# Or build locally from docker/Dockerfile
docker build -f docker/Dockerfile -t ghcr.io/ernie-research/momobench-verifier:latest .
```

### 4. Configure a Visual Judge Endpoint

MoMoBench uses an Anthropic Messages API compatible `/v1/messages` endpoint for 5-vote visual judging:

```bash
export MOMOBENCH_JUDGE_BASE_URL="https://your-messages-api-endpoint"
export MOMOBENCH_JUDGE_API_KEY="your-api-key"
export MOMOBENCH_JUDGE_MODEL="deepseek-v4.1-flash-1017"
export MOMOBENCH_VOTES=5
```

### 5. Evaluate Submissions & Summarize Scores

Each task submission directory should contain the native *final.blend* project file and accompanying `.mp4` showcase video:

```bash
# Single task inside the verifier container
docker run --rm \
  -e MOMOBENCH_JUDGE_BASE_URL \
  -e MOMOBENCH_JUDGE_API_KEY \
  -e MOMOBENCH_JUDGE_MODEL \
  -e MOMOBENCH_VOTES \
  -v "$(pwd)/data/momobench_tasks/tasks/q00081:/tests/dataset:ro" \
  -v "$(pwd)/submissions/my_agent/q00081:/workspace/exports:ro" \
  -v "$(pwd)/outputs/my_agent/q00081:/logs/verifier" \
  ghcr.io/ernie-research/momobench-verifier:latest

# Batch evaluation across all 303 tasks
python scripts/run_eval.py \
  --dataset-dir ./data/momobench_tasks \
  --submissions-dir ./submissions/my_agent \
  --output-dir ./outputs/my_agent \
  --docker-image ghcr.io/ernie-research/momobench-verifier:latest \
  --workers 4

# Aggregate results into summary JSON
python scripts/summarize_results.py \
  --outputs-dir ./outputs/my_agent \
  --dataset-dir ./data/momobench_tasks
```

---

## Repository Layout

```text
MoMoBench/
├── momobench/
│   ├── verify.py                  # Single-task verification entrypoint
│   └── eval_env/                  # Dual-copy rendering, 15 probes, 5-vote VLM judge, score engine
├── docker/
│   ├── Dockerfile                 # Reproducible Blender 5.0.1 + SigLIP-2 + DINOv2 verifier image
│   ├── install_blender.sh         # SHA-256 verified Blender 5.0.1 installer
│   ├── fetch_models.py            # Offline-cache fetcher for SigLIP-2 and DINOv2
│   └── requirements-verifier.txt
├── scripts/
│   ├── download_dataset.py        # Download 303 tasks & rubrics from Hugging Face
│   ├── format_prompt.py           # Render standardized agent prompt for any task ID
│   ├── run_eval.py                # Single-task or batch evaluation runner
│   └── summarize_results.py       # Aggregate scored outputs into leaderboard stats
├── docs/                          # Static Project Page hosted on GitHub Pages
├── paper/
│   └── MoMoBench.pdf              # Full technical paper PDF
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
