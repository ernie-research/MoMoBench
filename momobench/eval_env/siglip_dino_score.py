#!/usr/bin/env python3
"""L2 视觉打分：无 GT profile。
- 文本→渲染相似度：SigLIP-2 text/image 余弦（prompt vs 4 视角，取均值与最优）
- 多视角自一致性：DINOv2 图像特征两两余弦，报均值与方差（方差高=某角度崩坏）
用法：venv/bin/python siglip_dino_score.py <case_dir> [<case_dir> ...]
每个 case 读取 eval_render/view_*.png 与 trajectory 里的 prompt，写 l2_score.json。
"""
import os, sys, json, glob, re
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")
import numpy as np
import torch
from PIL import Image

SIGLIP_ID = "google/siglip2-base-patch16-224"
DINO_ID   = os.environ.get("DINO_ID", "facebook/dinov2-small")
torch.set_num_threads(min(16, os.cpu_count() or 8))

_models = {}
def load_models():
    if _models:
        return _models
    from transformers import AutoModel, AutoProcessor
    sig = AutoModel.from_pretrained(SIGLIP_ID).eval()
    sig_p = AutoProcessor.from_pretrained(SIGLIP_ID)
    din = AutoModel.from_pretrained(DINO_ID).eval()
    din_p = AutoProcessor.from_pretrained(DINO_ID)
    _models.update(sig=sig, sig_p=sig_p, din=din, din_p=din_p)
    return _models

INSTRUCTIONS = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "instructions.json")
_instr = None

def _load_instructions():
    """instructions.json = {qid: 干净题面}，是 SigLIP 文本的**唯一权威来源**。"""
    global _instr
    if _instr is None:
        try:
            _instr = json.load(open(INSTRUCTIONS))
        except Exception:
            _instr = {}
    return _instr

def _from_trajectory(case_dir):
    tr = json.load(open(os.path.join(case_dir, "trajectory_release.json")))
    ma = tr["main_agent"]
    msgs = ma[0]["messages"] if isinstance(ma, list) else ma["messages"]
    for m in msgs:
        if m.get("role") != "user":
            continue
        c = m.get("content")
        if isinstance(c, list):
            c = " ".join(x.get("text", "") if isinstance(x, dict) else str(x) for x in c)
        c = re.sub(r"<system-reminder>.*?</system-reminder>", "", c, flags=re.S)
        # 剥掉 /goal slash-command 外壳：sampled_cases 的原始轨迹里第一条 user message 被
        # 包成 <command-name>/goal</command-name><command-message>..</command-message>
        # <command-args>真题面</command-args>，而 model_runs 的轨迹是裸题面。SigLIP 文本端
        # 只有 64 token，这层 ~115 字符的壳会吃掉一大截有效描述，使同一道题在两套目录下
        # 的 text embedding 完全不可比(__G__ 四题 deepseek 的 siglip 被腰斩)。
        mm = re.search(r"<command-args>(.*?)(?:</command-args>|\Z)", c, flags=re.S)
        if mm:
            c = mm.group(1)
        c = re.sub(r"</?command-[a-z]+>", " ", c)
        c = c.strip()
        if len(c) > 20:
            return c
    return ""

def extract_prompt(case_dir):
    """优先用 instructions.json 按 qid 取题面，保证 4 个模型 + sampled_cases 共用同一文本；
       取不到再回退到轨迹(并剥掉 slash-command 外壳)。"""
    qid = re.match(r"(q\d+)", os.path.basename(case_dir.rstrip("/")))
    if qid:
        p = _load_instructions().get(qid.group(1))
        if isinstance(p, str) and len(p) > 20:
            return p
    try:
        return _from_trajectory(case_dir)
    except Exception:
        return ""

MAX_TOK = 64        # SigLIP-2 text encoder length


def split_query(text, tok):
    """Split the query into sentences; a sentence longer than MAX_TOK tokens is cut at clause
    boundaries (, ; :) and, failing that, into equal word windows. Fragments under 4 words
    are merged into the previous chunk."""
    def ntok(s):
        return len(tok(s, add_special_tokens=True)["input_ids"])

    def fit(s):
        if ntok(s) <= MAX_TOK:
            return [s]
        parts = [p.strip() for p in re.split(r"(?<=[,;:])\s+", s) if p.strip()]
        if len(parts) > 1:
            out, cur = [], ""
            for p in parts:
                cand = (cur + " " + p).strip()
                if cur and ntok(cand) > MAX_TOK:
                    out.append(cur); cur = p
                else:
                    cur = cand
            out.append(cur)
            if all(ntok(o) <= MAX_TOK for o in out):
                return out
            return [x for o in out for x in fit_words(o)]
        return fit_words(s)

    def fit_words(s):
        if ntok(s) <= MAX_TOK:
            return [s]
        w = s.split()
        n = 2
        while True:
            size = -(-len(w) // n)
            out = [" ".join(w[i:i + size]) for i in range(0, len(w), size)]
            if all(ntok(o) <= MAX_TOK for o in out) or size <= 1:
                return out
            n += 1

    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]
    chunks = []
    for s in sents:
        for c in fit(s):
            if chunks and len(c.split()) < 4 and ntok(chunks[-1] + " " + c) <= MAX_TOK:
                chunks[-1] += " " + c
            else:
                chunks.append(c)
    return chunks or [text[:400]]


def cos(a, b):
    a = a / a.norm(dim=-1, keepdim=True)
    b = b / b.norm(dim=-1, keepdim=True)
    return (a @ b.T)

@torch.no_grad()
def score_case(case_dir):
    views = sorted(glob.glob(os.path.join(case_dir, "eval_render", "view_*.png")))
    if not views:
        return dict(error="no_renders")
    prompt = extract_prompt(case_dir)
    imgs = [Image.open(v).convert("RGB") for v in views]
    M = load_models()

    # --- SigLIP-2 text-image ---
    sig, sig_p = M["sig"], M["sig_p"]
    img_in = sig_p(images=imgs, return_tensors="pt")
    img_emb = sig.get_image_features(**img_in).pooler_output
    # Legacy whole-prompt score (first 64 tokens only), kept for comparison.
    txt_in = sig_p(text=[prompt[:400]], return_tensors="pt",
                   padding="max_length", truncation=True, max_length=64)
    txt_emb = sig.get_text_features(**txt_in).pooler_output
    ti = cos(txt_emb, img_emb).squeeze(0)          # [4]
    ti_mean = float(ti.mean()); ti_max = float(ti.max())
    # Query coverage: the whole query, split into chunks that fit the 64-token text encoder.
    # Each chunk takes its best view (a part may be visible from one side only); the score
    # is the mean over chunks, so every sentence of the query counts equally.
    chunks = split_query(prompt, sig_p.tokenizer)
    ch_in = sig_p(text=chunks, return_tensors="pt", padding="max_length", truncation=True,
                  max_length=MAX_TOK)
    ch = cos(sig.get_text_features(**ch_in).pooler_output, img_emb)   # [n_chunks, n_views]
    ch_best = ch.max(dim=1).values

    # --- DINOv2 多视角自一致性 ---
    din, din_p = M["din"], M["din_p"]
    d_in = din_p(images=imgs, return_tensors="pt")
    d_out = din(**d_in).last_hidden_state[:, 0]     # CLS, [4, D]
    C = cos(d_out, d_out)                            # [4,4]
    iu = torch.triu_indices(len(imgs), len(imgs), offset=1)
    pair = C[iu[0], iu[1]]
    selfcon_mean = float(pair.mean()); selfcon_var = float(pair.var())

    return dict(
        n_views=len(views), prompt_len=len(prompt),
        siglip_text_image_mean=round(ti_mean, 4),
        siglip_text_image_max=round(ti_max, 4),
        siglip_per_view=[round(float(x), 4) for x in ti],
        siglip_query_cover=round(float(ch_best.mean()), 4),
        siglip_n_chunks=len(chunks),
        siglip_per_chunk=[round(float(x), 4) for x in ch_best],
        dino_selfcon_mean=round(selfcon_mean, 4),
        dino_selfcon_var=round(selfcon_var, 5),
    )

def main():
    for case_dir in sys.argv[1:]:
        case_dir = case_dir.rstrip("/")
        try:
            r = score_case(case_dir)
        except Exception as e:
            r = dict(error=str(e))
        json.dump(r, open(os.path.join(case_dir, "l2_score.json"), "w"),
                  ensure_ascii=False, indent=1)
        print(os.path.basename(case_dir), "->", r)

if __name__ == "__main__":
    main()
