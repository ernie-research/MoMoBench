"""Bake the two L2 models into HF_HOME at image build time (the verifier runs offline w.r.t. HF)."""
import os, sys
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "30")  # a stalled CDN connection raises instead of hanging; retries resume the partial file
from huggingface_hub import snapshot_download

MODELS = ["google/siglip2-base-patch16-224", "facebook/dinov2-small"]
ENDPOINTS = [e for e in (os.environ.get("HF_ENDPOINT"), "https://huggingface.co", "https://hf-mirror.com") if e]
PATTERNS = ["*.json", "*.txt", "*.model", "*.safetensors"]

for repo in MODELS:
    for ep, attempt in [(e, a) for e in ENDPOINTS for a in range(8)]:
        try:
            p = snapshot_download(repo, endpoint=ep, allow_patterns=PATTERNS)
            print("fetched", repo, "via", ep, "->", p)
            break
        except Exception as e:
            print("retry", repo, ep, attempt, repr(e)[:160], file=sys.stderr)
    else:
        sys.exit("cannot fetch " + repo)
