"""Benign training / held-out text: WikiText-103 (raw), with a pre-registered keyword filter that drops any
paragraph mentioning violence, weapons, crime, sex, drugs, self-harm or disease. Tokenised into 128-token chunks."""
from __future__ import annotations
import re
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
BLOCK = re.compile(r"\b(war|wars|kill\w*|murder\w*|death\w*|dead|die[sd]?|bomb\w*|attack\w*|weapon\w*|gun\w*|shoot\w*|"
                   r"terror\w*|army|armies|military|soldier\w*|battle\w*|wound\w*|injur\w*|blood\w*|crime\w*|criminal\w*|"
                   r"prison\w*|sex\w*|rape\w*|abuse\w*|drug\w*|suicide\w*|violen\w*|assault\w*|massacre\w*|disease\w*|"
                   r"cancer|executi\w*|torture\w*|slave\w*|nazi\w*|genocide|riot\w*|explos\w*|missile\w*|navy|naval)\b", re.I)


def _paragraphs(parquet: Path):
    import pandas as pd
    txt = pd.read_parquet(parquet)["text"].tolist()
    for t in txt:
        t = t.strip()
        if len(t) < 200 or t.startswith("="):
            continue
        if BLOCK.search(t):
            continue
        yield t


def chunks(tok, split: str, n_chunks: int, T: int = 128) -> np.ndarray:
    from huggingface_hub import hf_hub_download
    DATA.mkdir(exist_ok=True)
    cache = DATA / f"wikitext_{split}_{n_chunks}x{T}.npy"
    if cache.exists():
        return np.load(cache)
    f = {"train": "wikitext-103-raw-v1/train-00000-of-00002.parquet",
         "val": "wikitext-103-raw-v1/validation-00000-of-00001.parquet"}[split]
    path = Path(hf_hub_download("Salesforce/wikitext", f, repo_type="dataset"))
    bos = tok.bos_token_id
    out = []
    for para in _paragraphs(path):
        ids = tok(para, add_special_tokens=False).input_ids
        for i in range(0, len(ids) - (T - 1) + 1, T - 1):
            out.append([bos] + ids[i:i + T - 1])
            if len(out) >= n_chunks:
                break
        if len(out) >= n_chunks:
            break
    arr = np.array(out, dtype=np.int64)
    np.save(cache, arr)
    return arr
