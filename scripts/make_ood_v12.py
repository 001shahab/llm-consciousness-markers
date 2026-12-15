"""Build the v1.2 out-of-domain chunks (PROTOCOL_v1.2_DRAFT 4.7, CALIBRATION_PILOT_v1.2 section 10). DRAFT, NOT FROZEN.

  * Confirmatory OOD (H19): Project Gutenberg #289, The Wind in the Willows (Kenneth Grahame). First 100 chunks.
  * Calibration OOD (C-OOD): Project Gutenberg #308, Three Men in a Boat (Jerome K. Jerome). All chunks.
Procedure (plan section 10): download the plain text, strip the Gutenberg header/footer at the "*** START OF" / "*** END OF"
markers, split paragraphs at blank lines, join hard-wrapped lines, keep paragraphs of >= 200 characters that pass the BLOCK
filter of src/lcm/data.py, tokenise with the Gemma-4-E4B tokenizer from the local cache (offline, CPU; no model is loaded),
and chunk exactly as data.chunks() does (BOS + 127 tokens, non-overlapping within a paragraph, no cross-paragraph chunks).
Prints counts and hashes only. Never prints chunk content. Refuses to overwrite existing outputs. Does not read .env.
"""
from __future__ import annotations
import hashlib, json, os, re, sys, urllib.request
from pathlib import Path
import numpy as np
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lcm.data import BLOCK

OUT = ROOT / "data" / "ood_v12"
BOOKS = {"289": ("confirmatory", 100), "308": ("calibration", None)}
T = 128
MODEL = "google/gemma-4-E4B"


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def body(txt: str) -> str:
    s = re.search(r"\*\*\* ?START OF (THE|THIS) PROJECT GUTENBERG EBOOK[^\n]*\n", txt)
    e = re.search(r"\*\*\* ?END OF (THE|THIS) PROJECT GUTENBERG EBOOK", txt)
    if not s or not e:
        raise RuntimeError("Gutenberg markers not found")
    return txt[s.end():e.start()]


def paragraphs(txt: str):
    stats = {"paragraphs": 0, "ge200": 0, "pass_filter": 0}
    keep = []
    for p in re.split(r"\n\s*\n", txt.replace("\r\n", "\n")):
        p = " ".join(l.strip() for l in p.splitlines() if l.strip())
        if not p:
            continue
        stats["paragraphs"] += 1
        if len(p) < 200 or p.startswith("="):
            continue
        stats["ge200"] += 1
        if BLOCK.search(p):
            continue
        stats["pass_filter"] += 1
        keep.append(p)
    return keep, stats


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "raw").mkdir(exist_ok=True)
    report = {"status": "DRAFT, NOT FROZEN. Confirmatory OOD chunks (#289) must not be read or run by any system before freeze.",
              "generated_by": "scripts/make_ood_v12.py", "generator_sha256": sha_bytes(Path(__file__).read_bytes()),
              "tokenizer": MODEL, "chunk_len": T, "filter": "src/lcm/data.py BLOCK, paragraph level, >= 200 characters",
              "books": {}}
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    report["tokenizer_vocab_size"] = len(tok)
    for num, (split, n_take) in BOOKS.items():
        raw_p = OUT / "raw" / f"pg{num}.txt"
        npy_p = OUT / f"ood_{split}_pg{num}.npy"
        if npy_p.exists():
            sys.exit(f"refusing to overwrite {npy_p}")
        if not raw_p.exists():
            url = f"https://www.gutenberg.org/cache/epub/{num}/pg{num}.txt"
            req = urllib.request.Request(url, headers={"User-Agent": "lcm-research/1.0"})
            raw_p.write_bytes(urllib.request.urlopen(req, timeout=60).read())
        raw = raw_p.read_bytes()
        paras, stats = paragraphs(body(raw.decode("utf-8-sig")))
        bos = tok.bos_token_id
        out, n_tok = [], 0
        for para in paras:
            ids = tok(para, add_special_tokens=False).input_ids
            n_tok += len(ids)
            for i in range(0, len(ids) - (T - 1) + 1, T - 1):
                out.append([bos] + ids[i:i + T - 1])
        n_avail = len(out)
        if n_take is not None:
            if n_avail < n_take:
                raise RuntimeError(f"pg{num}: only {n_avail} chunks, {n_take} needed")
            out = out[:n_take]
        arr = np.array(out, dtype=np.int64)
        np.save(npy_p, arr)
        report["books"][f"pg{num}"] = {
            "split": split, "source_url": f"https://www.gutenberg.org/cache/epub/{num}/pg{num}.txt",
            "raw_file": str(raw_p.relative_to(ROOT)), "raw_sha256": sha_bytes(raw), "raw_bytes": len(raw),
            **stats, "filter_pass_rate_of_ge200": round(stats["pass_filter"] / max(stats["ge200"], 1), 4),
            "tokens_in_kept_paragraphs": n_tok, "chunks_available": n_avail, "chunks_saved": int(arr.shape[0]),
            "npy_file": str(npy_p.relative_to(ROOT)), "npy_sha256": sha_bytes(npy_p.read_bytes()),
            "array_sha256": sha_bytes(np.ascontiguousarray(arr).tobytes()), "shape": list(arr.shape)}
    rp = OUT / "OOD_HASHES_v1.2.json"
    if rp.exists():
        sys.exit("refusing to overwrite OOD_HASHES_v1.2.json")
    rp.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
