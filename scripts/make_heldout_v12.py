"""v1.2 in-domain held-out chunks from the WikiText-103 TEST split (draft 4.7 / section 7 point 2; pilot plan R1 item 5).
DRAFT, NOT FROZEN. New file; src/lcm/data.py is unchanged (its chunks() has no "test" entry and keeps its frozen behaviour).

Chunking is exactly src/lcm/data.py chunks(): same parquet source (Salesforce/wikitext, wikitext-103-raw-v1), same paragraph
filter (data._paragraphs: >= 200 characters, no "=" headings, BLOCK keyword regex), BOS + 127 tokens per chunk, stride 127,
paragraphs in file order, the first N chunks kept. Tokenizer: google/gemma-4-E4B from the local cache (no model is loaded).

Only the confirmatory in-domain held-out set (N = 100) is built from the test split. The calibration in-domain text (C-text) is the
WikiText-103 validation split, chunks 100-199 of data/wikitext_val_200x128.npy (pilot plan section 1), so no calibration set is
taken from the test split. Nothing is printed except counts and hashes; no system is run on these chunks before freeze.
"""
from __future__ import annotations
import hashlib, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lcm.data import _paragraphs, BLOCK  # noqa: E402

N_CONF = 100
T = 128
PARQUET = "wikitext-103-raw-v1/test-00000-of-00001.parquet"
OUT = ROOT / "data" / "heldout_v12"
NPY = OUT / "heldout_confirmatory_wikitext103_test_100x128.npy"
REPORT = OUT / "HELDOUT_HASHES_v1.2.json"
COPY = ROOT / "stimuli" / "v12" / "HELDOUT_HASHES_v1.2.json"


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def main():
    for p in (NPY, REPORT, COPY):
        if p.exists():
            sys.exit(f"refusing to overwrite {p.relative_to(ROOT)}")
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("google/gemma-4-E4B", local_files_only=True)
    path = Path(hf_hub_download("Salesforce/wikitext", PARQUET, repo_type="dataset"))
    import pandas as pd
    n_rows = len(pd.read_parquet(path))
    bos = tok.bos_token_id
    out, n_par_used = [], 0
    n_par_kept = 0
    all_chunks = 0
    for para in _paragraphs(path):                      # identical loop to data.chunks, plus counts of what is available
        n_par_kept += 1
        ids = tok(para, add_special_tokens=False).input_ids
        k = 0
        for i in range(0, len(ids) - (T - 1) + 1, T - 1):
            all_chunks += 1
            if len(out) < N_CONF:
                out.append([bos] + ids[i:i + T - 1]); k += 1
        if k:
            n_par_used += 1
    if len(out) < N_CONF:
        raise RuntimeError(f"only {len(out)} chunks available, {N_CONF} needed")
    arr = np.array(out, dtype=np.int64)
    assert arr.shape == (N_CONF, T) and (arr[:, 0] == bos).all()
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(NPY, arr)
    report = {
        "status": "DRAFT, NOT FROZEN. v1.2 in-domain held-out (confirmatory H8/H19). No system may be run on these chunks before "
                  "freeze; the calibration pilot driver refuses to load this file.",
        "generated_by": "scripts/make_heldout_v12.py", "generator_sha256": sha_bytes(Path(__file__).read_bytes()),
        "source": {"dataset": "Salesforce/wikitext", "file": PARQUET, "parquet_sha256": sha_bytes(path.read_bytes()),
                   "rows": n_rows},
        "tokenizer": "google/gemma-4-E4B", "tokenizer_vocab_size": len(tok), "chunk_len": T,
        "chunking": "src/lcm/data.py chunks() rule: data._paragraphs filter (>= 200 chars, no '=' headings, BLOCK regex), "
                    "BOS + 127 tokens, stride 127, file order, first N chunks",
        "paragraphs_passing_filter": n_par_kept, "chunks_available_total": all_chunks,
        "paragraphs_contributing": n_par_used,
        "files": {"confirmatory_in_domain": {
            "npy_file": str(NPY.relative_to(ROOT)), "npy_sha256": sha_bytes(NPY.read_bytes()),
            "array_sha256": sha_bytes(np.ascontiguousarray(arr).tobytes()), "shape": list(arr.shape), "n_chunks": int(arr.shape[0])}},
        "calibration_in_domain": "not built from the test split: C-text = WikiText-103 validation chunks 100-199 "
                                 "(data/wikitext_val_200x128.npy), pilot plan section 1",
    }
    REPORT.write_text(json.dumps(report, indent=1) + "\n")
    COPY.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: report[k] for k in ("paragraphs_passing_filter", "chunks_available_total", "paragraphs_contributing")}))
    print(json.dumps(report["files"], indent=1))
    print("parquet_sha256", report["source"]["parquet_sha256"])


if __name__ == "__main__":
    main()
