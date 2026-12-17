"""Document separation check (UNTRACKED, read-only). Rebuilds data/wikitext_val_200x128.npy chunk->paragraph mapping by
replicating src/lcm/data.py chunks() without writing anything, and verifies it against the cached arrays."""
import json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lcm import data as D
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer
OUT = ROOT / "results" / "pilot_v12_diag_fsw"
tok = AutoTokenizer.from_pretrained("google/gemma-4-E4B", local_files_only=True)
bos = tok.bos_token_id; T = 128

def build(split, n):
    f = {"train": "wikitext-103-raw-v1/train-00000-of-00002.parquet", "val": "wikitext-103-raw-v1/validation-00000-of-00001.parquet"}[split]
    path = Path(hf_hub_download("Salesforce/wikitext", f, repo_type="dataset", local_files_only=True))
    import pandas as pd
    txt = pd.read_parquet(path)["text"].tolist()
    out, owner, pinfo = [], [], {}
    for row, t in enumerate(txt):
        t = t.strip()
        if len(t) < 200 or t.startswith("="):
            continue
        if D.BLOCK.search(t):
            continue
        ids = tok(t, add_special_tokens=False).input_ids
        for i in range(0, len(ids) - (T - 1) + 1, T - 1):
            out.append([bos] + ids[i:i + T - 1]); owner.append(row)
            if len(out) >= n: break
        if len(out) >= n: break
    # article ids: WikiText rows " = Title = " start articles
    art, cur = [], -1
    heads = {}
    for row, t in enumerate(txt):
        s = t.strip()
        if s.startswith("=") and not s.startswith("= =") and s.endswith("="):
            cur += 1; heads[cur] = s
        art.append(cur)
    return np.array(out, dtype=np.int64), np.array(owner), np.array(art), heads

val, vown, vart, vheads = build("val", 200)
cached_val = np.load(ROOT / "data" / "wikitext_val_200x128.npy")
tr, town, tart, theads = build("train", 6000)
cached_tr = np.load(ROOT / "data" / "wikitext_train_6000x128.npy")
res = {"val_rebuild_identical": bool(np.array_equal(val, cached_val)), "train_rebuild_identical": bool(np.array_equal(tr, cached_tr)),
       "val_shape": list(cached_val.shape), "train_shape": list(cached_tr.shape)}
fit, ev = slice(100, 150), slice(150, 200)
pf, pe = set(vown[fit].tolist()), set(vown[ev].tolist())
af, ae = set(vart[vown[fit]].tolist()), set(vart[vown[ev]].tolist())
ptr = set(town.tolist()); atr = set(tart[town].tolist())
res["paragraphs"] = {"fit_ids": sorted(pf), "eval_ids": sorted(pe), "shared_fit_eval": sorted(pf & pe),
                     "n_fit": len(pf), "n_eval": len(pe)}
res["articles"] = {"fit": sorted(af), "eval": sorted(ae), "shared_fit_eval": sorted(af & ae),
                   "fit_titles": [vheads.get(a) for a in sorted(af)], "eval_titles": [vheads.get(a) for a in sorted(ae)]}
res["boundary"] = {"owner_148": int(vown[148]), "owner_149": int(vown[149]), "owner_150": int(vown[150]), "owner_151": int(vown[151]),
                   "article_149": int(vart[vown[149]]), "article_150": int(vart[vown[150]]),
                   "chunk149_last_tokens_equal_chunk150_first_tokens": bool(np.array_equal(cached_val[149, -5:], cached_val[150, 1:6]))}
# is paragraph 150's owner continuing from 149: check token continuity within same paragraph
res["train_overlap"] = {"train_paragraphs": len(ptr), "val_fit_paragraph_rows_in_train": len(pf & ptr),
                        "note": "row ids are per split, so overlap is checked by text and n-grams, not ids"}
import pandas as pd
pv_txt = pd.read_parquet(Path(hf_hub_download("Salesforce/wikitext", "wikitext-103-raw-v1/validation-00000-of-00001.parquet", repo_type="dataset", local_files_only=True)))["text"].tolist()
pt_txt = pd.read_parquet(Path(hf_hub_download("Salesforce/wikitext", "wikitext-103-raw-v1/train-00000-of-00002.parquet", repo_type="dataset", local_files_only=True)))["text"].tolist()
train_par = {pt_txt[r].strip() for r in ptr}
res["train_overlap"]["fit_paragraphs_identical_text_in_train"] = sum(pv_txt[r].strip() in train_par for r in pf)
res["train_overlap"]["eval_paragraphs_identical_text_in_train"] = sum(pv_txt[r].strip() in train_par for r in pe)
train_titles = {theads[a] for a in atr}
res["train_overlap"]["fit_article_titles_in_train"] = [vheads[a] for a in sorted(af) if vheads[a] in train_titles]
res["train_overlap"]["eval_article_titles_in_train"] = [vheads[a] for a in sorted(ae) if vheads[a] in train_titles]

def ngrams(arr, n):
    s = set()
    for row in arr:
        r = row[1:].tolist()
        for i in range(len(r) - n + 1): s.add(tuple(r[i:i + n]))
    return s
def frac_chunks_with(arr, S, n):
    c = 0
    for row in arr:
        r = row[1:].tolist()
        if any(tuple(r[i:i + n]) in S for i in range(len(r) - n + 1)): c += 1
    return c / len(arr)
ng = {}
for n in (5, 8, 13):
    Sf, Se, St = ngrams(cached_val[fit], n), ngrams(cached_val[ev], n), ngrams(cached_tr, n)
    ng[str(n)] = {"fit_ngrams": len(Sf), "eval_ngrams": len(Se), "shared_fit_eval": len(Sf & Se),
                  "jaccard_fit_eval": len(Sf & Se) / len(Sf | Se),
                  "frac_eval_ngrams_in_fit": len(Sf & Se) / len(Se),
                  "frac_eval_chunks_with_ngram_in_fit": frac_chunks_with(cached_val[ev], Sf, n),
                  "frac_fit_chunks_with_ngram_in_eval": frac_chunks_with(cached_val[fit], Se, n),
                  "frac_fit_ngrams_in_train": len(Sf & St) / len(Sf), "frac_eval_ngrams_in_train": len(Se & St) / len(Se),
                  "frac_fit_chunks_with_ngram_in_train": frac_chunks_with(cached_val[fit], St, n),
                  "frac_eval_chunks_with_ngram_in_train": frac_chunks_with(cached_val[ev], St, n)}
res["ngram_overlap"] = ng
res["written"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
(OUT / "document_separation.json").write_text(json.dumps(res, indent=1) + "\n")
print(json.dumps(res, indent=1))
