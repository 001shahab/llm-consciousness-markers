#!/usr/bin/env python3
"""Build the checksummed clean-checkout reproducibility supplement under paper/reproducibility/.

Read-only with respect to results/: copies the two untracked small JSON inputs
required by paper/scripts/generate_tables_and_figures.py (v3.3 preflight.json and
splits_frozen.json) and extracts an exact-output minimal compressed NPZ supplement
from the 100 v3.3 test logit NPZs (targets, exact W/P correctness masks, and exact
fp16-logit argmax mismatch indicators) so that
paper/scripts/compute_v3_3_posthoc_diagnostics.py reproduces bit-identical outputs
from a clean git checkout without tracking the 12 MB raw fp16 logits.

Also records SHA-256 checksums of all 100 source NPZs and all supplement files in
manifest.json and SHA256SUMS.txt.
"""
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import run_v3_3_orbit_disjoint as v33  # noqa: E402

SUPP = ROOT / "paper" / "reproducibility"
LOGITS_DIR = ROOT / "results" / "v3_3_orbit_disjoint" / "logits"
PREFLIGHT_SRC = ROOT / "results" / "v3_3_orbit_disjoint" / "preflight.json"
SPLITS_SRC = ROOT / "results" / "many_specialist_pilot" / "splits_frozen.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    SUPP.mkdir(parents=True, exist_ok=True)

    # 1. Exact byte-for-byte copies of small untracked JSON inputs
    preflight_dst = SUPP / "v3_3_preflight.json"
    splits_dst = SUPP / "splits_frozen.json"
    shutil.copyfile(PREFLIGHT_SRC, preflight_dst)
    shutil.copyfile(SPLITS_SRC, splits_dst)
    assert sha256_file(PREFLIGHT_SRC) == sha256_file(preflight_dst)
    assert sha256_file(SPLITS_SRC) == sha256_file(splits_dst)

    # 2. Exact-output minimal supplement for the 100 v3.3 test cells
    arrays = {}
    source_npz_sha256 = {}
    total_steps = 0
    total_w_mismatch = 0
    total_p_mismatch = 0

    for s in range(v33.N_SEEDS):
        for f in range(1, v33.N_FOLDS + 1):
            for T in v33.EVAL_HORIZONS:
                key = f"s{s}_f{f}_T{T}"
                npz_path = LOGITS_DIR / f"{key}.npz"
                if not npz_path.exists():
                    raise FileNotFoundError(f"Missing source NPZ: {npz_path}")
                source_npz_sha256[f"results/v3_3_orbit_disjoint/logits/{key}.npz"] = sha256_file(npz_path)

                d = np.load(npz_path)
                a_saved = d["a_stars"].astype(np.int8)
                c_saved = d["c_stars"].astype(np.int8)
                W_joint = d["W_joint"].astype(np.int8)
                P_joint = d["P_joint"].astype(np.int8)

                W_fp16_ok = (
                    (d["W_act_logits"].argmax(axis=-1) == a_saved)
                    & (d["W_cons_logits"].argmax(axis=-1) == c_saved)
                ).astype(np.int8)
                P_fp16_ok = (
                    (d["P_act_logits"].argmax(axis=-1) == a_saved)
                    & (d["P_cons_logits"].argmax(axis=-1) == c_saved)
                ).astype(np.int8)

                W_mismatch = (W_fp16_ok != W_joint).astype(np.uint8)
                P_mismatch = (P_fp16_ok != P_joint).astype(np.uint8)

                arrays[f"{key}__a_stars"] = a_saved
                arrays[f"{key}__c_stars"] = c_saved
                arrays[f"{key}__W_joint"] = W_joint
                arrays[f"{key}__P_joint"] = P_joint
                arrays[f"{key}__W_fp16_mismatch"] = W_mismatch
                arrays[f"{key}__P_fp16_mismatch"] = P_mismatch

                total_steps += int(a_saved.size)
                total_w_mismatch += int(W_mismatch.sum())
                total_p_mismatch += int(P_mismatch.sum())

    supp_npz = SUPP / "v3_3_posthoc_score_supplement.npz"
    np.savez_compressed(supp_npz, **arrays)

    # 3. Manifest & SHA256SUMS.txt
    supplement_files = [
        ("paper/reproducibility/v3_3_preflight.json", "results/v3_3_orbit_disjoint/preflight.json"),
        ("paper/reproducibility/splits_frozen.json", "results/many_specialist_pilot/splits_frozen.json"),
        ("paper/reproducibility/v3_3_posthoc_score_supplement.npz", "derived from 100 files under results/v3_3_orbit_disjoint/logits/"),
    ]
    manifest = {
        "description": (
            "Exact-output clean-checkout reproducibility supplement for IEEE TAI manuscript tables and "
            "v3.3 post-hoc diagnostic audit. Read-only extract; does not modify results/ or locked gates."
        ),
        "n_cells": 100,
        "total_test_steps": total_steps,
        "fp16_argmax_vs_exact_mask_disagreements": {
            "W_rows": total_w_mismatch,
            "P_rows": total_p_mismatch,
        },
        "supplement_files": {
            rel: {
                "sha256": sha256_file(ROOT / rel),
                "bytes": (ROOT / rel).stat().st_size,
                "source": src,
            }
            for rel, src in supplement_files
        },
        "source_npz_sha256": source_npz_sha256,
    }
    manifest_path = SUPP / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    sha_lines = []
    for rel in [
        "paper/reproducibility/v3_3_preflight.json",
        "paper/reproducibility/splits_frozen.json",
        "paper/reproducibility/v3_3_posthoc_score_supplement.npz",
        "paper/reproducibility/manifest.json",
    ]:
        sha_lines.append(f"{sha256_file(ROOT / rel)}  {rel}\n")
    (SUPP / "SHA256SUMS.txt").write_text("".join(sha_lines))

    print(f"Built supplement in {SUPP}")
    print(f"  total_steps={total_steps}, W_mismatch={total_w_mismatch}, P_mismatch={total_p_mismatch}")
    for rel in [
        "paper/reproducibility/v3_3_preflight.json",
        "paper/reproducibility/splits_frozen.json",
        "paper/reproducibility/v3_3_posthoc_score_supplement.npz",
        "paper/reproducibility/manifest.json",
        "paper/reproducibility/SHA256SUMS.txt",
    ]:
        p = ROOT / rel
        print(f"  {rel}: {p.stat().st_size:,} bytes  sha256={sha256_file(p)}")


if __name__ == "__main__":
    main()
