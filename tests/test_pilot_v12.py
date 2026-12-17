"""CPU-only tests for the v1.2 calibration pilot driver (scripts/pilot_v12.py). DRAFT, NOT FROZEN.
Tiny random toy model only (--dry-run): no Gemma, no GPU, no confirmatory data."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import importlib.util
import json
import math
import warnings
from pathlib import Path
import numpy as np
import torch
import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("pilot_v12", ROOT / "scripts" / "pilot_v12.py")
pv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pv)
from lcm import engagement_v12 as eg  # noqa: E402


# ---------------- data guard ----------------
@pytest.mark.parametrize("rel", ["stimuli/v12/stim_confirmatory_v1.2.jsonl", "data/ood_v12/ood_confirmatory_pg289.npy",
                                 "data/heldout_v12/heldout_confirmatory_wikitext103_test_100x128.npy",
                                 "data/heldout_v12/HELDOUT_HASHES_v1.2.json",
                                 "stimuli/v12/segbreak_task_eval_v1.2.jsonl", "results/phase5_battery/gemma/x.json",
                                 "results/phase5_train/a.json", "results/phase5_smoke/b.json"])
def test_check_path_refuses_confirmatory_heldout_and_s5(rel):
    with pytest.raises(pv.ForbiddenData):
        pv.check_path(ROOT / rel)


def test_loaders_refuse_before_reading(tmp_path):
    p = tmp_path / "stim_confirmatory_v1.2.jsonl"          # a decoy with the forbidden name; never the real file
    p.write_text('{"id": "x"}\n')
    with pytest.raises(pv.ForbiddenData):
        pv.load_jsonl(p)
    q = tmp_path / "ood_confirmatory_pg289.npy"
    np.save(q, np.zeros(2))
    with pytest.raises(pv.ForbiddenData):
        pv.load_npy(q)


@pytest.mark.parametrize("rel", ["stimuli/v12/stim_calibration_v1.2.jsonl", "stimuli/v12/concepts_v1.2.json",
                                 "stimuli/v12/segbreak_task_calibration_v1.2.jsonl", "data/ood_v12/ood_calibration_pg308.npy",
                                 "data/wikitext_val_200x128.npy", "data/wikitext_train_6000x128.npy"])
def test_check_path_allows_calibration_data(rel):
    assert pv.check_path(ROOT / rel).name == Path(rel).name


def test_gpu_needs_explicit_permission():
    with pytest.raises(SystemExit):
        pv.check_device("mps", allow_gpu=False, dry_run=False)
    with pytest.raises(SystemExit):
        pv.check_device("mps", allow_gpu=True, dry_run=True)
    assert pv.check_device("cpu", allow_gpu=False, dry_run=True) == "cpu"
    with pytest.raises(SystemExit):
        pv.parse(["--device", "mps"])
    a = pv.parse(["--dry-run", "--out", "/tmp/pv12_parse_only"])
    assert a.device == "cpu" and a.steps == 2


# ---------------- approved settings ----------------
def test_approved_settings():
    assert pv.PILOT_SEEDS == (90, 91) and (pv.STEPS, pv.CONFIRM_STEPS) == (300, 1000)
    assert pv.F_MULTS == (1.0, 1.5, 2.0)
    assert pv.LR_IGN_GRID == (1e-3, 3e-3, 1e-2, 3e-2) and pv.K_GRID == (16, 32, 64, 128) and pv.SPLIT_HALF_MIN == 0.9
    assert pv.F_MASK_GRID == (0.25, 0.5, 0.75) and pv.M3_WIN == (2, 6)
    assert pv.CONF_N == {"M1p": 120, "M2p": 100, "M3p": 120, "M5a": 120, "M5b": 120, "held_in": 100, "held_ood": 100}
    assert pv.K_CAP_GRID == (1, 2, 4, 8) and pv.G_GRID == (16, 32, 48, 64, 80)
    assert (pv.TASK_P, pv.LAMBDA_ANS, pv.CHANCE) == (0.5, 1.0, 1 / 16)
    assert (eg.Q, eg.H_MIN, eg.F_SW_MIN, eg.NU, eg.F_NOISE_MAX, eg.KAPPA_RANGE, eg.SMALL_W) == (0.10, 0.10, 0.20, 0.01, 0.05, (0.5, 2.0), 0.05)


# ---------------- decision rules ----------------
def test_floor_grid_and_smallest_passing():
    assert pv.floor_grid(0.02) == pytest.approx([0.02, 0.03, 0.04])
    g = pv.floor_grid(0.02)
    assert pv.smallest_passing(g, {g[0]: [True, False], g[1]: [True, True], g[2]: [True, True]}) == g[1]
    assert pv.smallest_passing(g, {0.0: [True, True], g[0]: [False, False]}) is None   # f = 0 never chosen


def test_lr_rule_smallest_eligible_and_edge_extension():
    r = pv.lr_rule({1e-3: [False, True], 3e-3: [True, True], 1e-2: [True, True]})
    assert r["chosen"] == 3e-3 and r["eligible"] == [3e-3, 1e-2] and not r["extend"]
    assert pv.lr_rule({3e-2: [True, True]})["extend"]
    assert pv.lr_rule({})["chosen"] is None


def test_choose_K_split_half_and_resolution():
    assert pv.choose_K({16: 0.95, 32: 0.95, 64: 0.97}) == 32          # 16 < 19 fails the p-value resolution
    assert pv.choose_K({16: 0.5, 32: 0.85, 64: 0.91, 128: 0.99}) == 64
    assert pv.choose_K({16: 0.5, 32: float("nan")}) is None


def test_choose_f_mask_middle_of_qualifying():
    assert pv.choose_f_mask({0.25: True, 0.5: True, 0.75: True}) == 0.5
    assert pv.choose_f_mask({0.25: True, 0.75: True}) == 0.25
    assert pv.choose_f_mask({0.75: True}) == 0.75 and pv.choose_f_mask({}) is None


def test_sesoi_power_rule_arithmetic():
    assert pv.delta_min(1.0, 100) == pytest.approx(3.517 / 10, rel=1e-3)
    assert pv.delta_min(1.0, 120) == pytest.approx(0.321, rel=1e-2)
    assert pv.sesoi(1.0, 100)["k"] == 0.5 and pv.sesoi(1.0, 50)["k"] == 0.5
    s = pv.sesoi(1.0, 10)
    assert s["k"] is None and not s["equivalence_preregistered"]
    assert pv.delta_p_rule(1.0, 0.3) == {"k": 0.5, "delta_P": 0.5}


def test_m1_option_and_kcap_rules_and_crossing():
    assert pv.m1_option_rule({"A": True, "B": True}) == "A"
    assert pv.m1_option_rule({"A": False, "B": True}) == "B"
    assert pv.m1_option_rule({}) == "descriptive_only"
    assert pv.kcap_rule({1: [0.05, 0.2], 2: [0.1, 0.07], 4: [0.3, 0.3]}) == 2
    assert pv.kcap_rule({1: [0.01, 0.02]}) is None
    s = np.linspace(0, 3, 13)
    assert pv.first_crossing(s, s * 2, 3.0) == pytest.approx(1.5)
    assert pv.first_crossing(s, np.zeros(13) + 1, 3.0) is None


def test_wilson_contains_p():
    lo, hi = pv.wilson(5, 80)
    assert lo < 5 / 80 < hi and 0 <= lo and hi <= 1


# ---------------- end-to-end dry run on a tiny random model ----------------
def test_dry_run_all_stages_end_to_end(tmp_path, monkeypatch):
    seen = []
    orig_rt, orig_load = Path.read_text, np.load
    monkeypatch.setattr(Path, "read_text", lambda self, *a, **k: (seen.append(str(self)), orig_rt(self, *a, **k))[1])
    monkeypatch.setattr(np, "load", lambda f, *a, **k: (seen.append(str(f)), orig_load(f, *a, **k))[1])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pv.main(["--dry-run", "--out", str(tmp_path), "--n-ctext", "4", "--n-cstim", "3", "--n-task", "8"])
    for n in ("P0_s0_calibration", "P1_floor", "P2_lr_ign", "P3_confirmation", "P4_s2_c8", "P5_masking_dryrun", "P6_arm"):
        d = json.loads((tmp_path / f"{n}.json").read_text())
        assert d["tag"] == "pilot_v12" and d["dry_run"] is True
    p0 = json.loads((tmp_path / "P0_s0_calibration.json").read_text())
    assert p0["o2r_floor_grid"]["f"] == pytest.approx([k * p0["rho_min28"] for k in (1.0, 1.5, 2.0)])
    assert set(p0["task_validity_8c"]) >= {"8c1_mask_integrity", "8c2_chance_baseline", "8c3_task_solvable", "8c4_no_shortcuts"}
    assert p0["task_validity_8c"]["8c1_mask_integrity"]["n_leaks"] == 0
    p1 = json.loads((tmp_path / "P1_floor.json").read_text())
    fs = sorted({r["f"] for r in p1["runs"]})
    assert fs[0] == 0.0 and fs[1:] == pytest.approx(p1["grid"]) and {r["seed"] for r in p1["runs"]} == {90, 91}
    for r in p1["runs"]:
        e = r["eval"]["engagement"]
        assert {"F_sw", "F_noise", "frac_small_w", "rho28"} <= set(e)
        if r["f"] > 0:
            assert r["gain_init"] == pytest.approx(2 * r["f"])
            assert r["eval"]["o2r_condition_ii"]["guaranteed_by_construction"]
            assert e["rho28"] >= r["f"] * (1 - 1e-5)                  # O2r: ratio at L_b >= f by construction
    assert set(p1["untrained_S1p_reference"]) == {"90", "91"}
    sc = p1["step_cost_sfull_vs_s2"]
    assert set(sc["sec_per_step"]) == {"S2", "Sfull"} and sc["ratio_sfull_over_s2"] > 0 and isinstance(sc["flag_gt_2x"], bool)
    p4 = json.loads((tmp_path / "P4_s2_c8.json").read_text())
    assert len(p4["kappas"]) == 2 and isinstance(p4["escalate_to_PI_train_time_penalty"], bool)
    bad = [s for s in seen if "confirmatory" in s or "phase5" in s or "heldout_v12" in s or "segbreak_task_eval" in s]
    assert not bad, bad


# ---------------- R9: cached CPU h14 states must be moved to the build's device (P1 crash, 2026-12-17 10:12) ----------------
needs_mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS not available")


@pytest.fixture
def unset_default_device():
    """Isolate from tests/test_v12_build.py, which calls torch.set_default_device("cpu") at import. Under an explicitly
    set default device, torch.as_tensor moves an MPS tensor to that device, which puts the toy segment-break mask on the
    CPU. Real pilot runs never set a default device. Restore the previous setting afterwards."""
    prev = torch.get_default_device()
    probe = torch.zeros(1, device="mps")
    was_explicit = torch.as_tensor(probe).device.type != "mps"
    torch.set_default_device(None)
    try:
        yield
    finally:
        torch.set_default_device(prev if was_explicit else None)


def _toy_ctx_on(tmp_path, device):
    a = pv.parse(["--dry-run", "--out", str(tmp_path), "--n-ctext", "4", "--n-cstim", "3", "--n-task", "8"])
    a.device = device                      # dry-run data and toy model, placed on the requested device
    return pv.Ctx(a)


@needs_mps
def test_r9_ws_evaluate_and_untrained_reference_on_mps(tmp_path, unset_default_device):
    import torch as _t
    ctx = _toy_ctx_on(tmp_path, "mps")
    assert pv.s0_reference(ctx)["h14"][0].device.type == "cpu"   # the cache really is on the CPU
    _t.manual_seed(90)
    b = ctx.build("S1p", gain_floor=0.05)
    assert next(b.parameters()).device.type == "mps"
    tr = pv.train(ctx, b, 2, 90)
    assert tr["finite"]
    ev = pv.ws_evaluate(ctx, b, 0.05)
    for k in ("F_sw", "F_noise", "frac_small_w"):
        assert math.isfinite(ev["engagement"][k])
    ref = pv.untrained_reference(ctx, 0.05, 0.05, 90)
    assert all(math.isfinite(v) for v in ref.values())
    # P6 path: task-trained build with a capacity limit, evaluated by ws_evaluate
    _t.manual_seed(91)
    b6 = ctx.build("S1p", gain_floor=0.05, k_cap=2)
    pv.train(ctx, b6, 2, 91, task=True)
    ev6 = pv.ws_evaluate(ctx, b6, 0.05)
    assert math.isfinite(ev6["engagement"]["F_sw"])


@needs_mps
def test_r9_mps_engagement_matches_cpu(tmp_path, unset_default_device):
    import torch as _t
    out = {}
    for dev in ("cpu", "mps"):
        ctx = _toy_ctx_on(tmp_path / dev, dev)
        _t.manual_seed(90)
        b = ctx.build("S1p", gain_floor=0.05)
        out[dev] = pv.ws_evaluate(ctx, b, 0.05)["engagement"]
        out[dev + "_ref"] = pv.untrained_reference(ctx, 0.05, 0.05, 90)
    for k in ("F_sw", "F_noise", "frac_small_w"):
        assert out["cpu"][k] == pytest.approx(out["mps"][k], abs=1e-6)
        assert out["cpu_ref"][k] == pytest.approx(out["mps_ref"][k], abs=1e-6)
