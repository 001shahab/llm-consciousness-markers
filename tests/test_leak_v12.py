"""CPU-only tests for the 8c.1 mask-leak test with its R5 A1 positive control (scripts/leak_test_v12.py). DRAFT, NOT FROZEN.
Tiny random toy model only (--dry-run machinery): no Gemma, no GPU, no confirmatory data."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import importlib.util
import sys
import types
from pathlib import Path
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
_spec = importlib.util.spec_from_file_location("leak_test_v12", ROOT / "scripts" / "leak_test_v12.py")
lt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lt)
from lcm.architectures.build_v12 import segment_break_allowed  # noqa: E402


def _row(d, r, layers=(0, 1), ld=None, lr=None, scale=10.0):
    ld = {l: d for l in layers} if ld is None else ld
    lr = {l: r for l in layers} if lr is None else lr
    return {"logit_diff": d, "logit_rerun": r, "logit_rel_diff": d / scale, "logit_rel_rerun": r / scale,
            "layer_diff": ld, "layer_rerun": lr}


# ---------------- pure logic ----------------
def test_verdict_truth_table():
    assert lt.verdict(True, True) == "leak"
    assert lt.verdict(True, False) == "leak"
    assert lt.verdict(False, True) == "no leak"
    assert lt.verdict(False, False) == "test insensitive"   # "no leak" only counts if the positive control is flagged


def test_summarise_per_item_tolerance():
    rows = [_row(0.0, 0.0), _row(1e-6, 2e-6)]
    s = lt.summarise(rows)
    assert not s["leak"] and s["logit_tolerance_rerun"] == 2e-6
    rows.append(_row(0.0, 0.0, ld={0: 0.0, 1: 1e-7}, lr={0: 0.0, 1: 0.0}))   # one layer above its own re-run
    s = lt.summarise(rows)
    assert s["leak"] and s["layers_with_leak"] == ["1"] and s["first_layer_with_leak"] == 1
    assert s["n_items_hidden_leak"] == 1 and s["n_items_logit_leak"] == 0


def test_positive_flagged_needs_margin_floor_and_fraction():
    pos = [_row(0.5, 0.0) for _ in range(10)]
    f = lt.positive_flagged(pos, 0.0, 0.0)
    assert f["flagged"] and f["logit_threshold"] == lt.ABS_FLOOR
    # tolerance 1e-3 -> threshold 0.1 (100x); still flagged at 0.5, not at 0.05
    assert lt.positive_flagged(pos, 1e-3, 1e-3)["flagged"]
    small = [_row(0.05, 0.0) for _ in range(10)]
    assert not lt.positive_flagged(small, 1e-3, 1e-3)["flagged"]
    # above re-run but below the absolute floor: a leak, but not a clear positive control
    tiny = [_row(5e-4, 0.0) for _ in range(10)]
    assert lt.summarise(tiny)["leak"] and not lt.positive_flagged(tiny, 0.0, 0.0)["flagged"]
    # fewer than POS_MIN_FRAC of the items above threshold
    assert lt.positive_flagged([_row(0.5, 0.0)] * 9 + [_row(0.0, 0.0)], 0.0, 0.0)["flagged"]        # 0.9 of items
    assert not lt.positive_flagged([_row(0.5, 0.0)] * 8 + [_row(0.0, 0.0)] * 2, 0.0, 0.0)["flagged"]  # 0.8 < 0.9
    # logits move but no layer does: not flagged
    nolayer = [_row(0.5, 0.0, ld={0: 0.0, 1: 0.0}) for _ in range(10)]
    assert not lt.positive_flagged(nolayer, 0.0, 0.0)["flagged"]


def test_decide_uses_required_tolerance():
    ok = [_row(0.0, 0.0)] * 4
    summ = {k: lt.summarise(ok) for k in lt.REQUIRED}
    d = lt.decide(summ, {"P": [_row(0.5, 0.0)] * 4})
    assert d["verdict"] == "no leak" and d["positive_controls_flagged"]
    d = lt.decide(summ, {"P": [_row(0.0, 0.0)] * 4})
    assert d["verdict"] == "test insensitive"
    summ["S1p_cut"] = lt.summarise([_row(1e-5, 0.0)] * 4)
    assert lt.decide(summ, {"P": [_row(0.5, 0.0)] * 4})["verdict"] == "leak"
    d = lt.decide({k: lt.summarise([_row(0.0, 1e-2)] * 4) for k in lt.REQUIRED}, {"P": [_row(0.5, 0.0)] * 4})
    assert d["tolerance_logit_required"] == 1e-2 and d["flags"]["P"]["logit_threshold"] == pytest.approx(1.0)
    assert d["verdict"] == "test insensitive"                        # 0.5 is not 100x above a 1e-2 tolerance


def test_broken_mask_opens_exactly_the_b_to_a_block():
    T, brk = 12, torch.tensor([4, 7])
    x = torch.zeros(2, T, dtype=torch.long)
    intact = lt.intact_mask(brk)(x)["full_attention"][:, 0]
    broken = lt.broken_mask(brk)(x)
    assert torch.equal(broken["full_attention"], broken["sliding_attention"])
    broken = broken["full_attention"][:, 0]
    i = torch.arange(T)
    causal = i[None, :] <= i[:, None]
    for b, k in enumerate(brk.tolist()):
        assert torch.equal(broken[b, :k], intact[b, :k])               # segment-A rows unchanged
        assert torch.equal(broken[b, k:], causal[k:])                  # segment-B rows: plain causal
        opened = broken[b] & ~intact[b]
        assert opened[k:, 1:k].all() and opened.sum() == (T - k) * (k - 1)   # only (B queries, A non-BOS keys)
    assert torch.equal(intact, segment_break_allowed(T, brk))


# ---------------- end to end on the dry-run toy ----------------
def _ctx(tmp_path, n_task=8):
    import pilot_v12 as P
    a = types.SimpleNamespace(dry_run=True, device="cpu", allow_gpu=False, model="", out=str(tmp_path),
                              grad_items=0, n_task=n_task, n_ctext=4, n_cstim=4)
    return P.Ctx(a)


def _quiet(*a, **k):
    pass


def test_dry_run_no_leak_and_positive_control_flagged(tmp_path):
    res = lt.leak_test(_ctx(tmp_path), log=_quiet)
    assert res["verdict"] == "no leak" and res["positive_controls_flagged"]
    for k in lt.REQUIRED:
        assert res["checks"][k]["max_abs_logit_diff"] == 0.0 and not res["checks"][k]["leak"]
    assert res["checks"]["S1p_carry"]["leak"]                          # the permitted carry path is visible
    assert res["hooks_on_layers"]["S0_phase"] == 0 and res["hooks_on_layers"]["after"] == 0
    for f in res["flags"].values():
        assert f["flagged"] and f["min_item_logit_diff"] > 100 * lt.ABS_FLOOR


def test_dry_run_detects_injected_leak(tmp_path, monkeypatch):
    """A broken 'intact' mask (block removed) must give the verdict 'leak'."""
    monkeypatch.setattr(lt, "intact_mask", lt.broken_mask)
    res = lt.leak_test(_ctx(tmp_path), log=_quiet)
    assert res["verdict"] == "leak" and res["checks"]["S0"]["leak"]


def test_dry_run_insensitive_positive_control_blocks_no_leak(tmp_path, monkeypatch):
    """If the positive control does not actually open the block, 'no leak' must not be reported."""
    monkeypatch.setattr(lt, "broken_mask", lt.intact_mask)
    res = lt.leak_test(_ctx(tmp_path), log=_quiet)
    assert res["verdict"] == "test insensitive" and not res["positive_controls_flagged"]


def test_s0_phase_runs_without_build_hooks(tmp_path):
    """Regression for the earlier draft: S0 must not be measured with S1' hooks installed, and S1' must receive the break
    (set_break) so that carry_cut acts. Leaving S1' installed during S0 would make S0 look like S1p_carry."""
    ctx = _ctx(tmp_path, n_task=4)
    pairs, _ = lt.make_pairs(ctx)
    it, seq, seq2, brk = pairs[0]
    torch.manual_seed(0)
    b = ctx.build("S1p", gain_floor=0.0, gain_init=lt.S1P_GAIN_INIT)
    s1 = lt.SystemV12(ctx.model, b, "S1p")
    try:
        contaminated = lt.compare_item(ctx, ctx.s0, seq, seq2, brk, lt.intact_mask)["logit_diff"]
        b.cfg.carry_cut = True
        cut = lt.compare_item(ctx, s1, seq, seq2, brk, lt.intact_mask)["logit_diff"]
    finally:
        s1.remove()
    clean = lt.compare_item(ctx, ctx.s0, seq, seq2, brk, lt.intact_mask)["logit_diff"]
    assert contaminated > 0 and clean == 0.0 and cut == 0.0
    with pytest.raises(RuntimeError):
        s1 = lt.SystemV12(ctx.model, b, "S1p")
        try:
            lt.leak_test(ctx, log=_quiet)
        finally:
            s1.remove()


def test_make_pairs_changes_only_segment_a(tmp_path):
    ctx = _ctx(tmp_path, n_task=24)
    pairs, skipped = lt.make_pairs(ctx)
    assert pairs and not skipped
    for it, seq, seq2, brk in pairs:
        d = [i for i, (p, q) in enumerate(zip(seq, seq2)) if p != q]
        assert d and 1 <= min(d) and max(d) < brk and seq[brk:] == seq2[brk:]
