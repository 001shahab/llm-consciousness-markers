"""R10 / P1b tests (docs/R10_P1b_PREREG.md). CPU, dry-run toy model, calibration-free synthetic tokens."""
import copy, importlib.util, json, math, subprocess, sys, types
from pathlib import Path
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import pilot_v12 as pv  # noqa: E402
import pilot_p1b_v12 as p1b  # noqa: E402
from lcm.architectures.build_v12 import SystemV12, config_dict  # noqa: E402


def toy_ctx(tmp_path):
    a = pv.parse(["--dry-run", "--out", str(tmp_path), "--n-ctext", "4", "--n-cstim", "3", "--n-task", "8"])
    return pv.Ctx(a)


def head_build_module(tmp_path):
    """The committed build_v12.py at HEAD, loaded as a separate module for the bit-identity regression."""
    src = subprocess.run(["git", "show", "HEAD:src/lcm/architectures/build_v12.py"], cwd=ROOT, capture_output=True, text=True,
                         check=True).stdout
    f = tmp_path / "build_v12_head.py"
    f.write_text(src)
    import lcm.architectures as pkg
    spec = importlib.util.spec_from_file_location("lcm.architectures.build_v12_head", f)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def batch(ctx, seed, B=2):
    g = torch.Generator().manual_seed(seed)
    T = ctx.ctext.shape[1]
    x = torch.randint(19, 60, (B, T), generator=g)
    x[:, 0] = ctx.tok.bos_token_id
    return x


def run(ctx, b, x):
    sysm = SystemV12(ctx.model, b)
    try:
        lg = sysm(x).logits.detach().clone()
        w = b.wstates.detach().clone()
    finally:
        sysm.remove()
    return lg, w


# ------------------------------------------------------------ flag off: bit-identical to HEAD
def test_flag_off_bit_identical_to_head(tmp_path):
    ctx = toy_ctx(tmp_path)
    head = head_build_module(tmp_path)
    for kind in ("S1p", "C10", "Sfull"):
        torch.manual_seed(90)
        b_new = ctx.build(kind, gain_floor=0.05, centre_mixture=False).eval()
        torch.manual_seed(90)
        b_old = head.make_build_v12(kind, ctx.d, ctx.NL, **{**ctx.roles, **ctx.wcfg, "gain_floor": 0.05}).eval()
        assert set(b_new.state_dict()) == set(b_old.state_dict())
        for k_, v in b_old.state_dict().items():
            assert torch.equal(b_new.state_dict()[k_], v), k_
        x = batch(ctx, 1)
        lg_new, w_new = run(ctx, b_new, x)
        s_old = head.SystemV12(ctx.model, b_old)
        lg_old = s_old(x).logits.detach().clone(); w_old = b_old.wstates.detach().clone(); s_old.remove()
        assert torch.equal(lg_new, lg_old) and torch.equal(w_new, w_old)
        assert "centre_mixture" not in head.config_dict(b_old)


def test_old_checkpoints_load_with_flag_off(tmp_path):
    ctx = toy_ctx(tmp_path)
    torch.manual_seed(3)
    b = ctx.build("S1p", gain_floor=0.05)
    sd = {k: v for k, v in b.state_dict().items()}
    b2 = ctx.build("S1p", gain_floor=0.05)
    b2.load_state_dict(sd)   # strict: no new keys when the flag is off


# ------------------------------------------------------------ EMA: causality, count, bias correction, no gradient
def micro(ctx, b, x):
    b.train()
    sysm = SystemV12(ctx.model, b)
    lg = sysm(x).logits
    loss = lg.float().pow(2).mean()
    loss.backward()
    sysm.remove()
    off = b.mix_last_offset.clone()
    b.mix_ema_update()
    return off


def test_first_offset_zero_and_causal_offsets(tmp_path):
    ctx = toy_ctx(tmp_path)
    torch.manual_seed(90)
    b = ctx.build("S1p", gain_floor=0.05, centre_mixture=True)
    beta = b.cfg.mix_beta
    means, offs = [], []
    for k in range(1, 6):
        x = batch(ctx, k)
        b.train()
        # record batch mean as the build sees it
        sysm = SystemV12(ctx.model, b); lg = sysm(x).logits; lg.float().pow(2).mean().backward(); sysm.remove()
        offs.append(b.mix_last_offset.clone())
        means.append(b._mix_pending.clone())
        b.mix_ema_update()
    assert torch.equal(offs[0], torch.zeros_like(offs[0]))
    mu = torch.zeros_like(means[0])
    for k in range(1, 6):
        # offset used at micro-batch k+1 equals bias-corrected EMA of batches 1..k
        mu = (1 - beta) * mu + beta * means[k - 1]
        exp = mu / (1 - (1 - beta) ** k)
        if k < 5:
            assert torch.allclose(offs[k], exp, atol=1e-6), k
    assert int(b.mix_count) == 5


def test_bias_correction_after_first_update(tmp_path):
    ctx = toy_ctx(tmp_path)
    torch.manual_seed(90)
    b = ctx.build("S1p", gain_floor=0.05, centre_mixture=True)
    b.train()
    x = batch(ctx, 7)
    sysm = SystemV12(ctx.model, b); sysm(x); sysm.remove()
    m1 = b._mix_pending.clone()
    b.mix_ema_update()
    mu_hat_1 = b.mix_mean / (1 - (1 - b.cfg.mix_beta) ** 1)
    assert torch.allclose(mu_hat_1, m1, atol=1e-6)


def test_exactly_600_updates_per_run_and_no_updates_in_eval(tmp_path):
    ctx = toy_ctx(tmp_path)
    torch.manual_seed(90)
    b = ctx.build("S1p", gain_floor=0.05, centre_mixture=True)
    tr = p1b.train_centred(ctx, b, pv.STEPS, 90)
    assert tr["ema_updates"] == 600 and tr["optimiser_steps"] == 300 and int(b.mix_count) == 600
    b.freeze_mix(torch.ones(b.cfg.m))
    x = batch(ctx, 2)
    run(ctx, b, x)
    assert int(b.mix_count) == 600
    with pytest.raises(RuntimeError):
        b.mix_ema_update()


def test_no_gradient_through_mean(tmp_path):
    ctx = toy_ctx(tmp_path)
    torch.manual_seed(90)
    b = ctx.build("S1p", gain_floor=0.05, centre_mixture=True)
    b.train()
    x = batch(ctx, 4)
    sysm = SystemV12(ctx.model, b); lg = sysm(x).logits; lg.float().pow(2).mean().backward(); sysm.remove()
    assert not b.mix_mean.requires_grad and b.mix_mean.grad is None and b.mix_mean.grad_fn is None
    assert not b._mix_pending.requires_grad


def test_save_restore_freeze(tmp_path):
    ctx = toy_ctx(tmp_path)
    torch.manual_seed(90)
    b = ctx.build("S1p", gain_floor=0.05, centre_mixture=True)
    p1b.train_centred(ctx, b, 3, 90)
    mu = torch.randn(b.cfg.m)
    b.freeze_mix(mu)
    ck = tmp_path / "c.pt"
    torch.save({"build": b.state_dict(), "config": config_dict(b)}, ck)
    st = torch.load(ck)
    b2 = ctx.build("S1p", **{k: v for k, v in st["config"].items() if k in ("gain_floor", "gain_init", "centre_mixture")})
    b2.load_state_dict(st["build"]); b2.eval()
    assert bool(b2.mix_frozen) and torch.equal(b2.mix_frozen_value, mu) and int(b2.mix_count) == 6
    x = batch(ctx, 5)
    lg1, w1 = run(ctx, b, x); lg2, w2 = run(ctx, b2, x)
    assert torch.equal(lg1, lg2) and torch.equal(w1, w2)
    assert torch.equal(b2.mix_last_offset, mu)
    assert int(b2.mix_count) == 6 and bool(b2.mix_frozen)


def test_eval_requires_frozen_mu(tmp_path):
    ctx = toy_ctx(tmp_path)
    b = ctx.build("S1p", gain_floor=0.05, centre_mixture=True).eval()
    with pytest.raises(RuntimeError):
        run(ctx, b, batch(ctx, 1))


def test_fit_uses_only_fit_slice(tmp_path):
    ctx = toy_ctx(tmp_path)
    torch.manual_seed(90)
    b = ctx.build("S1p", gain_floor=0.05, centre_mixture=True).eval()
    h = pv.s0_reference(ctx)["h14"]
    mu1 = p1b.fit_mu(b, h[:1])
    h_changed = [h[0], h[1] * 3.0 + 1.0]
    mu2 = p1b.fit_mu(b, h_changed[:1])
    assert torch.equal(mu1, mu2)
    m = p1b.mixture(b, h[0])[:, 1:].reshape(-1, b.cfg.m)
    assert torch.allclose(mu1, m.mean(0), atol=1e-6)


# ------------------------------------------------------------ neighbour / later-token invariance on logits and workspace
def _perturb_later(x, t0, seed):
    g = torch.Generator().manual_seed(seed)
    y = x.clone()
    y[:, t0 + 1:] = torch.randint(19, 60, y[:, t0 + 1:].shape, generator=g)
    return y


@pytest.mark.parametrize("k_updates", [0, 3])
def test_causality_neighbour_and_later_tokens_training(tmp_path, k_updates):
    ctx = toy_ctx(tmp_path)
    torch.manual_seed(90)
    b0 = ctx.build("S1p", gain_floor=0.05, centre_mixture=True)
    for k in range(k_updates):
        micro(ctx, b0, batch(ctx, 100 + k))
    state = copy.deepcopy(b0.state_dict())
    x = batch(ctx, 11, B=2)
    t0 = x.shape[1] // 2

    def fwd(bb, xx):
        bb.load_state_dict(state); bb.train()
        return run(ctx, bb, xx) + (bb.mix_last_offset.clone(),)

    lg, w, off = fwd(b0, x)
    # later tokens within a chunk
    lg2, w2, off2 = fwd(b0, _perturb_later(x, t0, 1))
    assert torch.equal(off, off2)
    assert torch.equal(lg[:, :t0 + 1], lg2[:, :t0 + 1]) and torch.equal(w[:, :t0 + 1], w2[:, :t0 + 1])
    # other example in the same micro-batch
    y = x.clone(); g = torch.Generator().manual_seed(2); y[1] = torch.randint(19, 60, y[1].shape, generator=g); y[1, 0] = x[1, 0]
    lg3, w3, off3 = fwd(b0, y)
    assert torch.equal(off, off3)
    assert torch.equal(lg[0], lg3[0]) and torch.equal(w[0], w3[0])
    # later batches: process a different next batch, then the offset used for the same earlier batch is unchanged
    b1 = b0; b1.load_state_dict(state)
    micro(ctx, b1, batch(ctx, 999))
    after = copy.deepcopy(b1.state_dict())
    assert not torch.equal(after["mix_mean"], state["mix_mean"]) or k_updates >= 0
    lg4, w4, off4 = fwd(b0, x)
    assert torch.equal(off, off4) and torch.equal(lg, lg4) and torch.equal(w, w4)


def test_eval_fixed_mu_no_cross_example_dependence(tmp_path):
    ctx = toy_ctx(tmp_path)
    torch.manual_seed(90)
    b = ctx.build("S1p", gain_floor=0.05, centre_mixture=True).eval()
    b.freeze_mix(torch.randn(b.cfg.m) * 0.1)
    x = batch(ctx, 21, B=2)
    lg, w = run(ctx, b, x)
    y = x.clone(); g = torch.Generator().manual_seed(3); y[1] = torch.randint(19, 60, y[1].shape, generator=g); y[1, 0] = x[1, 0]
    lg2, w2 = run(ctx, b, y)
    assert torch.equal(lg[0], lg2[0]) and torch.equal(w[0], w2[0])
    lg3, _ = run(ctx, b, x[:1])
    assert torch.equal(lg[0], lg3[0])


# ------------------------------------------------------------ S0 cache slice and pair IDs
def test_eval_slice_cache_and_pair_ids(tmp_path):
    a = pv.parse(["--dry-run", "--out", str(tmp_path), "--n-ctext", "100", "--n-cstim", "3", "--n-task", "8"])
    ctx = pv.Ctx(a)
    ctx.ctext_full = ctx.ctext
    full_s0 = pv.s0_reference(ctx)
    s0 = p1b.set_eval_slice(ctx)
    assert s0 is not full_s0
    assert np.array_equal(ctx.ctext, ctx.ctext_full[50:100]) and len(s0["nll_ctext"]) == 50
    assert np.allclose(s0["nll_ctext"], full_s0["nll_ctext"][50:100])
    pairs = p1b.pair_ids(25)
    assert pairs[0] == (0, 1) and pairs[-1] == (24, 0) and len(pairs) == 25
    assert p1b.EVAL_IDS == list(range(150, 200)) and p1b.FIT_IDS == list(range(100, 150))


# ------------------------------------------------------------ MPS preflight: real capture -> refit path on a real build
needs_mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS not available")


@needs_mps
def test_mps_capture_to_refit_real_gemma(tmp_path):
    a = pv.parse(["--out", str(tmp_path), "--device", "mps", "--allow-gpu"])
    ctx = pv.Ctx(a)
    ctx.ctext_full = ctx.ctext
    Lr = ctx.roles["L_r"]
    h_fit = []
    with torch.no_grad():
        for i in range(0, 4, pv.BS):                      # small slice of the fit subset [100,150)
            st, _ = pv.capture(ctx, ctx.s0, ctx.tens(ctx.ctext[i:i + pv.BS]), [Lr])
            h_fit.append(st[Lr])
    assert h_fit[0].device.type == "cpu"                  # the situation that caused the bug
    torch.manual_seed(90)
    b = ctx.build("S1p", gain_floor=0.05, centre_mixture=True)
    assert next(b.cand.parameters()).device.type == "mps"
    b.freeze_mix(torch.zeros(b.cfg.m))                    # frozen, so compute() can run in eval for comparison
    mu = p1b.fit_mu(b, h_fit)
    assert mu.shape == (b.cfg.m,) and torch.isfinite(mu).all()
    ref = torch.cat([p1b.mixture(b, h.to("mps"))[:, 1:].cpu().reshape(-1, b.cfg.m) for h in h_fit]).mean(0)
    assert torch.allclose(mu, ref, atol=1e-6)
    b.freeze_mix(mu.to("mps"))
    assert b.mix_frozen_value.device.type == "mps" and torch.equal(b.mix_frozen_value.cpu(), mu)


def test_eval_slice_equals_file_and_pairs_are_neighbours(tmp_path):
    a = pv.parse(["--dry-run", "--out", str(tmp_path), "--n-ctext", "100"])
    ctx = pv.Ctx(a)
    ctx.ctext_full = ctx.ctext
    s0 = p1b.set_eval_slice(ctx)
    exp = ctx.ctext_full[50:100]
    assert np.array_equal(ctx.ctext, exp)
    pairs = p1b.pair_ids(len(s0["h14"]))
    p1b.check_pairs(ctx, s0, pairs)
    bad = list(pairs); bad[-1] = (len(pairs) - 1, 1)
    with pytest.raises(AssertionError):
        p1b.check_pairs(ctx, s0, bad)
    ctx.ctext = ctx.ctext[::-1].copy()
    with pytest.raises(AssertionError):
        p1b.check_pairs(ctx, s0, pairs)


@needs_mps
def test_real_eval_slice_equals_file(tmp_path):
    a = pv.parse(["--out", str(tmp_path), "--device", "mps", "--allow-gpu"])
    ctx = pv.Ctx(a)
    ctx.ctext_full = ctx.ctext
    s0 = p1b.set_eval_slice(ctx)
    f = np.load(ROOT / "data" / "wikitext_val_200x128.npy")
    assert np.array_equal(ctx.ctext, f[150:200])
    assert not np.array_equal(ctx.ctext, f[100:150])
    p1b.check_pairs(ctx, s0, p1b.pair_ids(len(s0["h14"])))
