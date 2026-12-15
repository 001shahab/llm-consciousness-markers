"""CPU-only unit tests for the v1.2 draft builds (build_v12.py) and engagement checks (engagement_v12.py).
Tiny random toy models only: no download, no GPU, no real Gemma forward pass. DRAFT, NOT FROZEN."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import math
import types
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytest
from lcm.architectures.build_v12 import (BuildV12, V12Config, SystemV12, make_build_v12, make_c9, n_params,
                                         segment_break_allowed, segment_break_mask, inv_softplus,
                                         broadcast_add, O2_EPS, WRITE_MODES, REFERENCE_WRITE_MODES)
from lcm import engagement_v12 as eg

DEV = torch.device("cpu")
torch.set_default_device(DEV)
D, NL, V = 32, 6, 50
CFG = dict(L_r=2, L_b=4, L_lo=1, L_hi=3, L_mon=5, n_cand=4, m=8, k_sel=2, slots=2, rank=4, mon_hidden=8, sm_hidden=16)
F_TEST = 0.02          # arbitrary toy floor for O2r unit tests; NOT a pilot value (the pilot sets f = k x rho_min(28) from S0)
NB = NL - CFG["L_b"]
G0 = 1.0 / NB


class AttnBlk(nn.Module):
    """Pre-norm single-head causal attention + MLP. Takes a bool mask [B, 1, T, T] (True = may attend)."""
    def __init__(self):
        super().__init__()
        self.q, self.k, self.v, self.o = (nn.Linear(D, D) for _ in range(4))
        self.f1, self.f2 = nn.Linear(D, 2 * D), nn.Linear(2 * D, D)

    def forward(self, hidden_states, mask=None):
        h = hidden_states
        x = F.layer_norm(h, (D,))
        att = (self.q(x) @ self.k(x).transpose(-1, -2)) / math.sqrt(D)
        att = att.masked_fill(~mask[:, 0], float("-inf"))
        h = h + self.o(torch.softmax(att, -1) @ self.v(x))
        return h + self.f2(F.gelu(self.f1(F.layer_norm(h, (D,)))))


class ToyAttn(nn.Module):
    def __init__(self, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.emb = nn.Embedding(V, D)
        self.model = nn.Module(); self.model.layers = nn.ModuleList([AttnBlk() for _ in range(NL)])
        self.head = nn.Linear(D, V)
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, input_ids=None, attention_mask=None, use_cache=None, inputs_embeds=None):
        h = self.emb(input_ids) if inputs_embeds is None else inputs_embeds
        B, T = h.shape[:2]
        if isinstance(attention_mask, dict):
            m = attention_mask["full_attention"]
        else:
            i = torch.arange(T)
            m = (i[None, :] <= i[:, None])[None, None].expand(B, 1, T, T)
        for l in self.model.layers:
            h = l(h, m)
        return types.SimpleNamespace(logits=self.head(h))


def build(kind, **kw):
    torch.manual_seed(1)
    kw = {**CFG, **kw}
    if kind in ("S1p", "C10", "Sfull") and kw.get("write_mode", "rel") == "rel":
        kw.setdefault("gain_floor", F_TEST)
    b = make_build_v12(kind, D, NL, **kw).to(DEV)
    with torch.no_grad():
        if b.cfg.ws:
            b.write.weight.normal_(0, 0.3)
        if b.cfg.fb:
            b.fb2.weight.normal_(0, 0.3)
        if b.cfg.selfm and not b.cfg.ws:
            b.sm_write.weight.normal_(0, 0.3)
    return b


def ids(B=2, T=12, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(1, V, (B, T), generator=g)
    x[:, 0] = 0                                   # BOS
    return x


# ---------------- S1' gains (floor) and O2 / O1 reference modes ----------------
@pytest.mark.parametrize("mode", REFERENCE_WRITE_MODES)
@pytest.mark.parametrize("f", [0.0, 0.1 * G0, 0.25 * G0, 0.5 * G0])
def test_gain_floor_init_and_bound_reference_modes(f, mode):
    b = build("S1p", gain_floor=f, write_mode=mode)
    assert torch.allclose(b.gains(), torch.full((NB,), G0), atol=1e-6)
    with torch.no_grad():
        b.gain_raw.fill_(-1e4)
    assert torch.all(b.gains() >= f - 1e-9) and torch.allclose(b.gains(), torch.full((NB,), f), atol=1e-6)


def test_gain_floor_must_be_below_g0_reference_modes():
    for mode in REFERENCE_WRITE_MODES:
        with pytest.raises(ValueError):
            build("S1p", gain_floor=G0, write_mode=mode)


def test_o2_broadcast_size_set_by_gain_not_write_scale():
    """O2: shrinking the write matrix does not shrink the broadcast (O1 does). This is why O2 was adopted."""
    model = ToyAttn(); x = ids()
    out = {}
    for mode in ("rms", "raw"):
        b = build("S1p", gain_floor=0.25 * G0, write_mode=mode); s = SystemV12(model, b, "S1p")
        with torch.no_grad():
            s(x); n1 = b.diag["bc_add"].clone()
            b.write.weight.mul_(1e-3)
            s(x); n2 = b.diag["bc_add"].clone()
        out[mode] = (n1, n2); s.remove()
    n1, n2 = out["rms"]
    assert torch.allclose(n1, n2, rtol=1e-3, atol=1e-6)
    assert torch.allclose(n1, b.gains()[0].detach() * math.sqrt(D) * torch.ones_like(n1), rtol=1e-3)  # ||g * rms(b)|| = g sqrt(d)
    r1, r2 = out["raw"]
    assert torch.all(r2 < 1e-2 * r1)


def test_A_low_rank_init():
    b = build("S1p")
    W = b.cfg.W
    assert torch.allclose(b.A(), 2.0 * torch.eye(W))
    with torch.no_grad():
        b.V.normal_()
    assert torch.linalg.matrix_rank((b.A() - b.a * torch.eye(W)).detach()) <= b.cfg.rank
    names = {id(p) for p in b.ignition_parameters()}
    assert len(names) == 5 and not names & {id(p) for p in b.other_parameters()}


def test_ignition_params_receive_gradient():
    model = ToyAttn(); x = ids(); b = build("S1p"); s = SystemV12(model, b)
    s(x).logits.sum().backward()
    for p in (b.a, b.V, b.theta, b.sustain_logit, b.gain_raw, b.write.weight):
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0


# ---------------- C10 (linear workspace) and C11 ----------------
def test_c10_same_params_and_no_carry():
    assert n_params(build("C10")) == n_params(build("S1p"))
    model = ToyAttn(); b = build("C10")
    h = torch.randn(1, 10, D)
    b.compute(h); w1 = b.wstates.clone()
    h2 = h.clone(); h2[:, :5] += 3.0
    b.compute(h2); w2 = b.wstates.clone()
    assert torch.allclose(w1[:, 5:], w2[:, 5:])                 # state at t depends only on input at t
    # one tanh step with A = 0
    assert b.cfg.kind == "C10"


def test_c11_carry_off_is_position_local():
    b = build("S1p", carry=False)
    h = torch.randn(1, 10, D)
    b.compute(h); w1 = b.wstates.clone()
    h2 = h.clone(); h2[:, :5] += 3.0
    b.compute(h2)
    assert torch.allclose(w1[:, 5:], b.wstates[:, 5:])


# ---------------- S2, LES-R, C8, C9 ----------------
def test_c8_parameter_matched_to_s2():
    assert n_params(build("C8")) == n_params(build("S2"))
    # with Gemma dimensions the count is 513 d + 256 (plan 5b): check the formula on the real d without a model
    d = 2560
    assert n_params(make_build_v12("C8", d, 42)) == 513 * d + 256 == 1_313_536


def test_s2_two_passes_c8_one_pass():
    model = ToyAttn(); x = ids()
    s2 = SystemV12(model, build("S2"), "S2"); c8 = SystemV12(model, build("C8"), "C8")
    with torch.no_grad():
        s2(x); c8(x)
    assert s2.n_model_calls == 2 and c8.n_model_calls == 1
    s2.remove(); c8.remove()


def test_c8_has_no_top_down_information():
    """Changing layers above L_lo leaves C8's added write unchanged but changes S2's (top-down)."""
    x = ids()
    res = {}
    for kind in ("S2", "C8"):
        adds = []
        for seed_upper in (0, 1):
            model = ToyAttn()
            torch.manual_seed(100 + seed_upper)
            with torch.no_grad():
                for l in range(CFG["L_lo"] + 1, NL):
                    for p in model.model.layers[l].parameters():
                        p.normal_(0, 0.2)
            b = build(kind); s = SystemV12(model, b, kind)
            with torch.no_grad():
                s(x)
            adds.append(b.diag["fb_add"].clone()); s.remove()
        res[kind] = adds
    assert torch.allclose(*res["C8"])
    assert not torch.allclose(*res["S2"])


def test_les_r_equals_s0():
    model = ToyAttn(); x = ids()
    with torch.no_grad():
        y0 = model(input_ids=x).logits
        s = SystemV12(model, build("S2", rec_off=True), "LES-R")
        y1 = s(x).logits
    assert torch.allclose(y0, y1) and s.n_model_calls == 1


def test_c8_kappa_scales_whole_add():
    model = ToyAttn(); x = ids()
    b = build("C8"); s = SystemV12(model, b)
    with torch.no_grad():
        s(x); a1 = b.diag["fb_add"].clone()
        b.cfg.c8_kappa = 0.5
        s(x); a2 = b.diag["fb_add"].clone()
    assert torch.allclose(a2, 0.5 * a1, rtol=1e-5)


def test_c9_norm_matched_untrained():
    tr = build("S2")
    c9 = make_c9(tr, seed=10)
    assert torch.isclose(c9.fb2.weight.norm(), tr.fb2.weight.norm(), rtol=1e-5)
    assert not torch.allclose(c9.fb1.weight, tr.fb1.weight)
    assert c9.cfg.kind == "S2" and n_params(c9) == n_params(tr)


def test_engagement_diagnostics_recorded():
    model = ToyAttn(); x = ids()
    for kind, keys in (("S1p", ("bc_add", "bc_res")), ("S2", ("fb_add", "fb_res")), ("C8", ("fb_add", "fb_res"))):
        b = build(kind); s = SystemV12(model, b)
        with torch.no_grad():
            s(x)
        for k in keys:
            assert b.diag[k].shape == x.shape and torch.isfinite(b.diag[k]).all()
        r = eg.median_ratio(b.diag[keys[0]], b.diag[keys[1]])
        assert r > 0
        s.remove()


# ---------------- segment-break mask (plan 8b) and the 8c mask-leak test ----------------
def test_segment_break_mask_structure():
    T = 8
    m = segment_break_allowed(T, torch.tensor([3, 5]))
    for bi, brk in enumerate((3, 5)):
        for i in range(T):
            for j in range(T):
                exp = j <= i and ((i >= brk) == (j >= brk) or j == 0)
                assert bool(m[bi, i, j]) == exp
    d = segment_break_mask(torch.tensor([3, 5]))(torch.zeros(2, T, dtype=torch.long))
    assert set(d) == {"full_attention", "sliding_attention"} and d["full_attention"].shape == (2, 1, T, T)


def _b_logits(system, x, brk):
    system.set_break(torch.tensor(brk))
    with torch.no_grad():
        return system(x).logits


def _change_segment_a(x, brk):
    x2 = x.clone()
    for bi, b in enumerate(brk):
        x2[bi, 1:b] = (x2[bi, 1:b] + 7) % (V - 1) + 1   # every non-BOS token of segment A changed
    return x2


def test_mask_leak_8c_s0():
    """8c(1) on a tiny random model: under the block mask, changing segment A leaves S0's logits at every B position
    identical to a re-run (no leak). Without the mask the same change does reach B (the test has power)."""
    model = ToyAttn(); T = 14; brk = [5, 7]
    x = ids(2, T, seed=3); x2 = _change_segment_a(x, brk)
    s0 = SystemV12(model)
    y, y_rerun, y2 = _b_logits(s0, x, brk), _b_logits(s0, x, brk), _b_logits(s0, x2, brk)
    rerun = (y - y_rerun).abs().max()
    for bi, b in enumerate(brk):
        assert (y[bi, b:] - y2[bi, b:]).abs().max() <= rerun + 1e-6
    s0.set_break(None)
    with torch.no_grad():
        u, u2 = s0(x).logits, s0(x2).logits
    assert (u[0, brk[0]:] - u2[0, brk[0]:]).abs().max() > 1e-3


def test_mask_leak_8c_gradient_s0():
    """Gradient form of 8c(1): d(logits at B positions) / d(embeddings at A positions) is exactly 0 under the mask."""
    model = ToyAttn(); T = 12; brk = 5
    x = ids(1, T, seed=4)
    e = model.emb(x).detach().requires_grad_(True)
    m = segment_break_mask(torch.tensor([brk]))(x)
    model(inputs_embeds=e, attention_mask=m).logits[0, brk:].sum().backward()
    assert e.grad[0, 1:brk].abs().max() == 0
    assert e.grad[0, brk:].abs().max() > 0


def test_mask_leak_8c_workspace_carry_is_only_path():
    """S1' under the block mask: segment A does reach segment B (through the workspace carry), and cutting the carry at the
    break (carry_cut) or switching carry off removes every effect of A on B. So the carry is the only cross-break path."""
    model = ToyAttn(); T = 14; brk = [5, 7]
    x = ids(2, T, seed=5); x2 = _change_segment_a(x, brk)
    b = build("S1p", gain_floor=0.25 * G0); s = SystemV12(model, b, "S1p")
    y, y2 = _b_logits(s, x, brk), _b_logits(s, x2, brk)
    for bi, br in enumerate(brk):
        assert (y[bi, br:] - y2[bi, br:]).abs().max() > 1e-4          # carry transmits A -> B
    b.cfg.carry_cut = True
    y, y2 = _b_logits(s, x, brk), _b_logits(s, x2, brk)
    for bi, br in enumerate(brk):
        assert torch.equal(y[bi, br:], y2[bi, br:])                    # cut carry: no path at all
    b.cfg.carry_cut = False; b.cfg.carry = False
    y, y2 = _b_logits(s, x, brk), _b_logits(s, x2, brk)
    for bi, br in enumerate(brk):
        assert torch.equal(y[bi, br:], y2[bi, br:])
    s.remove()


def test_mask_leak_8c_gradient_s1p():
    """Gradient form with S1': nonzero A->B gradient with the carry, exactly zero with the carry cut."""
    model = ToyAttn(); T = 12; brk = 5
    x = ids(1, T, seed=6)
    for cut, expect_zero in ((False, False), (True, True)):
        b = build("S1p", gain_floor=0.25 * G0, carry_cut=cut); s = SystemV12(model, b)
        s.set_break(torch.tensor([brk]))
        e = model.emb(x).detach().requires_grad_(True)
        orig = model.emb
        model.emb = _Fixed(e)                                          # feed the leaf embeddings through System
        try:
            s(x).logits[0, brk:].sum().backward()
        finally:
            model.emb = orig
        g = e.grad[0, 1:brk].abs().max()
        assert (g == 0) if expect_zero else (g > 0)
        s.remove()


class _Fixed(nn.Module):
    def __init__(self, e):
        super().__init__(); self.e = e
    def forward(self, _ids):
        return self.e


def test_capacity_operator_keeps_k_slots():
    b = build("S1p", k_cap=1)
    w = torch.tensor([[0.1] * 8 + [0.9] * 8, [0.8] * 8 + [0.2] * 8])
    c = b._capacity(w)
    assert torch.equal(c[0, :8], torch.zeros(8)) and torch.equal(c[0, 8:], w[0, 8:])
    assert torch.equal(c[1, 8:], torch.zeros(8)) and torch.equal(c[1, :8], w[1, :8])
    b.cfg.k_cap = None
    assert torch.equal(b._capacity(w), w)


# ---------------- engagement-check functions ----------------
def test_thresholds_as_decided():
    assert (eg.H_MIN, eg.F_SW_MIN, eg.NU, eg.F_NOISE_MAX, eg.Q) == (0.10, 0.20, 0.01, 0.05, 0.10)
    assert eg.C8_TOL == 0.10 and eg.KAPPA_RANGE == (0.5, 2.0) and math.isclose(eg.CAP_MARGIN, math.log(1.02))


def test_switch_fraction_synthetic():
    w = torch.ones(1, 11, 100)
    w2 = w.clone(); w2[:, 1:6, :20] = -1          # positions 1-5: 20% of units flipped; 6-10: none
    assert eg.switch_fraction(w, w2, 0.10) == pytest.approx(0.5)
    w3 = w.clone(); w3[:, 1:, :5] = -1             # 5% flipped everywhere: below h_min
    assert eg.switch_fraction(w, w3, 0.10) == 0.0
    w4 = w.clone(); w4[:, 0] = -1                  # position 0 is excluded
    assert eg.switch_fraction(w, w4, 0.10) == 0.0


def test_relative_noise_norm():
    x = torch.randn(2, 5, 64) * 7
    n = eg.relative_noise(x, 0.01, torch.Generator().manual_seed(0)) - x
    assert torch.allclose(n.norm(dim=-1), 0.01 * x.norm(dim=-1), rtol=1e-4)


def test_basin_switch_untrained_reference_runs():
    """Untrained S1' reference (plan 3b): the function runs and returns fractions in [0, 1]. Values are not thresholds."""
    b = build("S1p")
    torch.manual_seed(0)
    r = eg.basin_switch(b, torch.randn(2, 16, D), torch.randn(2, 16, D))
    assert 0.0 <= r["F_sw"] <= 1.0 and 0.0 <= r["F_noise"] <= 1.0


def test_rho_min_rule_and_flag():
    r = eg.rho_min(U=0.3, E=0.02)
    assert r["rho_min"] == pytest.approx(0.03) and r["binding"] == "qU" and not r["flag_factor_gt4"]
    r = eg.rho_min(U=0.3, E=0.2)
    assert r["rho_min"] == 0.2 and r["binding"] == "E" and r["flag_factor_gt4"]
    assert eg.rho_min(U=0.3, E=None)["binding"] == "qU"


def test_efficacy_floor():
    rng = np.random.default_rng(0)
    noise = np.tile([1.0, -1.0], 20)                       # mean exactly 0
    d = {0.01: noise, 0.05: noise + 0.01, 0.1: noise * 0.5 + 2.0, 0.2: noise * 0.5 + 3.0}
    assert eg.efficacy_floor(d) == 0.1
    assert eg.efficacy_floor({0.01: noise}) is None


def test_workspace_and_recurrence_engaged():
    assert eg.workspace_engaged(0.3, 0.02, 0.05, 0.03)["engaged"]
    assert not eg.workspace_engaged(0.3, 0.06, 0.05, 0.03)["engaged"]
    assert not eg.workspace_engaged(0.1, 0.02, 0.05, 0.03)["engaged"]
    assert not eg.workspace_engaged(0.3, 0.02, 0.02, 0.03)["engaged"]
    assert eg.recurrence_engaged(0.05, 0.03)["engaged"] and not eg.recurrence_engaged(0.01, 0.03)["engaged"]


def test_c8_strength_match_and_escalation():
    assert eg.c8_strength_match(1.05, 1.0)["matched"]
    r = eg.c8_strength_match(0.5, 1.0)
    assert not r["matched"] and r["kappa"] == pytest.approx(2.0)
    assert eg.kappa_escalate([0.3, 2.5]) and not eg.kappa_escalate([0.3, 1.2]) and not eg.kappa_escalate([])


def test_capability_gate():
    s0 = np.full(100, 3.0)
    assert eg.capability_gate(s0 + 0.01, s0)["pass"]
    assert not eg.capability_gate(s0 + 0.05, s0)["pass"]



# ======================= revision R2: O2r (relative O2) =======================
def test_o2r_is_default_and_reference_modes_available():
    assert V12Config().write_mode == "rel" and WRITE_MODES == ("rel", "rms", "raw")
    assert REFERENCE_WRITE_MODES == ("rms", "raw") and O2_EPS == 1e-12
    model = ToyAttn(); x = ids()
    for mode in WRITE_MODES:
        b = build("S1p", write_mode=mode, gain_floor=0.25 * G0); s = SystemV12(model, b)
        with torch.no_grad():
            y = s(x).logits
        assert torch.isfinite(y).all() and torch.isfinite(b.diag["bc_add"]).all()
        s.remove()
    with pytest.raises(ValueError):
        build("S1p", write_mode="bogus")


@pytest.mark.parametrize("k", [1.0, 1.5, 2.0])
def test_o2r_initial_gain_is_2f_and_floor_bound(k):
    f = k * 0.013                                   # stands in for k x rho_min(28); rho_min is measured by the S0 pilot
    b = build("S1p", gain_floor=f)
    assert torch.allclose(b.gains(), torch.full((NB,), 2 * f), rtol=1e-6) and b.g_init == pytest.approx(2 * f)
    with torch.no_grad():
        b.gain_raw.fill_(-1e4)
    assert torch.allclose(b.gains(), torch.full((NB,), f), atol=1e-7)


def test_o2r_no_floor_reference_needs_explicit_gain_init():
    with pytest.raises(ValueError):
        build("S1p", gain_floor=0.0)
    b = build("S1p", gain_floor=0.0, gain_init=0.04)
    assert torch.allclose(b.gains(), torch.full((NB,), 0.04), rtol=1e-6)
    with pytest.raises(ValueError):
        build("S1p", gain_floor=0.05, gain_init=0.05)  # g(0) must exceed f
    with pytest.raises(ValueError):
        build("S1p", gain_floor=-0.01, gain_init=0.04)


def test_o2r_ratio_equals_gain_at_every_layer_and_position():
    """||add_l,t|| / ||h_l,t|| = g_l for every broadcast layer l and position t (h_l,t = that layer's output before the add)."""
    model = ToyAttn(); x = ids(3, 16, seed=7)
    b = build("S1p", gain_floor=0.01); s = SystemV12(model, b)
    with torch.no_grad():
        b.gain_raw.copy_(torch.tensor([inv_softplus(0.03), inv_softplus(0.11)]))
        s(x)
    g = b.gains()
    for i, l in enumerate(range(CFG["L_b"], NL)):
        r = b.diag[f"bc_add@{l}"] / b.diag[f"bc_res@{l}"]
        assert r.shape == x.shape
        assert torch.allclose(r, g[i].expand_as(r), rtol=1e-5), (l, r.min().item(), r.max().item(), g[i].item())
    assert torch.equal(b.diag["bc_add"], b.diag[f"bc_add@{CFG['L_b']}"])
    s.remove()


def test_o2r_identity_exact_formula_including_eps():
    """As implemented: ratio = g * sqrt(ms / (ms + eps)), ms = mean_d(b^2). Equal to g up to that factor (documented)."""
    torch.manual_seed(0)
    h = torch.randn(2, 5, D) * 40.0
    for scale in (1.0, 1e-3, 1e-6):
        bvec = torch.randn(2, 5, D, dtype=torch.float64) * scale
        add = broadcast_add(h.double(), bvec, 0.07, "rel")
        ratio = add.norm(dim=-1) / h.double().norm(dim=-1)
        ms = bvec.pow(2).mean(-1)
        assert torch.allclose(ratio, 0.07 * torch.sqrt(ms / (ms + O2_EPS)), rtol=1e-10)
    bvec = torch.randn(2, 5, D, dtype=torch.float64)
    bvec = 1e-3 * bvec / bvec.pow(2).mean(-1, keepdim=True).sqrt()      # RMS exactly 1e-3: factor 1 - 5e-7, within 1e-6 of g
    r = broadcast_add(h.double(), bvec, 0.07, "rel").norm(dim=-1) / h.double().norm(dim=-1)
    assert torch.all((r / 0.07 - 1).abs() < 1e-6)


def test_o2r_norm_factor_is_detached():
    """No gradient flows through ||h_l,t||: d add / d h = 0, so the gain cannot be gamed by inflating the residual.
    The write and the gain still receive gradient. Power check: without the detach the gradient would be non-zero."""
    torch.manual_seed(0)
    h = (torch.randn(2, 5, D) * 3).requires_grad_(True)
    bvec = torch.randn(2, 5, D).requires_grad_(True)
    g = torch.tensor(0.05, requires_grad=True)
    add = broadcast_add(h, bvec, g, "rel")
    (add * torch.randn_like(add)).sum().backward()
    assert h.grad is None or torch.count_nonzero(h.grad) == 0
    assert bvec.grad is not None and bvec.grad.abs().sum() > 0 and g.grad is not None and g.grad.abs() > 0
    h2 = h.detach().clone().requires_grad_(True)
    und = g.detach() * (h2.norm(dim=-1, keepdim=True) / math.sqrt(D)) * bvec.detach() * torch.rsqrt(bvec.detach().pow(2).mean(-1, keepdim=True) + O2_EPS)
    (und * torch.randn_like(und)).sum().backward()
    assert h2.grad.abs().sum() > 0


def test_o2r_detached_inside_system():
    """Through SystemV12 (as used in training): d(layer-L_b output after the add) / d(h_L_b before the add) is the identity,
    i.e. no gradient path runs through the norm factor."""
    model = ToyAttn(); x = ids(1, 8, seed=2)
    b = build("S1p", gain_floor=0.05); s = SystemV12(model, b)
    store = {}
    L = model.model.layers[CFG["L_b"]]

    def leaf(mod, inp, out):                       # runs first: make h_L_b (before the add) a leaf
        h = out.detach().requires_grad_(True); store["h"] = h
        return h

    def grab(mod, inp, out):                       # runs last: output after the broadcast add
        store["out"] = out
        return out
    h1 = L.register_forward_hook(leaf, prepend=True)
    h2 = L.register_forward_hook(grab)
    s(x)
    probe = torch.randn_like(store["out"])
    (store["out"] * probe).sum().backward(inputs=[store["h"]])
    assert torch.allclose(store["h"].grad, probe)  # identity only: the add contributes zero gradient w.r.t. h
    h1.remove(); h2.remove(); s.remove()


def test_o2r_shrinking_write_does_not_shrink_broadcast():
    model = ToyAttn(); x = ids()
    b = build("S1p", gain_floor=0.05); s = SystemV12(model, b)
    with torch.no_grad():
        s(x); r1 = (b.diag["bc_add"] / b.diag["bc_res"]).clone()
        b.write.weight.mul_(1e-3)
        s(x); r2 = (b.diag["bc_add"] / b.diag["bc_res"]).clone()
    assert torch.allclose(r1, r2, rtol=1e-4)
    s.remove()


def test_o2r_ratio_invariant_to_residual_scale_o2_is_not():
    """O2r: the ratio does not depend on the size of the residual. O2 (absolute): it does (the reason for R2)."""
    torch.manual_seed(0)
    bvec = torch.randn(2, 5, D)
    for mode, invariant in (("rel", True), ("rms", False)):
        rs = []
        for hs in (1.0, 100.0):
            h = torch.randn(2, 5, D) * hs
            rs.append(broadcast_add(h, bvec, 0.05, mode).norm(dim=-1) / h.norm(dim=-1))
        assert torch.allclose(rs[0], rs[1], rtol=1e-5) == invariant
    h = torch.randn(2, 5, D)
    assert torch.allclose(broadcast_add(h, bvec, 0.05, "rms").norm(dim=-1), torch.full((2, 5), 0.05 * math.sqrt(D)), rtol=1e-5)


def test_o2r_condition_ii_construction_guarantee():
    """With the gain pushed to its floor, the median layer-L_b ratio equals f, so (ii) holds iff f >= rho_min(28)."""
    model = ToyAttn(); x = ids(2, 16, seed=9)
    f = 0.03
    b = build("S1p", gain_floor=f); s = SystemV12(model, b)
    with torch.no_grad():
        b.gain_raw.fill_(-1e4); s(x)
    rho = eg.median_ratio(b.diag["bc_add"], b.diag["bc_res"])
    assert rho == pytest.approx(f, rel=1e-5)
    assert eg.o2r_condition_ii(f, 0.02)["guaranteed_by_construction"]
    assert not eg.o2r_condition_ii(f, 0.04)["guaranteed_by_construction"]
    assert eg.workspace_engaged(0.3, 0.02, rho, 0.02)["pass_rho28"]
    s.remove()


def test_basin_switch_reports_small_w_fraction():
    b = build("S1p")
    torch.manual_seed(0)
    r = eg.basin_switch(b, torch.randn(2, 16, D), torch.randn(2, 16, D))
    assert {"F_sw", "F_noise", "frac_small_w", "frac_small_w_xp"} <= set(r) and r["small_w_thr"] == 0.05
    assert 0.0 <= r["frac_small_w"] <= 1.0
    w = torch.tensor([[[0.0, 0.0, 0.0, 0.0], [0.01, -0.04, 0.2, -0.9], [0.06, 0.5, -0.049, 1.0]]])
    assert eg.small_w_fraction(w) == pytest.approx(3 / 8)      # position 0 excluded
    assert eg.workspace_engaged(0.3, 0.02, 0.05, 0.03, frac_small_w=0.4)["frac_small_w"] == 0.4


# ======================= S3', S4', P4, S-full' =======================
H_ = CFG["mon_hidden"]; W_ = CFG["slots"] * CFG["m"]; SMH = CFG["sm_hidden"]


def test_s3p_params_and_no_forward_change():
    model = ToyAttn(); x = ids()
    with torch.no_grad():
        y0 = model(input_ids=x).logits
    b = build("S3p"); s = SystemV12(model, b)
    with torch.no_grad():
        y = s(x).logits
    assert torch.equal(y0, y) and s.n_model_calls == 1
    assert b.conf.shape == x.shape and torch.all((b.conf > 0) & (b.conf < 1))
    assert n_params(b) == (D * H_ + H_) + ((H_ + 2) * H_ + H_) + (H_ + 1)
    s.remove()


def test_s3p_reads_layer_mon_and_output_confidence():
    """c_t depends on the layer-L_mon state and on the logits (max-softmax, entropy)."""
    model = ToyAttn(); x = ids()
    b = build("S3p"); s = SystemV12(model, b)
    with torch.no_grad():
        y = s(x).logits; c1 = b.conf.clone(); h = b.mon_src.clone()
        q, msm = b.monitor_inputs(h, y)
        sm = torch.softmax(y.float(), -1)
        assert torch.allclose(msm, sm.max(-1).values, atol=1e-6)
        assert torch.allclose(q[..., -1], -(sm * sm.clamp_min(1e-30).log()).sum(-1) / math.log(V), atol=1e-5)
        b.mon_in.weight.mul_(5.0); s(x)
    assert not torch.allclose(c1, b.conf)
    s.remove()


def test_s3p_les_prime_uses_own_maxsoftmax():
    model = ToyAttn(); x = ids()
    b = build("S3p", lesion_mon="maxsoftmax"); s = SystemV12(model, b)
    with torch.no_grad():
        y = s(x).logits
    assert torch.allclose(b.conf, torch.softmax(y.float(), -1).max(-1).values, atol=1e-6)
    assert "mon_bce" not in b.aux_losses(y, x)
    s.remove()


def test_shuffle_index_is_per_position_derangement():
    from lcm.architectures.build_v12 import shuffle_index
    idx = shuffle_index(5, 40, seed=3)
    assert idx.shape == (5, 40)
    for t in range(40):
        assert sorted(idx[:, t].tolist()) == list(range(5))          # a permutation of the chunks at position t
        assert all(idx[b, t] != b for b in range(5))                  # no chunk keeps its own row
    assert len({tuple(idx[:, t].tolist()) for t in range(40)}) > 3    # independent per position
    assert torch.equal(idx, shuffle_index(5, 40, seed=3)) and not torch.equal(idx, shuffle_index(5, 40, seed=4))
    assert set(shuffle_index(2, 7, seed=0).flatten().tolist()) == {0, 1} and torch.equal(shuffle_index(2, 7, 0)[:, 0], torch.tensor([1, 0]))
    with pytest.raises(ValueError):
        shuffle_index(1, 5, 0)


def test_s3p_les_shuf_permutes_across_chunks_at_same_position():
    """LES-SHUF (R3): inputs are permuted across chunks WITHIN each position, so position information survives and only
    trial-specific information is cut; confidence still varies; deterministic with a fixed seed."""
    model = ToyAttn(); x = ids(3, 12)
    out = {}
    for les in (None, "shuffle"):
        b = build("S3p", lesion_mon=les, shuf_seed=5); s = SystemV12(model, b)
        with torch.no_grad():
            s(x)
        out[les] = (b.conf.clone(), b.mon_maxsm.clone()); s.remove()
    (c0, m0), (c1, m1) = out[None], out["shuffle"]
    assert torch.allclose(m0.sort(dim=0).values, m1.sort(dim=0).values)        # same set of inputs at every position
    assert torch.allclose(c0.sort(dim=0).values, c1.sort(dim=0).values, atol=1e-6)
    assert not torch.allclose(m0, m1) and not (m0 == m1).any(dim=0).all()
    assert torch.allclose(m0.mean(0), m1.mean(0), atol=1e-6)                   # per-position mean (position information) kept
    assert eg.confidence_variance(c1) > 0
    b = build("S3p", lesion_mon="shuffle", shuf_seed=5); s = SystemV12(model, b)
    with torch.no_grad():
        s(x)
    assert torch.equal(b.conf, c1)                                             # fixed seed: deterministic
    with torch.no_grad():
        with pytest.raises(ValueError):
            s(x[:1])                                                           # a single chunk cannot be shuffled across chunks
    s.remove()


def test_s3p_bce_trains_monitor():
    model = ToyAttn(); x = ids()
    b = build("S3p"); s = SystemV12(model, b)
    y = s(x).logits
    aux = b.aux_losses(y, x)
    assert set(aux) == {"mon_bce"}
    aux["mon_bce"].backward()
    for p in (b.mon_in.weight, b.mon_h.weight, b.mon_out.weight):
        assert p.grad is not None and p.grad.abs().sum() > 0
    s.remove()


def test_s4p_self_model_and_m5a_error():
    model = ToyAttn(); x = ids(2, 10)
    with torch.no_grad():
        y0 = model(input_ids=x).logits
    b = build("S4p"); s = SystemV12(model, b)
    y = s(x).logits
    assert not torch.allclose(y0, y)                                  # S4' broadcasts (v1.0 behaviour)
    assert b.preds.shape == (2, 10, W_) and b.ent_pred.shape == (2, 10)
    e = b.self_pred_error()
    assert e.shape == (2, 10) and torch.isnan(e[:, 0]).all() and torch.isfinite(e[:, 1:]).all()
    aux = b.aux_losses(y, x)
    assert set(aux) == {"self_mse", "ent_mse"}
    sum(aux.values()).backward()
    assert b.sm1.weight.grad.abs().sum() > 0 and b.sm_proj.weight.grad.abs().sum() > 0
    assert n_params(b) == (D * W_ + W_) + W_ * D + NB + (W_ * SMH + SMH) + (SMH * W_ + W_) + (W_ + 1)
    s.remove()


def test_p4_posthoc_predictor_same_size_never_changes_forward():
    model = ToyAttn(); x = ids(2, 10)
    assert n_params(build("P4")) == n_params(build("S4p"))
    with torch.no_grad():
        y0 = model(input_ids=x).logits
    b = build("P4"); s = SystemV12(model, b)
    with torch.no_grad():
        y = s(x).logits
    assert torch.equal(y0, y) and b.b is None
    assert torch.isfinite(b.self_pred_error()[:, 1:]).all()
    s.remove()


def test_sfull_combines_components_param_count():
    sf, s1, s2, s3, s4 = build("Sfull"), build("S1p"), build("S2"), build("S3p"), build("S4p")
    mon_ws = (D * H_ + H_) + ((H_ + 2 + W_) * H_ + H_) + (H_ + 1)
    selfm_ws = (W_ * SMH + SMH) + (SMH * W_ + W_) + (W_ + 1) + W_ * W_
    assert n_params(sf) == n_params(s1) + n_params(s2) + mon_ws + selfm_ws
    for name in ("cand", "write", "gain_raw", "a", "U", "V", "fb1", "fb2", "mon_in", "mon_h", "mon_out", "sm1", "sm2", "ent", "sm_feed"):
        assert hasattr(sf, name), name
    assert not hasattr(sf, "sm_proj") and not hasattr(sf, "sm_gain")
    assert sf.cfg.write_mode == "rel" and sf.cfg.ws and sf.cfg.rec and sf.cfg.mon and sf.cfg.selfm


def test_sfull_two_passes_pass1_is_plain_model_and_full_depth():
    model = ToyAttn(); x = ids()
    with torch.no_grad():
        y0 = model(input_ids=x).logits
    b = build("Sfull"); s = SystemV12(model, b, "Sfull")
    with torch.no_grad():
        y = s(x).logits
    assert s.n_model_calls == 2
    assert torch.equal(b.logits_p1, y0)                                # pass 1 = frozen model, run to the end
    assert b.fb_src is not None and b.mon_src is not None
    assert not torch.allclose(y, y0)
    for k in ("fb_add", "fb_res", "bc_add", "bc_res"):
        assert b.diag[k].shape == x.shape
    assert b.conf.shape == x.shape and b.preds.shape == (2, 12, W_)
    r = b.diag["bc_add"] / b.diag["bc_res"]
    assert torch.allclose(r, b.gains()[0].detach().expand_as(r), rtol=1e-5)     # O2r in S-full' too
    s.remove()


def test_sfull_les_r_and_les_prime_and_c11():
    model = ToyAttn(); x = ids()
    b = build("Sfull", rec_off=True); s = SystemV12(model, b)
    with torch.no_grad():
        s(x)
    assert s.n_model_calls == 2 and "fb_add" not in b.diag and b.conf is not None   # pass 1 still runs for the monitor
    s.remove()
    with torch.no_grad():
        y0 = model(input_ids=x).logits
    b = build("Sfull", lesion_mon="maxsoftmax"); s = SystemV12(model, b)
    with torch.no_grad():
        s(x)
    assert torch.allclose(b.conf, torch.softmax(y0.float(), -1).max(-1).values, atol=1e-6)
    s.remove()
    b = build("Sfull", carry=False); s = SystemV12(model, b)
    with torch.no_grad():
        s(x)
    assert torch.isfinite(b.wstates).all()
    s.remove()


def test_sfull_monitor_gates_workspace_and_selfmodel_feeds_it():
    model = ToyAttn(); x = ids()
    b = build("Sfull"); s = SystemV12(model, b)
    with torch.no_grad():
        s(x); w1 = b.wstates.clone()
        b.mon_out.bias.add_(-20.0)                                     # c_t -> 0: workspace input closed
        s(x); w2 = b.wstates.clone()
        b.mon_out.bias.add_(20.0)
        b.sm_feed.weight.normal_(0, 1.0)
        s(x); w3 = b.wstates.clone()
    assert not torch.allclose(w1, w2) and not torch.allclose(w1, w3)
    s.remove()


def test_sfull_is_causal():
    """Changing the last token changes nothing at earlier positions (no leak through pass 1 or the monitor)."""
    model = ToyAttn(); x = ids(1, 12, seed=11); x2 = x.clone(); x2[0, -1] = (x2[0, -1] + 3) % (V - 1) + 1
    b = build("Sfull"); s = SystemV12(model, b)
    with torch.no_grad():
        y = s(x).logits; c = b.conf.clone(); w = b.wstates.clone()
        y2 = s(x2).logits
    assert torch.allclose(y[0, :-1], y2[0, :-1], atol=1e-6)
    assert torch.allclose(c[0, :-1], b.conf[0, :-1], atol=1e-6) and torch.allclose(w[0, :-1], b.wstates[0, :-1], atol=1e-6)
    s.remove()


def test_sfull_gradients_reach_every_component():
    model = ToyAttn(); x = ids()
    b = build("Sfull"); s = SystemV12(model, b)
    y = s(x).logits
    loss = F.cross_entropy(y[:, :-1].reshape(-1, V), x[:, 1:].reshape(-1)) + sum(b.aux_losses(y, x).values())
    loss.backward()
    for nm in ("gain_raw", "a", "V", "theta", "sustain_logit", "write", "fb1", "fb2", "mon_in", "mon_out", "sm1", "sm_feed"):
        p = getattr(b, nm)
        p = p.weight if isinstance(p, nn.Module) else p
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0, nm
    s.remove()


def test_new_kinds_validate_layers():
    model = ToyAttn()
    with pytest.raises(ValueError):
        SystemV12(model, build("S3p", L_mon=NL + 3))
