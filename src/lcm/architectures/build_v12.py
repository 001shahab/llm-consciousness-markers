"""v1.2 builds (PROTOCOL_v1.2_DRAFT.md section 4, CALIBRATION_PILOT_v1.2.md sections 2, 5, 8). DRAFT, NOT FROZEN.

New file. build.py, run_battery.py and train_build.py are unchanged. Imports only rms / StopForward / hook helpers from
build.py and hooks.py.

Systems (kind):
  * "S1p"  : S1' global workspace. A = a*I + U V^T (rank r), floored broadcast gains g_l = f + softplus(raw_l).
             Broadcast normalisation (write_mode):
               - "rel" = O2r, DEFAULT (revision R2, 2026-12-16): add_l,t = g_l * (||h_l,t|| / sqrt(d)) * rms(b_t), where
                 rms(b_t) = b_t / sqrt(mean_d(b_t^2) + eps), eps = O2_EPS = 1e-12, and h_l,t is the layer-l output at
                 position t before the add. ||h_l,t|| is DETACHED (the gain cannot be gamed by inflating the residual).
                 Identity: ||add_l,t|| / ||h_l,t|| = g_l * sqrt(ms_t / (ms_t + eps)), ms_t = mean_d(b_t^2); so the ratio is
                 g_l exactly in the limit eps -> 0, and within a relative 1e-6 of g_l whenever RMS(b_t) >= 1e-3.
                 Initial gain g(0) = 2f (gain_init=None), so f = 0 (no-floor reference) needs an explicit gain_init.
                 Floor grid: f in {1, 1.5, 2} x rho_min(28), rho_min from the S0 pilot (kept symbolic here).
               - "rms" = O2 (absolute, R1): add = g_l * rms(b_t), size g_l * sqrt(d). REFERENCE MODE ONLY. g(0) = 1/nb.
               - "raw" = O1 (floor on the gain only): add = g_l * b_t. REFERENCE MODE ONLY. g(0) = 1/nb.
  * "C10"  : linear workspace. Same parameters as S1', but A is not used (A = 0), one tanh step, carry off.
  * "S2"   : recurrence, as v1.0 S2 (pass 1 stops after L_hi; FB(rms(h_L_hi)) added to the L_lo output in pass 2).
             rec_off=True gives LES-R (single pass, no feedback).
  * "C8"   : same-site feedforward adapter, fb1/fb2 shapes as S2 (identical parameter count), reads rms(h_L_lo) of the same
             (single) pass. c8_kappa is the test-time strength-match constant (whole added vector, bias included).
  * "C9"   : made by make_c9() (S2 with untrained FB, fb2.weight rescaled to the trained norm, v1.0 C2 recipe).
  * "S3p"  : S3' monitor (draft 4.3). Reads rms(h_L_mon) (layer 35 in Gemma), the system's own max-softmax and entropy
             (entropy divided by log V) of the same forward pass, and (in S-full') the workspace state. Outputs c_t.
             Target: top-1 correctness (BCE). Standalone it does not change the forward pass.
             lesion_mon="maxsoftmax" = LES' (c_t := the max-softmax the monitor receives); lesion_mon="shuffle" = LES-SHUF
             (the monitor's external inputs permuted across chunks at the same position, a derangement per position, fixed seed; R3).
  * "S4p"  : S4' self-model, as v1.0 S4 (draft 4.4 changes the measures, not the module): standalone r_t = tanh(sm_proj(rms(x))),
             prediction of r_(t+1) by sm1/sm2, entropy head, broadcast sm_write(pred) with a plain learned gain (v1.0 behaviour).
             self_pred_error() gives the per-position self-prediction error used by M5a.
  * "P4"   : post-hoc predictor control for M5a: S4' with the broadcast permanently off, so it is trained on S0 states with
             the same objective (draft 4.4) and never changes the forward pass.
  * "Sfull": S-full' = S1' + S2 + S3' + S4' (draft section 6). Two passes: pass 1 is the plain frozen model run to the END
             (no adapter active, no grad), giving fb_src = h_L_hi for S2 and the monitor's inputs (h_L_mon, max-softmax,
             entropy of pass 1). Pass 2: workspace loop at the read point with u_t gated by the monitor's c_t (computed from
             the pass-1 inputs and w_(t-1), as v1.0) and fed by the self-model (sm_feed(pred_(t-1)), as v1.0); FB added at
             L_lo; O2r broadcast at L_b..NL-1. rec_off=True gives S-full' with LES-R (pass 1 still runs for the monitor).
             The monitor does NOT scale the broadcast (draft section 8 item 6).
  * C11 is S1' (or S-full') with carry=False at test.

Segment-break arm: segment_break_mask(brk) (same dict form as build.local_window_mask); in S1' the workspace carry crossing
from position brk-1 to brk is the only cross-break path; it can pass a capacity operator (k_cap) or be cut (carry_cut).

Diagnostics (detached, [B, T]): diag["bc_add"], diag["bc_res"] at L_b (first broadcast layer; h before the add), and
diag["bc_add@l"], diag["bc_res@l"] at every broadcast layer l; diag["fb_add"], diag["fb_res"] at L_lo for S2, C8, S-full'.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
import copy
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from .build import rms, StopForward
from ..hooks import find_decoder_layers

KINDS = ("S1p", "C10", "S2", "C8", "S3p", "S4p", "P4", "Sfull")
WRITE_MODES = ("rel", "rms", "raw")          # O2r (default), O2 (reference), O1 (reference)
REFERENCE_WRITE_MODES = ("rms", "raw")
MON_LESIONS = (None, "maxsoftmax", "shuffle")
# eps of the O2 / O2r normalisation. build.rms uses 1e-6, which would let a write matrix that shrinks to an output RMS near
# 1e-3 shrink the broadcast again (found by a unit test); 1e-12 keeps the normalisation scale-free down to an RMS of ~1e-6.
O2_EPS = 1e-12


def inv_softplus(y: float) -> float:
    return y + math.log(-math.expm1(-y))


def shuffle_index(B: int, T: int, seed: int) -> torch.Tensor:
    """LES-SHUF source index [B, T]: for each position t an independent derangement of the B chunks (no chunk keeps its own
    row), fixed by the seed. Column t is a permutation of 0..B-1, so the set of inputs at every position is unchanged."""
    if B < 2:
        raise ValueError("LES-SHUF permutes across chunks and needs a batch of at least 2 chunks")
    g = torch.Generator().manual_seed(int(seed))
    cols = []
    for _ in range(T):
        pi = torch.randperm(B, generator=g)                 # pi[r] = chunk at rank r
        s = int(torch.randint(1, B, (1,), generator=g))     # cyclic shift 1..B-1 => no fixed point
        inv = torch.empty(B, dtype=torch.long); inv[pi] = torch.arange(B)
        cols.append(pi[(inv + s) % B])
    return torch.stack(cols, 1)


def broadcast_add(h, b, g, mode: str, eps: float = O2_EPS):
    """The vector added to a broadcast layer's output.
    h: that layer's output before the add ([..., T, d]); b: raw write output [B, T, d] (float); g: scalar gain.
      raw (O1): g * b
      rms (O2): g * rms(b)                                  -> ||add|| = g sqrt(d) (absolute)
      rel (O2r): g * (||h|| / sqrt(d)) * rms(b), ||h|| detached -> ||add|| / ||h|| = g (relative)"""
    if mode == "raw":
        return g * b
    bn = b * torch.rsqrt(b.pow(2).mean(-1, keepdim=True) + eps)
    if mode == "rms":
        return g * bn
    if mode == "rel":
        scale = h.detach().float().norm(dim=-1, keepdim=True) / math.sqrt(h.shape[-1])
        return g * scale * bn
    raise ValueError(f"unknown write_mode {mode}")


@dataclass
class V12Config:
    kind: str = "S1p"
    L_r: int = 14
    L_b: int = 28
    L_lo: int = 12
    L_hi: int = 20
    L_mon: int = 35            # S3' monitor read layer (draft 4.3: layer 35, late, near the output)
    n_cand: int = 16
    m: int = 64
    k_sel: int = 4
    slots: int = 8
    n_iter: int = 4
    rank: int = 8              # low-rank cross-slot coupling of A
    a_init: float = 2.0        # A(0) = a_init * I, as v1.0 (bistable regime at init)
    theta_init: float = 0.3
    sustain_init: float = 2.0
    gain_floor: float = 0.0    # floor f. Under O2r: f = k x rho_min(28), k in {1, 1.5, 2} (S0 pilot). O2/O1: absolute.
    gain_init: float | None = None   # None -> 2f under O2r, 1/nb under O2/O1
    write_mode: str = "rel"    # "rel" = O2r (default, R2), "rms" = O2, "raw" = O1 (reference modes)
    fb_hidden: int = 256
    mon_hidden: int = 128
    sm_hidden: int = 256
    # test-time switches (no retraining)
    carry: bool = True         # False = C11 (no sustain)
    broadcast: bool = True     # False = broadcast-off (M2')
    rec_off: bool = False      # True = LES-R
    c8_kappa: float = 1.0      # C8 strength-match rescale
    carry_cut: bool = False    # segment-break arm lesion: w reset to 0 across the break
    k_cap: int | None = None   # segment-break arm capacity operator (None = no limit)
    lesion_mon: str | None = None   # None, "maxsoftmax" (LES'), "shuffle" (LES-SHUF)
    shuf_seed: int = 0         # fixed permutation seed per instance for LES-SHUF
    # R10 / P1b (docs/R10_P1b_PREREG.md): centre the candidate mixture before inp, u = inp(m - mu_hat). Default off:
    # with centre_mixture=False no buffer is registered and the forward path is unchanged (bit-identical to before R10).
    centre_mixture: bool = False
    mix_beta: float = 0.01     # EMA weight on the new micro-batch

    @property
    def W(self):
        return self.slots * self.m

    @property
    def ws(self):
        return self.kind in ("S1p", "C10", "Sfull")

    @property
    def rec(self):
        return self.kind in ("S2", "Sfull")

    @property
    def mon(self):
        return self.kind in ("S3p", "Sfull")

    @property
    def selfm(self):
        return self.kind in ("S4p", "P4", "Sfull")

    @property
    def fb(self):
        return self.kind in ("S2", "C8", "Sfull")


class BuildV12(nn.Module):
    def __init__(self, cfg: V12Config, d: int, n_layers: int):
        super().__init__()
        if cfg.kind not in KINDS:
            raise ValueError(f"unknown kind {cfg.kind}")
        if cfg.write_mode not in WRITE_MODES:
            raise ValueError(f"unknown write_mode {cfg.write_mode}")
        if cfg.lesion_mon not in MON_LESIONS:
            raise ValueError(f"unknown lesion_mon {cfg.lesion_mon}")
        self.cfg, self.d, self.NL = cfg, d, n_layers
        W, m = cfg.W, cfg.m
        nb = n_layers - cfg.L_b
        self.nb = nb
        if cfg.ws:
            f = float(cfg.gain_floor)
            if f < 0:
                raise ValueError("gain_floor must be >= 0")
            if cfg.write_mode == "rel":
                g0 = 2.0 * f if cfg.gain_init is None else float(cfg.gain_init)
                if not g0 > f:
                    raise ValueError("O2r needs gain_init > gain_floor; gain_init defaults to 2f, so the f = 0 no-floor "
                                     "reference needs an explicit gain_init")
            else:
                g0 = 1.0 / nb if cfg.gain_init is None else float(cfg.gain_init)
                if not (0.0 <= f < g0):
                    raise ValueError("gain_floor must satisfy 0 <= f < g(0) (= 1/nb by default) under O2/O1")
            self.g_init = g0
            self.register_buffer("floor", torch.tensor(f))
            self.gain_raw = nn.Parameter(torch.full((nb,), inv_softplus(g0 - f)))
            self.cand = nn.Linear(d, cfg.n_cand * m, bias=False)
            self.sal = nn.Linear(m, 1)
            self.inp = nn.Linear(m, W)
            if cfg.centre_mixture:
                # R10: detached causal EMA of m (training), replaced after training by the frozen fit-subset mean.
                self.register_buffer("mix_mean", torch.zeros(cfg.m))
                self.register_buffer("mix_count", torch.zeros((), dtype=torch.long))
                self.register_buffer("mix_frozen", torch.zeros((), dtype=torch.bool))
                self.register_buffer("mix_frozen_value", torch.zeros(cfg.m))
                self._mix_pending = None      # detached mean of m of the current training micro-batch
                self.mix_last_offset = None   # offset used by the last forward (for tests / logging)
            # A = a*I + U V^T. V starts at 0 so A(0) = a_init*I exactly; U random so V receives gradient.
            self.a = nn.Parameter(torch.tensor(float(cfg.a_init)))
            self.U = nn.Parameter(torch.randn(W, cfg.rank) * (0.1 / math.sqrt(W)))
            self.V = nn.Parameter(torch.zeros(W, cfg.rank))
            self.theta = nn.Parameter(torch.full((W,), float(cfg.theta_init)))
            self.sustain_logit = nn.Parameter(torch.tensor(float(cfg.sustain_init)))
            self.write = nn.Linear(W, d, bias=False)
            nn.init.normal_(self.write.weight, std=1e-3)
        if cfg.fb:
            self.fb1 = nn.Linear(d, cfg.fb_hidden)
            self.fb2 = nn.Linear(cfg.fb_hidden, d)
            nn.init.normal_(self.fb2.weight, std=1e-3); nn.init.zeros_(self.fb2.bias)
        if cfg.mon:
            H = cfg.mon_hidden
            self.mon_in = nn.Linear(d, H)
            self.mon_h = nn.Linear(H + 2 + (W if cfg.ws else 0), H)
            self.mon_out = nn.Linear(H, 1)
        if cfg.selfm:
            if not cfg.ws:
                self.sm_proj = nn.Linear(d, W)
                self.sm_write = nn.Linear(W, d, bias=False)
                nn.init.normal_(self.sm_write.weight, std=1e-3)
                self.sm_gain = nn.Parameter(torch.full((nb,), 1.0 / nb))   # v1.0 S4 gain (plain, init 1/nb)
            self.sm1 = nn.Linear(W, cfg.sm_hidden)
            self.sm2 = nn.Linear(cfg.sm_hidden, W)
            self.ent = nn.Linear(W, 1)
            if cfg.ws:
                self.sm_feed = nn.Linear(W, W, bias=False)
                nn.init.normal_(self.sm_feed.weight, std=1e-3)
        self.brk = None            # LongTensor [B] (segment-break arm), set via set_break()
        self.clear()

    # ---- parameter groups (separate lr for the ignition parameters, draft 4.2 point 1) ----
    def ignition_parameters(self):
        return [self.a, self.U, self.V, self.theta, self.sustain_logit] if self.cfg.ws else []

    def other_parameters(self):
        ids = {id(p) for p in self.ignition_parameters()}
        return [p for p in self.parameters() if id(p) not in ids]

    def gains(self):
        return self.floor + F.softplus(self.gain_raw)

    def A(self):
        return self.a * torch.eye(self.cfg.W, device=self.a.device) + self.U @ self.V.T

    # ---------------- R10 / P1b: causal mixture centring (docs/R10_P1b_PREREG.md section 2) ----------------
    def mix_offset(self, mix):
        """Offset subtracted from the candidate mixture. Training: mu_hat_(k-1) (causal, zero for k = 1), and the detached mean
        of this micro-batch is stored for the update after backward. Evaluation: the frozen refitted mu. No gradient flows."""
        if self.training and not bool(self.mix_frozen):
            c = int(self.mix_count)
            off = torch.zeros_like(self.mix_mean) if c == 0 else self.mix_mean / (1.0 - (1.0 - self.cfg.mix_beta) ** c)
            self._mix_pending = mix.detach()[:, 1:].reshape(-1, mix.shape[-1]).mean(0).float()
        else:
            if not bool(self.mix_frozen):
                raise RuntimeError("R10: evaluation requires the frozen refitted mu (call freeze_mix first)")
            off = self.mix_frozen_value
        off = off.to(mix.dtype)
        self.mix_last_offset = off.detach().clone()
        return off

    @torch.no_grad()
    def mix_ema_update(self):
        """One detached EMA update from the stored micro-batch mean; call once after each training micro-batch's backward."""
        if not getattr(self.cfg, "centre_mixture", False) or self._mix_pending is None:
            raise RuntimeError("R10: no pending micro-batch mean to update from")
        if bool(self.mix_frozen):
            raise RuntimeError("R10: mu is frozen; no EMA update allowed")
        b = self.cfg.mix_beta
        self.mix_mean.mul_(1.0 - b).add_(b * self._mix_pending.to(self.mix_mean.dtype))
        self.mix_count.add_(1)
        self._mix_pending = None
        return int(self.mix_count)

    @torch.no_grad()
    def freeze_mix(self, mu):
        """Replace the EMA by the refitted mu and freeze it (evaluation uses this fixed value)."""
        self.mix_frozen_value.copy_(mu.detach().to(self.mix_frozen_value.dtype).reshape(-1))
        self.mix_frozen.fill_(True)
        self._mix_pending = None

    def clear(self):
        self.b = None; self.wstates = None; self.fb_src = None; self.diag = {}
        self.conf = None; self.preds = None; self.ent_pred = None; self.sm_state = None
        self.mon_src = None; self.logits_p1 = None; self.mon_maxsm = None

    def _capacity(self, w):
        k = self.cfg.k_cap
        if k is None or k >= self.cfg.slots:
            return w
        B = w.shape[0]
        ws = w.view(B, self.cfg.slots, self.cfg.m)
        score = ws.abs().mean(-1)
        top = score.topk(k, dim=-1).indices
        keep = torch.zeros_like(score).scatter(-1, top, 1.0)
        return (ws * keep.unsqueeze(-1)).view(B, -1)

    # ---------------- S3' monitor ----------------
    @staticmethod
    def output_confidence(logits):
        """(max-softmax, entropy / log V) per position, float, no grad: [B, T] each."""
        with torch.no_grad():
            lp = torch.log_softmax(logits.float(), -1)
            p = lp.exp()
            ent = -(p * lp).sum(-1) / math.log(logits.shape[-1])
            return p.max(-1).values, ent

    def monitor_inputs(self, h_mon, logits):
        """External monitor inputs [B, T, H + 2]: gelu(mon_in(rms(h_L_mon))), max-softmax, normalised entropy.
        Under LES-SHUF (decision R3, point 14) the rows are permuted ACROSS CHUNKS AT THE SAME POSITION: for every position t an
        independent permutation of the batch with no fixed point (a derangement), from a fixed seed. Position information is kept
        (confidence depends strongly on position); only the trial-specific information is cut. Needs a batch of >= 2 chunks."""
        msm, ent = self.output_confidence(logits)
        q = torch.cat([F.gelu(self.mon_in(rms(h_mon.float()))), msm.unsqueeze(-1), ent.unsqueeze(-1)], -1)
        if self.cfg.lesion_mon == "shuffle":
            B, T, k = q.shape
            idx = shuffle_index(B, T, int(self.cfg.shuf_seed)).to(q.device)           # [B, T]: source chunk for (b, t)
            tt = torch.arange(T, device=q.device)[None, :].expand(B, T)
            q = q[idx, tt]
            msm = msm[idx, tt]
        self.mon_maxsm = msm
        return q, msm

    def _mon_conf(self, q, w=None):
        z = q if w is None else torch.cat([q, w], -1)
        return torch.sigmoid(self.mon_out(F.gelu(self.mon_h(z)))).squeeze(-1)

    def monitor_post(self, logits):
        """S3' standalone: c_t from h_L_mon and the logits of the same (only) pass."""
        q, msm = self.monitor_inputs(self.mon_src, logits)
        self.conf = msm if self.cfg.lesion_mon == "maxsoftmax" else self._mon_conf(q)

    # ---------------- computation at the read point ----------------
    def compute(self, x):
        cfg = self.cfg
        if cfg.ws:
            self._compute_ws(x)
        elif cfg.selfm:
            xn = rms(x.float())
            r = torch.tanh(self.sm_proj(xn))
            self.sm_state = r
            self.preds = self.sm2(F.gelu(self.sm1(r)))
            self.ent_pred = self.ent(r).squeeze(-1)
            self.b = self.sm_write(self.preds) if (cfg.broadcast and cfg.kind == "S4p") else None

    def _compute_ws(self, x):
        cfg = self.cfg
        x = x.float()
        xn = rms(x)
        B, T, _ = x.shape
        W, m = cfg.W, cfg.m
        C = self.cand(xn).view(B, T, cfg.n_cand, m)
        s = self.sal(C).squeeze(-1)
        top = s.topk(cfg.k_sel, dim=-1).indices
        mask = torch.full_like(s, float("-inf")).scatter(-1, top, 0.0)
        a = torch.softmax(s + mask, dim=-1)
        mix = (a.unsqueeze(-1) * C).sum(-2)
        if getattr(cfg, "centre_mixture", False):
            mix = mix - self.mix_offset(mix)
        u = self.inp(mix)
        linear = cfg.kind == "C10"
        carry = cfg.carry and not linear
        lam = torch.sigmoid(self.sustain_logit) if carry else torch.zeros((), device=x.device)
        A = None if linear else self.A()
        n_iter = 1 if linear else cfg.n_iter
        brk = self.brk.to(x.device) if self.brk is not None else None
        q = msm = None
        if cfg.mon:
            if self.mon_src is None or self.logits_p1 is None:
                raise RuntimeError("S-full' compute needs the pass-1 monitor inputs; call it through SystemV12")
            q, msm = self.monitor_inputs(self.mon_src, self.logits_p1)
        w = torch.zeros(B, W, device=x.device)
        pred = torch.zeros(B, W, device=x.device)
        ws, confs, preds = [], [], []
        for t in range(T):
            ut = u[:, t]
            if cfg.mon:
                ct = msm[:, t] if cfg.lesion_mon == "maxsoftmax" else self._mon_conf(q[:, t], w)
                ut = ut * ct.unsqueeze(-1)
                confs.append(ct)
            if cfg.selfm:
                ut = ut + self.sm_feed(pred)
            wc = w
            if brk is not None:
                at = (brk == t).view(B, 1)
                if at.any():
                    crossed = torch.zeros_like(w) if cfg.carry_cut else self._capacity(w)
                    wc = torch.where(at, crossed, w)
            z = lam * wc
            for _ in range(n_iter):
                pre = (z @ A.T if A is not None else 0.0) + ut - self.theta
                z = torch.tanh(pre)
            w = z
            ws.append(w)
            if cfg.selfm:
                pred = self.sm2(F.gelu(self.sm1(w)))
                preds.append(pred)
        Wst = torch.stack(ws, 1)
        self.wstates = Wst
        if cfg.mon:
            self.conf = torch.stack(confs, 1)
        if cfg.selfm:
            self.preds = torch.stack(preds, 1)
            self.ent_pred = self.ent(Wst).squeeze(-1)
        b = self.write(Wst)                 # raw write; the normalisation (write_mode) is applied at each broadcast layer
        self.b = b if cfg.broadcast else None

    def broadcast_vec(self, idx: int, h):
        if self.cfg.ws:
            return broadcast_add(h, self.b, self.gains()[idx], self.cfg.write_mode)
        return self.sm_gain[idx] * self.b    # S4' standalone, v1.0 behaviour

    def fb_add(self, src):
        add = self.fb2(F.gelu(self.fb1(rms(src.float()))))
        if self.cfg.kind == "C8" and self.cfg.c8_kappa != 1.0:
            add = add * self.cfg.c8_kappa
        return add

    # ---------------- auxiliary losses (as v1.0 Build.aux_losses) ----------------
    def aux_losses(self, logits, ids):
        out = {}
        cfg = self.cfg
        with torch.no_grad():
            lp = torch.log_softmax(logits[:, :-1].float(), -1)
            correct = (lp.argmax(-1) == ids[:, 1:]).float()
            ent = -(lp.exp() * lp).sum(-1)
        if cfg.mon and self.conf is not None and cfg.lesion_mon is None:
            out["mon_bce"] = F.binary_cross_entropy(self.conf[:, :-1].clamp(1e-5, 1 - 1e-5), correct)
        if cfg.selfm and self.preds is not None:
            tgt = (self.wstates if cfg.ws else self.sm_state).detach()
            out["self_mse"] = F.mse_loss(self.preds[:, :-1], tgt[:, 1:])
            out["ent_mse"] = F.mse_loss(self.ent_pred[:, :-1], ent) / 10.0
        return out

    @torch.no_grad()
    def self_pred_error(self):
        """M5a: per-position self-prediction error e_t = mean_units (pred_(t-1) - state_t)^2, [B, T]; e_0 = NaN."""
        if not self.cfg.selfm or self.preds is None:
            raise RuntimeError("self_pred_error needs an S4'/P4/S-full' forward pass")
        tgt = self.wstates if self.cfg.ws else self.sm_state
        e = (self.preds[:, :-1] - tgt[:, 1:]).pow(2).mean(-1)
        return torch.cat([torch.full_like(e[:, :1], float("nan")), e], 1)


class SystemV12:
    """(frozen model, optional BuildV12). Same calling convention as build.System."""

    def __init__(self, model, build: BuildV12 | None = None, name: str = "S0"):
        self.model, self.build, self.name = model, build, name
        self.lname, self.layers = find_decoder_layers(model)
        self.handles = []
        self.pass1 = False
        self.attn_mask = None
        self.n_model_calls = 0
        if build is not None:
            cfg = build.cfg
            need = {}
            if cfg.ws or cfg.selfm:
                need.update({"L_r + 1": cfg.L_r + 1, "L_b": cfg.L_b})
            if cfg.fb:
                need["L_lo"] = cfg.L_lo
            if cfg.rec:
                need["L_hi"] = cfg.L_hi
            if cfg.mon:
                need["L_mon"] = cfg.L_mon
            for nm, v in need.items():
                if not (0 <= v < len(self.layers)):
                    raise ValueError(f"{nm}={v} outside the model's {len(self.layers)} layers")
            self._install()

    @property
    def two_pass(self):
        c = self.build.cfg if self.build is not None else None
        return c is not None and ((c.rec and not c.rec_off) or (c.mon and c.ws))

    @property
    def full_pass1(self):
        c = self.build.cfg
        return c.mon and c.ws

    @staticmethod
    def _h(out):
        return out[0] if isinstance(out, tuple) else out

    @staticmethod
    def _rep(out, h):
        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h

    def _install(self):
        b, cfg, L = self.build, self.build.cfg, self.layers
        if cfg.ws or cfg.selfm:
            def pre(mod, args, kwargs):
                if self.pass1:
                    return None
                hs = args[0] if args else kwargs["hidden_states"]
                b.compute(hs)
                return None
            self.handles.append(L[cfg.L_r + 1].register_forward_pre_hook(pre, with_kwargs=True))

            def add_b(idx, l):
                def hk(mod, inp, out):
                    if self.pass1 or b.b is None:
                        return out
                    h = self._h(out)
                    add = b.broadcast_vec(idx, h)
                    an, rn = add.norm(dim=-1).detach(), h.float().norm(dim=-1).detach()
                    b.diag[f"bc_add@{l}"], b.diag[f"bc_res@{l}"] = an, rn
                    if l == cfg.L_b:
                        b.diag["bc_add"], b.diag["bc_res"] = an, rn
                    return self._rep(out, h + add.to(h.dtype))
                return hk
            for i, l in enumerate(range(cfg.L_b, b.NL)):
                self.handles.append(L[l].register_forward_hook(add_b(i, l)))
        if self.two_pass:
            full = self.full_pass1
            if cfg.rec and not cfg.rec_off:
                def grab(mod, inp, out):
                    if self.pass1:
                        b.fb_src = self._h(out).detach()
                        if not full:
                            raise StopForward()
                    return out
                self.handles.append(L[cfg.L_hi].register_forward_hook(grab))
            if cfg.mon and cfg.ws:
                def grab_mon(mod, inp, out):
                    if self.pass1:
                        b.mon_src = self._h(out).detach()
                    return out
                self.handles.append(L[cfg.L_mon].register_forward_hook(grab_mon))
        if cfg.rec and not cfg.rec_off:
            def fb(mod, inp, out):
                if self.pass1 or b.fb_src is None:
                    return out
                h = self._h(out)
                add = b.fb_add(b.fb_src)
                b.diag["fb_add"] = add.norm(dim=-1).detach(); b.diag["fb_res"] = h.float().norm(dim=-1).detach()
                return self._rep(out, h + add.to(h.dtype))
            self.handles.append(L[cfg.L_lo].register_forward_hook(fb))
        elif cfg.kind == "C8":
            def ff(mod, inp, out):
                h = self._h(out)
                add = b.fb_add(h.detach())
                b.diag["fb_add"] = add.norm(dim=-1).detach(); b.diag["fb_res"] = h.float().norm(dim=-1).detach()
                return self._rep(out, h + add.to(h.dtype))
            self.handles.append(L[cfg.L_lo].register_forward_hook(ff))
        if cfg.mon and not cfg.ws:
            def grab_mon1(mod, inp, out):
                b.mon_src = self._h(out)
                return out
            self.handles.append(L[cfg.L_mon].register_forward_hook(grab_mon1))

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []

    def set_break(self, brk):
        """Segment-break arm: brk = LongTensor [B] (first position of segment B) or None."""
        if brk is None:
            self.attn_mask = None
            if self.build is not None:
                self.build.brk = None
            return
        brk = torch.as_tensor(brk, dtype=torch.long)
        self.attn_mask = segment_break_mask(brk)
        if self.build is not None:
            self.build.brk = brk

    def _call(self, input_ids, kw):
        self.n_model_calls += 1
        return self.model(input_ids=input_ids, **kw)

    def __call__(self, input_ids, **kw):
        if self.attn_mask is not None:
            kw = {**kw, "attention_mask": self.attn_mask(input_ids)}
        kw.setdefault("use_cache", False)
        b = self.build
        if b is not None:
            b.clear()
            if self.two_pass:
                self.pass1 = True
                try:
                    with torch.no_grad():
                        o1 = self._call(input_ids, kw)
                    if self.full_pass1:
                        b.logits_p1 = o1.logits.detach()
                except StopForward:
                    pass
                finally:
                    self.pass1 = False
        out = self._call(input_ids, kw)
        if b is not None and b.cfg.mon and not b.cfg.ws:
            b.monitor_post(out.logits)
        return out


def segment_break_allowed(T: int, brk: torch.Tensor) -> torch.Tensor:
    """Bool [B, T, T]: allowed[b, i, j] iff j <= i and (seg(i) == seg(j) or j == 0); seg(t) = t >= brk[b]."""
    brk = torch.as_tensor(brk, dtype=torch.long).view(-1)
    i = torch.arange(T, device=brk.device)
    causal = i[None, :] <= i[:, None]
    seg = (i[None, :] >= brk[:, None])                       # [B, T]
    same = seg[:, :, None] == seg[:, None, :]
    bos = torch.zeros(T, dtype=torch.bool, device=brk.device); bos[0] = True
    return causal[None] & (same | bos[None, None, :])


def segment_break_mask(brk):
    """Dict mask for Gemma 4 (same form as build.local_window_mask); brk per example."""
    brk = torch.as_tensor(brk, dtype=torch.long).view(-1)

    def mk(input_ids):
        B, T = input_ids.shape
        bb = brk.to(input_ids.device)
        if bb.numel() == 1 and B > 1:
            bb = bb.expand(B)
        m = segment_break_allowed(T, bb)[:, None]
        return {"full_attention": m, "sliding_attention": m}
    return mk


def n_params(module):
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def make_build_v12(kind: str, d: int, n_layers: int, **overrides) -> BuildV12:
    return BuildV12(V12Config(kind=kind, **overrides), d, n_layers)


def make_c9(trained_s2: BuildV12, seed: int) -> BuildV12:
    """C9: S2 architecture with untrained FB weights; fb2.weight rescaled to the trained fb2 norm (v1.0 C2 recipe)."""
    if trained_s2.cfg.kind != "S2":
        raise ValueError("C9 is made from a trained S2")
    torch.manual_seed(1000 + seed)
    b = BuildV12(copy.deepcopy(trained_s2.cfg), trained_s2.d, trained_s2.NL).to(trained_s2.fb2.weight.device)
    with torch.no_grad():
        b.fb2.weight.mul_(trained_s2.fb2.weight.norm() / b.fb2.weight.norm())
    return b.eval()


def config_dict(b: BuildV12) -> dict:
    return asdict(b.cfg)
