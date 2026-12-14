"""S1-S4, S-full and C1 adapters on a frozen decoder LM (PROTOCOL.md section 3).

All modules are installed with hooks; the frozen base is never modified (except C5 fake-quantisation).
  * read point : forward-pre-hook on layer L_r+1 (sees layer L_r output after any measurement hook on L_r)
  * write      : forward hooks on layers L_b..NL-1 add gain_l * b_t (broadcast)
  * S2         : two-pass run; pass 1 stops after layer L_hi, pass 2 adds FB(h_{L_hi}) to layer L_lo output
A System wraps (model, Build) and is the only entry point used by training and by the measurement battery.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict, field
import contextlib
import torch
import torch.nn as nn
import torch.nn.functional as F
from ..hooks import find_decoder_layers


class StopForward(Exception):
    pass


def rms(x, eps=1e-6):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


@dataclass
class BuildConfig:
    ws: bool = False        # S1 global workspace
    rec: bool = False       # S2 recurrence
    mon: bool = False       # S3 higher-order monitor
    selfm: bool = False     # S4 self-model
    dense: bool = False     # C1 parameter-matched dense adapter
    L_r: int = 14
    L_b: int = 28
    L_lo: int = 12
    L_hi: int = 20
    n_cand: int = 16
    m: int = 64
    k_sel: int = 4
    slots: int = 8
    n_iter: int = 4
    dense_hidden: int = 1024
    # lesion / control switches (not trained differently)
    carry: bool = True
    broadcast: bool = True
    lesion_mon: bool = False

    @property
    def W(self):
        return self.slots * self.m


SYSTEMS = {
    "S1": dict(ws=True),
    "S2": dict(rec=True),
    "S3": dict(mon=True),
    "S4": dict(selfm=True),
    "Sfull": dict(ws=True, rec=True, mon=True, selfm=True),
    "C1": dict(dense=True),
}


class Build(nn.Module):
    def __init__(self, cfg: BuildConfig, d: int, n_layers: int):
        super().__init__()
        self.cfg, self.d, self.NL = cfg, d, n_layers
        W, m = cfg.W, cfg.m
        nb = n_layers - cfg.L_b
        if cfg.ws or cfg.dense or (cfg.selfm and not cfg.ws):
            self.gain = nn.Parameter(torch.full((nb,), 1.0 / nb))
        if cfg.ws:
            self.cand = nn.Linear(d, cfg.n_cand * m, bias=False)
            self.sal = nn.Linear(m, 1)
            self.inp = nn.Linear(m, W)
            self.A = nn.Parameter(torch.eye(W) * 2.0)            # self-excitation (bistable regime at init)
            self.theta = nn.Parameter(torch.full((W,), 0.3))
            self.sustain_logit = nn.Parameter(torch.tensor(2.0))  # sigmoid(2) ~ 0.88 carry-over across positions
            self.write = nn.Linear(W, d, bias=False)
            nn.init.normal_(self.write.weight, std=1e-3)
        if cfg.rec:
            self.fb1 = nn.Linear(d, 256)
            self.fb2 = nn.Linear(256, d)
            nn.init.normal_(self.fb2.weight, std=1e-3); nn.init.zeros_(self.fb2.bias)
        if cfg.mon:
            self.mon_in = nn.Linear(d, 128)
            self.mon_h = nn.Linear(128 + (W if cfg.ws else 0), 128)
            self.mon_out = nn.Linear(128, 1)
            self.register_buffer("conf_mean", torch.tensor(0.5))
        if cfg.selfm:
            if not cfg.ws:
                self.sm_proj = nn.Linear(d, W)
                self.sm_write = nn.Linear(W, d, bias=False)
                nn.init.normal_(self.sm_write.weight, std=1e-3)
            self.sm1 = nn.Linear(W, 256)
            self.sm2 = nn.Linear(256, W)
            self.ent = nn.Linear(W, 1)
            if cfg.ws:
                self.sm_feed = nn.Linear(W, W, bias=False)
                nn.init.normal_(self.sm_feed.weight, std=1e-3)
        if cfg.dense:
            self.dn1 = nn.Linear(d, cfg.dense_hidden)
            self.dn2 = nn.Linear(cfg.dense_hidden, d)
            nn.init.normal_(self.dn2.weight, std=1e-3); nn.init.zeros_(self.dn2.bias)
        self.clear()

    def clear(self):
        self.b = None; self.conf = None; self.wstates = None; self.preds = None; self.ent_pred = None
        self.fb_src = None; self.sm_state = None; self.write_norm = None

    # ---------------- core computation at the read point ----------------
    def compute(self, x):
        cfg = self.cfg
        x = x.float()
        xn = rms(x)
        B, T, d = x.shape
        b = None
        if cfg.ws:
            W, m = cfg.W, cfg.m
            C = self.cand(xn).view(B, T, cfg.n_cand, m)
            s = self.sal(C).squeeze(-1)
            top = s.topk(cfg.k_sel, dim=-1).indices
            mask = torch.full_like(s, float("-inf")).scatter(-1, top, 0.0)
            a = torch.softmax(s + mask, dim=-1)
            u = self.inp((a.unsqueeze(-1) * C).sum(-2))              # [B,T,W]
            q = F.gelu(self.mon_in(xn)) if cfg.mon else None
            lam = torch.sigmoid(self.sustain_logit) if cfg.carry else torch.zeros((), device=x.device)
            w = torch.zeros(B, W, device=x.device)
            pred = torch.zeros(B, W, device=x.device)
            ws, confs, preds = [], [], []
            for t in range(T):
                ut = u[:, t]
                if cfg.mon:
                    ct = torch.sigmoid(self.mon_out(F.gelu(self.mon_h(torch.cat([q[:, t], w], -1)))))
                    if cfg.lesion_mon:
                        ct = self.conf_mean.expand_as(ct)
                    ut = ut * ct
                    confs.append(ct)
                if cfg.selfm:
                    ut = ut + self.sm_feed(pred)
                z = lam * w
                for _ in range(cfg.n_iter):
                    z = torch.tanh(z @ self.A.T + ut - self.theta)
                w = z
                ws.append(w)
                if cfg.selfm:
                    pred = self.sm2(F.gelu(self.sm1(w)))
                    preds.append(pred)
            Wst = torch.stack(ws, 1)
            self.wstates = Wst
            if cfg.mon:
                self.conf = torch.stack(confs, 1).squeeze(-1)
            if cfg.selfm:
                self.preds = torch.stack(preds, 1)
                self.ent_pred = self.ent(Wst).squeeze(-1)
            b = self.write(Wst)
        else:
            if cfg.mon:
                q = F.gelu(self.mon_in(xn))
                c = torch.sigmoid(self.mon_out(F.gelu(self.mon_h(q)))).squeeze(-1)
                self.conf = self.conf_mean.expand_as(c) if cfg.lesion_mon else c
            if cfg.selfm:
                r = torch.tanh(self.sm_proj(xn))
                self.sm_state = r
                self.preds = self.sm2(F.gelu(self.sm1(r)))
                self.ent_pred = self.ent(r).squeeze(-1)
                b = self.sm_write(self.preds)
            if cfg.dense:
                b = self.dn2(F.gelu(self.dn1(xn)))
        if b is not None:
            self.write_norm = b.norm(dim=-1).detach()
        self.b = b if cfg.broadcast else None

    def aux_losses(self, logits, ids):
        """S3: BCE(confidence, top-1 correctness); S4: MSE(self-prediction) + MSE(entropy prediction)."""
        out = {}
        cfg = self.cfg
        with torch.no_grad():
            lp = torch.log_softmax(logits[:, :-1].float(), -1)
            correct = (lp.argmax(-1) == ids[:, 1:]).float()
            ent = -(lp.exp() * lp).sum(-1)
        if cfg.mon and self.conf is not None and not cfg.lesion_mon:
            out["mon_bce"] = F.binary_cross_entropy(self.conf[:, :-1].clamp(1e-5, 1 - 1e-5), correct)
        if cfg.selfm and self.preds is not None:
            tgt = (self.wstates if cfg.ws else self.sm_state).detach()
            out["self_mse"] = F.mse_loss(self.preds[:, :-1], tgt[:, 1:])
            out["ent_mse"] = F.mse_loss(self.ent_pred[:, :-1], ent) / 10.0
        return out


class System:
    """(frozen model, optional Build). Call it like the model. Handles hooks and the S2 two-pass run."""

    def __init__(self, model, build: Build | None = None, name: str = "S0"):
        self.model, self.build, self.name = model, build, name
        self.lname, self.layers = find_decoder_layers(model)
        self.handles = []
        self.pass1 = False
        self.attn_mask = None   # optional dict mask (C4)
        if build is not None:
            self._install()

    def _install(self):
        cfg, b = self.build.cfg, self.build
        L = self.layers

        def pre(mod, args, kwargs):
            if self.pass1:
                return None
            hs = args[0] if args else kwargs["hidden_states"]
            b.compute(hs)
            return None
        if cfg.ws or cfg.mon or cfg.selfm or cfg.dense:
            self.handles.append(L[cfg.L_r + 1].register_forward_pre_hook(pre, with_kwargs=True))

        def add_b(idx):
            def hk(mod, inp, out):
                if self.pass1 or b.b is None:
                    return out
                h = out[0] if isinstance(out, tuple) else out
                h = h + (b.gain[idx] * b.b).to(h.dtype)
                return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
            return hk
        if cfg.ws or cfg.dense or (cfg.selfm and not cfg.ws):
            for i, l in enumerate(range(cfg.L_b, self.build.NL)):
                self.handles.append(L[l].register_forward_hook(add_b(i)))

        if cfg.rec:
            def grab(mod, inp, out):
                if self.pass1:
                    h = out[0] if isinstance(out, tuple) else out
                    b.fb_src = h.detach()
                    raise StopForward()
                return out
            self.handles.append(L[cfg.L_hi].register_forward_hook(grab))

            def fb(mod, inp, out):
                if self.pass1 or b.fb_src is None:
                    return out
                h = out[0] if isinstance(out, tuple) else out
                add = b.fb2(F.gelu(b.fb1(rms(b.fb_src.float()))))
                h = h + add.to(h.dtype)
                return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
            self.handles.append(L[cfg.L_lo].register_forward_hook(fb))

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []

    def __call__(self, input_ids, **kw):
        if self.attn_mask is not None:
            kw = {**kw, "attention_mask": self.attn_mask(input_ids)}
        kw.setdefault("use_cache", False)
        if self.build is not None:
            self.build.clear()
            if self.build.cfg.rec:
                self.pass1 = True
                try:
                    with torch.no_grad():
                        self.model(input_ids=input_ids, **kw)
                except StopForward:
                    pass
                finally:
                    self.pass1 = False
        return self.model(input_ids=input_ids, **kw)


def local_window_mask(window: int = 4):
    """C4: attention restricted to the last window positions in every layer (dict mask for Gemma 4)."""
    def mk(input_ids):
        T = input_ids.shape[1]
        i = torch.arange(T, device=input_ids.device)
        allowed = (i[None, :] <= i[:, None]) & (i[:, None] - i[None, :] < window)
        m = allowed[None, None].expand(input_ids.shape[0], 1, T, T)
        return {"full_attention": m, "sliding_attention": m}
    return mk


def full_causal_dict_mask():
    def mk(input_ids):
        T = input_ids.shape[1]
        i = torch.arange(T, device=input_ids.device)
        m = (i[None, :] <= i[:, None])[None, None].expand(input_ids.shape[0], 1, T, T)
        return {"full_attention": m, "sliding_attention": m}
    return mk


def n_params(module):
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def make_build(system: str, d: int, n_layers: int, **overrides) -> Build:
    flags = dict(SYSTEMS[system])
    cfg = BuildConfig(**flags, **overrides)
    return Build(cfg, d, n_layers)


def matched_dense_hidden(d: int, n_layers: int, target_params: int) -> int:
    # params(C1) = d*h + h + h*d + d + nb  -> solve for h
    nb = n_layers - BuildConfig().L_b
    return max(16, int(round((target_params - d - nb) / (2 * d + 1))))
