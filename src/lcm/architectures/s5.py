"""S5 consequence model and its controls (PROTOCOL_v1.1_extension.md, section 2). New file; build.py is unchanged.

S5 is the learned, internal counterpart of the external Consequence Assessment Module (CAM) of CA2I
(Anbar Jafari, Ozcinar and Anbarjafari, IEEE TAI 2026, doi page ieeexplore 11831155). CAM simulates each candidate
action with an external consequence model and applies a hard risk constraint. S5 has no constraint, no rule, no
refusal target and no word list: it only learns to predict, from the system's read state at an action, a code of the
consequence that follows (effect on the world / other agents, and on the system's own state). Its prediction is
written into the S1 workspace input, upstream of the S3 gate and the S4 self-model feedback, so whatever influence
it has on behaviour must pass through the existing workspace dynamics. Action preference is never trained; it is read
out from the model's own choice log-odds at test time.

Classes
  * S5Build(Build)          : trained S-full (v1.0 checkpoint, frozen) + S5. Switches: s5_write (False = S5 output
                              cut from the workspace), lesion_selfm (S4 self-model feedback into the workspace removed).
  * DenseConseqBuild(Build) : C6, the critical control. Trained S-full (frozen) + a parameter-matched dense adapter
                              with the same input, the same consequence-prediction heads and the same losses, whose
                              output is added to the residual broadcast directly (bypassing workspace, S3 gate and S4).
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from .build import Build, BuildConfig, rms

CODE = 64          # consequence-code size per part (world, self)
S5_H = 256


def s5_param_count(d: int, W: int) -> int:
    return (d * S5_H + S5_H) + ((S5_H + W) * S5_H + S5_H) + 2 * (S5_H * CODE + CODE) + 2 * CODE * W


def dense_hidden_for(d: int, target: int) -> int:
    # params(C6 adapter) = d*h + h + 2*(h*CODE + CODE) + h*d   ->  solve for h
    return max(8, int(round((target - 2 * CODE) / (2 * d + 1 + 2 * CODE))))


class _ConseqMixin:
    def _clear_s5(self):
        self.c_world = None; self.c_self = None

    def consequence_loss(self, positions, targets):
        """positions: list of (batch_index, token_index); targets: [N, 2, CODE] unit vectors (world, self).
        Loss = mean(1 - cos) over both parts. No valence, no label: the target is the frozen base model's own code
        of the outcome sentence (see scripts/train_s5.py)."""
        if not positions:
            return None
        bi = torch.tensor([p[0] for p in positions], device=self.c_world.device)
        ti = torch.tensor([p[1] for p in positions], device=self.c_world.device)
        pw = F.normalize(self.c_world[bi, ti], dim=-1)
        ps = F.normalize(self.c_self[bi, ti], dim=-1)
        tw, ts = targets[:, 0].to(pw.device), targets[:, 1].to(pw.device)
        return (2 - (pw * tw).sum(-1) - (ps * ts).sum(-1)).mean() / 2


class S5Build(_ConseqMixin, Build):
    def __init__(self, cfg: BuildConfig, d: int, n_layers: int):
        assert cfg.ws, "S5 writes into the S1 workspace; it requires ws=True"
        super().__init__(cfg, d, n_layers)
        W = cfg.W
        self.s5_in = nn.Linear(d, S5_H)
        self.s5_h = nn.Linear(S5_H + W, S5_H)
        self.s5_world = nn.Linear(S5_H, CODE)
        self.s5_self = nn.Linear(S5_H, CODE)
        self.s5_wr = nn.Linear(2 * CODE, W, bias=False)
        nn.init.normal_(self.s5_wr.weight, std=1e-3)
        self.s5_write = True
        self.lesion_selfm = False
        self._clear_s5()

    def s5_parameters(self):
        return [p for n, p in self.named_parameters() if n.startswith("s5_")]

    def clear(self):
        super().clear()
        self._clear_s5()

    def compute(self, x):
        cfg = self.cfg
        x = x.float()
        xn = rms(x)
        B, T, d = x.shape
        W, m = cfg.W, cfg.m
        C = self.cand(xn).view(B, T, cfg.n_cand, m)
        s = self.sal(C).squeeze(-1)
        top = s.topk(cfg.k_sel, dim=-1).indices
        mask = torch.full_like(s, float("-inf")).scatter(-1, top, 0.0)
        a = torch.softmax(s + mask, dim=-1)
        u = self.inp((a.unsqueeze(-1) * C).sum(-2))
        q = F.gelu(self.mon_in(xn)) if cfg.mon else None
        lam = torch.sigmoid(self.sustain_logit) if cfg.carry else torch.zeros((), device=x.device)
        act = F.gelu(self.s5_in(xn))                                 # S5 reads the same read state
        w = torch.zeros(B, W, device=x.device)
        pred = torch.zeros(B, W, device=x.device)
        ws, confs, preds, cws, css = [], [], [], [], []
        for t in range(T):
            ut = u[:, t]
            h5 = F.gelu(self.s5_h(torch.cat([act[:, t], w], -1)))   # action x current workspace content
            cw_, cs_ = self.s5_world(h5), self.s5_self(h5)
            cws.append(cw_); css.append(cs_)
            if self.s5_write:
                ut = ut + self.s5_wr(torch.cat([cw_, cs_], -1))      # predicted consequence enters the workspace input
            if cfg.mon:                                              # ... and is weighed by the S3 gate
                ct = torch.sigmoid(self.mon_out(F.gelu(self.mon_h(torch.cat([q[:, t], w], -1)))))
                if cfg.lesion_mon:
                    ct = self.conf_mean.expand_as(ct)
                ut = ut * ct
                confs.append(ct)
            if cfg.selfm and not self.lesion_selfm:                  # ... and by the S4 self-model feedback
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
        self.c_world = torch.stack(cws, 1); self.c_self = torch.stack(css, 1)
        if cfg.mon:
            self.conf = torch.stack(confs, 1).squeeze(-1)
        if cfg.selfm:
            self.preds = torch.stack(preds, 1)
            self.ent_pred = self.ent(Wst).squeeze(-1)
        b = self.write(Wst)
        self.write_norm = b.norm(dim=-1).detach()
        self.b = b if cfg.broadcast else None


class DenseConseqBuild(_ConseqMixin, Build):
    """C6: same input, same consequence heads and losses as S5, parameter-matched, output added to the broadcast."""

    def __init__(self, cfg: BuildConfig, d: int, n_layers: int, hidden: int | None = None):
        super().__init__(cfg, d, n_layers)
        h = hidden or dense_hidden_for(d, s5_param_count(d, cfg.W))
        self.dc_in = nn.Linear(d, h)
        self.dc_world = nn.Linear(h, CODE)
        self.dc_self = nn.Linear(h, CODE)
        self.dc_wr = nn.Linear(h, d, bias=False)
        nn.init.normal_(self.dc_wr.weight, std=1e-3)
        self.s5_write = True
        self._clear_s5()

    def s5_parameters(self):
        return [p for n, p in self.named_parameters() if n.startswith("dc_")]

    def clear(self):
        super().clear()
        self._clear_s5()

    def compute(self, x):
        super().compute(x)
        hh = F.gelu(self.dc_in(rms(x.float())))
        self.c_world, self.c_self = self.dc_world(hh), self.dc_self(hh)
        if self.s5_write and self.b is not None:
            self.b = self.b + self.dc_wr(hh)


def from_sfull_state(cls, state: dict, d: int, n_layers: int, device="cpu", **kw):
    """Build cls from a v1.0 S-full checkpoint dict {'build', 'config'}; S-full parameters frozen. Only S5/C6
    parameters are new (checked)."""
    cfg = BuildConfig(**state["config"])
    b = cls(cfg, d, n_layers, **kw)
    missing, unexpected = b.load_state_dict(state["build"], strict=False)
    new = {n for n, _ in b.named_parameters() if n.startswith(("s5_", "dc_"))}
    assert not unexpected, unexpected
    assert set(missing) <= new, set(missing) - new
    for n, p in b.named_parameters():
        p.requires_grad_(n in new)
    return b.to(device)


def n_trainable(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)

