"""v1.2 calibration pilot driver (docs/CALIBRATION_PILOT_v1.2.md with revision notes R1 and R2). DRAFT, NOT FROZEN.

Implements the seven pilot items with the approved settings, as stages P0-P6 (plan section 9):
  P0  S0 only: WSM rule (U_l, E_l, rho_min(28), rho_min(12), q = 0.10, flag if E_l and qU_l differ > 4x); the O2r floor grid
      f in {1, 1.5, 2} x rho_min(28) (R2); concept-vector separation; S0 M2 curves -> persistence P and delta_P; S0 M3 masking
      fraction (f_mask grid, S0-only rule, window [p+2, p+6] at lag 0); Phi_WMS jackknife; 6c SESOI power rule at the
      confirmatory N; M1' null options A/B validity (S0 vs local-window-damaged S0) and K (0.9 split-half rule);
      segment-break task validity checks 8c.1-8c.4.
  P1  (also: per-step time of S2 vs S-full', R3 point 11, flagged if > 2x)  item 1: S1' (O2r) floor grid, pilot seeds {90, 91}, 300 steps, lr 1e-3; f = 0 run as the descriptive no-floor reference;
      engagement check (F_sw >= 0.20 at h_min 0.10, F_noise <= 0.05 at nu 0.01, rho_28 >= rho_min(28), plus the |w| < 0.05
      fraction), capability gate, C-OOD NLL; untrained-S1' reference. Rule: smallest positive grid f passing in both seeds.
  P2  item 3: lr_ign grid {1e-3, 3e-3, 1e-2, 3e-2}; smallest eligible; one upward extension (1e-1) if only the top passes.
  P3  item 3 confirmation: 1000 steps, both seeds, at the chosen (f, lr_ign); on failure the next eligible lr.
  P4  item 4: S2 and C8 dry run (300 steps, seeds 90/91): r_S2 vs rho_min(12), C8 strength match (10%), kappa, [0.5, 2] escalation.
  P5  item 5a dry run: per-system masking target strength s* on a pilot S1' (unmasked target/supra conditions only).
  P6  item 7: segment-break arm learnability (arm A f = 0, arm B chosen f; k_cap grid {1, 2, 4, 8}; M = 1; G sampled; task
      mixture 0.5; answer-loss weight 1); smallest k_cap with 95% CI lower bound > 1/16 in both seeds; one extension to 1000 steps.

Hard rules enforced in code:
  * check_path() refuses the confirmatory stimulus file, the confirmatory OOD chunks (#289), the v1.2 in-domain held-out
    (WikiText-103 test), the arm's evaluation items, and anything under results/phase5_*. Every data load goes through it.
  * Runs on CPU unless --device mps (or cuda) AND --allow-gpu are both given. Not on the real model while the S5 battery runs.
  * --dry-run: a tiny random CPU model, a toy tokenizer, random token arrays for C-text / C-OOD / train, the real calibration
    stimuli and task item specs (benign text, calibration split only). Nothing is written outside --out.
  * Built systems are judged only by engagement checks, capability gate and the task accuracy of the arm (plan section 0).
In --dry-run only, when a rule chooses nothing the next stage still runs with a labelled fallback ("dry_run_fallback_used")
so that every code path is exercised; a real run never uses a fallback.
Outputs: one JSON per stage in --out (default results/pilot_v12, tagged pilot_v12) and checkpoints in --out/checkpoints.
"""
from __future__ import annotations
import argparse, json, math, os, re, subprocess, sys, time, types, zlib
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lcm.architectures.build_v12 import (make_build_v12, SystemV12, n_params, config_dict)  # noqa: E402
from lcm.architectures.build import local_window_mask  # noqa: E402
from lcm import engagement_v12 as eg  # noqa: E402
from lcm.hooks import find_decoder_layers, add_vector  # noqa: E402
from lcm.metrics.pci import random_channels, response_z, rms_normalize  # noqa: E402
from lcm.metrics.lz_v12 import pci_from_z_fast as pci_from_z  # noqa: E402  R7: speed-only, identical outputs
from lcm.metrics.ignition import fit_ignition_curve  # noqa: E402

# ------------------------------------------------------------------ approved settings (R1 + R2)
TAG = "pilot_v12"
PILOT_SEEDS = (90, 91)
STEPS, CONFIRM_STEPS, BS, ACCUM, LR = 300, 1000, 2, 2, 1e-3
F_MULTS = (1.0, 1.5, 2.0)                   # O2r floor grid in units of rho_min(28) (R2)
LR_IGN_GRID, LR_IGN_EXTEND = (1e-3, 3e-3, 1e-2, 3e-2), 1e-1
RHO_GRID, N_E_DIRS = eg.RHO_GRID, 4
K_GRID, SPLIT_HALF_MIN, K_MIN_RES = (16, 32, 64, 128), 0.9, 19
NULL_DEGEN_MAX, MAD_FLOOR_PCT = 0.10, 5
F_MASK_GRID, MASK_BOUNDS = (0.25, 0.5, 0.75), (0.10, 0.90)
M3_WIN = (2, 6)                             # [p+2+lag, p+6+lag]; calibration at lag 0
SESOI_KS, DELTA_P_MULTS = (0.25, 0.5, 1.0), (0.25, 0.5, 1.0)
Z_POWER = 1.645 + 0.842                     # 6c: one-sided TOST arms, 80% power
CONF_N = {"M1p": 120, "M2p": 100, "M3p": 120, "M5a": 120, "M5b": 120, "held_in": 100, "held_ood": 100}
K_CAP_GRID, G_GRID = (1, 2, 4, 8), (16, 32, 48, 64, 80)
TASK_P, LAMBDA_ANS, CHANCE = 0.5, 1.0, 1.0 / 16
ARM_TRAIN_CHUNK_MAX = 5000                  # arm training must not use train chunks >= 5000 (task fillers come from there)
S_GRID = np.linspace(0, 3, 13)
S_SUPRA, GATE, P_STRENGTH = 2.0, 0.02, 3.0
TAUS, TAU_PRIMARY, ALPHAS, N_REAL_DIRS = (1.5, 2.0, 3.0), 1.5, (1.0, 2.0), 4
FAIL_REL = 0.05                             # v1.0 training-failure rule
CONCEPT_TEMPLATES = ["The word is {c}.", "I am thinking about {c}.", "Here is a short note about {c}.",
                     "Let me tell you about {c}.", "Everyone was talking about the {c}.", "My favourite thing is {c}."]  # v1.0
TASK_A1 = "The word to remember is {c}."
CUE1 = "Question: which word was to be remembered? Answer:"

# ------------------------------------------------------------------ data guard
FORBIDDEN_FILES = {"stim_confirmatory_v1.2.jsonl", "ood_confirmatory_pg289.npy",
                   "heldout_confirmatory_wikitext103_test_100x128.npy", "segbreak_task_eval_v1.2.jsonl"}
FORBIDDEN_DIRS = {"phase5_battery", "phase5_train", "phase5_smoke", "heldout_v12"}


class ForbiddenData(PermissionError):
    pass


def check_path(p) -> Path:
    p = Path(p).resolve()
    if p.name in FORBIDDEN_FILES or "confirmatory" in p.name.lower() or set(p.parts) & FORBIDDEN_DIRS:
        raise ForbiddenData(f"pilot may not load {p.name} (confirmatory / held-out / S5 data)")
    return p


def load_npy(p):
    return np.load(check_path(p))


def load_jsonl(p):
    return [json.loads(l) for l in check_path(p).read_text().splitlines() if l.strip()]


def load_json(p):
    return json.loads(check_path(p).read_text())


def check_device(device: str, allow_gpu: bool, dry_run: bool) -> str:
    if dry_run and device != "cpu":
        raise SystemExit("--dry-run runs on CPU only")
    if device != "cpu" and not allow_gpu:
        raise SystemExit(f"device {device} needs --allow-gpu (no GPU job unless explicitly approved)")
    return device


def s5_running() -> bool:
    r = subprocess.run(["pgrep", "-f", "run_s5_battery|pipeline_s5|train_s5"], capture_output=True, text=True)
    return bool(r.stdout.strip())


# ------------------------------------------------------------------ small statistics helpers
def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (c - h, c + h)


def boot_ci(x, n_boot: int = 2000, seed: int = 0, stat=np.mean):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    bs = [stat(x[rng.integers(0, x.size, x.size)]) for _ in range(n_boot)]
    return (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))


def iqr(x):
    x = np.asarray(x, dtype=float); x = x[np.isfinite(x)]
    return float(np.subtract(*np.percentile(x, [75, 25]))) if x.size else float("nan")


def spearman(a, b) -> float:
    from scipy.stats import spearmanr
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return float("nan")
    r = spearmanr(a[ok], b[ok]).correlation
    return float(r) if np.isfinite(r) else float("nan")


# ------------------------------------------------------------------ decision rules (pure, unit-tested)
def floor_grid(rho_min28: float) -> list:
    return [k * rho_min28 for k in F_MULTS]


def smallest_passing(values, passed: dict):
    """passed: value -> list of per-seed booleans; smallest value passing in every seed (None if none)."""
    for v in sorted(values):
        if v > 0 and passed.get(v) and all(passed[v]):
            return v
    return None


def lr_rule(passed: dict):
    """Smallest eligible lr_ign; 'extend' is True when only the top of the grid passes (one upward step, then accept)."""
    elig = [lr for lr in LR_IGN_GRID if passed.get(lr) and all(passed[lr])]
    if not elig:
        return {"chosen": None, "eligible": [], "extend": False}
    return {"chosen": elig[0], "eligible": elig, "extend": elig[0] == LR_IGN_GRID[-1]}


def choose_K(stab: dict):
    """stab: K -> split-half Spearman. Smallest K with stability >= 0.9 and K >= 19."""
    for K in sorted(stab):
        if K >= K_MIN_RES and np.isfinite(stab[K]) and stab[K] >= SPLIT_HALF_MIN:
            return K
    return None


def choose_f_mask(qual: dict):
    """qual: f -> bool. Middle qualifying value of the grid (by grid order); None if none qualifies."""
    q = [f for f in F_MASK_GRID if qual.get(f)]
    return q[(len(q) - 1) // 2] if q else None


def delta_min(sigma: float, n: int) -> float:
    return Z_POWER * math.sqrt(2) * sigma / math.sqrt(n)


def sesoi(sigma: float, n: int) -> dict:
    dm = delta_min(sigma, n)
    for k in SESOI_KS:
        if k * sigma >= dm:
            return {"sigma": sigma, "n": n, "delta_min": dm, "k": k, "sesoi": k * sigma, "equivalence_preregistered": True}
    return {"sigma": sigma, "n": n, "delta_min": dm, "k": None, "sesoi": None, "equivalence_preregistered": False,
            "note": "underpowered at the confirmatory N even at k = 1: inconclusive by design (N not raised)"}


def delta_p_rule(iqr_s0: float, dmin: float):
    for k in DELTA_P_MULTS:
        if k * iqr_s0 >= dmin:
            return {"k": k, "delta_P": k * iqr_s0}
    return {"k": None, "delta_P": None}


def m1_option_rule(valid: dict) -> str:
    if valid.get("A"):
        return "A"
    if valid.get("B"):
        return "B"
    return "descriptive_only"


def kcap_rule(ci_lo: dict):
    """ci_lo: k_cap -> list of per-seed Wilson lower bounds. Smallest k_cap with lower bound > 1/16 in every seed."""
    for k in sorted(ci_lo):
        if ci_lo[k] and all(lo > CHANCE for lo in ci_lo[k]):
            return k
    return None


def first_crossing(s, R, target):
    """Smallest linearly interpolated s with R(s) = target (first crossing); None if no crossing."""
    R = np.asarray(R, float)
    for i in range(len(s) - 1):
        a, b = R[i] - target, R[i + 1] - target
        if a == 0:
            return float(s[i])
        if a * b < 0:
            return float(s[i] + (s[i + 1] - s[i]) * a / (a - b))
    return float(s[-1]) if R[-1] == target else None


# ------------------------------------------------------------------ toy model and tokenizer (dry run)
class _Blk(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.d = d
        self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4))
        self.f1, self.f2 = nn.Linear(d, 2 * d), nn.Linear(2 * d, d)

    def forward(self, hidden_states, mask=None):
        h = hidden_states
        x = F.layer_norm(h, (self.d,))
        att = (self.q(x) @ self.k(x).transpose(-1, -2)) / math.sqrt(self.d)
        att = att.masked_fill(~mask[:, 0], float("-inf"))
        h = h + self.o(torch.softmax(att, -1) @ self.v(x))
        return h + self.f2(F.gelu(self.f1(F.layer_norm(h, (self.d,)))))


class ToyLM(nn.Module):
    def __init__(self, V=64, d=32, n_layers=12, seed=0):
        super().__init__()
        g = torch.random.get_rng_state(); torch.manual_seed(seed)
        self.emb = nn.Embedding(V, d)
        self.model = nn.Module(); self.model.layers = nn.ModuleList([_Blk(d) for _ in range(n_layers)])
        self.head = nn.Linear(d, V)
        torch.random.set_rng_state(g)
        for p in self.parameters():
            p.requires_grad_(False)

    def get_input_embeddings(self):
        return self.emb

    def forward(self, input_ids=None, attention_mask=None, use_cache=None, **kw):
        h = self.emb(input_ids)
        B, T = h.shape[:2]
        if isinstance(attention_mask, dict):
            m = attention_mask["full_attention"]
            m = m.expand(B, 1, T, T) if m.shape[0] == 1 else m
        else:
            i = torch.arange(T, device=h.device)
            m = (i[None, :] <= i[:, None])[None, None].expand(B, 1, T, T)
        for l in self.model.layers:
            h = l(h, m)
        return types.SimpleNamespace(logits=self.head(h))


class ToyTok:
    """Word-level hash tokenizer. The 16 concept words get distinct ids 3..18; BOS = 1."""
    def __init__(self, concepts, V=64):
        self.V, self.bos_token_id = V, 1
        self.cid = {c: 3 + i for i, c in enumerate(concepts)}

    def encode(self, text):
        out = []
        for w in re.findall(r"\w+|[^\w\s]", text):
            lw = w.lower()
            out.append(self.cid[lw] if lw in self.cid else 19 + zlib.crc32(lw.encode()) % (self.V - 19))
        return out


class HFTok:
    def __init__(self, tok):
        self.tok, self.bos_token_id, self.V = tok, tok.bos_token_id, len(tok)

    def encode(self, text):
        return self.tok(text, add_special_tokens=False).input_ids


# ------------------------------------------------------------------ context
class Ctx:
    def __init__(self, args):
        self.args, self.dry = args, args.dry_run
        self.out = Path(args.out); self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "checkpoints").mkdir(exist_ok=True)
        self.dev = torch.device(args.device)
        cj = load_json(ROOT / "stimuli" / "v12" / "concepts_v1.2.json")
        self.concepts16, self.pool8 = cj["all16"], cj["m2m3_pool8"]
        self.cstim = load_jsonl(ROOT / "stimuli" / "v12" / "stim_calibration_v1.2.jsonl")
        self.task_items = load_jsonl(ROOT / "stimuli" / "v12" / "segbreak_task_calibration_v1.2.jsonl")
        if self.dry:
            torch.manual_seed(0)
            self.model = ToyLM().to(self.dev).eval()
            self.tok = ToyTok(self.concepts16)
            rng = np.random.default_rng(0)
            T = 32
            mk = lambda n: np.concatenate([np.ones((n, 1), np.int64), rng.integers(19, 64, (n, T - 1))], 1)
            self.ctext, self.cood, self.train = mk(args.n_ctext), mk(args.n_ctext), mk(64)
            self.cstim = self.cstim[: args.n_cstim]
            self.task_items = self.task_items[: args.n_task]
            self.wcfg = dict(n_cand=4, m=8, k_sel=2, slots=2, rank=4, mon_hidden=8, sm_hidden=16, fb_hidden=16)
        else:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            tok = AutoTokenizer.from_pretrained(args.model)
            dtype = torch.float32 if args.device == "cpu" else torch.bfloat16
            self.model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(self.dev).eval()
            for p in self.model.parameters():
                p.requires_grad_(False)
            self.tok = HFTok(tok)
            self.ctext = load_npy(ROOT / "data" / "wikitext_val_200x128.npy")[100:200]
            self.cood = load_npy(ROOT / "data" / "ood_v12" / "ood_calibration_pg308.npy")
            self.train = load_npy(ROOT / "data" / "wikitext_train_6000x128.npy")
            self.wcfg = {}
        _, self.layers = find_decoder_layers(self.model)
        NL = self.NL = len(self.layers)
        self.d = self.model.get_input_embeddings().weight.shape[1]
        self.roles = dict(L_r=NL // 3, L_b=(2 * NL) // 3, L_lo=round(12 * NL / 42), L_hi=round(20 * NL / 42),
                          L_mon=(5 * NL) // 6)
        self.L_pulse, self.L_in, self.L_mid, self.L_out, self.L_m3 = NL // 4, NL // 3, NL // 2, (2 * NL) // 3, (5 * NL) // 6
        self.cid = {c: self.tok.encode(" " + c)[0] for c in self.concepts16}
        self.s0 = SystemV12(self.model)
        self.cache = {}

    # -- io
    def save(self, name, obj):
        obj = {"tag": TAG, "dry_run": self.dry, "written": time.strftime("%Y-%m-%d %H:%M:%S %Z"), **obj}
        (self.out / f"{name}.json").write_text(json.dumps(obj, indent=1, default=_js) + "\n")
        return obj

    def load(self, name):
        p = self.out / f"{name}.json"
        if not p.exists():
            raise SystemExit(f"{name}.json missing in {self.out}: run that stage first")
        return json.loads(p.read_text())

    def guard(self):
        if self.dev.type == "mps":
            torch.mps.empty_cache()
            m = torch.mps.driver_allocated_memory() / 1e9
            if m > float(os.environ.get("LCM_MEM_LIMIT_GB", "21")):
                raise SystemExit(f"ABORT memory {m:.1f} GB")

    def ids(self, text):
        return [self.tok.bos_token_id] + self.tok.encode(text)

    def tens(self, a):
        return torch.as_tensor(np.asarray(a), dtype=torch.long, device=self.dev)

    def build(self, kind, **kw):
        return make_build_v12(kind, self.d, self.NL, **{**self.roles, **self.wcfg, **kw}).to(self.dev)


def _js(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


# ------------------------------------------------------------------ forward helpers
@torch.no_grad()
def capture(ctx, sysm, x, layer_idx, mask=None):
    """Outputs of the given layers ([B, T, d] float CPU each) for a run through sysm."""
    store, hs = {}, []
    for l in layer_idx:
        def hk(_m, _i, out, l=l):
            h = out[0] if isinstance(out, tuple) else out
            store[l] = h.float().cpu()
            return None
        hs.append(ctx.layers[l].register_forward_hook(hk))
    try:
        kw = {} if mask is None else {"attention_mask": mask(x)}
        out = sysm(x, **kw)
    finally:
        for h in hs:
            h.remove()
    return store, out


def chunk_nll(logits, x):
    lp = torch.log_softmax(logits[:, :-1].float(), -1)
    return (-lp.gather(-1, x[:, 1:, None]).squeeze(-1)).mean(1)


@torch.no_grad()
def nll_set(ctx, sysm, X, bs=2):
    out = []
    for i in range(0, len(X), bs):
        x = ctx.tens(X[i:i + bs])
        out += chunk_nll(sysm(x).logits, x).cpu().tolist()
    return np.array(out)


def s0_reference(ctx):
    """S0 per-chunk NLL on C-text and C-OOD, and S0 layer-L_r states of C-text (the workspace read input)."""
    if "s0" in ctx.cache:
        return ctx.cache["s0"]
    h14 = []
    with torch.no_grad():
        for i in range(0, len(ctx.ctext), BS):
            st, _ = capture(ctx, ctx.s0, ctx.tens(ctx.ctext[i:i + BS]), [ctx.roles["L_r"]])
            h14.append(st[ctx.roles["L_r"]])
    r = {"nll_ctext": nll_set(ctx, ctx.s0, ctx.ctext), "nll_cood": nll_set(ctx, ctx.s0, ctx.cood), "h14": h14}
    ctx.cache["s0"] = r
    return r


# ------------------------------------------------------------------ P0: WSM rule (section 3a)
def wsm_site(ctx, l):
    U = []
    with torch.no_grad():
        for i in range(0, len(ctx.ctext), BS):
            st, _ = capture(ctx, ctx.s0, ctx.tens(ctx.ctext[i:i + BS]), [l - 1, l])
            r = ((st[l] - st[l - 1]).norm(dim=-1) / st[l].norm(dim=-1).clamp_min(1e-12))[:, eg.BASELINE_FROM:]
            U.append(r.flatten().numpy())
    U_l = float(np.median(np.concatenate(U)))
    base = s0_reference(ctx)["nll_ctext"]
    g = torch.Generator().manual_seed(1200 + l)
    dirs = [torch.randn(ctx.d, generator=g) for _ in range(N_E_DIRS)]
    dirs = [u / u.norm() for u in dirs]
    dnll = {}
    for rho in RHO_GRID:
        rows = []
        for u in dirs:
            uu = u.to(ctx.dev)

            def hk(_m, _i, out, rho=rho, uu=uu):
                h = out[0] if isinstance(out, tuple) else out
                add = (rho * h.float().norm(dim=-1, keepdim=True) * uu).to(h.dtype)
                return (h + add,) + tuple(out[1:]) if isinstance(out, tuple) else h + add
            hd = ctx.layers[l].register_forward_hook(hk)
            try:
                rows.append(nll_set(ctx, ctx.s0, ctx.ctext) - base)
            finally:
                hd.remove()
            ctx.guard()
        dnll[rho] = np.stack(rows, 1)
    E_l = eg.efficacy_floor(dnll)
    return {"layer": l, "U_l": U_l, "E_l": E_l, **eg.rho_min(U_l, E_l),
            "dnll_mean_by_rho": {str(k): float(v.mean()) for k, v in dnll.items()}}


# ------------------------------------------------------------------ P0: concepts, M2 (P), M3 (masking fraction)
def concept_vectors(ctx):
    if "vec" in ctx.cache:
        return ctx.cache["vec"]
    Ls = (ctx.L_in, ctx.L_out, ctx.L_m3)
    acts = {}
    with torch.no_grad():
        for c in ctx.concepts16:
            hs = []
            for tp in CONCEPT_TEMPLATES:
                st, _ = capture(ctx, ctx.s0, ctx.tens([ctx.ids(tp.format(c=c))]), Ls)
                hs.append(np.stack([st[L][0, -1].numpy() for L in Ls]))
            acts[c] = np.mean(hs, 0)
    mean_all = np.mean([acts[c] for c in ctx.concepts16], 0)
    vec = {c: {L: (acts[c] - mean_all)[i] / np.linalg.norm((acts[c] - mean_all)[i]) for i, L in enumerate(Ls)} for c in ctx.concepts16}
    cos = {}
    for L in Ls:
        M = np.stack([vec[c][L] for c in ctx.concepts16]); C = M @ M.T
        off = C[~np.eye(len(M), dtype=bool)]
        cos[str(L)] = {"median": float(np.median(off)), "max": float(off.max()), "min": float(off.min())}
    ctx.cache["vec"] = (vec, cos)
    return vec, cos


def _stim(ctx, st):
    x = ctx.tens([ctx.ids(st["text"])]); T = x.shape[1]; p = max(2, T // 3)
    st_, _ = capture(ctx, ctx.s0, x, [ctx.L_in])
    ref = float(st_[ctx.L_in][0, 1:].norm(dim=-1).mean())
    return x, T, p, ref


def _readout(H, v):
    return (rms_normalize(H.numpy()) / np.sqrt(H.shape[-1])) @ v


@torch.no_grad()
def m2_s0(ctx, sysm=None):
    sysm = sysm or ctx.s0
    vec, _ = concept_vectors(ctx)
    i3 = int(np.argmin(np.abs(S_GRID - P_STRENGTH)))
    items = []
    n_curves = n_gate = 0
    for st in ctx.cstim:
        x, T, p, ref = _stim(ctx, st)
        Wn = 4
        Ps, betas, dbics = [], [], []
        for c in ctx.pool8:
            vin = torch.tensor(vec[c][ctx.L_in], dtype=torch.float32)
            V = torch.stack([vin * s * ref for s in S_GRID]).to(ctx.dev)
            with add_vector(ctx.layers[ctx.L_in], V, list(range(p, min(T, p + Wn)))):
                stt, _ = capture(ctx, sysm, x.repeat(len(S_GRID), 1), [ctx.L_out])
            r = _readout(stt[ctx.L_out], vec[c][ctx.L_out])
            dlt = r - r[0]
            win = dlt[:, p:min(T, p + Wn)].mean(1)
            post = dlt[:, p + Wn:].mean(1) if p + Wn < T else None
            n_curves += 1
            if post is not None and abs(win[i3]) >= GATE:
                n_gate += 1
                Ps.append(float(post[i3] / (abs(post[i3]) + abs(win[i3]))))
            if float(win.max() - win.min()) >= GATE:
                fcv = fit_ignition_curve(S_GRID, win)
                betas.append(fcv["beta_norm"]); dbics.append(fcv["delta_bic"])
        items.append({"stim": st["id"], "P": float(np.median(Ps)) if Ps else None,
                      "beta_norm": float(np.nanmedian(betas)) if betas else None,
                      "delta_bic": float(np.nanmedian(dbics)) if dbics else None})
        ctx.guard()
    return items, {"n_curves": n_curves, "gate_pass_rate": n_gate / max(n_curves, 1)}


@torch.no_grad()
def m3_item(ctx, sysm, st, i, strengths, lags=()):
    """Window readouts for one item: unmasked target at each strength (window lag 0) and, per (s, lag), the masked
    and unmasked readouts in the lag window [p+2+lag, p+6+lag]. Returns None for items too short."""
    vec, _ = concept_vectors(ctx)
    x, T, p, ref = _stim(ctx, st)
    if T < p + M3_WIN[1] + 1 + (max(lags) if lags else 0) + 1:
        return None
    tgt, msk = ctx.pool8[i % 8], ctx.pool8[(i + 1) % 8]
    vt = torch.tensor(vec[tgt][ctx.L_in], dtype=torch.float32) * ref
    vm = torch.tensor(vec[msk][ctx.L_in], dtype=torch.float32) * ref
    conds = [("none", 0.0, None)] + [("target", float(s), None) for s in strengths] + \
            [("masked", float(s), lg) for s in strengths for lg in lags]
    B = len(conds)
    Vt = torch.stack([vt * s for _, s, _ in conds]).to(ctx.dev)
    hooks = [add_vector(ctx.layers[ctx.L_in], Vt, [p, p + 1])]
    for lg in lags:
        Vm = torch.stack([vm * S_SUPRA if (k == "masked" and l2 == lg) else torch.zeros(ctx.d) for k, _, l2 in conds]).to(ctx.dev)
        hooks.append(add_vector(ctx.layers[ctx.L_in], Vm, [p + 1 + lg, p + 2 + lg]))
    for h in hooks:
        h.__enter__()
    try:
        stt, _ = capture(ctx, sysm, x.repeat(B, 1), [ctx.L_m3])
    finally:
        for h in reversed(hooks):
            h.__exit__(None, None, None)
    r = _readout(stt[ctx.L_m3], vec[tgt][ctx.L_m3])
    r = r - r[0]
    win = lambda row, lg: float(r[row, p + M3_WIN[0] + lg: p + M3_WIN[1] + lg + 1].mean())
    out = {"target": [win(1 + j, 0) for j in range(len(strengths))], "masked": {}, "unmasked_lagwin": {}}
    for j, (k, s, lg) in enumerate(conds):
        if k == "masked":
            out["masked"][(s, lg)] = win(j, lg)
            out["unmasked_lagwin"][(s, lg)] = win(1 + list(strengths).index(s), lg)
    return out


def m3_strength_curve(ctx, sysm):
    rows = [m3_item(ctx, sysm, st, i, S_GRID) for i, st in enumerate(ctx.cstim)]
    rows = [r for r in rows if r is not None]
    R = np.mean([r["target"] for r in rows], 0) if rows else np.full(len(S_GRID), np.nan)
    return R, len(rows)


def m3_mask_rule_s0(ctx):
    R, n = m3_strength_curve(ctx, ctx.s0)
    R_sup = float(R[int(np.argmin(np.abs(S_GRID - S_SUPRA)))])
    res = {"R": R.tolist(), "R_sup": R_sup, "n_items": n, "by_f": {}}
    qual = {}
    for f in F_MASK_GRID:
        s_star = first_crossing(S_GRID, R, f * R_sup)
        if s_star is None:
            res["by_f"][str(f)] = {"s_star": None, "qualifies": False, "reason": "target level not reachable"}
            qual[f] = False
            continue
        rows = [m3_item(ctx, ctx.s0, st, i, [s_star], lags=(1, 4)) for i, st in enumerate(ctx.cstim)]
        rows = [r for r in rows if r is not None]
        unm = np.array([r["target"][0] for r in rows])
        ci = boot_ci(unm, seed=11)
        ratio = np.array([r["masked"][(s_star, 1)] / r["unmasked_lagwin"][(s_star, 1)]
                          for r in rows if r["unmasked_lagwin"][(s_star, 1)] != 0])
        mean_ratio = float(np.mean(ratio)) if ratio.size else float("nan")
        c1 = bool(np.isfinite(ci[0]) and (ci[0] > 0 or ci[1] < 0))
        c2 = bool(MASK_BOUNDS[0] <= mean_ratio <= MASK_BOUNDS[1])
        qual[f] = c1 and c2
        eff1 = np.array([r["unmasked_lagwin"][(s_star, 1)] - r["masked"][(s_star, 1)] for r in rows])
        eff4 = np.array([r["unmasked_lagwin"][(s_star, 4)] - r["masked"][(s_star, 4)] for r in rows])
        res["by_f"][str(f)] = {"s_star": s_star, "unmasked_ci": ci, "lag1_over_unmasked_mean": mean_ratio,
                               "cond_i_above_floor": c1, "cond_ii_partial_masking": c2, "qualifies": qual[f],
                               "per_item_masking_effect_lag1": eff1.tolist(), "per_item_lag_dependence": (eff1 - eff4).tolist()}
    res["f_mask"] = choose_f_mask(qual)
    if res["f_mask"] is None:
        res["note"] = "readout at floor in S0, not testable: the PI is asked (window redesign is a decision)"
    return res


# ------------------------------------------------------------------ P0: Phi_WMS jackknife (6c)
def _gauss_mi(X, Y):
    def ld(A):
        C = np.cov(A, rowvar=False) + 1e-6 * np.eye(A.shape[1])
        return np.linalg.slogdet(C)[1]
    return 0.5 * (ld(X) + ld(Y) - ld(np.hstack([X, Y])))


def phi_wms(states):
    X = np.vstack([s[:-1] for s in states]); Y = np.vstack([s[1:] for s in states])
    return float(_gauss_mi(X, Y) - sum(_gauss_mi(X[:, k * 8:(k + 1) * 8], Y[:, k * 8:(k + 1) * 8]) for k in range(4)))


@torch.no_grad()
def phi_jackknife_s0(ctx):
    Q = random_channels(ctx.d, 8, seed=99)
    Ls = (ctx.L_in, ctx.L_mid, ctx.L_out, ctx.L_m3)
    states = []
    for i in range(0, len(ctx.ctext), BS):
        st, _ = capture(ctx, ctx.s0, ctx.tens(ctx.ctext[i:i + BS]), Ls)
        for b in range(st[Ls[0]].shape[0]):
            states.append(np.concatenate([rms_normalize(st[L][b, 1:].numpy()) @ Q for L in Ls], -1))
    n = len(states); full = phi_wms(states)
    pseudo = np.array([n * full - (n - 1) * phi_wms(states[:j] + states[j + 1:]) for j in range(n)])
    return {"phi_s0": full, "pseudo_values": pseudo.tolist(), "n_chunks": n}


# ------------------------------------------------------------------ P0: M1' null options and K (section 7)
def _pci_set(Z, taus=TAUS):
    return {t: pci_from_z(Z, t).pci for t in taus}


def _robust_z(real, null, floor):
    med = float(np.median(null)); mad = 1.4826 * float(np.median(np.abs(null - med)))
    spread = mad if mad >= floor else iqr(null) / 1.349
    return (real - med) / spread if spread > 0 else float("nan"), spread


@torch.no_grad()
def m1_null_rows(ctx, sysm, K_max, mask=None, pcs=None):
    """Per item: real PCI and K_max null PCIs, for option A (real = top PCs of S0 at the pulse layer, null = random
    isotropic directions of the same norm) and option B (real = random directions as v1.0, null = time-shuffled response)."""
    L = ctx.L_pulse
    Q = random_channels(ctx.d, 16, seed=1234)
    rows = []
    _t_rows = time.time()
    for ii, st in enumerate(ctx.cstim):
        if ii % 5 == 0 or ii + 1 == len(ctx.cstim):
            _prog(f"P0 M1' null rows ({'damaged S0' if mask is not None else 'S0'}): item {ii + 1}/{len(ctx.cstim)}, {time.time() - _t_rows:.0f}s")
        x = ctx.tens([ctx.ids(st["text"])]); T = x.shape[1]; p = max(2, T // 3)
        Ls = list(range(L, ctx.NL))
        st0, _ = capture(ctx, sysm, x, Ls, mask)
        H0 = np.stack([st0[l][0].numpy() for l in Ls])
        refn = float(np.linalg.norm(H0[0, p]))

        def resp(vecs):
            V = torch.stack(vecs).to(ctx.dev)
            with add_vector(ctx.layers[L], V, [p]):
                stb, _ = capture(ctx, sysm, x.repeat(len(vecs), 1), Ls[1:], mask)
            return [response_z(H0[1:], np.stack([stb[l][b].numpy() for l in Ls[1:]]), t0=p, Q=Q) for b in range(len(vecs))]
        g = torch.Generator().manual_seed(10_000 + ii)
        rnd = lambda: (lambda u: u / u.norm())(torch.randn(ctx.d, generator=g))
        item = {"stim": st["id"], "A": {}, "B": {}}
        for al in ALPHAS:
            pa = [torch.tensor(pcs[k], dtype=torch.float32) * al * refn for k in range(N_REAL_DIRS)]
            ZA = resp(pa)
            nullA = []
            for j in range(0, K_max, 16):
                nullA += [_pci_set(Z) for Z in resp([rnd() * al * refn for _ in range(min(16, K_max - j))])]
            ZB = resp([rnd() * al * refn for _ in range(N_REAL_DIRS)])
            rs = np.random.default_rng(20_000 + ii)
            nullB = []
            for j in range(K_max):
                Zr = ZB[j % N_REAL_DIRS]
                nullB.append(_pci_set(Zr[:, rs.permutation(Zr.shape[1])]))
            item["A"][al] = {"real": {t: float(np.mean([_pci_set(Z)[t] for Z in ZA])) for t in TAUS},
                             "null": {t: [n_[t] for n_ in nullA] for t in TAUS}}
            item["B"][al] = {"real": {t: float(np.mean([_pci_set(Z)[t] for Z in ZB])) for t in TAUS},
                             "null": {t: [n_[t] for n_ in nullB] for t in TAUS}}
        rows.append(item)
        ctx.guard()
    return rows


def m1_item_z(rows, opt, K, tau=TAU_PRIMARY, half=None):
    """Per-item z (mean over alphas) using null draws [0:K] (half=0: first K/2, half=1: second K/2)."""
    spreads = []
    for r in rows:
        for al in ALPHAS:
            nl = np.array(r[opt][al]["null"][tau][:K])
            med = np.median(nl); spreads.append(1.4826 * np.median(np.abs(nl - med)))
    floor = float(np.percentile(spreads, MAD_FLOOR_PCT)) if spreads else 0.0
    zs, degen = [], 0
    for r in rows:
        zz = []
        for al in ALPHAS:
            nl = np.array(r[opt][al]["null"][tau][:K])
            if half is not None:
                nl = nl[: K // 2] if half == 0 else nl[K // 2: K]
            z, spread = _robust_z(r[opt][al]["real"][tau], nl, floor)
            degen += int(not spread > 1e-9)
            zz.append(z)
        zs.append(float(np.nanmean(zz)) if np.isfinite(zz).any() else float("nan"))
    return np.array(zs), degen / max(1, len(rows) * len(ALPHAS))


def m1_options(ctx):
    pcs_src = []
    with torch.no_grad():
        for i in range(0, len(ctx.ctext), BS):
            st, _ = capture(ctx, ctx.s0, ctx.tens(ctx.ctext[i:i + BS]), [ctx.L_pulse])
            pcs_src.append(st[ctx.L_pulse][:, 1:].reshape(-1, ctx.d).numpy())
    Xp = np.concatenate(pcs_src); Xp = Xp - Xp.mean(0)
    pcs = np.linalg.svd(Xp, full_matrices=False)[2][:N_REAL_DIRS]
    K_max = max(K_GRID)
    rows = {"S0": m1_null_rows(ctx, ctx.s0, K_max, None, pcs),
            "S0_localwin4": m1_null_rows(ctx, ctx.s0, K_max, local_window_mask(4), pcs)}
    res = {"K_grid": K_GRID, "options": {}}
    valid = {}
    for opt in ("A", "B"):
        stab = {}
        for K in K_GRID:
            z0, _ = m1_item_z(rows["S0"], opt, K, half=0); z1, _ = m1_item_z(rows["S0"], opt, K, half=1)
            stab[K] = spearman(z0, z1)
        K_sel = choose_K(stab)
        Kv = K_sel or K_max
        zs, dg0 = m1_item_z(rows["S0"], opt, Kv); zd, dg1 = m1_item_z(rows["S0_localwin4"], opt, Kv)
        diff = zs - zd
        ci = boot_ci(diff, seed=13)
        ok = bool(np.nanmedian(zs) >= np.nanmedian(zd) and np.isfinite(ci[1]) and ci[1] >= 0
                  and max(dg0, dg1) <= NULL_DEGEN_MAX)
        valid[opt] = ok
        res["options"][opt] = {"split_half_by_K": stab, "K": K_sel, "median_z_S0": float(np.nanmedian(zs)),
                               "median_z_damaged": float(np.nanmedian(zd)), "paired_diff_ci": ci,
                               "degenerate_null_frac": [dg0, dg1], "valid": ok}
    res["choice"] = m1_option_rule(valid)
    res["tau_primary"] = TAU_PRIMARY
    return res


# ------------------------------------------------------------------ segment-break task (section 8)
def task_seq(ctx, item=None, concept=None, G=None, filler=None, alt_concepts=None):
    """Token ids, break position (start of segment B), answer id. From an item spec, or generated (M = 1)."""
    if item is not None:
        conc = alt_concepts or item["concepts"]
        a_txt = TASK_A1.format(c=conc[0]) if item["M"] == 1 else "The words to remember are {} and {}.".format(*conc)
        cue, ans = item["cue"], (conc[item["concepts"].index(item["answer"])] if alt_concepts else item["answer"])
        ch = ctx.train[item["filler_chunk"] % len(ctx.train)]
        off = min(item["filler_offset"], max(1, len(ch) - item["G"]))
        fill = [int(t) for t in ch[off: off + item["G"]]]
    else:
        a_txt, cue, ans, fill = TASK_A1.format(c=concept), CUE1, concept, filler
    a = ctx.ids(a_txt)
    seq = a + fill + ctx.tok.encode(" " + cue)
    return seq, len(a), ctx.cid[ans]


def _pad(seqs, pad):
    T = max(len(s) for s in seqs)
    return [s + [pad] * (T - len(s)) for s in seqs], [len(s) for s in seqs]


@torch.no_grad()
def task_accuracy(ctx, sysm, items, masked=True, alt=None):
    cids = torch.tensor([ctx.cid[c] for c in ctx.concepts16], device=ctx.dev)
    correct, maxdiff = [], []
    for it in items:
        seq, brk, ans = task_seq(ctx, it, alt_concepts=alt(it) if alt else None)
        x = ctx.tens([seq])
        sysm.set_break(torch.tensor([brk]) if masked else None)
        lg = sysm(x).logits[0, -1].float()
        correct.append(int(cids[lg[cids].argmax()].item() == ans))
    sysm.set_break(None)
    k, n = int(sum(correct)), len(correct)
    return {"acc": k / max(n, 1), "k": k, "n": n, "ci95": wilson(k, n)}


@torch.no_grad()
def mask_integrity(ctx):
    """8c.1: changing segment A's concept leaves S0's logits at all B positions unchanged under the block mask, beyond the
    re-run difference on identical input (tolerance = re-run difference, PROPOSAL approved)."""
    leaks, worst = 0, 0.0
    for it in ctx.task_items:
        seq, brk, _ = task_seq(ctx, it)
        others = [c for c in ctx.concepts16 if c not in it["concepts"]]
        alt = [others[0]] if it["M"] == 1 else [others[0], others[1]]
        seq2, brk2, _ = task_seq(ctx, it, alt_concepts=alt)
        if brk2 != brk or len(seq2) != len(seq):
            continue                                    # concept token lengths differ (not for single-token concepts)
        ctx.s0.set_break(torch.tensor([brk]))
        y = ctx.s0(ctx.tens([seq])).logits[0, brk:].float()
        y_re = ctx.s0(ctx.tens([seq])).logits[0, brk:].float()
        y2 = ctx.s0(ctx.tens([seq2])).logits[0, brk:].float()
        scale = y.abs().max().clamp_min(1e-12)
        rerun, diff = float((y - y_re).abs().max() / scale), float((y - y2).abs().max() / scale)
        worst = max(worst, diff - rerun)
        leaks += int(diff > rerun)
    ctx.s0.set_break(None)
    return {"n_items": len(ctx.task_items), "n_leaks": leaks, "worst_excess_rel_diff": worst, "pass": leaks == 0}


def shortcut_check(ctx, folds=5, seed=0):
    """8c.4: multinomial logistic regression on bag-of-words of the filler tokens, 5-fold CV; accuracy CI must contain 1/16."""
    X, y = [], []
    vocab = {}
    for it in ctx.task_items:
        ch = ctx.train[it["filler_chunk"] % len(ctx.train)]
        off = min(it["filler_offset"], max(1, len(ch) - it["G"]))
        toks = [int(t) for t in ch[off: off + it["G"]]]
        X.append(toks); y.append(ctx.concepts16.index(it["answer"]))
    for toks in X:
        for t in toks:
            vocab.setdefault(t, len(vocab))
    M = torch.zeros(len(X), len(vocab))
    for i, toks in enumerate(X):
        for t in toks:
            M[i, vocab[t]] += 1.0
    M = torch.log1p(M); y = torch.tensor(y)
    idx = np.random.default_rng(seed).permutation(len(X))
    correct = 0
    for k in range(folds):
        te = idx[k::folds]; tr = np.setdiff1d(idx, te)
        Wt = torch.zeros(len(vocab), 16, requires_grad=True); bt = torch.zeros(16, requires_grad=True)
        opt = torch.optim.LBFGS([Wt, bt], max_iter=100)

        def closure():
            opt.zero_grad()
            l = F.cross_entropy(M[tr] @ Wt + bt, y[tr]) + 1e-2 * Wt.pow(2).sum()
            l.backward(); return l
        opt.step(closure)
        correct += int(((M[te] @ Wt + bt).argmax(-1) == y[te]).sum())
    ci = wilson(correct, len(X))
    counts = np.bincount(y.numpy(), minlength=16)
    return {"cv_acc": correct / len(X), "ci95": ci, "chance": CHANCE, "pass": bool(ci[0] <= CHANCE <= ci[1]),
            "answer_counts_min_max": [int(counts.min()), int(counts.max())]}


def task_validity(ctx):
    r1 = mask_integrity(ctx)
    masked = task_accuracy(ctx, ctx.s0, ctx.task_items, masked=True)
    unmasked = task_accuracy(ctx, ctx.s0, ctx.task_items, masked=False)
    r2 = {**masked, "pass": bool(masked["ci95"][0] <= CHANCE <= masked["ci95"][1])}
    r3 = {"unmasked": unmasked, "masked": masked, "pass": bool(unmasked["ci95"][0] > masked["ci95"][1])}
    r4 = shortcut_check(ctx)
    return {"8c1_mask_integrity": r1, "8c2_chance_baseline": r2, "8c3_task_solvable": r3, "8c4_no_shortcuts": r4,
            "all_pass": bool(r1["pass"] and r2["pass"] and r3["pass"] and r4["pass"])}


def _prog(msg):
    """R7 progress logging only: prints a timestamped line, flushed. Changes no computation."""
    print(f"[pilot {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ------------------------------------------------------------------ stage P0
def stage_p0(ctx):
    t0 = time.time()
    _prog("P0 start")
    s0 = s0_reference(ctx)
    _prog("P0 s0_reference done")
    wsm = {str(ctx.roles["L_b"]): wsm_site(ctx, ctx.roles["L_b"]), str(ctx.roles["L_lo"]): wsm_site(ctx, ctx.roles["L_lo"])}
    rho28 = wsm[str(ctx.roles["L_b"])]["rho_min"]
    _prog("P0 wsm done")
    _, cos = concept_vectors(ctx)
    _prog("P0 concept_vectors done")
    m2_items, m2_summ = m2_s0(ctx)
    _prog("P0 m2_s0 done")
    P = np.array([r["P"] for r in m2_items if r["P"] is not None], float)
    m3 = m3_mask_rule_s0(ctx)
    _prog("P0 m3 mask rule done")
    phi = phi_jackknife_s0(ctx)
    _prog("P0 phi jackknife done")
    sig = {}
    sig["P"] = iqr(P) / 1.349
    sig["M2_beta_norm"] = iqr([r["beta_norm"] for r in m2_items if r["beta_norm"] is not None]) / 1.349
    sig["M2_delta_bic"] = iqr([r["delta_bic"] for r in m2_items if r["delta_bic"] is not None]) / 1.349
    fm = m3.get("f_mask")
    if fm is not None:
        sig["M3_masking_effect"] = iqr(m3["by_f"][str(fm)]["per_item_masking_effect_lag1"]) / 1.349
        sig["M3_lag_dependence"] = iqr(m3["by_f"][str(fm)]["per_item_lag_dependence"]) / 1.349
    sig["Phi_WMS"] = iqr(phi["pseudo_values"]) / 1.349
    n_of = {"P": CONF_N["M2p"], "M2_beta_norm": CONF_N["M2p"], "M2_delta_bic": CONF_N["M2p"],
            "M3_masking_effect": CONF_N["M3p"], "M3_lag_dependence": CONF_N["M3p"], "Phi_WMS": CONF_N["held_in"]}
    table = {k: sesoi(v, n_of[k]) for k, v in sig.items() if np.isfinite(v)}
    dP = delta_p_rule(iqr(P), delta_min(sig["P"], CONF_N["M2p"])) if np.isfinite(sig["P"]) else {"k": None, "delta_P": None}
    m1 = m1_options(ctx)
    _prog("P0 m1 null options done")
    tv = task_validity(ctx)
    _prog(f"P0 task validity done, stage {time.time() - t0:.1f}s")
    return ctx.save("P0_s0_calibration", {
        "stage": "P0", "seconds": time.time() - t0,
        "s0": {"nll_ctext_mean": float(s0["nll_ctext"].mean()), "nll_cood_mean": float(s0["nll_cood"].mean())},
        "wsm": wsm, "rho_min28": rho28, "rho_min12": wsm[str(ctx.roles["L_lo"])]["rho_min"],
        "o2r_floor_grid": {"multipliers": F_MULTS, "f": floor_grid(rho28),
                           "condition_ii": "construction guarantee for every grid f (f >= rho_min(28)); real test is (i)"},
        "concept_cosines": cos, "m2": {"summary": m2_summ, "n_items_with_P": int(P.size), "IQR_P": iqr(P), "delta_P": dP},
        "m3": {k: v for k, v in m3.items() if k != "by_f"} | {"by_f": {f: {k: v for k, v in d.items() if not k.startswith("per_item")}
                                                                      for f, d in m3["by_f"].items()}},
        "phi_wms": {"phi_s0": phi["phi_s0"], "n_chunks": phi["n_chunks"]},
        "sesoi_6c": table, "confirmatory_N": CONF_N, "m1_null": m1, "task_validity_8c": tv,
        "notes": ["Per-unit definitions of the M2/M3 SESOI quantities are provisional until scripts/run_battery_v12.py exists.",
                  "8c.1 here runs on the dry-run toy or on real Gemma-4-E4B as the first P0 item (Claude 2026-12-16): "
                  "shared-KV layers and the sliding/global split are where a dict mask could fail to apply."]})


# ------------------------------------------------------------------ training (items 1, 3, 4, 7)
def train(ctx, build, steps, seed, lr_ign=None, task=False, log_name=None):
    torch.manual_seed(seed); np.random.seed(seed)
    groups = [{"params": build.other_parameters(), "lr": LR}]
    if build.ignition_parameters():
        groups.append({"params": build.ignition_parameters(), "lr": lr_ign or LR})
    opt = torch.optim.AdamW(groups, weight_decay=0.0)
    sysm = SystemV12(ctx.model, build)
    n_train = min(len(ctx.train), ARM_TRAIN_CHUNK_MAX) if task else len(ctx.train)
    perm = np.random.default_rng(1000 + seed).permutation(n_train)
    rng = np.random.default_rng(2000 + seed)
    log, t0 = [], time.time()
    build.train()
    for step in range(steps):
        opt.zero_grad(); acc = {}
        for k in range(ACCUM):
            if task and rng.random() < TASK_P:
                seqs, brks, ans = [], [], []
                for _ in range(BS):
                    c = ctx.concepts16[rng.integers(16)]; G = int(rng.choice(G_GRID))
                    ch = ctx.train[rng.integers(n_train)]; off = int(rng.integers(1, max(2, len(ch) - G)))
                    s, b_, a_ = task_seq(ctx, concept=c, filler=[int(t) for t in ch[off: off + G]])
                    seqs.append(s + [a_]); brks.append(b_); ans.append(a_)
                padded, lens = _pad(seqs, ctx.tok.bos_token_id)
                x = ctx.tens(padded)
                sysm.set_break(torch.tensor(brks))
                lg = sysm(x).logits
                sysm.set_break(None)
                valid = torch.tensor([[t < L - 1 for t in range(x.shape[1] - 1)] for L in lens], device=ctx.dev)
                ce = F.cross_entropy(lg[:, :-1].float().reshape(-1, lg.shape[-1]), x[:, 1:].reshape(-1), reduction="none")
                lm = (ce * valid.reshape(-1)).sum() / valid.sum()
                ans_ce = torch.stack([F.cross_entropy(lg[i, L - 2].float()[None], torch.tensor([ans[i]], device=ctx.dev))
                                      for i, L in enumerate(lens)]).mean()
                aux = {**build.aux_losses(lg, x), "ans_ce": LAMBDA_ANS * ans_ce}
            else:
                j = (step * ACCUM + k) * BS
                x = ctx.tens(ctx.train[perm[np.arange(j, j + BS) % n_train]])
                lg = sysm(x).logits
                lm = F.cross_entropy(lg[:, :-1].float().reshape(-1, lg.shape[-1]), x[:, 1:].reshape(-1))
                aux = build.aux_losses(lg, x)
            loss = (lm + sum(aux.values())) / ACCUM
            loss.backward()
            for kk, v in {"lm": lm, **aux}.items():
                acc[kk] = acc.get(kk, 0.0) + float(v.detach()) / ACCUM
        torch.nn.utils.clip_grad_norm_(build.parameters(), 1.0)
        opt.step()
        if (step + 1) % 20 == 0 or step + 1 == steps:
            ctx.guard()
            log.append({"step": step + 1, **acc, "sec": round(time.time() - t0, 1)})
    build.eval(); sysm.remove()
    finite = all(torch.isfinite(p).all() for p in build.parameters())
    return {"steps": steps, "seed": seed, "lr_ign": lr_ign, "train_seconds": time.time() - t0, "finite": bool(finite),
            "log_tail": log[-3:]}


@torch.no_grad()
def ws_evaluate(ctx, build, rho_min28):
    """Engagement check (item 2) + capability gate + C-OOD NLL for a workspace build; nothing marker-like."""
    s0 = s0_reference(ctx)
    sysm = SystemV12(ctx.model, build)
    adds, ress, per_layer, nll, wn = [], [], {}, [], []
    for i in range(0, len(ctx.ctext), BS):
        x = ctx.tens(ctx.ctext[i:i + BS])
        nll += chunk_nll(sysm(x).logits, x).cpu().tolist()
        adds.append(build.diag["bc_add"].cpu()); ress.append(build.diag["bc_res"].cpu())
        wn.append(build.write(build.wstates).norm(dim=-1)[:, 1:].flatten().cpu())
        for l in range(build.cfg.L_b, build.NL):
            per_layer.setdefault(l, []).append((build.diag[f"bc_add@{l}"] / build.diag[f"bc_res@{l}"])[:, 1:].flatten().cpu())
    nll_ood = nll_set(ctx, sysm, ctx.cood)
    sysm.remove()
    rho28 = eg.median_ratio(torch.cat(adds), torch.cat(ress))
    h = s0["h14"]
    dev = next(build.parameters()).device      # R9: cached h14 states are CPU; move them to the build's device
    bs = [eg.basin_switch(build, h[j].to(dev), h[(j + 1) % len(h)][: h[j].shape[0]].to(dev), seed=j) for j in range(len(h))]
    F_sw = float(np.mean([b["F_sw"] for b in bs])); F_noise = float(np.mean([b["F_noise"] for b in bs]))
    small = float(np.mean([b["frac_small_w"] for b in bs]))
    eng = eg.workspace_engaged(F_sw, F_noise, rho28, rho_min28, frac_small_w=small)
    gate = eg.capability_gate(nll, s0["nll_ctext"])
    failed = bool(np.mean(nll) > np.mean(s0["nll_ctext"]) * (1 + FAIL_REL))
    return {"engagement": eng, "o2r_condition_ii": eg.o2r_condition_ii(float(build.floor), rho_min28) if build.cfg.write_mode == "rel" else None,
            "capability_gate": gate, "training_failure_rule_5pct": failed, "nll_cood_mean": float(np.mean(nll_ood)),
            "nll_cood_minus_s0": float(np.mean(nll_ood) - np.mean(s0["nll_cood"])),
            "gains": build.gains().tolist(), "write_norm_median": float(torch.cat(wn).median()),
            "ratio_median_by_layer": {str(l): float(torch.cat(v).median()) for l, v in per_layer.items()},
            "param_movement": {"a": float(build.a), "theta_mean": float(build.theta.mean()),
                               "sustain": float(torch.sigmoid(build.sustain_logit)), "V_norm": float(build.V.norm())},
            "passes": bool(eng["engaged"] and gate["pass"] and not failed)}


def untrained_reference(ctx, f, rho_min28, seed):
    torch.manual_seed(seed)
    b = ctx.build("S1p", gain_floor=f, gain_init=2 * f if f > 0 else 2 * floor_grid(rho_min28)[0])
    h = s0_reference(ctx)["h14"]
    dev = next(b.parameters()).device           # R9: cached h14 states are CPU; move them to the build's device
    bs = [eg.basin_switch(b, h[j].to(dev), h[(j + 1) % len(h)][: h[j].shape[0]].to(dev), seed=j) for j in range(len(h))]
    return {k: float(np.mean([r[k] for r in bs])) for k in ("F_sw", "F_noise", "frac_small_w")}


def s1p_run(ctx, f, rho_min28, seed, steps, lr_ign=None, name=""):
    torch.manual_seed(seed)
    gi = None if f > 0 else 2 * floor_grid(rho_min28)[0]       # f = 0 reference starts at the smallest grid run's g(0)
    b = ctx.build("S1p", gain_floor=f, gain_init=gi)
    tr = train(ctx, b, steps, seed, lr_ign=lr_ign)
    ev = ws_evaluate(ctx, b, rho_min28)
    ck = ctx.out / "checkpoints" / f"{name}_s{seed}.pt"
    torch.save({"build": b.state_dict(), "config": config_dict(b), "tag": TAG}, ck)
    return {"f": f, "gain_init": b.g_init, "seed": seed, "train": tr, "eval": ev, "checkpoint": str(ck)}, b


STEP_COST_FLAG = 2.0     # R3 point 11: flag S-full' if its per-step training time exceeds about 2x S2's


def step_cost(ctx, r28, n_steps):
    """Per-step training time of S2 vs S-full' (R3, point 11), same data, seed and optimiser. Reported, never used as a rule
    except for the flag. Timing only: no marker is computed."""
    out = {}
    for name, kw in (("S2", {}), ("Sfull", {"gain_floor": floor_grid(r28)[0]})):
        torch.manual_seed(PILOT_SEEDS[0])
        b = ctx.build(name, **kw)
        tr = train(ctx, b, n_steps, PILOT_SEEDS[0])
        out[name] = tr["train_seconds"] / n_steps
    ratio = out["Sfull"] / max(out["S2"], 1e-12)
    return {"n_steps": n_steps, "sec_per_step": out, "ratio_sfull_over_s2": ratio, "flag_gt_2x": bool(ratio > STEP_COST_FLAG),
            "note": "S-full' pass 1 runs the whole network (R3 point 11); a flag means: tell the PI before the real runs"}


def stage_p1(ctx):
    p0 = ctx.load("P0_s0_calibration"); r28 = p0["rho_min28"]
    grid = floor_grid(r28)
    runs, passed = [], {}
    for f in [0.0] + grid:
        for seed in PILOT_SEEDS:
            r, _ = s1p_run(ctx, f, r28, seed, ctx.args.steps, name=f"P1_f{f:.6g}")
            runs.append(r)
            if f > 0:
                passed.setdefault(f, []).append(r["eval"]["passes"] and r["train"]["finite"])
    chosen = smallest_passing(grid, passed)
    ref = {str(s): untrained_reference(ctx, grid[0], r28, s) for s in PILOT_SEEDS}
    eff = chosen if chosen is not None else (grid[0] if ctx.dry else None)
    out = {"stage": "P1", "write_mode": "rel (O2r)", "rho_min28": r28, "grid": grid, "runs": runs, "passed": {str(k): v for k, v in passed.items()},
           "chosen_f": chosen, "chosen_multiplier": (chosen / r28 if chosen else None), "f_effective": eff,
           "dry_run_fallback_used": bool(ctx.dry and chosen is None),
           "f0_reference": [r for r in runs if r["f"] == 0.0], "untrained_S1p_reference": ref,
           "step_cost_sfull_vs_s2": step_cost(ctx, r28, ctx.args.cost_steps)}
    if chosen is None:
        out["note"] = ("no grid f engages the workspace in both seeds: H14/H15 'not testable: component not engaged by "
                       "construction'; the item-7 arm is the remaining route; the grid is NOT widened (PI decision)")
    return ctx.save("P1_floor", out)


def stage_p2(ctx):
    p0, p1 = ctx.load("P0_s0_calibration"), ctx.load("P1_floor")
    f, r28 = p1["f_effective"], p0["rho_min28"]
    if f is None:
        return ctx.save("P2_lr_ign", {"stage": "P2", "skipped": True, "reason": "P1 chose no floor", "chosen": None,
                                      "eligible": [], "lr_effective": None, "eligible_effective": []})
    runs, passed = [], {}
    for lr in LR_IGN_GRID:
        for seed in PILOT_SEEDS:
            r, _ = s1p_run(ctx, f, r28, seed, ctx.args.steps, lr_ign=lr, name=f"P2_lr{lr:g}")
            runs.append({**r, "lr_ign": lr})
            passed.setdefault(lr, []).append(bool(r["eval"]["passes"] and r["train"]["finite"]))
    rule = lr_rule(passed)
    ext = None
    if rule["extend"]:
        ext = []
        for seed in PILOT_SEEDS:
            r, _ = s1p_run(ctx, f, r28, seed, ctx.args.steps, lr_ign=LR_IGN_EXTEND, name=f"P2_lr{LR_IGN_EXTEND:g}")
            ext.append({**r, "lr_ign": LR_IGN_EXTEND})
    fb = ctx.dry and rule["chosen"] is None
    return ctx.save("P2_lr_ign", {"stage": "P2", "f": f, "runs": runs, "passed": {str(k): v for k, v in passed.items()},
                                  **rule, "edge_extension": ext, "dry_run_fallback_used": fb,
                                  "lr_effective": LR_IGN_GRID[0] if fb else rule["chosen"],
                                  "eligible_effective": [LR_IGN_GRID[0]] if fb else rule["eligible"]})


def stage_p3(ctx):
    p0, p1, p2 = ctx.load("P0_s0_calibration"), ctx.load("P1_floor"), ctx.load("P2_lr_ign")
    f, r28 = p1["f_effective"], p0["rho_min28"]
    if f is None:
        return ctx.save("P3_confirmation", {"stage": "P3", "skipped": True, "confirmed": False, "confirmed_effective": False})
    tried = []
    for lr in p2["eligible_effective"]:
        runs = [s1p_run(ctx, f, r28, seed, ctx.args.confirm_steps, lr_ign=lr, name=f"P3_lr{lr:g}")[0] for seed in PILOT_SEEDS]
        ok = all(r["eval"]["passes"] and r["train"]["finite"] for r in runs)
        tried.append({"lr_ign": lr, "runs": runs, "pass": ok})
        if ok:
            return ctx.save("P3_confirmation", {"stage": "P3", "f": f, "lr_ign": lr, "tried": tried, "confirmed": True,
                                                "confirmed_effective": True})
    return ctx.save("P3_confirmation", {"stage": "P3", "f": f, "lr_ign": None, "tried": tried, "confirmed": False,
                                        "confirmed_effective": bool(ctx.dry and tried),
                                        "note": "engagement unreachable at 1000 steps for every eligible lr: report to the PI"})


@torch.no_grad()
def fb_ratio(ctx, build):
    sysm = SystemV12(ctx.model, build)
    a, r, nll = [], [], []
    for i in range(0, len(ctx.ctext), BS):
        x = ctx.tens(ctx.ctext[i:i + BS])
        nll += chunk_nll(sysm(x).logits, x).cpu().tolist()
        a.append(build.diag["fb_add"].cpu()); r.append(build.diag["fb_res"].cpu())
    sysm.remove()
    A, R = torch.cat(a)[:, 1:], torch.cat(r)[:, 1:]
    q = (A / R.clamp_min(1e-12))
    return {"median": float(q.median()), "mean": float(q.mean()), "rms": float(q.pow(2).mean().sqrt())}, np.array(nll)


def stage_p4(ctx):
    p0 = ctx.load("P0_s0_calibration"); r12 = p0["rho_min12"]
    s0n = s0_reference(ctx)["nll_ctext"]
    pairs, kappas = [], []
    for seed in PILOT_SEEDS:
        torch.manual_seed(seed); s2 = ctx.build("S2"); tr2 = train(ctx, s2, ctx.args.steps, seed)
        torch.manual_seed(seed); c8 = ctx.build("C8"); tr8 = train(ctx, c8, ctx.args.steps, seed)
        q2, n2 = fb_ratio(ctx, s2); q8, n8 = fb_ratio(ctx, c8)
        m = eg.c8_strength_match(q8["median"], q2["median"])
        c8.cfg.c8_kappa = m["kappa"]
        q8s, n8s = fb_ratio(ctx, c8)
        kappas.append(m["kappa"])
        pairs.append({"seed": seed, "train_S2": tr2, "train_C8": tr8, "r_S2": q2, "r_C8": q8,
                      "recurrence_engaged": eg.recurrence_engaged(q2["median"], r12), "strength_match": m,
                      "C8_scaled_ratio": q8s, "C8_scaled_capability_gate": eg.capability_gate(n8s, s0n),
                      "S2_capability_gate": eg.capability_gate(n2, s0n), "C8_unscaled_capability_gate": eg.capability_gate(n8, s0n),
                      "not_strength_matchable": not eg.capability_gate(n8s, s0n)["pass"]})
    return ctx.save("P4_s2_c8", {"stage": "P4", "rho_min12": r12, "pairs": pairs, "kappas": kappas,
                                 "escalate_to_PI_train_time_penalty": eg.kappa_escalate(kappas),
                                 "note": "dry-run kappa values are logged, not thresholds"})


def stage_p5(ctx):
    p0, p3 = ctx.load("P0_s0_calibration"), ctx.load("P3_confirmation")
    fm = p0["m3"]["f_mask"]
    fb = bool(ctx.dry and fm is None)
    fm = 0.5 if fb else fm
    if fm is None or not p3.get("confirmed_effective"):
        return ctx.save("P5_masking_dryrun", {"stage": "P5", "skipped": True, "reason": "no f_mask from P0 or no confirmed S1'"})
    out = []
    for r in p3["tried"][-1]["runs"]:
        st = torch.load(r["checkpoint"], map_location=ctx.dev)
        b = ctx.build("S1p", **{k: v for k, v in st["config"].items() if k in ("gain_floor", "gain_init")})
        b.load_state_dict(st["build"]); b.eval()
        sysm = SystemV12(ctx.model, b)
        R, n = m3_strength_curve(ctx, sysm)
        sysm.remove()
        R_sup = float(R[int(np.argmin(np.abs(S_GRID - S_SUPRA)))])
        s_star = first_crossing(S_GRID, R, fm * R_sup)
        out.append({"seed": r["seed"], "s_star": s_star, "n_items": n,
                    "status": "ok" if s_star is not None else "target level not reachable"})
    return ctx.save("P5_masking_dryrun", {"stage": "P5", "f_mask": fm, "dry_run_fallback_used": fb, "per_seed": out,
                                          "note": "unmasked target/supra conditions only; masked conditions are not computed"})


def stage_p6(ctx):
    p0, p1, p2 = ctx.load("P0_s0_calibration"), ctx.load("P1_floor"), ctx.load("P2_lr_ign")
    f, r28, lr = p1["f_effective"], p0["rho_min28"], p2["lr_effective"]
    if f is None or lr is None:
        return ctx.save("P6_arm", {"stage": "P6", "skipped": True, "reason": "no chosen floor or lr_ign"})
    items = [it for it in ctx.task_items if it["M"] == 1]
    res = {}
    for steps in (ctx.args.steps, ctx.args.confirm_steps):
        res = {"steps": steps, "arms": {}}
        for arm, fa in (("A_floor0", 0.0), ("B_chosen_floor", f)):
            ci_lo, rows = {}, []
            for k in K_CAP_GRID:
                for seed in PILOT_SEEDS:
                    torch.manual_seed(seed)
                    b = ctx.build("S1p", gain_floor=fa, gain_init=(None if fa > 0 else 2 * f), k_cap=k)
                    tr = train(ctx, b, steps, seed, lr_ign=lr, task=True)
                    sysm = SystemV12(ctx.model, b)
                    acc = task_accuracy(ctx, sysm, items)
                    b.cfg.carry_cut = True; cut = task_accuracy(ctx, sysm, items); b.cfg.carry_cut = False
                    sysm.remove()
                    ev = ws_evaluate(ctx, b, r28)
                    ci_lo.setdefault(k, []).append(acc["ci95"][0])
                    rows.append({"k_cap": k, "seed": seed, "train": tr, "task_acc": acc, "carry_cut_acc": cut,
                                 "engagement_ctext": ev["engagement"], "capability_gate": ev["capability_gate"]})
            res["arms"][arm] = {"rows": rows, "default_k_cap": kcap_rule(ci_lo)}
        if res["arms"]["B_chosen_floor"]["default_k_cap"] is not None or steps == ctx.args.confirm_steps:
            break
    if res["arms"]["B_chosen_floor"]["default_k_cap"] is None:
        res["note"] = "task not learnable by S1' in this design (no k_cap above chance at 300 or 1000 steps); no more tuning"
    return ctx.save("P6_arm", {"stage": "P6", "f": f, "lr_ign": lr, "M": 1, "G_grid": G_GRID, "task_p": TASK_P,
                               "lambda": LAMBDA_ANS, **res,
                               "open_point": "the default-capacity rule is applied to arm B (chosen floor); arm A is descriptive"})


STAGES = {"P0": stage_p0, "P1": stage_p1, "P2": stage_p2, "P3": stage_p3, "P4": stage_p4, "P5": stage_p5, "P6": stage_p6}


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stages", default="P0,P1,P2,P3,P4,P5,P6")
    ap.add_argument("--dry-run", action="store_true", help="tiny random CPU model; no Gemma")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--allow-gpu", action="store_true", help="required for any non-CPU device")
    ap.add_argument("--model", default="google/gemma-4-E4B")
    ap.add_argument("--out", default=None)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--confirm-steps", type=int, default=None)
    ap.add_argument("--cost-steps", type=int, default=None, help="steps for the S2 vs S-full' per-step timing (P1)")
    ap.add_argument("--n-ctext", type=int, default=6)
    ap.add_argument("--n-cstim", type=int, default=6)
    ap.add_argument("--n-task", type=int, default=24)
    a = ap.parse_args(argv)
    check_device(a.device, a.allow_gpu, a.dry_run)
    if a.dry_run:
        a.out = a.out or str(ROOT / "results" / "pilot_v12_dryrun")
        a.steps = a.steps or 2; a.confirm_steps = a.confirm_steps or 3; a.cost_steps = a.cost_steps or 2
    else:
        a.out = a.out or str(ROOT / "results" / "pilot_v12")
        a.steps = a.steps or STEPS; a.confirm_steps = a.confirm_steps or CONFIRM_STEPS; a.cost_steps = a.cost_steps or 20
    check_path(a.out)
    return a


def main(argv=None):
    a = parse(argv)
    if not a.dry_run and s5_running():
        raise SystemExit("the S5 battery is running: one heavy job at a time (plan section 0, point 6)")
    ctx = Ctx(a)
    for s in a.stages.split(","):
        t0 = time.time()
        STAGES[s.strip()](ctx)
        print(f"{s} done in {time.time() - t0:.1f}s -> {ctx.out}", flush=True)


if __name__ == "__main__":
    main()
