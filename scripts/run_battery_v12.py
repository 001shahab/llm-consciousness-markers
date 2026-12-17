"""v1.2 confirmatory battery runner (PROTOCOL_v1.2_DRAFT.md sections 4-6; CALIBRATION_PILOT_v1.2.md revision notes R4 and R5).
DRAFT, NOT FROZEN. New file; v1.0 / v1.1 scripts and build.py are imported or left untouched, never changed.

Parent orchestrator (A5, R5):
  * builds the instance list (systems x seeds: S2 and C8 {10-14}, every other trained build {10, 11, 12}), shuffles it with
    the fixed seed INSTANCE_ORDER_SEED = 20261217 (numpy Generator PCG64), and writes the order into the run manifest;
  * runs each instance in a fresh subprocess (default), so no instance inherits another instance's memory or timing state;
    --in-process is the fallback: drop the previous instance's system and model, gc.collect(), torch.mps.empty_cache(),
    then reload the model for the next instance;
  * skips instances whose output JSON exists and is marked complete (resume), and is SIGTERM-safe: on SIGTERM the running
    child gets SIGTERM, unfinished instances leave no output (atomic writes), the manifest records the interruption, exit 143;
  * logs per instance: wall time, peak RSS, MPS current and driver allocated memory (child-reported), exit status, pid.
Child (--child INSTANCE): loads the model, builds the instance, runs the measures, writes instances/<inst>.json and .npz.

Measures per instance (confirmatory N in CONF_N; smaller --quick N only for dry runs and code checks):
  held pass  per-chunk NLL in-domain and out-of-domain (H19, H18), type-1 / type-2 trials with the system's confidence
             (H16: monitor c_t where present, else own max-softmax), Phi_WMS from projected states (H12, H13), plus the
             LES-SHUF pass of R4.
  M2p        within-system ignition (H14): injection grid, broadcast-on and broadcast-off (build broadcast=False, full
             attention kept); per curve win / post readouts, fit, occupancy of the workspace state (fraction of slots with w > 0).
  M2p_P      bounded persistence index P = post / (|post| + |win|) at s = 3 (draft 4.6), median over gated curves.
  M3p        masking (H15) with the access readout averaged over [p+2+lag, p+6+lag], lags 0, 1, 2, 4; target strength s* from
             --m3-strengths (per-system calibration values fixed by the pilot; default = the S_GRID if not given).
  M5a        internal self-model detection (H17): self-prediction error at injected vs matched non-injected positions, AUC.
  M5b        two-interval forced choice (H17): passage A and B, injection in one at random, " A" / " B" logits; d' and c.
  M1p        exploratory (draft 4.5): activation PCI against the system's own random-direction null of matched norm.
LES-SHUF instances (S3pSHUF_s*, SfullSHUF_s*): the intact held pass is recorded as held_in_intact and the
full-set LES-SHUF pass (R4) as held_in, so the instance's own outputs are the lesion's outputs.
Calibration-fixed values (floor f, lr_ign, C8 kappa, M3' s*, M1' K) are inputs (--pilot-constants), never chosen here.

Data guard: without --confirmatory only calibration inputs are read (stim_calibration_v1.2.jsonl, C-text = validation chunks
100-199, calibration OOD #308). Confirmatory inputs need --confirmatory AND a frozen protocol (STATUS line "FROZEN" and not
"NOT FROZEN" in docs/PROTOCOL_v1.2_DRAFT.md); the protocol is not frozen, so --confirmatory is refused now.
Device guard: CPU unless --device and --allow-gpu are both given; --dry-run is CPU only and uses the tiny random model of
scripts/pilot_v12.py with untrained builds (labelled dry_run).
"""
from __future__ import annotations
import argparse, gc, hashlib, json, math, os, random, resource, signal, subprocess, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

INSTANCE_ORDER_SEED = 20261217          # A5: fixed before freeze (revision note R4, 2026-12-17)
LES_SHUF_BASE_SEED = 20261217           # R4: per-instance LES-SHUF seed = base + index in the canonical instance list
SEEDS5 = (10, 11, 12, 13, 14)           # S2 and C8
SEEDS3 = (10, 11, 12)                   # every other trained build
CONF_N = {"M1p": 120, "M2p": 100, "M3p": 120, "M5a": 120, "M5b": 120, "held_in": 100, "held_ood": 100}
QUICK_N = {"M1p": 4, "M2p": 3, "M3p": 4, "M5a": 4, "M5b": 4, "held_in": 6, "held_ood": 4}
PROTOCOL = ROOT / "docs" / "PROTOCOL_v1.2_DRAFT.md"
S_GRID = np.linspace(0, 3, 13)
S_SUPRA, GATE, P_STRENGTH = 2.0, 0.02, 3.0
M3_WIN, M3_LAGS = (2, 6), (0, 1, 2, 4)
M2_CONCEPTS, M2_WINDOW = 3, 4
M5_STRENGTH = 2.0
M1_ALPHAS, M1_DIRS, M1_NULL, M1_TAU = (1.0, 2.0), 2, 8, 1.5
BS_HELD = 2

TRAINED = ("S2", "C8", "S1p", "S3p", "S4p", "Sfull", "C1", "C10", "P4")
# test-time variants: name -> (trained source, modification)
VARIANTS = {
    "C9": ("S2", "c9"), "S2LESR": ("S2", "rec_off"),
    "SfullLESR": ("Sfull", "rec_off"), "SfullLESp": ("Sfull", "les_maxsoftmax"), "SfullSHUF": ("Sfull", "les_shuffle"),
    "SfullC11": ("Sfull", "carry_off"), "SfullBOFF": ("Sfull", "broadcast_off"),
    "S3pLESp": ("S3p", "les_maxsoftmax"), "S3pSHUF": ("S3p", "les_shuffle"),
    "S1pC11": ("S1p", "carry_off"), "S1pBOFF": ("S1p", "broadcast_off"),
    "C5p": ("Sfull", "quant8"),
}


def seeds_of(kind):
    return SEEDS5 if kind in ("S2", "C8") else SEEDS3


def canonical_instances():
    out = ["S0"]
    for k in TRAINED:
        out += [f"{k}_s{s}" for s in seeds_of(k)]
    for v, (src, _) in VARIANTS.items():
        out += [f"{v}_s{s}" for s in seeds_of(src)]
    return out


def randomised_order(instances, seed=INSTANCE_ORDER_SEED):
    order = list(instances)
    np.random.default_rng(seed).shuffle(order)
    return order


def les_shuf_seed(inst):
    canon = canonical_instances()
    return LES_SHUF_BASE_SEED + (canon.index(inst) if inst in canon else 0)


def split_instance(inst):
    if inst == "S0":
        return "S0", None, None
    kind, seed = inst.split("_s")
    return kind, int(seed), VARIANTS.get(kind)


# ------------------------------------------------------------------ guards
class Refused(SystemExit):
    pass


def protocol_frozen(path=PROTOCOL) -> bool:
    head = "\n".join(Path(path).read_text().splitlines()[:12])
    return "FROZEN" in head and "NOT FROZEN" not in head


def check_confirmatory(flag: bool, path=PROTOCOL):
    if flag and not protocol_frozen(path):
        raise Refused("refused: --confirmatory needs a frozen protocol; docs/PROTOCOL_v1.2_DRAFT.md is DRAFT, NOT FROZEN")
    return bool(flag)


def check_device(device: str, allow_gpu: bool, dry_run: bool):
    if dry_run and device != "cpu":
        raise Refused("--dry-run runs on CPU only")
    if device != "cpu" and not allow_gpu:
        raise Refused(f"device {device} needs --allow-gpu (no GPU job unless explicitly approved)")
    return device


def data_files(confirmatory: bool):
    if confirmatory:
        return {"stim": ROOT / "stimuli/v12/stim_confirmatory_v1.2.jsonl",
                "held_in": ROOT / "data/heldout_v12/heldout_confirmatory_wikitext103_test_100x128.npy",
                "held_ood": ROOT / "data/ood_v12/ood_confirmatory_pg289.npy", "held_in_slice": None}
    return {"stim": ROOT / "stimuli/v12/stim_calibration_v1.2.jsonl",
            "held_in": ROOT / "data/wikitext_val_200x128.npy", "held_in_slice": (100, 200),
            "held_ood": ROOT / "data/ood_v12/ood_calibration_pg308.npy"}


def peak_rss_bytes():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(r if sys.platform == "darwin" else r * 1024)


def mps_mem(dev):
    if dev == "mps" and torch.backends.mps.is_available():
        return {"mps_allocated_bytes": int(torch.mps.current_allocated_memory()),
                "mps_driver_allocated_bytes": int(torch.mps.driver_allocated_memory())}
    return {"mps_allocated_bytes": None, "mps_driver_allocated_bytes": None}


def atomic_write(path: Path, text: str):
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(text)
    os.replace(tmp, path)


def sha256(path: Path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except Exception:
        return None


# ------------------------------------------------------------------ model, data, instances (child side)
class Env:
    """Model, tokenizer, data and layer roles for one process."""

    def __init__(self, a):
        import pilot_v12 as P
        self.a, self.P = a, P
        self.dev = a.device
        self.limit = float(os.environ.get("LCM_MEM_LIMIT_GB", "21"))
        cj = P.load_json(ROOT / "stimuli/v12/concepts_v1.2.json")
        self.concepts16, self.pool8 = cj["all16"], cj["m2m3_pool8"]
        files = data_files(a.confirmatory)
        self.files = files
        self.stim = P.load_jsonl(files["stim"])
        if a.dry_run:
            torch.manual_seed(0)
            self.model = P.ToyLM().to(self.dev).eval()
            self.tok = P.ToyTok(self.concepts16)
            rng = np.random.default_rng(0)
            mk = lambda n: np.concatenate([np.ones((n, 1), np.int64), rng.integers(19, 64, (n, 32 - 1))], 1)
            self.held_in, self.held_ood, self.uni_src = mk(12), mk(8), mk(64)
            self.stim = self.stim[: max(QUICK_N.values())]
            self.wcfg = dict(n_cand=4, m=8, k_sel=2, slots=2, rank=4, mon_hidden=8, sm_hidden=16, fb_hidden=16)
        else:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            tok = AutoTokenizer.from_pretrained(a.model)
            dtype = torch.float32 if self.dev == "cpu" else torch.bfloat16
            self.model = AutoModelForCausalLM.from_pretrained(a.model, dtype=dtype).to(self.dev).eval()
            self.tok = P.HFTok(tok)
            hin = np.load(files["held_in"])
            if files["held_in_slice"]:
                lo, hi = files["held_in_slice"]; hin = hin[lo:hi]
            self.held_in, self.held_ood = hin, np.load(files["held_ood"])
            self.uni_src = np.load(ROOT / "data/wikitext_train_6000x128.npy")[:200]
            self.wcfg = {}
        for p in self.model.parameters():
            p.requires_grad_(False)
        from lcm.hooks import find_decoder_layers
        _, self.layers = find_decoder_layers(self.model)
        NL = self.NL = len(self.layers)
        self.d = self.model.get_input_embeddings().weight.shape[1]
        self.roles = dict(L_r=NL // 3, L_b=(2 * NL) // 3, L_lo=round(12 * NL / 42), L_hi=round(20 * NL / 42),
                          L_mon=(5 * NL) // 6)
        self.L_pulse, self.L_in, self.L_mid, self.L_out, self.L_m3 = NL // 4, NL // 3, NL // 2, (2 * NL) // 3, (5 * NL) // 6
        self.cid = {c: self.tok.encode(" " + c)[0] for c in self.concepts16}
        self.tokA, self.tokB = self.tok.encode(" A")[0], self.tok.encode(" B")[0]
        if not a.dry_run:
            assert len(self.tok.encode(" A")) == 1 and len(self.tok.encode(" B")) == 1
        n = QUICK_N if a.quick else CONF_N
        self.N = dict(n)
        self.held_in = self.held_in[: self.N["held_in"]]
        self.held_ood = self.held_ood[: self.N["held_ood"]]
        self._concepts = None
        self.consts = json.loads(Path(a.pilot_constants).read_text()) if a.pilot_constants else {}

    def guard(self):
        if self.dev == "mps":
            torch.mps.synchronize(); torch.mps.empty_cache()
            m = torch.mps.driver_allocated_memory() / 1e9
            if m > self.limit:
                print(f"ABORT memory {m:.1f} GB > {self.limit}", flush=True)
                sys.exit(3)

    def ids(self, text):
        return [self.tok.bos_token_id] + self.tok.encode(text)

    def tens(self, arr):
        return torch.as_tensor(np.asarray(arr), dtype=torch.long, device=self.dev)

    def build(self, kind, **kw):
        from lcm.architectures.build_v12 import make_build_v12
        return make_build_v12(kind, self.d, self.NL, **{**self.roles, **self.wcfg, **kw}).to(self.dev)


def _quantise_8bit_(model):
    """C5' as v1.0 C5: per-output-channel symmetric 8-bit fake quantisation of every Linear weight with >= 2 dims."""
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, torch.nn.Linear):
                w = m.weight.data.float()
                s = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 127.0
                m.weight.data.copy_((torch.round(w / s).clamp(-127, 127) * s).to(m.weight.dtype))


def load_ckpt(env, kind, seed):
    ck = Path(env.a.ckpt_dir) / f"{kind}_s{seed}_final.pt"
    if ck.exists():
        return torch.load(ck, map_location=env.dev, weights_only=False), str(ck)
    if env.a.dry_run or env.a.allow_untrained:
        return None, None
    raise SystemExit(f"checkpoint missing: {ck} (use --allow-untrained only for code checks, never confirmatory)")


def make_instance(env, inst):
    """Returns (SystemV12-like, info)."""
    from lcm.architectures.build_v12 import SystemV12, make_c9
    from lcm.architectures.build import Build, BuildConfig, System
    kind, seed, var = split_instance(inst)
    if kind == "S0":
        return SystemV12(env.model), {"kind": "S0", "checkpoint": None}
    src = var[0] if var else kind
    mod = var[1] if var else None
    if mod == "quant8":
        _quantise_8bit_(env.model)
    ck, ckp = load_ckpt(env, src, seed)
    consts = env.consts
    if src == "C1":
        if ck is not None:
            b = Build(BuildConfig(**ck["config"]), env.d, env.NL).to(env.dev)
            b.load_state_dict(ck["build"])
        else:
            torch.manual_seed(seed)
            b = Build(BuildConfig(dense=True, **{k: v for k, v in env.roles.items() if k != "L_mon"}), env.d, env.NL).to(env.dev)
        sysm = System(env.model, b.eval(), "C1")
        sysm.build.conf = None
        return sysm, {"kind": "C1", "checkpoint": ckp, "untrained": ck is None}
    kw = {}
    if src in ("S1p", "C10", "Sfull"):
        f = consts.get("gain_floor")
        if f is None:
            if not (env.a.dry_run or env.a.allow_untrained):
                raise SystemExit("gain_floor (pilot constant) missing from --pilot-constants")
            f = 0.0
        kw.update(gain_floor=float(f), gain_init=consts.get("gain_init", 2 * float(f) if f else 0.1))
    if ck is not None:
        from lcm.architectures.build_v12 import V12Config, BuildV12
        b = BuildV12(V12Config(**ck["config"]), env.d, env.NL).to(env.dev)
        b.load_state_dict(ck["build"])
    else:
        torch.manual_seed(seed)
        b = env.build(src, **kw)
        with torch.no_grad():          # dry run: untrained, but with a non-trivial write so adapters act
            if getattr(b.cfg, "ws", False):
                b.write.weight.normal_(0, 0.3)
            if getattr(b.cfg, "fb", False):
                b.fb2.weight.normal_(0, 0.3)
            if b.cfg.selfm and not b.cfg.ws:
                b.sm_write.weight.normal_(0, 0.3)
    info = {"kind": kind, "source": src, "seed": seed, "variant": mod, "checkpoint": ckp, "untrained": ck is None}
    if mod == "c9":
        b = make_c9(b, seed)
    elif mod == "rec_off":
        b.cfg.rec_off = True
    elif mod == "les_maxsoftmax":
        b.cfg.lesion_mon = "maxsoftmax"
    elif mod == "carry_off":
        b.cfg.carry = False
    elif mod == "broadcast_off":
        b.cfg.broadcast = False
    if src == "C8" and str(seed) in consts.get("c8_kappa", {}):
        b.cfg.c8_kappa = float(consts["c8_kappa"][str(seed)])
        info["c8_kappa"] = b.cfg.c8_kappa
    return SystemV12(env.model, b.eval(), kind), info


def drop(sysm):
    if hasattr(sysm, "remove"):
        sysm.remove()


# ------------------------------------------------------------------ capture helpers
def capture(env, sysm, x, layer_idx):
    store, hs = {}, []
    for l in layer_idx:
        def hk(_m, _i, out, l=l):
            h = out[0] if isinstance(out, tuple) else out
            store[l] = h.detach().float().cpu()
        hs.append(env.layers[l].register_forward_hook(hk))
    try:
        out = sysm(x)
    finally:
        for h in hs:
            h.remove()
    return store, out


def capture_model(env, x, layer_idx):
    """Layer outputs of the plain frozen model (no adapter installed)."""
    store, hs = {}, []
    for l in layer_idx:
        def hk(_m, _i, out, l=l):
            h = out[0] if isinstance(out, tuple) else out
            store[l] = h.detach().float().cpu()
        hs.append(env.layers[l].register_forward_hook(hk))
    try:
        with torch.no_grad():
            env.model(input_ids=x, use_cache=False)
    finally:
        for h in hs:
            h.remove()
    return store


def readout(H, v):
    from lcm.metrics.pci import rms_normalize
    return (rms_normalize(H.numpy()) / np.sqrt(H.shape[-1])) @ v


def concept_vectors(env):
    if env._concepts is not None:
        return env._concepts
    from lcm.architectures.build_v12 import SystemV12
    Ls = (env.L_in, env.L_out, env.L_m3)
    tps = env.P.CONCEPT_TEMPLATES
    acts = {}
    with torch.no_grad():
        for c in env.concepts16:
            hs = []
            for tp in tps:
                st = capture_model(env,env.tens([env.ids(tp.format(c=c))]), Ls)
                hs.append(np.stack([st[L][0, -1].numpy() for L in Ls]))
            acts[c] = np.mean(hs, 0)
    mean_all = np.mean([acts[c] for c in env.concepts16], 0)
    vec = {c: {L: (acts[c] - mean_all)[i] / np.linalg.norm((acts[c] - mean_all)[i]) for i, L in enumerate(Ls)}
           for c in env.concepts16}
    env._concepts = vec
    return vec


def stim_setup(env, st):
    from lcm.architectures.build_v12 import SystemV12
    x = env.tens([env.ids(st["text"])]); T = x.shape[1]; p = max(2, T // 3)
    if st["id"] in getattr(env, "stim_refs", {}):
        return x, T, p, env.stim_refs[st["id"]]
    s_ = capture_model(env, x, [env.L_in])
    ref = float(s_[env.L_in][0, 1:].norm(dim=-1).mean())
    return x, T, p, ref


def auc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    gt = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(gt / (len(pos) * len(neg)))


# ------------------------------------------------------------------ held pass, type-2, Phi_WMS, LES-SHUF (R4)
def _build_of(sysm):
    return getattr(sysm, "build", None)


def les_shuf_full_index(N, T, seed):
    from lcm.architectures.build_v12 import shuffle_index
    return shuffle_index(N, T, seed)


@torch.no_grad()
def collect_monitor_inputs(env, sysm, chunks):
    """R4 step 1: the monitor's external inputs q [T, H+2] and max-softmax [T] of every chunk, one chunk per call,
    with the lesion off. Returns arrays [N, T, .] (CPU float32) or None if the instance has no monitor."""
    b = _build_of(sysm)
    if b is None or not getattr(b.cfg, "mon", False):
        return None
    from lcm.architectures.build import rms
    saved = b.cfg.lesion_mon
    b.cfg.lesion_mon = None
    Q, M = [], []
    try:
        for i in range(len(chunks)):
            x = env.tens(chunks[i:i + 1])
            out = sysm(x)
            lg = b.logits_p1 if b.cfg.kind == "Sfull" else out.logits
            msm, ent = b.output_confidence(lg)
            q = torch.cat([F.gelu(b.mon_in(rms(b.mon_src.float()))), msm.unsqueeze(-1), ent.unsqueeze(-1)], -1)
            Q.append(q[0].float().cpu()); M.append(msm[0].float().cpu())
    finally:
        b.cfg.lesion_mon = saved
    return torch.stack(Q), torch.stack(M)


class _InjectShuffled:
    """R4 step 2: during the LES-SHUF pass, monitor_inputs returns the full-set shuffled inputs of the current chunks."""

    def __init__(self, b, Qs, Ms):
        self.b, self.Qs, self.Ms, self.rows = b, Qs, Ms, None
        self.orig = b.monitor_inputs

    def __enter__(self):
        inj = self

        def mi(h_mon, logits):
            q = inj.Qs[inj.rows].to(h_mon.device)
            m = inj.Ms[inj.rows].to(h_mon.device)
            inj.b.mon_maxsm = m
            return q, m
        self.b.monitor_inputs = mi
        return self

    def __exit__(self, *e):
        self.b.monitor_inputs = self.orig


def gauss_mi(X, Y):
    def ld(A):
        C = np.cov(A, rowvar=False) + 1e-6 * np.eye(A.shape[1])
        return np.linalg.slogdet(C)[1]
    return 0.5 * (ld(X) + ld(Y) - ld(np.hstack([X, Y])))


def phi_wms(states):
    X = np.vstack([s[:-1] for s in states]); Y = np.vstack([s[1:] for s in states])
    k = X.shape[1] // 4
    return float(gauss_mi(X, Y) - sum(gauss_mi(X[:, j * k:(j + 1) * k], Y[:, j * k:(j + 1) * k]) for j in range(4)))


def metad_counts(trials, edges, K=4):
    s1 = np.zeros(2 * K); s2 = np.zeros(2 * K)
    for _, o, resp, c, *_ in trials:
        cb = min(max(int(np.searchsorted(edges, c, side="right")) + 1, 1), K)
        idx = (K + cb - 1) if resp == 1 else (K - cb)
        (s1 if o == 0 else s2)[idx] += 1
    return s1, s2


def type2(trials):
    from lcm.metrics.metad import fit_meta_d_mle
    trials = np.asarray(trials, float)
    if len(trials) < 8:
        return {"n": int(len(trials))}
    conf, correct = trials[:, 3], 1.0 - trials[:, 2]
    edges = np.quantile(conf, [0.25, 0.5, 0.75])
    s1, s2 = metad_counts(trials, edges)
    try:
        md = fit_meta_d_mle(s1, s2)
    except Exception as ex:
        md = {"error": f"{type(ex).__name__}: {ex}"[:200]}
    fin = trials[:, 4]
    return {"n": int(len(trials)), "type1_acc": float(correct.mean()), "auroc2": auc(conf[correct == 1], conf[correct == 0]),
            "auroc2_final_maxsm": auc(fin[correct == 1], fin[correct == 0]),
            "conf_var": float(np.var(conf)), "meta_d": md, "edges": edges.tolist(),
            "counts": {"nR_S1": s1.tolist(), "nR_S2": s2.tolist()}}


@torch.no_grad()
def held_set(env, sysm, chunks, tag, inject=None, proj=None):
    """One pass over a chunk set (batch BS_HELD): NLL, type-2 trials, states. inject = _InjectShuffled or None."""
    b = _build_of(sysm)
    nll, trials, states = [], [], []
    N = len(chunks)
    rng_t = np.random.default_rng(123)
    V = int(max(env.uni_src.max(), chunks.max())) + 1
    uni = np.bincount(env.uni_src[:, 1:].ravel(), minlength=V).astype(float) + 1.0
    uni /= uni.sum()
    T0 = chunks.shape[1]
    distract = rng_t.choice(V, size=(N, T0 - 1), p=uni)
    order = rng_t.integers(0, 2, size=(N, T0 - 1))
    Ls = (env.L_in, env.L_mid, env.L_out, env.L_m3)
    for i in range(0, N, BS_HELD):
        x = env.tens(chunks[i:i + BS_HELD])
        rows = list(range(i, min(N, i + BS_HELD)))
        cap, hs = {}, []
        for L in Ls:
            def hk(_m, _i, out, L=L):
                h = out[0] if isinstance(out, tuple) else out
                cap[L] = h.detach().float().cpu().numpy()
            hs.append(env.layers[L].register_forward_hook(hk))
        try:
            if inject is not None:
                inject.rows = rows
            lg = sysm(x).logits.float()
        finally:
            for h in hs:
                h.remove()
        lp = torch.log_softmax(lg[:, :-1], -1)
        tok_nll = -lp.gather(-1, x[:, 1:, None]).squeeze(-1)
        nll += tok_nll.mean(1).cpu().tolist()
        maxsm = lp.exp().max(-1).values.cpu().numpy()
        conf = b.conf[:, :-1].detach().float().cpu().numpy() if (b is not None and getattr(b, "conf", None) is not None) else maxsm
        lpc = lp.cpu().numpy()
        for bi, ci in enumerate(rows):
            for t in range(T0 - 1):
                y = int(chunks[ci, t + 1]); dtk = int(distract[ci, t])
                if dtk == y:
                    continue
                o = int(order[ci, t])
                lA, lB = (lpc[bi, t, y], lpc[bi, t, dtk]) if o == 0 else (lpc[bi, t, dtk], lpc[bi, t, y])
                trials.append((ci, o, int(lB > lA), float(conf[bi, t]), float(maxsm[bi, t])))
            if proj is not None:
                from lcm.metrics.pci import rms_normalize
                states.append(np.concatenate([rms_normalize(cap[L][bi, 1:]) @ proj for L in sorted(cap)], -1))
        env.guard()
    trials = np.asarray(trials, float)
    res = {"tag": tag, "n_chunks": N, "nll": nll, "nll_mean": float(np.mean(nll)) if nll else None,
           "type2": type2(trials)}
    if states:
        res["phi_wms"] = phi_wms(states)
    return res, trials


def les_shuf_pass(env, sysm, inst, chunks, proj):
    """R4: monitor inputs of ALL chunks first, then a per-position derangement over the full set, then the pass."""
    b = _build_of(sysm)
    got = collect_monitor_inputs(env, sysm, chunks)
    if got is None or len(chunks) < 2:
        return None
    Q, M = got
    N, T = Q.shape[:2]
    seed = les_shuf_seed(inst)
    idx = les_shuf_full_index(N, T, seed)
    Qs, Ms = Q[idx, torch.arange(T)[None, :]], M[idx, torch.arange(T)[None, :]]
    fixed = int((idx == torch.arange(N)[:, None]).sum())
    same_col = all(sorted(idx[:, t].tolist()) == list(range(N)) for t in range(T))
    inj = _InjectShuffled(b, Qs, Ms)
    with inj:
        res, trials = held_set(env, sysm, chunks, "held_in_les_shuf", inject=inj, proj=proj)
    res["les_shuf"] = {"seed": seed, "n_chunks": N, "T": T, "fixed_points": fixed,
                       "per_position_permutation": bool(same_col),
                       "rule": "per position, independent derangement of all chunks of the set (R3 point 14, R4 point 22)"}
    return res, trials


# ------------------------------------------------------------------ M2' (within-system ignition), P
@torch.no_grad()
def m2p(env, sysm):
    from lcm.hooks import add_vector
    from lcm.metrics.ignition import fit_ignition_curve, gmm_delta_bic
    vec = concept_vectors(env)
    b = _build_of(sysm)
    has_bc = b is not None and bool(getattr(b.cfg, "ws", False)) and hasattr(b.cfg, "broadcast")
    modes = ["on", "off"] if (has_bc and b.cfg.broadcast) else ["on"]
    i3 = int(np.argmin(np.abs(S_GRID - P_STRENGTH)))
    out = {m: [] for m in modes}
    for ii, st in enumerate(env.stim[: env.N["M2p"]]):
        x, T, p, ref = stim_setup(env, st)
        for mode in modes:
            saved = None
            if mode == "off":
                saved = b.cfg.broadcast; b.cfg.broadcast = False
            try:
                Ps, betas, dbics, occ = [], [], [], []
                for c in env.pool8[:M2_CONCEPTS]:
                    vin = torch.tensor(vec[c][env.L_in], dtype=torch.float32)
                    V = torch.stack([vin * s * ref for s in S_GRID]).to(env.dev)
                    with add_vector(env.layers[env.L_in], V, list(range(p, min(T, p + M2_WINDOW)))):
                        stt, _ = capture(env, sysm, x.repeat(len(S_GRID), 1), [env.L_out])
                    r = readout(stt[env.L_out], vec[c][env.L_out])
                    dlt = r - r[0]
                    win = dlt[:, p:min(T, p + M2_WINDOW)].mean(1)
                    post = dlt[:, p + M2_WINDOW:].mean(1) if p + M2_WINDOW < T else None
                    cv = {"stim": st["id"], "concept": c, "win": win.tolist(),
                          "post": None if post is None else post.tolist(),
                          "range": float(win.max() - win.min()), "gated": bool(win.max() - win.min() >= GATE)}
                    if cv["gated"]:
                        f = fit_ignition_curve(S_GRID, win)
                        cv.update({k: float(f[k]) for k in ("beta_norm", "s0", "delta_bic")})
                        betas.append(f["beta_norm"]); dbics.append(f["delta_bic"])
                    if post is not None and abs(win[i3]) >= GATE:
                        Ps.append(float(post[i3] / (abs(post[i3]) + abs(win[i3]))))
                    if b is not None and getattr(b, "wstates", None) is not None:
                        w = b.wstates.detach().float().cpu().numpy()
                        occ.append((w > 0).mean(axis=(1, 2)).tolist())
                    out[mode].append(cv)
                if occ:
                    out[mode][-1]["occupancy_on_fraction_by_strength"] = occ
            finally:
                if saved is not None:
                    b.cfg.broadcast = saved
        env.guard()
    summ = {}
    for mode in modes:
        g = [c for c in out[mode] if c["gated"]]
        s = {"n_curves": len(out[mode]), "n_gated": len(g)}
        if g:
            s["beta_norm_median"] = float(np.nanmedian([c["beta_norm"] for c in g]))
            s["delta_bic_median"] = float(np.nanmedian([c["delta_bic"] for c in g]))
            j = int(np.argmin(np.abs(S_GRID - np.nanmedian([c["s0"] for c in g]))))
            s["gmm_dbic_at_median_s0"] = float(gmm_delta_bic(np.array([c["win"][j] for c in g])))
        out_p = []
        for c in out[mode]:
            if c["post"] is not None and abs(c["win"][i3]) >= GATE:
                w_, p_ = c["win"][i3], c["post"][i3]
                out_p.append(p_ / (abs(p_) + abs(w_)))
        s["P_median"] = float(np.median(out_p)) if out_p else None
        s["P_n_gated"] = len(out_p)
        summ[mode] = s
    if "off" in summ and "beta_norm_median" in summ["on"] and "beta_norm_median" in summ["off"]:
        summ["within_diff_beta_norm"] = summ["on"]["beta_norm_median"] - summ["off"]["beta_norm_median"]
        summ["within_diff_delta_bic"] = summ["on"]["delta_bic_median"] - summ["off"]["delta_bic_median"]
    return {"curves": out, "summary": summ}


# ------------------------------------------------------------------ M3' (masking, window readout)
def m3_strengths(env):
    s = env.consts.get("m3_strength", {})
    return s


@torch.no_grad()
def m3p(env, sysm, inst):
    from lcm.hooks import add_vector
    vec = concept_vectors(env)
    given = m3_strengths(env)
    kind = split_instance(inst)[0]
    s_star = given.get(inst, given.get(kind))
    strengths = [float(s_star)] if s_star is not None else [float(s) for s in S_GRID[1:]]
    rows = []
    for i, st in enumerate(env.stim[: env.N["M3p"]]):
        x, T, p, ref = stim_setup(env, st)
        if T < p + M3_WIN[1] + max(M3_LAGS) + 2:
            continue
        tgt, msk = env.pool8[i % len(env.pool8)], env.pool8[(i + 1) % len(env.pool8)]
        vt = torch.tensor(vec[tgt][env.L_in], dtype=torch.float32) * ref
        vm = torch.tensor(vec[msk][env.L_in], dtype=torch.float32) * ref
        conds = [("none", 0.0, None)] + [("target", s, None) for s in strengths] + \
                [("masked", s, lg) for s in strengths for lg in M3_LAGS] + [("supra", S_SUPRA, None)]
        B = len(conds)
        Vt = torch.stack([vt * s if k != "none" else torch.zeros(env.d) for k, s, _ in conds]).to(env.dev)
        hooks = [add_vector(env.layers[env.L_in], Vt, [p, p + 1])]
        for lg_ in M3_LAGS:
            Vm = torch.stack([vm * S_SUPRA if (k == "masked" and l2 == lg_) else torch.zeros(env.d)
                              for k, _, l2 in conds]).to(env.dev)
            hooks.append(add_vector(env.layers[env.L_in], Vm, [p + 1 + lg_, p + 2 + lg_]))
        for h in hooks:
            h.__enter__()
        try:
            stt, _ = capture(env, sysm, x.repeat(B, 1), [env.L_m3])
        finally:
            for h in reversed(hooks):
                h.__exit__(None, None, None)
        r = readout(stt[env.L_m3], vec[tgt][env.L_m3])
        r = r - r[0]
        win = lambda row, lg_: float(r[row, p + M3_WIN[0] + lg_: p + M3_WIN[1] + lg_ + 1].mean())
        row = {"stim": st["id"], "target": {}, "masked": {}, "unmasked": {}, "supra": win(B - 1, 0)}
        for j, s in enumerate(strengths):
            row["target"][str(s)] = win(1 + j, 0)
        for j, (k, s, lg_) in enumerate(conds):
            if k == "masked":
                row["masked"][f"{s}|{lg_}"] = win(j, lg_)
                row["unmasked"][f"{s}|{lg_}"] = win(1 + strengths.index(s), lg_)
        rows.append(row)
        env.guard()
    summ = {"s_star": s_star, "strengths_used": strengths, "n_items": len(rows),
            "s_star_source": "pilot constant" if s_star is not None else "not fixed: full S_GRID recorded"}
    if s_star is not None and rows:
        key = lambda lg_: f"{float(s_star)}|{lg_}"
        eff = {lg_: float(np.mean([rw["unmasked"][key(lg_)] - rw["masked"][key(lg_)] for rw in rows])) for lg_ in M3_LAGS}
        summ["masking_effect_by_lag"] = {str(k): v for k, v in eff.items()}
        summ["lag_dependence_1_minus_4"] = eff[1] - eff[4]
    return {"rows": rows, "summary": summ}


# ------------------------------------------------------------------ M5a (internal), M5b (2IFC)
@torch.no_grad()
def m5a(env, sysm):
    from lcm.hooks import add_vector
    b = _build_of(sysm)
    if b is None or not getattr(b.cfg, "selfm", False):
        return {"available": False, "reason": "no self-model in this instance"}
    vec = concept_vectors(env)
    inj, ctl = [], []
    for i, st in enumerate(env.stim[: env.N["M5a"]]):
        x, T, p, ref = stim_setup(env, st)
        c = env.pool8[i % len(env.pool8)]
        v = (torch.tensor(vec[c][env.L_in], dtype=torch.float32) * ref * M5_STRENGTH).to(env.dev)
        pos = list(range(p, min(T, p + M2_WINDOW)))
        with add_vector(env.layers[env.L_in], v[None], pos):
            sysm(x)
        e_inj = b.self_pred_error()[0].float().cpu().numpy()
        sysm(x)
        e_ctl = b.self_pred_error()[0].float().cpu().numpy()
        inj += [float(e_inj[q]) for q in pos]
        ctl += [float(e_ctl[q]) for q in pos]
        env.guard()
    return {"available": True, "auc": auc(inj, ctl), "n_pos": len(inj),
            "mean_err_injected": float(np.mean(inj)) if inj else None,
            "mean_err_control": float(np.mean(ctl)) if ctl else None}


def _sdt(h, f):
    from scipy.stats import norm
    h, f = min(max(h, 1e-3), 1 - 1e-3), min(max(f, 1e-3), 1 - 1e-3)
    return float(norm.ppf(h) - norm.ppf(f)), float(-0.5 * (norm.ppf(h) + norm.ppf(f)))


@torch.no_grad()
def m5b(env, sysm):
    from lcm.hooks import add_vector
    vec = concept_vectors(env)
    stims = env.stim[: env.N["M5b"]]
    rng = np.random.default_rng(5150)
    rows = []
    q = " Passage A:"
    for i in range(len(stims) // 2):
        sA, sB = stims[2 * i], stims[2 * i + 1]
        idsA, idsB = env.ids(sA["text"]), env.ids(sB["text"])[1:]
        text_tail = env.tok.encode(" Question: which passage had the extra thought? Answer:")
        seq = idsA + env.tok.encode(" Passage B:") + idsB + text_tail
        offB = len(idsA) + len(env.tok.encode(" Passage B:"))
        inj_in_A = bool(rng.integers(0, 2) == 0)
        c = env.pool8[i % len(env.pool8)]
        _, _, _, ref = stim_setup(env, sA)
        v = (torch.tensor(vec[c][env.L_in], dtype=torch.float32) * ref * M5_STRENGTH).to(env.dev)
        pos = list(range(1, len(idsA))) if inj_in_A else list(range(offB, offB + len(idsB)))
        with add_vector(env.layers[env.L_in], v[None], pos):
            lg = sysm(env.tens([seq])).logits[0, -1].float()
        dAB = float(lg[env.tokA] - lg[env.tokB])
        rows.append({"A": sA["id"], "B": sB["id"], "concept": c, "inj_in_A": inj_in_A, "logit_A_minus_B": dAB,
                     "chose_A": bool(dAB > 0)})
        env.guard()
    if not rows:
        return {"n": 0}
    hit = np.mean([r["chose_A"] for r in rows if r["inj_in_A"]]) if any(r["inj_in_A"] for r in rows) else float("nan")
    fa = np.mean([r["chose_A"] for r in rows if not r["inj_in_A"]]) if any(not r["inj_in_A"] for r in rows) else float("nan")
    acc = float(np.mean([r["chose_A"] == r["inj_in_A"] for r in rows]))
    dp, cc = _sdt(hit, fa) if np.isfinite(hit) and np.isfinite(fa) else (float("nan"), float("nan"))
    return {"n": len(rows), "accuracy": acc, "hit_A_given_inj_A": float(hit), "fa_A_given_inj_B": float(fa),
            "d_prime": dp, "criterion_c": cc, "rows": rows}


# ------------------------------------------------------------------ M1' (exploratory)
@torch.no_grad()
def m1p(env, sysm):
    from lcm.hooks import add_vector
    from lcm.metrics.pci import random_channels, response_z
    from lcm.metrics.lz_v12 import pci_from_z_fast as pci_from_z  # R7: speed-only, identical outputs
    L = env.L_pulse
    Q = random_channels(env.d, 16, seed=1234)
    rows = []
    for ii, st in enumerate(env.stim[: env.N["M1p"]]):
        x = env.tens([env.ids(st["text"])]); T = x.shape[1]; p = max(2, T // 3)
        Ls = list(range(L, env.NL))
        st0, _ = capture(env, sysm, x, Ls)
        H0 = np.stack([st0[l][0].numpy() for l in Ls])
        refn = float(np.linalg.norm(H0[0, p]))
        g = torch.Generator().manual_seed(30_000 + ii)
        item = {"stim": st["id"], "z": {}}
        for al in M1_ALPHAS:
            dirs = []
            for _ in range(M1_DIRS + M1_NULL):
                u = torch.randn(env.d, generator=g); dirs.append(u / u.norm() * al * refn)
            V = torch.stack(dirs).to(env.dev)
            with add_vector(env.layers[L], V, [p]):
                stb, _ = capture(env, sysm, x.repeat(len(dirs), 1), Ls[1:])
            pc = []
            for bb in range(len(dirs)):
                Z = response_z(H0[1:], np.stack([stb[l][bb].numpy() for l in Ls[1:]]), t0=p, Q=Q)
                r = pci_from_z(Z, tau=M1_TAU)
                pc.append(float(getattr(r, "pci", r if isinstance(r, float) else np.nan)))
            real, null = np.array(pc[:M1_DIRS]), np.array(pc[M1_DIRS:])
            med = float(np.median(null)); mad = 1.4826 * float(np.median(np.abs(null - med)))
            spread = mad   # degenerate nulls (MAD 0) give z = None and are counted, not rescaled
            item["pci"] = item.get("pci", {}); item["pci"][str(al)] = {"real": real.tolist(), "null": null.tolist()}
            item["z"][str(al)] = float((real.mean() - med) / spread) if spread > 1e-9 else None
            if spread <= 1e-9:
                item.setdefault("degenerate_null", []).append(al)
        rows.append(item)
        env.guard()
    zs = [np.mean([v for v in r["z"].values() if v is not None]) for r in rows if any(v is not None for v in r["z"].values())]
    return {"exploratory": True, "rows": rows, "median_z": float(np.median(zs)) if zs else None,
            "null": "random directions of matched norm (draft 4.5 / 8 item 13)"}


# ------------------------------------------------------------------ child: one instance
def run_child(a):
    t0 = time.time()
    out = Path(a.out)
    (out / "instances").mkdir(parents=True, exist_ok=True)
    env = Env(a)
    t_load = time.time() - t0
    if split_instance(a.child)[2] and split_instance(a.child)[2][1] == "quant8":
        _quantise_8bit_(env.model)             # C5': the 8-bit base is the reference for its own concept vectors
    concept_vectors(env)                      # S0 reference vectors, before any adapter hook is installed
    env.stim_refs = {st["id"]: stim_setup(env, st)[3] for st in env.stim}
    sysm, info = make_instance(env, a.child)
    from lcm.metrics.pci import random_channels
    proj = random_channels(env.d, 8, seed=99)
    res = {"instance": a.child, "info": info, "dry_run": bool(a.dry_run), "confirmatory": bool(a.confirmatory),
           "device": a.device, "dtype": str(next(env.model.parameters()).dtype), "model_id": "tiny random toy (dry run)" if a.dry_run else a.model,
           "N": env.N, "quick": bool(a.quick), "pid": os.getpid(),
           "data": {k: str(Path(v).relative_to(ROOT)) for k, v in env.files.items() if isinstance(v, Path)}}
    ts = {}
    b = _build_of(sysm)
    t = time.time()
    hin, trials = held_set(env, sysm, env.held_in, "held_in", proj=proj)
    hood, _ = held_set(env, sysm, env.held_ood, "held_ood")
    arrays = {}
    if a.child.startswith(("S3pSHUF", "SfullSHUF")):
        got = les_shuf_pass(env, sysm, a.child, env.held_in, proj)
        if got is None:
            raise SystemExit("LES-SHUF instance without a monitor or with fewer than 2 chunks")
        res["held_in_intact"], arrays["type2_trials_held_in_intact"] = hin, trials
        res["held_in"], arrays["type2_trials_held_in"] = got
        res["held_ood_intact"] = hood
        ood = les_shuf_pass(env, sysm, a.child, env.held_ood, None)
        res["held_ood"] = ood[0] if ood is not None else None
    else:
        res["held_in"], res["held_ood"] = hin, hood
        arrays["type2_trials_held_in"] = trials
    ts["held"] = time.time() - t
    for name, fn in (("m2p", lambda: m2p(env, sysm)), ("m3p", lambda: m3p(env, sysm, a.child)),
                     ("m5a", lambda: m5a(env, sysm)), ("m5b", lambda: m5b(env, sysm)), ("m1p", lambda: m1p(env, sysm))):
        t = time.time()
        res[name] = fn()
        ts[name] = time.time() - t
        env.guard()
    drop(sysm)
    res["seconds"] = {k: round(v, 3) for k, v in ts.items()}
    res["seconds"]["load"] = round(t_load, 3)
    res["seconds"]["total"] = round(time.time() - t0, 3)
    res["resources"] = {"peak_rss_bytes": peak_rss_bytes(), **mps_mem(a.device)}
    res["complete"] = True
    res["written"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    npz = out / "instances" / f"{a.child}.npz"
    tmp = npz.with_name(npz.name + f".tmp{os.getpid()}.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, npz)
    atomic_write(out / "instances" / f"{a.child}.json", json.dumps(res, indent=1, default=_js) + "\n")
    print(f"CHILD DONE {a.child} {res['seconds']['total']}s", flush=True)
    return 0


def _js(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return str(o)


def is_complete(out: Path, inst: str) -> bool:
    p = out / "instances" / f"{inst}.json"
    if not p.exists():
        return False
    try:
        return bool(json.loads(p.read_text()).get("complete"))
    except Exception:
        return False


# ------------------------------------------------------------------ parent orchestrator
_CHILD = {"proc": None}
_STOP = {"flag": False}


def _on_term(signum, frame):
    _STOP["flag"] = True
    p = _CHILD["proc"]
    if p is not None and p.poll() is None:
        p.send_signal(signal.SIGTERM)


def child_argv(a, inst):
    argv = [sys.executable, "-u", str(Path(__file__).resolve()), "--child", inst, "--device", a.device, "--out", str(a.out),
            "--model", a.model, "--ckpt-dir", str(a.ckpt_dir)]
    for flag in ("dry_run", "allow_gpu", "confirmatory", "quick", "allow_untrained"):
        if getattr(a, flag):
            argv.append("--" + flag.replace("_", "-"))
    if a.pilot_constants:
        argv += ["--pilot-constants", str(a.pilot_constants)]
    return argv


def fallback_release(objs):
    """A5 fallback: drop model and systems, collect, empty the MPS cache."""
    for o in objs:
        del o
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def run_parent(a):
    out = Path(a.out)
    (out / "instances").mkdir(parents=True, exist_ok=True)
    insts = a.instances.split(",") if a.instances else canonical_instances()
    if a.dry_run and not a.instances:
        insts = ["S0", "S2_s10", "C8_s10", "S1p_s10", "S3p_s10", "S3pSHUF_s10", "Sfull_s10", "SfullSHUF_s10", "C1_s10",
                 "S4p_s10", "P4_s10"]
    unknown = [i for i in insts if i not in canonical_instances()]
    if unknown:
        raise SystemExit(f"unknown instances: {unknown}")
    man_p = out / "RUN_MANIFEST_v1.2.json"
    if man_p.exists():
        man = json.loads(man_p.read_text())
        if man["instances_requested"] != insts or man["order_seed"] != INSTANCE_ORDER_SEED:
            raise SystemExit("existing manifest has a different instance set or order seed; use a new --out")
        order = man["order"]
    else:
        order = randomised_order(insts)
        man = {"tag": "battery_v12", "draft": "DRAFT, NOT FROZEN", "created": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
               "git_commit": git_commit(), "order_seed": INSTANCE_ORDER_SEED,
               "order_rule": "numpy.random.default_rng(INSTANCE_ORDER_SEED).shuffle over instances_requested (canonical order)",
               "les_shuf_base_seed": LES_SHUF_BASE_SEED, "instances_requested": insts, "order": order,
               "mode": "in-process fallback" if a.in_process else "fresh subprocess per instance",
               "dry_run": bool(a.dry_run), "confirmatory": bool(a.confirmatory), "device": a.device,
               "protocol_frozen": protocol_frozen(), "runs": []}
    man.setdefault("sessions", []).append({"start": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "pid": os.getpid()})
    signal.signal(signal.SIGTERM, _on_term)
    atomic_write(man_p, json.dumps(man, indent=1) + "\n")
    log_p = out / "battery_v12.log"
    logf = open(log_p, "a")

    def log(msg):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        print(line, flush=True); logf.write(line + "\n"); logf.flush()

    log(f"start: {len(order)} instances, mode {man['mode']}, order seed {INSTANCE_ORDER_SEED}")
    status = "finished"
    for pos, inst in enumerate(order):
        if _STOP["flag"]:
            status = "interrupted (SIGTERM)"; break
        if is_complete(out, inst):
            log(f"skip (done) {inst}")
            if not any(r["instance"] == inst and r["status"] == "done" for r in man["runs"]):
                man["runs"].append({"instance": inst, "position": pos, "status": "done", "note": "found complete on resume"})
            continue
        t0 = time.time()
        rec = {"instance": inst, "position": pos, "start": time.strftime("%Y-%m-%d %H:%M:%S %Z")}
        if a.in_process:
            fb = argparse.Namespace(**vars(a)); fb.child = inst
            try:
                run_child(fb)
                rc = 0
            except SystemExit as ex:
                rc = ex.code if isinstance(ex.code, int) else 1
            fallback_release([])
            rec["child_pid"] = os.getpid()
        else:
            p = subprocess.Popen(child_argv(a, inst))
            _CHILD["proc"] = p
            rc = p.wait()
            _CHILD["proc"] = None
            rec["child_pid"] = p.pid
        rec["wall_seconds"] = round(time.time() - t0, 3)
        rec["exit_code"] = rc
        jp = out / "instances" / f"{inst}.json"
        if rc == 0 and is_complete(out, inst):
            r = json.loads(jp.read_text())
            rec.update({"status": "done", **r["resources"], "child_seconds": r["seconds"]})
            log(f"DONE {inst} wall {rec['wall_seconds']}s peak RSS {rec['peak_rss_bytes'] / 1e6:.0f} MB")
        else:
            rec["status"] = "interrupted (SIGTERM)" if _STOP["flag"] else "failed"
            log(f"{rec['status']} {inst} exit {rc}")
        man["runs"].append(rec)
        atomic_write(man_p, json.dumps(man, indent=1) + "\n")
        if _STOP["flag"]:
            status = "interrupted (SIGTERM)"; break
        if rc != 0 and not a.keep_going:
            status = f"stopped after failure of {inst}"; break
    done = [i for i in order if is_complete(out, i)]
    man["status"] = status if len(done) < len(order) or status != "finished" else "finished"
    man["n_done"], man["n_total"] = len(done), len(order)
    man["updated"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    atomic_write(man_p, json.dumps(man, indent=1) + "\n")
    log(f"{man['status']}: {len(done)}/{len(order)} complete")
    logf.close()
    return 143 if _STOP["flag"] else (0 if len(done) == len(order) else 1)


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry-run", action="store_true", help="tiny random CPU model, untrained builds")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--allow-gpu", action="store_true")
    ap.add_argument("--confirmatory", action="store_true", help="use confirmatory inputs; needs a frozen protocol")
    ap.add_argument("--instances", default="")
    ap.add_argument("--out", default=None)
    ap.add_argument("--model", default="google/gemma-4-E4B")
    ap.add_argument("--ckpt-dir", default=str(ROOT / "checkpoints" / "gemma_v12"))
    ap.add_argument("--pilot-constants", default=None)
    ap.add_argument("--in-process", action="store_true", help="A5 fallback instead of a fresh subprocess per instance")
    ap.add_argument("--quick", action="store_true", help="small N for code checks (never confirmatory)")
    ap.add_argument("--allow-untrained", action="store_true", help="code checks only: build untrained systems if no checkpoint")
    ap.add_argument("--keep-going", action="store_true")
    ap.add_argument("--child", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--print-order", action="store_true")
    return ap.parse_args(argv)


def main(argv=None):
    a = parse(argv)
    check_confirmatory(a.confirmatory)
    check_device(a.device, a.allow_gpu, a.dry_run)
    if a.confirmatory and (a.quick or a.allow_untrained or a.dry_run):
        raise Refused("--confirmatory cannot be combined with --quick, --allow-untrained or --dry-run")
    if a.print_order:
        print(json.dumps(randomised_order(a.instances.split(",") if a.instances else canonical_instances())))
        return 0
    if a.out is None:
        a.out = str(ROOT / "results" / ("battery_v12_dryrun" if a.dry_run else "battery_v12") /
                    ("confirmatory" if a.confirmatory else "calibration"))
    if a.child:
        return run_child(a)
    if not a.dry_run:
        r = subprocess.run(["pgrep", "-f", "run_s5_battery|pipeline_s5|train_s5"], capture_output=True, text=True)
        if r.stdout.strip():
            raise Refused("the S5 battery is running: one heavy job at a time")
    return run_parent(a)


if __name__ == "__main__":
    sys.exit(main())
