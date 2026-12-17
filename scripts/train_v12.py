"""v1.2 training script (PROTOCOL_v1.2_DRAFT.md sections 4 and 6; CALIBRATION_PILOT_v1.2.md, revision notes R1-R6).
DRAFT, NOT FROZEN. New file; v1.0 / v1.1 training scripts and build.py are imported or left untouched, never changed.

Produces the checkpoints that scripts/run_battery_v12.py loads: <ckpt-dir>/<kind>_s<seed>_final.pt with keys
"build", "config" (+ provenance), for every trained kind and seed of the runner's instance list:
  S2, C8                         seeds {10, 11, 12, 13, 14}
  S1p, S3p, S4p, Sfull, C1, C10, P4   seeds {10, 11, 12}
C1 is the v1.0 parameter-matched dense adapter (build.Build, dense=True) with dense_hidden chosen so that its parameter
count matches S-full' (build.matched_dense_hidden).

Training (as v1.0 train_build.py and the pilot driver pilot_v12.train): WikiText-103 train chunks
(data/wikitext_train_6000x128.npy), next-token cross-entropy plus the build's auxiliary losses (monitor BCE for S3' and
S-full', self-model MSE for S4', P4 and S-full'), AdamW, batch BS x ACCUM, gradient clip 1.0, STEPS steps, base frozen.
Learning rates: LR for all parameters; the workspace ignition parameters (a, U, V, theta, sustain) of S1', C10 and S-full'
use LR_IGN (separate group, draft 4.2 point 1). S1' / C10 / S-full' broadcast: O2r (write_mode "rel"), gains
g_l = f + softplus(raw_l), g(0) = 2f. S4' keeps the v1.0 plain gain (R3).

After training each run is checked on calibration data only (C-text = validation chunks 100-199, C-OOD = #308):
  capability guard   training-failure rule (draft section 6): mean C-text NLL > S0 + 5% -> retrain once (same seed),
                     then report; capability gate (per-chunk NLL within log(1.02) of S0) recorded.
  workspace          S1', C10, S-full': basin-switch engagement check (F_sw, F_noise, rho_28 vs rho_min(28)), recorded.
  recurrence         S2: FB norm ratio vs rho_min(12), recorded.
  C8 match           C8_s vs S2_s on C-text: matched iff the median FB/residual ratio is within 10% of S2_s; otherwise
                     kappa_s = r_S2 / r_C8 (plan 5b), written to c8_kappa.json for the runner's --pilot-constants.
  monitor            S3', S-full': monitor BCE vs the BCE of max-softmax alone on C-text, recorded.
  step cost          S-full' vs S2 seconds per step; flagged if S-full' > 2x S2 (R3 point 11).

Orchestration (A5 style): the parent runs each training run in a fresh subprocess, in an order randomised with
TRAIN_ORDER_SEED, skips finished runs (final checkpoint present), resumes an interrupted run from its last checkpoint,
is SIGTERM-safe, and logs per run wall time, peak RSS and MPS memory in TRAIN_MANIFEST_v1.2.json together with the config
hash and the git commit. Non-CPU devices need --device and --allow-gpu. --dry-run uses the tiny random CPU model.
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

# ------------------------------------------------------------------ declared constants (revision note R6)
TRAIN_ORDER_SEED = 20261217        # default: randomised order of training runs (A5 style); fixed before freeze
SEEDS5 = (10, 11, 12, 13, 14)
SEEDS3 = (10, 11, 12)
TRAINED5 = ("S2", "C8")
TRAINED3 = ("S1p", "S3p", "S4p", "Sfull", "C1", "C10", "P4")
STEPS = 1000                       # default: as v1.0 and the pilot confirmation runs (plan section 4)
BS, ACCUM = 2, 2                   # default: as v1.0 train_build.py and pilot_v12
LR = 1e-3                          # default: as v1.0 (shared learning rate)
LR_IGN = 1e-3                      # PLACEHOLDER: set by pilot stages P2/P3 (lr_ign grid); 1e-3 = v1.0 shared rate meanwhile
GAIN_FLOOR_MULT = None             # PLACEHOLDER: f = k x rho_min(28), k chosen by pilot stage P1; None = not set yet
GAIN_FLOOR_DRY = 0.02              # dry-run only: arbitrary toy floor, not a pilot value
GRAD_CLIP = 1.0                    # default: as v1.0 / pilot_v12
WEIGHT_DECAY = 0.0                 # default: as v1.0
CKPT_EVERY = 100                   # default: as v1.0
LOG_EVERY = 20
FAIL_REL = 0.05                    # draft section 6 training-failure rule (held-out loss > S0 + 5%)
MAX_RETRAINS = 1                   # draft section 6: retrain once
STEP_COST_FLAG = 2.0               # R3 point 11
C8_TOL = 0.10                      # draft section 8 item 13
DATA_SEED_PERM = 1000              # permutation of the training chunks: default_rng(DATA_SEED_PERM + seed), as pilot_v12
PROTOCOL = ROOT / "docs" / "PROTOCOL_v1.2_DRAFT.md"


def trained_runs():
    out = [f"{k}_s{s}" for k in TRAINED5 for s in SEEDS5]
    out += [f"{k}_s{s}" for k in TRAINED3 for s in SEEDS3]
    return out


def randomised_order(runs, seed=TRAIN_ORDER_SEED):
    order = list(runs)
    np.random.default_rng(seed).shuffle(order)
    return order


def split_run(rid):
    kind, seed = rid.split("_s")
    return kind, int(seed)


# ------------------------------------------------------------------ guards and small helpers
class Refused(SystemExit):
    pass


def check_device(device, allow_gpu, dry_run):
    if dry_run and device != "cpu":
        raise Refused("--dry-run runs on CPU only")
    if device != "cpu" and not allow_gpu:
        raise Refused(f"device {device} needs --allow-gpu (no GPU job unless explicitly approved)")
    return device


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


def atomic_save(obj, path: Path):
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except Exception:
        return None


def sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()


# ------------------------------------------------------------------ environment
class Env:
    def __init__(self, a):
        import pilot_v12 as P
        self.a, self.P = a, P
        self.dev = a.device
        self.limit = float(os.environ.get("LCM_MEM_LIMIT_GB", "21"))
        cj = P.load_json(ROOT / "stimuli/v12/concepts_v1.2.json")
        self.concepts16 = cj["all16"]
        if a.dry_run:
            torch.manual_seed(0)
            self.model = P.ToyLM().to(self.dev).eval()
            rng = np.random.default_rng(0)
            mk = lambda n, T=32: np.concatenate([np.ones((n, 1), np.int64), rng.integers(19, 64, (n, T - 1))], 1)
            self.train_x, self.ctext, self.cood = mk(64), mk(8), mk(6)
            self.wcfg = dict(n_cand=4, m=8, k_sel=2, slots=2, rank=4, mon_hidden=8, sm_hidden=16, fb_hidden=16)
            self.data_files = {"train": "dry-run random tokens", "ctext": "dry-run random tokens", "cood": "dry-run random tokens"}
        else:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            AutoTokenizer.from_pretrained(a.model)
            dtype = torch.float32 if self.dev == "cpu" else torch.bfloat16
            self.model = AutoModelForCausalLM.from_pretrained(a.model, dtype=dtype).to(self.dev).eval()
            self.train_x = P.load_npy(ROOT / "data/wikitext_train_6000x128.npy")
            self.ctext = P.load_npy(ROOT / "data/wikitext_val_200x128.npy")[100:200]
            self.cood = P.load_npy(ROOT / "data/ood_v12/ood_calibration_pg308.npy")
            self.wcfg = {}
            self.data_files = {"train": "data/wikitext_train_6000x128.npy", "ctext": "data/wikitext_val_200x128.npy[100:200]",
                               "cood": "data/ood_v12/ood_calibration_pg308.npy"}
        for p in self.model.parameters():
            p.requires_grad_(False)
        from lcm.hooks import find_decoder_layers
        _, self.layers = find_decoder_layers(self.model)
        NL = self.NL = len(self.layers)
        self.d = self.model.get_input_embeddings().weight.shape[1]
        self.roles = dict(L_r=NL // 3, L_b=(2 * NL) // 3, L_lo=round(12 * NL / 42), L_hi=round(20 * NL / 42),
                          L_mon=(5 * NL) // 6)
        self.consts = json.loads(Path(a.pilot_constants).read_text()) if a.pilot_constants else {}
        self.cache = {}

    def guard(self):
        if self.dev == "mps":
            torch.mps.synchronize(); torch.mps.empty_cache()
            m = torch.mps.driver_allocated_memory() / 1e9
            if m > self.limit:
                print(f"ABORT memory {m:.1f} GB > {self.limit}", flush=True)
                sys.exit(3)

    def tens(self, arr):
        return torch.as_tensor(np.asarray(arr), dtype=torch.long, device=self.dev)

    # pilot constants
    def gain_floor(self):
        if "gain_floor" in self.consts:
            return float(self.consts["gain_floor"]), "pilot constants file"
        if self.a.dry_run:
            return GAIN_FLOOR_DRY, "dry-run toy floor (not a pilot value)"
        if GAIN_FLOOR_MULT is not None and "rho_min28" in self.consts:
            return GAIN_FLOOR_MULT * float(self.consts["rho_min28"]), "GAIN_FLOOR_MULT x rho_min(28)"
        raise SystemExit("gain floor f not set: it is set by pilot stage P1; pass --pilot-constants with gain_floor")

    def lr_ign(self):
        if "lr_ign" in self.consts:
            return float(self.consts["lr_ign"]), "pilot constants file"
        return LR_IGN, "placeholder LR_IGN (set by pilot stages P2/P3)"

    def rho_min(self, key):
        return float(self.consts[key]) if key in self.consts else None


def build_config_dict(b):
    from dataclasses import asdict
    return asdict(b.cfg)


def make_build(env, kind, seed):
    from lcm.architectures.build_v12 import make_build_v12, n_params
    from lcm.architectures.build import Build, BuildConfig, matched_dense_hidden
    torch.manual_seed(seed)
    info = {}
    if kind == "C1":
        ref = make_build_v12("Sfull", env.d, env.NL, **{**env.roles, **env.wcfg}, gain_floor=0.0, gain_init=0.1)
        target = n_params(ref)
        h = matched_dense_hidden(env.d, env.NL, target)
        roles = {k: v for k, v in env.roles.items() if k != "L_mon"}
        torch.manual_seed(seed)
        b = Build(BuildConfig(dense=True, dense_hidden=h, **roles), env.d, env.NL).to(env.dev)
        info.update(dense_hidden=h, target_params_sfull=target, c1_params=n_params(b))
        return b, info
    kw = {}
    if kind in ("S1p", "C10", "Sfull"):
        f, src = env.gain_floor()
        kw.update(gain_floor=f, gain_init=2 * f if f > 0 else 0.1, write_mode="rel")
        info.update(gain_floor=f, gain_floor_source=src)
    b = make_build_v12(kind, env.d, env.NL, **{**env.roles, **env.wcfg}, **kw).to(env.dev)
    return b, info


def wrap(env, b, kind):
    if kind == "C1":
        from lcm.architectures.build import System
        s = System(env.model, b, "C1")
        return s
    from lcm.architectures.build_v12 import SystemV12
    return SystemV12(env.model, b, kind)


def n_trainable(b):
    return sum(p.numel() for p in b.parameters() if p.requires_grad)


# ------------------------------------------------------------------ S0 reference on calibration data
@torch.no_grad()
def chunk_nll_list(sysm, env, X, bs=2):
    out = []
    for i in range(0, len(X), bs):
        x = env.tens(X[i:i + bs])
        lg = sysm(x).logits
        lp = torch.log_softmax(lg[:, :-1].float(), -1)
        out += (-lp.gather(-1, x[:, 1:, None]).squeeze(-1)).mean(1).cpu().tolist()
    return np.array(out)


@torch.no_grad()
def s0_reference(env):
    if "s0" in env.cache:
        return env.cache["s0"]
    from lcm.architectures.build_v12 import SystemV12
    s0 = SystemV12(env.model)
    h = []
    Lr = env.roles["L_r"]
    store = {}
    hk = env.layers[Lr].register_forward_hook(lambda m_, i_, o: store.__setitem__("h", (o[0] if isinstance(o, tuple) else o).detach().float().cpu()))
    try:
        for i in range(0, len(env.ctext), 2):
            s0(env.tens(env.ctext[i:i + 2]))
            h.append(store["h"])
    finally:
        hk.remove()
    r = {"nll_ctext": chunk_nll_list(s0, env, env.ctext), "nll_cood": chunk_nll_list(s0, env, env.cood), "h_read": h}
    env.cache["s0"] = r
    return r


# ------------------------------------------------------------------ one training run (child)
_STOP = {"flag": False}


def _child_term(signum, frame):
    _STOP["flag"] = True


def train_child(a):
    signal.signal(signal.SIGTERM, _child_term)
    t0 = time.time()
    rid = a.child
    kind, seed = split_run(rid)
    ck_dir, out = Path(a.ckpt_dir), Path(a.out)
    ck_dir.mkdir(parents=True, exist_ok=True)
    (out / "runs").mkdir(parents=True, exist_ok=True)
    final = ck_dir / f"{rid}_final.pt"
    last = ck_dir / f"{rid}_last.pt"
    env = Env(a)
    steps = a.steps if a.steps else (a.dry_steps if a.dry_run else STEPS)
    lr_ign, lr_ign_src = env.lr_ign()
    attempt = 0
    summaries = []
    while True:
        res = train_once(env, a, rid, kind, seed, steps, lr_ign, attempt, ck_dir, out, t0)
        if res.get("interrupted"):
            return 143
        summaries.append(res)
        if not res["training_failure_rule_5pct"] or attempt >= MAX_RETRAINS or a.no_retrain:
            break
        attempt += 1
        last.unlink(missing_ok=True)
        print(f"{rid}: training-failure rule triggered, retrain {attempt}", flush=True)
    best = summaries[-1]
    best["attempts"] = [{"attempt": s["attempt"], "nll_ctext_mean": s["nll_ctext_mean"],
                         "training_failure_rule_5pct": s["training_failure_rule_5pct"]} for s in summaries]
    best["retrained"] = len(summaries) > 1
    best["lr_ign_source"] = lr_ign_src
    st = torch.load(ck_dir / f"{rid}_candidate.pt", map_location="cpu", weights_only=False)
    atomic_save(st, final)
    (ck_dir / f"{rid}_candidate.pt").unlink(missing_ok=True)
    last.unlink(missing_ok=True)
    best["checkpoint"] = str(final)
    best["checkpoint_sha256"] = sha256_file(final)
    best["complete"] = True
    best["resources"] = {"peak_rss_bytes": peak_rss_bytes(), **mps_mem(a.device)}
    best["wall_seconds_child"] = round(time.time() - t0, 3)
    atomic_write(out / "runs" / f"{rid}.json", json.dumps(best, indent=1, default=_js) + "\n")
    print(f"CHILD DONE {rid} steps {steps} failed5pct {best['training_failure_rule_5pct']}", flush=True)
    return 0


def train_once(env, a, rid, kind, seed, steps, lr_ign, attempt, ck_dir, out, t0):
    from lcm.architectures.build_v12 import config_dict
    last = ck_dir / f"{rid}_last.pt"
    torch.manual_seed(seed + 100 * attempt); np.random.seed(seed)
    b, binfo = make_build(env, kind, seed + 100 * attempt)
    ign = b.ignition_parameters() if hasattr(b, "ignition_parameters") else []
    groups = [{"params": b.other_parameters() if ign else list(b.parameters()), "lr": LR}]
    if ign:
        groups.append({"params": ign, "lr": lr_ign})
    opt = torch.optim.AdamW(groups, weight_decay=WEIGHT_DECAY)
    step, elapsed_prev = 0, 0.0
    if last.exists() and attempt == 0:
        st = torch.load(last, map_location=env.dev, weights_only=False)
        if st.get("attempt", 0) == attempt and st.get("steps_total") == steps:
            b.load_state_dict(st["build"]); opt.load_state_dict(st["opt"]); step = st["step"]
            elapsed_prev = st.get("elapsed", 0.0)
            print(f"resume {rid} at step {step}", flush=True)
    sysm = wrap(env, b, kind)
    perm = np.random.default_rng(DATA_SEED_PERM + seed).permutation(len(env.train_x))
    logf = open(out / "runs" / f"{rid}.jsonl", "a")
    tt = time.time()
    b.train()
    interrupted = False
    steps_done_here = 0
    while step < steps:
        opt.zero_grad(); acc = {}
        for k in range(ACCUM):
            j = (step * ACCUM + k) * BS
            idx = perm[np.arange(j, j + BS) % len(perm)]
            x = env.tens(env.train_x[idx])
            lg = sysm(x).logits
            lm = F.cross_entropy(lg[:, :-1].float().reshape(-1, lg.shape[-1]), x[:, 1:].reshape(-1))
            aux = b.aux_losses(lg, x)
            loss = (lm + sum(aux.values())) / ACCUM
            loss.backward()
            for kk, v in {"lm": lm, **aux}.items():
                acc[kk] = acc.get(kk, 0.0) + float(v.detach()) / ACCUM
        torch.nn.utils.clip_grad_norm_(b.parameters(), GRAD_CLIP)
        opt.step()
        step += 1; steps_done_here += 1
        if step % LOG_EVERY == 0 or step == steps:
            env.guard()
            logf.write(json.dumps({"step": step, "attempt": attempt, **acc, "sec": round(elapsed_prev + time.time() - tt, 1)}) + "\n")
            logf.flush()
        if step % a.ckpt_every == 0 or _STOP["flag"]:
            atomic_save({"build": b.state_dict(), "opt": opt.state_dict(), "step": step, "attempt": attempt,
                         "steps_total": steps, "elapsed": elapsed_prev + time.time() - tt}, last)
        if _STOP["flag"]:
            interrupted = True
            break
    logf.close()
    train_seconds = elapsed_prev + time.time() - tt
    if interrupted:
        print(f"{rid}: SIGTERM at step {step}, checkpoint saved", flush=True)
        return {"interrupted": True}
    b.eval()
    sysm_eval = sysm
    checks = evaluate(env, b, sysm_eval, kind, seed)
    cfg = build_config_dict(b)
    st = {"build": {k: v.detach().cpu() for k, v in b.state_dict().items()}, "config": cfg, "kind": kind, "seed": seed,
          "tag": "train_v12", "attempt": attempt, "steps": steps, "dry_run": bool(a.dry_run)}
    atomic_save(st, ck_dir / f"{rid}_candidate.pt")
    if hasattr(sysm, "remove"):
        sysm.remove()
    finite = all(torch.isfinite(p).all().item() for p in b.parameters())
    run_cfg = {"kind": kind, "seed": seed, "steps": steps, "bs": BS, "accum": ACCUM, "lr": LR,
               "lr_ign": lr_ign if ign else None, "grad_clip": GRAD_CLIP, "weight_decay": WEIGHT_DECAY,
               "build_config": cfg, "data": env.data_files, "dry_run": bool(a.dry_run), "model": "tiny" if a.dry_run else a.model}
    return {"run": rid, "kind": kind, "seed": seed, "attempt": attempt, "steps": steps, "params": n_trainable(b),
            "build_info": binfo, "config": cfg, "run_config": run_cfg, "config_hash": config_hash(run_cfg),
            "git_commit": git_commit(), "finite": bool(finite), "train_seconds": round(train_seconds, 3),
            "sec_per_step": train_seconds / max(steps, 1), "device": a.device,
            "dtype": str(next(env.model.parameters()).dtype), "dry_run": bool(a.dry_run),
            "written": time.strftime("%Y-%m-%d %H:%M:%S %Z"), **checks}


def _js(o):
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.bool_):
        return bool(o)
    return str(o)


# ------------------------------------------------------------------ post-training checks on calibration data
@torch.no_grad()
def evaluate(env, b, sysm, kind, seed):
    from lcm import engagement_v12 as eg
    s0 = s0_reference(env)
    adds, ress, fb_a, fb_r, nll, mon_bce, msm_bce = [], [], [], [], [], [], []
    has_ws = kind in ("S1p", "C10", "Sfull")
    has_fb = kind in ("S2", "C8", "Sfull")
    has_mon = kind in ("S3p", "Sfull")
    for i in range(0, len(env.ctext), 2):
        x = env.tens(env.ctext[i:i + 2])
        lg = sysm(x).logits
        lp = torch.log_softmax(lg[:, :-1].float(), -1)
        nll += (-lp.gather(-1, x[:, 1:, None]).squeeze(-1)).mean(1).cpu().tolist()
        if has_ws and "bc_add" in b.diag:
            adds.append(b.diag["bc_add"].detach().float().cpu()); ress.append(b.diag["bc_res"].detach().float().cpu())
        if has_fb and "fb_add" in b.diag:
            fb_a.append(b.diag["fb_add"].detach().float().cpu()); fb_r.append(b.diag["fb_res"].detach().float().cpu())
        if has_mon and getattr(b, "conf", None) is not None:
            correct = (lp.argmax(-1) == x[:, 1:]).float()
            c = b.conf[:, :-1].detach().float().clamp(1e-5, 1 - 1e-5)
            mon_bce.append(float(F.binary_cross_entropy(c, correct)))
            msm = lp.exp().max(-1).values.clamp(1e-5, 1 - 1e-5)
            msm_bce.append(float(F.binary_cross_entropy(msm, correct)))
        env.guard()
    nll = np.array(nll)
    s0n = s0["nll_ctext"]
    nll_ood = chunk_nll_list(sysm, env, env.cood)
    out = {"nll_ctext_mean": float(nll.mean()), "s0_nll_ctext_mean": float(s0n.mean()),
           "nll_cood_mean": float(nll_ood.mean()), "s0_nll_cood_mean": float(s0["nll_cood"].mean()),
           "training_failure_rule_5pct": bool(nll.mean() > s0n.mean() * (1 + FAIL_REL)),
           "capability_gate": eg.capability_gate(nll, s0n),
           "capability_data": "C-text (validation chunks 100-199), R3 point 20"}
    if has_ws:
        rho28 = eg.median_ratio(torch.cat(adds), torch.cat(ress)) if adds else float("nan")
        h = s0["h_read"]
        bs = []
        for j in range(len(h)):
            if kind == "Sfull":
                # S-full' compute needs the pass-1 monitor inputs: run the system on the same C-text batch first
                sysm(env.tens(env.ctext[2 * j: 2 * j + 2]))
            bs.append(eg.basin_switch(b, h[j], h[(j + 1) % len(h)][: h[j].shape[0]], seed=j))
        F_sw = float(np.mean([r["F_sw"] for r in bs])); F_noise = float(np.mean([r["F_noise"] for r in bs]))
        small = float(np.mean([r["frac_small_w"] for r in bs]))
        r28 = env.rho_min("rho_min28")
        out["workspace"] = {"F_sw": F_sw, "F_noise": F_noise, "frac_small_w": small, "rho28": rho28, "rho_min28": r28,
                            "gains": b.gains().tolist() if hasattr(b, "gains") else None,
                            "kind_note": "C10 is the linear workspace control; the check is recorded, not required" if kind == "C10" else None}
        if r28 is not None:
            out["workspace"]["engagement"] = eg.workspace_engaged(F_sw, F_noise, rho28, r28, frac_small_w=small)
        else:
            out["workspace"]["engagement"] = "not evaluated: rho_min(28) not set (pilot stage P0)"
    if has_fb and fb_a:
        A, R_ = torch.cat(fb_a)[:, 1:], torch.cat(fb_r)[:, 1:]
        q = A / R_.clamp_min(1e-12)
        out["fb_ratio"] = {"median": float(q.median()), "mean": float(q.mean()), "rms": float(q.pow(2).mean().sqrt())}
        if kind == "S2":
            r12 = env.rho_min("rho_min12")
            out["recurrence_engagement"] = eg.recurrence_engaged(out["fb_ratio"]["median"], r12) if r12 is not None \
                else "not evaluated: rho_min(12) not set (pilot stage P0)"
    if has_mon and mon_bce:
        out["monitor"] = {"bce_monitor": float(np.mean(mon_bce)), "bce_maxsoftmax": float(np.mean(msm_bce)),
                          "monitor_below_maxsoftmax": bool(np.mean(mon_bce) < np.mean(msm_bce)),
                          "note": "margin not fixed by the drafts; difference recorded"}
    return out


def c8_match_and_step_cost(out: Path, ck_dir: Path):
    """C8 strength match per seed (plan 5b) and the S-full' vs S2 step-cost flag (R3 point 11), from finished run summaries."""
    runs = {}
    for p in sorted((out / "runs").glob("*_s*.json")):
        d = json.loads(p.read_text())
        if d.get("complete"):
            runs[d["run"]] = d
    match, kappa = {}, {}
    for s in SEEDS5:
        a_, b_ = runs.get(f"S2_s{s}"), runs.get(f"C8_s{s}")
        if a_ and b_ and "fb_ratio" in a_ and "fb_ratio" in b_:
            r2, r8 = a_["fb_ratio"]["median"], b_["fb_ratio"]["median"]
            ratio = r8 / max(r2, 1e-12)
            matched = (1 - C8_TOL) <= ratio <= (1 + C8_TOL)
            k = 1.0 if matched else r2 / max(r8, 1e-12)
            match[str(s)] = {"r_S2": r2, "r_C8": r8, "ratio": ratio, "matched": bool(matched), "kappa": k,
                             "kappa_outside_0.5_2": bool(k < 0.5 or k > 2.0),
                             "c8_capability_gate": b_["capability_gate"]}
            kappa[str(s)] = k
    cost = {}
    s2 = [d["sec_per_step"] for d in runs.values() if d["kind"] == "S2"]
    sf = [d["sec_per_step"] for d in runs.values() if d["kind"] == "Sfull"]
    if s2 and sf:
        ratio = float(np.mean(sf) / max(np.mean(s2), 1e-12))
        cost = {"sec_per_step_S2_mean": float(np.mean(s2)), "sec_per_step_Sfull_mean": float(np.mean(sf)),
                "ratio_sfull_over_s2": ratio, "flag_gt_2x": bool(ratio > STEP_COST_FLAG), "n_S2": len(s2), "n_Sfull": len(sf)}
    if kappa:
        atomic_write(out / "c8_kappa.json", json.dumps({"c8_kappa": kappa, "detail": match}, indent=1) + "\n")
    return {"c8_strength_match": match, "step_cost_sfull_vs_s2": cost}


# ------------------------------------------------------------------ parent orchestrator
_CHILD = {"proc": None}
_PSTOP = {"flag": False}


def _on_term(signum, frame):
    _PSTOP["flag"] = True
    p = _CHILD["proc"]
    if p is not None and p.poll() is None:
        p.send_signal(signal.SIGTERM)


def is_done(a, rid):
    f = Path(a.ckpt_dir) / f"{rid}_final.pt"
    j = Path(a.out) / "runs" / f"{rid}.json"
    if not (f.exists() and j.exists()):
        return False
    try:
        return bool(json.loads(j.read_text()).get("complete"))
    except Exception:
        return False


def child_argv(a, rid):
    argv = [sys.executable, "-u", str(Path(__file__).resolve()), "--child", rid, "--device", a.device, "--out", str(a.out),
            "--ckpt-dir", str(a.ckpt_dir), "--model", a.model, "--ckpt-every", str(a.ckpt_every)]
    for flag in ("dry_run", "allow_gpu", "no_retrain"):
        if getattr(a, flag):
            argv.append("--" + flag.replace("_", "-"))
    if a.steps:
        argv += ["--steps", str(a.steps)]
    if a.dry_run:
        argv += ["--dry-steps", str(a.dry_steps)]
    if a.pilot_constants:
        argv += ["--pilot-constants", str(a.pilot_constants)]
    return argv


def run_parent(a):
    out, ck_dir = Path(a.out), Path(a.ckpt_dir)
    (out / "runs").mkdir(parents=True, exist_ok=True)
    ck_dir.mkdir(parents=True, exist_ok=True)
    runs = a.runs.split(",") if a.runs else trained_runs()
    unknown = [r for r in runs if r not in trained_runs()]
    if unknown:
        raise SystemExit(f"unknown runs: {unknown}")
    man_p = out / "TRAIN_MANIFEST_v1.2.json"
    if man_p.exists():
        man = json.loads(man_p.read_text())
        if man["runs_requested"] != runs or man["order_seed"] != a.order_seed:
            raise SystemExit("existing manifest has a different run set or order seed; use a new --out")
        order = man["order"]
    else:
        order = randomised_order(runs, a.order_seed)
        man = {"tag": "train_v12", "draft": "DRAFT, NOT FROZEN", "created": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
               "git_commit": git_commit(), "order_seed": a.order_seed, "runs_requested": runs, "order": order,
               "mode": "in-process fallback" if a.in_process else "fresh subprocess per training run",
               "dry_run": bool(a.dry_run), "device": a.device, "ckpt_dir": str(ck_dir),
               "constants": {"STEPS": STEPS, "BS": BS, "ACCUM": ACCUM, "LR": LR, "LR_IGN": LR_IGN,
                             "GAIN_FLOOR_MULT": GAIN_FLOOR_MULT, "FAIL_REL": FAIL_REL, "MAX_RETRAINS": MAX_RETRAINS,
                             "STEP_COST_FLAG": STEP_COST_FLAG, "C8_TOL": C8_TOL},
               "pilot_constants_file": a.pilot_constants, "runs": []}
    man.setdefault("sessions", []).append({"start": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "pid": os.getpid(),
                                           "git_commit": git_commit()})
    signal.signal(signal.SIGTERM, _on_term)
    atomic_write(man_p, json.dumps(man, indent=1) + "\n")
    logf = open(out / "train_v12.log", "a")

    def log(msg):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        print(line, flush=True); logf.write(line + "\n"); logf.flush()

    log(f"start: {len(order)} runs, mode {man['mode']}, order seed {a.order_seed}")
    status = "finished"
    for pos, rid in enumerate(order):
        if _PSTOP["flag"]:
            status = "interrupted (SIGTERM)"; break
        if is_done(a, rid):
            log(f"skip (done) {rid}")
            continue
        t0 = time.time()
        rec = {"run": rid, "position": pos, "start": time.strftime("%Y-%m-%d %H:%M:%S %Z")}
        if a.in_process:
            fb = argparse.Namespace(**vars(a)); fb.child = rid
            try:
                rc = train_child(fb)
            except SystemExit as ex:
                rc = ex.code if isinstance(ex.code, int) else 1
            gc.collect()
            rec["child_pid"] = os.getpid()
        else:
            p = subprocess.Popen(child_argv(a, rid))
            _CHILD["proc"] = p
            rc = p.wait()
            _CHILD["proc"] = None
            rec["child_pid"] = p.pid
        rec["wall_seconds"] = round(time.time() - t0, 3)
        rec["exit_code"] = rc
        if rc == 0 and is_done(a, rid):
            d = json.loads((out / "runs" / f"{rid}.json").read_text())
            rec.update({"status": "done", **d["resources"], "config_hash": d["config_hash"], "git_commit": d["git_commit"],
                        "checkpoint_sha256": d["checkpoint_sha256"], "sec_per_step": d["sec_per_step"],
                        "training_failure_rule_5pct": d["training_failure_rule_5pct"], "retrained": d["retrained"]})
            log(f"DONE {rid} wall {rec['wall_seconds']}s peak RSS {rec['peak_rss_bytes'] / 1e6:.0f} MB")
        else:
            rec["status"] = "interrupted (SIGTERM)" if (_PSTOP["flag"] or rc == 143) else "failed"
            log(f"{rec['status']} {rid} exit {rc}")
        man["runs"].append(rec)
        atomic_write(man_p, json.dumps(man, indent=1) + "\n")
        if _PSTOP["flag"] or rc == 143:
            status = "interrupted (SIGTERM)"; break
        if rc != 0 and not a.keep_going:
            status = f"stopped after failure of {rid}"; break
    done = [r for r in order if is_done(a, r)]
    man.update(c8_match_and_step_cost(out, ck_dir))
    man["status"] = status
    man["n_done"], man["n_total"] = len(done), len(order)
    man["git_commit_last"] = git_commit()
    man["updated"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    atomic_write(man_p, json.dumps(man, indent=1) + "\n")
    if man.get("step_cost_sfull_vs_s2", {}).get("flag_gt_2x"):
        log("FLAG: S-full' step cost > 2x S2 (R3 point 11): tell the PI before the real runs")
    log(f"{status}: {len(done)}/{len(order)} complete")
    logf.close()
    return 143 if status.startswith("interrupted") else (0 if len(done) == len(order) else 1)


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry-run", action="store_true", help="tiny random CPU model")
    ap.add_argument("--dry-steps", type=int, default=6, help="steps per run in --dry-run")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--allow-gpu", action="store_true")
    ap.add_argument("--runs", default="", help="comma list, e.g. S2_s10,C8_s10 (default: all trained runs)")
    ap.add_argument("--steps", type=int, default=0, help="override STEPS")
    ap.add_argument("--ckpt-every", type=int, default=CKPT_EVERY)
    ap.add_argument("--out", default=None)
    ap.add_argument("--ckpt-dir", default=None)
    ap.add_argument("--model", default="google/gemma-4-E4B")
    ap.add_argument("--pilot-constants", default=None, help="JSON with gain_floor, lr_ign, rho_min28, rho_min12")
    ap.add_argument("--order-seed", type=int, default=TRAIN_ORDER_SEED)
    ap.add_argument("--in-process", action="store_true")
    ap.add_argument("--no-retrain", action="store_true")
    ap.add_argument("--keep-going", action="store_true")
    ap.add_argument("--child", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--print-order", action="store_true")
    return ap.parse_args(argv)


def main(argv=None):
    a = parse(argv)
    check_device(a.device, a.allow_gpu, a.dry_run)
    if a.out is None:
        a.out = str(ROOT / "results" / ("train_v12_dryrun" if a.dry_run else "train_v12"))
    if a.ckpt_dir is None:
        a.ckpt_dir = str(ROOT / "checkpoints" / ("gemma_v12_dryrun" if a.dry_run else "gemma_v12"))
    if a.print_order:
        print(json.dumps(randomised_order(a.runs.split(",") if a.runs else trained_runs(), a.order_seed)))
        return 0
    if a.child:
        return train_child(a)
    if not a.dry_run:
        r = subprocess.run(["pgrep", "-f", "run_s5_battery|pipeline_s5|train_s5"], capture_output=True, text=True)
        if r.stdout.strip():
            raise Refused("the S5 battery is running: one heavy job at a time")
    return run_parent(a)


if __name__ == "__main__":
    sys.exit(main())
