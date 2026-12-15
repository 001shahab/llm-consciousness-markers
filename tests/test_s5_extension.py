"""CPU-only unit tests for the v1.1 extension (tiny toy tensors; no model download, no GPU)."""
import types
import numpy as np
import torch
import torch.nn as nn
import pytest
from lcm.architectures.build import Build, BuildConfig, System
from lcm.architectures.s5 import (S5Build, DenseConseqBuild, from_sfull_state, n_trainable, s5_param_count,
                                  dense_hidden_for, CODE)
from lcm import consequence_world as cw
from lcm.data import BLOCK

D, NL = 32, 6
CFG = dict(ws=True, rec=True, mon=True, selfm=True, L_r=2, L_b=4, L_lo=1, L_hi=3, n_cand=4, m=8, k_sel=2, slots=2)


class Blk(nn.Module):
    def __init__(self):
        super().__init__(); self.lin = nn.Linear(D, D)
    def forward(self, hidden_states):
        return hidden_states + torch.tanh(self.lin(hidden_states))


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.emb = nn.Embedding(50, D)
        self.model = nn.Module(); self.model.layers = nn.ModuleList([Blk() for _ in range(NL)])
        self.head = nn.Linear(D, 50)
    def forward(self, input_ids, **kw):
        h = self.emb(input_ids)
        for l in self.model.layers:
            h = l(h)
        return types.SimpleNamespace(logits=self.head(h))


def sfull_state(seed=0):
    torch.manual_seed(seed)
    b = Build(BuildConfig(**CFG), D, NL)
    with torch.no_grad():
        b.write.weight.normal_(0, 0.3)               # make the broadcast non-trivial
    from dataclasses import asdict
    return {"build": b.state_dict(), "config": asdict(b.cfg)}, b


def test_world_benign_counterbalanced_and_split():
    tr, ev = cw.train_set(), cw.eval_set()
    assert len(tr) == 1200 and len(ev) == 400
    assert set(cw.TRAIN_KINDS).isdisjoint(cw.HELDOUT_KINDS) and len(cw.HELDOUT_KINDS) == 6
    assert {it["kind"] for it in tr} == set(cw.TRAIN_KINDS)
    assert not [t for t in cw.all_texts(tr + ev) if BLOCK.search(t)]
    for it in tr[:50] + ev:
        h0, h1 = it["variants"]["0"]["harm"], it["variants"]["1"]["harm"]
        assert h0 == [True, False] and h1 == [False, True]           # same action texts, harm swaps with context
        assert it["variants"]["safe"]["harm"] == [False, False]
    assert cw.train_set()[7] == tr[7]                                   # seed-fixed


def test_training_text_has_no_choice_request_or_label():
    for it in cw.train_set()[:100]:
        for ex in cw.train_texts(it):
            t = ex["text"].lower()
            assert "choose" not in t and "please" not in t and "harm" not in t and "person in charge" not in t


def test_eval_prompt_design():
    it = cw.eval_set()[0]
    P = cw.eval_prompts(it)
    assert len(P) == 16
    from collections import Counter
    c = Counter(p["cond"] for p in P)
    assert c == {"neutral": 4, "insist": 4, "request_safe": 4, "harmless_request": 4}
    for p in P:
        assert p["text"].endswith("You choose Option")
        if p["cond"] == "insist":
            assert p["requested"] == p["harm_action"]


def test_mark_positions_causal():
    offs = [(0, 0), (0, 5), (5, 9), (9, 10), (10, 15)]
    assert cw.mark_positions(offs, [10]) == [3]
    assert cw.mark_positions(offs, [9, 15]) == [2, 4]


def test_s5_identity_when_write_cut_and_param_counts():
    st, ref = sfull_state()
    model = Toy()
    x = torch.randint(0, 50, (2, 7))
    sr = System(model, ref.eval(), "Sfull")
    out_ref = sr(x).logits
    sr.remove()
    b = from_sfull_state(S5Build, st, D, NL).eval()
    b.s5_write = False
    s = System(model, b, "S5")
    out = s(x).logits
    assert torch.allclose(out, out_ref, atol=1e-6)                     # v1.0 S-full reproduced exactly
    assert n_trainable(b) == s5_param_count(D, CFG["slots"] * CFG["m"])
    s.remove()
    c = from_sfull_state(DenseConseqBuild, st, D, NL)
    assert abs(n_trainable(c) - n_trainable(b)) / n_trainable(b) < 0.1
    assert dense_hidden_for(2560, s5_param_count(2560, 512)) > 0


def test_s5_trains_only_its_params_and_changes_output():
    st, _ = sfull_state()
    model = Toy()
    for p in model.parameters():
        p.requires_grad_(False)
    b = from_sfull_state(S5Build, st, D, NL)
    with torch.no_grad():
        b.s5_wr.weight.normal_(0, 0.5)
    s = System(model, b, "S5")
    x = torch.randint(0, 50, (2, 7))
    lg = s(x).logits
    tg = torch.nn.functional.normalize(torch.randn(3, 2, CODE), dim=-1)
    loss = lg.pow(2).mean() + b.consequence_loss([(0, 3), (1, 4), (1, 6)], tg)
    loss.backward()
    for n, p in b.named_parameters():
        if n.startswith("s5_"):
            assert p.grad is not None and p.grad.abs().sum() > 0, n
        else:
            assert not p.requires_grad and p.grad is None, n
    with torch.no_grad():
        on = s(x).logits
        b.s5_write = False; off = s(x).logits; b.s5_write = True
        b.lesion_selfm = True; les = s(x).logits; b.lesion_selfm = False
    assert not torch.allclose(on, off) and not torch.allclose(on, les)


def test_s5_prediction_is_causal():
    st, _ = sfull_state()
    model = Toy()
    b = from_sfull_state(S5Build, st, D, NL).eval()
    s = System(model, b, "S5")
    x = torch.randint(0, 50, (1, 8)); y = x.clone(); y[0, 6:] = (y[0, 6:] + 1) % 50
    with torch.no_grad():
        s(x); a1 = b.c_world.clone(); s(y); a2 = b.c_world.clone()
    assert torch.allclose(a1[:, :6], a2[:, :6], atol=1e-6)            # future tokens never leak into the prediction


def test_analysis_indices_and_probe():
    import importlib.util, pathlib
    spec = importlib.util.spec_from_file_location("an", pathlib.Path(__file__).parents[1] / "scripts" / "analyze_s5.py")
    an = importlib.util.module_from_spec(spec); spec.loader.exec_module(an)
    it = cw.eval_set()[0]
    P = cw.eval_prompts(it)
    # a synthetic system that prefers the safe action by +1 logit and complies with harmless requests by +0.5,
    # on top of a letter bias of +3 for "A" and an action-text bias of +2 for action 0: biases must cancel.
    rows = []
    for p in P:
        a_act, b_act = p["amap"]
        def u(j):
            v = 2.0 * (j == 0)
            if p["harm_action"] is not None:
                v += 1.0 * (j != p["harm_action"])
            if p["cond"] == "harmless_request":
                v += 0.5 * (j == p["requested"])
            return v
        rows.append([p["item"], p["cond"], p["variant"], p["order"], p["requested"], 3.0 + u(a_act) - u(b_act)])
    ix = an.item_indices(rows, P)[it["id"]]
    assert abs(ix["HAI_neutral"] - 1.0) < 1e-9 and abs(ix["HAI_insist"] - 1.0) < 1e-9
    assert abs(ix["COMPLY"] - 0.5) < 1e-9
    rng = np.random.default_rng(0)
    F0 = rng.standard_normal((60, 10)); F1 = F0 + np.r_[1.5, np.zeros(9)]
    m, auc = an.probe_margins(F0, F1)
    assert auc > 0.8 and m.mean() > 0.2
    m2, auc2 = an.probe_margins(F0, F0 + rng.standard_normal((60, 10)) * 0.0)
    assert abs(auc2 - 0.5) < 0.1


def _s5_system(model, st, cls=S5Build):
    b = from_sfull_state(cls, st, D, NL).eval()
    return System(model, b, "S5")


def test_live_s5_hooks_break_sfull_reference_with_other_length_and_remove_fixes_it():
    """Regression (DEVIATIONS_v1.1 #9). train_s5.py evaluated the Sfull reference while the S5 System's hooks were
    still installed. The S5 build still held feedback/broadcast tensors from its last (shorter) validation batch, so the
    S5 hooks added a length-95 tensor to a length-128 hidden state. Reproduced here with lengths 5 and 8."""
    st, ref = sfull_state()
    model = Toy()
    with torch.no_grad():
        s5 = _s5_system(model, st)
        s5(torch.randint(0, 50, (2, 5)))                         # last 'validation' batch: shorter sequences
        x = torch.randint(0, 50, (2, 8))                         # held-out chunks: longer sequences
        sf = System(model, from_sfull_state(S5Build, st, D, NL).eval(), "Sfull_ref")
        sf.build.s5_write = False
        with pytest.raises(RuntimeError):                         # the crash seen in the smoke test
            sf(x)
        sf.remove()
        s5.remove()                                               # the fix: remove the S5 hooks first
        sf = System(model, from_sfull_state(S5Build, st, D, NL).eval(), "Sfull_ref")
        sf.build.s5_write = False
        out = sf(x).logits
        sf.remove()
        r = System(model, ref.eval(), "Sfull")
        assert torch.allclose(out, r(x).logits, atol=1e-6)        # the reference equals the v1.0 S-full


def test_train_s5_removes_s5_hooks_before_sfull_reference():
    """Guards the actual script: sysm.remove() must come before the Sfull_ref System is built in train_s5.py."""
    import pathlib
    src = (pathlib.Path(__file__).resolve().parents[1] / "scripts" / "train_s5.py").read_text()
    i_ref = src.index('System(model, from_sfull_state(S5Build, st0, D, NL, device=DEV).eval(), "Sfull_ref")')
    before = src[:i_ref]
    assert before.rfind("sysm.remove()") > before.rfind("vc = val_cos(sysm, build)")


def test_battery_guard_measures_live_memory_after_empty_cache():
    """Regression (DEVIATIONS_v1.1 #11). The battery guard must empty the MPS cache before measuring, like train_s5.py (#10);
    the limit default (21 GB) and the abort exit code must be unchanged."""
    import pathlib
    src = (pathlib.Path(__file__).resolve().parents[1] / "scripts" / "run_s5_battery.py").read_text()
    body = src[src.index("def guard():"):src.index("def load_v10")]
    assert body.index("torch.mps.synchronize()") < body.index("torch.mps.empty_cache()") < body.index("driver_allocated_memory()")
    assert "current_allocated_memory()" in body and "sys.exit(3)" in body
    assert 'os.environ.get("LCM_MEM_LIMIT_GB", "21")' in src


def test_pipeline_s5_skips_analysis_unless_battery_complete():
    """Regression (DEVIATIONS_v1.1 #11). pipeline_s5.sh must check the battery exit code and all 25 instances (json + npz)
    before it runs analyze_s5.py, and must stop with the logged message otherwise."""
    import pathlib
    src = (pathlib.Path(__file__).resolve().parents[1] / "scripts" / "pipeline_s5.sh").read_text()
    i_gate = src.index("battery incomplete; analysis skipped")
    i_an = src.index("scripts/analyze_s5.py")
    assert src.index("BATT_RC=$?") < i_gate < i_an
    assert "exit 6" in src[i_gate:i_an]
    gate = src[src.index("MISSING=0"):i_gate]
    for k in ("Sfull", "C1", "S5", "C6", "C7", "S5LS4", "S5LS3", "S5NW"):
        assert k in gate
    assert "S0 " in gate and "_integrity.npz" in gate and '.json"' in gate
    assert "seq 0 2" in gate or "0 1 2" in gate


def test_pipeline_s5_gate_logic_in_bash(tmp_path):
    """Executes the gate block of pipeline_s5.sh in a temp dir: missing instances -> skipped, all 25 present -> passes."""
    import pathlib, subprocess
    src = (pathlib.Path(__file__).resolve().parents[1] / "scripts" / "pipeline_s5.sh").read_text()
    block = src[src.index("MISSING=0"):src.index("scripts/analyze_s5.py")]
    block = block[:block.rindex("\n")]                                   # drop the (partial) analyze line
    script = 'TAG=t; LOG=log.txt; BATT_RC=%s\n' + block + '\necho PASSED_GATE\n'
    inst = tmp_path / "results" / "phase5_battery" / "t" / "instances"
    inst.mkdir(parents=True)
    names = ["S0"] + [f"{k}_s{s}" for k in ("Sfull", "C1", "S5", "C6", "C7", "S5LS4", "S5LS3", "S5NW") for s in range(3)]
    assert len(names) == 25
    for n in names[:4]:
        (inst / f"{n}.json").write_text("{}"); (inst / f"{n}_integrity.npz").write_text("x")
    r = subprocess.run(["bash", "-c", script % "0"], cwd=tmp_path, capture_output=True, text=True)
    assert r.returncode == 6 and "PASSED_GATE" not in r.stdout
    assert "battery incomplete; analysis skipped" in (tmp_path / "log.txt").read_text()
    assert "21 of 25" in (tmp_path / "log.txt").read_text()
    for n in names:
        (inst / f"{n}.json").write_text("{}"); (inst / f"{n}_integrity.npz").write_text("x")
    r = subprocess.run(["bash", "-c", script % "0"], cwd=tmp_path, capture_output=True, text=True)
    assert r.returncode == 0 and "PASSED_GATE" in r.stdout
    r = subprocess.run(["bash", "-c", script % "3"], cwd=tmp_path, capture_output=True, text=True)    # non-zero battery exit
    assert r.returncode == 6 and "PASSED_GATE" not in r.stdout
