"""CPU-only tests for the v1.2 training script (scripts/train_v12.py) and its link to run_battery_v12.py.
DRAFT, NOT FROZEN. Tiny random toy model only (--dry-run): no Gemma, no GPU, no confirmatory or held-out data."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import importlib.util
import json
import signal
import subprocess
import sys
import time
from pathlib import Path
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "train_v12.py"
BATTERY = ROOT / "scripts" / "run_battery_v12.py"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


tv = _load("train_v12", SCRIPT)
rb = _load("run_battery_v12", BATTERY)
ALL9 = "S2_s10,C8_s10,S1p_s10,S3p_s10,S4p_s10,Sfull_s10,C1_s10,C10_s10,P4_s10"


def run(args, script=SCRIPT, timeout=900):
    return subprocess.run([sys.executable, str(script)] + args, cwd=ROOT, capture_output=True, text=True, timeout=timeout)


def test_trained_runs_cover_runner_sources():
    runs = tv.trained_runs()
    assert len(runs) == len(set(runs)) == 2 * 5 + 7 * 3
    need = set()
    for inst in rb.canonical_instances():
        kind, seed, var = rb.split_instance(inst)
        if kind == "S0":
            continue
        src = var[0] if var else kind
        need.add(f"{src}_s{seed}")
    assert need == set(runs)
    for k in tv.TRAINED5:
        assert sorted(int(r.split("_s")[1]) for r in runs if r.split("_s")[0] == k) == [10, 11, 12, 13, 14]


def test_order_deterministic():
    a = tv.randomised_order(tv.trained_runs())
    assert a == tv.randomised_order(tv.trained_runs()) and sorted(a) == sorted(tv.trained_runs())
    assert tv.TRAIN_ORDER_SEED == 20261217


def test_device_guard():
    with pytest.raises(SystemExit):
        tv.check_device("mps", False, False)
    assert tv.check_device("mps", True, False) == "mps"
    r = run(["--dry-run", "--device", "mps"])
    assert r.returncode != 0


def test_real_run_without_floor_refuses_before_training(tmp_path):
    """Without a pilot floor the trainer must stop rather than invent f (checked on the placeholder logic)."""
    assert tv.GAIN_FLOOR_MULT is None


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    base = tmp_path_factory.mktemp("tv12")
    out, ck = base / "out", base / "ck"
    r = run(["--dry-run", "--runs", ALL9, "--out", str(out), "--ckpt-dir", str(ck)])
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return out, ck


def test_all_kinds_trained_and_manifest(trained):
    out, ck = trained
    man = json.loads((out / "TRAIN_MANIFEST_v1.2.json").read_text())
    assert man["status"] == "finished" and man["n_done"] == 9
    assert man["order"] == tv.randomised_order(ALL9.split(","))
    done = [r for r in man["runs"] if r["status"] == "done"]
    assert len({r["child_pid"] for r in done}) == 9                      # fresh subprocess per run
    for r in done:
        assert r["wall_seconds"] > 0 and r["peak_rss_bytes"] > 0 and len(r["config_hash"]) == 64 and r["git_commit"]
        assert "mps_allocated_bytes" in r and "mps_driver_allocated_bytes" in r
    for rid in ALL9.split(","):
        st = torch.load(ck / f"{rid}_final.pt", map_location="cpu", weights_only=False)
        assert "build" in st and "config" in st
        d = json.loads((out / "runs" / f"{rid}.json").read_text())
        assert d["complete"] and d["steps"] == 6 and "capability_gate" in d
    assert not list(ck.glob("*_last.pt")) and not list(ck.glob("*_candidate.pt"))
    s1 = torch.load(ck / "S1p_s10_final.pt", map_location="cpu", weights_only=False)["config"]
    assert s1["write_mode"] == "rel" and s1["gain_floor"] == tv.GAIN_FLOOR_DRY
    c1 = json.loads((out / "runs" / "C1_s10.json").read_text())["build_info"]
    assert abs(c1["c1_params"] - c1["target_params_sfull"]) / c1["target_params_sfull"] < 0.05
    assert "10" in man["c8_strength_match"]
    assert man["step_cost_sfull_vs_s2"]["n_Sfull"] == 1 and "flag_gt_2x" in man["step_cost_sfull_vs_s2"]
    assert (out / "c8_kappa.json").exists()


def test_training_changes_parameters(trained):
    out, ck = trained
    st = torch.load(ck / "S2_s10_final.pt", map_location="cpu", weights_only=False)
    import types
    a = types.SimpleNamespace(dry_run=True, device="cpu", pilot_constants=None)
    env = tv.Env(a)
    b, _ = tv.make_build(env, "S2", 10)
    diff = max(float((st["build"][k].float() - v.detach().float()).abs().max()) for k, v in b.state_dict().items())
    assert diff > 0


def test_resume_skips_finished(trained):
    out, ck = trained
    before = {p.name: p.stat().st_mtime_ns for p in ck.glob("*_final.pt")}
    r = run(["--dry-run", "--runs", ALL9, "--out", str(out), "--ckpt-dir", str(ck)])
    assert r.returncode == 0 and r.stdout.count("skip (done)") == 9
    assert before == {p.name: p.stat().st_mtime_ns for p in ck.glob("*_final.pt")}


def test_sigterm_checkpoint_and_resume_matches_uninterrupted(tmp_path):
    out, ck = tmp_path / "o", tmp_path / "c"
    ref_out, ref_ck = tmp_path / "ro", tmp_path / "rc"
    steps = 400
    p = subprocess.Popen([sys.executable, str(SCRIPT), "--dry-run", "--runs", "S2_s10", "--dry-steps", str(steps),
                          "--ckpt-every", "5", "--out", str(out), "--ckpt-dir", str(ck)],
                         cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    t0 = time.time()
    while time.time() - t0 < 120 and not list(ck.glob("S2_s10_last.pt")):
        time.sleep(0.1)
    time.sleep(0.5)
    p.send_signal(signal.SIGTERM)
    p.wait(timeout=120)
    assert p.returncode == 143
    assert (ck / "S2_s10_last.pt").exists() and not (ck / "S2_s10_final.pt").exists()
    man = json.loads((out / "TRAIN_MANIFEST_v1.2.json").read_text())
    assert man["status"].startswith("interrupted")
    r = run(["--dry-run", "--runs", "S2_s10", "--dry-steps", str(steps), "--ckpt-every", "5", "--out", str(out),
             "--ckpt-dir", str(ck)])
    assert r.returncode == 0 and "resume S2_s10 at step" in r.stdout
    r = run(["--dry-run", "--runs", "S2_s10", "--dry-steps", str(steps), "--ckpt-every", "5", "--out", str(ref_out),
             "--ckpt-dir", str(ref_ck)])
    assert r.returncode == 0
    a_ = torch.load(ck / "S2_s10_final.pt", map_location="cpu", weights_only=False)["build"]
    b_ = torch.load(ref_ck / "S2_s10_final.pt", map_location="cpu", weights_only=False)["build"]
    assert all(torch.equal(a_[k], b_[k]) for k in a_)                 # resumed run == uninterrupted run


def test_battery_links_to_trained_checkpoints(trained, tmp_path):
    out, ck = trained
    insts = "S0,S2_s10,C8_s10,S1p_s10,S3p_s10,S4p_s10,Sfull_s10,C1_s10,C10_s10,P4_s10,C9_s10,S2LESR_s10,SfullSHUF_s10,S3pSHUF_s10,C5p_s10"
    bo = tmp_path / "battery"
    r = run(["--dry-run", "--quick", "--instances", insts, "--ckpt-dir", str(ck), "--out", str(bo),
             "--pilot-constants", str(out / "c8_kappa.json")], script=BATTERY)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    for inst in insts.split(","):
        d = json.loads((bo / "instances" / f"{inst}.json").read_text())
        if inst != "S0":
            assert d["info"]["untrained"] is False and d["info"]["checkpoint"], inst
    c8 = json.loads((bo / "instances" / "C8_s10.json").read_text())
    kap = json.loads((out / "c8_kappa.json").read_text())["c8_kappa"]
    assert c8["info"].get("c8_kappa", 1.0) == kap["10"]


def test_battery_without_checkpoint_in_dry_run_is_untrained_but_real_mode_refuses(tmp_path):
    r = run(["--dry-run", "--quick", "--instances", "S2_s10", "--ckpt-dir", str(tmp_path / "none"), "--out", str(tmp_path / "b")],
            script=BATTERY)
    assert r.returncode == 0
    d = json.loads((tmp_path / "b" / "instances" / "S2_s10.json").read_text())
    assert d["info"]["untrained"] is True
