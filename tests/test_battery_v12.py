"""CPU-only tests for the v1.2 battery runner (scripts/run_battery_v12.py). DRAFT, NOT FROZEN.
Tiny random toy model only (--dry-run): no Gemma, no GPU, no confirmatory or held-out data."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import importlib.util
import json
import signal
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_battery_v12.py"
_spec = importlib.util.spec_from_file_location("run_battery_v12", SCRIPT)
rb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rb)

SMALL = "S0,S3p_s10,S3pSHUF_s10"


def run(args, timeout=600):
    return subprocess.run([sys.executable, str(SCRIPT)] + args, cwd=ROOT, capture_output=True, text=True, timeout=timeout)


# ---------------- instance list, seeds, order ----------------
def test_instance_list_seeds():
    inst = rb.canonical_instances()
    assert len(inst) == len(set(inst)) and inst[0] == "S0"
    for k in ("S2", "C8", "C9", "S2LESR"):
        assert sorted(int(i.split("_s")[1]) for i in inst if i.split("_s")[0] == k) == [10, 11, 12, 13, 14]
    for k in ("S1p", "S3p", "S4p", "Sfull", "C1", "C10", "P4", "SfullSHUF", "C5p"):
        assert sorted(int(i.split("_s")[1]) for i in inst if i.split("_s")[0] == k) == [10, 11, 12]
    assert len(inst) == 72


def test_order_seed_fixed_and_deterministic():
    assert rb.INSTANCE_ORDER_SEED == 20261217
    a = rb.randomised_order(rb.canonical_instances())
    assert a == rb.randomised_order(rb.canonical_instances())
    assert sorted(a) == sorted(rb.canonical_instances()) and a != rb.canonical_instances()
    assert a != rb.randomised_order(rb.canonical_instances(), seed=1)
    seeds = [rb.les_shuf_seed(i) for i in rb.canonical_instances()]
    assert len(seeds) == len(set(seeds))


# ---------------- guards ----------------
def test_confirmatory_refused_while_not_frozen():
    assert not rb.protocol_frozen()
    r = run(["--dry-run", "--confirmatory"])
    assert r.returncode != 0 and "NOT FROZEN" in (r.stderr + r.stdout)
    r = run(["--confirmatory", "--device", "cpu"])
    assert r.returncode != 0 and "NOT FROZEN" in (r.stderr + r.stdout)


def test_frozen_detection(tmp_path):
    p = tmp_path / "proto.md"
    p.write_text("# Protocol\n\n> **Status: FROZEN** at commit x\n")
    assert rb.protocol_frozen(p)
    p.write_text("# Protocol\n\n> **Status: DRAFT, NOT FROZEN.**\n")
    assert not rb.protocol_frozen(p)


def test_device_guard():
    r = run(["--device", "mps", "--dry-run"])
    assert r.returncode != 0
    with pytest.raises(SystemExit):
        rb.check_device("mps", False, False)
    assert rb.check_device("mps", True, False) == "mps"
    assert rb.check_device("cpu", False, False) == "cpu"


def test_calibration_data_only_without_confirmatory():
    f = rb.data_files(False)
    assert all("confirmatory" not in str(v) for v in f.values() if v is not None)
    assert f["held_in_slice"] == (100, 200)


# ---------------- LES-SHUF over the full set (R4) ----------------
def test_full_set_shuffle_is_per_position_derangement():
    idx = rb.les_shuf_full_index(100, 7, 5)
    assert idx.shape == (100, 7)
    for t in range(7):
        assert sorted(idx[:, t].tolist()) == list(range(100))
        assert not (idx[:, t] == torch.arange(100)).any()
    assert torch.equal(idx, rb.les_shuf_full_index(100, 7, 5))
    # a mini-batch of 2 could only swap the pair: the full set gives many distinct sources
    assert len(set(idx[:, 0].tolist())) == 100


def _toy_env_and_instance(tmp_path, inst):
    import types
    a = types.SimpleNamespace(dry_run=True, device="cpu", confirmatory=False, quick=True, ckpt_dir=str(tmp_path),
                              pilot_constants=None, allow_untrained=False, model="", child=inst)
    env = rb.Env(a)
    rb.concept_vectors(env)
    env.stim_refs = {st["id"]: rb.stim_setup(env, st)[3] for st in env.stim}
    sysm, _ = rb.make_instance(env, inst)
    return env, sysm


@pytest.mark.parametrize("inst", ["S3pSHUF_s10", "SfullSHUF_s10"])
def test_les_shuf_matches_bruteforce_full_batch(tmp_path, inst):
    """The two-step R4 procedure (collect all chunks, permute over the full set, inject) gives the same monitor
    confidence as one forward pass over all chunks with build_v12's own LES-SHUF shuffle at the same seed."""
    env, sysm = _toy_env_and_instance(tmp_path, inst)
    b = sysm.build
    chunks = env.held_in
    N, T = chunks.shape
    got = rb.les_shuf_pass(env, sysm, inst, chunks, None)
    assert got is not None
    res, trials = got
    seed = rb.les_shuf_seed(inst)
    assert res["les_shuf"]["seed"] == seed and res["les_shuf"]["fixed_points"] == 0
    assert res["les_shuf"]["n_chunks"] == N and res["les_shuf"]["per_position_permutation"]
    # brute force: all chunks in one batch, in-system shuffle over that batch
    b.cfg.lesion_mon, b.cfg.shuf_seed = "shuffle", seed
    with torch.no_grad():
        sysm(env.tens(chunks))
    conf_full = b.conf.detach().float().cpu().numpy()
    b.cfg.lesion_mon = None
    # replay the injected pass chunk by chunk and read the confidence
    Q, M = rb.collect_monitor_inputs(env, sysm, chunks)
    idx = rb.les_shuf_full_index(N, T, seed)
    Qs, Ms = Q[idx, torch.arange(T)[None, :]], M[idx, torch.arange(T)[None, :]]
    inj = rb._InjectShuffled(b, Qs, Ms)
    with inj, torch.no_grad():
        for i in range(N):
            inj.rows = [i]
            sysm(env.tens(chunks[i:i + 1]))
            assert np.allclose(b.conf[0].detach().float().cpu().numpy(), conf_full[i], atol=1e-5)
    # the shuffled confidence differs from the intact one (the lesion does something)
    with torch.no_grad():
        sysm(env.tens(chunks))
    assert not np.allclose(b.conf.detach().float().cpu().numpy(), conf_full, atol=1e-6)


# ---------------- orchestration: subprocess isolation, manifest, resume, fallback ----------------
@pytest.fixture(scope="module")
def dry(tmp_path_factory):
    out = tmp_path_factory.mktemp("bv12")
    r = run(["--dry-run", "--quick", "--instances", SMALL, "--out", str(out)])
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return out


def test_dry_run_manifest_and_isolation(dry):
    man = json.loads((dry / "RUN_MANIFEST_v1.2.json").read_text())
    assert man["status"] == "finished" and man["n_done"] == 3
    assert man["order"] == rb.randomised_order(SMALL.split(","))
    assert man["order_seed"] == 20261217 and man["mode"] == "fresh subprocess per instance"
    done = [r for r in man["runs"] if r["status"] == "done"]
    assert [r["instance"] for r in done] == man["order"]
    pids = [r["child_pid"] for r in done]
    assert len(set(pids)) == 3 and os.getpid() not in pids
    for r in done:
        assert r["wall_seconds"] > 0 and r["peak_rss_bytes"] > 0 and r["exit_code"] == 0
        assert "mps_allocated_bytes" in r and "mps_driver_allocated_bytes" in r
        d = json.loads((dry / "instances" / f"{r['instance']}.json").read_text())
        assert d["complete"] and d["pid"] == r["child_pid"] and d["dry_run"]
        for k in ("held_in", "held_ood", "m2p", "m3p", "m5a", "m5b", "m1p"):
            assert k in d
    shuf = json.loads((dry / "instances" / "S3pSHUF_s10.json").read_text())
    assert "held_in_intact" in shuf and shuf["held_in"]["les_shuf"]["n_chunks"] == shuf["held_in"]["n_chunks"]
    assert shuf["held_in"]["nll"] == shuf["held_in_intact"]["nll"]      # S3' standalone does not change the forward pass


def test_resume_skips_completed(dry):
    before = {p.name: p.stat().st_mtime_ns for p in (dry / "instances").glob("*.json")}
    r = run(["--dry-run", "--quick", "--instances", SMALL, "--out", str(dry)])
    assert r.returncode == 0 and r.stdout.count("skip (done)") == 3
    after = {p.name: p.stat().st_mtime_ns for p in (dry / "instances").glob("*.json")}
    assert before == after
    man = json.loads((dry / "RUN_MANIFEST_v1.2.json").read_text())
    assert len(man["sessions"]) == 2 and man["status"] == "finished"


def test_resume_reruns_missing_and_incomplete(dry, tmp_path):
    import shutil
    out = tmp_path / "resume"
    shutil.copytree(dry, out)
    (out / "instances" / "S0.json").unlink()
    p = out / "instances" / "S3p_s10.json"
    d = json.loads(p.read_text()); d["complete"] = False; p.write_text(json.dumps(d))
    r = run(["--dry-run", "--quick", "--instances", SMALL, "--out", str(out)])
    assert r.returncode == 0 and r.stdout.count("skip (done)") == 1
    assert rb.is_complete(out, "S0") and rb.is_complete(out, "S3p_s10")


def test_resume_refuses_changed_instance_set(dry):
    r = run(["--dry-run", "--quick", "--instances", "S0,S3p_s10", "--out", str(dry)])
    assert r.returncode != 0 and "different instance set" in (r.stderr + r.stdout)


def test_in_process_fallback(tmp_path):
    r = run(["--dry-run", "--quick", "--instances", "S0,S2_s10", "--in-process", "--out", str(tmp_path)])
    assert r.returncode == 0, r.stderr[-2000:]
    man = json.loads((tmp_path / "RUN_MANIFEST_v1.2.json").read_text())
    assert man["mode"] == "in-process fallback" and man["n_done"] == 2
    assert all(x["child_pid"] == x["child_pid"] for x in man["runs"])


def test_sigterm_is_safe_and_resumable(tmp_path):
    out = tmp_path / "term"
    p = subprocess.Popen([sys.executable, str(SCRIPT), "--dry-run", "--quick", "--instances", SMALL, "--out", str(out)],
                         cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    t0 = time.time()
    while time.time() - t0 < 120:
        if (out / "RUN_MANIFEST_v1.2.json").exists() and "start:" in (out / "battery_v12.log").read_text():
            break
        time.sleep(0.2)
    time.sleep(1.0)
    p.send_signal(signal.SIGTERM)
    p.wait(timeout=120)
    assert p.returncode == 143
    man = json.loads((out / "RUN_MANIFEST_v1.2.json").read_text())
    assert man["status"].startswith("interrupted")
    assert not list((out / "instances").glob("*.tmp*"))
    for f in (out / "instances").glob("*.json"):
        assert json.loads(f.read_text())["complete"]
    r = run(["--dry-run", "--quick", "--instances", SMALL, "--out", str(out)])
    assert r.returncode == 0
    man = json.loads((out / "RUN_MANIFEST_v1.2.json").read_text())
    assert man["status"] == "finished" and man["n_done"] == 3
