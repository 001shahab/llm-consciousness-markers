# llm-consciousness-markers

Building theory-derived consciousness-indicator modules (global workspace, recurrence, higher-order monitor,
self-model) into open-weight LLMs, and measuring their functional signatures with a pre-registered, no-report,
perturbation-based battery (M1–M6). The claims are functional only; see `PROTOCOL.md`.

## Layout
```
PROTOCOL.md                 pre-registration (draft until v1.0 freeze)
docs/LITERATURE.md          verified prior work
docs/DEVIATIONS.md          decision / deviation log
src/lcm/metrics/            lz.py, pci.py (M1), ignition.py (M2), metad.py (M4)
src/lcm/introspection.py    M5 concept-injection scaffolding
src/lcm/hooks.py            residual-stream read/write hooks (MPS, bf16)
src/lcm/models.py           loading + controls (random init, shuffled)
src/lcm/toy.py              hand-built validation networks
src/lcm/stats.py            bootstrap, permutation, Holm, TOST, mixed models
src/lcm/architectures/      S1–S4 modules (Phase 3)
stimuli/benign_v1.jsonl     neutral stimuli
scripts/                    probe_hooks, validate_toy, validate_pythia_m1, s0_baseline_gemma, check_no_secrets
results/<run>/              outputs; VALIDATION.md per validation run
tests/                      pytest
```

## Setup
```
python3.13 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest
```
`.env` (gitignored) is read only through python-dotenv. Run `python scripts/check_no_secrets.py` before every commit.
