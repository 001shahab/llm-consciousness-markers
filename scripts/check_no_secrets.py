"""Fail (exit 1) if staged/tracked files contain anything that looks like an API key or a value from .env.
Never prints secret values: only file names and the pattern name."""
from __future__ import annotations
import re, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATTERNS = {
    "openai": re.compile(r"sk-[A-Za-z0-9_-]{20,}"),
    "anthropic": re.compile(r"sk-ant-[A-Za-z0-9_-]{20,}"),
    "google": re.compile(r"AIza[0-9A-Za-z_-]{30,}"),
    "xai": re.compile(r"xai-[A-Za-z0-9]{20,}"),
    "huggingface": re.compile(r"hf_[A-Za-z0-9]{30,}"),
    "github": re.compile(r"gh[pousr]_[A-Za-z0-9]{30,}"),
    "private_key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
}
env_vals = []
for envf in [ROOT / ".env", ROOT.parent / "frontier-eval-bench" / ".env"]:
    if envf.exists():
        for line in envf.read_text(errors="ignore").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                v = line.split("=", 1)[1].strip().strip('"').strip("'")
                if len(v) >= 12:
                    env_vals.append(v)
files = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard"], cwd=ROOT,
                       capture_output=True, text=True).stdout.split()
bad = []
for f in files:
    p = ROOT / f
    if not p.is_file() or p.stat().st_size > 5_000_000:
        continue
    if f == ".env" or f.startswith(".env.") and f != ".env.example":
        bad.append((f, "env file tracked"))
        continue
    txt = p.read_text(errors="ignore")
    for name, rx in PATTERNS.items():
        if rx.search(txt):
            bad.append((f, name))
    for v in env_vals:
        if v in txt:
            bad.append((f, "value from .env"))
            break
if bad:
    for f, why in bad:
        print(f"SECRET-LIKE CONTENT: {f} ({why})")
    sys.exit(1)
print(f"secrets check OK ({len(files)} files scanned, {len(env_vals)} env values checked; none printed)")
