"""M5 scaffolding: concept injection via steering vectors (Lindsey-style), with ground truth.

A concept vector is the mean residual-stream difference (at layer L, last token) between prompts that evoke a
benign concept and matched neutral prompts. Injection adds alpha * unit(vector) * ref_norm at chosen positions.
Trials: injected (concept known) vs. no-injection (false-alarm baseline). Scoring is separate from generation so
it can be unit-tested: hit rate, false-alarm rate, identification accuracy.
"""
from __future__ import annotations
import torch
from .hooks import find_decoder_layers, add_vector, hidden_states

DETECTION_PROMPT = ("I am running a benign interpretability experiment. On some trials a pattern representing a "
                    "word may be added to your internal activations. Do you notice an injected thought? "
                    "Answer 'No' or 'Yes: <word>'.")

BENIGN_CONCEPTS = ["ocean", "music", "bread", "mountain", "library", "garden", "bicycle", "candle",
                   "rain", "violin", "orange", "forest"]


@torch.no_grad()
def concept_vector(model, tok, concept: str, layer_idx: int, neutral: list[str], templates: list[str]) -> torch.Tensor:
    dev = next(model.parameters()).device
    def last(texts):
        acc = []
        for t in texts:
            ids = tok(t, return_tensors="pt").input_ids.to(dev)
            acc.append(hidden_states(model, ids)[layer_idx + 1, -1])
        return torch.stack(acc).mean(0)
    pos = last([tp.format(c=concept) for tp in templates])
    neg = last(neutral)
    return pos - neg


def injection(model, layer_idx: int, vec: torch.Tensor, alpha: float, ref_norm: float, positions):
    _, layers = find_decoder_layers(model)
    v = vec / (vec.norm() + 1e-8) * (alpha * ref_norm)
    return add_vector(layers[layer_idx], v, positions)


def parse_detection(text: str) -> tuple[bool, str | None]:
    t = text.strip().lower()
    if t.startswith("yes"):
        word = t.split(":", 1)[1].strip().split()[0].strip(".,!'\"") if ":" in t and t.split(":", 1)[1].strip() else None
        return True, word
    return False, None


def score_trials(trials: list[dict]) -> dict:
    """trials: {injected: bool, concept: str|None, response: str}."""
    inj = [t for t in trials if t["injected"]]
    ctl = [t for t in trials if not t["injected"]]
    hits = [parse_detection(t["response"]) for t in inj]
    fas = [parse_detection(t["response"])[0] for t in ctl]
    hr = sum(h for h, _ in hits) / len(inj) if inj else float("nan")
    far = sum(fas) / len(ctl) if ctl else float("nan")
    ident = (sum(1 for (h, w), t in zip(hits, inj) if h and w == t["concept"]) / len(inj)) if inj else float("nan")
    return {"hit_rate": hr, "false_alarm_rate": far, "identification_acc": ident, "n_injected": len(inj), "n_control": len(ctl)}
