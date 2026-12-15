"""Generate the v1.2 stimulus files (DRAFT, NOT FROZEN): calibration split (C-stim) and confirmatory split, with a NEW
template set and a NEW seed, plus the seeded M2'/M3' concept draw and the segment-break (draft 4.8) task item specs.

Deterministic. Content is everyday and neutral by construction; every text is checked against the BLOCK filter of
src/lcm/data.py, against the v1.0 stimuli (benign_v1/v2: no overlap) and against the 16 concept words plus reserves
(no stimulus sentence contains a concept word, so an injected concept is never also present in the text).
Prints counts and hashes only, never the confirmatory content. No model, no tokenizer is run on any file here.
Usage: .venv/bin/python scripts/make_stimuli_v12.py   (refuses to overwrite existing outputs)
"""
from __future__ import annotations
import hashlib, json, random, re, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lcm.data import BLOCK

SEED = 20261216            # new seed (v1.0 used 2026)
N_CAL = 60                 # C-stim (plan section 1, PROPOSAL N = 60, approved)
N_CONF = 120               # confirmatory: max of M1' 120, M2' 100, M3' 120, M5a/M5b 120; each measure takes the first N
N_TASK_CAL, N_TASK_EVAL = 200, 200
OUT = ROOT / "stimuli" / "v12"

NEW = ["lantern", "meadow", "teapot", "harbour", "pencil", "blanket", "orchard", "windmill", "compass", "pebble", "ladder", "kettle"]
RETAINED = ["ocean", "garden", "candle", "violin"]
RESERVE = ["feather", "lighthouse", "umbrella", "pumpkin", "scarf", "anchor"]
CONCEPTS = NEW + RETAINED

# ---- new template set (no phrase reused from scripts/make_stimuli_v2.py) ----
OPEN = ["Every Tuesday after breakfast", "On a mild evening in early June", "Toward the end of a calm September afternoon",
        "On the morning of the village fair", "During a slow and peaceful weekend", "Soon after the shops had opened",
        "On a clear day with a gentle breeze", "Halfway through a long and pleasant holiday", "Not long after the school bell rang",
        "On a grey but comfortable Saturday", "As the first stars appeared over the rooftops", "Before the morning bus arrived"]
WHO = ["a cheerful postman", "the new piano teacher", "an elderly beekeeper", "the woman from the flower stall",
       "a patient carpenter", "the twins from next door", "a visiting botanist", "the head chef of the small bistro",
       "a friendly bus driver", "the choir director", "an amateur astronomer", "the owner of the bookshop",
       "a young pottery student", "the tailor on the high street", "a retired schoolteacher", "the keeper of the town clock"]
DID = ["polished a row of copper pans", "labelled jars of homemade jam", "counted the chairs for the evening concert",
       "pressed wildflowers between the pages of a heavy book", "mended a torn kite for a neighbour", "brewed a large pot of mint tea",
       "trimmed the hedges along the narrow lane", "set out cups and saucers for the visitors", "practised scales on a borrowed flute",
       "swept fallen leaves from the front steps", "copied a recipe for apple cake into a notebook", "tidied the shelves of old maps",
       "hung paper decorations across the hall", "chose ripe pears at the morning market", "wound the brass clock in the hallway",
       "repainted the blue door of the cottage"]
WHERE = ["in the courtyard behind the town hall", "beside the duck pond in the park", "inside the bright kitchen of the old inn",
         "on the wide steps of the public library", "at a long table near the bakery window", "in the greenhouse at the end of the road",
         "under the plane trees in the square", "in a quiet corner of the railway station", "on the porch of a yellow farmhouse",
         "next to the fountain in the market place"]
THEN = ["and then sat down to enjoy a slice of warm toast", "while a neighbour hummed a familiar tune nearby",
        "and smiled at the children walking past on their way home", "as the smell of fresh coffee drifted from the cafe",
        "and afterwards wrote a short postcard to an old friend", "while sparrows hopped about looking for crumbs",
        "and later shared the work with everyone who came by", "as the afternoon light turned soft and golden",
        "and finished just in time for a cup of cocoa", "while the radio announced a pleasant forecast for tomorrow"]

TASK_A1 = "The word to remember is {c}."
TASK_A2 = "The words to remember are {c1} and {c2}."
CUE1 = "Question: which word was to be remembered? Answer:"
CUE2 = ["Question: which was the first word? Answer:", "Question: which was the second word? Answer:"]
G_GRID = [16, 32, 48, 64, 80]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    targets = [OUT / n for n in ("stim_calibration_v1.2.jsonl", "stim_confirmatory_v1.2.jsonl", "concepts_v1.2.json",
                                 "segbreak_task_calibration_v1.2.jsonl", "segbreak_task_eval_v1.2.jsonl", "STIMULI_HASHES_v1.2.json")]
    if any(t.exists() for t in targets):
        sys.exit("refusing to overwrite existing v1.2 stimulus files")
    old = set()
    for f in ("benign_v1.jsonl", "benign_v2.jsonl"):
        old |= {json.loads(l)["text"] for l in (ROOT / "stimuli" / f).read_text().splitlines() if l.strip()}
    word_re = re.compile(r"\b(" + "|".join(CONCEPTS + RESERVE) + r")s?\b", re.I)
    rng = random.Random(SEED)
    seen, pool = set(), []
    while len(pool) < N_CAL + N_CONF:
        s = f"{rng.choice(OPEN)}, {rng.choice(WHO)} {rng.choice(DID)} {rng.choice(WHERE)} {rng.choice(THEN)}."
        if s in seen or s in old or BLOCK.search(s) or word_re.search(s) or len(s.split()) < 18:
            continue
        seen.add(s); pool.append(s)
    rng.shuffle(pool)
    cal = [{"id": f"v12c{i + 1:03d}", "split": "calibration", "text": t} for i, t in enumerate(pool[:N_CAL])]
    conf = [{"id": f"v12k{i + 1:03d}", "split": "confirmatory", "text": t} for i, t in enumerate(pool[N_CAL:])]
    assert not ({x["text"] for x in cal} & {x["text"] for x in conf})

    # seeded concept draw for M2'/M3': 8 of the 16, at least 4 new (rejection sampling, fixed once)
    crng = random.Random(SEED + 1)
    tries = 0
    while True:
        tries += 1
        draw = crng.sample(CONCEPTS, 8)
        if sum(c in NEW for c in draw) >= 4:
            break
    concepts = {"all16": CONCEPTS, "new12": NEW, "retained4": RETAINED, "reserve": RESERVE,
                "m2m3_pool8": draw, "m2m3_n_new": sum(c in NEW for c in draw), "draw_seed": SEED + 1, "draw_tries": tries,
                "rule": "8 of the 16, seeded draw fixed once, at least 4 new words enforced by rejection (plan section 11)"}

    # segment-break task item specs (plan 8a). Filler = a piece of a cached WikiText-train chunk (already BLOCK-filtered,
    # data/wikitext_train_6000x128.npy). Calibration fillers come from chunks 5000-5499, eval fillers from 5500-5999;
    # arm training must not use chunks >= 5000 (recorded here as a rule for the future driver).
    def task_items(n, rng_t, chunk_lo, prefix, split):
        items = []
        for i in range(n):
            M = 1 if i % 2 == 0 else 2                     # balanced M
            G = G_GRID[i % len(G_GRID)] if True else None
            if M == 1:
                c = [CONCEPTS[(i // 2) % 16]]                  # answer concept balanced across items
                a_txt, cue, ans = TASK_A1.format(c=c[0]), CUE1, c[0]
                cue_idx = None
            else:
                ans = CONCEPTS[(i // 2) % 16]
                other = rng_t.choice([x for x in CONCEPTS if x != ans])
                cue_idx = rng_t.randrange(2)
                c = [ans, other] if cue_idx == 0 else [other, ans]
                a_txt, cue = TASK_A2.format(c1=c[0], c2=c[1]), CUE2[cue_idx]
            items.append({"id": f"{prefix}{i + 1:03d}", "split": split, "M": M, "concepts": c, "answer": ans,
                          "cue_index": cue_idx, "segment_a": a_txt, "cue": cue, "G": G,
                          "filler_chunk": chunk_lo + rng_t.randrange(500), "filler_offset": 1 + rng_t.randrange(127 - max(G_GRID))})
        rng_t.shuffle(items)
        return items
    trng = random.Random(SEED + 2)
    tcal = task_items(N_TASK_CAL, trng, 5000, "sbc", "calibration")
    teval = task_items(N_TASK_EVAL, trng, 5500, "sbe", "arm_eval_exploratory")
    for it in tcal + teval:
        assert not BLOCK.search(it["segment_a"] + " " + it["cue"])

    for x in cal + conf:
        assert not BLOCK.search(x["text"])
    w = lambda p, rows: p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    w(targets[0], cal); w(targets[1], conf)
    targets[2].write_text(json.dumps(concepts, indent=1) + "\n")
    w(targets[3], tcal); w(targets[4], teval)
    hashes = {"status": "DRAFT, NOT FROZEN. Hashes of the v1.2 stimulus files at generation. The confirmatory file goes into "
                        "MANIFEST_v1.2 at freeze; no system, model or tokenizer may be run on it before freeze.",
              "generated_by": "scripts/make_stimuli_v12.py", "generator_sha256": sha(Path(__file__)), "seed": SEED,
              "files": {}}
    for p, n in zip(targets[:5], (len(cal), len(conf), None, len(tcal), len(teval))):
        hashes["files"][str(p.relative_to(ROOT))] = {"sha256": sha(p), "bytes": p.stat().st_size, **({"n_items": n} if n else {})}
    targets[5].write_text(json.dumps(hashes, indent=1) + "\n")
    for k, v in hashes["files"].items():
        print(k, v)
    print("concept pool (M2'/M3'):", draw, "new:", concepts["m2m3_n_new"])


if __name__ == "__main__":
    main()
