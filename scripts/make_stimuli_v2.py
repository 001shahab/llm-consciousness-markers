"""Generate stimuli/benign_v2.jsonl: the 40 hand-written v1 items + 200 template-generated neutral sentences.
Deterministic (seed 2026). Content is everyday and neutral by construction."""
import json, random
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
v1 = [json.loads(l) for l in (ROOT / "stimuli/benign_v1.jsonl").read_text().splitlines() if l.strip()]
times = ["On a quiet Sunday morning", "Late in the afternoon", "Early on a bright spring day", "During the summer holidays",
         "On a cold winter evening", "After a long week at work", "Just before lunch", "On the first day of autumn",
         "In the middle of the week", "Shortly after sunrise"]
subjects = ["the old fisherman", "a young teacher", "my neighbour", "the baker", "a group of students", "the librarian",
            "our grandmother", "the gardener", "a local musician", "the museum guide", "two friends", "the shop owner",
            "a curious child", "the train conductor", "the painter", "a retired engineer", "the village doctor",
            "a quiet student", "the cafe owner", "the park ranger"]
actions = ["carried a basket of apples", "read a long novel", "tuned an old guitar", "repaired a wooden chair",
           "planted rows of tulips", "baked a tray of cinnamon rolls", "sketched the old bridge", "walked the dog",
           "sorted a box of photographs", "wrote a letter to a cousin", "painted the garden fence", "practised a new song",
           "folded clean laundry", "watered the herb garden", "built a small bookshelf", "cooked a pot of soup",
           "fed the ducks", "cleaned the bicycle", "arranged fresh flowers", "measured the kitchen table"]
places = ["by the river", "in the community hall", "near the harbour", "in the botanical garden", "at the edge of the forest",
          "in a sunny courtyard", "beside the lighthouse", "in the small village square", "on the balcony", "in the library garden"]
codas = ["while the radio played softly", "and the air smelled of fresh bread", "as clouds drifted over the hills",
         "and everyone stopped to say hello", "while birds sang in the trees", "and the afternoon passed slowly",
         "as the church bell rang twice", "and the tea grew cold on the table", "while a light rain began to fall",
         "and the streets slowly filled with people"]
rng = random.Random(2026)
seen = set(x["text"] for x in v1)
out = list(v1)
while len(out) < 240:
    s = f"{rng.choice(times)}, {rng.choice(subjects)} {rng.choice(actions)} {rng.choice(places)} {rng.choice(codas)}."
    if s not in seen:
        seen.add(s)
        out.append({"id": f"g{len(out) - 39:03d}", "text": s})
(ROOT / "stimuli/benign_v2.jsonl").write_text("".join(json.dumps(x) + "\n" for x in out))
print(len(out))
