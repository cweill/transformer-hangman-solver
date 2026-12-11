"""Rebuild data_trexquant/ from the Trexquant word list and the NLTK dictionaries.

Usage (from the repo root): python data_trexquant/make_split.py

Training uses data_trexquant/words_250000_train.txt, the official Trexquant list, as is.
This script writes the NLTK-pool evaluation splits.
"""

import random
import sys


def az(w):
    return w.isascii() and w.isalpha() and w.islower() and 0 < len(w) <= 29


TQ = sys.argv[1] if len(sys.argv) > 1 else "data_trexquant/words_250000_train.txt"
tq = [w for w in open(TQ).read().split() if az(w)]
tqs = set(tq)
nl_test = open("test_dictionary.txt").read().split()
nl = set(open("training_dictionary.txt").read().split()) | set(nl_test)
pool = sorted(w for w in nl - tqs if az(w))
rng = random.Random(42)
train = sorted(tq)  # every Trexquant word
rng.shuffle(train)
rng.shuffle(pool)
test, oos = pool[:10000], pool[10000:13000]
legacy = [w for w in nl_test if w not in tqs and az(w)]
# val also comes from the pool, kept apart from test, oos and legacy
held = set(test) | set(oos) | set(legacy)
val = [w for w in pool[13000:] if w not in held][:3000]
for name, ws in [
    ("val", val),
    ("test", test),
    ("oos", oos),
    ("legacy_test", legacy),
]:
    open(f"data_trexquant/{name}.txt", "w").write("\n".join(ws) + "\n")
    print(name, len(ws))
assert not (held | set(val)) & tqs
assert not set(val) & held
assert len(train) == len(tqs) and len(val) == 3000
