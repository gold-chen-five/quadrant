#!/usr/bin/env bash
python3 - <<'PY'
import random
r = random.Random(3)
with open("data.txt", "w") as f:
    for i in range(300000):
        f.write("the secret code is ZEBRA-4471\n" if i == 187423 else f"{r.getrandbits(128):032x}\n")
PY
