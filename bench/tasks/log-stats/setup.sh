#!/usr/bin/env bash
python3 - <<'PY'
import random
r = random.Random(7)
with open("access.log", "w") as f:
    for i in range(50000):
        ip = f"10.{r.randrange(4)}.{r.randrange(30)}.{r.randrange(40)}"
        status = r.choice([200] * 40 + [301, 404, 404, 500, 502, 503])
        f.write(f'{ip} - - [04/Dec/2026:10:{i // 1000 % 60:02d}:{i % 60:02d} +0000] "GET /p/{r.randrange(500)} HTTP/1.1" {status} {r.randrange(9000)}\n')
PY
