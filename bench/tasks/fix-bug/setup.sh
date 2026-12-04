#!/usr/bin/env bash
cat > stats.py <<'PY'
def median(xs):
    xs = sorted(xs)
    return xs[len(xs) // 2]
PY
cat > test_stats.py <<'PY'
from stats import median
assert median([3, 1, 2]) == 2
assert median([4, 1, 3, 2]) == 2.5
print("ok")
PY
