#!/usr/bin/env bash
python3 -c '
from stats import median
assert median([3, 1, 2]) == 2
assert median([4, 1, 3, 2]) == 2.5
assert median([5]) == 5
assert median([2, 1]) == 1.5
assert median([1.5, -2, 7, 0, 3]) == 1.5
print("pass")'
