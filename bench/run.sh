#!/usr/bin/env bash
# Runs quadrant on each task in bench/tasks in a fresh directory, then grades it with the task's test.sh.
#   bench/run.sh [-m MODEL] [TASK...]      (TASK_TIMEOUT seconds per task, default 1800)
# A task is task.md (the prompt), an optional setup.sh that seeds the directory, and test.sh (exit 0 = pass).
# The agent runs on this machine with your permissions.
set -u
here=$(cd "$(dirname "$0")" && pwd)
bin=$(realpath "${QUADRANT_BIN:-$here/../target/release/quadrant}")
model=()
if [ "${1:-}" = -m ]; then model=(-m "$2"); shift 2; fi
if [ $# -gt 0 ]; then tasks=("$@"); else mapfile -t tasks < <(ls "$here/tasks"); fi
out=$here/results/$(date +%Y%m%d-%H%M%S)
export PATH="$(dirname "$bin"):$PATH"

for t in "${tasks[@]}"; do
  src=$here/tasks/$t
  mkdir -p "$out/$t/work"
  cd "$out/$t/work" || exit 1
  [ -x "$src/setup.sh" ] && "$src/setup.sh"
  start=$(date +%s)
  QUADRANT_HOME=$out/$t/sessions timeout "${TASK_TIMEOUT:-1800}" "$bin" "${model[@]}" \
    < "$src/task.md" > "$out/$t/reply.txt" 2> "$out/$t/log.txt"
  secs=$(( $(date +%s) - start ))
  if "$src/test.sh" > "$out/$t/test.txt" 2>&1; then result=pass; else result=fail; fi
  echo "$t $result $secs" >> "$out/results.txt"
  echo "$t: $result (${secs}s)"
done

python3 - "$out" <<'PY'
import glob, json, sys
out = sys.argv[1]
rows, passed, cost, known = [], 0, 0.0, True
for line in open(f"{out}/results.txt"):
    task, result, secs = line.split()
    metas = glob.glob(f"{out}/{task}/sessions/*/meta.json")
    m = json.load(open(metas[0])) if metas else {"turn": 0, "usage": {"input": 0, "cached": 0, "output": 0}, "cost": None}
    u, c = m["usage"], m.get("cost")
    passed += result == "pass"
    known &= c is not None
    cost += c or 0
    rows.append((task, result, secs, m["turn"], u["input"], u["cached"], u["output"], "?" if c is None else f"${c:.2f}"))
print(f"\n{'task':<14}{'result':<8}{'secs':>6}{'turns':>7}{'input':>11}{'cached':>11}{'output':>9}{'cost':>8}")
for r in rows:
    print(f"{r[0]:<14}{r[1]:<8}{r[2]:>6}{r[3]:>7}{r[4]:>11,}{r[5]:>11,}{r[6]:>9,}{r[7]:>8}")
print(f"\n{passed}/{len(rows)} passed, {'$%.2f' % cost if known else 'cost unknown for this model'}; details in {out}")
PY
