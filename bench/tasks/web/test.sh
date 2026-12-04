#!/usr/bin/env bash
want=$(curl -s --max-time 20 https://static.rust-lang.org/dist/channel-rust-stable.toml | awk -F'"' '/^\[pkg\.rust\]/{f=1} f && /^version/{print $2; exit}' | cut -d' ' -f1)
got=$(tr -d '[:space:]' < answer.txt)
echo "want $want got $got"; [ -n "$want" ] && [ "$got" = "$want" ]
