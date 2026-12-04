#!/usr/bin/env bash
want=$(awk '$9 ~ /^5/ {print $1}' access.log | sort -u | wc -l)
got=$(tr -d '[:space:]' < answer.txt)
echo "want $want got $got"; [ "$got" = "$want" ]
