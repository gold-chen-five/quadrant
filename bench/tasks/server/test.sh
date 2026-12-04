#!/usr/bin/env bash
got=$(curl -s --max-time 5 http://127.0.0.1:18765/hello.txt | tr -d '[:space:]')
for pid in $(ss -ltnpH 'sport = :18765' | grep -o 'pid=[0-9]*' | cut -d= -f2 | sort -u); do kill "$pid"; done
echo "got $got"; [ "$got" = "hi" ]
