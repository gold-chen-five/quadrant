#!/usr/bin/env bash
got=$(tr -d '[:space:]' < answer.txt); echo "got $got"; [ "$got" = "ZEBRA-4471" ]
