#!/bin/bash
# relayloop.sh <tree> [ENV=value ...]: run repro/pp-handoff/relayloop.py against a tree in the unit-test container (CPU only, no jobs)
T=$1; shift
cp ~/my-tpu-inference/benchmarks/2026-12-01-musespark-pd-perf-analysis/repro/pp-handoff/relayloop.py /mnt/disks/scratch/alisachen/tmp/relayloop_test.py
e=(); for x in "$@"; do e+=(-e "$x"); done
exec sudo docker run --rm --network none --user $(id -u):$(id -g) -v /mnt/disks/scratch/alisachen:/mnt/disks/scratch/alisachen \
  -v "$HOME/.local/share/uv:$HOME/.local/share/uv:ro" -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=python:. -e HOME=/tmp "${e[@]}" -w "$T" ubuntu:24.04 \
  /mnt/disks/scratch/alisachen/venv-ws1/bin/python -m pytest -q -s -p no:cacheprovider /mnt/disks/scratch/alisachen/tmp/relayloop_test.py
