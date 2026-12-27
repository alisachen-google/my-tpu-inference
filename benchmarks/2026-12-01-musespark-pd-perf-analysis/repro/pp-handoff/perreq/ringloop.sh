#!/bin/bash
# ringloop.sh <tree> RUNS=<relay>:<depth>:<late|sent>,... [ENV=value ...]: ringloop.py against a tree in the unit-test container (CPU only, no jobs)
T=$1; shift
cp "$(dirname "$(readlink -f "$0")")/ringloop.py" /mnt/disks/scratch/alisachen/tmp/ringloop_test.py
e=(); for x in "$@"; do e+=(-e "$x"); done
exec sudo docker run --rm --network none --user $(id -u):$(id -g) -v /mnt/disks/scratch/alisachen:/mnt/disks/scratch/alisachen \
  -v "$HOME/.local/share/uv:$HOME/.local/share/uv:ro" -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=python:. -e HOME=/tmp "${e[@]}" -w "$T" ubuntu:24.04 \
  /mnt/disks/scratch/alisachen/venv-ws1/bin/python -m pytest -q -s -p no:cacheprovider /mnt/disks/scratch/alisachen/tmp/ringloop_test.py
