#!/bin/bash
# ut.sh <tree> <pytest args...>: run unit tests of a serving tree inside an ubuntu:24.04 container (the host's C
# library lacks float128 functions that native wheels need). The tree, the venv and uv's python are bind-mounted.
T=$1; shift
exec sudo docker run --rm --network none --user $(id -u):$(id -g) \
  -v /mnt/disks/scratch/alisachen:/mnt/disks/scratch/alisachen \
  -v /home/alisachen_google_com/.local/share/uv:/home/alisachen_google_com/.local/share/uv:ro \
  -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=python:. -e HOME=/tmp -w "$T" ubuntu:24.04 \
  /mnt/disks/scratch/alisachen/venv-ws1/bin/python -m pytest -q -p no:cacheprovider "$@"
