#!/bin/bash
# benchlog.sh <job>: log of every pod attempt of a bench job (cdkx job log prints nothing when a job was restarted and has several pods)
J=$1; l=$(cdkx job log $J --no-color </dev/null 2>/tmp/benchlog.$$); if [ -n "$l" ]; then echo "$l"; else grep -o '\-p [^ ]* -c bench' /tmp/benchlog.$$ | sort -u | while read -r _ p _ c; do echo "## POD $p"; cdkx job log $J -p $p -c $c --no-color </dev/null 2>/dev/null; done; fi; rm -f /tmp/benchlog.$$
