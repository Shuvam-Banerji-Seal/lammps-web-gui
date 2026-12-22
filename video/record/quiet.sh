#!/bin/bash
# quiet.sh <take.py>..: film with my own renders paused
P=$(pgrep -f 'node render.cjs'); [ -n "$P" ] && kill -STOP $P; for t in "$@"; do timeout 400 python3 ctl.py takes/$t.py; done; [ -n "$P" ] && kill -CONT $P 2>/dev/null
