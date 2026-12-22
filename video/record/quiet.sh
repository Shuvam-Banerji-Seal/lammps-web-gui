#!/bin/bash
# quiet.sh <take>..: film takes one after the other
cd "$(dirname "$(readlink -f "$0")")"; for t in "$@"; do timeout 400 python3 ctl.py takes/$t.py || exit 1; done
