#!/bin/bash
# up.sh: start the live desktop (up to FILM_LIMIT s), wait until it takes scripts
cd "$(dirname "$(readlink -f "$0")")"; mkdir -p ../footage; L=../footage/live.log
(FILM_LIMIT=${FILM_LIMIT:-7200} setsid ./session.sh live.py > $L 2>&1 &); for i in $(seq 1 60); do grep -q '^live' $L && break; sleep 0.5; done; tail -1 $L
