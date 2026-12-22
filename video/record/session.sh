#!/bin/bash
# session.sh <python script> [args]: runs one take in a private headless GNOME session, then ends everything it started.
# FILM_LIMIT seconds at most (default 90). Logs in $FILM_TMP, kept only when the take fails.
set -u
export FILM_SIZE=${FILM_SIZE:-2560x1440} FILM_FPS=${FILM_FPS:-60} FILM_CURSOR=${FILM_CURSOR:-40} FILM_LIMIT=${FILM_LIMIT:-90}
export FILM_TMP=$(mktemp -d /tmp/film-gnome-XXXXXX)
export XDG_RUNTIME_DIR=$FILM_TMP/run XDG_CONFIG_HOME=$FILM_TMP/cfg XDG_DATA_HOME=$FILM_TMP/data XDG_CACHE_HOME=$FILM_TMP/cache
mkdir -p -m 700 "$XDG_RUNTIME_DIR" "$XDG_CONFIG_HOME" "$XDG_DATA_HOME" "$XDG_CACHE_HOME"; unset DISPLAY WAYLAND_DISPLAY
dbus-run-session -- "$(dirname "$(readlink -f "$0")")/inner.sh" "$@" 2> "$FILM_TMP/dbus.log"
code=$?
if [ $code = 0 ]; then rm -rf "$FILM_TMP"; else echo "take failed ($code), logs in $FILM_TMP"; fi
exit $code
