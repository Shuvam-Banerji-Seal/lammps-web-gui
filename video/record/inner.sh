#!/bin/bash
# inside the private D-Bus session of session.sh
L=$FILM_TMP; say() { echo "[$(date +%T)] $*"; }
gsettings set org.gnome.desktop.interface cursor-size "$FILM_CURSOR"
gsettings set org.gnome.desktop.interface enable-animations false
gsettings set org.gnome.desktop.screensaver lock-enabled false
gsettings set org.gnome.desktop.session idle-delay 0
gsettings set org.gnome.desktop.wm.keybindings toggle-fullscreen "['<Control><Alt>f']"
gsettings set org.gnome.mutter overlay-key ''
gsettings set org.gnome.shell welcome-dialog-last-shown-version 99
pipewire > $L/pw.log 2>&1 & P1=$!
sleep 1; pipewire-media-session > $L/pms.log 2>&1 & P2=$!
sleep 1; gnome-shell --wayland --headless --no-x11 --wayland-display=wl-film --virtual-monitor ${FILM_SIZE}@${FILM_FPS} > $L/shell.log 2>&1 & P3=$!
trap 'kill -9 $P3 $P2 $P1 2>/dev/null' EXIT
for i in $(seq 1 60); do [ -S $XDG_RUNTIME_DIR/wl-film ] && break; sleep 0.25; done
[ -S $XDG_RUNTIME_DIR/wl-film ] || { say "gnome-shell did not start"; tail -5 $L/shell.log; exit 3; }
export WAYLAND_DISPLAY=wl-film
say "desktop ready, sockets: $(cd $XDG_RUNTIME_DIR; ls | tr '\n' ' ')"
for i in $(seq 1 60); do gdbus introspect --session --dest org.gnome.Mutter.RemoteDesktop --object-path /org/gnome/Mutter/RemoteDesktop 2>&1 | grep -q CreateSession && break; sleep 0.25; done; say 'remote control ready'
# Chrome uses the GPU only on X11: it gets an X server of its own, whose one window GNOME shows full screen
Xwayland :77 -shm -noreset -ac > $L/xwl.log 2>&1 & P4=$!
trap 'kill -9 $P4 $P3 $P2 $P1 2>/dev/null' EXIT
for i in $(seq 1 40); do [ -S /tmp/.X11-unix/X77 ] && break; sleep 0.25; done
export DISPLAY=:77; say "X server $([ -S /tmp/.X11-unix/X77 ] && echo ready || echo missing)"
timeout -k 5 $FILM_LIMIT python3 -u "$@"; code=$?; say "take ended with $code"; exit $code
