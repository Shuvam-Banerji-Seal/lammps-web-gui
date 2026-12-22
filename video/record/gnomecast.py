#!/usr/bin/env python3
"""A private headless GNOME session: Mutter records the screen (its ScreenCast API over PipeWire) and moves the real pointer
and keys (its RemoteDesktop API). Run inside dbus-run-session (see session.sh)."""
import math, os, subprocess, sys, threading, time
import gi
gi.require_version('Gst', '1.0')
from gi.repository import Gio, GLib, Gst

Gst.init(None)
W, H = (int(v) for v in os.environ.get('FILM_SIZE', '2560x1440').split('x'))
FPS = int(os.environ.get('FILM_FPS', '60'))


class Desktop:
    def __init__(self):
        self.bus = Gio.bus_get_sync(Gio.BusType.SESSION)
        self.loop = GLib.MainLoop()
        threading.Thread(target=self.loop.run, daemon=True).start()
        rd = self.call('org.gnome.Mutter.RemoteDesktop', '/org/gnome/Mutter/RemoteDesktop', 'org.gnome.Mutter.RemoteDesktop', 'CreateSession')[0]
        self.rd = rd
        sid = self.call('org.gnome.Mutter.RemoteDesktop', rd, 'org.freedesktop.DBus.Properties', 'Get', GLib.Variant('(ss)', ('org.gnome.Mutter.RemoteDesktop.Session', 'SessionId')))[0]
        self.sc = self.call('org.gnome.Mutter.ScreenCast', '/org/gnome/Mutter/ScreenCast', 'org.gnome.Mutter.ScreenCast', 'CreateSession',
                            GLib.Variant('(a{sv})', ({'remote-desktop-session-id': GLib.Variant('s', sid)},)))[0]
        self.stream = self.call('org.gnome.Mutter.ScreenCast', self.sc, 'org.gnome.Mutter.ScreenCast.Session', 'RecordMonitor',
                                GLib.Variant('(sa{sv})', ('', {'cursor-mode': GLib.Variant('u', 1)})))[0]
        self.node = None
        got = threading.Event()

        def on(_c, _s, _p, _i, _sig, params):
            self.node = params[0]
            got.set()
        self.bus.signal_subscribe('org.gnome.Mutter.ScreenCast', 'org.gnome.Mutter.ScreenCast.Stream', 'PipeWireStreamAdded', self.stream, None, 0, on)
        self.call('org.gnome.Mutter.RemoteDesktop', rd, 'org.gnome.Mutter.RemoteDesktop.Session', 'Start')
        if not got.wait(10): raise RuntimeError('no PipeWire stream')
        self.x, self.y = W / 2, H / 2
        self.pipe = None

    def call(self, dest, path, iface, method, args=None):
        r = self.bus.call_sync(dest, path, iface, method, args, None, 0, 20000, None)
        return r.unpack() if r else None

    def _rd(self, method, fmt, *args):
        self.bus.call_sync('org.gnome.Mutter.RemoteDesktop', self.rd, 'org.gnome.Mutter.RemoteDesktop.Session', method, GLib.Variant(fmt, args), None, 0, 5000, None)

    # ---- recording
    def record(self, path, crf=12):
        self.stop()
        desc = (f'pipewiresrc name=src path={self.node} do-timestamp=true keepalive-time=1000 always-copy=true ! queue max-size-buffers=240 max-size-bytes=0 max-size-time=0 ! videorate ! video/x-raw,framerate={FPS}/1 ! '
                f'videoconvert n-threads=6 ! video/x-raw,format=I420 ! queue max-size-buffers=240 max-size-bytes=0 max-size-time=0 ! x264enc speed-preset=ultrafast pass=quant quantizer={crf} key-int-max=30 threads=10 ! '
                f'h264parse ! matroskamux ! filesink async=false sync=false location={path}')
        for attempt in range(4):
            self.pipe = Gst.parse_launch(desc); self.seen = []
            self.pipe.get_by_name('src').get_static_pad('src').add_probe(Gst.PadProbeType.BUFFER, lambda *_: (self.seen.append(time.monotonic()), Gst.PadProbeReturn.OK)[1])
            self.pipe.set_state(Gst.State.PLAYING); self.t0 = time.monotonic(); self.path = path; ok = False
            for k in range(60):  # Mutter sends a picture only when something changes: move the pointer until pictures flow
                self.warp(self.x + (k % 2) * 0.6, self.y); time.sleep(0.03)
                if len(self.seen) > 8: ok = True; break
            if ok: self.t0 = self.seen[0]; return
            print('no pictures, starting the recorder again', len(self.seen)); self.pipe.set_state(Gst.State.NULL); self.pipe = None; time.sleep(0.5)
        raise RuntimeError('the recorder gets no pictures')

    def gaps(self, least=1.0):
        's of the video where no picture came'
        s = self.seen; return [(round(a - self.t0, 1), round(b - a, 1)) for a, b in zip(s, s[1:]) if b - a > least]

    def stop(self):
        if not self.pipe: return
        self.pipe.send_event(Gst.Event.new_eos())
        m = self.pipe.get_bus().timed_pop_filtered(8 * Gst.SECOND, Gst.MessageType.EOS | Gst.MessageType.ERROR)
        if m is None: print('no end of stream from the recorder')
        elif m.type == Gst.MessageType.ERROR: print('recorder:', m.parse_error())
        self.pipe.set_state(Gst.State.NULL)
        self.pipe = None

    # ---- the pointer: moves as a hand does (minimum-jerk along a slightly bent path)
    def warp(self, x, y):
        self._rd('NotifyPointerMotionAbsolute', '(sdd)', self.stream, float(x), float(y))
        self.x, self.y = x, y

    def move(self, x, y, seconds=None, bend=0.06):
        x0, y0 = self.x, self.y
        d = math.hypot(x - x0, y - y0)
        if d < 1: return
        T = seconds or min(1.25, 0.28 + 0.16 * math.log2(1 + d / 60))
        nx, ny = -(y - y0) / d, (x - x0) / d
        t0 = time.monotonic()
        while True:
            u = min(1, (time.monotonic() - t0) / T)
            s = u ** 3 * (10 - 15 * u + 6 * u * u)
            b = bend * d * math.sin(math.pi * s)
            self.warp(x0 + (x - x0) * s + nx * b, y0 + (y - y0) * s + ny * b)
            if u >= 1: break
            time.sleep(1 / 120)
        self.x, self.y = x, y

    def button(self, down, which=0x110):
        self._rd('NotifyPointerButton', '(ib)', which, down)

    def click(self, x=None, y=None, seconds=None):
        if x is not None: self.move(x, y, seconds)
        time.sleep(0.10)
        self.button(True); time.sleep(0.07); self.button(False)

    def drag(self, x, y, seconds=1.2):
        self.button(True); time.sleep(0.05); self.move(x, y, seconds, bend=0.02); time.sleep(0.05); self.button(False)

    def scroll(self, dy, steps=None, gap=0.012):
        n = steps or max(1, int(abs(dy) / 12))
        for _ in range(n):
            self._rd('NotifyPointerAxis', '(ddu)', 0.0, dy / n, 0)
            time.sleep(gap)

    def key(self, sym, hold=0.02):
        self._rd('NotifyKeyboardKeysym', '(ub)', sym, True); time.sleep(hold)
        self._rd('NotifyKeyboardKeysym', '(ub)', sym, False)

    def chord(self, *syms):
        for s in syms: self._rd('NotifyKeyboardKeysym', '(ub)', s, True); time.sleep(0.03)
        for s in reversed(syms): self._rd('NotifyKeyboardKeysym', '(ub)', s, False); time.sleep(0.03)
