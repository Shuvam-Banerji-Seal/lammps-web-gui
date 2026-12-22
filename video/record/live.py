"""Keeps the desktop open and runs the Python code that ctl.py sends (one take after another, same Chrome)."""
import os
FILM = os.environ.get('FILM') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # this video/ folder
import contextlib, io, os, socket, sys, traceback
from gnomecast import *
from chrome import *
SOCK = f'{FILM}/record/live.sock'
if os.path.exists(SOCK): os.unlink(SOCK)
env = dict(globals()); env['d'] = Desktop()
s = socket.socket(socket.AF_UNIX); s.bind(SOCK); s.listen(1); print('live, stream', env['d'].node, flush=True)
while True:
    con, _ = s.accept(); f = con.makefile('rwb'); code = f.read().decode()
    if code == 'quit': break
    class Out(io.TextIOBase):
        def write(self, t):
            try: con.sendall(t.encode())
            except OSError: pass
            return len(t)
    with contextlib.redirect_stdout(Out()):
        try: exec(compile(code, 'take', 'exec'), env)
        except BaseException: print(traceback.format_exc())
    f.close(); con.shutdown(socket.SHUT_RDWR); con.close()
