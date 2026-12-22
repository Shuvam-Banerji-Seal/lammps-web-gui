#!/usr/bin/env python3
"""ctl.py file.py|-|quit : run code in the live desktop"""
import os
FILM = os.environ.get('FILM') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # this video/ folder
import socket, sys
code = 'quit' if sys.argv[1] == 'quit' else (sys.stdin.read() if sys.argv[1] == '-' else open(sys.argv[1]).read())
s = socket.socket(socket.AF_UNIX); s.connect(f'{FILM}/record/live.sock'); s.sendall(code.encode()); s.shutdown(socket.SHUT_WR)
while (b := s.recv(65536)): sys.stdout.write(b.decode('utf8', 'replace')); sys.stdout.flush()
