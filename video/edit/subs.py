#!/usr/bin/env python3
"""Subtitles of both films (WebVTT and SRT) from the narration: lines of at most two times 42 letters, timed by length."""
import os
FILM = os.environ.get('FILM') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # this video/ folder
import json, re, importlib.util
R = f'{FILM}'; spec = importlib.util.spec_from_file_location('story', f'{R}/story/lines.py'); S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)
def split(t):
    parts, cur = [], ''
    for w in t.replace('...', '…').split():
        if len(cur) + len(w) + 1 > 78 or (len(cur) > 44 and re.search(r'[.!?:,]$', cur)): parts.append(cur); cur = w
        else: cur = (cur + ' ' + w).strip()
    return parts + [cur]
def wrap(s):
    if len(s) <= 42: return s
    c = min((abs(i - len(s) / 2), i) for i, ch in enumerate(s) if ch == ' ')[1]; return s[:c] + '\n' + s[c + 1:]
def cues(vo):
    for v in vo:
        p = split(v['text']); n = sum(map(len, p)); t = v['start']
        for x in p: d = v['len'] * len(x) / n; yield t, t + d - .03, wrap(x); t += d
f = lambda t, c: f'{int(t//3600):02d}:{int(t%3600//60):02d}:{t%60:06.3f}'.replace('.', c)
def write(name, vo):
    q = list(cues(vo)); open(f'{R}/edit/out/{name}.vtt', 'w').write('WEBVTT\n\n' + '\n\n'.join(f'{f(a, ".")} --> {f(b, ".")}\n{x}' for a, b, x in q) + '\n'); open(f'{R}/edit/out/{name}.srt', 'w').write('\n\n'.join(f'{i+1}\n{f(a, ",")} --> {f(b, ",")}\n{x}' for i, (a, b, x) in enumerate(q)) + '\n'); print(name, len(q), 'subtitles')
E_ = json.load(open(f'{R}/edit/src/data/tour.json')); write('tour', sorted(E_['vo'], key=lambda v: v['start']))
VO = eval(re.search(r'^VO = (dict\(.*\))$', open(f'{R}/sfx/mix_ad.py').read(), re.M)[1]); L = json.load(open(f'{R}/voice/lengths.json')); write('ad', [dict(start=t + .3, len=L[i] - .35, text=dict(S.AD)[i]) for i, t in VO.items()])
