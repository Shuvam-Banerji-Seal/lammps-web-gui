#!/usr/bin/env python3
"""Take logs + narration -> src/data/tour.json: segments of footage, camera moves, narration, chapters and callouts (seconds)."""
import os
FILM = os.environ.get('FILM') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # this video/ folder
import json, importlib.util
R = f'{FILM}'; spec = importlib.util.spec_from_file_location('story', f'{R}/story/lines.py'); S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)
VO = json.load(open(f'{R}/voice/tour.json')); TEXT = dict(S.TOUR); log = lambda n: json.load(open(f'{R}/footage/{n}.json'))
TAKES = {n: log(n) for n in ('opening', 'tour_viewer', 'tour_measure', 'tour_builder', 'nb1', 'nb2', 'nb3', 'nb3b', 'nb4', 'nb5', 'nb6', 'compiler', 'tests', 'agents')}
def cue(n, i): return next(e['t'] for e in TAKES[n]['log'] if e.get('say') == i or e.get('mark') == i)
def nxt(n, i):
    'where the footage of a line ends: the next line of the take, or its end'
    t = cue(n, i); later = [e['t'] for e in TAKES[n]['log'] if 'say' in e and e['t'] > t + .01]; return min(later) if later else TAKES[n]['length'] - .1
segs, vo, chapters, calls = [], [], [], []; T = 0.
GAP = .45
def cams(n, a, b, dur):
    'camera moves of a stretch of footage, in seconds of the segment; the first entry is where the camera already is'
    ev = [(e['t'], *e['cam']) for e in TAKES[n]['log'] if 'cam' in e] if n in TAKES else []; before = [e for e in ev if e[0] <= a + .05]; cur = before[-1][1:] if before else (.5, .5, 1.); k = [[0, *cur]]; r = (b - a) / dur
    for e in ev:
        if a + .05 < e[0] < b:
            t = (e[0] - a) / r; k += [[round(max(k[-1][0], t), 3), *cur], [round(max(k[-1][0], t) + 1.0, 3), *e[1:]]]; cur = e[1:]
    return k
def seg(src, a, b, dur, hero=False, cam=None, **kw):
    global T
    r = (b - a) / dur; segs.append(dict(src=src, at=round(a, 3), rate=round(r, 4), dur=round(dur, 3), start=round(T, 3), cam=cam or ([[0, .5, .5, 1.]] if hero else cams(src, a, b, dur)), hero=hero, badge=round(r) if r > 1.8 and not hero else 0, **kw)); T += dur
def say(i, lead=0.): vo.append(dict(id=i, start=round(T + lead, 3), len=VO[i], text=TEXT[i]))
def line(i, src, extra=0., a=None, b=None, cam=None, lead=0., **kw):
    'a narrated stretch of a take'
    a = cue(src, i) if a is None else a; b = nxt(src, i) if b is None else b; need = lead + VO[i] + GAP + extra; dur = max(need, (b - a) / kw.pop('fast', 1.45)); dur = min(dur, (b - a) / .62) if (b - a) / dur < .62 else dur
    say(i, lead); t0 = T; seg(src, a, b, dur, cam=cam, **kw)
    if need - (T - t0) > .05: seg(src, b - .05, b - .0, need - (T - t0), cam=[[0, *segs[-1]['cam'][-1][1:]]], freeze=True)
    return t0
def chapter(title, sub=''): chapters.append(dict(title=title, sub=sub, start=round(T, 3)))
def call(i, text, share=.15, dur=4.2, pos='right', sub='', kind='note'):
    v = next(x for x in vo if x['id'] == i); calls.append(dict(text=text, sub=sub, start=round(v['start'] + share * v['len'], 3), dur=dur, pos=pos, kind=kind))

def modules_named():
    'the five modules, each on screen while it is named (the pauses of the line: voice/phrases.py)'
    end = VO['t04'] + GAP; cuts = [0, 2.35, 3.7, 4.95, 6.15, 8.1, end]; at = [('opening', cue('opening', 't04')), ('tour_builder', 37.5), ('compiler', 9.3), ('tour_viewer', 12.6), ('nb3', 66.), ('tests', 14.)]; say('t04')
    for (src, a), x, y in zip(at, cuts, cuts[1:]): seg(src, a, a + y - x, y - x, cam={'nb3': [[0, .5, .60, 1.32]], 'opening': [[0, .20, .16, 1.42], [1.3, .70, .16, 1.42]]}.get(src))

# ---- opening
chapters.append(dict(title='Intro', sub='', start=0.))
say('t01', 1.0); seg('trap', .4, 6.6, 6.2, hero=True); seg('squeeze', .3, 6.5, VO['t01'] + 1.0 + GAP - 6.2, hero=True)
say('t02', .1); seg('answer', 7.2, 11.9, VO['t02'] + .1 + .7, hero=True, title=True)
chapter('First look', 'Open the page. That is the installation.')
seg('opening', cue('opening', 'type') - .9, cue('opening', 't03'), 5.4)
line('t03', 'opening', cam=[[0, .5, .5, 1.], [.6, .5, .5, 1.], [10.6, .20, .16, 1.42]]); modules_named(); line('t05', 'opening', extra=.6)
# ---- viewer
chapter('Structure Viewer', 'Look at anything made of atoms')
line('v01', 'tour_viewer'); line('v02', 'tour_viewer', extra=1.0); line('v03', 'tour_viewer', extra=.6); line('v04', 'tour_viewer', extra=.4); line('v05', 'tour_measure', extra=.8); line('v06', 'tour_viewer', extra=.8); line('v07', 'tour_viewer', extra=.4)
# ---- builder
chapter('Script Builder', 'LAMMPS input as a flowchart')
for i, x in (('b01', 0), ('b02', .5), ('b03', .4), ('b04', .6), ('b05', .8), ('b06', .3)): line(i, 'tour_builder', extra=x)
# ---- notebook
chapter('MD Notebook', 'Water between two sheets of graphene')
line('n01', 'nb1', extra=.3)
for i, x in (('n02', .2), ('n03', .2), ('n04', .2), ('n05', .9), ('n06', .3), ('n07', 1.6)): line(i, 'nb1', extra=x)
line('n08', 'nb2', extra=.2); line('n09', 'nb2', extra=.4); line('n10', 'nb2', extra=.8, fast=2.2)
chapter('The press', 'A lid, a push, and a thousand atmospheres')
line('n11', 'nb3', extra=.1); line('n12', 'nb3', extra=.2); line('n13', 'nb3', extra=.5, b=cue('nb3', 'n14')); line('n14', 'nb3', extra=.2)
FS = [[0, .5, .60, 1.32], [2.2, .5, .60, 1.32], [4.5, .49, .46, 1.5]]; line('n15', 'nb3', extra=2.2, fast=99, cam=FS)
c16 = nxt('nb3', 'n16'); st = [e['t'] for e in TAKES['nb3']['log'] if e.get('mark') == 'step' and e.get('step', 0) >= 2650]; line('n16', 'nb3', extra=1.2, fast=99, b=st[0] if st else c16, cam=[[0, .49, .46, 1.5], [6, .49, .50, 1.75]])
line('n17', 'nb3b', extra=.8)
chapter('The answer', 'Measure where the water is')
line('n18', 'nb4', extra=.6); line('n19', 'nb5', extra=.6); line('n20', 'nb5', extra=1.4); line('n21', 'nb5', extra=1.6, chart=True)
say('n22', .1); seg('answer', 5.4, 11.9, VO['n22'] + .1 + 1.6, hero=True)
# ---- take away
chapter('Take it with you', 'Videos, files, notebooks')
for i in ('m01', 'm02', 'm03', 'm04'): line(i, 'nb6', extra=.3)
chapter('Your own LAMMPS', 'Build it, compare it, automate it')
line('c01', 'compiler', extra=.2); line('c02', 'compiler', extra=.4); line('x01', 'tests', extra=1.2, fast=2.6); line('x02', 'agents', extra=.5)
# ---- close
chapter('Outro'); say('o01', .3); seg('sheet', 0, VO['o01'] + VO['o02'] + 6.4, VO['o01'] + VO['o02'] + 6.4, hero=True, end=True); vo.append(dict(id='o02', start=round(T - 6.1 - VO['o02'] + .9, 3), len=VO['o02'], text=TEXT['o02']))
# ---- callouts
call('n02', 'units real', .30, 4.0, sub='Å · kcal/mol · fs'); call('n03', '4 atoms × 16 × 9', .55, 4.6, sub='576 carbon atoms in each sheet'); call('n05', 'Shift + Enter', .0, 3.0, kind='keys', pos='bottom'); call('n07', '480 molecules', .2, 4.0, sub='1,440 atoms of water', pos='bottom')
call('n08', 'long-range electrostatics', .62, 5.0, sub='kspace_style pppm, slab 3.0'); call('n12', '100 MPa', .45, 5.0, sub='about 1,000 atmospheres'); call('n16', '22 Å → 13 Å', .25, 5.5, sub='the gap between the sheets', pos='bottom')
json.dump(dict(length=round(T, 3), segs=segs, vo=vo, chapters=chapters, calls=calls), open(f'{R}/edit/src/data/tour.json', 'w'), indent=0)
print(f'{T/60:.2f} min, {len(segs)} segments'); print(' '.join(f"{s['src']}@{s['at']:.0f}x{s['rate']:.2f}" for s in segs)); print([f"{int(c['start']//60)}:{int(c['start']%60):02d} {c['title']}" for c in chapters])
