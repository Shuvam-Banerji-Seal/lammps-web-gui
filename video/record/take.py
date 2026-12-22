# a take: one recording with a log of cues (narration lines) and camera moves, all in seconds of the video
import importlib.util
_s = importlib.util.spec_from_file_location('story', f'{FILM}/story/lines.py'); story = importlib.util.module_from_spec(_s); _s.loader.exec_module(story)
TEXT = dict(story.AD + story.TOUR)
class Take:
    def __init__(self, name, pace=2.55):
        self.name, self.pace, self.log = name, pace, []; self.path = f'{FILM}/footage/{name}.mkv'; d.record(self.path); self.until = 0
    @property
    def t(self): return time.monotonic() - d.t0
    def say(self, i):
        'the line starts here, once the one before has been spoken'
        self.hush(); self.log.append({'t': round(self.t, 3), 'say': i}); self.until = self.t + len(TEXT[i].split()) / self.pace + .35
    def hush(self, extra=0):
        w = self.until + extra - self.t
        if w > 0: time.sleep(w)
    def at(self, share):
        'wait until this share of the current line has been spoken'
        n = next(e for e in reversed(self.log) if 'say' in e); T = self.until - n['t']; w = n['t'] + share * T - self.t
        if w > 0: time.sleep(w)
    def cam(self, find=None, zoom=1.0, rect=None):
        'camera: centre on an element (or a rect of screen shares) at this zoom; no target: the whole screen'
        if find:
            x, y = c.at(find); self.log.append({'t': round(self.t, 3), 'cam': [round(x / W, 4), round(y / H, 4), zoom]})
        else: self.log.append({'t': round(self.t, 3), 'cam': [*(rect or (.5, .5)), zoom]})
    def mark(self, k, **v): self.log.append({'t': round(self.t, 3), 'mark': k, **v})
    def end(self, tail=.6):
        self.hush(tail); T = self.t; d.stop(); json.dump({'name': self.name, 'length': round(T, 3), 'log': self.log}, open(self.path[:-4] + '.json', 'w'), indent=0)
        print(self.name, f'{T:.1f}s', len(self.log), 'events', 'pictures', len(d.seen), 'gaps', d.gaps())
def typed(text, cps=70, chunk=2):
    'text appears as fast typing'
    t = time.monotonic()
    for k in range(0, len(text), chunk):
        insert(text[k:k + chunk]); w = t + (k + chunk) / cps - time.monotonic()
        if w > 0: time.sleep(w)
