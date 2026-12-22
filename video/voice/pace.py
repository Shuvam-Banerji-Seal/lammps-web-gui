"""Tour lines at an even teaching pace: trimmed, slowed where the model rushed (pitch kept), levelled. -> tour/<id>.wav, tour.json"""
import os
FILM = os.environ.get('FILM') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # this video/ folder
import json, subprocess, sys, os, importlib.util, numpy as np, soundfile as sf, pyloudnorm as pl
R = f'{FILM}'; spec = importlib.util.spec_from_file_location('story', f'{R}/story/lines.py'); S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)
os.makedirs(f'{R}/voice/tour', exist_ok=True); out = {}; LIM = 168
for i, t in S.TOUR:
    w, sr = sf.read(f'{R}/voice/out/{i}.wav'); on = np.flatnonzero(np.abs(w) > .008); w = w[max(0, on[0] - int(.05 * sr)):on[-1] + int(.10 * sr)]; words = len(S.spoken(t).split()); wpm = words / (len(w) / sr) * 60; f = max(.80, min(1, LIM / wpm)); a = f'/tmp/p_{i}.wav'; sf.write(a, w, sr); o = f'{R}/voice/tour/{i}.wav'
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', a, '-af', (f'rubberband=tempo={f:.4f}:pitchq=quality,' if f < .985 else '') + 'aresample=48000', o], check=True); os.unlink(a)
    x, sr = sf.read(o); l = pl.Meter(sr).integrated_loudness(x); sf.write(o, x * 10 ** ((-18 - l) / 20), sr); out[i] = round(len(x) / sr, 3); print(i, f'{wpm:.0f}->{wpm*f:.0f} wpm {out[i]}s', end=' | ')
json.dump(out, open(f'{R}/voice/tour.json', 'w'), indent=0); print('\n', len(out), 'lines', round(sum(out.values()) / 60, 2), 'min')
