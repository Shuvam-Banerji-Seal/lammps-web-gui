"""Where the phrases and pauses of a line are, in seconds: phrases.py <id>.. (tour lines as paced)"""
import os
FILM = os.environ.get('FILM') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # this video/ folder
import sys, numpy as np, soundfile as sf
for i in sys.argv[1:]:
    w, sr = sf.read(next(p for p in (f'{FILM}/voice/tour/{i}.wav', f'{FILM}/voice/out/{i}.wav') if os.path.exists(p))); h = int(.02 * sr); e = np.array([np.sqrt(np.mean(w[k:k + h] ** 2)) for k in range(0, len(w) - h, h)]); on = e > .006; seg = []; s = None; gap = 0
    for k, v in enumerate(on):
        if v: s = k if s is None else s; last = k; gap = 0
        elif s is not None:
            gap += 1
            if gap >= 4: seg.append((s * .02, last * .02 + .02)); s = None
    if s is not None: seg.append((s * .02, last * .02 + .02))
    print(i, f'{len(w)/sr:.2f}', ' '.join(f'{a:.2f}-{b:.2f}' for a, b in seg))
