"""The web engine's dump -> hero.bin (float32 frames x atoms x 3, sorted by id) and hero.json"""
import os
FILM = os.environ.get('FILM') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # this video/ folder
import numpy as np, json
f = open(f'{FILM}/sim/hero/hero.lammpstrj'); X = []; S = []
while (l := f.readline()):
    S.append(int(f.readline())); f.readline(); n = int(f.readline()); [f.readline() for _ in range(5)]
    a = np.array([f.readline().split() for _ in range(n)], dtype=float); a = a[np.argsort(a[:, 0])]; t = a[:, 1].astype(int); X.append(a[:, 2:5])
X = np.array(X, dtype=np.float32); X.tofile(f'{FILM}/render3d/hero.bin'); json.dump({'frames': len(X), 'n': len(t), 'types': t.tolist(), 'steps': S, 'L': [39.36, 38.347605]}, open(f'{FILM}/render3d/hero.json', 'w'))
lid = X[:, t == 3][:, 576:, 2].mean(1); print(X.shape, S[:3], S[-1], 'lid', lid[::50].round(2))
