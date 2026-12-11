"""Read LAMMPS text dump files (as written by the app's engine) into numpy arrays, cached as .npz."""
import os, numpy as np

def read_dump(path):
    cache = os.path.join(os.path.dirname(__file__), '..', 'cache', os.path.basename(path) + '.npz')
    if os.path.exists(cache) and os.path.getmtime(cache) > os.path.getmtime(path):
        z = np.load(cache, allow_pickle=True)
        return z['cols'].tolist(), list(z['frames']), list(z['boxes']), list(z['steps'])
    frames, boxes, steps, cols = [], [], [], None
    with open(path) as f:
        lines = f.read().split('\n')
    i = 0; n = len(lines)
    while i < n:
        if lines[i].startswith('ITEM: TIMESTEP'):
            step = int(lines[i+1]); nat = int(lines[i+3])
            b = np.array([[float(x) for x in lines[i+5+k].split()[:2]] for k in range(3)])
            hdr = lines[i+8].split()[2:]
            cols = hdr
            body = lines[i+9:i+9+nat]
            arr = np.array([l.split() for l in body], dtype=np.float64) if nat else np.zeros((0, len(hdr)))
            if nat:
                arr = arr[np.argsort(arr[:, 0])]
            frames.append(arr.astype(np.float32)); boxes.append(b); steps.append(step)
            i += 9 + nat
        else:
            i += 1
    fr = np.empty(len(frames), dtype=object); fr[:] = frames
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    np.savez(cache, cols=np.array(cols), frames=fr, boxes=np.array(boxes), steps=np.array(steps))
    return cols, frames, boxes, steps
