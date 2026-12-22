"""every narration file: length, pace, and the words Whisper hears differently from the script"""
import os
FILM = os.environ.get('FILM') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # this video/ folder
import sys, glob, re, json, difflib, warnings, numpy as np, soundfile as sf, librosa, torch, importlib.util
warnings.filterwarnings('ignore'); torch.set_num_threads(6)
spec = importlib.util.spec_from_file_location('story', f'{FILM}/story/lines.py'); S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S); T = dict(S.AD + S.TOUR)
from transformers import WhisperForConditionalGeneration, WhisperProcessor
M = os.environ['WHISPER']; pr = WhisperProcessor.from_pretrained(M); m = WhisperForConditionalGeneration.from_pretrained(M, dtype=torch.float32).eval()
norm = lambda s: re.sub(r'[^a-z0-9 ]', '', s.lower().replace('-', ' ').replace('...', ' ')).split(); out = {}
ids = sys.argv[1:] or list(T); ys = {}
for i in ids: w, sr = sf.read(f'{FILM}/voice/out/{i}.wav'); ys[i] = librosa.resample(w.astype(np.float32), orig_sr=sr, target_sr=16000)
for k in range(0, len(ids), 8):
    part = ids[k:k + 8]; f = pr([ys[i] for i in part], sampling_rate=16000, return_tensors='pt').input_features
    with torch.no_grad(): txt = pr.batch_decode(m.generate(f, max_new_tokens=120), skip_special_tokens=True)
    for i, h in zip(part, txt):
        a, b = norm(S.spoken(T[i])), norm(h); d = [(' '.join(a[x:y]), ' '.join(b[u:v])) for t, x, y, u, v in difflib.SequenceMatcher(None, a, b).get_opcodes() if t != 'equal']; L = len(ys[i]) / 16000; out[i] = round(L, 2)
        print(f'{i} {L:5.1f}s {len(a)/L*60:4.0f} wpm', d or '', flush=True)
LEN = f'{FILM}/voice/lengths.json'; old = json.load(open(LEN)) if len(sys.argv) > 1 and os.path.exists(LEN) else {}; json.dump({**old, **out}, open(LEN, 'w'), indent=0)
