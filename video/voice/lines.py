"""Record narration with a cloned voice (Qwen3-TTS Base). lines.py AD|TOUR <ref wav> [id,id,..]  -> voice/out/<id>.wav"""
import os
FILM = os.environ.get('FILM') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # this video/ folder
import sys, time, importlib.util, numpy as np, soundfile as sf, torch
torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', 8)))
spec = importlib.util.spec_from_file_location('story', f'{FILM}/story/lines.py'); S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)
from qwen_tts import Qwen3TTSModel
OUT = f'{FILM}/voice/out'; which, ref = sys.argv[1], sys.argv[2]; ids = sys.argv[3].split(',') if len(sys.argv) > 3 else None
L = [(i, t) for i, t in getattr(S, which) if (i in ids if ids else not os.path.exists(f'{OUT}/{i}.wav'))]; os.makedirs(OUT, exist_ok=True)
REF = {'AD': "Take water. Trap it between two sheets of carbon, each one atom thin. Now squeeze. What happens next... is up to you.",
       'TOUR': "Welcome to the notebook. This is where the real work happens. You type a few lines into a cell, press shift and enter, and the atoms start to move, right here in the page. Let's build something together."}[which]
DEV = os.environ.get('DEV', 'cpu')
m = Qwen3TTSModel.from_pretrained(os.environ['QWEN_TTS_BASE'], device_map=DEV, dtype=torch.float32 if DEV == 'cpu' else torch.bfloat16, attn_implementation='sdpa')
prompt = m.create_voice_clone_prompt(ref_audio=ref, ref_text=REF)
L.sort(key=lambda x: len(x[1])); N = int(os.environ.get('BATCH', 6))   # lines of like length together: a batch runs until its longest ends
for k in range(0, len(L), N):
    part = L[k:k + N]; t = time.time(); torch.manual_seed(int(os.environ.get('SEED', 42)))
    wavs, sr = m.generate_voice_clone(text=[S.spoken(x) for _, x in part], language=['English'] * len(part), voice_clone_prompt=prompt * len(part))
    for (i, x), w in zip(part, wavs): sf.write(f'{OUT}/{i}.wav', w, sr); print(i, f'{len(w)/sr:.1f}s', flush=True)
    print(f'batch {k//N}: {sum(len(w) for w in wavs)/sr:.0f}s audio in {time.time()-t:.0f}s', flush=True)
