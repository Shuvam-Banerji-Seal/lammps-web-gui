"""Candidate voices with Qwen3-TTS VoiceDesign. Run with workflow_v/.venv-tts. design.py <name>.."""
import os
FILM = os.environ.get('FILM') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # this video/ folder
import sys, time, torch, numpy as np, soundfile as sf
from qwen_tts import Qwen3TTSModel
import os
DEV = os.environ.get('DEV', 'cpu'); torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', 8)))
M = os.environ['QWEN_TTS_DESIGN']
V = {
 'alto': ("A calm, warm adult woman in her early forties with a medium-low alto voice, speaking like a trusted science documentary presenter. Neutral British English accent. Relaxed, unhurried and conversational, gently enthusiastic, clear articulation, natural falling intonation at the end of sentences. Not high-pitched, not childlike.",
          "Welcome to the notebook. This is where the real work happens. You type a few lines into a cell, press shift and enter, and the atoms start to move, right here in the page. Let's build something together."),
 'trailer': ("A deep, resonant male cinematic trailer narrator in his late forties with a neutral international English accent. Close microphone, velvety low register, slow and deliberate, restrained intensity that builds, dramatic pauses, crisp consonants. Awe, not shouting.",
             "Take water. Trap it between two sheets of carbon, each one atom thin. Now squeeze. What happens next... is up to you."),
 'trailer_f': ("A low, rich, commanding female cinematic trailer narrator in her forties with a neutral international English accent. Close microphone, slightly smoky, slow and deliberate, quiet intensity that builds, dramatic pauses, crisp consonants. Awe and confidence.",
             "Take water. Trap it between two sheets of carbon, each one atom thin. Now squeeze. What happens next... is up to you."),
 'host': ("A warm, bright, articulate female science presenter in her early thirties with a neutral international English accent. Natural and conversational, genuinely curious, smiling, medium pace, clear articulation, like the best online teacher explaining something she loves.",
          "Welcome to the notebook. This is where the real work happens. You type LAMMPS input into a cell, press shift and enter, and the atoms start to move, right here in the page."),
 'host_m': ("A warm, friendly, articulate male science presenter in his thirties with a neutral international English accent. Natural and conversational, genuinely curious, relaxed confidence, medium pace, clear articulation, like the best online teacher explaining something he loves.",
          "Welcome to the notebook. This is where the real work happens. You type LAMMPS input into a cell, press shift and enter, and the atoms start to move, right here in the page."),
}
m = Qwen3TTSModel.from_pretrained(M, device_map=DEV, dtype=torch.float32 if DEV == 'cpu' else torch.bfloat16, attn_implementation='sdpa')
for n in sys.argv[1:] or V:
    ins, text = V[n]
    for take in [int(x) for x in os.environ.get('TAKES', '1,2,3').split(',')]:
        t = time.time(); torch.manual_seed(100 * take)
        w, sr = m.generate_voice_design(text=text, language='English', instruct=ins)
        sf.write(f'{FILM}/voice/cand_{n}_{take}.wav', w[0], sr); print(n, take, f'{len(w[0])/sr:.1f}s audio in {time.time()-t:.0f}s', flush=True)
