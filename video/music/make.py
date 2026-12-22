#!/usr/bin/env python3
"""The films' music with ACE Music V1 Flash on a local ComfyUI (port 8190). make.py <cue>.. [--seeds 1,2]"""
import json, sys, time, urllib.request
B = 'http://127.0.0.1:8190'
CUES = {
 'ad_tension': (30, "Cinematic trailer intro, 100 BPM, D minor, 4/4, instrumental. Near silence, then a deep sub bass drone, a slow heartbeat-like low drum, glassy high piano notes with long reverb, rising string tremolo and a growing riser that builds unbearable tension towards the end. Dark, scientific, mysterious, epic film trailer sound design, wide stereo. No vocals."),
 'ad_drive': (60, "Epic hybrid trailer music, 120 BPM, D minor, 4/4, instrumental. Starts immediately at full energy with a huge impact. Driving pulsing analog synth bass arpeggio, powerful taiko and cinematic drums, short staccato strings ostinato, bold brass hits, bright synth lead, energetic and inspiring technology commercial, constant momentum, big modern mix, wide stereo. No vocals."),
 'ad_reveal': (36, "Emotional cinematic resolution, 80 BPM, D major, 4/4, instrumental. Opens almost silent with a single soft piano and airy pads, a feeling of wonder and discovery, warm strings swell into a luminous triumphant finale with french horns and deep drums, one last big final chord with long ringing decay at the end. Awe-inspiring, elegant. No vocals."),
 'tour_a': (150, "Warm minimal electronic background music for a science tutorial, 92 BPM, C major, 4/4, instrumental. Soft Rhodes electric piano chords, gentle plucked synth arpeggio, light brushed electronic percussion, mellow round bass. Curious, optimistic, calm and unobtrusive, steady level without big changes, clean modern production. No vocals."),
 'tour_b': (150, "Ambient downtempo background music for a documentary about discovery, 84 BPM, A minor to C major, 4/4, instrumental. Soft evolving pads, muted marimba and kalimba patterns, subtle clicks and a soft pulse, gentle felt piano melody. Focused, curious, hopeful, unobtrusive, steady level. No vocals."),
}
def call(p, d=None): return json.load(urllib.request.urlopen(urllib.request.Request(B + p, json.dumps(d).encode() if d else None, {'content-type': 'application/json'}), timeout=60))
if __name__ == '__main__':
    a = [x for x in sys.argv[1:] if not x.startswith('--')]; seeds = [int(v) for v in next((x.split('=')[1] for x in sys.argv if x.startswith('--seeds=')), '1,2').split(',')]
    for cue in a or CUES:
        secs, cap = CUES[cue]
        for sd in seeds:
            g = {"1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "ace_music_v1_flash_int8_convrot.safetensors"}},
                 "7": {"class_type": "TextEncodeAceMusicFlash", "inputs": {"clip": ["1", 1], "caption": cap, "lyrics": "", "duration": secs, "seed": 700 + 13 * sd, "use_abc": False, "plan_mode": "generate"}},
                 "8": {"class_type": "EmptyAceMusicFlashLatentAudio", "inputs": {"seconds": ["7", 1], "batch_size": 1}}, "9": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["7", 0]}},
                 "10": {"class_type": "KSampler", "inputs": {"model": ["1", 0], "positive": ["7", 0], "negative": ["9", 0], "latent_image": ["8", 0], "seed": 700 + 13 * sd, "steps": 15, "cfg": 1, "sampler_name": "ab3", "scheduler": "simple", "denoise": 1}},
                 "11": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["10", 0], "vae": ["1", 2]}}, "12": {"class_type": "SaveAudio", "inputs": {"audio": ["11", 0], "filename_prefix": f"{cue}_{sd}"}}}
            t = time.time(); r = call('/prompt', {'prompt': g})
            if r.get('node_errors'): sys.exit(json.dumps(r['node_errors'])[:1500])
            while not (h := call(f"/history/{r['prompt_id']}").get(r['prompt_id'])): time.sleep(2)
            print(cue, sd, h['status']['status_str'], [x['filename'] for o in h['outputs'].values() for x in o.get('audio', [])], f'{time.time()-t:.0f}s', flush=True)
            if h['status']['status_str'] == 'error': print(json.dumps(h['status']['messages'][-1])[:600])
