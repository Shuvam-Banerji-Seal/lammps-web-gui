"""Voiceover: speak the narration with Festival (HTS voice cmu_us_slt_arctic_hts), then mix it over
out/music.wav with the music ducked under the voice. Writes out/mix.wav.

The narration and its start times (seconds) live in NARRATION below; text is respelled so the
voice says LAMMPS as "lamps" and GUI as "gooey".
"""
import os, subprocess, wave, tempfile
import numpy as np
import audio as A

SR = A.SR
NARRATION = [
    (2.25, 'Molecular dynamics.'),
    (5.05, 'In your browser.'),
    (7.05, 'On your own hardware.'),
    (9.05, 'True to LAMMPS.'),
    (12.9, 'LAMMPS Web GUI.'),
    (18.6, 'Type a LAMMPS input, press Run, and watch the atoms move, with live thermo and a 3D view.'),
    (28.6, 'It spreads the work across your CPU cores, and runs the forces on your GPU where the browser allows it.'),
    (36.6, 'Build scripts as a flowchart. Branch an idea, and check every line against the LAMMPS manual.'),
    (46.6, 'Open structures and trajectories, play them back, and measure them.'),
    (56.6, 'When you outgrow the browser, it writes the build for your own LAMMPS.'),
    (62.6, 'And every result is checked against native LAMMPS. Thousands of cases. The same numbers.'),
    (79.0, 'LAMMPS Web GUI. No install, no account, nothing uploaded.'),
]
SAY = [('LAMMPS', 'Lamps'), ('GUI', 'gooey'), ('3D', 'three D'), ('CPU', 'C P U'), ('GPU', 'G P U')]


def speak(text):
    for a, b in SAY:
        text = text.replace(a, b)
    with tempfile.TemporaryDirectory() as d:
        tf, wf, rf = os.path.join(d, 't.txt'), os.path.join(d, 'v.wav'), os.path.join(d, 'r.wav')
        open(tf, 'w').write(text)
        subprocess.run(['text2wave', '-eval', '(voice_cmu_us_slt_arctic_hts)', tf, '-o', wf], check=True,
                       stderr=subprocess.DEVNULL)
        # resample to 48 kHz, take out rumble, add a little presence and warmth, gentle compression
        subprocess.run(['ffmpeg', '-y', '-v', 'error', '-i', wf, '-af',
                        'aresample=48000:resampler=soxr,highpass=f=90,equalizer=f=180:t=q:w=1:g=2,'
                        'equalizer=f=3500:t=q:w=1.2:g=3,acompressor=threshold=-20dB:ratio=3:attack=5:release=80,'
                        'loudnorm=I=-16:TP=-2', '-ac', '1', '-ar', str(SR), rf], check=True)
        w = wave.open(rf)
        x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
    return x


def read_wav(p):
    w = wave.open(p)
    return np.frombuffer(w.readframes(w.getnframes()), np.int16).reshape(-1, 2).astype(np.float32) / 32768


if __name__ == '__main__':
    music = read_wav('out/music.wav')
    n = len(music)
    vo = np.zeros(n, np.float32)
    for t, line in NARRATION:
        x = speak(line)
        i = int(t * SR)
        k = min(len(x), n - i)
        vo[i:i + k] += x[:k]
    # smooth ducking envelope from the voice level
    lev = np.abs(vo)
    win = int(0.25 * SR)
    lev = np.convolve(lev, np.ones(win) / win, 'same')
    gate = np.clip(lev / 0.02, 0, 1)
    gate = np.convolve(gate, np.ones(win) / win, 'same')
    duck = 1 - 0.58 * gate                      # about -7.5 dB under speech
    wet = A.reverb(vo, 1.2, 1.0, seed=9) * 0.08
    L = music[:, 0] * duck + vo * 0.62 + wet
    R = music[:, 1] * duck + vo * 0.62 + wet
    peak = max(np.abs(L).max(), np.abs(R).max())
    if peak > 0.97:
        L *= 0.97 / peak; R *= 0.97 / peak
    pcm = (np.stack([L, R], 1) * 32767).astype(np.int16)
    with wave.open('out/mix.wav', 'wb') as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes(pcm.tobytes())
    print('wrote out/mix.wav', peak)
