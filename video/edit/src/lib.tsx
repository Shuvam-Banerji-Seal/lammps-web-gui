import React from 'react';
import { AbsoluteFill, continueRender, delayRender, Easing, interpolate, OffthreadVideo, Sequence, staticFile, useCurrentFrame, useVideoConfig } from 'remotion';

export const ICE = '#6fb4ff', AMBER = '#ff9b3d', INK = '#04060b', PAPER = '#f4f7ff';
export const TITLE = 'BigShoulders', MONO = 'JBMono', BODY = 'InterV';

const fonts = delayRender('fonts');
if (typeof document !== 'undefined') {
  Promise.all([[TITLE, 'BigShoulders', '100 900'], [MONO, 'JetBrainsMono', '100 800'], [BODY, 'Inter', '100 900']].map(async ([n, f, w]) => {
    const face = new FontFace(n, `url(${staticFile(`fonts/${f}.woff2`)}) format('woff2')`, { weight: w });
    document.fonts.add(await face.load());
  })).then(() => continueRender(fonts));
}

export const clamp = { extrapolateLeft: 'clamp', extrapolateRight: 'clamp' } as const;
export const out = Easing.bezier(0.16, 1, 0.3, 1), inn = Easing.bezier(0.7, 0, 0.84, 0), io = Easing.bezier(0.65, 0, 0.35, 1);
/** Value at time t of eased key frames [time, value]. */
export const keys = (t: number, ks: readonly (readonly [number, number])[], ease = io): number => {
  if (t <= ks[0][0]) return ks[0][1];
  for (let i = 1; i < ks.length; i++) if (t <= ks[i][0]) return ks[i - 1][1] + (ks[i][1] - ks[i - 1][1]) * ease((t - ks[i - 1][0]) / (ks[i][0] - ks[i - 1][0]));
  return ks[ks.length - 1][1];
};

/** A directional blur: what a whip pan leaves on film. */
export const Smear: React.FC<{ x?: number; y?: number; children: React.ReactNode }> = ({ x = 0, y = 0, children }) => {
  const id = React.useId().replace(/[^a-z0-9]/gi, '');
  if (x < 0.4 && y < 0.4) return <AbsoluteFill>{children}</AbsoluteFill>;
  return (
    <AbsoluteFill style={{ filter: `url(#${id})` }}>
      <svg width="0" height="0" style={{ position: 'absolute' }}><filter id={id} x="-20%" y="-20%" width="140%" height="140%"><feGaussianBlur stdDeviation={`${x} ${y}`} /></filter></svg>
      {children}
    </AbsoluteFill>
  );
};

export type Move = 'cut' | 'whipL' | 'whipR' | 'whipU' | 'punch' | 'flash' | 'fade' | 'dive';
/** One shot of the timeline, from `from` to `to` seconds, with the camera move that brings it in and takes it out. */
export const Shot: React.FC<{ from: number; to: number; enter?: Move; leave?: Move; children: React.ReactNode; name?: string }> = ({ from, to, enter = 'cut', leave = 'cut', children, name }) => {
  const { fps } = useVideoConfig(); const a = Math.round(from * fps), n = Math.round(to * fps) - a;
  return <Sequence from={a} durationInFrames={n} name={name} premountFor={fps}><Moves n={n} enter={enter} leave={leave}>{children}</Moves></Sequence>;
};
const Moves: React.FC<{ n: number; enter: Move; leave: Move; children: React.ReactNode }> = ({ n, enter, leave, children }) => {
  const f = useCurrentFrame(), { fps, width, height } = useVideoConfig(), k = fps / 60, E = 13 * k, L = 7 * k;
  const p = interpolate(f, [0, E], [1, 0], { ...clamp, easing: out }), q = interpolate(f, [n - L, n], [0, 1], { ...clamp, easing: inn }), dp = Math.max(0, p - interpolate(f + k, [0, E], [1, 0], { ...clamp, easing: out }));
  let x = 0, y = 0, s = 1, bx = 0, by = 0, o = 1, white = 0;
  if (enter === 'whipL') { x += p * width; bx += dp * 420; } if (enter === 'whipR') { x -= p * width; bx += dp * 420; } if (enter === 'whipU') { y += p * height; by += dp * 320; }
  if (enter === 'punch') { s *= 1 + 0.22 * p; bx += dp * 60; by += dp * 60; } if (enter === 'dive') { s *= 1 - 0.55 * p; o *= interpolate(f, [0, 5 * k], [0, 1], clamp); }
  if (enter === 'fade') o *= interpolate(f, [0, 30 * k], [0, 1], clamp); if (enter === 'flash') { white = interpolate(f, [0, 16 * k], [1, 0], { ...clamp, easing: Easing.out(Easing.quad) }); s *= 1 + 0.10 * p; }
  if (leave === 'whipL') { x -= q * width; bx += q * 90; } if (leave === 'whipR') { x += q * width; bx += q * 90; } if (leave === 'whipU') { y -= q * height; by += q * 70; }
  if (leave === 'dive') { s *= 1 + 1.6 * q; bx += q * 16; by += q * 16; } if (leave === 'fade') o *= interpolate(f, [n - 30 * k, n], [1, 0], clamp);
  return (
    <AbsoluteFill style={{ opacity: o }}>
      <Smear x={bx} y={by}><AbsoluteFill style={{ transform: `translate(${x}px, ${y}px) scale(${s})` }}>{children}</AbsoluteFill></Smear>
      {white > 0.002 && <AbsoluteFill style={{ background: '#eaf3ff', opacity: white }} />}
    </AbsoluteFill>
  );
};

/** Screen footage seen through a camera. cam: [time, centre x, centre y (shares of the screen), zoom]; at: seconds into the clip. */
export const Screen: React.FC<{ src: string; at: number; rate?: number; cam?: readonly (readonly [number, number, number, number])[]; tilt?: readonly [number, number]; drift?: number; dim?: number; fit?: boolean }> = ({ src, at, rate = 1, cam = [[0, 0.5, 0.5, 1]], tilt, drift = 0, dim = 0, fit = true }) => {
  const f = useCurrentFrame(), { fps, width, height, durationInFrames } = useVideoConfig(), t = f / fps;
  const z = keys(t, cam.map((c) => [c[0], c[3]] as const)) * (1 + drift * (f / durationInFrames)); const h = 0.5 / z;
  const lim = (v: number) => (fit && z >= 1 ? Math.min(1 - h, Math.max(h, v)) : v), cx = lim(keys(t, cam.map((c) => [c[0], c[1]] as const))), cy = lim(keys(t, cam.map((c) => [c[0], c[2]] as const)));
  const tw = tilt ? interpolate(f, [0, durationInFrames], [1, 0.55], clamp) : 0;
  return (
    <AbsoluteFill style={{ perspective: 1700, background: INK }}>
      <AbsoluteFill style={{ transform: tilt ? `rotateY(${tilt[0] * tw}deg) rotateX(${tilt[1] * tw}deg)` : undefined, transformStyle: 'preserve-3d' }}>
        <div style={{ position: 'absolute', width, height, transformOrigin: '0 0', transform: `translate(${width / 2 - cx * width * z}px, ${height / 2 - cy * height * z}px) scale(${z})`, borderRadius: tilt ? 14 : 0, overflow: 'hidden', boxShadow: tilt ? '0 40px 160px rgba(40,110,255,.35)' : undefined }}>
          <OffthreadVideo muted src={staticFile(`v/${src}.mp4`)} startFrom={Math.round(at * fps)} playbackRate={rate} style={{ width, height, filter: src.startsWith('ad') ? 'brightness(1.55) contrast(1.04) saturate(1.12)' : undefined }} />
        </div>
      </AbsoluteFill>
      {dim > 0 && <AbsoluteFill style={{ background: `rgba(2,4,9,${dim})` }} />}
    </AbsoluteFill>
  );
};

/** A line of type that rises out of its own baseline, letter by letter. */
export const Rise: React.FC<{ text: string; at?: number; size: number; font?: string; weight?: number; color?: string; gap?: number; track?: number; style?: React.CSSProperties; accent?: Record<string, string> }> = ({ text, at = 0, size, font = TITLE, weight = 800, color = PAPER, gap = 1.1, track = 0, style, accent = {} }) => {
  const f = useCurrentFrame(), { fps } = useVideoConfig(), k = fps / 60; let i = 0;
  return (
    <div style={{ fontFamily: font, fontWeight: weight, fontSize: size, lineHeight: 0.95, color, letterSpacing: `${track}em`, whiteSpace: 'nowrap', ...style }}>
      {text.split(' ').map((w, wi) => (
        <span key={wi} style={{ display: 'inline-block', overflow: 'hidden', padding: '0.06em 0.02em 0.04em', marginRight: '0.24em', color: accent[w] ?? undefined }}>
          {[...w].map((ch, ci) => { const d = at * fps + i++ * gap * k; const p = interpolate(f, [d, d + 22 * k], [1, 0], { ...clamp, easing: out }); return <span key={ci} style={{ display: 'inline-block', transform: `translateY(${p * 108}%) rotate(${p * 7}deg)` }}>{ch}</span>; })}
        </span>
      ))}
    </div>
  );
};

export const Grain: React.FC<{ amount?: number }> = ({ amount = 0.07 }) => {
  const f = useCurrentFrame();
  return (
    <AbsoluteFill style={{ opacity: amount, mixBlendMode: 'overlay', pointerEvents: 'none' }}>
      <svg width="100%" height="100%"><filter id="grain"><feTurbulence type="fractalNoise" baseFrequency="0.9" numOctaves={2} seed={f % 97} /><feColorMatrix type="saturate" values="0" /></filter><rect width="100%" height="100%" filter="url(#grain)" /></svg>
    </AbsoluteFill>
  );
};
export const Vignette: React.FC<{ k?: number }> = ({ k = 0.55 }) => <AbsoluteFill style={{ background: `radial-gradient(ellipse at center, transparent 48%, rgba(0,0,0,${k}) 100%)`, pointerEvents: 'none' }} />;
/** The bars of a wide cinema frame; h: their share of the picture height, 0 = open. */
export const Bars: React.FC<{ h: number }> = ({ h }) => (<><div style={{ position: 'absolute', left: 0, right: 0, top: 0, height: `${h * 100}%`, background: '#000' }} /><div style={{ position: 'absolute', left: 0, right: 0, bottom: 0, height: `${h * 100}%`, background: '#000' }} /></>);
