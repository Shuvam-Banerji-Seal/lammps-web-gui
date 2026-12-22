import React from 'react';
import { AbsoluteFill, Easing, Freeze, Img, interpolate, OffthreadVideo, Sequence, staticFile, useCurrentFrame, useVideoConfig } from 'remotion';
import profile from './data/profile.json';
import tour from './data/tour.json';
import { AMBER, BODY, clamp, ICE, INK, io, keys, MONO, out, PAPER, Rise, TITLE } from './lib';

/* The tour: footage of the real app, cut to the narration by tour_edl.py (src/data/tour.json). */
interface Seg { src: string; at: number; rate: number; dur: number; start: number; cam: number[][]; hero: boolean; badge: number; freeze?: boolean; title?: boolean; end?: boolean; chart?: boolean }
interface Call { text: string; sub: string; start: number; dur: number; pos: string; kind: string }
export const TOUR_SECONDS = tour.length;
const GREEN = '#2f7a4d';

const Clip: React.FC<{ s: Seg }> = ({ s }) => {
  const f = useCurrentFrame(), { fps, width, height } = useVideoConfig(), t = f / fps, k = (i: number) => keys(t, s.cam.map((c) => [c[0], c[i]] as const), Easing.bezier(0.45, 0, 0.15, 1)), z = k(3), h = 0.5 / z, lim = (v: number) => Math.min(1 - h, Math.max(h, v)), cx = lim(k(1)), cy = lim(k(2));
  const v = <OffthreadVideo muted src={staticFile(`v/${s.src}.mp4`)} startFrom={Math.round(s.at * fps)} playbackRate={s.freeze ? 1 : s.rate} style={{ width, height, objectFit: 'cover' }} />;
  return <AbsoluteFill style={{ background: INK, overflow: 'hidden' }}><div style={{ position: 'absolute', width, height, transformOrigin: '0 0', transform: `translate(${width / 2 - cx * width * z}px, ${height / 2 - cy * height * z}px) scale(${z})` }}>{s.freeze ? <Freeze frame={0}>{v}</Freeze> : v}</div></AbsoluteFill>;
};

/** Segments of one take run on; a new take comes in with a short dissolve and a breath of zoom. */
const Segment: React.FC<{ s: Seg; joined: boolean }> = ({ s, joined }) => {
  const f = useCurrentFrame(), { fps } = useVideoConfig(), n = 0.36 * fps, p = joined ? 1 : interpolate(f, [0, n], [0, 1], { ...clamp, easing: out });
  return (
    <AbsoluteFill style={{ opacity: joined ? 1 : interpolate(f, [0, n * 0.6], [0, 1], clamp), transform: `scale(${1.05 - 0.05 * p})` }}>
      <Clip s={s} />
      {s.badge > 0 && <div style={{ position: 'absolute', right: 46, top: 42, padding: '10px 20px', borderRadius: 10, background: 'rgba(8,12,22,.84)', color: PAPER, fontFamily: MONO, fontSize: 25, opacity: interpolate(f, [6, 16, s.dur * fps - 12, s.dur * fps - 2], [0, 1, 1, 0], clamp) }}>▸▸ sped up {s.badge}×</div>}
      {s.title && <TitleCard />}{s.end && <EndCard dur={s.dur} />}{s.chart && <Profile at={2.0} dur={s.dur} />}
    </AbsoluteFill>
  );
};

const TitleCard: React.FC = () => (
  <AbsoluteFill style={{ background: 'rgba(2,4,9,.55)', alignItems: 'center', justifyContent: 'center' }}><Rise text="LAMMPS WEB GUI" at={0.25} size={230} weight={900} /><div style={{ marginTop: 14 }}><Rise text="THE COMPLETE TOUR" at={0.9} size={92} weight={600} color={ICE} track={0.07} /></div></AbsoluteFill>
);

const EndCard: React.FC<{ dur: number }> = ({ dur }) => {
  const f = useCurrentFrame(), { fps } = useVideoConfig(), t = f / fps, o = (a: number, d = 0.8) => interpolate(t, [a, a + d], [0, 1], { ...clamp, easing: out }), late = dur - 6.0;
  return (
    <AbsoluteFill style={{ background: 'linear-gradient(to right, rgba(2,4,9,.88), rgba(2,4,9,.45) 65%, rgba(2,4,9,.25))' }}>
      <div style={{ position: 'absolute', left: 130, top: 250 }}><Rise text="LAMMPS WEB GUI" at={0.4} size={200} weight={900} />
        <div style={{ marginTop: 34, fontFamily: BODY, fontSize: 40, lineHeight: 1.6, color: PAPER }}><div style={{ opacity: o(3.0) }}>Free for teaching and non-commercial research</div><div style={{ opacity: o(5.6) }}>Source: github.com/Shuvam-Banerji-Seal/lammps-web-gui</div></div>
        <div style={{ marginTop: 40, display: 'flex' }}><Rise text="OPEN A TAB." at={late} size={100} weight={700} color={ICE} /><span style={{ width: 26 }} /><Rise text="SQUEEZE SOMETHING." at={late + 1.3} size={100} weight={700} color={AMBER} /></div>
        <div style={{ marginTop: 38, fontFamily: MONO, fontSize: 31, color: PAPER, opacity: o(late + 2) }}>shuvam-banerji-seal.github.io/lammps-web-gui</div></div>
      <div style={{ position: 'absolute', right: 130, bottom: 200, padding: 22, borderRadius: 18, background: '#fff', opacity: o(late + 2), lineHeight: 0 }}><Img src={staticFile('img/qr.svg')} style={{ width: 200 }} /></div>
      <div style={{ position: 'absolute', left: 130, bottom: 70, fontFamily: BODY, fontSize: 22, lineHeight: 1.5, color: 'rgba(230,238,255,.7)', opacity: o(1.5) }}>By Shuvam Banerji Seal. An independent project, not affiliated with the LAMMPS developers or Sandia National Laboratories.<br />The water between graphene was simulated in the browser. Voice and music are computer-generated.</div>
      <AbsoluteFill style={{ background: '#000', opacity: interpolate(t, [dur - 0.8, dur - 0.05], [0, 1], clamp) }} />
    </AbsoluteFill>
  );
};

/** profile.dat, drawn: density against the position between the sheets. */
const Profile: React.FC<{ at: number; dur: number }> = ({ at, dur }) => {
  const f = useCurrentFrame(), { fps } = useVideoConfig(), t = f / fps - at, o = interpolate(t, [0, 0.5, dur - at - 0.4, dur - at], [0, 1, 1, 0], clamp), p = interpolate(t, [0.4, 2.6], [0, 1], { ...clamp, easing: io }); if (t < 0) return null;
  const W = 980, H = 560, pts = (profile as [number, number][]).filter(([z]) => z > -0.6 && z < 13.4), X = (z: number) => 90 + ((z + 0.6) / 14) * (W - 130), Y = (r: number) => H - 80 - (r / 3.2) * (H - 150), n = Math.max(2, Math.floor(p * pts.length)), d = pts.slice(0, n).map(([z, r], i) => `${i ? 'L' : 'M'}${X(z).toFixed(1)},${Y(r).toFixed(1)}`).join('');
  return (
    <div style={{ position: 'absolute', left: 90, top: 250, width: W, height: H, borderRadius: 18, background: '#fffdf8', boxShadow: '0 30px 90px rgba(30,30,10,.35)', opacity: o, transform: `translateY(${(1 - Math.min(1, o)) * 26}px)`, fontFamily: BODY, color: '#26332a' }}>
      <div style={{ position: 'absolute', left: 36, top: 26, fontSize: 29, fontWeight: 650 }}>profile.dat <span style={{ fontWeight: 400, color: '#6d776f' }}>density of the water between the sheets</span></div>
      <svg width={W} height={H}>
        {[0, 1, 2, 3].map((v) => <g key={v}><line x1={X(-0.6)} x2={X(13.4)} y1={Y(v)} y2={Y(v)} stroke={v === 1 ? '#b0793a' : '#e4e0d3'} strokeWidth={v === 1 ? 2.5 : 1.5} strokeDasharray={v === 1 ? '7 8' : undefined} /><text x={X(-0.6) - 16} y={Y(v) + 8} fontSize={22} textAnchor="end" fill="#6d776f">{v}</text></g>)}
        {[0, 12.9].map((z) => <line key={z} x1={X(z)} x2={X(z)} y1={Y(3.15)} y2={Y(0)} stroke="#3b3f45" strokeWidth={9} strokeLinecap="round" />)}
        <path d={`${d}L${X(pts[n - 1][0])},${Y(0)}L${X(pts[0][0])},${Y(0)}Z`} fill={GREEN} opacity={0.16} /><path d={d} fill="none" stroke={GREEN} strokeWidth={5.5} strokeLinejoin="round" />
        <text x={X(6.45)} y={Y(1) + 32} fontSize={21} textAnchor="middle" fill="#96622a">{p >= 1 ? 'ordinary water: 1 g/cm³' : ''}</text><text x={X(0) + 14} y={Y(0) + 40} fontSize={22} fill="#6d776f">floor</text><text x={X(12.9) - 14} y={Y(0) + 40} fontSize={22} textAnchor="end" fill="#6d776f">lid</text>
      </svg>
    </div>
  );
};

const Chapter: React.FC<{ n: number; title: string; sub: string }> = ({ n, title, sub }) => {
  const f = useCurrentFrame(), { fps } = useVideoConfig(), t = f / fps, a = interpolate(t, [0, 0.55], [0, 1], { ...clamp, easing: out }), b = interpolate(t, [3.3, 3.8], [0, 1], { ...clamp, easing: Easing.bezier(0.7, 0, 0.84, 0) });
  return (
    <div style={{ position: 'absolute', left: 0, bottom: 84, display: 'flex', alignItems: 'stretch', transform: `translateX(${(-1 + a - b) * 105}%)` }}>
      <div style={{ background: ICE, color: INK, fontFamily: TITLE, fontWeight: 900, fontSize: 104, lineHeight: 1, padding: '24px 30px 18px 60px' }}>{n}</div>
      <div style={{ background: 'rgba(5,9,18,.94)', padding: '20px 56px 20px 36px' }}><div style={{ fontFamily: TITLE, fontWeight: 800, fontSize: 66, lineHeight: 1, color: PAPER, textTransform: 'uppercase', letterSpacing: '0.01em' }}>{title}</div><div style={{ fontFamily: BODY, fontSize: 29, color: 'rgba(226,235,255,.82)', marginTop: 10 }}>{sub}</div></div>
    </div>
  );
};

const Callout: React.FC<{ c: Call }> = ({ c }) => {
  const f = useCurrentFrame(), { fps } = useVideoConfig(), t = f / fps, o = interpolate(t, [0, 0.35, c.dur - 0.3, c.dur], [0, 1, 1, 0], { ...clamp, easing: out }), where: React.CSSProperties = c.pos === 'bottom' ? { left: 0, right: 0, bottom: 96, display: 'flex', justifyContent: 'center' } : { right: 80, top: 440 };
  return (
    <div style={{ position: 'absolute', ...where, opacity: o, transform: `translateY(${(1 - o) * 22}px)` }}>
      {c.kind === 'keys' ? <div style={{ display: 'flex', gap: 18, alignItems: 'center', fontFamily: BODY, fontSize: 40, color: PAPER, fontWeight: 600 }}>{c.text.split(' + ').map((k, i) => <React.Fragment key={k}>{i > 0 && <span style={{ color: '#22314f' }}>+</span>}<span style={{ padding: '18px 34px', borderRadius: 14, background: '#111a2e', borderBottom: '7px solid #060a14', transform: `translateY(${t > 0.45 && t < 0.75 ? 5 : 0}px)` }}>{k}</span></React.Fragment>)}</div>
        : <div style={{ background: 'rgba(5,9,18,.93)', borderLeft: `9px solid ${AMBER}`, borderRadius: 8, padding: '22px 40px 22px 32px' }}><div style={{ fontFamily: TITLE, fontWeight: 800, fontSize: 68, lineHeight: 1, color: PAPER }}>{c.text}</div>{c.sub && <div style={{ fontFamily: BODY, fontSize: 29, marginTop: 10, color: 'rgba(226,235,255,.85)' }}>{c.sub}</div>}</div>}
    </div>
  );
};

export const Tour: React.FC = () => {
  const { fps } = useVideoConfig(), F = (x: number) => Math.round(x * fps), segs = tour.segs as Seg[], f = useCurrentFrame();
  return (
    <AbsoluteFill style={{ background: '#000' }}>
      {segs.map((s, i) => { const p = segs[i - 1], joined = !!p && p.src === s.src && Math.abs(p.at + p.rate * p.dur - s.at) < 0.4, over = !segs[i + 1] || joined ? 0 : 0, a = F(s.start), n = F(s.start + s.dur) - a + over; return <Sequence key={i} from={a} durationInFrames={n + (segs[i + 1] ? Math.round(0.4 * fps) : 0)} premountFor={fps} name={`${s.src} ${s.at.toFixed(1)}`} style={{ zIndex: i }}><Segment s={s} joined={joined} /></Sequence>; })}
      <AbsoluteFill style={{ zIndex: 1000 }}>
        {(tour.calls as Call[]).map((c, i) => <Sequence key={i} from={F(c.start)} durationInFrames={F(c.dur)} layout="none"><Callout c={c} /></Sequence>)}
        {tour.chapters.slice(1, -1).map((c, i) => <Sequence key={c.title} from={F(c.start + 0.5)} durationInFrames={F(3.9)} layout="none"><Chapter n={i + 1} title={c.title} sub={c.sub} /></Sequence>)}
        <div style={{ position: 'absolute', left: 0, bottom: 0, height: 5, width: `${(f / (TOUR_SECONDS * fps)) * 100}%`, background: ICE, opacity: 0.85 }} />
      </AbsoluteFill>

    </AbsoluteFill>
  );
};
