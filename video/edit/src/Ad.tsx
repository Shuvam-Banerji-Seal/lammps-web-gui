import React from 'react';
import { AbsoluteFill, Easing, Img, interpolate, OffthreadVideo, Sequence, staticFile, useCurrentFrame, useVideoConfig } from 'remotion';
import profile from './data/profile.json';
import { AMBER, Bars, BODY, clamp, ICE, INK, io, keys, MONO, out, PAPER, Rise, Screen, Shot, Vignette } from './lib';

/*
 * The advert: one experiment told as a thriller. A question (what does squeezed water do?), the tool that can answer it,
 * and the answer. The water and the graphene were computed by the web app;
 * every screen is the real app, filmed (the crack, gold and micelles are files of its example gallery, made with LAMMPS).
 * Cuts from 20.6 to 60.6 s sit on the half-second grid of the 120 BPM track.
 */
export const AD_SECONDS = 85.6;
const Hero: React.FC<{ src: string; at?: number }> = ({ src, at = 0 }) => { const { fps } = useVideoConfig(); return <OffthreadVideo muted src={staticFile(`v/${src}.mp4`)} startFrom={Math.round(at * fps)} style={{ width: '100%', height: '100%', objectFit: 'cover' }} />; };
const Sub: React.FC<{ from: number; to: number; children: React.ReactNode }> = ({ from, to, children }) => { const { fps } = useVideoConfig(); return <Sequence from={Math.round(from * fps)} durationInFrames={Math.round((to - from) * fps)} layout="none">{children}</Sequence>; };

/** Big words over footage. */
const Word: React.FC<{ text: string; at: number; to?: number; size?: number; x?: number; y?: number; right?: boolean; accent?: Record<string, string> }> = ({ text, at, to, size = 250, x = 90, y = 740, right, accent }) => {
  const f = useCurrentFrame(), { fps } = useVideoConfig(), q = to ? interpolate(f, [to * fps - 8, to * fps], [0, 1], { ...clamp, easing: io }) : 0;
  if (f < at * fps || q >= 1) return null;
  return <div style={{ position: 'absolute', [right ? 'right' : 'left']: x, top: y, transform: `translateY(${-q * 60}px)`, opacity: 1 - q, filter: 'drop-shadow(0 8px 40px rgba(0,0,0,.75))' }}><Rise text={text} at={at} size={size} accent={accent} /></div>;
};
const Scrim: React.FC<{ side?: 'left' | 'bottom' | 'right' }> = ({ side = 'bottom' }) => <AbsoluteFill style={{ background: `linear-gradient(to ${{ left: 'right', bottom: 'top', right: 'left' }[side]}, rgba(2,4,9,.86) 0%, rgba(2,4,9,.52) 24%, transparent 46%)` }} />;

const AddressBar: React.FC = () => {
  const f = useCurrentFrame(), { fps } = useVideoConfig(), t = f / fps, url = 'shuvam-banerji-seal.github.io/lammps-web-gui';
  const n = Math.floor(interpolate(t, [0.55, 2.35], [0, url.length], clamp)), press = interpolate(t, [2.72, 2.80, 3.0], [0, 1, 0], clamp), o = interpolate(t, [0, 0.4], [0, 1], clamp);
  return (
    <AbsoluteFill style={{ background: '#000', alignItems: 'center', justifyContent: 'center', opacity: o }}>
      <AbsoluteFill style={{ background: `radial-gradient(ellipse 900px 300px at 50% 50%, rgba(60,130,255,${0.10 + 0.05 * Math.sin(t * 3)}), transparent)` }} />
      <div style={{ width: 1180, height: 92, borderRadius: 46, border: '2px solid rgba(160,200,255,.45)', background: 'rgba(16,24,42,.9)', display: 'flex', alignItems: 'center', padding: '0 44px', fontFamily: BODY, fontSize: 38, color: PAPER, boxShadow: `0 0 ${60 + 160 * press}px rgba(90,160,255,${0.25 + 0.6 * press})`, transform: `scale(${1 + 0.03 * t - 0.025 * press})` }}>
        <span style={{ width: 13, height: 13, borderRadius: 7, background: ICE, marginRight: 26 }} />{url.slice(0, n)}<span style={{ width: 3, height: 44, marginLeft: 3, background: PAPER, opacity: Math.floor(t * 2.4) % 2 && n >= url.length ? 0.1 : 1 }} />
      </div>
    </AbsoluteFill>
  );
};

const Title: React.FC = () => {
  const f = useCurrentFrame(), { fps } = useVideoConfig(), t = f / fps, s = 1 + 0.05 * t;
  return (
    <AbsoluteFill style={{ background: INK }}>
      <AbsoluteFill style={{ transform: `scale(${1.12 + 0.05 * t})`, filter: 'blur(7px) brightness(.55)' }}><Hero src="answer" at={8} /></AbsoluteFill>
      <AbsoluteFill style={{ alignItems: 'center', justifyContent: 'center', transform: `scale(${s})` }}>
        <Rise text="LAMMPS" at={0.02} size={470} weight={900} gap={1.5} track={0.005} /><div style={{ marginTop: 6 }}><Rise text="IN A BROWSER TAB" at={0.98} size={148} weight={600} color={ICE} gap={0.8} track={0.06} /></div>
      </AbsoluteFill>
    </AbsoluteFill>
  );
};

/** The measured density across the gap, drawn beside the layers it belongs to (z up, density to the right). */
const Density: React.FC<{ at: number }> = ({ at }) => {
  const f = useCurrentFrame(), { fps } = useVideoConfig(), t = f / fps - at, p = interpolate(t, [0, 1.7], [0, 1], { ...clamp, easing: io }), o = interpolate(t, [0, 0.4], [0, 1], clamp);
  if (t < 0) return null;
  const mid = 6.45, Y = (z: number) => 540 - (z - mid) * 63, X = (r: number) => 1385 + r * 118; const pts = (profile as [number, number][]).filter(([z]) => z > 0.2 && z < 12.7), n = Math.max(2, Math.floor(p * pts.length));
  const d = pts.slice(0, n).map(([z, r], i) => `${i ? 'L' : 'M'}${X(r).toFixed(1)},${Y(z).toFixed(1)}`).join(''), last = pts[n - 1];
  return (
    <AbsoluteFill style={{ opacity: o }}>
      <AbsoluteFill style={{ background: 'linear-gradient(to left, rgba(2,4,9,.93) 0%, rgba(2,4,9,.8) 26%, transparent 46%)' }} />
      <svg width={1920} height={1080} style={{ position: 'absolute' }}>
        <defs><linearGradient id="dg" x1="0" x2="0" y1="0" y2="1"><stop offset="0" stopColor="#4aa3ff" /><stop offset=".36" stopColor="#4aa3ff" /><stop offset=".45" stopColor={AMBER} /><stop offset=".55" stopColor={AMBER} /><stop offset=".64" stopColor="#4aa3ff" /><stop offset="1" stopColor="#4aa3ff" /></linearGradient></defs>
        <line x1={X(0)} x2={X(0)} y1={Y(12.9)} y2={Y(0)} stroke="rgba(255,255,255,.35)" strokeWidth={2} /><line x1={X(1)} x2={X(1)} y1={Y(12.9)} y2={Y(0)} stroke="rgba(255,255,255,.28)" strokeWidth={2} strokeDasharray="4 9" />
        <path d={`${d}L${X(0)},${Y(last[0])}L${X(0)},${Y(pts[0][0])}Z`} fill="url(#dg)" opacity={0.2} /><path d={d} fill="none" stroke="url(#dg)" strokeWidth={6} strokeLinejoin="round" /><circle cx={X(last[1])} cy={Y(last[0])} r={9} fill="#fff" opacity={p < 1 ? 1 : 0} />
      </svg>
      <div style={{ position: 'absolute', left: X(0) - 2, top: Y(12.9) - 54, fontFamily: MONO, fontSize: 24, color: 'rgba(244,247,255,.8)' }}>density of the water</div>
      <div style={{ position: 'absolute', left: X(1) - 40, top: Y(0) + 14, fontFamily: MONO, fontSize: 21, color: 'rgba(244,247,255,.62)', whiteSpace: 'nowrap' }}>ordinary water</div>
    </AbsoluteFill>
  );
};

const End: React.FC = () => {
  const f = useCurrentFrame(), { fps } = useVideoConfig(), t = f / fps, o = (a: number, d = 0.7) => interpolate(t, [a, a + d], [0, 1], { ...clamp, easing: out });
  return (
    <AbsoluteFill style={{ background: '#000' }}>
      <AbsoluteFill style={{ filter: 'brightness(.62)' }}><Hero src="sheet" /></AbsoluteFill><AbsoluteFill style={{ background: 'linear-gradient(to right, rgba(2,4,9,.86), rgba(2,4,9,.35) 60%, rgba(2,4,9,.1))' }} />
      <div style={{ position: 'absolute', left: 130, top: 270 }}>
        <Rise text="LAMMPS WEB GUI" at={0.85} size={210} weight={900} />
        <div style={{ display: 'flex', gap: 56, marginTop: 26, fontFamily: BODY, fontSize: 54, fontWeight: 450, color: PAPER }}><span style={{ opacity: o(3.3) }}>Nothing to install.</span><span style={{ opacity: o(4.95) }}>Nothing uploaded.</span></div>
        <div style={{ marginTop: 62, display: 'flex' }}><Rise text="OPEN A TAB." at={7.0} size={104} weight={700} color={ICE} /><span style={{ width: 26 }} /><Rise text="SQUEEZE SOMETHING." at={8.5} size={104} weight={700} color={AMBER} /></div>
        <div style={{ marginTop: 50, fontFamily: MONO, fontSize: 31, color: PAPER, opacity: o(9.3) }}>shuvam-banerji-seal.github.io/lammps-web-gui</div>
      </div>
      <div style={{ position: 'absolute', right: 130, bottom: 200, padding: 22, borderRadius: 18, background: '#fff', opacity: o(9.3), lineHeight: 0 }}><Img src={staticFile('img/qr.svg')} style={{ width: 200 }} /></div>
      <div style={{ position: 'absolute', left: 130, bottom: 74, fontFamily: BODY, fontSize: 24, lineHeight: 1.5, color: 'rgba(236,243,255,.86)', opacity: o(9.6) }}>By Shuvam Banerji Seal. Free for education and non-commercial research, source on GitHub.<br />An independent project, not affiliated with the LAMMPS developers or Sandia National Laboratories. Voice and music are computer-generated.</div>
      <AbsoluteFill style={{ background: '#000', opacity: interpolate(t, [12.2, 13], [0, 1], clamp) }} />
    </AbsoluteFill>
  );
};

const FLASHES: { src: string; at: number; rate: number; cam: readonly (readonly [number, number, number, number])[] }[] = [
  { src: 'ad2_micelle', at: 3.2, rate: 2, cam: [[0, 0.6, 0.5, 1.5], [0.5, 0.6, 0.5, 1.65]] }, { src: 'nb3b', at: 5.2, rate: 1.4, cam: [[0, 0.79, 0.72, 2.2], [0.5, 0.8, 0.74, 2.35]] },
  { src: 'ad2_dna', at: 0.9, rate: 2.4, cam: [[0, 0.62, 0.5, 1.45], [0.5, 0.62, 0.48, 1.6]] }, { src: 'nb6', at: 2.4, rate: 1.5, cam: [[0, 0.79, 0.6, 1.9], [0.5, 0.78, 0.64, 2.0]] },
  { src: 'tour_measure', at: 8.4, rate: 1.5, cam: [[0, 0.62, 0.44, 1.7], [0.5, 0.62, 0.43, 1.85]] }, { src: 'tour_viewer', at: 15.5, rate: 1.5, cam: [[0, 0.14, 0.6, 2.1], [0.5, 0.14, 0.66, 2.1]] },
  { src: 'agents', at: 4.6, rate: 1.2, cam: [[0, 0.5, 0.36, 1.7], [0.5, 0.48, 0.36, 1.85]] }, { src: 'nb5', at: 22, rate: 1.5, cam: [[0, 0.8, 0.8, 2.2], [0.5, 0.8, 0.82, 2.4]] },
];

export const Ad: React.FC = () => {
  const f = useCurrentFrame(), { fps } = useVideoConfig(), t = f / fps, D = 20.6;
  return (
    <AbsoluteFill style={{ background: '#000' }}>
      {/* the question */}
      <Shot from={0.4} to={4.62} enter="fade" name="drop"><Hero src="drop" /></Shot>
      <Shot from={4.62} to={11.0} enter="cut" name="trap"><Hero src="trap" at={0.3} /></Shot>
      <Shot from={11.0} to={17.4} enter="cut" name="squeeze"><Hero src="squeeze" at={0.3} /></Shot>
      <Shot from={17.55} to={D} name="address"><AddressBar /></Shot>
      {/* the drop */}
      <Shot from={D} to={22.6} enter="flash" leave="dive" name="title"><Title /></Shot>
      <Shot from={22.6} to={23.6} enter="dive" leave="whipU" name="page"><Screen src="opening" at={7.2} rate={1.5} cam={[[0, 0.5, 0.5, 0.86], [1, 0.5, 0.5, 1.0]]} tilt={[-16, 9]} /></Shot>
      <Shot from={23.6} to={25.6} enter="whipU" leave="whipL" name="write"><Screen src="ad_nb" at={1.6} rate={2.4} cam={[[0, 0.2, 0.50, 2.5], [2, 0.23, 0.66, 2.15]]} tilt={[9, -5]} /><Scrim /><Word text="WRITE IT." at={0.1} /></Shot>
      <Shot from={25.6} to={27.6} enter="whipL" leave="dive" name="run"><Screen src="ad_nb" at={8.2} rate={1} cam={[[0, 0.16, 0.42, 1.9], [0.8, 0.07, 0.38, 3.4], [1.3, 0.12, 0.40, 2.6], [2, 0.18, 0.42, 2.4]]} /><Scrim /><Word text="RUN IT." at={0.1} /></Shot>
      <Shot from={27.6} to={30.6} enter="dive" leave="whipL" name="watch"><Screen src="ad_nb" at={24} rate={9} cam={[[0, 0.48, 0.42, 1.55], [3, 0.48, 0.44, 1.95]]} /><Scrim /><Word text="WATCH IT MOVE." at={0.1} /></Shot>
      <Shot from={30.6} to={33.6} enter="whipL" leave="punch" name="machine"><Screen src="ad_nb" at={11.6} rate={1} cam={[[0, 0.79, 0.74, 1.9], [3, 0.78, 0.76, 2.35]]} tilt={[-10, 4]} /><Scrim /><Word text="YOUR MACHINE." at={0.15} size={215} /></Shot>
      <Shot from={33.6} to={35.1} enter="punch" name="cpu"><Screen src="ad_nb" at={12.4} rate={1} cam={[[0, 0.60, 0.082, 3.6], [1.5, 0.605, 0.082, 4.2]]} dim={0.1} /><Scrim /><Word text="YOUR PROCESSOR." at={0.02} size={215} /></Shot>
      <Shot from={35.1} to={36.6} enter="punch" leave="whipR" name="gpu"><Screen src="ad_nb" at={13.4} rate={1} cam={[[0, 0.72, 0.82, 3.2], [1.5, 0.735, 0.82, 3.7]]} dim={0.1} /><Scrim /><Word text="YOUR GPU." at={0.02} size={215} accent={{ 'GPU.': ICE }} /></Shot>
      <Shot from={36.6} to={39.6} enter="whipR" leave="whipU" name="flow"><Screen src="ad_builder" at={0.4} rate={1.4} cam={[[0, 0.45, 0.55, 1.15], [3, 0.42, 0.55, 1.6]]} tilt={[14, 6]} /><Scrim /><Word text="DRAW IT." at={0.15} to={2.95} /></Shot>
      <Shot from={39.6} to={40.6} enter="whipU" name="fork"><Screen src="ad_builder" at={8.9} rate={1} cam={[[0, 0.40, 0.46, 2.1], [1, 0.38, 0.5, 2.3]]} /><Scrim /><Word text="BRANCH IT." at={0.05} accent={{ 'BRANCH': AMBER }} /></Shot>
      <Shot from={40.6} to={43.1} enter="punch" leave="dive" name="check"><Screen src="ad_builder" at={13.4} rate={1} cam={[[0, 0.42, 0.26, 1.7], [2.5, 0.36, 0.24, 2.5]]} /><Scrim /><Word text="CHECK IT." at={0.1} /></Shot>
      <Shot from={43.1} to={44.6} enter="dive" leave="whipL" name="crack"><Screen src="ad2_crack" at={2.35} rate={1.9} cam={[[0, 0.62, 0.52, 1.35], [1.5, 0.60, 0.5, 1.75]]} /><Scrim /><Word text="CRACK A CRYSTAL." at={0.08} size={190} y={800} /></Shot>
      <Shot from={44.6} to={46.1} enter="whipL" leave="whipL" name="gold"><Screen src="ad2_nanoparticle" at={0.5} rate={2} cam={[[0, 0.62, 0.5, 1.4], [1.5, 0.62, 0.5, 1.8]]} /><Scrim /><Word text="MELT GOLD." at={0.08} size={190} y={800} accent={{ 'GOLD.': '#ffc94d' }} /></Shot>
      <Shot from={46.1} to={48.6} enter="whipL" leave="fade" name="protein"><Screen src="ad2_rhodopsin" at={0.4} rate={1.6} cam={[[0, 0.62, 0.5, 1.3], [2.5, 0.62, 0.48, 1.9]]} /><Scrim /><Word text="WALK AROUND A PROTEIN." at={0.12} size={190} y={800} /></Shot>
      <Shot from={48.6} to={50.6} enter="punch" leave="whipR" name="outgrow"><Screen src="ad_nb" at={40} rate={3} cam={[[0, 0.48, 0.44, 1.9], [2, 0.5, 0.5, 0.62]]} tilt={[12, 5]} /></Shot>
      <Shot from={50.6} to={53.1} enter="whipR" leave="whipR" name="build"><Screen src="ad2_compiler" at={0.4} rate={2} cam={[[0, 0.5, 0.5, 1.2], [2.5, 0.56, 0.5, 1.75]]} tilt={[-12, 6]} /><Scrim /><Word text="BUILD YOUR OWN." at={0.3} size={190} y={800} /></Shot>
      <Shot from={53.1} to={55.1} enter="whipR" name="tests"><Screen src="ad2_tests" at={5} rate={3.2} cam={[[0, 0.18, 0.5, 1.8], [2, 0.18, 0.55, 2.2]]} /><Scrim /><Word text="COMPARE THEM." at={0.2} size={190} y={800} /></Shot>
      <Shot from={55.1} to={56.6} enter="punch" name="ticks"><Screen src="ad2_tests" at={9.4} rate={1.6} cam={[[0, 0.13, 0.27, 3.4], [1.5, 0.13, 0.30, 4.0]]} /><Scrim /><Word text="NUMBER BY NUMBER." at={0.05} size={190} y={800} accent={{ NUMBER: '#4fd6a8' }} /></Shot>
      {FLASHES.map((s, i) => <Shot key={i} from={56.6 + 0.5 * i} to={57.1 + 0.5 * i} enter="punch" name={`beat ${s.src}`}><Screen src={s.src} at={s.at} rate={s.rate} cam={s.cam} /></Shot>)}
      {/* the answer */}
      <Shot from={61.17} to={73.0} enter="fade" leave="fade" name="answer"><Hero src="answer" /><Density at={7.4} /></Shot>
      <Shot from={72.6} to={AD_SECONDS} enter="fade" name="end"><End /></Shot>
      <Vignette k={0.34} />
      <Sub from={0} to={17.4}><Bars h={0.115} /></Sub>
      <Sub from={D} to={23.2}><Bars h={interpolate(t, [D, D + 0.9], [0.115, 0], { ...clamp, easing: Easing.bezier(0.16, 1, 0.3, 1) })} /></Sub>
      <Sub from={60.6} to={76}><Bars h={keys(t, [[60.6, 0.115], [72.4, 0.115], [73.6, 0]])} /></Sub>

    </AbsoluteFill>
  );
};
