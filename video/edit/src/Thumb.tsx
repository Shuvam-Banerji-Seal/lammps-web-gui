import React from 'react';
import { AbsoluteFill, Img, staticFile } from 'remotion';
import { AMBER, BODY, ICE, PAPER, TITLE } from './lib';

/** The pictures that stand for the films on the README, the page's metadata and YouTube. */
export const Thumb: React.FC<{ big: string; second: string; small: string; accent: string }> = ({ big, second, small, accent }) => (
  <AbsoluteFill style={{ background: '#000', fontFamily: TITLE, color: PAPER }}>
    <Img src={staticFile('img/layers.jpg')} style={{ position: 'absolute', width: '108%', left: '-4%', top: '-21%', filter: 'brightness(1.08) contrast(1.08) saturate(1.1)' }} />
    <AbsoluteFill style={{ background: 'linear-gradient(to top, rgba(2,4,9,.96) 0%, rgba(2,4,9,.82) 34%, rgba(2,4,9,.1) 66%, transparent)' }} />
    <div style={{ position: 'absolute', left: 58, bottom: 46 }}>
      <div style={{ fontWeight: 900, fontSize: 168, lineHeight: 0.9, whiteSpace: 'nowrap' }}>{big}</div>
      <div style={{ fontWeight: 700, fontSize: 84, lineHeight: 1.06, color: accent, whiteSpace: 'nowrap' }}>{second}</div>
      <div style={{ fontFamily: BODY, fontWeight: 500, fontSize: 32, marginTop: 10, color: 'rgba(240,246,255,.9)' }}>{small}</div>
    </div>
  </AbsoluteFill>
);
export const THUMBS = { ThumbAd: { big: 'SQUEEZE WATER.', second: 'SEE WHAT IT DOES.', small: 'LAMMPS Web GUI: molecular dynamics in a browser tab', accent: AMBER }, ThumbTour: { big: 'LAMMPS WEB GUI', second: 'THE COMPLETE TOUR', small: 'Build a real experiment: water between two sheets of graphene', accent: ICE } } as const;
