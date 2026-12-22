import React from 'react';
import { Composition, Still } from 'remotion';
import { Ad, AD_SECONDS } from './Ad';
import { Thumb, THUMBS } from './Thumb';
import { Tour, TOUR_SECONDS } from './Tour';

export const RemotionRoot: React.FC = () => (
  <>
    <Composition id="Ad" component={Ad} fps={60} width={1920} height={1080} durationInFrames={Math.round(AD_SECONDS * 60)} />
    <Composition id="Tour" component={Tour} fps={30} width={1920} height={1080} durationInFrames={Math.round(TOUR_SECONDS * 30)} />
    <Still id="ThumbAd" component={Thumb} width={1280} height={720} defaultProps={THUMBS.ThumbAd} />
    <Still id="ThumbTour" component={Thumb} width={1280} height={720} defaultProps={THUMBS.ThumbTour} />
  </>
);
