import React from 'react';
import {Composition, getInputProps} from 'remotion';
import {AutoEditVideo, Manifest} from './AutoEditVideo';

const FALLBACK: Manifest = {
  version: 1,
  width: 1080,
  height: 1920,
  fps: 24,
  duration: 3,
  voiceoverPath: '',
  musicPath: '',
  outputPath: '',
  timeline: [],
  subtitles: [],
  captionConfig: {
    style: 'bold_stroke',
    positionRatio: 0.54,
    maxLines: 2,
    fontScale: 1,
    popScale: 1,
    enableKaraoke: true,
  },
};

export const Root: React.FC = () => {
  const input = getInputProps() as Partial<Manifest>;
  const manifest: Manifest = {
    ...FALLBACK,
    ...input,
    timeline: Array.isArray(input.timeline) ? input.timeline : [],
    subtitles: Array.isArray(input.subtitles) ? input.subtitles : [],
  };

  const durationInFrames = Math.max(1, Math.ceil((manifest.duration || 3) * manifest.fps));

  return (
    <Composition
      id="AutoEditVideo"
      component={AutoEditVideo}
      width={manifest.width}
      height={manifest.height}
      fps={manifest.fps}
      durationInFrames={durationInFrames}
      defaultProps={manifest}
    />
  );
};
