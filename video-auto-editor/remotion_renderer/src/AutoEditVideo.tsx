import React from 'react';
import {
  AbsoluteFill,
  Audio,
  Img,
  OffthreadVideo,
  Sequence,
  interpolate,
  useCurrentFrame,
  useVideoConfig,
} from 'remotion';

export type TimelineItem = {
  sourcePath: string;
  timelineStart: number;
  timelineEnd: number;
  sourceStart?: number | null;
  sourceEnd?: number | null;
};

export type SubtitleItem = {
  start: number;
  end: number;
  text: string;
};

export type Manifest = {
  version: number;
  width: number;
  height: number;
  fps: number;
  duration: number;
  voiceoverPath: string;
  musicPath: string;
  outputPath: string;
  timeline: TimelineItem[];
  subtitles: SubtitleItem[];
  captionConfig?: {
    style?: string;
    positionRatio?: number | null;
    maxLines?: number | null;
    fontScale?: number;
    popScale?: number;
    enableKaraoke?: boolean;
  };
};

const IMAGE_EXTENSIONS = new Set(['.jpg', '.jpeg', '.png', '.webp']);

type CaptionPreset = {
  panelBg: string;
  text: string;
  border: string;
  textShadow: string;
};

const CAPTION_PRESETS: Record<string, CaptionPreset> = {
  bold_stroke: {
    panelBg: 'rgba(20,20,20,0.62)',
    text: '#ffffff',
    border: '1px solid rgba(255,196,0,0.48)',
    textShadow: '0 2px 8px rgba(0,0,0,0.55)',
  },
  yellow_active: {
    panelBg: 'rgba(14,17,24,0.58)',
    text: '#f8fbff',
    border: '1px solid rgba(100,197,255,0.56)',
    textShadow: '0 2px 8px rgba(0,0,0,0.50)',
  },
  gradient_fill: {
    panelBg: 'rgba(15,13,19,0.66)',
    text: '#ffffff',
    border: '1px solid rgba(255,116,255,0.50)',
    textShadow: '0 2px 8px rgba(0,0,0,0.58)',
  },
};

const styleAlias: Record<string, string> = {
  beast: 'bold_stroke',
  clean: 'yellow_active',
  kinetic: 'gradient_fill',
};

const resolveCaptionStyle = (raw: string | undefined): string => {
  const key = (raw || 'bold_stroke').trim().toLowerCase();
  const resolved = styleAlias[key] || key;
  return CAPTION_PRESETS[resolved] ? resolved : 'bold_stroke';
};

const clamp = (v: number, min: number, max: number): number => Math.min(max, Math.max(min, v));

const chunkText = (text: string, maxLines: number): string[] => {
  const words = text.split(/\s+/).filter(Boolean);
  if (words.length === 0) {
    return [''];
  }
  const lines = Math.max(1, maxLines);
  const wordsPerLine = Math.max(3, Math.ceil(words.length / lines));
  const out: string[] = [];
  for (let i = 0; i < words.length; i += wordsPerLine) {
    out.push(words.slice(i, i + wordsPerLine).join(' '));
  }
  return out.slice(0, lines);
};

const SubtitleCard: React.FC<{
  text: string;
  styleKey: string;
  positionRatio: number;
  maxLines: number;
  fontScale: number;
  popScale: number;
}> = ({text, styleKey, positionRatio, maxLines, fontScale, popScale}) => {
  const frame = useCurrentFrame();
  const preset = CAPTION_PRESETS[styleKey] || CAPTION_PRESETS.bold_stroke;
  const appear = interpolate(frame, [0, 6], [0.94, 1], {extrapolateRight: 'clamp'});
  const scale = appear * (1 + clamp(popScale - 1, -0.2, 0.35) * 0.22);
  const lines = chunkText(text, maxLines);

  return (
    <div
      style={{
        position: 'absolute',
        left: '50%',
        top: `${clamp(positionRatio, 0.4, 0.75) * 100}%`,
        transform: `translate(-50%, -50%) scale(${scale})`,
        transformOrigin: 'center center',
        maxWidth: '88%',
        background: preset.panelBg,
        color: preset.text,
        borderRadius: 14,
        border: preset.border,
        padding: '14px 20px',
        fontSize: Math.round(42 * clamp(fontScale, 0.7, 1.6)),
        lineHeight: 1.18,
        fontWeight: 800,
        textAlign: 'center',
        textShadow: preset.textShadow,
      }}
    >
      {lines.map((line, idx) => (
        <div key={`line-${idx}`}>{line}</div>
      ))}
    </div>
  );
};

const normalizeSrc = (raw: string): string => {
  if (!raw) {
    return raw;
  }
  if (raw.startsWith('http://') || raw.startsWith('https://') || raw.startsWith('file://')) {
    return raw;
  }
  const normalized = raw.replace(/\\/g, '/');
  if (/^[A-Za-z]:\//.test(normalized)) {
    return `file:///${normalized}`;
  }
  if (normalized.startsWith('/')) {
    return `file://${normalized}`;
  }
  return normalized;
};

const isImage = (path: string): boolean => {
  const p = path.toLowerCase();
  for (const ext of IMAGE_EXTENSIONS) {
    if (p.endsWith(ext)) {
      return true;
    }
  }
  return false;
};

export const AutoEditVideo: React.FC<Manifest> = ({timeline, subtitles, voiceoverPath, musicPath, captionConfig}: Manifest) => {
  const {fps} = useVideoConfig();
  const styleKey = resolveCaptionStyle(captionConfig?.style);
  const positionRatio = typeof captionConfig?.positionRatio === 'number' ? captionConfig.positionRatio : 0.54;
  const maxLines = typeof captionConfig?.maxLines === 'number' ? captionConfig.maxLines : 2;
  const fontScale = typeof captionConfig?.fontScale === 'number' ? captionConfig.fontScale : 1.0;
  const popScale = typeof captionConfig?.popScale === 'number' ? captionConfig.popScale : 1.0;

  return (
    <AbsoluteFill style={{backgroundColor: '#000'}}>
      {timeline.map((clip: TimelineItem, idx: number) => {
        const at = Math.max(0, Math.round(clip.timelineStart * fps));
        const durationInFrames = Math.max(1, Math.round((clip.timelineEnd - clip.timelineStart) * fps));
        const src = normalizeSrc(clip.sourcePath);
        const startFrom = Math.max(0, Math.round((clip.sourceStart || 0) * fps));
        const endAt =
          clip.sourceEnd != null && clip.sourceEnd > (clip.sourceStart || 0)
            ? Math.max(startFrom + 1, Math.round(clip.sourceEnd * fps))
            : undefined;

        return (
          <Sequence key={`clip-${idx}`} from={at} durationInFrames={durationInFrames}>
            {isImage(clip.sourcePath) ? (
              <Img src={src} style={{width: '100%', height: '100%', objectFit: 'cover'}} />
            ) : (
              <OffthreadVideo
                src={src}
                startFrom={startFrom}
                endAt={endAt}
                muted
                style={{width: '100%', height: '100%', objectFit: 'cover'}}
              />
            )}
          </Sequence>
        );
      })}

      {subtitles.map((sub: SubtitleItem, idx: number) => {
        const at = Math.max(0, Math.round(sub.start * fps));
        const durationInFrames = Math.max(1, Math.round((sub.end - sub.start) * fps));
        return (
          <Sequence key={`sub-${idx}`} from={at} durationInFrames={durationInFrames}>
            <AbsoluteFill>
              <SubtitleCard
                text={sub.text}
                styleKey={styleKey}
                positionRatio={positionRatio}
                maxLines={maxLines}
                fontScale={fontScale}
                popScale={popScale}
              />
            </AbsoluteFill>
          </Sequence>
        );
      })}

      {voiceoverPath ? <Audio src={normalizeSrc(voiceoverPath)} /> : null}
      {musicPath ? <Audio src={normalizeSrc(musicPath)} volume={0.08} /> : null}
    </AbsoluteFill>
  );
};
