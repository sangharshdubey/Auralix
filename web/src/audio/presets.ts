import type { AuralixScene, PresetName } from '../types/auralix';
import { sphericalToCartesian } from './coords';

export function applyPreset(scene: AuralixScene, preset: PresetName): AuralixScene {
  const byRole = (
    id: string,
    role: string,
    az: number,
    el: number,
    d: number,
    size: number,
    gain: number
  ) => ({ id, role, position: sphericalToCartesian(az, el, d), size, gain });

  const table: Record<PresetName, { name: string; room: AuralixScene['room']; targets: ReturnType<typeof byRole>[] }> = {
    Concert: {
      name: 'Concert Hall',
      room: { enabled: true, size: 0.78, damping: 0.42, wet_mix: 0.34 },
      targets: [
        byRole('vocals', 'vocals', 0, 12, 2.2, 0.25, 1.12),
        byRole('drums', 'drums', 0, -8, 2.8, 0.72, 1.05),
        byRole('bass', 'bass', 0, -18, 2.1, 0.14, 0.96),
        byRole('guitar', 'guitar', 52, 6, 2.4, 0.36, 1.0),
        byRole('piano', 'piano', -28, 4, 2.2, 0.42, 0.98),
        byRole('synth', 'synth', 124, 16, 2.6, 0.78, 0.92),
        byRole('strings', 'strings', -124, 18, 2.6, 0.80, 0.90),
        byRole('percussion', 'percussion', -76, 6, 2.2, 0.45, 0.9),
        byRole('ambience', 'ambience', 180, 22, 3.0, 0.96, 0.58),
      ],
    },
    Studio: {
      name: 'Reference Studio',
      room: { enabled: true, size: 0.25, damping: 0.75, wet_mix: 0.12 },
      targets: [
        byRole('vocals', 'vocals', 0, 6, 1.35, 0.12, 1.05),
        byRole('drums', 'drums', 0, -10, 1.65, 0.52, 0.98),
        byRole('bass', 'bass', 0, -16, 1.25, 0.08, 0.94),
        byRole('guitar', 'guitar', 44, 2, 1.6, 0.24, 0.96),
        byRole('piano', 'piano', -24, 2, 1.55, 0.32, 0.95),
        byRole('synth', 'synth', 110, 10, 1.8, 0.58, 0.88),
        byRole('strings', 'strings', -110, 12, 1.8, 0.60, 0.88),
        byRole('percussion', 'percussion', -72, 2, 1.65, 0.36, 0.86),
        byRole('ambience', 'ambience', 180, 18, 2.2, 0.90, 0.48),
      ],
    },
    Cinema: {
      name: 'Cinema Surround',
      room: { enabled: true, size: 0.62, damping: 0.48, wet_mix: 0.26 },
      targets: [
        byRole('vocals', 'vocals', 0, 14, 1.5, 0.2, 1.15),
        byRole('drums', 'drums', 0, -12, 2.2, 0.75, 1.06),
        byRole('bass', 'bass', 0, -22, 1.4, 0.1, 1.08),
        byRole('guitar', 'guitar', 58, 6, 2.1, 0.38, 0.98),
        byRole('piano', 'piano', -32, 4, 2.0, 0.44, 0.96),
        byRole('synth', 'synth', 135, 18, 2.5, 0.85, 0.94),
        byRole('strings', 'strings', -135, 18, 2.5, 0.86, 0.94),
        byRole('percussion', 'percussion', -82, 8, 2.0, 0.50, 0.90),
        byRole('ambience', 'ambience', 180, 24, 2.9, 0.96, 0.60),
      ],
    },
    '360 Orbit': {
      name: '360 Orbit',
      room: { enabled: true, size: 0.45, damping: 0.5, wet_mix: 0.2 },
      targets: [
        byRole('vocals', 'vocals', 0, 12, 1.65, 0.2, 1.06),
        byRole('drums', 'drums', -95, -8, 1.85, 0.55, 1.0),
        byRole('bass', 'bass', 180, -14, 1.6, 0.12, 0.95),
        byRole('guitar', 'guitar', 55, 4, 1.85, 0.34, 0.98),
        byRole('piano', 'piano', -38, 6, 1.75, 0.38, 0.96),
        byRole('synth', 'synth', 120, 16, 2.05, 0.74, 0.92),
        byRole('strings', 'strings', -135, 16, 2.1, 0.78, 0.92),
        byRole('percussion', 'percussion', 82, 6, 1.85, 0.42, 0.9),
        byRole('ambience', 'ambience', 180, 22, 2.6, 0.95, 0.55),
      ],
    },
  };

  const spec = table[preset];
  return {
    ...scene,
    name: spec.name,
    room: spec.room,
    objects: scene.objects.map((o) => {
      const match =
        spec.targets.find((t) => t.id === o.id) ??
        spec.targets.find((t) => o.role && t.role === o.role);
      return match ? { ...o, position: match.position, size: match.size, gain: match.gain } : o;
    }),
  };
}

export const DEFAULT_DEMO_SCENE: AuralixScene = {
  format: 'auralix-scene',
  version: '1.0',
  name: 'Default Staging',
  hrtf: 'mit_kemar',
  sample_rate: 44100,
  spatial_amount: 0.7,
  room: { enabled: false, size: 0.42, damping: 0.52, wet_mix: 0.10 },
  objects: [
    {
      id: 'vocals',
      name: 'Vocals',
      label: 'Vocals',
      confidence: 1.0,
      role: 'vocals',
      position: { x: 0.0, y: 0.34, z: -1.56 },
      gain: 1.08,
      size: 0.18,
      mute: false,
      solo: false,
      color: '#FFB347',
    },
    {
      id: 'drums',
      name: 'Drums',
      label: 'Drums',
      confidence: 1.0,
      role: 'drums',
      position: { x: 0.0, y: -0.39, z: -1.86 },
      gain: 1.0,
      size: 0.66,
      mute: false,
      solo: false,
      color: '#E08B55',
    },
    {
      id: 'bass',
      name: 'Bass',
      label: 'Bass',
      confidence: 1.0,
      role: 'bass',
      position: { x: 0.0, y: -0.46, z: -1.27 },
      gain: 0.92,
      size: 0.1,
      mute: false,
      solo: false,
      color: '#7FA3B8',
    },
    {
      id: 'guitar',
      name: 'Electric guitar',
      label: 'Electric guitar',
      confidence: 0.85,
      role: 'guitar',
      position: { x: -1.37, y: 0.13, z: -1.15 },
      gain: 0.98,
      size: 0.34,
      mute: false,
      solo: false,
      color: '#D49B6A',
    },
    {
      id: 'piano',
      name: 'Piano',
      label: 'Piano',
      confidence: 0.82,
      role: 'piano',
      position: { x: 0.77, y: 0.06, z: -1.57 },
      gain: 0.96,
      size: 0.38,
      mute: false,
      solo: false,
      color: '#9CB4A8',
    },
    {
      id: 'ambience',
      name: 'Ambience',
      label: 'Ambience',
      confidence: 1.0,
      role: 'ambience',
      position: { x: 0.0, y: 0.99, z: 2.46 },
      gain: 0.58,
      size: 0.95,
      mute: false,
      solo: false,
      color: '#7C7A85',
    },
  ],
};
