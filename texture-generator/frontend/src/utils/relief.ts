/**
 * How far a material stands out from the tube, and how strong its normal map is.
 *
 * Conner Ward via Claude Code 2026
 */
import type { Tag } from '../types';

/**
 * Relief of a new material, lowest to highest point, as a share of the tube's circumference.
 * One texture tile goes once around the tube, so this keeps the material's proportions on thin
 * and thick parts alike. Reason for the value: the materials finished by hand for the film have
 * 2.5 to 4.5 mm of relief on a tube 60 mm around, which is 4 to 7.5 %.
 */
export const DEFAULT_RELIEF = 0.055;
const MAX_RELIEF = 0.15;

/** Before reliefDepth existed: scene units, whatever the radius, and also the normal strength. */
const OLD_DEFAULT_SCALE = 0.5;

type Relief = Pick<Tag, 'reliefDepth' | 'displacementScale'>;

/** Fields to set when a material is generated. A depth chosen with the slider is kept. */
export function newMaterialRelief(tag: Relief): Relief {
  return { reliefDepth: tag.reliefDepth ?? DEFAULT_RELIEF, displacementScale: undefined };
}

/** Lowest to highest point on a tube of this radius, in scene units. */
export function tubeRelief(tag: Relief, radius: number, disp: number): number {
  if (tag.reliefDepth == null) return (tag.displacementScale ?? OLD_DEFAULT_SCALE) * disp;
  return tag.reliefDepth * 2 * Math.PI * radius * disp;
}

/** Made before reliefDepth: shown exactly as it was. */
export const isOldMaterial = (tag: Relief) => tag.reliefDepth == null;

export function tubeNormalStrength(tag: Relief, disp: number): number {
  if (tag.reliefDepth == null) return (tag.displacementScale ?? OLD_DEFAULT_SCALE) * disp * 2;
  return 1;
}

/** The preview plane is one tile of this width. */
export function planeRelief(tag: Relief, width: number): number {
  if (tag.reliefDepth == null) return (tag.displacementScale ?? OLD_DEFAULT_SCALE) * 2;
  return tag.reliefDepth * width;
}

export function planeNormalStrength(tag: Relief): number {
  if (tag.reliefDepth == null) return (tag.displacementScale ?? OLD_DEFAULT_SCALE) * 3;
  return 1;
}

/** The Depth slider: percent of the circumference, or the old scale for an old material. */
export function depthSlider(tag: Relief) {
  if (tag.reliefDepth == null) {
    const value = tag.displacementScale ?? OLD_DEFAULT_SCALE;
    return { value, max: 1, step: 0.01, label: value.toFixed(2), set: (v: number): Relief => ({ displacementScale: v }) };
  }
  const value = tag.reliefDepth;
  return { value, max: MAX_RELIEF, step: 0.001, label: `${(value * 100).toFixed(1)}%`, set: (v: number): Relief => ({ reliefDepth: v }) };
}
