/** Conner Ward via Claude Code 2026.  npm test (Node 22.18 or newer) */
import test from 'node:test';
import assert from 'node:assert/strict';
import {
  depthSlider, newMaterialRelief, planeNormalStrength, planeRelief, tubeNormalStrength, tubeRelief,
} from '../src/utils/relief.ts';

const reopened = <T>(tag: T): T => JSON.parse(JSON.stringify(tag));

test('a saved material keeps its old look', () => {
  for (const [saved, scale] of [[{ displacementScale: 0.3 }, 0.3], [{}, 0.5]] as const) {
    const tag = reopened(saved);
    assert.equal(tubeRelief(tag, 0.04, 1), scale); // scene units, not relative to the radius
    assert.equal(tubeRelief(tag, 0.1, 1.5), scale * 1.5);
    assert.equal(tubeNormalStrength(tag, 1), scale * 2);
    assert.equal(planeRelief(tag, 2), scale * 2);
    assert.ok(Math.abs(planeNormalStrength(tag) - scale * 3) < 1e-9);
    assert.deepEqual([depthSlider(tag).value, depthSlider(tag).max], [scale, 1]);
  }
});

test('a new material has 4 to 7.5 % of the circumference, also after reopening', () => {
  const tag = reopened(newMaterialRelief({ displacementScale: 0.5 }));
  for (const r of [0.04, 0.1]) {
    const share = tubeRelief(tag, r, 1) / (2 * Math.PI * r);
    assert.ok(share >= 0.04 && share <= 0.075, String(share));
  }
  const { value, max } = depthSlider(tag);
  assert.ok(value / max > 0.25 && value / max < 0.6);
});

test('depth does not change the normal map of a new material', () => {
  const tag = newMaterialRelief({});
  for (const depth of [0, 0.02, 0.15]) {
    assert.equal(tubeNormalStrength({ ...tag, ...depthSlider(tag).set(depth) }, 0.1), 1);
    assert.equal(planeNormalStrength({ ...tag, ...depthSlider(tag).set(depth) }), 1);
  }
});

test('generating again keeps a depth the user chose', () => {
  assert.equal(newMaterialRelief({ reliefDepth: 0.09 }).reliefDepth, 0.09);
});
