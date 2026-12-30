/**
 * Without this, a normal map seen from afar sparkles: each pixel picks one of many slopes, and
 * where the roughness is low that one slope can mirror the light. The spread of the slopes
 * inside a pixel is added to the roughness instead (Toksvig for what the mipmaps averaged away,
 * Tokuyoshi and Kaplanyan for the step to the next pixel).
 *
 * Conner Ward via Claude Code 2026
 */
import type { WebGLProgramParametersWithUniforms } from 'three';

export function filterNormals(shader: WebGLProgramParametersWithUniforms): void {
  shader.fragmentShader = shader.fragmentShader.replace(
    '#include <lights_physical_fragment>',
    `#include <lights_physical_fragment>
    #ifdef USE_NORMALMAP_TANGENTSPACE
    {
      float len = clamp( length( texture2D( normalMap, vNormalMapUv ).xyz * 2.0 - 1.0 ), 0.1, 1.0 );
      float averaged = 2.0 * ( 1.0 - len ) / len * dot( normalScale, normalScale ) * 0.5;
      vec3 nx = dFdx( normal ), ny = dFdy( normal );
      float step = min( 0.5 * ( dot( nx, nx ) + dot( ny, ny ) ), 0.18 );
      material.roughness = pow( min( pow( material.roughness, 4.0 ) + averaged + step, 1.0 ), 0.25 );
    }
    #endif`,
  );
}
