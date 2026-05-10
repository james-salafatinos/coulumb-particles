// All shaders are factory functions that take (texSize, particleCount)
// so they can be regenerated when particle count changes.

export function calcTextureSize(n: number): number {
  return Math.ceil(Math.sqrt(n));
}

// ─── Position Integration ──────────────────────────────────────────────────
export const positionShader = /* glsl */`
  uniform float dt;
  uniform float bound;

  void main() {
    vec2 uv = gl_FragCoord.xy / resolution.xy;
    vec4 pos = texture2D(texturePosition, uv);
    vec4 vel = texture2D(textureVelocity, uv);

    if (vel.w <= 0.0) { gl_FragColor = pos; return; }

    vec3 newPos = pos.xyz + vel.xyz * dt;

    float b = bound;
    if (newPos.x >  b) { newPos.x =  2.0*b - newPos.x; }
    if (newPos.x < -b) { newPos.x = -2.0*b - newPos.x; }
    if (newPos.y >  b) { newPos.y =  2.0*b - newPos.y; }
    if (newPos.y < -b) { newPos.y = -2.0*b - newPos.y; }
    if (newPos.z >  b) { newPos.z =  2.0*b - newPos.z; }
    if (newPos.z < -b) { newPos.z = -2.0*b - newPos.z; }

    gl_FragColor = vec4(newPos, pos.w);
  }
`;

// ─── Shared GLSL snippets ─────────────────────────────────────────────────
const FORCE_PARAMS = `
  uniform float dt;
  uniform float softening;
  uniform float damping;
  uniform float coulombK;
  uniform float bound;
  uniform float repulsionStrength;
  uniform float repulsionRadius;
`;

const FORCE_CALC = `
  vec3 pairForce(vec3 diff, float qi, float qj, float soft2, float repRad2) {
    float dist2 = dot(diff, diff);
    if (dist2 < 0.001) return vec3(0.0);

    float dist2s = dist2 + soft2;
    float dist   = sqrt(dist2s);
    float invDist = 1.0 / dist;

    vec3 f = (coulombK * qi * qj / dist2s) * diff * invDist;

    if (dist2 < repRad2) {
      float ratio = repulsionRadius / dist;
      f += repulsionStrength * ratio * ratio * ratio * diff * invDist;
    }
    return f;
  }
`;

const VELOCITY_INTEGRATION = `
  vec4 integrateVelocity(vec4 vel, vec3 pos, vec3 force, float mass) {
    vec3 acc    = force / mass;
    vec3 newVel = vel.xyz + acc * dt;

    float bnd = bound * 0.95;
    float wallK = 0.8;
    if (pos.x >  bnd) newVel.x -= (pos.x - bnd) * wallK;
    if (pos.x < -bnd) newVel.x -= (pos.x + bnd) * wallK;
    if (pos.y >  bnd) newVel.y -= (pos.y - bnd) * wallK;
    if (pos.y < -bnd) newVel.y -= (pos.y + bnd) * wallK;
    if (pos.z >  bnd) newVel.z -= (pos.z - bnd) * wallK;
    if (pos.z < -bnd) newVel.z -= (pos.z + bnd) * wallK;

    float speed = length(newVel);
    if (speed > 80.0) newVel = newVel * (80.0 / speed);

    newVel *= damping;
    return vec4(newVel, mass);
  }
`;

// ─── Mode 0: GPU Direct O(n²) ─────────────────────────────────────────────
export function makeVelocityShaderDirect(ts: number, n: number): string {
  return /* glsl */`
  #define TS ${ts}
  #define N  ${n}

  ${FORCE_PARAMS}
  ${FORCE_CALC}
  ${VELOCITY_INTEGRATION}

  void main() {
    vec2 uv = gl_FragCoord.xy / resolution.xy;
    vec4 pos = texture2D(texturePosition, uv);
    vec4 vel = texture2D(textureVelocity, uv);

    float charge = pos.w;
    float mass   = vel.w;
    if (mass <= 0.0) { gl_FragColor = vel; return; }

    float soft2   = softening * softening;
    float repRad2 = repulsionRadius * repulsionRadius;

    vec3 force = vec3(0.0);
    int count = 0;
    for (int iy = 0; iy < TS; iy++) {
      for (int ix = 0; ix < TS; ix++) {
        count++;
        if (count > N) break;
        vec2 ouv = (vec2(float(ix), float(iy)) + 0.5) / resolution.xy;
        vec4 other = texture2D(texturePosition, ouv);
        force += pairForce(pos.xyz - other.xyz, charge, other.w, soft2, repRad2);
      }
      if (count > N) break;
    }

    gl_FragColor = integrateVelocity(vel, pos.xyz, force, mass);
  }
`;
}

// ─── Mode 1: GPU Spatial Hash ──────────────────────────────────────────────
export function makeVelocityShaderSpatialHash(ts: number, n: number): string {
  return /* glsl */`
  #define TS ${ts}
  #define N  ${n}

  ${FORCE_PARAMS}
  uniform float cellSize;
  uniform float gridDim;
  uniform sampler2D textureGrid;
  uniform sampler2D textureCellOffsets;

  ${FORCE_CALC}
  ${VELOCITY_INTEGRATION}

  int cellIndex(int cx, int cy, int cz, int gd) {
    return cx + cy * gd + cz * gd * gd;
  }

  vec4 readGridTex(sampler2D tex, int index, float texSize) {
    float fi = float(index);
    vec2 uv = (vec2(mod(fi, texSize), floor(fi / texSize)) + 0.5) / texSize;
    return texture2D(tex, uv);
  }

  void main() {
    vec2 uv = gl_FragCoord.xy / resolution.xy;
    vec4 pos = texture2D(texturePosition, uv);
    vec4 vel = texture2D(textureVelocity, uv);

    float charge = pos.w;
    float mass   = vel.w;
    if (mass <= 0.0) { gl_FragColor = vel; return; }

    float soft2   = softening * softening;
    float repRad2 = repulsionRadius * repulsionRadius;

    int gd = int(gridDim);
    float halfRange = cellSize * float(gd) * 0.5;

    int cellX = clamp(int(floor((pos.x + halfRange) / cellSize)), 0, gd - 1);
    int cellY = clamp(int(floor((pos.y + halfRange) / cellSize)), 0, gd - 1);
    int cellZ = clamp(int(floor((pos.z + halfRange) / cellSize)), 0, gd - 1);

    vec3 force = vec3(0.0);
    float gridTexSize = float(TS);

    for (int dz = -1; dz <= 1; dz++) {
      for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
          int nx = cellX + dx;
          int ny = cellY + dy;
          int nz = cellZ + dz;

          if (nx < 0 || nx >= gd || ny < 0 || ny >= gd || nz < 0 || nz >= gd) continue;

          int ci = cellIndex(nx, ny, nz, gd);
          vec4 cellInfo = readGridTex(textureCellOffsets, ci, gridTexSize);
          int start = int(cellInfo.x);
          int count = int(cellInfo.y);

          for (int k = 0; k < 512; k++) {
            if (k >= count) break;
            vec4 gridEntry = readGridTex(textureGrid, start + k, gridTexSize);
            int pIdx = int(gridEntry.x);

            vec2 puv = (vec2(
              mod(float(pIdx), float(TS)),
              floor(float(pIdx) / float(TS))
            ) + 0.5) / resolution.xy;
            vec4 other = texture2D(texturePosition, puv);

            force += pairForce(pos.xyz - other.xyz, charge, other.w, soft2, repRad2);
          }
        }
      }
    }

    gl_FragColor = integrateVelocity(vel, pos.xyz, force, mass);
  }
`;
}

// ─── Mode 2: Barnes-Hut (CPU, uses textureForce) ──────────────────────────
export const velocityShaderBarnesHut = /* glsl */`
  ${FORCE_PARAMS}
  uniform sampler2D textureForce;

  ${VELOCITY_INTEGRATION}

  void main() {
    vec2 uv = gl_FragCoord.xy / resolution.xy;
    vec4 pos = texture2D(texturePosition, uv);
    vec4 vel = texture2D(textureVelocity, uv);

    float mass = vel.w;
    if (mass <= 0.0) { gl_FragColor = vel; return; }

    vec3 force = texture2D(textureForce, uv).xyz;
    gl_FragColor = integrateVelocity(vel, pos.xyz, force, mass);
  }
`;

// ─── Particle Rendering ───────────────────────────────────────────────────
export const particleVertShader = /* glsl */`
  attribute vec2 reference;
  uniform sampler2D texturePosition;
  uniform sampler2D textureVelocity;
  uniform float pointScale;

  varying vec3  vColor;
  varying float vAlpha;
  varying float vSpeed;

  void main() {
    vec4 pos = texture2D(texturePosition, reference);
    vec4 vel = texture2D(textureVelocity, reference);

    float charge = pos.w;
    float mass   = vel.w;

    if (mass <= 0.0) {
      gl_Position  = vec4(1e5, 1e5, 1e5, 1.0);
      vAlpha       = 0.0;
      gl_PointSize = 0.0;
      return;
    }

    float speed = length(vel.xyz);
    vSpeed = speed;

    float t = clamp((charge + 1.0) * 0.5, 0.0, 1.0);
    vec3 negCol = vec3(1.0, 0.15, 0.05);
    vec3 posCol = vec3(0.1, 0.4, 1.0);
    vColor = mix(negCol, posCol, t);

    float speedGlow = clamp(speed * 0.03, 0.0, 0.6);
    vColor += speedGlow;

    vAlpha = clamp(0.6 + speed * 0.02, 0.5, 1.0);

    vec4 mvPos = modelViewMatrix * vec4(pos.xyz, 1.0);
    gl_Position  = projectionMatrix * mvPos;
    float dist   = -mvPos.z;
    gl_PointSize = clamp(pointScale * 200.0 / dist, 1.5, 12.0);
  }
`;

export const particleFragShader = /* glsl */`
  varying vec3  vColor;
  varying float vAlpha;
  varying float vSpeed;

  void main() {
    vec2  p = gl_PointCoord - 0.5;
    float r = length(p);
    if (r > 0.5) discard;

    float core = 1.0 - smoothstep(0.0, 0.5, r);
    float glow = pow(core, 1.2);

    float intensity = 1.5 + clamp(vSpeed * 0.04, 0.0, 1.5);

    gl_FragColor = vec4(vColor * glow * intensity, vAlpha * glow);
  }
`;
