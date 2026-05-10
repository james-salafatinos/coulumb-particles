export const TEXTURE_SIZE = 71; // 71×71 = 5041 ≥ 5000

export const positionShader = /* glsl */`
  uniform float dt;
  uniform float bound;

  void main() {
    vec2 uv = gl_FragCoord.xy / resolution.xy;
    vec4 pos = texture2D(texturePosition, uv);
    vec4 vel = texture2D(textureVelocity, uv);

    if (vel.w <= 0.0) { gl_FragColor = pos; return; }

    vec3 newPos = pos.xyz + vel.xyz * dt;

    // Hard reflect off boundary so particles stay visible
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

// !!!! CRAPPY CLASS: FORCE LAW !!!!
// Uses Coulomb + short-range Lennard-Jones-style repulsive core
// to prevent singularity collapse. The LJ part is physically wrong
// for charged particles — it's just a hack to keep them separated.
// Replace with proper screened Coulomb, regularization, or
// adaptive timestep for real physics.
// !!!! END CRAPPY CLASS !!!!

export const velocityShader = /* glsl */`
  #define TS ${TEXTURE_SIZE}
  #define N  5000

  uniform float dt;
  uniform float softening;
  uniform float damping;
  uniform float coulombK;
  uniform float bound;
  uniform float bhMode;
  uniform float repulsionStrength;
  uniform float repulsionRadius;
  uniform sampler2D textureForce;

  void main() {
    vec2 uv = gl_FragCoord.xy / resolution.xy;
    vec4 pos = texture2D(texturePosition, uv);
    vec4 vel = texture2D(textureVelocity, uv);

    float charge = pos.w;
    float mass   = vel.w;

    if (mass <= 0.0) { gl_FragColor = vel; return; }

    vec3 force = vec3(0.0);

    if (bhMode > 0.5) {
      // Use CPU-computed Barnes-Hut forces
      force = texture2D(textureForce, uv).xyz;
    } else {
      // GPU direct O(n²) sum
      float soft2 = softening * softening;
      float repRad2 = repulsionRadius * repulsionRadius;
      int count = 0;

      for (int iy = 0; iy < TS; iy++) {
        for (int ix = 0; ix < TS; ix++) {
          // Skip padding texels beyond particle count
          count++;
          if (count > N) break;

          vec2 ouv = (vec2(float(ix), float(iy)) + 0.5) / resolution.xy;
          vec4 other = texture2D(texturePosition, ouv);

          vec3 diff  = pos.xyz - other.xyz;
          float dist2 = dot(diff, diff);

          // Skip self (very small distance)
          if (dist2 < 0.001) continue;

          float dist2s = dist2 + soft2;
          float dist  = sqrt(dist2s);
          float invDist = 1.0 / dist;

          // Coulomb force: same sign repels, opposite attracts
          float coulomb = coulombK * charge * other.w / dist2s;
          force += coulomb * diff * invDist;

          // Short-range universal repulsion (LJ-like core)
          // Prevents collapse regardless of charge signs
          if (dist2 < repRad2) {
            float ratio = repulsionRadius / dist;
            float rep = repulsionStrength * ratio * ratio * ratio;
            force += rep * diff * invDist;
          }
        }
        if (count > N) break;
      }
    }

    vec3 acc    = force / mass;
    vec3 newVel = vel.xyz + acc * dt;

    // Soft boundary reflection
    float bnd = bound * 0.95;
    float wallK = 0.8;
    if (pos.x >  bnd) newVel.x -= (pos.x - bnd) * wallK;
    if (pos.x < -bnd) newVel.x -= (pos.x + bnd) * wallK;
    if (pos.y >  bnd) newVel.y -= (pos.y - bnd) * wallK;
    if (pos.y < -bnd) newVel.y -= (pos.y + bnd) * wallK;
    if (pos.z >  bnd) newVel.z -= (pos.z - bnd) * wallK;
    if (pos.z < -bnd) newVel.z -= (pos.z + bnd) * wallK;

    // Clamp max speed to prevent explosion
    float speed = length(newVel);
    if (speed > 80.0) newVel = newVel * (80.0 / speed);

    newVel *= damping;
    gl_FragColor = vec4(newVel, mass);
  }
`;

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

    // Positive → electric blue/cyan, negative → red/orange
    float t = clamp((charge + 1.0) * 0.5, 0.0, 1.0);
    vec3 negCol = vec3(1.0, 0.15, 0.05);   // red-orange
    vec3 posCol = vec3(0.1, 0.4, 1.0);     // blue
    vColor = mix(negCol, posCol, t);

    // Brighten fast-moving particles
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

    // Soft circular glow
    float core = 1.0 - smoothstep(0.0, 0.5, r);
    float glow = pow(core, 1.2);

    // Brighter core for fast particles
    float intensity = 1.5 + clamp(vSpeed * 0.04, 0.0, 1.5);

    gl_FragColor = vec4(vColor * glow * intensity, vAlpha * glow);
  }
`;
