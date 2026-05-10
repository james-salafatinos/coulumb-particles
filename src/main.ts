import * as THREE from 'three';
import { GPUComputationRenderer } from 'three/examples/jsm/misc/GPUComputationRenderer.js';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { EffectComposer } from 'three/examples/jsm/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/examples/jsm/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/examples/jsm/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/examples/jsm/postprocessing/OutputPass.js';
import GUI from 'lil-gui';

import { computeBarnesHutForces } from './BarnesHut';
import {
  TEXTURE_SIZE,
  positionShader,
  velocityShader,
  particleVertShader,
  particleFragShader,
} from './shaders';

// ─── Constants ─────────────────────────────────────────────────────────────
const N    = 5000;
const SIZE = TEXTURE_SIZE; // 71

// ─── Simulation params ─────────────────────────────────────────────────────
const params = {
  coulombK:         2.5,
  softening:        2.5,
  damping:          0.997,
  dt:               0.012,
  bound:            80.0,
  repulsionStrength:15.0,
  repulsionRadius:  4.0,
  pointScale:       1.0,
  bhMode:           false,
  bhTheta:          0.7,
  bloomStrength:    1.6,
  bloomRadius:      0.5,
  bloomThreshold:   0.05,
  paused:           false,
  chargeBalance:    0.5,  // 0.5 = 50/50, 1.0 = all positive
  initRadius:       50.0,
  reset: () => initParticles(),
};

// ─── Renderer ──────────────────────────────────────────────────────────────
const renderer = new THREE.WebGLRenderer({ antialias: false, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping      = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.0;
document.body.appendChild(renderer.domElement);

// ─── Scene ─────────────────────────────────────────────────────────────────
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x020208);

const camera = new THREE.PerspectiveCamera(60, window.innerWidth / window.innerHeight, 0.5, 3000);
camera.position.set(0, 60, 180);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.06;
controls.minDistance   = 10;
controls.maxDistance   = 600;

// ─── GPU Compute ───────────────────────────────────────────────────────────
const gpuCompute = new GPUComputationRenderer(SIZE, SIZE, renderer);

if (!renderer.capabilities.isWebGL2) {
  const ext = (renderer.getContext() as WebGLRenderingContext).getExtension('OES_texture_float');
  if (!ext) throw new Error('Float textures not supported — WebGL2 required.');
}

// Textures shared across resets
const initPosTex = gpuCompute.createTexture();
const initVelTex = gpuCompute.createTexture();

function fillTextures(posTex: THREE.DataTexture, velTex: THREE.DataTexture) {
  const posArr = posTex.image.data as unknown as Float32Array;
  const velArr = velTex.image.data as unknown as Float32Array;

  const R = params.initRadius;

  for (let i = 0; i < SIZE * SIZE; i++) {
    if (i < N) {
      // Distribute in a sphere using spherical coordinates
      // Use cube root of random for uniform volume distribution
      const theta = Math.random() * Math.PI * 2;
      const phi = Math.acos(2 * Math.random() - 1);
      const r = R * Math.cbrt(Math.random());

      const x = r * Math.sin(phi) * Math.cos(theta);
      const y = r * Math.sin(phi) * Math.sin(theta);
      const z = r * Math.cos(phi);

      // Charge assignment
      const charge = Math.random() < params.chargeBalance ? 1.0 : -1.0;

      posArr[i*4]   = x;
      posArr[i*4+1] = y;
      posArr[i*4+2] = z;
      posArr[i*4+3] = charge;

      // Give particles orbital velocity around Y-axis + random thermal motion
      const distXZ = Math.sqrt(x*x + z*z) + 0.01;
      const orbitalSpeed = 3.0;
      const thermal = 2.0;

      velArr[i*4]   = (-z / distXZ) * orbitalSpeed + (Math.random() - 0.5) * thermal;
      velArr[i*4+1] = (Math.random() - 0.5) * thermal;
      velArr[i*4+2] = (x / distXZ) * orbitalSpeed + (Math.random() - 0.5) * thermal;
      velArr[i*4+3] = 1.0; // mass
    } else {
      // Padding — zero mass marks as inactive
      posArr[i*4] = posArr[i*4+1] = posArr[i*4+2] = posArr[i*4+3] = 0;
      velArr[i*4] = velArr[i*4+1] = velArr[i*4+2] = velArr[i*4+3] = 0;
    }
  }
}

// Fill initial data
fillTextures(initPosTex, initVelTex);

function initParticles() {
  // Create fresh textures and upload to GPU render targets
  const freshPos = gpuCompute.createTexture();
  const freshVel = gpuCompute.createTexture();
  fillTextures(freshPos, freshVel);

  // Write directly into current render targets (no re-init needed)
  gpuCompute.renderTexture(freshPos, gpuCompute.getCurrentRenderTarget(posVar) as any);
  gpuCompute.renderTexture(freshVel, gpuCompute.getCurrentRenderTarget(velVar) as any);
}

// ─── GPU Variables ─────────────────────────────────────────────────────────
const posVar = gpuCompute.addVariable('texturePosition', positionShader, initPosTex);
const velVar = gpuCompute.addVariable('textureVelocity', velocityShader, initVelTex);

gpuCompute.setVariableDependencies(posVar, [posVar, velVar]);
gpuCompute.setVariableDependencies(velVar, [posVar, velVar]);

// Position uniforms
posVar.material.uniforms['dt']    = { value: params.dt };
posVar.material.uniforms['bound'] = { value: params.bound };

// Velocity uniforms
const velU = velVar.material.uniforms;
velU['dt']                = { value: params.dt };
velU['softening']         = { value: params.softening };
velU['damping']           = { value: params.damping };
velU['coulombK']          = { value: params.coulombK };
velU['bound']             = { value: params.bound };
velU['repulsionStrength'] = { value: params.repulsionStrength };
velU['repulsionRadius']   = { value: params.repulsionRadius };
velU['bhMode']            = { value: 0.0 };
velU['textureForce']      = { value: null };

const gpuError = gpuCompute.init();
if (gpuError) console.error('GPUComputationRenderer error:', gpuError);

// Force texture for Barnes-Hut mode
const forceData = new Float32Array(SIZE * SIZE * 4);
const forceTex  = new THREE.DataTexture(forceData, SIZE, SIZE, THREE.RGBAFormat, THREE.FloatType);
forceTex.needsUpdate = true;
velU['textureForce'].value = forceTex;

// Readback buffers
const readPosBuffer = new Float32Array(SIZE * SIZE * 4);
const readVelBuffer = new Float32Array(SIZE * SIZE * 4);

// ─── Particle Geometry ─────────────────────────────────────────────────────
const geo        = new THREE.BufferGeometry();
const dummyPos   = new Float32Array(N * 3);
const references = new Float32Array(N * 2);

for (let i = 0; i < N; i++) {
  references[i*2]   = ((i % SIZE) + 0.5) / SIZE;
  references[i*2+1] = (Math.floor(i / SIZE) + 0.5) / SIZE;
}

geo.setAttribute('position',  new THREE.BufferAttribute(dummyPos,   3));
geo.setAttribute('reference', new THREE.BufferAttribute(references, 2));

const particleMat = new THREE.ShaderMaterial({
  uniforms: {
    texturePosition: { value: null },
    textureVelocity: { value: null },
    pointScale:      { value: params.pointScale },
  },
  vertexShader:   particleVertShader,
  fragmentShader: particleFragShader,
  transparent:    true,
  depthWrite:     false,
  blending:       THREE.AdditiveBlending,
});

scene.add(new THREE.Points(geo, particleMat));

// Bounding box wireframe for reference
const boxGeo = new THREE.EdgesGeometry(new THREE.BoxGeometry(
  params.bound * 2, params.bound * 2, params.bound * 2
));
const boxMat = new THREE.LineBasicMaterial({ color: 0x1a1a3a, transparent: true, opacity: 0.4 });
const boxLines = new THREE.LineSegments(boxGeo, boxMat);
scene.add(boxLines);

// ─── Postprocessing ────────────────────────────────────────────────────────
const composer   = new EffectComposer(renderer);
composer.addPass(new RenderPass(scene, camera));

const bloomPass = new UnrealBloomPass(
  new THREE.Vector2(window.innerWidth, window.innerHeight),
  params.bloomStrength, params.bloomRadius, params.bloomThreshold,
);
composer.addPass(bloomPass);
composer.addPass(new OutputPass());

// ─── GUI ───────────────────────────────────────────────────────────────────
const gui = new GUI({ title: 'Coulomb Simulation', width: 280 });

const simF = gui.addFolder('Simulation');
simF.add(params, 'paused').name('Paused');
simF.add(params, 'dt', 0.002, 0.04, 0.001).name('Timestep Δt').onChange((v: number) => {
  posVar.material.uniforms['dt'].value = v;
  velU['dt'].value = v;
});
simF.add(params, 'coulombK', 0.1, 20.0, 0.1).name('Coulomb K').onChange((v: number) => { velU['coulombK'].value = v; });
simF.add(params, 'softening', 0.5, 10.0, 0.1).name('Softening ε').onChange((v: number) => { velU['softening'].value = v; });
simF.add(params, 'damping', 0.95, 1.0, 0.001).name('Damping').onChange((v: number) => { velU['damping'].value = v; });
simF.add(params, 'bound', 30, 200, 1).name('Boundary').onChange((v: number) => {
  velU['bound'].value = v;
  posVar.material.uniforms['bound'].value = v;
  boxLines.geometry.dispose();
  boxLines.geometry = new THREE.EdgesGeometry(new THREE.BoxGeometry(v*2, v*2, v*2));
});
simF.add(params, 'repulsionStrength', 0, 50, 0.5).name('Core Repulsion').onChange((v: number) => { velU['repulsionStrength'].value = v; });
simF.add(params, 'repulsionRadius', 1, 15, 0.5).name('Core Radius').onChange((v: number) => { velU['repulsionRadius'].value = v; });

const initF = gui.addFolder('Initial Conditions');
initF.add(params, 'chargeBalance', 0, 1, 0.05).name('+ Charge %');
initF.add(params, 'initRadius', 10, 100, 1).name('Init Radius');
initF.add(params, 'reset').name('↺ Reset Particles');

const bhF = gui.addFolder('Barnes-Hut (CPU)');
bhF.add(params, 'bhMode').name('Enable BH').onChange((v: boolean) => {
  velU['bhMode'].value = v ? 1.0 : 0.0;
  modeBadge.textContent = v ? 'Barnes-Hut O(n log n)' : 'GPU Direct O(n²)';
});
bhF.add(params, 'bhTheta', 0.1, 1.5, 0.05).name('θ accuracy');

const vizF = gui.addFolder('Visuals');
vizF.add(params, 'pointScale', 0.3, 3, 0.05).name('Point Size').onChange((v: number) => {
  particleMat.uniforms['pointScale'].value = v;
});
vizF.add(params, 'bloomStrength',  0, 5,   0.05).name('Bloom Strength').onChange((v: number) => { bloomPass.strength   = v; });
vizF.add(params, 'bloomRadius',    0, 2,   0.05).name('Bloom Radius').onChange((v: number) => { bloomPass.radius     = v; });
vizF.add(params, 'bloomThreshold', 0, 0.5, 0.01).name('Bloom Threshold').onChange((v: number) => { bloomPass.threshold  = v; });

// ─── HUD ───────────────────────────────────────────────────────────────────
const statsEl   = document.getElementById('stats')!;
const modeBadge = document.getElementById('mode-badge')!;
let frameCount  = 0;
let lastTime    = performance.now();

// ─── Animation Loop ────────────────────────────────────────────────────────
function animate() {
  requestAnimationFrame(animate);

  const now = performance.now();
  frameCount++;
  if (now - lastTime >= 500) {
    const fps = Math.round(frameCount * 1000 / (now - lastTime));
    statsEl.textContent = `${N} Particles · ${fps} FPS`;
    frameCount = 0;
    lastTime   = now;
  }

  if (!params.paused) {
    if (params.bhMode) {
      // Read back position/velocity for CPU Barnes-Hut
      const posRT = gpuCompute.getCurrentRenderTarget(posVar);
      const velRT = gpuCompute.getCurrentRenderTarget(velVar);
      renderer.readRenderTargetPixels(posRT, 0, 0, SIZE, SIZE, readPosBuffer);
      renderer.readRenderTargetPixels(velRT, 0, 0, SIZE, SIZE, readVelBuffer);

      const forces = computeBarnesHutForces(
        readPosBuffer, readVelBuffer,
        params.bound, params.bhTheta, params.softening, params.coulombK,
      );
      forceData.set(forces);
      forceTex.needsUpdate = true;
    }

    gpuCompute.compute();
  }

  particleMat.uniforms['texturePosition'].value = gpuCompute.getCurrentRenderTarget(posVar).texture;
  particleMat.uniforms['textureVelocity'].value = gpuCompute.getCurrentRenderTarget(velVar).texture;

  controls.update();
  composer.render();
}

// ─── Resize ────────────────────────────────────────────────────────────────
window.addEventListener('resize', () => {
  const w = window.innerWidth, h = window.innerHeight;
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  renderer.setSize(w, h);
  composer.setSize(w, h);
  bloomPass.setSize(w, h);
});

// ─── Start ─────────────────────────────────────────────────────────────────
animate();
