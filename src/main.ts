import * as THREE from 'three';
import { GPUComputationRenderer } from 'three/examples/jsm/misc/GPUComputationRenderer.js';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { EffectComposer } from 'three/examples/jsm/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/examples/jsm/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/examples/jsm/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/examples/jsm/postprocessing/OutputPass.js';
import GUI from 'lil-gui';

import { computeBarnesHutForces } from './BarnesHut';
import { SpatialHashBuilder } from './SpatialHash';
import {
  calcTextureSize,
  positionShader,
  makeVelocityShaderDirect,
  makeVelocityShaderSpatialHash,
  velocityShaderBarnesHut,
  particleVertShader,
  particleFragShader,
} from './shaders';

// ─── Types ────────────────────────────────────────────────────────────────
type ForceMethod = 'direct' | 'spatial-hash' | 'barnes-hut';

interface Snapshot {
  name: string;
  timestamp: number;
  params: typeof DEFAULTS;
}

// ─── Defaults & persistence ───────────────────────────────────────────────
const STORAGE_KEY = 'coulomb-sim-params';
const SNAPSHOTS_KEY = 'coulomb-sim-snapshots';

const DEFAULTS = {
  forceMethod:      'direct' as ForceMethod,
  particleCount:    5000,
  coulombK:         2.5,
  softening:        2.5,
  damping:          0.997,
  dt:               0.012,
  bound:            80.0,
  repulsionStrength:15.0,
  repulsionRadius:  4.0,
  pointScale:       1.0,
  shCellSize:       10.0,
  shGridDim:        16,
  bhTheta:          0.7,
  bloomStrength:    1.6,
  bloomRadius:      0.5,
  bloomThreshold:   0.05,
  paused:           false,
  chargeBalance:    0.5,
  initRadius:       50.0,
};

function loadParams(): typeof DEFAULTS {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (raw) return { ...DEFAULTS, ...JSON.parse(raw) };
  } catch { /* ignore */ }
  return { ...DEFAULTS };
}

function saveParams() {
  try {
    const toSave: Record<string, unknown> = {};
    for (const key of Object.keys(DEFAULTS) as (keyof typeof DEFAULTS)[]) {
      toSave[key] = params[key];
    }
    localStorage.setItem(STORAGE_KEY, JSON.stringify(toSave));
  } catch { /* ignore */ }
}

function loadSnapshots(): Snapshot[] {
  try {
    const raw = localStorage.getItem(SNAPSHOTS_KEY);
    if (raw) return JSON.parse(raw);
  } catch { /* ignore */ }
  return [];
}

function saveSnapshots(snaps: Snapshot[]) {
  try {
    localStorage.setItem(SNAPSHOTS_KEY, JSON.stringify(snaps));
  } catch { /* ignore */ }
}

const loaded = loadParams();

const params = {
  ...loaded,
  reset:          () => resetParticles(),
  resetDefaults:  () => {
    const oldCount = params.particleCount;
    Object.assign(params, DEFAULTS);
    saveParams();
    gui.controllersRecursive().forEach((c: any) => c.updateDisplay());
    if (params.particleCount !== oldCount) {
      rebuildPipeline();
    } else {
      applyAllParams();
      resetParticles();
    }
  },
  saveSnapshot:   () => promptSaveSnapshot(),
  loadSnapshot:   '(none)' as string,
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

// ─── Mutable simulation pipeline state ────────────────────────────────────
// Everything below gets rebuilt when particle count changes.
let N    = params.particleCount;
let SIZE = calcTextureSize(N);

let gpuCompute: GPUComputationRenderer;
let posVar: any;
let velVar: any;
let matDirect: THREE.ShaderMaterial;
let matSpatial: THREE.ShaderMaterial;
let matBH: THREE.ShaderMaterial;
let spatialHash: SpatialHashBuilder;
let forceData: Float32Array;
let forceTex: THREE.DataTexture;
let gridTex: THREE.DataTexture;
let cellOffsetsTex: THREE.DataTexture;
let readPosBuffer: Float32Array;
let readVelBuffer: Float32Array;
let particleMesh: THREE.Points;

function fillTextures(posTex: THREE.DataTexture, velTex: THREE.DataTexture) {
  const posArr = posTex.image.data as unknown as Float32Array;
  const velArr = velTex.image.data as unknown as Float32Array;
  const R = params.initRadius;

  for (let i = 0; i < SIZE * SIZE; i++) {
    if (i < N) {
      const theta = Math.random() * Math.PI * 2;
      const phi = Math.acos(2 * Math.random() - 1);
      const r = R * Math.cbrt(Math.random());
      const x = r * Math.sin(phi) * Math.cos(theta);
      const y = r * Math.sin(phi) * Math.sin(theta);
      const z = r * Math.cos(phi);
      const charge = Math.random() < params.chargeBalance ? 1.0 : -1.0;

      posArr[i*4]   = x;
      posArr[i*4+1] = y;
      posArr[i*4+2] = z;
      posArr[i*4+3] = charge;

      const distXZ = Math.sqrt(x*x + z*z) + 0.01;
      const orbitalSpeed = 3.0;
      const thermal = 2.0;
      velArr[i*4]   = (-z / distXZ) * orbitalSpeed + (Math.random() - 0.5) * thermal;
      velArr[i*4+1] = (Math.random() - 0.5) * thermal;
      velArr[i*4+2] = (x / distXZ) * orbitalSpeed + (Math.random() - 0.5) * thermal;
      velArr[i*4+3] = 1.0;
    } else {
      posArr[i*4] = posArr[i*4+1] = posArr[i*4+2] = posArr[i*4+3] = 0;
      velArr[i*4] = velArr[i*4+1] = velArr[i*4+2] = velArr[i*4+3] = 0;
    }
  }
}

function buildVelMaterial(fragmentShader: string): THREE.ShaderMaterial {
  const header =
    `uniform vec2 resolution;\n` +
    `uniform sampler2D texturePosition;\n` +
    `uniform sampler2D textureVelocity;\n`;

  return new THREE.ShaderMaterial({
    name: 'GPUComputationShader',
    uniforms: {
      texturePosition: { value: null },
      textureVelocity: { value: null },
      resolution:      { value: new THREE.Vector2(SIZE, SIZE) },
    },
    fragmentShader: header + fragmentShader,
    vertexShader: 'void main() { gl_Position = vec4( position, 1.0 ); }',
  });
}

function setPhysicsUniforms(mat: THREE.ShaderMaterial) {
  const u = mat.uniforms;
  u['dt']                = { value: params.dt };
  u['softening']         = { value: params.softening };
  u['damping']           = { value: params.damping };
  u['coulombK']          = { value: params.coulombK };
  u['bound']             = { value: params.bound };
  u['repulsionStrength'] = { value: params.repulsionStrength };
  u['repulsionRadius']   = { value: params.repulsionRadius };
}

function buildPipeline() {
  N    = params.particleCount;
  SIZE = calcTextureSize(N);

  gpuCompute = new GPUComputationRenderer(SIZE, SIZE, renderer);

  const initPosTex = gpuCompute.createTexture();
  const initVelTex = gpuCompute.createTexture();
  fillTextures(initPosTex, initVelTex);

  posVar = gpuCompute.addVariable('texturePosition', positionShader, initPosTex);
  velVar = gpuCompute.addVariable('textureVelocity',
    makeVelocityShaderDirect(SIZE, N), initVelTex);

  gpuCompute.setVariableDependencies(posVar, [posVar, velVar]);
  gpuCompute.setVariableDependencies(velVar, [posVar, velVar]);

  posVar.material.uniforms['dt']    = { value: params.dt };
  posVar.material.uniforms['bound'] = { value: params.bound };

  const gpuError = gpuCompute.init();
  if (gpuError) console.error('GPUComputationRenderer error:', gpuError);

  matDirect = velVar.material;
  setPhysicsUniforms(matDirect);

  matSpatial = buildVelMaterial(makeVelocityShaderSpatialHash(SIZE, N));
  setPhysicsUniforms(matSpatial);

  matBH = buildVelMaterial(velocityShaderBarnesHut);
  setPhysicsUniforms(matBH);

  // Barnes-Hut force texture
  forceData = new Float32Array(SIZE * SIZE * 4);
  forceTex = new THREE.DataTexture(forceData as any, SIZE, SIZE, THREE.RGBAFormat, THREE.FloatType);
  forceTex.needsUpdate = true;
  matBH.uniforms['textureForce'] = { value: forceTex };

  // Spatial hash
  spatialHash = new SpatialHashBuilder(N, SIZE);
  spatialHash.resize(params.shGridDim, params.shCellSize);

  gridTex = new THREE.DataTexture(
    spatialHash.gridData as any, SIZE, SIZE, THREE.RGBAFormat, THREE.FloatType
  );
  cellOffsetsTex = new THREE.DataTexture(
    spatialHash.cellOffsetsData as any, SIZE, SIZE, THREE.RGBAFormat, THREE.FloatType
  );

  matSpatial.uniforms['textureGrid']       = { value: gridTex };
  matSpatial.uniforms['textureCellOffsets'] = { value: cellOffsetsTex };
  matSpatial.uniforms['cellSize']           = { value: params.shCellSize };
  matSpatial.uniforms['gridDim']            = { value: params.shGridDim };

  // Readback buffers
  readPosBuffer = new Float32Array(SIZE * SIZE * 4);
  readVelBuffer = new Float32Array(SIZE * SIZE * 4);

  // Set active method
  const materialMap: Record<ForceMethod, THREE.ShaderMaterial> = {
    'direct': matDirect, 'spatial-hash': matSpatial, 'barnes-hut': matBH,
  };
  velVar.material = materialMap[params.forceMethod];

  // Particle geometry
  const geo = new THREE.BufferGeometry();
  const dummyPos   = new Float32Array(N * 3);
  const references = new Float32Array(N * 2);
  for (let i = 0; i < N; i++) {
    references[i*2]   = ((i % SIZE) + 0.5) / SIZE;
    references[i*2+1] = (Math.floor(i / SIZE) + 0.5) / SIZE;
  }
  geo.setAttribute('position',  new THREE.BufferAttribute(dummyPos, 3));
  geo.setAttribute('reference', new THREE.BufferAttribute(references, 2));

  if (particleMesh) {
    particleMesh.geometry.dispose();
    particleMesh.geometry = geo;
  } else {
    particleMesh = new THREE.Points(geo, particleMat);
    scene.add(particleMesh);
  }
}

function rebuildPipeline() {
  buildPipeline();
  applyAllParams();
}

function resetParticles() {
  const freshPos = gpuCompute.createTexture();
  const freshVel = gpuCompute.createTexture();
  fillTextures(freshPos, freshVel);
  gpuCompute.renderTexture(freshPos, gpuCompute.getCurrentRenderTarget(posVar) as any);
  gpuCompute.renderTexture(freshVel, gpuCompute.getCurrentRenderTarget(velVar) as any);
}

// ─── Particle material (shared across rebuilds) ──────────────────────────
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

// Bounding box wireframe
const boxGeo = new THREE.EdgesGeometry(new THREE.BoxGeometry(
  params.bound * 2, params.bound * 2, params.bound * 2
));
const boxMat = new THREE.LineBasicMaterial({ color: 0x1a1a3a, transparent: true, opacity: 0.4 });
const boxLines = new THREE.LineSegments(boxGeo, boxMat);
scene.add(boxLines);

// ─── Build initial pipeline ───────────────────────────────────────────────
buildPipeline();

// ─── Postprocessing ────────────────────────────────────────────────────────
const composer = new EffectComposer(renderer);
composer.addPass(new RenderPass(scene, camera));

const bloomPass = new UnrealBloomPass(
  new THREE.Vector2(window.innerWidth, window.innerHeight),
  params.bloomStrength, params.bloomRadius, params.bloomThreshold,
);
composer.addPass(bloomPass);
composer.addPass(new OutputPass());

// ─── HUD ───────────────────────────────────────────────────────────────────
const statsEl   = document.getElementById('stats')!;
const modeBadge = document.getElementById('mode-badge')!;
let frameCount  = 0;
let lastTime    = performance.now();

// ─── Apply all params to GPU state ─────────────────────────────────────────
function applyAllParams() {
  posVar.material.uniforms['dt'].value    = params.dt;
  posVar.material.uniforms['bound'].value = params.bound;

  for (const mat of [matDirect, matSpatial, matBH]) {
    mat.uniforms['dt'].value                = params.dt;
    mat.uniforms['softening'].value         = params.softening;
    mat.uniforms['damping'].value           = params.damping;
    mat.uniforms['coulombK'].value          = params.coulombK;
    mat.uniforms['bound'].value             = params.bound;
    mat.uniforms['repulsionStrength'].value = params.repulsionStrength;
    mat.uniforms['repulsionRadius'].value   = params.repulsionRadius;
  }

  matSpatial.uniforms['cellSize'].value = params.shCellSize;
  matSpatial.uniforms['gridDim'].value  = params.shGridDim;
  spatialHash.resize(params.shGridDim, params.shCellSize);

  bloomPass.strength  = params.bloomStrength;
  bloomPass.radius    = params.bloomRadius;
  bloomPass.threshold = params.bloomThreshold;

  particleMat.uniforms['pointScale'].value = params.pointScale;

  boxLines.geometry.dispose();
  boxLines.geometry = new THREE.EdgesGeometry(
    new THREE.BoxGeometry(params.bound * 2, params.bound * 2, params.bound * 2)
  );

  // Force method
  const labels: Record<ForceMethod, string> = {
    'direct':       'GPU Direct O(n²)',
    'spatial-hash': 'GPU Spatial Hash O(n·k)',
    'barnes-hut':   'Barnes-Hut O(n log n)',
  };
  const materialMap: Record<ForceMethod, THREE.ShaderMaterial> = {
    'direct': matDirect, 'spatial-hash': matSpatial, 'barnes-hut': matBH,
  };
  velVar.material = materialMap[params.forceMethod];
  modeBadge.textContent = labels[params.forceMethod];
}

// ─── Snapshot system ──────────────────────────────────────────────────────
let snapshots = loadSnapshots();

function promptSaveSnapshot() {
  const name = prompt('Snapshot name:', `Snapshot ${snapshots.length + 1}`);
  if (!name) return;

  const snap: Snapshot = {
    name,
    timestamp: Date.now(),
    params: { ...DEFAULTS },
  };
  // Copy current params into snapshot
  for (const key of Object.keys(DEFAULTS) as (keyof typeof DEFAULTS)[]) {
    (snap.params as any)[key] = params[key];
  }

  snapshots.push(snap);
  saveSnapshots(snapshots);
  rebuildSnapshotDropdown();
}

function loadSnapshotByName(name: string) {
  const snap = snapshots.find(s => s.name === name);
  if (!snap) return;

  const oldCount = params.particleCount;
  for (const key of Object.keys(DEFAULTS) as (keyof typeof DEFAULTS)[]) {
    (params as any)[key] = (snap.params as any)[key] ?? (DEFAULTS as any)[key];
  }
  saveParams();
  gui.controllersRecursive().forEach((c: any) => c.updateDisplay());

  if (params.particleCount !== oldCount) {
    rebuildPipeline();
  } else {
    applyAllParams();
  }
  resetParticles();
}

function deleteSnapshotByName(name: string) {
  snapshots = snapshots.filter(s => s.name !== name);
  saveSnapshots(snapshots);
  rebuildSnapshotDropdown();
}

let snapshotController: any = null;
let deleteController: any = null;

function rebuildSnapshotDropdown() {
  const names = snapshots.map(s => s.name);
  if (snapshotController) snapshotController.destroy();
  if (deleteController) deleteController.destroy();

  if (names.length > 0) {
    params.loadSnapshot = names[names.length - 1];
    snapshotController = snapF.add(params, 'loadSnapshot', names)
      .name('Load Snapshot')
      .onChange((v: string) => loadSnapshotByName(v));
    deleteController = snapF.add({ delete: () => {
      if (confirm(`Delete snapshot "${params.loadSnapshot}"?`)) {
        deleteSnapshotByName(params.loadSnapshot);
      }
    }}, 'delete').name('🗑 Delete Selected');
  } else {
    snapshotController = null;
    deleteController = null;
  }
}

// ─── GUI ───────────────────────────────────────────────────────────────────
const gui = new GUI({ title: 'Coulomb Simulation', width: 280 });
function save() { saveParams(); }

// Snapshots at the top
const snapF = gui.addFolder('Snapshots');
snapF.add(params, 'saveSnapshot').name('📸 Save Snapshot');
rebuildSnapshotDropdown();

// Force method
const methodF = gui.addFolder('Force Method');
methodF.add(params, 'forceMethod', ['direct', 'spatial-hash', 'barnes-hut'])
  .name('Method')
  .onChange((v: ForceMethod) => {
    const labels: Record<ForceMethod, string> = {
      'direct':       'GPU Direct O(n²)',
      'spatial-hash': 'GPU Spatial Hash O(n·k)',
      'barnes-hut':   'Barnes-Hut O(n log n)',
    };
    const materialMap: Record<ForceMethod, THREE.ShaderMaterial> = {
      'direct': matDirect, 'spatial-hash': matSpatial, 'barnes-hut': matBH,
    };
    velVar.material = materialMap[v];
    modeBadge.textContent = labels[v];
    save();
  });

// Physics
const simF = gui.addFolder('Physics');
simF.add(params, 'paused').name('Paused');

// Particle count — triggers full rebuild
simF.add(params, 'particleCount', 2, 500000, 1).name('Particles')
  .onFinishChange((v: number) => {
    params.particleCount = v;
    save();
    rebuildPipeline();
    resetParticles();
  });

simF.add(params, 'dt', 0.002, 0.5, 0.001).name('Timestep Δt').onChange((v: number) => {
  posVar.material.uniforms['dt'].value = v;
  matDirect.uniforms['dt'].value = v;
  matSpatial.uniforms['dt'].value = v;
  matBH.uniforms['dt'].value = v;
  save();
});

function syncUniform(name: string, v: number) {
  matDirect.uniforms[name].value = v;
  matSpatial.uniforms[name].value = v;
  matBH.uniforms[name].value = v;
  save();
}

simF.add(params, 'coulombK', 0.1, 20.0, 0.1).name('Coulomb K').onChange((v: number) => syncUniform('coulombK', v));
simF.add(params, 'softening', 0.5, 10.0, 0.1).name('Softening ε').onChange((v: number) => syncUniform('softening', v));
simF.add(params, 'damping', 0.95, 1.0, 0.001).name('Damping').onChange((v: number) => syncUniform('damping', v));
simF.add(params, 'bound', 30, 200, 1).name('Boundary').onChange((v: number) => {
  syncUniform('bound', v);
  posVar.material.uniforms['bound'].value = v;
  boxLines.geometry.dispose();
  boxLines.geometry = new THREE.EdgesGeometry(new THREE.BoxGeometry(v*2, v*2, v*2));
});
simF.add(params, 'repulsionStrength', 0, 50, 0.5).name('Core Repulsion').onChange((v: number) => syncUniform('repulsionStrength', v));
simF.add(params, 'repulsionRadius', 1, 15, 0.5).name('Core Radius').onChange((v: number) => syncUniform('repulsionRadius', v));

// Spatial Hash
const shF = gui.addFolder('Spatial Hash');
shF.add(params, 'shCellSize', 3, 30, 0.5).name('Cell Size').onChange((v: number) => {
  spatialHash.resize(params.shGridDim, v);
  matSpatial.uniforms['cellSize'].value = v;
  save();
});
shF.add(params, 'shGridDim', 4, 32, 1).name('Grid Divisions').onChange((v: number) => {
  spatialHash.resize(v, params.shCellSize);
  matSpatial.uniforms['gridDim'].value = v;
  save();
});

// Barnes-Hut
const bhF = gui.addFolder('Barnes-Hut');
bhF.add(params, 'bhTheta', 0.1, 1.5, 0.05).name('θ accuracy').onChange(save);

// Initial conditions
const initF = gui.addFolder('Initial Conditions');
initF.add(params, 'chargeBalance', 0, 1, 0.05).name('+ Charge %').onChange(save);
initF.add(params, 'initRadius', 10, 100, 1).name('Init Radius').onChange(save);
initF.add(params, 'reset').name('↺ Reset Particles');
initF.add(params, 'resetDefaults').name('⟲ Reset to Defaults');

// Visuals
const vizF = gui.addFolder('Visuals');
vizF.add(params, 'pointScale', 0.3, 15, 0.05).name('Point Size').onChange((v: number) => {
  particleMat.uniforms['pointScale'].value = v; save();
});
vizF.add(params, 'bloomStrength',  0, 5,   0.05).name('Bloom Strength').onChange((v: number) => { bloomPass.strength = v; save(); });
vizF.add(params, 'bloomRadius',    0, 2,   0.05).name('Bloom Radius').onChange((v: number) => { bloomPass.radius = v; save(); });
vizF.add(params, 'bloomThreshold', 0, 0.5, 0.01).name('Bloom Threshold').onChange((v: number) => { bloomPass.threshold = v; save(); });

// Apply saved settings
applyAllParams();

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
    if (params.forceMethod === 'barnes-hut') {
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

    } else if (params.forceMethod === 'spatial-hash') {
      const posRT = gpuCompute.getCurrentRenderTarget(posVar);
      renderer.readRenderTargetPixels(posRT, 0, 0, SIZE, SIZE, readPosBuffer);

      spatialHash.build(readPosBuffer);
      gridTex.needsUpdate = true;
      cellOffsetsTex.needsUpdate = true;
    }

    gpuCompute.compute();
  }

  particleMat.uniforms['texturePosition'].value =
    gpuCompute.getCurrentRenderTarget(posVar).texture;
  particleMat.uniforms['textureVelocity'].value =
    gpuCompute.getCurrentRenderTarget(velVar).texture;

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
