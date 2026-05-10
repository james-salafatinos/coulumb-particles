interface Particle {
  x: number; y: number; z: number;
  charge: number;
}

class OctreeNode {
  minX: number; minY: number; minZ: number;
  maxX: number; maxY: number; maxZ: number;

  cx = 0; cy = 0; cz = 0;
  totalCharge = 0;
  count = 0;

  particle: Particle | null = null;
  children: (OctreeNode | null)[] = [null,null,null,null,null,null,null,null];

  constructor(
    minX: number, minY: number, minZ: number,
    maxX: number, maxY: number, maxZ: number,
  ) {
    this.minX = minX; this.minY = minY; this.minZ = minZ;
    this.maxX = maxX; this.maxY = maxY; this.maxZ = maxZ;
  }

  insert(p: Particle, depth = 0): void {
    this.count++;
    this.cx = (this.cx * (this.count - 1) + p.x) / this.count;
    this.cy = (this.cy * (this.count - 1) + p.y) / this.count;
    this.cz = (this.cz * (this.count - 1) + p.z) / this.count;
    this.totalCharge += p.charge;

    if (this.count === 1) {
      this.particle = p;
      return;
    }

    if (this.count === 2 && this.particle !== null) {
      const existing = this.particle;
      this.particle = null;
      this._pushDown(existing, depth + 1);
    }

    this._pushDown(p, depth + 1);
  }

  private _childIndex(p: Particle): number {
    const mx = (this.minX + this.maxX) * 0.5;
    const my = (this.minY + this.maxY) * 0.5;
    const mz = (this.minZ + this.maxZ) * 0.5;
    return (p.x >= mx ? 1 : 0) | (p.y >= my ? 2 : 0) | (p.z >= mz ? 4 : 0);
  }

  private _pushDown(p: Particle, depth: number): void {
    if (depth > 48) return; // guard against coincident particles
    const idx = this._childIndex(p);
    if (!this.children[idx]) {
      const mx = (this.minX + this.maxX) * 0.5;
      const my = (this.minY + this.maxY) * 0.5;
      const mz = (this.minZ + this.maxZ) * 0.5;
      this.children[idx] = new OctreeNode(
        idx & 1 ? mx : this.minX, idx & 2 ? my : this.minY, idx & 4 ? mz : this.minZ,
        idx & 1 ? this.maxX : mx, idx & 2 ? this.maxY : my, idx & 4 ? this.maxZ : mz,
      );
    }
    this.children[idx]!.insert(p, depth);
  }

  computeForce(
    px: number, py: number, pz: number, q: number,
    theta: number, soft2: number, K: number,
  ): [number, number, number] {
    if (this.count === 0) return [0, 0, 0];

    const dx = px - this.cx;
    const dy = py - this.cy;
    const dz = pz - this.cz;
    const r2 = dx*dx + dy*dy + dz*dz;

    if (this.count === 1) {
      if (r2 < 1e-12) return [0, 0, 0]; // self
      const r2s = r2 + soft2;
      const r   = Math.sqrt(r2s);
      const f   = K * q * this.totalCharge / r2s;
      return [f*dx/r, f*dy/r, f*dz/r];
    }

    const size = this.maxX - this.minX;
    const r    = Math.sqrt(r2 + soft2);
    if (size / r < theta) {
      const r2s = r2 + soft2;
      const rs  = Math.sqrt(r2s);
      const f   = K * q * this.totalCharge / r2s;
      return [f*dx/rs, f*dy/rs, f*dz/rs];
    }

    let fx = 0, fy = 0, fz = 0;
    for (let i = 0; i < 8; i++) {
      if (this.children[i]) {
        const [cfx, cfy, cfz] = this.children[i]!.computeForce(px, py, pz, q, theta, soft2, K);
        fx += cfx; fy += cfy; fz += cfz;
      }
    }
    return [fx, fy, fz];
  }
}

/**
 * posData: Float32Array of SIZE*SIZE*4 (x,y,z,charge per texel)
 * velData: Float32Array of SIZE*SIZE*4 (vx,vy,vz,mass per texel)
 * Returns: forces Float32Array of same layout (fx,fy,fz,0)
 */
export function computeBarnesHutForces(
  posData: Float32Array,
  velData: Float32Array,
  bound: number,
  theta: number,
  softening: number,
  K: number,
): Float32Array {
  const total  = posData.length / 4;
  const forces = new Float32Array(total * 4);
  const soft2  = softening * softening;

  const root = new OctreeNode(-bound, -bound, -bound, bound, bound, bound);

  for (let i = 0; i < total; i++) {
    if (velData[i*4+3] <= 0) continue;
    root.insert({
      x: posData[i*4], y: posData[i*4+1], z: posData[i*4+2],
      charge: posData[i*4+3],
    });
  }

  for (let i = 0; i < total; i++) {
    if (velData[i*4+3] <= 0) continue;
    const [fx, fy, fz] = root.computeForce(
      posData[i*4], posData[i*4+1], posData[i*4+2],
      posData[i*4+3], theta, soft2, K,
    );
    forces[i*4] = fx; forces[i*4+1] = fy; forces[i*4+2] = fz;
  }

  return forces;
}
