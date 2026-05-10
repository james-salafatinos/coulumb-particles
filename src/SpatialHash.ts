// ============================================================
// CPU-side spatial hash grid builder
// ============================================================
// Reads particle positions from a Float32Array, assigns each to a
// grid cell, sorts by cell, and produces two textures:
//
//   gridTex:        each texel = (particleIndex, cellId, 0, 0)
//                   sorted by cellId so same-cell particles are contiguous
//
//   cellOffsetsTex: texel at 1D index = cellId stores (startIndex, count, 0, 0)
//
// These are uploaded as DataTextures and sampled by the spatial hash
// velocity shader on GPU.
//
// This runs on CPU each frame, but it's O(n) — just bin + count sort.
// No tree, no allocations per particle, no recursion.
// ============================================================

export class SpatialHashBuilder {
  private gridDim: number;
  private cellSize: number;

  // Pre-allocated buffers (no GC pressure)
  private cellIds: Int32Array;
  private indices: Int32Array;
  private cellCounts: Int32Array;
  private cellStarts: Int32Array;
  private totalCells: number;

  // Output buffers — pre-allocated, reused every frame
  gridData: Float32Array;
  cellOffsetsData: Float32Array;
  texSize: number;

  constructor(
    private particleCount: number,
    private textureSide: number,  // same as TEXTURE_SIZE for the grid tex
  ) {
    this.gridDim = 16;
    this.cellSize = 10;
    this.totalCells = this.gridDim ** 3;
    this.texSize = textureSide;

    // Particle-count sized
    this.cellIds = new Int32Array(particleCount);
    this.indices = new Int32Array(particleCount);

    // Cell-count sized
    this.cellCounts = new Int32Array(this.totalCells);
    this.cellStarts = new Int32Array(this.totalCells);

    // Texture data: textureSide² * 4 channels
    const texels = textureSide * textureSide;
    this.gridData = new Float32Array(texels * 4);
    this.cellOffsetsData = new Float32Array(texels * 4);
  }

  /** Call when cellSize or gridDim changes */
  resize(gridDim: number, cellSize: number) {
    this.gridDim = gridDim;
    this.cellSize = cellSize;
    const newTotal = gridDim ** 3;
    if (newTotal !== this.totalCells) {
      this.totalCells = newTotal;
      this.cellCounts = new Int32Array(newTotal);
      this.cellStarts = new Int32Array(newTotal);
    }
  }

  /** Build grid from position data. posData is SIZE*SIZE*4 float array. */
  build(posData: Float32Array): void {
    const { particleCount, gridDim, cellSize, totalCells } = this;
    const halfRange = cellSize * gridDim * 0.5;

    // Zero counts
    this.cellCounts.fill(0);

    // 1. Assign cell IDs
    for (let i = 0; i < particleCount; i++) {
      const idx = i * 4;
      let cx = Math.floor((posData[idx]     + halfRange) / cellSize);
      let cy = Math.floor((posData[idx + 1] + halfRange) / cellSize);
      let cz = Math.floor((posData[idx + 2] + halfRange) / cellSize);
      cx = Math.max(0, Math.min(gridDim - 1, cx));
      cy = Math.max(0, Math.min(gridDim - 1, cy));
      cz = Math.max(0, Math.min(gridDim - 1, cz));
      const cellId = cx + cy * gridDim + cz * gridDim * gridDim;
      this.cellIds[i] = cellId;
      this.cellCounts[cellId]++;
    }

    // 2. Prefix sum → cell starts
    let sum = 0;
    for (let c = 0; c < totalCells; c++) {
      this.cellStarts[c] = sum;
      sum += this.cellCounts[c];
    }

    // 3. Scatter particles into sorted order (counting sort)
    // Reuse cellCounts as insertion cursor
    const cursor = this.cellCounts;
    cursor.fill(0);

    for (let i = 0; i < particleCount; i++) {
      const cellId = this.cellIds[i];
      const slot = this.cellStarts[cellId] + cursor[cellId];
      this.indices[slot] = i;
      cursor[cellId]++;
    }

    // 4. Write grid texture: each texel = (particleIndex, cellId, 0, 0)
    for (let s = 0; s < particleCount; s++) {
      const t = s * 4;
      this.gridData[t]     = this.indices[s]; // particle index
      this.gridData[t + 1] = this.cellIds[this.indices[s]]; // cell id
      this.gridData[t + 2] = 0;
      this.gridData[t + 3] = 0;
    }
    // Zero remaining texels
    const texels = this.texSize * this.texSize;
    for (let s = particleCount; s < texels; s++) {
      const t = s * 4;
      this.gridData[t] = this.gridData[t+1] = this.gridData[t+2] = this.gridData[t+3] = 0;
    }

    // 5. Write cell offsets texture: texel at cellId = (start, count, 0, 0)
    this.cellOffsetsData.fill(0);
    for (let c = 0; c < totalCells; c++) {
      const t = c * 4;
      this.cellOffsetsData[t]     = this.cellStarts[c];
      this.cellOffsetsData[t + 1] = this.cellCounts[c]; // cursor was reused, so re-derive
    }
    // Re-derive counts from starts
    for (let c = 0; c < totalCells - 1; c++) {
      this.cellOffsetsData[c * 4 + 1] = this.cellStarts[c + 1] - this.cellStarts[c];
    }
    this.cellOffsetsData[(totalCells - 1) * 4 + 1] = particleCount - this.cellStarts[totalCells - 1];
  }
}
