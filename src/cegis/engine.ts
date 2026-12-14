import { width } from '../math/interval.ts';
import {
  ReLUMLP,
  type AdamState,
  type LossBreakdown,
  type LossConfig,
  type TrainingDataset,
} from '../ml/mlp.ts';
import {
  containsPoint,
  regionBounds,
  type BenchmarkSpec,
  type Box2D,
  type Region2D,
} from '../systems/benchmarks.ts';
import {
  verifyCertificateIBP,
  type ConditionStatus,
  type Counterexample,
  type VerificationReport,
} from '../verifier/ibpVerifier.ts';

export interface CEGISHyperparams {
  hidden1: number;
  hidden2: number;
  l1Decay: number;
  learningRate: number;
  maxDepth: number;
  initialGrid: number;
  epochsPerRound: number;
  maxCexPerRound: number;
  seed: number;
}

export const DEFAULT_CEGIS_HYPERPARAMS: CEGISHyperparams = {
  hidden1: 12,
  hidden2: 12,
  l1Decay: 0.0005,
  learningRate: 0.015,
  maxDepth: 6,
  initialGrid: 16,
  epochsPerRound: 150,
  maxCexPerRound: 32,
  seed: 42,
};

export interface CEGISRoundSummary {
  readonly round: number;
  readonly epochs: number;
  readonly loss: LossBreakdown;
  readonly report: VerificationReport;
  readonly cexAdded: number;
  readonly bufferCounts: {
    init: number;
    unsafe: number;
    domain: number;
  };
  readonly roundElapsedMs: number;
}

function halton(index: number, base: number): number {
  let f = 1;
  let r = 0;
  let i = index;
  while (i > 0) {
    f = f / base;
    r += f * (i % base);
    i = Math.floor(i / base);
  }
  return r;
}

function sampleRegionPoints(region: Region2D, count: number, offsetIndex = 1): Array<[number, number]> {
  const bounds = regionBounds(region);
  const w = width(bounds[0]);
  const h = width(bounds[1]);
  const pts: Array<[number, number]> = [];

  if (region.kind === 'box') {
    const x0 = region.x.lo;
    const x1 = region.x.hi;
    const y0 = region.y.lo;
    const y1 = region.y.hi;
    const xm = 0.5 * (x0 + x1);
    const ym = 0.5 * (y0 + y1);
    pts.push(
      [x0, y0],
      [x1, y0],
      [x0, y1],
      [x1, y1],
      [xm, ym],
      [xm, y0],
      [xm, y1],
      [x0, ym],
      [x1, ym]
    );
  } else {
    const r = Math.sqrt(region.radiusSq);
    pts.push(
      [region.cx, region.cy],
      [region.cx + r, region.cy],
      [region.cx - r, region.cy],
      [region.cx, region.cy + r],
      [region.cx, region.cy - r]
    );
  }

  let k = offsetIndex;
  let attempts = 0;
  while (pts.length < count && attempts < count * 20) {
    const u = halton(k, 2);
    const v = halton(k, 3);
    k++;
    attempts++;
    const x = bounds[0].lo + u * w;
    const y = bounds[1].lo + v * h;
    if (containsPoint(region, x, y)) {
      pts.push([x, y]);
    }
  }
  return pts;
}

function sampleDomainPoints(
  spec: BenchmarkSpec,
  count: number
): Array<[number, number]> {
  const [dx, dy] = spec.domain;
  const w = width(dx);
  const h = width(dy);
  const pts: Array<[number, number]> = [];

  const candidates: Array<[number, number]> = [
    [dx.lo, dy.lo],
    [dx.hi, dy.lo],
    [dx.lo, dy.hi],
    [dx.hi, dy.hi],
    [0.5 * (dx.lo + dx.hi), 0.5 * (dy.lo + dy.hi)],
  ];
  for (const [px, py] of candidates) {
    if (spec.mode === 'supermartingale') {
      if (spec.targetSet && containsPoint(spec.targetSet, px, py)) continue;
      if (containsPoint(spec.unsafeSet, px, py)) continue;
    }
    pts.push([px, py]);
  }

  let k = 1;
  let attempts = 0;
  while (pts.length < count && attempts < count * 10) {
    const u = halton(k, 2);
    const v = halton(k, 3);
    k++;
    attempts++;
    const x = dx.lo + u * w;
    const y = dy.lo + v * h;
    if (spec.mode === 'supermartingale') {
      if (spec.targetSet && containsPoint(spec.targetSet, x, y)) continue;
      if (containsPoint(spec.unsafeSet, x, y)) continue;
    }
    pts.push([x, y]);
  }
  return pts;
}

interface BufferedPoint {
  x: number;
  y: number;
  weight: number;
}

export class CEGISEngine {
  public spec: BenchmarkSpec;
  public params: CEGISHyperparams;
  public mlp: ReLUMLP;
  private adam: AdamState;

  public round = 0;
  public lastReport: VerificationReport | null = null;
  public lastLoss: LossBreakdown | null = null;
  public status: ConditionStatus | 'INITIALIZED' = 'INITIALIZED';

  private initBuffer: BufferedPoint[] = [];
  private unsafeBuffer: BufferedPoint[] = [];
  private targetBuffer: BufferedPoint[] = [];
  private domainBuffer: BufferedPoint[] = [];

  private readonly maxBufferSize = 1400;

  constructor(spec: BenchmarkSpec, params: CEGISHyperparams) {
    this.spec = spec;
    this.params = { ...params };
    this.mlp = new ReLUMLP({
      hidden1: params.hidden1,
      hidden2: params.hidden2,
      seed: params.seed,
    });
    this.adam = this.mlp.createAdamState();
    this.seedInitialBuffers();
  }

  private seedInitialBuffers(): void {
    this.initBuffer = sampleRegionPoints(this.spec.initSet, 100, 1).map(([x, y]) => ({
      x,
      y,
      weight: 1.0,
    }));
    this.unsafeBuffer = sampleRegionPoints(this.spec.unsafeSet, 100, 500).map(([x, y]) => ({
      x,
      y,
      weight: 1.0,
    }));
    this.targetBuffer = this.spec.targetSet
      ? sampleRegionPoints(this.spec.targetSet, 64, 900).map(([x, y]) => ({
          x,
          y,
          weight: 1.0,
        }))
      : [];
    this.domainBuffer = sampleDomainPoints(this.spec, 260).map(([x, y]) => ({
      x,
      y,
      weight: 1.0,
    }));
  }

  private buildDataset(): TrainingDataset {
    const nInit = this.initBuffer.length;
    const initPoints = new Float64Array(nInit * 2);
    const initWeights = new Float64Array(nInit);
    for (let i = 0; i < nInit; i++) {
      initPoints[i * 2] = this.initBuffer[i].x;
      initPoints[i * 2 + 1] = this.initBuffer[i].y;
      initWeights[i] = this.initBuffer[i].weight;
    }

    const nUnsafe = this.unsafeBuffer.length;
    const unsafePoints = new Float64Array(nUnsafe * 2);
    const unsafeWeights = new Float64Array(nUnsafe);
    for (let i = 0; i < nUnsafe; i++) {
      unsafePoints[i * 2] = this.unsafeBuffer[i].x;
      unsafePoints[i * 2 + 1] = this.unsafeBuffer[i].y;
      unsafeWeights[i] = this.unsafeBuffer[i].weight;
    }

    const nTarget = this.targetBuffer.length;
    const targetPoints = new Float64Array(nTarget * 2);
    const targetWeights = new Float64Array(nTarget);
    for (let i = 0; i < nTarget; i++) {
      targetPoints[i * 2] = this.targetBuffer[i].x;
      targetPoints[i * 2 + 1] = this.targetBuffer[i].y;
      targetWeights[i] = this.targetBuffer[i].weight;
    }

    const nDom = this.domainBuffer.length;
    const domainPoints = new Float64Array(nDom * 2);
    const domainNext1Points = new Float64Array(nDom * 2);
    const domainNext2Points =
      this.spec.branches.length > 1 ? new Float64Array(nDom * 2) : undefined;
    const domainWeights = new Float64Array(nDom);

    const b1 = this.spec.branches[0];
    const b2 = this.spec.branches[1];

    for (let i = 0; i < nDom; i++) {
      const x = this.domainBuffer[i].x;
      const y = this.domainBuffer[i].y;
      domainPoints[i * 2] = x;
      domainPoints[i * 2 + 1] = y;
      const [nx1, ny1] = b1.stepConcrete(x, y);
      domainNext1Points[i * 2] = nx1;
      domainNext1Points[i * 2 + 1] = ny1;
      if (domainNext2Points && b2) {
        const [nx2, ny2] = b2.stepConcrete(x, y);
        domainNext2Points[i * 2] = nx2;
        domainNext2Points[i * 2 + 1] = ny2;
      }
      domainWeights[i] = this.domainBuffer[i].weight;
    }

    return {
      initPoints,
      initWeights,
      unsafePoints,
      unsafeWeights,
      targetPoints,
      targetWeights,
      domainPoints,
      domainNext1Points,
      domainNext2Points,
      domainWeights,
    };
  }

  private getLossConfig(): LossConfig {
    const lrDecay = this.params.learningRate / (1 + 0.05 * Math.max(0, this.round - 1));
    if (this.spec.mode === 'invariant') {
      return {
        mode: 'invariant',
        initUpperBound: this.spec.initUpperBound,
        unsafeLowerBound: this.spec.unsafeLowerBound,
        margin: 0.08,
        epsilon: 0,
        p1: 1.0,
        p2: 0.0,
        inductiveGate: 0.04,
        inductiveMargin: 0.02,
        l1Decay: this.params.l1Decay,
        learningRate: lrDecay,
        wInit: 4.5,
        wUnsafe: 4.5,
        wInductive: 5.0,
      };
    }

    return {
      mode: 'supermartingale',
      initUpperBound: this.spec.initUpperBound,
      unsafeLowerBound: this.spec.unsafeLowerBound,
      margin: 0.04,
      epsilon: this.spec.epsilon,
      p1: this.spec.branches[0].probability,
      p2: this.spec.branches[1].probability,
      inductiveGate: 0,
      inductiveMargin: 0,
      l1Decay: this.params.l1Decay,
      learningRate: lrDecay,
      wInit: 5.0,
      wUnsafe: 5.0,
      wInductive: 8.0,
      wNonNeg: 5.0,
      wTarget: 2.0,
    };
  }

  private selectWorstCounterexamples(
    cexList: readonly Counterexample[],
    limit: number
  ): Counterexample[] {
    const sorted = [...cexList].sort((a, b) => b.violation - a.violation);
    const chosen: Counterexample[] = [];
    const minDistSq = 0.03 * 0.03;

    for (const c of sorted) {
      let tooClose = false;
      for (const prev of chosen) {
        if (prev.kind === c.kind) {
          const dx = prev.x - c.x;
          const dy = prev.y - c.y;
          if (dx * dx + dy * dy < minDistSq) {
            tooClose = true;
            break;
          }
        }
      }
      if (!tooClose) {
        chosen.push(c);
        if (chosen.length >= limit) break;
      }
    }
    return chosen;
  }

  private pushBuffered(buf: BufferedPoint[], pt: BufferedPoint): void {
    buf.push(pt);
    if (buf.length > this.maxBufferSize) {
      // Retain seeded boundary samples at the front of the buffer
      const anchorOffset = Math.min(100, Math.floor(this.maxBufferSize * 0.3));
      buf.splice(anchorOffset, buf.length - this.maxBufferSize);
    }
  }

  private injectCounterexamples(report: VerificationReport): number {
    const selected = this.selectWorstCounterexamples(
      report.counterexamples,
      this.params.maxCexPerRound
    );
    const wCex = 5.0;
    let added = 0;

    for (const c of selected) {
      if (c.kind === 'init') {
        this.pushBuffered(this.initBuffer, { x: c.x, y: c.y, weight: wCex });
        added++;
      } else if (c.kind === 'unsafe') {
        this.pushBuffered(this.unsafeBuffer, { x: c.x, y: c.y, weight: wCex });
        added++;
      } else {
        this.pushBuffered(this.domainBuffer, { x: c.x, y: c.y, weight: wCex });
        added++;
      }
    }

    if (added === 0 && report.undecidedCells.length > 0) {
      const step = Math.max(1, Math.floor(report.undecidedCells.length / this.params.maxCexPerRound));
      for (
        let i = 0;
        i < report.undecidedCells.length && added < this.params.maxCexPerRound;
        i += step
      ) {
        const cell = report.undecidedCells[i];
        const mx = 0.5 * (cell.box[0].lo + cell.box[0].hi);
        const my = 0.5 * (cell.box[1].lo + cell.box[1].hi);
        if (containsPoint(this.spec.initSet, mx, my)) {
          this.pushBuffered(this.initBuffer, { x: mx, y: my, weight: 3.0 });
        } else if (containsPoint(this.spec.unsafeSet, mx, my)) {
          this.pushBuffered(this.unsafeBuffer, { x: mx, y: my, weight: 3.0 });
        } else if (
          this.spec.mode !== 'supermartingale' ||
          (!this.spec.targetSet || !containsPoint(this.spec.targetSet, mx, my))
        ) {
          this.pushBuffered(this.domainBuffer, { x: mx, y: my, weight: 3.0 });
        }
        added++;
      }
    }

    return added;
  }

  public stepRound(): CEGISRoundSummary {
    const t0 = performance.now();
    this.round += 1;

    const dataset = this.buildDataset();
    const lossConfig = this.getLossConfig();
    let loss: LossBreakdown = { total: 0, init: 0, unsafe: 0, inductive: 0, nonNeg: 0, l1: 0 };

    for (let epoch = 0; epoch < this.params.epochsPerRound; epoch++) {
      loss = this.mlp.trainStep(dataset, lossConfig, this.adam);
    }

    const report = verifyCertificateIBP(this.mlp, this.spec, {
      initialGrid: this.params.initialGrid,
      maxDepth: this.params.maxDepth,
    });

    let cexAdded = 0;
    if (report.status !== 'VERIFIED') {
      cexAdded = this.injectCounterexamples(report);
    }

    this.lastReport = report;
    this.lastLoss = loss;
    this.status = report.status;

    const roundElapsedMs = performance.now() - t0;

    return {
      round: this.round,
      epochs: this.params.epochsPerRound,
      loss,
      report,
      cexAdded,
      bufferCounts: {
        init: this.initBuffer.length,
        unsafe: this.unsafeBuffer.length,
        domain: this.domainBuffer.length,
      },
      roundElapsedMs,
    };
  }

  public verifyOnly(): VerificationReport {
    const report = verifyCertificateIBP(this.mlp, this.spec, {
      initialGrid: this.params.initialGrid,
      maxDepth: this.params.maxDepth,
    });
    this.lastReport = report;
    this.status = report.status;
    return report;
  }

  public getDomain(): Box2D {
    return this.spec.domain;
  }
}
