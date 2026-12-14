import { affineInto, type Interval } from '../math/interval.ts';

export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function nextGaussian(rng: () => number): number {
  let u1 = rng();
  while (u1 <= 1e-12) u1 = rng();
  const u2 = rng();
  return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
}

export interface MLPConfig {
  hidden1: number;
  hidden2: number;
  seed: number;
}

export interface LossConfig {
  mode: 'invariant' | 'supermartingale';
  initUpperBound: number;
  unsafeLowerBound: number;
  margin: number;
  epsilon: number;
  p1: number;
  p2: number;
  inductiveGate: number;
  inductiveMargin: number;
  l1Decay: number;
  learningRate: number;
  wInit?: number;
  wUnsafe?: number;
  wInductive?: number;
  wNonNeg?: number;
  wTarget?: number;
}

export interface TrainingDataset {
  initPoints: Float64Array;
  initWeights: Float64Array;
  unsafePoints: Float64Array;
  unsafeWeights: Float64Array;
  targetPoints: Float64Array;
  targetWeights: Float64Array;
  domainPoints: Float64Array;
  domainNext1Points: Float64Array;
  domainNext2Points?: Float64Array;
  domainWeights: Float64Array;
}

export interface LossBreakdown {
  total: number;
  init: number;
  unsafe: number;
  inductive: number;
  nonNeg: number;
  l1: number;
}

export interface AdamState {
  step: number;
  mW1: Float64Array;
  vW1: Float64Array;
  mb1: Float64Array;
  vb1: Float64Array;
  mW2: Float64Array;
  vW2: Float64Array;
  mb2: Float64Array;
  vb2: Float64Array;
  mW3: Float64Array;
  vW3: Float64Array;
  mb3: Float64Array;
  vb3: Float64Array;
}

export interface LayerSparsityStats {
  name: string;
  shape: string;
  total: number;
  active: number;
  pruned: number;
  l1Norm: number;
  maxAbs: number;
}

export interface NetworkSparsitySummary {
  totalParams: number;
  activeParams: number;
  prunedParams: number;
  sparsityRatio: number;
  layers: LayerSparsityStats[];
}

export class ReLUMLP {
  public readonly inDim = 2;
  public readonly hidden1: number;
  public readonly hidden2: number;
  public readonly outDim = 1;
  public readonly seed: number;

  public readonly W1: Float64Array;
  public readonly b1: Float64Array;
  public readonly W2: Float64Array;
  public readonly b2: Float64Array;
  public readonly W3: Float64Array;
  public readonly b3: Float64Array;

  private lastX0 = 0;
  private lastX1 = 0;
  private readonly z1: Float64Array;
  private readonly a1: Float64Array;
  private readonly z2: Float64Array;
  private readonly a2: Float64Array;
  private lastOut = 0;

  private readonly gW1: Float64Array;
  private readonly gb1: Float64Array;
  private readonly gW2: Float64Array;
  private readonly gb2: Float64Array;
  private readonly gW3: Float64Array;
  private readonly gb3: Float64Array;

  private readonly dZ2: Float64Array;
  private readonly dZ1: Float64Array;

  private readonly xLo = new Float64Array(2);
  private readonly xHi = new Float64Array(2);
  private readonly z1Lo: Float64Array;
  private readonly z1Hi: Float64Array;
  private readonly a1Lo: Float64Array;
  private readonly a1Hi: Float64Array;
  private readonly z2Lo: Float64Array;
  private readonly z2Hi: Float64Array;
  private readonly a2Lo: Float64Array;
  private readonly a2Hi: Float64Array;
  private readonly outLo = new Float64Array(1);
  private readonly outHi = new Float64Array(1);

  constructor(config: MLPConfig) {
    this.hidden1 = config.hidden1;
    this.hidden2 = config.hidden2;
    this.seed = config.seed;

    this.W1 = new Float64Array(this.hidden1 * 2);
    this.b1 = new Float64Array(this.hidden1);
    this.W2 = new Float64Array(this.hidden2 * this.hidden1);
    this.b2 = new Float64Array(this.hidden2);
    this.W3 = new Float64Array(this.hidden2);
    this.b3 = new Float64Array(1);

    this.z1 = new Float64Array(this.hidden1);
    this.a1 = new Float64Array(this.hidden1);
    this.z2 = new Float64Array(this.hidden2);
    this.a2 = new Float64Array(this.hidden2);

    this.gW1 = new Float64Array(this.W1.length);
    this.gb1 = new Float64Array(this.b1.length);
    this.gW2 = new Float64Array(this.W2.length);
    this.gb2 = new Float64Array(this.b2.length);
    this.gW3 = new Float64Array(this.W3.length);
    this.gb3 = new Float64Array(this.b3.length);

    this.dZ2 = new Float64Array(this.hidden2);
    this.dZ1 = new Float64Array(this.hidden1);

    this.z1Lo = new Float64Array(this.hidden1);
    this.z1Hi = new Float64Array(this.hidden1);
    this.a1Lo = new Float64Array(this.hidden1);
    this.a1Hi = new Float64Array(this.hidden1);
    this.z2Lo = new Float64Array(this.hidden2);
    this.z2Hi = new Float64Array(this.hidden2);
    this.a2Lo = new Float64Array(this.hidden2);
    this.a2Hi = new Float64Array(this.hidden2);

    this.initParameters();
  }

  private initParameters(): void {
    const rng = mulberry32(this.seed);
    const s1 = Math.sqrt(2.0 / 2.0);
    for (let i = 0; i < this.W1.length; i++) {
      this.W1[i] = nextGaussian(rng) * s1;
    }
    for (let i = 0; i < this.b1.length; i++) {
      this.b1[i] = (rng() - 0.5) * 0.2;
    }

    const s2 = Math.sqrt(2.0 / this.hidden1);
    for (let i = 0; i < this.W2.length; i++) {
      this.W2[i] = nextGaussian(rng) * s2;
    }
    for (let i = 0; i < this.b2.length; i++) {
      this.b2[i] = (rng() - 0.5) * 0.1;
    }

    const s3 = Math.sqrt(1.0 / this.hidden2);
    for (let i = 0; i < this.W3.length; i++) {
      this.W3[i] = nextGaussian(rng) * s3;
    }
    this.b3[0] = 0.0;
  }

  public createAdamState(): AdamState {
    return {
      step: 0,
      mW1: new Float64Array(this.W1.length),
      vW1: new Float64Array(this.W1.length),
      mb1: new Float64Array(this.b1.length),
      vb1: new Float64Array(this.b1.length),
      mW2: new Float64Array(this.W2.length),
      vW2: new Float64Array(this.W2.length),
      mb2: new Float64Array(this.b2.length),
      vb2: new Float64Array(this.b2.length),
      mW3: new Float64Array(this.W3.length),
      vW3: new Float64Array(this.W3.length),
      mb3: new Float64Array(1),
      vb3: new Float64Array(1),
    };
  }

  public forward(x: readonly [number, number]): number {
    const x0 = x[0];
    const x1 = x[1];
    this.lastX0 = x0;
    this.lastX1 = x1;

    const h1 = this.hidden1;
    const h2 = this.hidden2;

    for (let i = 0; i < h1; i++) {
      const z = this.W1[i * 2] * x0 + this.W1[i * 2 + 1] * x1 + this.b1[i];
      this.z1[i] = z;
      this.a1[i] = z > 0 ? z : 0;
    }

    for (let i = 0; i < h2; i++) {
      let z = this.b2[i];
      const row = i * h1;
      for (let j = 0; j < h1; j++) {
        z += this.W2[row + j] * this.a1[j];
      }
      this.z2[i] = z;
      this.a2[i] = z > 0 ? z : 0;
    }

    let out = this.b3[0];
    for (let j = 0; j < h2; j++) {
      out += this.W3[j] * this.a2[j];
    }
    this.lastOut = out;
    return out;
  }

  public forwardInterval(box: readonly [Interval, Interval]): Interval {
    this.xLo[0] = box[0].lo;
    this.xLo[1] = box[1].lo;
    this.xHi[0] = box[0].hi;
    this.xHi[1] = box[1].hi;

    const h1 = this.hidden1;
    const h2 = this.hidden2;

    affineInto(this.W1, this.b1, h1, 2, this.xLo, this.xHi, this.z1Lo, this.z1Hi);
    for (let i = 0; i < h1; i++) {
      this.a1Lo[i] = this.z1Lo[i] > 0 ? this.z1Lo[i] : 0;
      this.a1Hi[i] = this.z1Hi[i] > 0 ? this.z1Hi[i] : 0;
    }

    affineInto(this.W2, this.b2, h2, h1, this.a1Lo, this.a1Hi, this.z2Lo, this.z2Hi);
    for (let i = 0; i < h2; i++) {
      this.a2Lo[i] = this.z2Lo[i] > 0 ? this.z2Lo[i] : 0;
      this.a2Hi[i] = this.z2Hi[i] > 0 ? this.z2Hi[i] : 0;
    }

    affineInto(this.W3, this.b3, 1, h2, this.a2Lo, this.a2Hi, this.outLo, this.outHi);

    return { lo: this.outLo[0], hi: this.outHi[0] };
  }

  public inputGradient(x: readonly [number, number]): [number, number] {
    this.forward(x);
    const h1 = this.hidden1;
    const h2 = this.hidden2;

    for (let j = 0; j < h2; j++) {
      this.dZ2[j] = this.z2[j] > 0 ? this.W3[j] : 0;
    }

    for (let i = 0; i < h1; i++) {
      if (this.z1[i] <= 0) {
        this.dZ1[i] = 0;
        continue;
      }
      let sum = 0;
      for (let j = 0; j < h2; j++) {
        sum += this.W2[j * h1 + i] * this.dZ2[j];
      }
      this.dZ1[i] = sum;
    }

    let gx = 0;
    let gy = 0;
    for (let i = 0; i < h1; i++) {
      const dz = this.dZ1[i];
      if (dz !== 0) {
        gx += this.W1[i * 2] * dz;
        gy += this.W1[i * 2 + 1] * dz;
      }
    }
    return [gx, gy];
  }

  private zeroGrads(): void {
    this.gW1.fill(0);
    this.gb1.fill(0);
    this.gW2.fill(0);
    this.gb2.fill(0);
    this.gW3.fill(0);
    this.gb3.fill(0);
  }

  private accumulateBackward(dOut: number): void {
    if (dOut === 0) return;

    const h1 = this.hidden1;
    const h2 = this.hidden2;

    this.gb3[0] += dOut;
    for (let j = 0; j < h2; j++) {
      this.gW3[j] += dOut * this.a2[j];
      this.dZ2[j] = this.z2[j] > 0 ? dOut * this.W3[j] : 0;
    }

    for (let j = 0; j < h2; j++) {
      const dz = this.dZ2[j];
      if (dz === 0) continue;
      this.gb2[j] += dz;
      const row = j * h1;
      for (let i = 0; i < h1; i++) {
        this.gW2[row + i] += dz * this.a1[i];
      }
    }

    for (let i = 0; i < h1; i++) {
      if (this.z1[i] <= 0) continue;
      let sum = 0;
      for (let j = 0; j < h2; j++) {
        sum += this.W2[j * h1 + i] * this.dZ2[j];
      }
      if (sum !== 0) {
        this.gb1[i] += sum;
        this.gW1[i * 2] += sum * this.lastX0;
        this.gW1[i * 2 + 1] += sum * this.lastX1;
      }
    }
  }

  public trainStep(
    dataset: TrainingDataset,
    lossConfig: LossConfig,
    adam: AdamState
  ): LossBreakdown {
    this.zeroGrads();

    const wInit = lossConfig.wInit ?? 4.0;
    const wUnsafe = lossConfig.wUnsafe ?? 4.0;
    const wInductive = lossConfig.wInductive ?? 3.0;
    const wNonNeg = lossConfig.wNonNeg ?? 3.0;
    const wTarget = lossConfig.wTarget ?? 1.0;

    let initLoss = 0;
    let unsafeLoss = 0;
    let inductiveLoss = 0;
    let nonNegLoss = 0;

    const nInit = dataset.initPoints.length >> 1;
    if (nInit > 0) {
      let weightSum = 0;
      for (let i = 0; i < nInit; i++) weightSum += dataset.initWeights[i];
      const invW = weightSum > 0 ? wInit / weightSum : 0;
      const targetUpper = lossConfig.initUpperBound - lossConfig.margin;

      for (let i = 0; i < nInit; i++) {
        const v = this.forward([dataset.initPoints[i * 2], dataset.initPoints[i * 2 + 1]]);
        const viol = v - targetUpper;
        if (viol > 0) {
          const w = dataset.initWeights[i] * invW;
          initLoss += w * viol * viol;
          this.accumulateBackward(2.0 * w * viol);
        }
      }
    }

    const nUnsafe = dataset.unsafePoints.length >> 1;
    if (nUnsafe > 0) {
      let weightSum = 0;
      for (let i = 0; i < nUnsafe; i++) weightSum += dataset.unsafeWeights[i];
      const invW = weightSum > 0 ? wUnsafe / weightSum : 0;
      const targetLower = lossConfig.unsafeLowerBound + lossConfig.margin;

      for (let i = 0; i < nUnsafe; i++) {
        const v = this.forward([dataset.unsafePoints[i * 2], dataset.unsafePoints[i * 2 + 1]]);
        const viol = targetLower - v;
        if (viol > 0) {
          const w = dataset.unsafeWeights[i] * invW;
          unsafeLoss += w * viol * viol;
          this.accumulateBackward(-2.0 * w * viol);
        }
      }
    }

    const nDom = dataset.domainPoints.length >> 1;
    if (nDom > 0) {
      let weightSum = 0;
      for (let i = 0; i < nDom; i++) weightSum += dataset.domainWeights[i];
      const invDom = weightSum > 0 ? 1.0 / weightSum : 0;

      if (lossConfig.mode === 'invariant') {
        const gate = lossConfig.inductiveGate;
        const margin = lossConfig.inductiveMargin;
        const scaleW = wInductive * invDom;

        for (let i = 0; i < nDom; i++) {
          const x0 = dataset.domainPoints[i * 2];
          const x1 = dataset.domainPoints[i * 2 + 1];
          const nx0 = dataset.domainNext1Points[i * 2];
          const nx1 = dataset.domainNext1Points[i * 2 + 1];

          const v = this.forward([x0, x1]);
          const a = gate - v;
          if (a <= 0) continue;

          const vn = this.forward([nx0, nx1]);
          const b = vn + margin;
          const w = dataset.domainWeights[i] * scaleW;

          if (b > 0) {
            if (a < b) {
              inductiveLoss += w * a * a;
              this.forward([x0, x1]);
              this.accumulateBackward(-2.0 * w * a);
            } else {
              inductiveLoss += w * b * b;
              this.accumulateBackward(2.0 * w * b);
            }
          }

          // Cancels vertical bias shift on small-dt systems without fighting the equilibrium V(0) < -0.15
          const diffViol = vn - 0.97 * v + 0.004;
          if (diffViol > 0) {
            const wDiff = w * 1.5;
            inductiveLoss += wDiff * diffViol * diffViol;
            const dDiff = 2.0 * wDiff * diffViol;
            this.forward([nx0, nx1]);
            this.accumulateBackward(dDiff);
            this.forward([x0, x1]);
            this.accumulateBackward(-0.97 * dDiff);
          }
        }
      } else {
        const scaleInd = wInductive * invDom;
        const epsTarget = lossConfig.epsilon * 1.6;
        const p1 = lossConfig.p1;
        const p2 = lossConfig.p2;
        const next2 = dataset.domainNext2Points!;

        for (let i = 0; i < nDom; i++) {
          const x0 = dataset.domainPoints[i * 2];
          const x1 = dataset.domainPoints[i * 2 + 1];
          const f1x = dataset.domainNext1Points[i * 2];
          const f1y = dataset.domainNext1Points[i * 2 + 1];
          const f2x = next2[i * 2];
          const f2y = next2[i * 2 + 1];

          const v = this.forward([x0, x1]);
          const v1 = this.forward([f1x, f1y]);
          const v2 = this.forward([f2x, f2y]);

          const wBase = dataset.domainWeights[i];

          const nonNegViol = 0.015 - v;
          let dLdV = 0;
          if (nonNegViol > 0) {
            const wNN = wBase * wNonNeg * invDom;
            nonNegLoss += wNN * nonNegViol * nonNegViol;
            dLdV += -2.0 * wNN * nonNegViol;
          }

          const expViol = p1 * v1 + p2 * v2 - v + epsTarget;
          if (expViol > 0) {
            const wE = wBase * scaleInd;
            inductiveLoss += wE * expViol * expViol;
            const dE = 2.0 * wE * expViol;
            dLdV += -dE;

            this.accumulateBackward(dE * p2);
            this.forward([f1x, f1y]);
            this.accumulateBackward(dE * p1);
          }

          if (dLdV !== 0) {
            this.forward([x0, x1]);
            this.accumulateBackward(dLdV);
          }
        }

        const nTgt = dataset.targetPoints.length >> 1;
        if (nTgt > 0) {
          let tSum = 0;
          for (let i = 0; i < nTgt; i++) tSum += dataset.targetWeights[i];
          const invT = tSum > 0 ? 1.0 / tSum : 0;
          for (let i = 0; i < nTgt; i++) {
            const v = this.forward([dataset.targetPoints[i * 2], dataset.targetPoints[i * 2 + 1]]);
            let dV = 0;
            const nnT = 0.015 - v;
            if (nnT > 0) {
              const wNN = dataset.targetWeights[i] * wNonNeg * invT;
              nonNegLoss += wNN * nnT * nnT;
              dV += -2.0 * wNN * nnT;
            }
            if (v > 0.05) {
              const violT = v - 0.05;
              const wT = dataset.targetWeights[i] * wTarget * invT;
              initLoss += wT * violT * violT;
              dV += 2.0 * wT * violT;
            }
            if (dV !== 0) this.accumulateBackward(dV);
          }
        }
      }
    }

    const l1 = lossConfig.l1Decay;
    let l1Norm = 0;
    if (l1 > 0) {
      for (let i = 0; i < this.W1.length; i++) {
        const w = this.W1[i];
        l1Norm += Math.abs(w);
        if (w > 0) this.gW1[i] += l1;
        else if (w < 0) this.gW1[i] -= l1;
      }
      for (let i = 0; i < this.W2.length; i++) {
        const w = this.W2[i];
        l1Norm += Math.abs(w);
        if (w > 0) this.gW2[i] += l1;
        else if (w < 0) this.gW2[i] -= l1;
      }
      for (let i = 0; i < this.W3.length; i++) {
        const w = this.W3[i];
        l1Norm += Math.abs(w);
        if (w > 0) this.gW3[i] += l1;
        else if (w < 0) this.gW3[i] -= l1;
      }
    }
    const l1Loss = l1 * l1Norm;

    adam.step += 1;
    const lr = lossConfig.learningRate;
    const beta1 = 0.9;
    const beta2 = 0.999;
    const eps = 1e-8;
    const bc1 = 1.0 - Math.pow(beta1, adam.step);
    const bc2 = 1.0 - Math.pow(beta2, adam.step);
    const proxThresh = l1 > 0 ? lr * l1 * 0.5 : 0;

    this.adamUpdateArray(this.W1, this.gW1, adam.mW1, adam.vW1, lr, beta1, beta2, eps, bc1, bc2, proxThresh);
    this.adamUpdateArray(this.b1, this.gb1, adam.mb1, adam.vb1, lr, beta1, beta2, eps, bc1, bc2, 0);
    this.adamUpdateArray(this.W2, this.gW2, adam.mW2, adam.vW2, lr, beta1, beta2, eps, bc1, bc2, proxThresh);
    this.adamUpdateArray(this.b2, this.gb2, adam.mb2, adam.vb2, lr, beta1, beta2, eps, bc1, bc2, 0);
    this.adamUpdateArray(this.W3, this.gW3, adam.mW3, adam.vW3, lr, beta1, beta2, eps, bc1, bc2, proxThresh);
    this.adamUpdateArray(this.b3, this.gb3, adam.mb3, adam.vb3, lr, beta1, beta2, eps, bc1, bc2, 0);

    const total = initLoss + unsafeLoss + inductiveLoss + nonNegLoss + l1Loss;
    return {
      total,
      init: initLoss,
      unsafe: unsafeLoss,
      inductive: inductiveLoss,
      nonNeg: nonNegLoss,
      l1: l1Loss,
    };
  }

  private adamUpdateArray(
    params: Float64Array,
    grads: Float64Array,
    m: Float64Array,
    v: Float64Array,
    lr: number,
    beta1: number,
    beta2: number,
    eps: number,
    bc1: number,
    bc2: number,
    proxThresh: number
  ): void {
    for (let i = 0; i < params.length; i++) {
      let g = grads[i];
      if (g > 10.0) g = 10.0;
      else if (g < -10.0) g = -10.0;

      const mi = beta1 * m[i] + (1.0 - beta1) * g;
      const vi = beta2 * v[i] + (1.0 - beta2) * g * g;
      m[i] = mi;
      v[i] = vi;

      const mHat = mi / bc1;
      const vHat = vi / bc2;
      let p = params[i] - (lr * mHat) / (Math.sqrt(vHat) + eps);

      if (proxThresh > 0) {
        if (Math.abs(p) <= proxThresh) {
          p = 0;
        }
      }
      params[i] = p;
    }
  }

  public getSparsitySummary(pruneThreshold = 1e-4): NetworkSparsitySummary {
    const inspect = (name: string, shape: string, arr: Float64Array): LayerSparsityStats => {
      let active = 0;
      let l1Norm = 0;
      let maxAbs = 0;
      for (let i = 0; i < arr.length; i++) {
        const a = Math.abs(arr[i]);
        if (a > pruneThreshold) active++;
        l1Norm += a;
        if (a > maxAbs) maxAbs = a;
      }
      return {
        name,
        shape,
        total: arr.length,
        active,
        pruned: arr.length - active,
        l1Norm,
        maxAbs,
      };
    };

    const layers: LayerSparsityStats[] = [
      inspect('W1', `${this.hidden1}x2`, this.W1),
      inspect('b1', `${this.hidden1}x1`, this.b1),
      inspect('W2', `${this.hidden2}x${this.hidden1}`, this.W2),
      inspect('b2', `${this.hidden2}x1`, this.b2),
      inspect('W3', `1x${this.hidden2}`, this.W3),
      inspect('b3', `1x1`, this.b3),
    ];

    let totalParams = 0;
    let activeParams = 0;
    for (const l of layers) {
      totalParams += l.total;
      activeParams += l.active;
    }
    const prunedParams = totalParams - activeParams;
    return {
      totalParams,
      activeParams,
      prunedParams,
      sparsityRatio: totalParams > 0 ? prunedParams / totalParams : 0,
      layers,
    };
  }

  public pruneSmallWeights(threshold = 1e-4): number {
    let pruned = 0;
    const snap = (arr: Float64Array) => {
      for (let i = 0; i < arr.length; i++) {
        if (arr[i] !== 0 && Math.abs(arr[i]) < threshold) {
          arr[i] = 0;
          pruned++;
        }
      }
    };
    snap(this.W1);
    snap(this.W2);
    snap(this.W3);
    return pruned;
  }

  public getLastOutput(): number {
    return this.lastOut;
  }
}
