export interface Interval {
  readonly lo: number;
  readonly hi: number;
}

const EPS = Number.EPSILON;

export function roundDown(x: number): number {
  if (!Number.isFinite(x) || x === 0) return x;
  return x - Math.abs(x) * (2 * EPS);
}

export function roundUp(x: number): number {
  if (!Number.isFinite(x) || x === 0) return x;
  return x + Math.abs(x) * (2 * EPS);
}

export function interval(lo: number, hi: number = lo): Interval {
  if (lo > hi) {
    return { lo: hi, hi: lo };
  }
  return { lo, hi };
}

export function outwardInterval(lo: number, hi: number): Interval {
  const rLo = roundDown(lo);
  const rHi = roundUp(hi);
  return { lo: Math.min(rLo, rHi), hi: Math.max(rLo, rHi) };
}

export function add(a: Interval, b: Interval): Interval {
  return outwardInterval(a.lo + b.lo, a.hi + b.hi);
}

export function sub(a: Interval, b: Interval): Interval {
  return outwardInterval(a.lo - b.hi, a.hi - b.lo);
}

export function scale(c: number, a: Interval): Interval {
  if (c === 0) return { lo: 0, hi: 0 };
  if (c > 0) {
    return outwardInterval(c * a.lo, c * a.hi);
  }
  return outwardInterval(c * a.hi, c * a.lo);
}

export function mul(a: Interval, b: Interval): Interval {
  const p1 = a.lo * b.lo;
  const p2 = a.lo * b.hi;
  const p3 = a.hi * b.lo;
  const p4 = a.hi * b.hi;
  const lo = Math.min(p1, p2, p3, p4);
  const hi = Math.max(p1, p2, p3, p4);
  return outwardInterval(lo, hi);
}

export function sqr(a: Interval): Interval {
  const lo2 = a.lo * a.lo;
  const hi2 = a.hi * a.hi;
  if (a.lo <= 0 && a.hi >= 0) {
    return { lo: 0, hi: roundUp(Math.max(lo2, hi2)) };
  }
  return outwardInterval(Math.min(lo2, hi2), Math.max(lo2, hi2));
}

export function pow3(a: Interval): Interval {
  return outwardInterval(a.lo * a.lo * a.lo, a.hi * a.hi * a.hi);
}

export function relu(a: Interval): Interval {
  return {
    lo: Math.max(0, a.lo),
    hi: Math.max(0, a.hi),
  };
}

export function containsZero(a: Interval): boolean {
  return a.lo <= 0 && a.hi >= 0;
}

export function contains(a: Interval, x: number): boolean {
  return x >= a.lo && x <= a.hi;
}

export function midpoint(a: Interval): number {
  return 0.5 * (a.lo + a.hi);
}

export function width(a: Interval): number {
  return a.hi - a.lo;
}

export function intersects(a: Interval, b: Interval): boolean {
  return a.lo <= b.hi && a.hi >= b.lo;
}

export function isSubsetOf(a: Interval, b: Interval): boolean {
  return a.lo >= b.lo && a.hi <= b.hi;
}

export function affine(
  W: Float64Array,
  b: Float64Array,
  outDim: number,
  inDim: number,
  x: readonly Interval[]
): Interval[] {
  const out: Interval[] = new Array(outDim);
  const errorFactor = (inDim + 2) * EPS;

  for (let i = 0; i < outDim; i++) {
    let lo = b[i];
    let hi = b[i];
    let absSum = Math.abs(b[i]);
    const rowOffset = i * inDim;

    for (let j = 0; j < inDim; j++) {
      const w = W[rowOffset + j];
      const xj = x[j];
      if (w >= 0) {
        lo += w * xj.lo;
        hi += w * xj.hi;
      } else {
        lo += w * xj.hi;
        hi += w * xj.lo;
      }
      absSum += Math.abs(w) * Math.max(Math.abs(xj.lo), Math.abs(xj.hi));
    }

    const radErr = absSum * errorFactor;
    out[i] = {
      lo: lo - radErr,
      hi: hi + radErr,
    };
  }

  return out;
}

export function affineInto(
  W: Float64Array,
  b: Float64Array,
  outDim: number,
  inDim: number,
  xLo: Float64Array,
  xHi: Float64Array,
  outLo: Float64Array,
  outHi: Float64Array
): void {
  const errorFactor = (inDim + 2) * EPS;

  for (let i = 0; i < outDim; i++) {
    let lo = b[i];
    let hi = b[i];
    let absSum = Math.abs(b[i]);
    const rowOffset = i * inDim;

    for (let j = 0; j < inDim; j++) {
      const w = W[rowOffset + j];
      const xjLo = xLo[j];
      const xjHi = xHi[j];
      if (w >= 0) {
        lo += w * xjLo;
        hi += w * xjHi;
      } else {
        lo += w * xjHi;
        hi += w * xjLo;
      }
      absSum += Math.abs(w) * Math.max(Math.abs(xjLo), Math.abs(xjHi));
    }

    const radErr = absSum * errorFactor;
    outLo[i] = lo - radErr;
    outHi[i] = hi + radErr;
  }
}
