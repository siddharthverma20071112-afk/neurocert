import React, { useEffect, useRef, useState } from 'react';
import type { ReLUMLP } from '../ml/mlp.ts';
import type { BenchmarkSpec, Region2D } from '../systems/benchmarks.ts';
import type { VerificationReport } from '../verifier/ibpVerifier.ts';

interface PhaseSpaceCanvasProps {
  spec: BenchmarkSpec;
  mlp: ReLUMLP;
  report: VerificationReport | null;
  revision: number;
}

interface HoverReadout {
  x: number;
  y: number;
  v: number;
  gx: number;
  gy: number;
}

function niceTicks(lo: number, hi: number, targetCount = 6): number[] {
  const span = hi - lo;
  if (span <= 0) return [lo];
  const rawStep = span / targetCount;
  const mag = Math.pow(10, Math.floor(Math.log10(rawStep)));
  const norm = rawStep / mag;
  let step = mag;
  if (norm >= 5) step = 5 * mag;
  else if (norm >= 2) step = 2 * mag;
  else if (norm >= 1) step = mag;

  const start = Math.ceil(lo / step - 1e-9) * step;
  const ticks: number[] = [];
  for (let v = start; v <= hi + 1e-9; v += step) {
    ticks.push(Math.abs(v) < 1e-12 ? 0 : Number(v.toFixed(6)));
  }
  return ticks;
}

function drawLevelContour(
  ctx: CanvasRenderingContext2D,
  grid: Float64Array,
  nx: number,
  ny: number,
  level: number,
  xLo: number,
  xHi: number,
  yLo: number,
  yHi: number,
  toPxX: (x: number) => number,
  toPxY: (y: number) => number
): void {
  const dx = (xHi - xLo) / nx;
  const dy = (yHi - yLo) / ny;
  const cols = nx + 1;

  const interp = (v1: number, v2: number): number => {
    const denom = v2 - v1;
    if (Math.abs(denom) < 1e-15) return 0.5;
    const t = (level - v1) / denom;
    return t < 0 ? 0 : t > 1 ? 1 : t;
  };

  ctx.beginPath();
  for (let iy = 0; iy < ny; iy++) {
    const y0 = yLo + iy * dy;
    const y1 = y0 + dy;
    for (let ix = 0; ix < nx; ix++) {
      const x0 = xLo + ix * dx;
      const x1 = x0 + dx;

      const v0 = grid[iy * cols + ix];
      const v1 = grid[iy * cols + (ix + 1)];
      const v2 = grid[(iy + 1) * cols + (ix + 1)];
      const v3 = grid[(iy + 1) * cols + ix];

      let mask = 0;
      if (v0 <= level) mask |= 1;
      if (v1 <= level) mask |= 2;
      if (v2 <= level) mask |= 4;
      if (v3 <= level) mask |= 8;

      if (mask === 0 || mask === 15) continue;

      const eBottom = (): [number, number] => [x0 + interp(v0, v1) * dx, y0];
      const eRight = (): [number, number] => [x1, y0 + interp(v1, v2) * dy];
      const eTop = (): [number, number] => [x0 + interp(v3, v2) * dx, y1];
      const eLeft = (): [number, number] => [x0, y0 + interp(v0, v3) * dy];

      const seg = (a: [number, number], b: [number, number]) => {
        ctx.moveTo(toPxX(a[0]), toPxY(a[1]));
        ctx.lineTo(toPxX(b[0]), toPxY(b[1]));
      };

      switch (mask) {
        case 1:
        case 14:
          seg(eLeft(), eBottom());
          break;
        case 2:
        case 13:
          seg(eBottom(), eRight());
          break;
        case 3:
        case 12:
          seg(eLeft(), eRight());
          break;
        case 4:
        case 11:
          seg(eRight(), eTop());
          break;
        case 5:
          seg(eLeft(), eTop());
          seg(eBottom(), eRight());
          break;
        case 6:
        case 9:
          seg(eBottom(), eTop());
          break;
        case 7:
        case 8:
          seg(eLeft(), eTop());
          break;
        case 10:
          seg(eLeft(), eBottom());
          seg(eRight(), eTop());
          break;
      }
    }
  }
  ctx.stroke();
}

function createHatchPattern(
  ctx: CanvasRenderingContext2D,
  strokeColor: string,
  fillColor: string,
  reverse = false
): CanvasPattern | null {
  const pCanvas = document.createElement('canvas');
  pCanvas.width = 8;
  pCanvas.height = 8;
  const pCtx = pCanvas.getContext('2d');
  if (!pCtx) return null;
  pCtx.fillStyle = fillColor;
  pCtx.fillRect(0, 0, 8, 8);
  pCtx.strokeStyle = strokeColor;
  pCtx.lineWidth = 1;
  pCtx.beginPath();
  if (!reverse) {
    pCtx.moveTo(0, 8);
    pCtx.lineTo(8, 0);
    pCtx.moveTo(-2, 2);
    pCtx.lineTo(2, -2);
    pCtx.moveTo(6, 10);
    pCtx.lineTo(10, 6);
  } else {
    pCtx.moveTo(0, 0);
    pCtx.lineTo(8, 8);
    pCtx.moveTo(-2, 6);
    pCtx.lineTo(2, 10);
    pCtx.moveTo(6, -2);
    pCtx.lineTo(10, 2);
  }
  pCtx.stroke();
  return ctx.createPattern(pCanvas, 'repeat');
}

function drawRegion(
  ctx: CanvasRenderingContext2D,
  region: Region2D,
  fillStyle: string | CanvasPattern,
  strokeColor: string,
  toPxX: (x: number) => number,
  toPxY: (y: number) => number
): void {
  ctx.save();
  ctx.fillStyle = fillStyle;
  ctx.strokeStyle = strokeColor;
  ctx.lineWidth = 1.5;

  if (region.kind === 'box') {
    const x0 = toPxX(region.x.lo);
    const x1 = toPxX(region.x.hi);
    const y0 = toPxY(region.y.hi);
    const y1 = toPxY(region.y.lo);
    const w = x1 - x0;
    const h = y1 - y0;
    ctx.fillRect(x0, y0, w, h);
    ctx.strokeRect(x0, y0, w, h);
  } else {
    const cx = toPxX(region.cx);
    const cy = toPxY(region.cy);
    const r = Math.sqrt(region.radiusSq);
    const rx = Math.abs(toPxX(region.cx + r) - cx);
    const ry = Math.abs(toPxY(region.cy + r) - cy);
    ctx.beginPath();
    ctx.ellipse(cx, cy, rx, ry, 0, 0, 2 * Math.PI);
    ctx.fill();
    ctx.stroke();
  }
  ctx.restore();
}

export const PhaseSpaceCanvas: React.FC<PhaseSpaceCanvasProps> = ({
  spec,
  mlp,
  report,
  revision,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [size, setSize] = useState<{ w: number; h: number }>({ w: 680, h: 380 });
  const [hover, setHover] = useState<HoverReadout | null>(null);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const ro = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const cr = entry.contentRect;
        if (cr.width > 60 && cr.height > 60) {
          setSize({
            w: Math.floor(cr.width),
            h: Math.floor(cr.height),
          });
        }
      }
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const marginLeft = 48;
  const marginRight = 18;
  const marginTop = 26;
  const marginBottom = 34;

  const availW = Math.max(120, size.w - marginLeft - marginRight);
  const availH = Math.max(120, size.h - marginTop - marginBottom);
  const domX = spec.domain[0];
  const domY = spec.domain[1];
  const domSpanX = Math.max(1e-6, domX.hi - domX.lo);
  const domSpanY = Math.max(1e-6, domY.hi - domY.lo);
  const scalePx = Math.min(availW / domSpanX, availH / domSpanY);
  const plotW = Math.floor(domSpanX * scalePx);
  const plotH = Math.floor(domSpanY * scalePx);
  const canvasW = plotW + marginLeft + marginRight;
  const canvasH = plotH + marginTop + marginBottom;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.floor(canvasW * dpr);
    canvas.height = Math.floor(canvasH * dpr);
    canvas.style.width = `${canvasW}px`;
    canvas.style.height = `${canvasH}px`;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const toPxX = (x: number) => marginLeft + ((x - domX.lo) / domSpanX) * plotW;
    const toPxY = (y: number) => marginTop + ((domY.hi - y) / domSpanY) * plotH;

    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, canvasW, canvasH);

    ctx.save();
    ctx.beginPath();
    ctx.rect(marginLeft, marginTop, plotW, plotH);
    ctx.clip();

    const xTicks = niceTicks(domX.lo, domX.hi, 6);
    const yTicks = niceTicks(domY.lo, domY.hi, 6);
    ctx.strokeStyle = '#e5e5e5';
    ctx.lineWidth = 1;
    for (const tx of xTicks) {
      const px = Math.round(toPxX(tx)) + 0.5;
      ctx.beginPath();
      ctx.moveTo(px, marginTop);
      ctx.lineTo(px, marginTop + plotH);
      ctx.stroke();
    }
    for (const ty of yTicks) {
      const py = Math.round(toPxY(ty)) + 0.5;
      ctx.beginPath();
      ctx.moveTo(marginLeft, py);
      ctx.lineTo(marginLeft + plotW, py);
      ctx.stroke();
    }

    if (report) {
      ctx.fillStyle = 'rgba(218, 238, 218, 0.50)';
      ctx.strokeStyle = '#c4dcc4';
      ctx.lineWidth = 0.5;
      for (const cell of report.verifiedCells) {
        const x0 = toPxX(cell.box[0].lo);
        const x1 = toPxX(cell.box[0].hi);
        const y0 = toPxY(cell.box[1].hi);
        const y1 = toPxY(cell.box[1].lo);
        ctx.fillRect(x0, y0, x1 - x0, y1 - y0);
        if (x1 - x0 >= 3 && y1 - y0 >= 3) {
          ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
        }
      }

      if (report.undecidedCells.length > 0) {
        ctx.fillStyle = 'rgba(255, 224, 178, 0.72)';
        ctx.strokeStyle = '#c88a28';
        ctx.lineWidth = 0.6;
        for (const cell of report.undecidedCells) {
          const x0 = toPxX(cell.box[0].lo);
          const x1 = toPxX(cell.box[0].hi);
          const y0 = toPxY(cell.box[1].hi);
          const y1 = toPxY(cell.box[1].lo);
          ctx.fillRect(x0, y0, Math.max(1, x1 - x0), Math.max(1, y1 - y0));
        }
      }
    }

    const qN = 11;
    ctx.strokeStyle = '#a0a0a0';
    ctx.lineWidth = 0.9;
    const b0 = spec.branches[0];
    const b1 = spec.branches[1];
    for (let iy = 0; iy < qN; iy++) {
      const py = domY.lo + ((iy + 0.5) / qN) * domSpanY;
      for (let ix = 0; ix < qN; ix++) {
        const px = domX.lo + ((ix + 0.5) / qN) * domSpanX;
        let dxVal = 0;
        let dyVal = 0;
        if (spec.branches.length === 1) {
          const [nx, ny] = b0.stepConcrete(px, py);
          dxVal = nx - px;
          dyVal = ny - py;
        } else {
          const [nx0, ny0] = b0.stepConcrete(px, py);
          const [nx1, ny1] = b1.stepConcrete(px, py);
          dxVal = b0.probability * nx0 + b1.probability * nx1 - px;
          dyVal = b0.probability * ny0 + b1.probability * ny1 - py;
        }
        const norm = Math.hypot(dxVal, dyVal);
        if (norm > 1e-9) {
          const len = Math.min(12, Math.max(4, norm * scalePx * 0.45));
          const ux = (dxVal / norm) * len;
          const uy = -(dyVal / norm) * len;
          const sx = toPxX(px);
          const sy = toPxY(py);
          ctx.beginPath();
          ctx.moveTo(sx, sy);
          ctx.lineTo(sx + ux, sy + uy);
          ctx.stroke();
        }
      }
    }

    if (spec.targetSet) {
      const patT = createHatchPattern(ctx, 'rgba(46, 125, 50, 0.40)', 'rgba(46, 125, 50, 0.10)', false);
      drawRegion(ctx, spec.targetSet, patT ?? 'rgba(46, 125, 50, 0.14)', '#2e7d32', toPxX, toPxY);
    }
    const patInit = createHatchPattern(ctx, 'rgba(31, 90, 158, 0.42)', 'rgba(31, 90, 158, 0.10)', false);
    drawRegion(ctx, spec.initSet, patInit ?? 'rgba(31, 90, 158, 0.14)', '#1f5a9e', toPxX, toPxY);

    const patUnsafe = createHatchPattern(ctx, 'rgba(178, 34, 34, 0.42)', 'rgba(178, 34, 34, 0.10)', true);
    drawRegion(ctx, spec.unsafeSet, patUnsafe ?? 'rgba(178, 34, 34, 0.14)', '#b22222', toPxX, toPxY);

    ctx.save();
    ctx.strokeStyle = '#999999';
    ctx.lineWidth = 0.8;
    ctx.setLineDash([3, 3]);
    if (domX.lo < 0 && domX.hi > 0) {
      const zx = Math.round(toPxX(0)) + 0.5;
      ctx.beginPath();
      ctx.moveTo(zx, marginTop);
      ctx.lineTo(zx, marginTop + plotH);
      ctx.stroke();
    }
    if (domY.lo < 0 && domY.hi > 0) {
      const zy = Math.round(toPxY(0)) + 0.5;
      ctx.beginPath();
      ctx.moveTo(marginLeft, zy);
      ctx.lineTo(marginLeft + plotW, zy);
      ctx.stroke();
    }
    ctx.restore();

    const gN = 104;
    const gridVals = new Float64Array((gN + 1) * (gN + 1));
    for (let iy = 0; iy <= gN; iy++) {
      const y = domY.lo + (iy / gN) * domSpanY;
      for (let ix = 0; ix <= gN; ix++) {
        const x = domX.lo + (ix / gN) * domSpanX;
        gridVals[iy * (gN + 1) + ix] = mlp.forward([x, y]);
      }
    }

    if (spec.mode === 'invariant') {
      ctx.strokeStyle = '#000000';
      ctx.lineWidth = 2.0;
      drawLevelContour(ctx, gridVals, gN, gN, 0.0, domX.lo, domX.hi, domY.lo, domY.hi, toPxX, toPxY);
    } else {
      ctx.strokeStyle = '#000000';
      ctx.lineWidth = 2.0;
      drawLevelContour(ctx, gridVals, gN, gN, 0.0, domX.lo, domX.hi, domY.lo, domY.hi, toPxX, toPxY);

      ctx.save();
      ctx.strokeStyle = '#1f5a9e';
      ctx.lineWidth = 1.6;
      ctx.setLineDash([6, 3]);
      drawLevelContour(ctx, gridVals, gN, gN, 0.2, domX.lo, domX.hi, domY.lo, domY.hi, toPxX, toPxY);

      ctx.strokeStyle = '#b22222';
      ctx.lineWidth = 1.6;
      ctx.setLineDash([2, 3]);
      drawLevelContour(ctx, gridVals, gN, gN, 1.0, domX.lo, domX.hi, domY.lo, domY.hi, toPxX, toPxY);
      ctx.restore();
    }

    if (report && report.counterexamples.length > 0) {
      ctx.strokeStyle = '#cc0000';
      ctx.lineWidth = 1.5;
      const r = 4;
      ctx.beginPath();
      for (const c of report.counterexamples) {
        const px = toPxX(c.x);
        const py = toPxY(c.y);
        ctx.moveTo(px - r, py);
        ctx.lineTo(px + r, py);
        ctx.moveTo(px, py - r);
        ctx.lineTo(px, py + r);
      }
      ctx.stroke();
    }

    ctx.restore();

    ctx.strokeStyle = '#000000';
    ctx.lineWidth = 1;
    ctx.strokeRect(marginLeft + 0.5, marginTop + 0.5, plotW, plotH);

    ctx.fillStyle = '#111111';
    ctx.font = '11px Consolas, Menlo, "Courier New", monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    for (const tx of xTicks) {
      const px = Math.round(toPxX(tx)) + 0.5;
      ctx.beginPath();
      ctx.moveTo(px, marginTop + plotH);
      ctx.lineTo(px, marginTop + plotH + 4);
      ctx.stroke();
      ctx.fillText(String(tx), px, marginTop + plotH + 6);
    }

    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    for (const ty of yTicks) {
      const py = Math.round(toPxY(ty)) + 0.5;
      ctx.beginPath();
      ctx.moveTo(marginLeft - 4, py);
      ctx.lineTo(marginLeft, py);
      ctx.stroke();
      ctx.fillText(String(ty), marginLeft - 6, py);
    }

    ctx.fillStyle = '#111111';
    ctx.font = '12px Consolas, Menlo, "Courier New", monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'bottom';
    ctx.fillText('x', marginLeft + plotW / 2, canvasH - 2);

    ctx.save();
    ctx.translate(12, marginTop + plotH / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    ctx.fillText('y', 0, 0);
    ctx.restore();

    ctx.font = 'bold 12px Georgia, "Times New Roman", serif';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    const titleStr =
      spec.mode === 'invariant'
        ? `${spec.name} — Zero-Level Set V_θ(x,y) = 0`
        : `${spec.name} — Sublevel Contours V_θ ∈ {0.0, 0.2, 1.0}`;
    ctx.fillText(titleStr, marginLeft, 6);

    const legendItems: Array<{ label: string; color: string; style: 'line' | 'dash' | 'box' | 'plus' }> = [
      { label: 'X_I (Initial)', color: '#1f5a9e', style: 'box' },
      { label: 'X_U (Unsafe)', color: '#b22222', style: 'box' },
    ];
    if (spec.targetSet) {
      legendItems.push({ label: 'X_T (Target)', color: '#2e7d32', style: 'box' });
    }
    legendItems.push({
      label: spec.mode === 'invariant' ? 'V(x,y) = 0' : 'V = 0 / 0.2 / 1',
      color: '#000000',
      style: 'line',
    });
    if (report && report.verifiedCells.length > 0) {
      legendItems.push({ label: 'IBP Verified', color: '#88b888', style: 'box' });
    }
    if (report && report.counterexamples.length > 0) {
      legendItems.push({ label: `CEX (${report.counterexamples.length})`, color: '#cc0000', style: 'plus' });
    }

    const legW = 132;
    const legRowH = 15;
    const legH = 8 + legendItems.length * legRowH;
    const legX = marginLeft + 8;
    const legY = marginTop + 8;

    if (plotW > legW + 24 && plotH > legH + 24) {
      ctx.fillStyle = 'rgba(255, 255, 255, 0.94)';
      ctx.fillRect(legX, legY, legW, legH);
      ctx.strokeStyle = '#000000';
      ctx.lineWidth = 1;
      ctx.strokeRect(legX + 0.5, legY + 0.5, legW, legH);

      ctx.font = '10.5px Consolas, Menlo, "Courier New", monospace';
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';

      legendItems.forEach((item, idx) => {
        const cy = legY + 5 + idx * legRowH + legRowH / 2;
        const sx = legX + 7;
        if (item.style === 'box') {
          ctx.fillStyle = item.color;
          ctx.globalAlpha = 0.25;
          ctx.fillRect(sx, cy - 4, 12, 8);
          ctx.globalAlpha = 1.0;
          ctx.strokeStyle = item.color;
          ctx.lineWidth = 1.2;
          ctx.strokeRect(sx, cy - 4, 12, 8);
        } else if (item.style === 'line') {
          ctx.strokeStyle = item.color;
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.moveTo(sx, cy);
          ctx.lineTo(sx + 12, cy);
          ctx.stroke();
        } else if (item.style === 'plus') {
          ctx.strokeStyle = item.color;
          ctx.lineWidth = 1.5;
          ctx.beginPath();
          ctx.moveTo(sx + 2, cy);
          ctx.lineTo(sx + 10, cy);
          ctx.moveTo(sx + 6, cy - 4);
          ctx.lineTo(sx + 6, cy + 4);
          ctx.stroke();
        }
        ctx.fillStyle = '#111111';
        ctx.fillText(item.label, sx + 17, cy);
      });
    }
  }, [spec, mlp, report, revision, canvasW, canvasH, plotW, plotH, domX, domY, domSpanX, domSpanY, scalePx]);

  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const px = e.clientX - rect.left;
    const py = e.clientY - rect.top;
    if (px < marginLeft || px > marginLeft + plotW || py < marginTop || py > marginTop + plotH) {
      setHover(null);
      return;
    }
    const x = domX.lo + ((px - marginLeft) / plotW) * domSpanX;
    const y = domY.hi - ((py - marginTop) / plotH) * domSpanY;
    const v = mlp.forward([x, y]);
    const [gx, gy] = mlp.inputGradient([x, y]);
    setHover({ x, y, v, gx, gy });
  };

  return (
    <div className="canvas-section">
      <div className="section-bar">
        <span>2D Phase-Space &amp; IBP Quadtree Partition</span>
        <span className="section-bar-meta">
          {hover
            ? `(x,y)=(${hover.x.toFixed(3)}, ${hover.y.toFixed(3)})  V=${hover.v.toFixed(4)}  ∇V=(${hover.gx.toFixed(3)}, ${hover.gy.toFixed(3)})`
            : report
            ? `Verified Area: ${(report.verifiedAreaRatio * 100).toFixed(2)}% | Cells: ${report.totalCellsEvaluated} | Splits: ${report.splitCount}`
            : 'Hover over plot for exact V(x,y) & ∇_x V(x,y) readout'}
        </span>
      </div>
      <div className="canvas-container" ref={containerRef}>
        <canvas
          ref={canvasRef}
          className="phase-canvas"
          onMouseMove={handleMouseMove}
          onMouseLeave={() => setHover(null)}
        />
      </div>
    </div>
  );
};
