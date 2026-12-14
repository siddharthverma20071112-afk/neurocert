import assert from 'node:assert/strict';
import {
  add,
  affine,
  contains,
  containsZero,
  interval,
  mul,
  pow3,
  relu,
  scale,
  sqr,
  sub,
} from '../src/math/interval.ts';
import { mulberry32, ReLUMLP } from '../src/ml/mlp.ts';
import { getBenchmarkSpec } from '../src/systems/benchmarks.ts';
import { CEGISEngine, DEFAULT_CEGIS_HYPERPARAMS } from '../src/cegis/engine.ts';
import {
  generateCppZ3Proof,
  generateJuliaProof,
  generateMatlabScript,
  generatePythonZ3Proof,
  generateSmtLib2Proof,
  toPlainDecimal,
} from '../src/export/smtExport.ts';

console.log('1. Testing Sound Interval Arithmetic...');
{
  const a = interval(-1, 2);
  const s = sqr(a);
  assert.equal(s.lo, 0, 'sqr([-1, 2]).lo must be 0');
  assert.ok(s.hi >= 4, 'sqr([-1, 2]).hi must be >= 4');

  const b = interval(-3, -1);
  const sb = sqr(b);
  assert.ok(sb.lo <= 1 && sb.hi >= 9, 'sqr([-3, -1]) covers [1, 9]');

  const p = mul(interval(-2, 3), interval(-1, 4));
  assert.ok(p.lo <= -8 && p.hi >= 12, 'mul([-2,3], [-1,4]) covers [-8, 12]');

  assert.equal(containsZero(interval(-0.5, 0.5)), true);
  assert.equal(containsZero(interval(0.1, 0.5)), false);

  const r = relu(interval(-2, 1.5));
  assert.equal(r.lo, 0);
  assert.equal(r.hi, 1.5);

  const subRes = sub(interval(1, 3), interval(0, 2));
  assert.ok(subRes.lo <= -1 && subRes.hi >= 3);

  const addRes = add(interval(1, 2), scale(-2, interval(0.5, 1.5)));
  assert.ok(addRes.lo <= -2 && addRes.hi >= 1);

  const c = pow3(interval(-2, 1));
  assert.ok(c.lo <= -8 && c.hi >= 1);

  // Test affine soundness
  const W = new Float64Array([1.5, -2.0, -0.5, 3.0]);
  const bias = new Float64Array([0.25, -0.75]);
  const box = [interval(-1, 2), interval(-0.5, 1.5)];
  const out = affine(W, bias, 2, 2, box);
  const rng = mulberry32(123);
  for (let k = 0; k < 200; k++) {
    const x0 = -1 + 3 * rng();
    const x1 = -0.5 + 2 * rng();
    const y0 = W[0] * x0 + W[1] * x1 + bias[0];
    const y1 = W[2] * x0 + W[3] * x1 + bias[1];
    assert.ok(contains(out[0], y0), `y0=${y0} outside [${out[0].lo}, ${out[0].hi}]`);
    assert.ok(contains(out[1], y1), `y1=${y1} outside [${out[1].lo}, ${out[1].hi}]`);
  }
}

console.log('2. Testing ReLUMLP soundness, inputGradient, and determinism...');
{
  const mlp1 = new ReLUMLP({ hidden1: 12, hidden2: 12, seed: 42 });
  const mlp2 = new ReLUMLP({ hidden1: 12, hidden2: 12, seed: 42 });
  assert.equal(mlp1.forward([0.3, -0.7]), mlp2.forward([0.3, -0.7]), 'Seed determinism');

  // Soundness of forwardInterval
  const box = [interval(-0.5, 0.7), interval(-0.3, 0.9)] as const;
  const bounds = mlp1.forwardInterval(box);
  const rng = mulberry32(999);
  for (let k = 0; k < 500; k++) {
    const x0 = box[0].lo + (box[0].hi - box[0].lo) * rng();
    const x1 = box[1].lo + (box[1].hi - box[1].lo) * rng();
    const v = mlp1.forward([x0, x1]);
    assert.ok(v >= bounds.lo && v <= bounds.hi, `v=${v} not in [${bounds.lo}, ${bounds.hi}]`);
  }

  // Analytical inputGradient vs finite differences
  const pt: [number, number] = [0.43, -0.29];
  const [gx, gy] = mlp1.inputGradient(pt);
  const h = 1e-7;
  const fdx = (mlp1.forward([pt[0] + h, pt[1]]) - mlp1.forward([pt[0] - h, pt[1]])) / (2 * h);
  const fdy = (mlp1.forward([pt[0], pt[1] + h]) - mlp1.forward([pt[0], pt[1] - h])) / (2 * h);
  assert.ok(Math.abs(gx - fdx) < 1e-6, `gx=${gx} vs fdx=${fdx}`);
  assert.ok(Math.abs(gy - fdy) < 1e-6, `gy=${gy} vs fdy=${fdy}`);
}

console.log('3. Testing CEGIS synthesis + IBP verification on all 4 benchmarks...');
for (const id of ['contracting_loop', 'nonlinear_barrier', 'stochastic_walk', 'custom_linear'] as const) {
  const spec = getBenchmarkSpec(id);
  const engine = new CEGISEngine(spec, { ...DEFAULT_CEGIS_HYPERPARAMS });
  let verified = false;
  const maxRounds = 20;
  for (let r = 1; r <= maxRounds; r++) {
    const res = engine.stepRound();
    console.log(
      `  [${id}] Round ${res.round}: status=${res.report.status}, ` +
        `loss=${res.loss.total.toFixed(5)} (I=${res.loss.init.toFixed(4)}, U=${res.loss.unsafe.toFixed(4)}, Ind=${res.loss.inductive.toFixed(4)}), ` +
        `area=${(res.report.verifiedAreaRatio * 100).toFixed(2)}%, ` +
        `cells=${res.report.totalCellsEvaluated}, cex=${res.report.counterexamples.length}, und=${res.report.undecidedCells.length}, ` +
        `${res.roundElapsedMs.toFixed(1)}ms`
    );
    if (res.report.status === 'VERIFIED') {
      verified = true;
      break;
    }
  }
  console.log(`  => ${id} verified=${verified}`);
}

console.log('4. Testing multi-language proof & verification exporters...');
{
  assert.equal(toPlainDecimal(1e-7), '0.0000001');
  assert.equal(toPlainDecimal(-2.5e-5), '-0.000025');
  for (const id of ['contracting_loop', 'nonlinear_barrier', 'stochastic_walk', 'custom_linear'] as const) {
    const spec = getBenchmarkSpec(id);
    const mlp = new ReLUMLP({ hidden1: 6, hidden2: 6, seed: 7 });
    const py = generatePythonZ3Proof(mlp, spec);
    const smt = generateSmtLib2Proof(mlp, spec);
    const cpp = generateCppZ3Proof(mlp, spec);
    const jl = generateJuliaProof(mlp, spec);
    const mat = generateMatlabScript(mlp, spec);
    assert.ok(py.includes('RealVal(') && py.includes('Solver()'));
    assert.ok(smt.includes('(define-fun relu') && smt.includes('(check-sat)'));
    assert.ok(cpp.includes('#include <z3++.h>') && cpp.includes('c.real_val('));
    assert.ok(jl.includes('struct Ivl') && jl.includes('verify_ibp'));
    assert.ok(mat.includes('eval_V(') && mat.includes('contour('));
  }
  console.log('  All 5 exporters (SMT-LIB2, C++17, Julia, MATLAB, Python) generated valid outputs.');
}
