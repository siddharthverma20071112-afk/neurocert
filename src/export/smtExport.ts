import type { ReLUMLP } from '../ml/mlp.ts';
import type { BenchmarkSpec, Region2D } from '../systems/benchmarks.ts';

export function toPlainDecimal(n: number): string {
  if (Object.is(n, -0) || n === 0) return '0';
  const s = n.toString();
  if (!s.includes('e') && !s.includes('E')) {
    return s;
  }
  const sign = n < 0 ? '-' : '';
  const absStr = Math.abs(n).toString();
  const [mantissa, expPart] = absStr.toLowerCase().split('e');
  const exp = parseInt(expPart, 10);
  const [intPart, fracPart = ''] = mantissa.split('.');
  const digits = intPart + fracPart;
  const decimalPos = intPart.length + exp;

  if (decimalPos <= 0) {
    return `${sign}0.${'0'.repeat(-decimalPos)}${digits}`;
  }
  if (decimalPos >= digits.length) {
    return `${sign}${digits}${'0'.repeat(decimalPos - digits.length)}`;
  }
  return `${sign}${digits.slice(0, decimalPos)}.${digits.slice(decimalPos)}`;
}

function smtReal(n: number): string {
  const d = toPlainDecimal(n);
  const withDot = d.includes('.') ? d : `${d}.0`;
  if (withDot.startsWith('-')) {
    return `(- ${withDot.slice(1)})`;
  }
  return withDot;
}

function pyReal(n: number): string {
  return `RealVal("${toPlainDecimal(n)}")`;
}

function smtRegionPredicate(region: Region2D, xv: string, yv: string): string {
  if (region.kind === 'box') {
    return `(and (>= ${xv} ${smtReal(region.x.lo)}) (<= ${xv} ${smtReal(region.x.hi)}) (>= ${yv} ${smtReal(region.y.lo)}) (<= ${yv} ${smtReal(region.y.hi)}))`;
  }
  const dx = `(- ${xv} ${smtReal(region.cx)})`;
  const dy = `(- ${yv} ${smtReal(region.cy)})`;
  return `(<= (+ (* ${dx} ${dx}) (* ${dy} ${dy})) ${smtReal(region.radiusSq)})`;
}

function pyRegionConstraints(region: Region2D, xv: string, yv: string): string[] {
  if (region.kind === 'box') {
    return [
      `${xv} >= ${pyReal(region.x.lo)}`,
      `${xv} <= ${pyReal(region.x.hi)}`,
      `${yv} >= ${pyReal(region.y.lo)}`,
      `${yv} <= ${pyReal(region.y.hi)}`,
    ];
  }
  return [
    `(${xv} - ${pyReal(region.cx)})**2 + (${yv} - ${pyReal(region.cy)})**2 <= ${pyReal(region.radiusSq)}`,
  ];
}

export function generatePythonZ3Proof(mlp: ReLUMLP, spec: BenchmarkSpec): string {
  const lines: string[] = [];
  const h1 = mlp.hidden1;
  const h2 = mlp.hidden2;

  lines.push('"""');
  lines.push(`NeuroCert Z3 Proof: ${spec.name} (${spec.certificateType})`);
  lines.push(`Architecture: 2 -> ${h1} -> ${h2} -> 1 (ReLU)`);
  lines.push(`Dynamics: ${spec.description}`);
  lines.push('"""');
  lines.push('');
  lines.push('from z3 import Real, Reals, RealVal, If, And, Or, Not, Solver, unsat, sat');
  lines.push('');
  lines.push('def relu(v):');
  lines.push('    return If(v >= RealVal("0"), v, RealVal("0"))');
  lines.push('');
  lines.push('def V_net(xv, yv):');

  for (let i = 0; i < h1; i++) {
    const w0 = mlp.W1[i * 2];
    const w1 = mlp.W1[i * 2 + 1];
    const b = mlp.b1[i];
    const terms: string[] = [];
    if (w0 !== 0) terms.push(`${pyReal(w0)} * xv`);
    if (w1 !== 0) terms.push(`${pyReal(w1)} * yv`);
    if (b !== 0 || terms.length === 0) terms.push(pyReal(b));
    lines.push(`    h1_${i} = relu(${terms.join(' + ')})`);
  }

  for (let j = 0; j < h2; j++) {
    const terms: string[] = [];
    const row = j * h1;
    for (let i = 0; i < h1; i++) {
      const w = mlp.W2[row + i];
      if (w !== 0) terms.push(`${pyReal(w)} * h1_${i}`);
    }
    const b = mlp.b2[j];
    if (b !== 0 || terms.length === 0) terms.push(pyReal(b));
    lines.push(`    h2_${j} = relu(${terms.join(' + ')})`);
  }

  const outTerms: string[] = [];
  for (let j = 0; j < h2; j++) {
    const w = mlp.W3[j];
    if (w !== 0) outTerms.push(`${pyReal(w)} * h2_${j}`);
  }
  const b3 = mlp.b3[0];
  if (b3 !== 0 || outTerms.length === 0) outTerms.push(pyReal(b3));
  lines.push(`    return ${outTerms.join(' + ')}`);
  lines.push('');
  lines.push('def check_condition(name, solver):');
  lines.push('    res = solver.check()');
  lines.push('    if res == unsat:');
  lines.push('        print(f"[{name}] UNSAT (Verified)")');
  lines.push('    elif res == sat:');
  lines.push('        m = solver.model()');
  lines.push('        print(f"[{name}] SAT - Counterexample: x = {m[x]}, y = {m[y]}")');
  lines.push('    else:');
  lines.push('        print(f"[{name}] UNKNOWN ({solver.reason_unknown()})")');
  lines.push('');
  lines.push("x, y = Reals('x y')");
  lines.push('');

  lines.push('# Initial Set');
  lines.push('s_init = Solver()');
  for (const c of pyRegionConstraints(spec.initSet, 'x', 'y')) {
    lines.push(`s_init.add(${c})`);
  }
  lines.push(`s_init.add(Not(V_net(x, y) <= ${pyReal(spec.initUpperBound)}))`);
  lines.push('check_condition("Initial", s_init)');
  lines.push('');

  lines.push('# Unsafe Set');
  lines.push('s_unsafe = Solver()');
  for (const c of pyRegionConstraints(spec.unsafeSet, 'x', 'y')) {
    lines.push(`s_unsafe.add(${c})`);
  }
  const unsafeOp = spec.unsafeStrict ? '>' : '>=';
  lines.push(`s_unsafe.add(Not(V_net(x, y) ${unsafeOp} ${pyReal(spec.unsafeLowerBound)}))`);
  lines.push('check_condition("Unsafe", s_unsafe)');
  lines.push('');

  const domX = spec.domain[0];
  const domY = spec.domain[1];

  if (spec.mode === 'invariant') {
    const [nxExpr, nyExpr] = spec.branches[0].pyExpr('x', 'y');
    lines.push('# Inductive Step');
    lines.push('s_ind = Solver()');
    lines.push(`s_ind.add(x >= ${pyReal(domX.lo)}, x <= ${pyReal(domX.hi)})`);
    lines.push(`s_ind.add(y >= ${pyReal(domY.lo)}, y <= ${pyReal(domY.hi)})`);
    lines.push(`nx = ${nxExpr}`);
    lines.push(`ny = ${nyExpr}`);
    lines.push('s_ind.add(V_net(x, y) <= RealVal("0"))');
    lines.push('s_ind.add(Not(V_net(nx, ny) <= RealVal("0")))');
    lines.push('check_condition("Inductive", s_ind)');
  } else {
    lines.push('# Non-negativity');
    lines.push('s_nonneg = Solver()');
    lines.push(`s_nonneg.add(x >= ${pyReal(domX.lo)}, x <= ${pyReal(domX.hi)})`);
    lines.push(`s_nonneg.add(y >= ${pyReal(domY.lo)}, y <= ${pyReal(domY.hi)})`);
    lines.push('s_nonneg.add(Not(V_net(x, y) >= RealVal("0")))');
    lines.push('check_condition("NonNeg", s_nonneg)');
    lines.push('');

    const [nx1, ny1] = spec.branches[0].pyExpr('x', 'y');
    const [nx2, ny2] = spec.branches[1].pyExpr('x', 'y');
    const p1 = pyReal(spec.branches[0].probability);
    const p2 = pyReal(spec.branches[1].probability);
    lines.push('# Expected Decrease');
    lines.push('s_mart = Solver()');
    lines.push(`s_mart.add(x >= ${pyReal(domX.lo)}, x <= ${pyReal(domX.hi)})`);
    lines.push(`s_mart.add(y >= ${pyReal(domY.lo)}, y <= ${pyReal(domY.hi)})`);
    if (spec.targetSet) {
      const tCons = pyRegionConstraints(spec.targetSet, 'x', 'y');
      lines.push(`s_mart.add(Not(And(${tCons.join(', ')})))`);
    }
    const uCons = pyRegionConstraints(spec.unsafeSet, 'x', 'y');
    lines.push(`s_mart.add(Not(And(${uCons.join(', ')})))`);
    lines.push(`ev_next = ${p1} * V_net(${nx1}, ${ny1}) + ${p2} * V_net(${nx2}, ${ny2})`);
    lines.push(`s_mart.add(Not(ev_next <= V_net(x, y) - ${pyReal(spec.epsilon)}))`);
    lines.push('check_condition("Supermartingale", s_mart)');
  }

  lines.push('');
  return lines.join('\n');
}

export function generateSmtLib2Proof(mlp: ReLUMLP, spec: BenchmarkSpec): string {
  const lines: string[] = [];
  const h1 = mlp.hidden1;
  const h2 = mlp.hidden2;
  const isNonlinear = spec.id === 'nonlinear_barrier' || spec.initSet.kind === 'disk' || spec.unsafeSet.kind === 'disk';
  const logic = isNonlinear ? 'QF_NRA' : 'QF_LRA';

  lines.push(`; ${spec.name} (${spec.certificateType})`);
  lines.push(`; Architecture: 2 -> ${h1} -> ${h2} -> 1`);
  lines.push(`; Dynamics: ${spec.description}`);
  lines.push('');
  lines.push(`(set-logic ${logic})`);
  lines.push('');
  lines.push('(define-fun relu ((v Real)) Real');
  lines.push('  (ite (>= v 0.0) v 0.0))');
  lines.push('');
  lines.push('(define-fun V ((x Real) (y Real)) Real');
  lines.push('  (let (');

  for (let i = 0; i < h1; i++) {
    const w0 = mlp.W1[i * 2];
    const w1 = mlp.W1[i * 2 + 1];
    const b = mlp.b1[i];
    const terms: string[] = [];
    if (w0 !== 0) terms.push(`(* ${smtReal(w0)} x)`);
    if (w1 !== 0) terms.push(`(* ${smtReal(w1)} y)`);
    if (b !== 0 || terms.length === 0) terms.push(smtReal(b));
    const sumExpr = terms.length === 1 ? terms[0] : `(+ ${terms.join(' ')})`;
    lines.push(`    (h1_${i} (relu ${sumExpr}))`);
  }
  lines.push('  )');
  lines.push('  (let (');

  for (let j = 0; j < h2; j++) {
    const terms: string[] = [];
    const row = j * h1;
    for (let i = 0; i < h1; i++) {
      const w = mlp.W2[row + i];
      if (w !== 0) terms.push(`(* ${smtReal(w)} h1_${i})`);
    }
    const b = mlp.b2[j];
    if (b !== 0 || terms.length === 0) terms.push(smtReal(b));
    const sumExpr = terms.length === 1 ? terms[0] : `(+ ${terms.join(' ')})`;
    lines.push(`    (h2_${j} (relu ${sumExpr}))`);
  }
  lines.push('  )');

  const outTerms: string[] = [];
  for (let j = 0; j < h2; j++) {
    const w = mlp.W3[j];
    if (w !== 0) outTerms.push(`(* ${smtReal(w)} h2_${j})`);
  }
  const b3 = mlp.b3[0];
  if (b3 !== 0 || outTerms.length === 0) outTerms.push(smtReal(b3));
  const outExpr = outTerms.length === 1 ? outTerms[0] : `(+ ${outTerms.join(' ')})`;
  lines.push(`    ${outExpr}`);
  lines.push('  ))');
  lines.push('');

  lines.push('(declare-const x Real)');
  lines.push('(declare-const y Real)');
  lines.push('');

  lines.push('; Initial Set');
  lines.push('(push 1)');
  lines.push(`(assert ${smtRegionPredicate(spec.initSet, 'x', 'y')})`);
  lines.push(`(assert (not (<= (V x y) ${smtReal(spec.initUpperBound)})))`);
  lines.push('(check-sat)');
  lines.push('(pop 1)');
  lines.push('');

  lines.push('; Unsafe Set');
  lines.push('(push 1)');
  lines.push(`(assert ${smtRegionPredicate(spec.unsafeSet, 'x', 'y')})`);
  const unsafePred = spec.unsafeStrict
    ? `(> (V x y) ${smtReal(spec.unsafeLowerBound)})`
    : `(>= (V x y) ${smtReal(spec.unsafeLowerBound)})`;
  lines.push(`(assert (not ${unsafePred}))`);
  lines.push('(check-sat)');
  lines.push('(pop 1)');
  lines.push('');

  const domX = spec.domain[0];
  const domY = spec.domain[1];
  const domPred = `(and (>= x ${smtReal(domX.lo)}) (<= x ${smtReal(domX.hi)}) (>= y ${smtReal(domY.lo)}) (<= y ${smtReal(domY.hi)}))`;

  if (spec.mode === 'invariant') {
    const [nxExpr, nyExpr] = spec.branches[0].smtExpr('x', 'y');
    lines.push('; Inductive Step');
    lines.push('(push 1)');
    lines.push(`(assert ${domPred})`);
    lines.push('(assert (<= (V x y) 0.0))');
    lines.push(`(assert (not (<= (V ${nxExpr} ${nyExpr}) 0.0)))`);
    lines.push('(check-sat)');
    lines.push('(pop 1)');
  } else {
    lines.push('; Non-Negativity');
    lines.push('(push 1)');
    lines.push(`(assert ${domPred})`);
    lines.push('(assert (not (>= (V x y) 0.0)))');
    lines.push('(check-sat)');
    lines.push('(pop 1)');
    lines.push('');

    const [nx1, ny1] = spec.branches[0].smtExpr('x', 'y');
    const [nx2, ny2] = spec.branches[1].smtExpr('x', 'y');
    const p1 = smtReal(spec.branches[0].probability);
    const p2 = smtReal(spec.branches[1].probability);

    lines.push('; Expected Decrease');
    lines.push('(push 1)');
    lines.push(`(assert ${domPred})`);
    if (spec.targetSet) {
      lines.push(`(assert (not ${smtRegionPredicate(spec.targetSet, 'x', 'y')}))`);
    }
    lines.push(`(assert (not ${smtRegionPredicate(spec.unsafeSet, 'x', 'y')}))`);
    lines.push(
      `(assert (not (<= (+ (* ${p1} (V ${nx1} ${ny1})) (* ${p2} (V ${nx2} ${ny2}))) (- (V x y) ${smtReal(spec.epsilon)}))))`
    );
    lines.push('(check-sat)');
    lines.push('(pop 1)');
  }

  lines.push('');
  return lines.join('\n');
}

function cppReal(n: number): string {
  return `c.real_val("${toPlainDecimal(n)}")`;
}

function cppRegionConstraints(region: Region2D, xv: string, yv: string): string[] {
  if (region.kind === 'box') {
    return [
      `${xv} >= ${cppReal(region.x.lo)}`,
      `${xv} <= ${cppReal(region.x.hi)}`,
      `${yv} >= ${cppReal(region.y.lo)}`,
      `${yv} <= ${cppReal(region.y.hi)}`,
    ];
  }
  return [
    `(${xv} - ${cppReal(region.cx)}) * (${xv} - ${cppReal(region.cx)}) + (${yv} - ${cppReal(region.cy)}) * (${yv} - ${cppReal(region.cy)}) <= ${cppReal(region.radiusSq)}`,
  ];
}

export function generateCppZ3Proof(mlp: ReLUMLP, spec: BenchmarkSpec): string {
  const lines: string[] = [];
  const h1 = mlp.hidden1;
  const h2 = mlp.hidden2;

  lines.push(`// ${spec.name} (${spec.certificateType})`);
  lines.push(`// Architecture: 2 -> ${h1} -> ${h2} -> 1`);
  lines.push(`// Dynamics: ${spec.description}`);
  lines.push(`// Compile: g++ -std=c++17 verify_${spec.id}.cpp -lz3 -o verify_${spec.id}`);
  lines.push('');
  lines.push('#include <iostream>');
  lines.push('#include <string>');
  lines.push('#include <z3++.h>');
  lines.push('');
  lines.push('static z3::expr relu(z3::context& c, const z3::expr& v) {');
  lines.push('    return z3::ite(v >= c.real_val("0"), v, c.real_val("0"));');
  lines.push('}');
  lines.push('');
  lines.push('static z3::expr V_net(z3::context& c, const z3::expr& xv, const z3::expr& yv) {');

  for (let i = 0; i < h1; i++) {
    const w0 = mlp.W1[i * 2];
    const w1 = mlp.W1[i * 2 + 1];
    const b = mlp.b1[i];
    const terms: string[] = [];
    if (w0 !== 0) terms.push(`${cppReal(w0)} * xv`);
    if (w1 !== 0) terms.push(`${cppReal(w1)} * yv`);
    if (b !== 0 || terms.length === 0) terms.push(cppReal(b));
    lines.push(`    z3::expr h1_${i} = relu(c, ${terms.join(' + ')});`);
  }

  for (let j = 0; j < h2; j++) {
    const terms: string[] = [];
    const row = j * h1;
    for (let i = 0; i < h1; i++) {
      const w = mlp.W2[row + i];
      if (w !== 0) terms.push(`${cppReal(w)} * h1_${i}`);
    }
    const b = mlp.b2[j];
    if (b !== 0 || terms.length === 0) terms.push(cppReal(b));
    lines.push(`    z3::expr h2_${j} = relu(c, ${terms.join(' + ')});`);
  }

  const outTerms: string[] = [];
  for (let j = 0; j < h2; j++) {
    const w = mlp.W3[j];
    if (w !== 0) outTerms.push(`${cppReal(w)} * h2_${j}`);
  }
  const b3 = mlp.b3[0];
  if (b3 !== 0 || outTerms.length === 0) outTerms.push(cppReal(b3));
  lines.push(`    return ${outTerms.join(' + ')};`);
  lines.push('}');
  lines.push('');
  lines.push('static void check_condition(const std::string& name, z3::solver& s, const z3::expr& x, const z3::expr& y) {');
  lines.push('    auto res = s.check();');
  lines.push('    if (res == z3::unsat) {');
  lines.push('        std::cout << "[" << name << "] UNSAT (Verified)\\n";');
  lines.push('    } else if (res == z3::sat) {');
  lines.push('        auto m = s.get_model();');
  lines.push('        std::cout << "[" << name << "] SAT - Counterexample: x=" << m.eval(x) << ", y=" << m.eval(y) << "\\n";');
  lines.push('    } else {');
  lines.push('        std::cout << "[" << name << "] UNKNOWN (" << s.reason_unknown() << ")\\n";');
  lines.push('    }');
  lines.push('}');
  lines.push('');
  lines.push('int main() {');
  lines.push('    z3::context c;');
  lines.push('    z3::expr x = c.real_const("x");');
  lines.push('    z3::expr y = c.real_const("y");');
  lines.push('');

  lines.push('    // Initial Set');
  lines.push('    {');
  lines.push('        z3::solver s(c);');
  for (const cond of cppRegionConstraints(spec.initSet, 'x', 'y')) {
    lines.push(`        s.add(${cond});`);
  }
  lines.push(`        s.add(!(V_net(c, x, y) <= ${cppReal(spec.initUpperBound)}));`);
  lines.push('        check_condition("Initial", s, x, y);');
  lines.push('    }');
  lines.push('');

  lines.push('    // Unsafe Set');
  lines.push('    {');
  lines.push('        z3::solver s(c);');
  for (const cond of cppRegionConstraints(spec.unsafeSet, 'x', 'y')) {
    lines.push(`        s.add(${cond});`);
  }
  const unsafeOp = spec.unsafeStrict ? '>' : '>=';
  lines.push(`        s.add(!(V_net(c, x, y) ${unsafeOp} ${cppReal(spec.unsafeLowerBound)}));`);
  lines.push('        check_condition("Unsafe", s, x, y);');
  lines.push('    }');
  lines.push('');

  const domX = spec.domain[0];
  const domY = spec.domain[1];
  const lit = (n: number) => cppReal(n);

  if (spec.mode === 'invariant') {
    const [nxExpr, nyExpr] = spec.branches[0].infixExpr('x', 'y', lit);
    lines.push('    // Inductive Step');
    lines.push('    {');
    lines.push('        z3::solver s(c);');
    lines.push(`        s.add(x >= ${cppReal(domX.lo)} && x <= ${cppReal(domX.hi)});`);
    lines.push(`        s.add(y >= ${cppReal(domY.lo)} && y <= ${cppReal(domY.hi)});`);
    lines.push(`        z3::expr nx = ${nxExpr};`);
    lines.push(`        z3::expr ny = ${nyExpr};`);
    lines.push('        s.add(V_net(c, x, y) <= c.real_val("0"));');
    lines.push('        s.add(!(V_net(c, nx, ny) <= c.real_val("0")));');
    lines.push('        check_condition("Inductive", s, x, y);');
    lines.push('    }');
  } else {
    lines.push('    // Non-Negativity');
    lines.push('    {');
    lines.push('        z3::solver s(c);');
    lines.push(`        s.add(x >= ${cppReal(domX.lo)} && x <= ${cppReal(domX.hi)});`);
    lines.push(`        s.add(y >= ${cppReal(domY.lo)} && y <= ${cppReal(domY.hi)});`);
    lines.push('        s.add(!(V_net(c, x, y) >= c.real_val("0")));');
    lines.push('        check_condition("NonNeg", s, x, y);');
    lines.push('    }');
    lines.push('');

    const [nx1, ny1] = spec.branches[0].infixExpr('x', 'y', lit);
    const [nx2, ny2] = spec.branches[1].infixExpr('x', 'y', lit);
    const p1 = cppReal(spec.branches[0].probability);
    const p2 = cppReal(spec.branches[1].probability);

    lines.push('    // Expected Decrease');
    lines.push('    {');
    lines.push('        z3::solver s(c);');
    lines.push(`        s.add(x >= ${cppReal(domX.lo)} && x <= ${cppReal(domX.hi)});`);
    lines.push(`        s.add(y >= ${cppReal(domY.lo)} && y <= ${cppReal(domY.hi)});`);
    if (spec.targetSet) {
      const tCons = cppRegionConstraints(spec.targetSet, 'x', 'y');
      lines.push(`        s.add(!(${tCons.join(' && ')}));`);
    }
    const uCons = cppRegionConstraints(spec.unsafeSet, 'x', 'y');
    lines.push(`        s.add(!(${uCons.join(' && ')}));`);
    lines.push(`        z3::expr ev_next = ${p1} * V_net(c, ${nx1}, ${ny1}) + ${p2} * V_net(c, ${nx2}, ${ny2});`);
    lines.push(`        s.add(!(ev_next <= V_net(c, x, y) - ${cppReal(spec.epsilon)}));`);
    lines.push('        check_condition("Supermartingale", s, x, y);');
    lines.push('    }');
  }

  lines.push('    return 0;');
  lines.push('}');
  lines.push('');
  return lines.join('\n');
}

function formatMatrixLiteral(arr: Float64Array, rows: number, cols: number, rowSep: string): string {
  const rowStrings: string[] = [];
  for (let r = 0; r < rows; r++) {
    const vals: string[] = [];
    for (let c = 0; c < cols; c++) {
      vals.push(toPlainDecimal(arr[r * cols + c]));
    }
    rowStrings.push(vals.join(' '));
  }
  return `[${rowStrings.join(rowSep)}]`;
}

function formatVectorLiteral(arr: Float64Array, sep: string): string {
  const vals: string[] = [];
  for (let i = 0; i < arr.length; i++) {
    vals.push(toPlainDecimal(arr[i]));
  }
  return `[${vals.join(sep)}]`;
}

export function generateJuliaProof(mlp: ReLUMLP, spec: BenchmarkSpec): string {
  const h1 = mlp.hidden1;
  const h2 = mlp.hidden2;
  const lines: string[] = [];

  lines.push(`# ${spec.name} (${spec.certificateType})`);
  lines.push(`# Architecture: 2 -> ${h1} -> ${h2} -> 1`);
  lines.push(`# Dynamics: ${spec.description}`);
  lines.push(`# Run with: julia verify_${spec.id}.jl  (zero external packages required)`);
  lines.push('');
  lines.push('struct Ivl');
  lines.push('    lo::Float64');
  lines.push('    hi::Float64');
  lines.push('end');
  lines.push('');
  lines.push('outward(lo::Float64, hi::Float64) = Ivl(lo == 0.0 ? 0.0 : prevfloat(lo), hi == 0.0 ? 0.0 : nextfloat(hi))');
  lines.push('iadd(a::Ivl, b::Ivl) = outward(a.lo + b.lo, a.hi + b.hi)');
  lines.push('isub(a::Ivl, b::Ivl) = outward(a.lo - b.hi, a.hi - b.lo)');
  lines.push('iscale(c::Float64, a::Ivl) = c >= 0 ? outward(c * a.lo, c * a.hi) : outward(c * a.hi, c * a.lo)');
  lines.push('ipow3(a::Ivl) = outward(a.lo^3, a.hi^3)');
  lines.push('irelu(a::Ivl) = Ivl(max(0.0, a.lo), max(0.0, a.hi))');
  lines.push('');
  lines.push(`const W1 = ${formatMatrixLiteral(mlp.W1, h1, 2, '; ')}`);
  lines.push(`const b1 = ${formatVectorLiteral(mlp.b1, ', ')}`);
  lines.push(`const W2 = ${formatMatrixLiteral(mlp.W2, h2, h1, '; ')}`);
  lines.push(`const b2 = ${formatVectorLiteral(mlp.b2, ', ')}`);
  lines.push(`const W3 = ${formatVectorLiteral(mlp.W3, ', ')}`);
  lines.push(`const b3 = ${toPlainDecimal(mlp.b3[0])}`);
  lines.push('');
  lines.push('function V_point(x::Float64, y::Float64)::Float64');
  lines.push('    a1 = max.(0.0, W1 * [x, y] .+ b1)');
  lines.push('    a2 = max.(0.0, W2 * a1 .+ b2)');
  lines.push('    return sum(W3 .* a2) + b3');
  lines.push('end');
  lines.push('');
  lines.push('function iaffine(W::Matrix{Float64}, b::Vector{Float64}, x::Vector{Ivl})::Vector{Ivl}');
  lines.push('    m, n = size(W)');
  lines.push('    out = Vector{Ivl}(undef, m)');
  lines.push('    ef = (n + 2) * eps(Float64)');
  lines.push('    for i in 1:m');
  lines.push('        lo = b[i]; hi = b[i]; abss = abs(b[i])');
  lines.push('        for j in 1:n');
  lines.push('            w = W[i, j]');
  lines.push('            if w >= 0');
  lines.push('                lo += w * x[j].lo; hi += w * x[j].hi');
  lines.push('            else');
  lines.push('                lo += w * x[j].hi; hi += w * x[j].lo');
  lines.push('            end');
  lines.push('            abss += abs(w) * max(abs(x[j].lo), abs(x[j].hi))');
  lines.push('        end');
  lines.push('        out[i] = Ivl(lo - abss * ef, hi + abss * ef)');
  lines.push('    end');
  lines.push('    return out');
  lines.push('end');
  lines.push('');
  lines.push('function V_interval(bx::Ivl, by::Ivl)::Ivl');
  lines.push('    a1 = irelu.(iaffine(W1, b1, [bx, by]))');
  lines.push('    a2 = irelu.(iaffine(W2, b2, a1))');
  lines.push('    out = iaffine(reshape(W3, 1, :), [b3], a2)[1]');
  lines.push('    return out');
  lines.push('end');
  lines.push('');

  const jlRegionChecks = (region: Region2D, name: string) => {
    if (region.kind === 'box') {
      lines.push(
        `hits_${name}(bx::Ivl, by::Ivl) = bx.lo <= ${toPlainDecimal(region.x.hi)} && bx.hi >= ${toPlainDecimal(region.x.lo)} && by.lo <= ${toPlainDecimal(region.y.hi)} && by.hi >= ${toPlainDecimal(region.y.lo)}`
      );
      lines.push(
        `inside_${name}(bx::Ivl, by::Ivl) = bx.lo >= ${toPlainDecimal(region.x.lo)} && bx.hi <= ${toPlainDecimal(region.x.hi)} && by.lo >= ${toPlainDecimal(region.y.lo)} && by.hi <= ${toPlainDecimal(region.y.hi)}`
      );
    } else {
      lines.push(`function hits_${name}(bx::Ivl, by::Ivl)`);
      lines.push(`    dx = bx.lo > ${toPlainDecimal(region.cx)} ? bx.lo - ${toPlainDecimal(region.cx)} : (bx.hi < ${toPlainDecimal(region.cx)} ? ${toPlainDecimal(region.cx)} - bx.hi : 0.0)`);
      lines.push(`    dy = by.lo > ${toPlainDecimal(region.cy)} ? by.lo - ${toPlainDecimal(region.cy)} : (by.hi < ${toPlainDecimal(region.cy)} ? ${toPlainDecimal(region.cy)} - by.hi : 0.0)`);
      lines.push(`    return dx*dx + dy*dy <= ${toPlainDecimal(region.radiusSq)}`);
      lines.push('end');
      lines.push(`inside_${name}(bx::Ivl, by::Ivl) = false`);
    }
  };

  jlRegionChecks(spec.initSet, 'init');
  jlRegionChecks(spec.unsafeSet, 'unsafe');
  if (spec.targetSet) jlRegionChecks(spec.targetSet, 'target');

  lines.push('');
  lines.push('function verify_ibp(grid_n::Int = 16, max_depth::Int = 6)');
  lines.push(`    dx_dom = (${toPlainDecimal(spec.domain[0].hi)} - ${toPlainDecimal(spec.domain[0].lo)}) / grid_n`);
  lines.push(`    dy_dom = (${toPlainDecimal(spec.domain[1].hi)} - ${toPlainDecimal(spec.domain[1].lo)}) / grid_n`);
  lines.push('    queue = Tuple{Ivl, Ivl, Int}[]');
  lines.push('    for iy in 0:(grid_n-1), ix in 0:(grid_n-1)');
  lines.push(`        push!(queue, (Ivl(${toPlainDecimal(spec.domain[0].lo)} + ix*dx_dom, ${toPlainDecimal(spec.domain[0].lo)} + (ix+1)*dx_dom), Ivl(${toPlainDecimal(spec.domain[1].lo)} + iy*dy_dom, ${toPlainDecimal(spec.domain[1].lo)} + (iy+1)*dy_dom), 0))`);
  lines.push('    end');
  lines.push('    verified_cells = 0; undecided = 0; total = 0');
  lines.push('    while !isempty(queue)');
  lines.push('        bx, by, depth = popfirst!(queue)');
  lines.push('        total += 1');
  lines.push('        vb = V_interval(bx, by)');
  lines.push(`        ok = (!hits_init(bx, by) || vb.hi <= ${toPlainDecimal(spec.initUpperBound)}) && (!hits_unsafe(bx, by) || ${spec.unsafeStrict ? `vb.lo > ${toPlainDecimal(spec.unsafeLowerBound)}` : `vb.lo >= ${toPlainDecimal(spec.unsafeLowerBound)}`})`);

  if (spec.mode === 'invariant') {
    const [nbxExpr, nbyExpr] = spec.branches[0].juliaIntervalExpr('bx', 'by');
    lines.push('        if ok && vb.lo <= 0.0');
    lines.push(`            nbx = ${nbxExpr}`);
    lines.push(`            nby = ${nbyExpr}`);
    lines.push('            ok = V_interval(nbx, nby).hi <= 0.0');
    lines.push('        end');
  } else {
    const [nbx1, nby1] = spec.branches[0].juliaIntervalExpr('bx', 'by');
    const [nbx2, nby2] = spec.branches[1].juliaIntervalExpr('bx', 'by');
    lines.push('        ok = ok && (vb.lo >= 0.0)');
    lines.push('        if ok && !inside_target(bx, by) && !inside_unsafe(bx, by)');
    lines.push(`            v1 = V_interval(${nbx1}, ${nby1})`);
    lines.push(`            v2 = V_interval(${nbx2}, ${nby2})`);
    lines.push(`            diff_hi = isub(iadd(iscale(${toPlainDecimal(spec.branches[0].probability)}, v1), iscale(${toPlainDecimal(spec.branches[1].probability)}, v2)), vb).hi`);
    lines.push(`            ok = diff_hi <= -${toPlainDecimal(spec.epsilon)}`);
    lines.push('        end');
  }

  lines.push('        if ok');
  lines.push('            verified_cells += 1');
  lines.push('        elseif depth < max_depth');
  lines.push('            mx = 0.5 * (bx.lo + bx.hi); my = 0.5 * (by.lo + by.hi)');
  lines.push('            push!(queue, (Ivl(bx.lo, mx), Ivl(by.lo, my), depth + 1))');
  lines.push('            push!(queue, (Ivl(mx, bx.hi), Ivl(by.lo, my), depth + 1))');
  lines.push('            push!(queue, (Ivl(bx.lo, mx), Ivl(my, by.hi), depth + 1))');
  lines.push('            push!(queue, (Ivl(mx, bx.hi), Ivl(my, by.hi), depth + 1))');
  lines.push('        else');
  lines.push('            undecided += 1');
  lines.push('        end');
  lines.push('    end');
  lines.push('    println("Julia IBP Result: total=$total verified=$verified_cells undecided=$undecided")');
  lines.push('end');
  lines.push('');
  lines.push('verify_ibp(16, 6)');
  lines.push('');
  return lines.join('\n');
}

export function generateMatlabScript(mlp: ReLUMLP, spec: BenchmarkSpec): string {
  const h1 = mlp.hidden1;
  const h2 = mlp.hidden2;
  const lines: string[] = [];
  const lit = (n: number) => toPlainDecimal(n);

  lines.push(`% NeuroCert MATLAB / GNU Octave Verification & Phase-Space Script`);
  lines.push(`% Benchmark: ${spec.name} (${spec.certificateType})`);
  lines.push(`% Architecture: 2 -> ${h1} -> ${h2} -> 1 (ReLU)`);
  lines.push(`% Dynamics: ${spec.description}`);
  lines.push('');
  lines.push(`W1 = ${formatMatrixLiteral(mlp.W1, h1, 2, '; ')};`);
  lines.push(`b1 = ${formatVectorLiteral(mlp.b1, '; ')};`);
  lines.push(`W2 = ${formatMatrixLiteral(mlp.W2, h2, h1, '; ')};`);
  lines.push(`b2 = ${formatVectorLiteral(mlp.b2, '; ')};`);
  lines.push(`W3 = ${formatVectorLiteral(mlp.W3, ' ')};`);
  lines.push(`b3 = ${toPlainDecimal(mlp.b3[0])};`);
  lines.push('');
  lines.push('function v = eval_V(X, Y, W1, b1, W2, b2, W3, b3)');
  lines.push(`    pts = [X(:)'; Y(:)'];`);
  lines.push('    a1 = max(0, W1 * pts + b1);');
  lines.push('    a2 = max(0, W2 * a1 + b2);');
  lines.push('    v_flat = W3 * a2 + b3;');
  lines.push('    v = reshape(v_flat, size(X));');
  lines.push('end');
  lines.push('');
  lines.push(`[X, Y] = meshgrid(linspace(${lit(spec.domain[0].lo)}, ${lit(spec.domain[0].hi)}, 120), linspace(${lit(spec.domain[1].lo)}, ${lit(spec.domain[1].hi)}, 120));`);
  lines.push('V = eval_V(X, Y, W1, b1, W2, b2, W3, b3);');
  lines.push('');
  if (spec.mode === 'invariant') {
    const [nx, ny] = spec.branches[0].infixExpr('X', 'Y', lit);
    lines.push(`NX = ${nx.replace(/\*/g, '.*').replace(/\^/g, '.^')};`);
    lines.push(`NY = ${ny.replace(/\*/g, '.*').replace(/\^/g, '.^')};`);
    lines.push('VN = eval_V(NX, NY, W1, b1, W2, b2, W3, b3);');
    lines.push('ind_viol = sum(sum((V <= 0) & (VN > 0)));');
    lines.push(`fprintf('Grid inductive violations (120x120): %d\\n', ind_viol);`);
  } else {
    const [nx1, ny1] = spec.branches[0].infixExpr('X', 'Y', lit);
    const [nx2, ny2] = spec.branches[1].infixExpr('X', 'Y', lit);
    lines.push(`V1 = eval_V(${nx1.replace(/\*/g, '.*')}, ${ny1.replace(/\*/g, '.*')}, W1, b1, W2, b2, W3, b3);`);
    lines.push(`V2 = eval_V(${nx2.replace(/\*/g, '.*')}, ${ny2.replace(/\*/g, '.*')}, W1, b1, W2, b2, W3, b3);`);
    lines.push(`EV = ${lit(spec.branches[0].probability)} * V1 + ${lit(spec.branches[1].probability)} * V2;`);
    lines.push(`fprintf('Min V on grid: %.6f, Max E[V]-V: %.6f\\n', min(V(:)), max(EV(:) - V(:)));`);
  }
  lines.push('');
  lines.push('figure; hold on; grid on; box on;');
  lines.push(`contour(X, Y, V, [0 0], 'k', 'LineWidth', 2);`);
  lines.push(`title('${spec.name} — Zero-Level Set V(x,y) = 0');`);
  lines.push("xlabel('x'); ylabel('y'); axis equal;");
  lines.push('');
  return lines.join('\n');
}
