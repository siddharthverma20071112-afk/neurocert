import React, { useState } from 'react';
import type { ReLUMLP } from '../ml/mlp.ts';
import type { BenchmarkSpec } from '../systems/benchmarks.ts';
import type { ConditionStatus, VerificationReport } from '../verifier/ibpVerifier.ts';

interface VerificationTablesProps {
  spec: BenchmarkSpec;
  mlp: ReLUMLP;
  report: VerificationReport | null;
  revision: number;
  onPruneWeights: () => void;
}

function statusClass(status: ConditionStatus | 'PENDING'): string {
  if (status === 'VERIFIED') return 'status-verified';
  if (status === 'COUNTEREXAMPLES') return 'status-cex';
  if (status === 'UNDECIDED') return 'status-undecided';
  return '';
}

function formatMatrix(arr: Float64Array, rows: number, cols: number): string {
  const lines: string[] = [];
  for (let r = 0; r < rows; r++) {
    const rowStr: string[] = [];
    for (let c = 0; c < cols; c++) {
      const val = arr[r * cols + c];
      if (val === 0) {
        rowStr.push('  0.0000');
      } else {
        const s = val.toFixed(4);
        rowStr.push(s.padStart(8, ' '));
      }
    }
    lines.push(`[${rowStr.join(' ')}]`);
  }
  return lines.join('\n');
}

export const VerificationTables: React.FC<VerificationTablesProps> = ({
  spec,
  mlp,
  report,
  onPruneWeights,
}) => {
  const [inspectLayer, setInspectLayer] = useState<'none' | 'W1' | 'W2' | 'W3'>('W1');
  const sparsity = mlp.getSparsitySummary(1e-4);

  const defaultConds =
    spec.mode === 'invariant'
      ? [
          { id: 'init', label: 'Initial Set (X_I)', conditionText: 'V(x) <= 0' },
          { id: 'unsafe', label: 'Unsafe Set (X_U)', conditionText: 'V(x) > 0' },
          { id: 'inductive', label: 'Inductive Step (D)', conditionText: 'V(x) <= 0 => V(f(x)) <= 0' },
        ]
      : [
          { id: 'nonneg', label: 'Non-Negativity (D)', conditionText: 'V(x) >= 0' },
          { id: 'init', label: 'Initial Bound (X_I)', conditionText: 'V(x) <= 0.2' },
          { id: 'unsafe', label: 'Unsafe Bound (X_U)', conditionText: 'V(x) >= 1.0' },
          { id: 'supermartingale', label: 'Drift Decrease', conditionText: 'E[V(x\')] <= V(x) - 0.005' },
        ];

  return (
    <div className="tables-pane">
      <div className="section-bar">
        <span>Formal Condition &amp; Sparsity Inspector</span>
        <span className="section-bar-meta">
          Arch: 2-{mlp.hidden1}-{mlp.hidden2}-1 | Active: {sparsity.activeParams}/{sparsity.totalParams}
        </span>
      </div>
      <div className="tables-scroll">
        <div>
          <div className="table-title-row">
            <span>Condition Verification Status (Sound IBP)</span>
            <span className={`mono ${statusClass(report ? report.status : 'PENDING')}`}>
              {report ? report.status : 'PENDING'}
            </span>
          </div>
          <table className="acad-table">
            <thead>
              <tr>
                <th>Condition</th>
                <th>Predicate</th>
                <th className="num">Proven</th>
                <th className="num">CEX</th>
                <th className="num">Undec</th>
                <th>Status</th>
              </tr>
            </thead>
            <tbody>
              {report
                ? report.conditionReports.map((c) => (
                    <tr key={c.id}>
                      <td>{c.label}</td>
                      <td>{c.conditionText}</td>
                      <td className="num">{c.provenCells}</td>
                      <td className="num">{c.cexCount}</td>
                      <td className="num">{c.undecidedCells}</td>
                      <td className={statusClass(c.status)}>{c.status}</td>
                    </tr>
                  ))
                : defaultConds.map((c) => (
                    <tr key={c.id}>
                      <td>{c.label}</td>
                      <td>{c.conditionText}</td>
                      <td className="num">-</td>
                      <td className="num">-</td>
                      <td className="num">-</td>
                      <td>PENDING</td>
                    </tr>
                  ))}
            </tbody>
          </table>
        </div>

        <div>
          <div className="table-title-row">
            <span>
              ReLU Weight Sparsity (|w| &gt; 1e-4: {sparsity.activeParams} active,{' '}
              {sparsity.prunedParams} pruned, {(sparsity.sparsityRatio * 100).toFixed(1)}%)
            </span>
            <button
              type="button"
              className="acad-btn"
              style={{ padding: '1px 6px', fontSize: '11px' }}
              onClick={onPruneWeights}
              title="Zero out weights with |w| < 1e-4 and re-verify via IBP"
            >
              Snap Prune (&lt;1e-4)
            </button>
          </div>
          <table className="acad-table">
            <thead>
              <tr>
                <th>Tensor</th>
                <th>Shape</th>
                <th className="num">Active</th>
                <th className="num">Pruned</th>
                <th className="num">L1 Norm</th>
                <th className="num">Max |w|</th>
              </tr>
            </thead>
            <tbody>
              {sparsity.layers.map((l) => (
                <tr key={l.name}>
                  <td>{l.name}</td>
                  <td>{l.shape}</td>
                  <td className="num">{l.active}</td>
                  <td className="num">{l.pruned}</td>
                  <td className="num">{l.l1Norm.toFixed(4)}</td>
                  <td className="num">{l.maxAbs.toFixed(4)}</td>
                </tr>
              ))}
            </tbody>
          </table>

          <div className="form-row" style={{ marginTop: '6px', marginBottom: '2px' }}>
            <label htmlFor="inspect-layer-select" className="mono" style={{ fontSize: '11px' }}>
              Inspect Tensor Entries:
            </label>
            <select
              id="inspect-layer-select"
              value={inspectLayer}
              onChange={(e) => setInspectLayer(e.target.value as 'none' | 'W1' | 'W2' | 'W3')}
              style={{ width: '130px', fontSize: '11px' }}
            >
              <option value="W1">W1 ({mlp.hidden1}x2)</option>
              <option value="W2">W2 ({mlp.hidden2}x{mlp.hidden1})</option>
              <option value="W3">W3 (1x{mlp.hidden2})</option>
              <option value="none">(Collapsed)</option>
            </select>
          </div>

          {inspectLayer !== 'none' && (
            <pre className="weight-matrix-pre">
              {inspectLayer === 'W1'
                ? formatMatrix(mlp.W1, mlp.hidden1, 2)
                : inspectLayer === 'W2'
                ? formatMatrix(mlp.W2, mlp.hidden2, mlp.hidden1)
                : formatMatrix(mlp.W3, 1, mlp.hidden2)}
            </pre>
          )}
        </div>
      </div>
    </div>
  );
};
