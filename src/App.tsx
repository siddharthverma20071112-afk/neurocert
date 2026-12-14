import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  CEGISEngine,
  DEFAULT_CEGIS_HYPERPARAMS,
  type CEGISHyperparams,
  type CEGISRoundSummary,
} from './cegis/engine.ts';
import { PhaseSpaceCanvas } from './components/PhaseSpaceCanvas.tsx';
import { VerificationTables } from './components/VerificationTables.tsx';
import {
  generateCppZ3Proof,
  generateJuliaProof,
  generateMatlabScript,
  generatePythonZ3Proof,
  generateSmtLib2Proof,
} from './export/smtExport.ts';
import { interval } from './math/interval.ts';
import {
  BENCHMARK_OPTIONS,
  DEFAULT_CUSTOM_LINEAR,
  getBenchmarkSpec,
  type BenchmarkId,
  type CustomLinearParams,
} from './systems/benchmarks.ts';

function downloadTextFile(filename: string, content: string): void {
  const blob = new Blob([content], { type: 'text/plain;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

function formatRoundLog(res: CEGISRoundSummary): string {
  const rStr = String(res.round).padStart(3, ' ');
  const pct = (res.report.verifiedAreaRatio * 100).toFixed(2).padStart(6, ' ');
  const l = res.loss;
  return (
    `[R${rStr}] ep=${res.epochs} | ` +
    `loss=${l.total.toFixed(5)} (I=${l.init.toFixed(4)} U=${l.unsafe.toFixed(4)} D=${l.inductive.toFixed(4)} L1=${l.l1.toFixed(4)}) | ` +
    `IBP: chk=${res.report.totalCellsEvaluated} ver=${res.report.verifiedCells.length} split=${res.report.splitCount} und=${res.report.undecidedCells.length} area=${pct}% | ` +
    `cex=${res.report.counterexamples.length} (+${res.cexAdded}) | ` +
    `${res.roundElapsedMs.toFixed(1)}ms -> ${res.report.status}`
  );
}

export const App: React.FC = () => {
  const [benchmarkId, setBenchmarkId] = useState<BenchmarkId>('contracting_loop');
  const [customParams, setCustomParams] = useState<CustomLinearParams>(DEFAULT_CUSTOM_LINEAR);
  const [hyperparams, setHyperparams] = useState<CEGISHyperparams>(DEFAULT_CEGIS_HYPERPARAMS);
  const [isRunning, setIsRunning] = useState(false);
  const [revision, setRevision] = useState(0);
  const [logs, setLogs] = useState<string[]>([]);

  const spec = getBenchmarkSpec(benchmarkId, customParams);
  const engineRef = useRef<CEGISEngine>(new CEGISEngine(spec, hyperparams));
  const runningRef = useRef(false);
  const logEndRef = useRef<HTMLDivElement | null>(null);

  const rebuildEngine = useCallback(
    (nextId: BenchmarkId, nextCustom: CustomLinearParams, nextHp: CEGISHyperparams) => {
      runningRef.current = false;
      setIsRunning(false);
      const nextSpec = getBenchmarkSpec(nextId, nextCustom);
      engineRef.current = new CEGISEngine(nextSpec, nextHp);
      setLogs([
        `NeuroCert initialized | Benchmark: ${nextSpec.name} [${nextSpec.certificateType}]`,
        `Dynamics: ${nextSpec.description}`,
        `MLP: 2 -> ${nextHp.hidden1} -> ${nextHp.hidden2} -> 1 (ReLU), seed=${nextHp.seed}, l1=${nextHp.l1Decay}, lr=${nextHp.learningRate}, maxDepth=${nextHp.maxDepth}`,
        `Ready. Click [Step CEGIS] or [Run Loop] to begin synthesis and IBP verification.`,
      ]);
      setRevision((r) => r + 1);
    },
    []
  );

  useEffect(() => {
    rebuildEngine(benchmarkId, customParams, hyperparams);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    logEndRef.current?.scrollIntoView({ behavior: 'auto' });
  }, [logs]);

  const appendLog = useCallback((line: string) => {
    setLogs((prev) => [...prev.slice(-300), line]);
  }, []);

  const handleStep = useCallback(() => {
    const engine = engineRef.current;
    const res = engine.stepRound();
    appendLog(formatRoundLog(res));
    if (res.report.status === 'VERIFIED') {
      appendLog(
        `>>> FORMAL VERIFICATION SUCCEEDED at Round ${res.round} (100.00% domain proven sound via IBP).`
      );
      runningRef.current = false;
      setIsRunning(false);
    }
    setRevision((r) => r + 1);
  }, [appendLog]);

  useEffect(() => {
    if (!isRunning) return;
    runningRef.current = true;
    let rafId = 0;
    let roundsInRun = 0;

    const tick = () => {
      if (!runningRef.current) return;
      const engine = engineRef.current;
      const res = engine.stepRound();
      roundsInRun++;
      appendLog(formatRoundLog(res));
      setRevision((r) => r + 1);

      if (res.report.status === 'VERIFIED') {
        appendLog(
          `>>> FORMAL VERIFICATION SUCCEEDED at Round ${res.round} (100.00% domain proven sound via IBP).`
        );
        runningRef.current = false;
        setIsRunning(false);
        return;
      }
      if (roundsInRun >= 50) {
        appendLog(`>>> Run Loop paused after 50 rounds. Click [Run Loop] to continue.`);
        runningRef.current = false;
        setIsRunning(false);
        return;
      }
      rafId = window.setTimeout(tick, 16);
    };

    rafId = window.setTimeout(tick, 16);
    return () => {
      runningRef.current = false;
      window.clearTimeout(rafId);
    };
  }, [isRunning, appendLog]);

  const handleBenchmarkChange = (nextId: BenchmarkId) => {
    setBenchmarkId(nextId);
    rebuildEngine(nextId, customParams, hyperparams);
  };

  const handleReset = () => {
    rebuildEngine(benchmarkId, customParams, hyperparams);
  };

  const handleHyperparamChange = <K extends keyof CEGISHyperparams>(
    key: K,
    val: number
  ) => {
    if (!Number.isFinite(val)) return;
    const nextHp = { ...hyperparams, [key]: val };
    setHyperparams(nextHp);
    if (key === 'hidden1' || key === 'hidden2' || key === 'seed') {
      rebuildEngine(benchmarkId, customParams, nextHp);
    } else {
      engineRef.current.params = { ...nextHp };
    }
  };

  const handleCustomField = (field: keyof CustomLinearParams, val: number) => {
    if (!Number.isFinite(val)) return;
    const nextCustom = { ...customParams, [field]: val };
    setCustomParams(nextCustom);
    rebuildEngine('custom_linear', nextCustom, hyperparams);
  };

  const handleCustomBoxField = (
    boxKey: 'initBox' | 'unsafeBox',
    coordKey: 'xLo' | 'xHi' | 'yLo' | 'yHi',
    val: number
  ) => {
    if (!Number.isFinite(val)) return;
    const nextCustom = {
      ...customParams,
      [boxKey]: { ...customParams[boxKey], [coordKey]: val },
    };
    setCustomParams(nextCustom);
    rebuildEngine('custom_linear', nextCustom, hyperparams);
  };

  const handleCustomDomainField = (axis: 0 | 1, bound: 'lo' | 'hi', val: number) => {
    if (!Number.isFinite(val)) return;
    const d0 = customParams.domain[0];
    const d1 = customParams.domain[1];
    const nextD0 = axis === 0 ? interval(bound === 'lo' ? val : d0.lo, bound === 'hi' ? val : d0.hi) : d0;
    const nextD1 = axis === 1 ? interval(bound === 'lo' ? val : d1.lo, bound === 'hi' ? val : d1.hi) : d1;
    const nextCustom: CustomLinearParams = { ...customParams, domain: [nextD0, nextD1] };
    setCustomParams(nextCustom);
    rebuildEngine('custom_linear', nextCustom, hyperparams);
  };

  const handlePruneWeights = () => {
    const engine = engineRef.current;
    const pruned = engine.mlp.pruneSmallWeights(1e-4);
    const rep = engine.verifyOnly();
    appendLog(
      `[PRUNE] Snapped ${pruned} weights (|w|<1e-4) to 0.0 -> Re-verified via IBP: ${rep.status} (area=${(rep.verifiedAreaRatio * 100).toFixed(2)}%, cex=${rep.counterexamples.length}, und=${rep.undecidedCells.length})`
    );
    setRevision((r) => r + 1);
  };

  const handleExportPy = () => {
    const engine = engineRef.current;
    const content = generatePythonZ3Proof(engine.mlp, engine.spec);
    downloadTextFile(`verify_${engine.spec.id}.py`, content);
    appendLog(`[EXPORT] Downloaded verify_${engine.spec.id}.py (exact z3.RealVal encoding).`);
  };

  const handleExportSmt2 = () => {
    const engine = engineRef.current;
    const content = generateSmtLib2Proof(engine.mlp, engine.spec);
    downloadTextFile(`${engine.spec.id}.smt2`, content);
    appendLog(`[EXPORT] Downloaded ${engine.spec.id}.smt2 (standard SMT-LIB2).`);
  };

  const handleExportCpp = () => {
    const engine = engineRef.current;
    const content = generateCppZ3Proof(engine.mlp, engine.spec);
    downloadTextFile(`verify_${engine.spec.id}.cpp`, content);
    appendLog(`[EXPORT] Downloaded verify_${engine.spec.id}.cpp (C++17 z3++ API).`);
  };

  const handleExportJulia = () => {
    const engine = engineRef.current;
    const content = generateJuliaProof(engine.mlp, engine.spec);
    downloadTextFile(`verify_${engine.spec.id}.jl`, content);
    appendLog(`[EXPORT] Downloaded verify_${engine.spec.id}.jl (standalone Julia IBP verifier).`);
  };

  const handleExportMatlab = () => {
    const engine = engineRef.current;
    const content = generateMatlabScript(engine.mlp, engine.spec);
    downloadTextFile(`verify_${engine.spec.id}.m`, content);
    appendLog(`[EXPORT] Downloaded verify_${engine.spec.id}.m (MATLAB / GNU Octave script).`);
  };

  const engine = engineRef.current;

  return (
    <div className="workbench-root">
      <header className="workbench-header">
        <div>
          <span className="workbench-title">NeuroCert</span>
          <span className="workbench-subtitle">
            CEGIS Neural Certificate Synthesis &amp; Sound IBP Formal Verification Workbench
          </span>
        </div>
        <div className="workbench-status-bar">
          Round: {engine.round} | Status:{' '}
          <span
            className={
              engine.status === 'VERIFIED'
                ? 'status-verified'
                : engine.status === 'COUNTEREXAMPLES'
                ? 'status-cex'
                : engine.status === 'UNDECIDED'
                ? 'status-undecided'
                : ''
            }
          >
            {engine.status}
          </span>
        </div>
      </header>

      <div className="workbench-body">
        <aside className="control-column">
          <fieldset className="panel-group">
            <legend>1. Dynamical System Benchmark</legend>
            <div className="form-row">
              <select
                aria-label="Benchmark system"
                value={benchmarkId}
                disabled={isRunning}
                onChange={(e) => handleBenchmarkChange(e.target.value as BenchmarkId)}
              >
                {BENCHMARK_OPTIONS.map((opt) => (
                  <option key={opt.id} value={opt.id}>
                    {opt.label}
                  </option>
                ))}
              </select>
            </div>
            <div className="spec-summary">
              <div>
                <strong>Cert:</strong> {spec.certificateType}
              </div>
              <div>
                <strong>Dyn:</strong> {spec.description}
              </div>
              <div>
                <strong>Domain:</strong> [{spec.domain[0].lo}, {spec.domain[0].hi}] x [
                {spec.domain[1].lo}, {spec.domain[1].hi}]
              </div>
            </div>
          </fieldset>

          {benchmarkId === 'custom_linear' && (
            <fieldset className="panel-group">
              <legend>Custom Linear System (x' = Ax + b)</legend>
              <div className="matrix-grid">
                <span>A[1,*]:</span>
                <input
                  type="number"
                  step="0.05"
                  value={customParams.a11}
                  disabled={isRunning}
                  onChange={(e) => handleCustomField('a11', parseFloat(e.target.value))}
                />
                <input
                  type="number"
                  step="0.05"
                  value={customParams.a12}
                  disabled={isRunning}
                  onChange={(e) => handleCustomField('a12', parseFloat(e.target.value))}
                />
                <span>A[2,*]:</span>
                <input
                  type="number"
                  step="0.05"
                  value={customParams.a21}
                  disabled={isRunning}
                  onChange={(e) => handleCustomField('a21', parseFloat(e.target.value))}
                />
                <input
                  type="number"
                  step="0.05"
                  value={customParams.a22}
                  disabled={isRunning}
                  onChange={(e) => handleCustomField('a22', parseFloat(e.target.value))}
                />
                <span>b:</span>
                <input
                  type="number"
                  step="0.05"
                  value={customParams.b1}
                  disabled={isRunning}
                  onChange={(e) => handleCustomField('b1', parseFloat(e.target.value))}
                />
                <input
                  type="number"
                  step="0.05"
                  value={customParams.b2}
                  disabled={isRunning}
                  onChange={(e) => handleCustomField('b2', parseFloat(e.target.value))}
                />
              </div>
              <div className="box-grid">
                <span>D:</span>
                <input
                  type="number"
                  step="0.2"
                  value={customParams.domain[0].lo}
                  disabled={isRunning}
                  onChange={(e) => handleCustomDomainField(0, 'lo', parseFloat(e.target.value))}
                  title="Domain x min"
                />
                <input
                  type="number"
                  step="0.2"
                  value={customParams.domain[0].hi}
                  disabled={isRunning}
                  onChange={(e) => handleCustomDomainField(0, 'hi', parseFloat(e.target.value))}
                  title="Domain x max"
                />
                <input
                  type="number"
                  step="0.2"
                  value={customParams.domain[1].lo}
                  disabled={isRunning}
                  onChange={(e) => handleCustomDomainField(1, 'lo', parseFloat(e.target.value))}
                  title="Domain y min"
                />
                <input
                  type="number"
                  step="0.2"
                  value={customParams.domain[1].hi}
                  disabled={isRunning}
                  onChange={(e) => handleCustomDomainField(1, 'hi', parseFloat(e.target.value))}
                  title="Domain y max"
                />
                <span>X_I:</span>
                <input
                  type="number"
                  step="0.1"
                  value={customParams.initBox.xLo}
                  disabled={isRunning}
                  onChange={(e) => handleCustomBoxField('initBox', 'xLo', parseFloat(e.target.value))}
                  title="Init x min"
                />
                <input
                  type="number"
                  step="0.1"
                  value={customParams.initBox.xHi}
                  disabled={isRunning}
                  onChange={(e) => handleCustomBoxField('initBox', 'xHi', parseFloat(e.target.value))}
                  title="Init x max"
                />
                <input
                  type="number"
                  step="0.1"
                  value={customParams.initBox.yLo}
                  disabled={isRunning}
                  onChange={(e) => handleCustomBoxField('initBox', 'yLo', parseFloat(e.target.value))}
                  title="Init y min"
                />
                <input
                  type="number"
                  step="0.1"
                  value={customParams.initBox.yHi}
                  disabled={isRunning}
                  onChange={(e) => handleCustomBoxField('initBox', 'yHi', parseFloat(e.target.value))}
                  title="Init y max"
                />
                <span>X_U:</span>
                <input
                  type="number"
                  step="0.1"
                  value={customParams.unsafeBox.xLo}
                  disabled={isRunning}
                  onChange={(e) =>
                    handleCustomBoxField('unsafeBox', 'xLo', parseFloat(e.target.value))
                  }
                  title="Unsafe x min"
                />
                <input
                  type="number"
                  step="0.1"
                  value={customParams.unsafeBox.xHi}
                  disabled={isRunning}
                  onChange={(e) =>
                    handleCustomBoxField('unsafeBox', 'xHi', parseFloat(e.target.value))
                  }
                  title="Unsafe x max"
                />
                <input
                  type="number"
                  step="0.1"
                  value={customParams.unsafeBox.yLo}
                  disabled={isRunning}
                  onChange={(e) =>
                    handleCustomBoxField('unsafeBox', 'yLo', parseFloat(e.target.value))
                  }
                  title="Unsafe y min"
                />
                <input
                  type="number"
                  step="0.1"
                  value={customParams.unsafeBox.yHi}
                  disabled={isRunning}
                  onChange={(e) =>
                    handleCustomBoxField('unsafeBox', 'yHi', parseFloat(e.target.value))
                  }
                  title="Unsafe y max"
                />
              </div>
            </fieldset>
          )}

          <fieldset className="panel-group">
            <legend>2. Network &amp; CEGIS Parameters</legend>
            <div className="form-row">
              <label htmlFor="hp-h1">Hidden Layer 1 (H1):</label>
              <input
                id="hp-h1"
                type="number"
                min={2}
                max={48}
                step={1}
                disabled={isRunning}
                value={hyperparams.hidden1}
                onChange={(e) => handleHyperparamChange('hidden1', parseInt(e.target.value, 10))}
              />
            </div>
            <div className="form-row">
              <label htmlFor="hp-h2">Hidden Layer 2 (H2):</label>
              <input
                id="hp-h2"
                type="number"
                min={2}
                max={48}
                step={1}
                disabled={isRunning}
                value={hyperparams.hidden2}
                onChange={(e) => handleHyperparamChange('hidden2', parseInt(e.target.value, 10))}
              />
            </div>
            <div className="form-row">
              <label htmlFor="hp-l1">L1 Weight Decay (λ1):</label>
              <input
                id="hp-l1"
                type="number"
                min={0}
                max={0.1}
                step={0.0001}
                disabled={isRunning}
                value={hyperparams.l1Decay}
                onChange={(e) => handleHyperparamChange('l1Decay', parseFloat(e.target.value))}
              />
            </div>
            <div className="form-row">
              <label htmlFor="hp-lr">Adam Learning Rate:</label>
              <input
                id="hp-lr"
                type="number"
                min={0.0005}
                max={0.2}
                step={0.001}
                disabled={isRunning}
                value={hyperparams.learningRate}
                onChange={(e) => handleHyperparamChange('learningRate', parseFloat(e.target.value))}
              />
            </div>
            <div className="form-row">
              <label htmlFor="hp-ep">Epochs / CEGIS Round:</label>
              <input
                id="hp-ep"
                type="number"
                min={10}
                max={1000}
                step={10}
                disabled={isRunning}
                value={hyperparams.epochsPerRound}
                onChange={(e) =>
                  handleHyperparamChange('epochsPerRound', parseInt(e.target.value, 10))
                }
              />
            </div>
            <div className="form-row">
              <label htmlFor="hp-depth">IBP Max Subdiv Depth:</label>
              <input
                id="hp-depth"
                type="number"
                min={1}
                max={8}
                step={1}
                disabled={isRunning}
                value={hyperparams.maxDepth}
                onChange={(e) => handleHyperparamChange('maxDepth', parseInt(e.target.value, 10))}
              />
            </div>
            <div className="form-row">
              <label htmlFor="hp-seed">PRNG Seed (Mulberry32):</label>
              <input
                id="hp-seed"
                type="number"
                min={0}
                max={999999}
                step={1}
                disabled={isRunning}
                value={hyperparams.seed}
                onChange={(e) => handleHyperparamChange('seed', parseInt(e.target.value, 10))}
              />
            </div>
          </fieldset>

          <fieldset className="panel-group">
            <legend>3. CEGIS Execution Control</legend>
            <div className="btn-grid">
              <button
                type="button"
                className="acad-btn acad-btn-primary"
                disabled={isRunning}
                onClick={handleStep}
              >
                Step CEGIS
              </button>
              <button
                type="button"
                className="acad-btn acad-btn-primary"
                onClick={() => setIsRunning((r) => !r)}
              >
                {isRunning ? 'Stop Loop' : 'Run Loop'}
              </button>
              <button type="button" className="acad-btn" onClick={handleReset}>
                Reset
              </button>
              <button
                type="button"
                className="acad-btn"
                disabled={isRunning}
                onClick={() => {
                  const rep = engineRef.current.verifyOnly();
                  appendLog(
                    `[VERIFY] Standalone IBP pass: ${rep.status} | cells=${rep.totalCellsEvaluated} area=${(rep.verifiedAreaRatio * 100).toFixed(2)}% cex=${rep.counterexamples.length} und=${rep.undecidedCells.length} (${rep.runtimeMs.toFixed(1)}ms)`
                  );
                  setRevision((r) => r + 1);
                }}
              >
                Verify Only
              </button>
            </div>
          </fieldset>

          <fieldset className="panel-group">
            <legend>4. Multi-Language Proof Export</legend>
            <div className="btn-grid">
              <button type="button" className="acad-btn" onClick={handleExportSmt2}>
                Export (.smt2)
              </button>
              <button type="button" className="acad-btn" onClick={handleExportCpp}>
                Export (.cpp)
              </button>
              <button type="button" className="acad-btn" onClick={handleExportJulia}>
                Export (.jl)
              </button>
              <button type="button" className="acad-btn" onClick={handleExportMatlab}>
                Export (.m)
              </button>
              <button type="button" className="acad-btn" onClick={handleExportPy}>
                Export (.py)
              </button>
            </div>
            <div className="spec-summary" style={{ marginTop: '6px' }}>
              Core runtime: TypeScript/HTML5 Canvas. Exports standalone verifiers for SMT-LIB2,
              C++17 (z3++), Julia (IBP), MATLAB/Octave, and Python (z3-solver).
            </div>
          </fieldset>
        </aside>

        <main className="main-column">
          <PhaseSpaceCanvas
            spec={engine.spec}
            mlp={engine.mlp}
            report={engine.lastReport}
            revision={revision}
          />

          <div className="bottom-split">
            <div className="log-pane">
              <div className="section-bar">
                <span>Monospace CEGIS Verification Log</span>
                <span className="section-bar-meta">
                  Rounds: {engine.round} | Entries: {logs.length}
                </span>
              </div>
              <pre className="log-pre">
                {logs.join('\n')}
                <div ref={logEndRef} />
              </pre>
            </div>

            <VerificationTables
              spec={engine.spec}
              mlp={engine.mlp}
              report={engine.lastReport}
              revision={revision}
              onPruneWeights={handlePruneWeights}
            />
          </div>
        </main>
      </div>
    </div>
  );
};

export default App;
