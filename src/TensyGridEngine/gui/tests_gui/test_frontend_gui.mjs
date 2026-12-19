/**
 * Exhaustive real-function Node test suite for src/TensyGridEngine/gui/index.html.
 * Executes the real <script> code in a minimal DOM harness without stubbing
 * sibling functions (e.g. syncResourcesToSelectedNodes, autoSelectClusterNodes).
 */

import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const indexPath = path.resolve(__dirname, "..", "index.html");
const html = fs.readFileSync(indexPath, "utf8");

const scripts = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)];
assert.ok(scripts.length > 0, "Expected at least one <script> block in index.html");
const js = scripts[scripts.length - 1][1];

// 1. Syntax check
new Function(js);

// 2. Check no duplicate top-level function declarations
const fnMatches = [...js.matchAll(/^\s{4}(?:async\s+)?function\s+([A-Za-z0-9_$]+)\s*\(/gm)];
const seenFns = new Map();
for (const m of fnMatches) {
  const name = m[1];
  seenFns.set(name, (seenFns.get(name) || 0) + 1);
}
const dupes = [...seenFns.entries()].filter(([, count]) => count > 1);
assert.deepEqual(dupes, [], `Duplicate function definitions found in index.html: ${JSON.stringify(dupes)}`);

// Build minimal DOM harness
function buildHarness(fetchImpl) {
  const els = {};
  const mkEl = (id, val = "") => {
    const el = {
      id,
      value: val,
      innerHTML: "",
      textContent: "",
      style: {},
      dataset: {},
      disabled: false,
      max: "",
      parentElement: { appendChild() {}, style: {} },
      classList: {
        _set: new Set(),
        add(c) { this._set.add(c); },
        remove(c) { this._set.delete(c); },
        toggle(c, f) { if (f === undefined ? !this._set.has(c) : f) this._set.add(c); else this._set.delete(c); },
        contains(c) { return this._set.has(c); },
      },
      querySelector: () => null,
      querySelectorAll: () => [],
      addEventListener() {},
      scrollIntoView() {},
      appendChild() {},
      children: [],
      getContext: () => ({
        clearRect() {}, save() {}, restore() {}, beginPath() {}, moveTo() {},
        lineTo() {}, stroke() {}, fillText() {}, arc() {}, fill() {}, setLineDash() {},
      }),
      getBoundingClientRect: () => ({ width: 400, height: 300 }),
    };
    els[id] = el;
    return el;
  };

  [
    "before-status", "after-contingency-card", "contingency-type", "contingency-element",
    "after-element-label", "after-status", "contingency-recommendations-card", "contingency-recommendations",
    "batch-n1-card", "batch-n1-meta", "batch-n1-summary", "batch-n1-body", "batch-n1-log",
    "batch-seg-unstable", "batch-seg-marginal", "batch-seg-stable", "batch-seg-error", "batch-seg-running",
    "cluster-nodes-grid", "cluster-jobs-info", "cluster-nodes-summary", "cluster-runs-card", "cluster-runs-list",
    "cluster-max-machines", "cluster-cores", "cluster-ram", "cluster-ram-per-core",
    "cluster-user", "cluster-host", "cluster-port", "cluster-partition", "cluster-email",
    "study-select", "grid-select", "run-cluster-help-box", "cont-queue-help-box",
    "cont-max-parallel", "cont-cores-per-task", "cont-ram-per-task", "cont-auto-pct",
    "toast-container",
  ].forEach((id) => mkEl(id));

  els["cluster-user"].value = "tester";
  els["cluster-host"].value = "iocex.upc.edu";
  els["cluster-port"].value = "1022";
  els["cluster-partition"].value = "all";
  els["cont-auto-pct"].value = "50";
  els["contingency-type"].value = "line";
  els["contingency-element"].value = "line_0";

  const storage = new Map();
  const sandbox = {
    document: {
      getElementById: (id) => els[id] || mkEl(id),
      createElement: (tag) => mkEl("_created_" + tag),
      querySelector: () => null,
      querySelectorAll: () => [],
      addEventListener() {},
      body: { appendChild() {} },
    },
    window: { addEventListener() {}, location: { origin: "http://127.0.0.1:8550" }, devicePixelRatio: 1 },
    localStorage: {
      getItem: (k) => (storage.has(k) ? storage.get(k) : null),
      setItem: (k, v) => storage.set(k, String(v)),
    },
    console: { log() {}, warn() {}, error() {} },
    setTimeout: () => 0,
    clearTimeout() {},
    setInterval: () => 0,
    clearInterval() {},
    requestAnimationFrame: (fn) => fn(),
    fetch: fetchImpl || (async () => ({ ok: true, json: async () => [] })),
    Date, Math, Number, String, Array, Object, Set, Map, JSON, RegExp, Error, Promise, isFinite,
  };

  vm.createContext(sandbox);
  vm.runInContext(js, sandbox);
  return { sandbox, els };
}

// 3. escapeHtml
{
  const { sandbox } = buildHarness();
  const out = sandbox.escapeHtml(`<img src="x" onerror='alert(1)&'>`);
  assert.ok(!out.includes("<img") && !out.includes("'alert"), out);
  assert.equal(out, "&lt;img src=&quot;x&quot; onerror=&#39;alert(1)&amp;&#39;&gt;");
}

// 4. renderClusterNodes escapes Slurm job names (XSS)
{
  const { sandbox, els } = buildHarness();
  sandbox.renderClusterNodes({
    nodes: [{ name: "cetus", state: "idle", cpus_idle: 40, cpus_total: 40, memory_gb: 60, memory_mb: 61440, fits_request: true }],
    summary: { total_nodes: 1, idle_nodes: 1, free_cpus: 40, total_cpus: 40, fitting_nodes: 1 },
    user_jobs: [{ job_id: "99", name: "<img src=x onerror=alert(1)>", state: "R", nodes: "1", time: "0:10" }],
  });
  const htmlOut = els["cluster-jobs-info"].innerHTML;
  assert.ok(!htmlOut.includes("<img src=x"), "Unescaped Slurm job name in jobsInfo!");
  assert.ok(htmlOut.includes("&lt;img src=x onerror=alert(1)&gt;"), htmlOut);
}

// 5. loadClusterRuns escapes metadata and uses data-* instead of inline onclick
{
  const fakeRuns = [{
    run_id: "sim_123'\"<img src=x>",
    grid_filename: "<img src=x onerror=alert(2)>",
    job_id: "777",
    kind: "simulation",
    study_type: "EMT_FAST",
    slurm_state: "<script>bad</script>",
    elapsed_seconds: 197,
    tensygrid_name: "res.tensygrid",
    already_downloaded: false,
    modified: 1700000000,
  }];
  const { sandbox, els } = buildHarness(async (url) => {
    if (url === "/api/cluster/runs") return { ok: true, json: async () => fakeRuns };
    return { ok: true, json: async () => [] };
  });
  vm.runInContext(`currentExecutionMode = 'cluster';`, sandbox);
  await sandbox.loadClusterRuns();
  const listHtml = els["cluster-runs-list"].innerHTML;
  assert.ok(!listHtml.includes("<img src=x"), "Unescaped grid_filename/run_id in Cluster Runs!");
  assert.ok(!listHtml.includes("<script>bad"), "Unescaped slurm_state in Cluster Runs!");
  assert.ok(!listHtml.includes("onclick="), "Inline onclick found in Cluster Runs!");
  assert.ok(listHtml.includes("data-run-action="), "Expected delegated data-run-action attribute");
}

// 6. displayContingencyResults handles null baseline AND uses detail payload label
{
  const { sandbox, els } = buildHarness();
  vm.runInContext(`
    contingencyBeforeData = null;
    contingencyAfterData = {
      status: "UNSTABLE", study: "EMT_FAST", margin: 5.88,
      contingency_type: "generator", element_id: "gen_4", element_name: "Gen 4",
      eigenvalues: [], critical_modes: []
    };
    displayContingencyResults();
  `, sandbox);
  assert.equal(els["after-element-label"].textContent, "generator Gen 4");
  assert.ok(els["before-status"].innerHTML.includes("No base-case result loaded"));
}

// 7. renderBatchN1Results: XSS escaping, Wall Time, Sum of Cases, Convergence Errors, auto-hide log
{
  const { sandbox, els } = buildHarness();
  els["batch-n1-log"].style.display = "block";
  vm.runInContext(`
    renderBatchN1Results({
      study: "EMT_FAST", total_contingencies: 3, completed_count: 2,
      unstable_count: 1, marginal_count: 0, stable_count: 0, error_count: 1,
      elapsed_seconds: 100,
      contingencies: [
        {
          id: 1, status: "UNSTABLE", contingency_type: "generator",
          element_id: "gen_1", element_name: "<img src=x onerror=alert(1)>",
          margin: 0.5, worst_damping: -0.02, worker: "cetus", elapsed_seconds: 200, error: null
        },
        {
          id: 2, status: "ERROR", contingency_type: "line",
          element_id: "line_2", element_name: "Line 2",
          margin: null, worst_damping: null, worker: "dops-b05", elapsed_seconds: 50,
          error: "<img src=y onerror=alert(2)>"
        }
      ],
      running_items: [],
      queued_items: [{ id: 3, contingency_type: "line", element_id: "line_3", element_name: "Line 3" }]
    });
  `, sandbox);

  const summaryHtml = els["batch-n1-summary"].innerHTML;
  const tbodyHtml = els["batch-n1-body"].innerHTML;
  assert.ok(summaryHtml.includes("Wall Time"), summaryHtml);
  assert.ok(summaryHtml.includes("Sum of Cases"), summaryHtml);
  assert.ok(summaryHtml.includes("2.5× effective speedup"), summaryHtml);
  assert.ok(summaryHtml.includes("Convergence Errors"), summaryHtml);
  assert.equal(els["batch-n1-log"].style.display, "none", "Terminal log should auto-hide once cases run/complete");
  assert.ok(!tbodyHtml.includes("<img src="), "XSS unescaped in N-1 table!");
  assert.ok(!tbodyHtml.includes("onclick="), "Inline onclick still present in N-1 table!");
  assert.ok(tbodyHtml.includes("data-inspect-id="), "Expected delegated data-inspect-id");
  assert.ok(tbodyHtml.includes("data-prio-id="), "Expected delegated data-prio-id");
}

// 8. applyRecommendedRunAnalysis preserves requested cores/RAM against REAL syncResourcesToSelectedNodes!
{
  const { sandbox, els } = buildHarness();
  vm.runInContext(`
    lastClusterNodesData = {
      nodes: [
        { name: "cetus", state: "idle", cpus_idle: 40, cpus_total: 40, memory_mb: 61440, memory_gb: 60, fits_request: true },
        { name: "dops-gpu1", state: "idle", cpus_idle: 16, cpus_total: 16, memory_mb: 122880, memory_gb: 120, fits_request: true },
        { name: "psi", state: "idle", cpus_idle: 128, cpus_total: 128, memory_mb: 245760, memory_gb: 240, fits_request: true },
        { name: "dops-b05", state: "idle", cpus_idle: 6, cpus_total: 6, memory_mb: 29000, memory_gb: 28, fits_request: true },
      ],
      summary: { total_nodes: 4, idle_nodes: 4, free_cpus: 190, total_cpus: 190, fitting_nodes: 4 },
      user_jobs: [],
    };
  `, sandbox);

  els["study-select"].value = "RMS";
  sandbox.applyRecommendedRunAnalysis();
  assert.equal(Number(els["cluster-max-machines"].value), 1);
  assert.equal(Number(els["cluster-cores"].value), 4);
  assert.equal(Number(els["cluster-ram"].value), 8);

  els["study-select"].value = "EMT_FAST";
  sandbox.applyRecommendedRunAnalysis();
  assert.equal(Number(els["cluster-max-machines"].value), 1);
  assert.equal(Number(els["cluster-cores"].value), 8);
  assert.equal(Number(els["cluster-ram"].value), 24);

  els["study-select"].value = "ALL";
  sandbox.applyRecommendedRunAnalysis();
  assert.equal(Number(els["cluster-max-machines"].value), 3);
  assert.equal(Number(els["cluster-cores"].value), 8);
  assert.equal(Number(els["cluster-ram"].value), 24);
}

// 9. applyRecommendedContQueue + autoFillContClusterQueue (50% of free slots)
{
  const fakeNodesPayload = {
    nodes: [
      { name: "dops-b05", state: "idle", available: true, cpus_idle: 6, cpus_alloc: 0, cpus_total: 6, memory_mb: 29000, memory_alloc_mb: 0, memory_gb: 28 },
      { name: "dops-b06", state: "idle", available: true, cpus_idle: 6, cpus_alloc: 0, cpus_total: 6, memory_mb: 29000, memory_alloc_mb: 0, memory_gb: 28 },
      { name: "cetus", state: "idle", available: true, cpus_idle: 40, cpus_alloc: 0, cpus_total: 40, memory_mb: 61440, memory_alloc_mb: 0, memory_gb: 60 },
    ],
    summary: { total_nodes: 3, idle_nodes: 3, free_cpus: 52, total_cpus: 52, fitting_nodes: 3 },
    user_jobs: [],
  };
  const { sandbox, els } = buildHarness(async (url) => {
    if (url === "/api/cluster/nodes") return { ok: true, json: async () => fakeNodesPayload };
    if (url === "/api/cluster/env/status") return { ok: true, json: async () => ({ ready: true }) };
    if (url === "/api/cluster/runs") return { ok: true, json: async () => [] };
    return { ok: true, json: async () => ({ connected: true, has_local_key: true, message: "ok" }) };
  });
  vm.runInContext(`
    currentData = { study: "EMT_FAST", grid_filename: "IEEE118.veragrid" };
  `, sandbox);

  await sandbox.applyRecommendedContQueue();
  assert.equal(Number(els["cont-cores-per-task"].value), 3);
  assert.equal(Number(els["cont-ram-per-task"].value), 12);
  // Free slots at 3c/12G: dops-b05=2, dops-b06=2, cetus=min(13,5)=5 -> total=9 -> 50% = 4 or 5
  const maxPar = Number(els["cont-max-parallel"].value);
  assert.ok(maxPar >= 4 && maxPar <= 5, `Unexpected auto max_parallel: ${maxPar}`);
}

// 10. timePill fixed width 98px across seconds, minutes, hours
{
  const { sandbox } = buildHarness();
  for (const sec of [12.4, 197, 4229]) {
    const pill = sandbox.timePill(sec, null);
    assert.ok(pill.includes("width:98px"), `timePill(${sec}) missing fixed width: ${pill}`);
  }
}

console.log("ALL 10 FRONTEND GUI TEST GROUPS PASSED!");
