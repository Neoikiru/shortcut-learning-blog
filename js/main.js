/**
 * Main interactive controller for "Right Answer, Wrong Reason".
 * Wires:
 *   - Section 1: Real offline ResNet-18 counterfactual swap + occlusion inspector
 *   - Section 2 & 4: Unified 2D JS MLP playground (ERM, Group DRO, Augment, DFR)
 *   - Section 3: Live spurious-correlation phase-transition sweep (50% -> 99%)
 */

import { generateDataset, generateBalancedDataset, randomizeBackground } from './data.js';
import { MLP } from './mlp.js';
import {
  drawOcclusionCanvas,
  drawDecisionBoundary,
  drawLearningCurve,
  drawPhaseTransitionChart,
} from './viz.js';

// ============================================================================
// 1. SECTION 1: REAL RESNET-18 HUSKY VS WOLF CARD
// ============================================================================

async function initSection1() {
  const canvas = document.getElementById('cnn-canvas');
  if (!canvas) return;

  const elAnimalBtns = document.querySelectorAll('[data-animal]');
  const btnSwap = document.getElementById('btn-swap-bg');
  const chkHeatmap = document.getElementById('chk-heatmap');
  const elPredLabel = document.getElementById('cnn-pred-label');
  const elPredBadge = document.getElementById('cnn-pred-badge');
  const elTrueLabel = document.getElementById('cnn-true-label');
  const elBgLabel = document.getElementById('cnn-bg-label');
  const elBarHusky = document.getElementById('bar-husky');
  const elBarWolf = document.getElementById('bar-wolf');
  const elPctHusky = document.getElementById('pct-husky');
  const elPctWolf = document.getElementById('pct-wolf');
  const elHoverReadout = document.getElementById('cnn-hover-readout');

  let cnnData = null;
  try {
    const resp = await fetch('./assets/husky_wolf_cnn.json');
    cnnData = await resp.json();
  } catch (err) {
    elHoverReadout.textContent =
      'Could not load assets/husky_wolf_cnn.json (serve via HTTP or GitHub Pages).';
    return;
  }

  // Preload all 4 counterfactual images
  const images = {};
  const loadPromises = Object.entries(cnnData.cases).map(([key, c]) => {
    return new Promise((resolve) => {
      const img = new Image();
      img.onload = () => {
        images[key] = img;
        resolve();
      };
      img.onerror = resolve;
      img.src = `./${c.image}`;
    });
  });
  await Promise.all(loadPromises);

  const state = {
    animal: 'husky',
    bg: 'grass',
    showHeatmap: false,
    hoverCell: null,
  };

  function currentKey() {
    return `${state.animal}_${state.bg}`;
  }

  function render() {
    const key = currentKey();
    const c = cnnData.cases[key];
    const img = images[key];
    if (!c) return;

    drawOcclusionCanvas(canvas, img, c, {
      showHeatmap: state.showHeatmap,
      hoverCell: state.hoverCell,
    });

    const isCorrect = c.pred_label === c.true_label;
    elPredLabel.textContent = `${c.pred_label} (${(c.confidence * 100).toFixed(1)}%)`;
    elPredBadge.textContent = isCorrect ? 'Correct' : 'Wrong — Fooled by background!';
    elPredBadge.className = `status-pill ${isCorrect ? 'pill-ok' : 'pill-danger'}`;
    elTrueLabel.textContent = c.true_label;
    elBgLabel.textContent = c.background;

    const pH = (c.p_husky * 100).toFixed(1);
    const pW = (c.p_wolf * 100).toFixed(1);
    elBarHusky.style.width = `${pH}%`;
    elBarWolf.style.width = `${pW}%`;
    elPctHusky.textContent = `${pH}%`;
    elPctWolf.textContent = `${pW}%`;

    btnSwap.textContent =
      state.bg === 'grass' ? 'Swap Background → Snow' : 'Swap Background → Grass';

    if (state.hoverCell) {
      const drop = c.occlusion_logit_drop[state.hoverCell.r][state.hoverCell.c];
      elHoverReadout.textContent = `Occluding this patch changes ${c.pred_label} logit margin by ${drop >= 0 ? '-' : '+'}${Math.abs(drop).toFixed(2)} (max drop: ${c.max_logit_drop.toFixed(2)})`;
    } else if (state.showHeatmap) {
      elHoverReadout.textContent =
        'Warm regions = highest logit drop when occluded. Hover image to inspect patches.';
    } else {
      elHoverReadout.textContent =
        'Click "Swap Background" to test causality, or enable Occlusion Heatmap to see where ResNet-18 looks.';
    }
  }

  elAnimalBtns.forEach((btn) => {
    btn.addEventListener('click', () => {
      state.animal = btn.dataset.animal;
      state.bg = state.animal === 'husky' ? 'grass' : 'snow';
      elAnimalBtns.forEach((b) => b.classList.toggle('active', b === btn));
      render();
    });
  });

  btnSwap.addEventListener('click', () => {
    state.bg = state.bg === 'grass' ? 'snow' : 'grass';
    render();
  });

  chkHeatmap.addEventListener('change', () => {
    state.showHeatmap = chkHeatmap.checked;
    render();
  });

  canvas.addEventListener('mousemove', (e) => {
    const rect = canvas.getBoundingClientRect();
    const x = (e.clientX - rect.left) / rect.width;
    const y = (e.clientY - rect.top) / rect.height;
    const gridN = cnnData.grid_size || 14;
    const c = Math.max(0, Math.min(gridN - 1, Math.floor(x * gridN)));
    const r = Math.max(0, Math.min(gridN - 1, Math.floor(y * gridN)));
    state.hoverCell = { r, c };
    render();
  });

  canvas.addEventListener('mouseleave', () => {
    state.hoverCell = null;
    render();
  });

  render();
}

// ============================================================================
// 2. SECTION 2 & 4: UNIFIED 2D JS MLP PLAYGROUND
// ============================================================================

const STEPS_PER_FRAME = 15;
const TOTAL_ERM_STEPS = 300;
const TOTAL_DFR_STEPS = 180;
const DEFAULT_WD = 0.015;

function initPlayground() {
  const canvasBoundary = document.getElementById('mlp-canvas');
  const canvasCurve = document.getElementById('curve-canvas');
  if (!canvasBoundary || !canvasCurve) return;

  const sliderCorr = document.getElementById('slider-corr');
  const labelCorr = document.getElementById('corr-value');
  const modeBtns = document.querySelectorAll('[data-mode]');
  const btnTrain = document.getElementById('btn-train');
  const chkTrueBoundary = document.getElementById('chk-true-boundary');
  const elStepStatus = document.getElementById('mlp-step-status');
  const elBiasedAcc = document.getElementById('metric-biased-acc');
  const elWga = document.getElementById('metric-wga');
  const elWgaCard = document.getElementById('card-wga');
  const elModeNote = document.getElementById('mode-note');

  const cellEls = [
    document.getElementById('sg-0'), // Husky + Grass (y=0, s=0)
    document.getElementById('sg-1'), // Husky + Snow  (y=0, s=1)
    document.getElementById('sg-2'), // Wolf + Grass  (y=1, s=0)
    document.getElementById('sg-3'), // Wolf + Snow   (y=1, s=1)
  ];

  const MODE_NOTES = {
    erm: 'Standard ERM minimizes average training loss. At high p, the linear shortcut x₁ kills gradients before the horizontal bands in x₂ are learned.',
    group_dro:
      'Group DRO exponentially upweights whichever subgroup has the highest loss—forcing the MLP to solve the minority quadrants. (Requires group labels.)',
    augment:
      'Background Randomization breaks the spurious link (p → 50%) at the data level, leaving only the true feature x₂ predictive.',
    dfr: 'DFR trains standard ERM first, then freezes the hidden layer and retrains only the 16 output weights on 60 balanced points.',
  };

  // Fixed balanced test set for clean WGA measurement
  const valBalanced = generateBalancedDataset({ perGroup: 80, seed: 2026 });
  const dfrBalanced = generateBalancedDataset({ perGroup: 15, seed: 342 });

  const state = {
    corr: 0.95,
    mode: 'erm',
    showTrueBoundary: true,
    trainPoints: [],
    activeTrainPoints: [],
    valBiased: [],
    mlp: null,
    history: [],
    rafId: null,
    phase: 'idle', // 'train' | 'dfr' | 'done'
    dfrStep: 0,
  };

  function updateMetricsUI(biasedMetrics, balMetrics) {
    const avgPct = (biasedMetrics.avgAcc * 100).toFixed(1);
    const wgaPct = (balMetrics.worstGroupAcc * 100).toFixed(1);

    elBiasedAcc.textContent = `${avgPct}%`;
    elWga.textContent = `${wgaPct}%`;

    const wgaGood = balMetrics.worstGroupAcc >= 0.80;
    const wgaMid = balMetrics.worstGroupAcc >= 0.50 && balMetrics.worstGroupAcc < 0.80;
    elWgaCard.classList.toggle('metric-danger', !wgaGood && !wgaMid);
    elWgaCard.classList.toggle('metric-warn', wgaMid);
    elWgaCard.classList.toggle('metric-good', wgaGood);

    for (let g = 0; g < 4; g++) {
      const acc = balMetrics.groupAcc[g];
      const pct = Math.round(acc * 100);
      const el = cellEls[g];
      if (!el) continue;
      el.querySelector('.sg-val').textContent = `${pct}%`;
      el.classList.remove('sg-good', 'sg-warn', 'sg-bad');
      if (acc >= 0.85) el.classList.add('sg-good');
      else if (acc >= 0.50) el.classList.add('sg-warn');
      else el.classList.add('sg-bad');
    }
  }

  function startTraining() {
    if (state.rafId) cancelAnimationFrame(state.rafId);

    state.trainPoints = generateDataset({
      n: 300,
      correlation: state.corr,
      seed: 42,
    });
    state.valBiased = generateDataset({
      n: 200,
      correlation: state.corr,
      seed: 142,
    });
    state.activeTrainPoints =
      state.mode === 'augment'
        ? randomizeBackground(state.trainPoints, 97)
        : state.trainPoints;

    state.mlp = new MLP({ hiddenSize: 16, seed: 49, activation: 'relu' });
    state.history = [];
    state.phase = 'train';
    state.dfrStep = 0;

    elModeNote.textContent = MODE_NOTES[state.mode];

    // Record step 0
    const b0 = state.mlp.evaluate(state.valBiased);
    const t0 = state.mlp.evaluate(valBalanced);
    state.history.push({ step: 0, biasedAvg: b0.avgAcc, wga: t0.worstGroupAcc });
    updateMetricsUI(b0, t0);
    drawDecisionBoundary(canvasBoundary, state.mlp, state.activeTrainPoints, {
      showTrueBoundary: state.showTrueBoundary,
    });
    drawLearningCurve(
      canvasCurve,
      state.history,
      state.mode === 'dfr' ? TOTAL_ERM_STEPS + TOTAL_DFR_STEPS : TOTAL_ERM_STEPS
    );

    const tick = () => {
      const totalSteps =
        state.mode === 'dfr' ? TOTAL_ERM_STEPS + TOTAL_DFR_STEPS : TOTAL_ERM_STEPS;

      if (state.phase === 'train') {
        const stepMode = state.mode === 'group_dro' ? 'group_dro' : 'erm';
        for (let k = 0; k < STEPS_PER_FRAME && state.mlp.stepCount < TOTAL_ERM_STEPS; k++) {
          state.mlp.trainStep(state.activeTrainPoints, {
            mode: stepMode,
            lr: 0.06,
            momentum: 0.85,
            weightDecay: DEFAULT_WD,
            droEta: 0.08,
          });
        }

        const bm = state.mlp.evaluate(state.valBiased);
        const tm = state.mlp.evaluate(valBalanced);
        state.history.push({
          step: state.mlp.stepCount,
          biasedAvg: bm.avgAcc,
          wga: tm.worstGroupAcc,
        });
        updateMetricsUI(bm, tm);
        drawDecisionBoundary(canvasBoundary, state.mlp, state.activeTrainPoints, {
          showTrueBoundary: state.showTrueBoundary,
        });
        drawLearningCurve(canvasCurve, state.history, totalSteps);

        if (state.mlp.stepCount >= TOTAL_ERM_STEPS) {
          if (state.mode === 'dfr') {
            // Prepare Phase 2: freeze hidden weights, reset only last layer
            state.mlp.W2.fill(0);
            state.mlp.b2 = 0;
            state.mlp.vW2.fill(0);
            state.mlp.vb2 = 0;
            state.phase = 'dfr';
            elStepStatus.textContent = `Step ${TOTAL_ERM_STEPS}/${totalSteps} — Freezing hidden layer, running DFR...`;
          } else {
            state.phase = 'done';
            elStepStatus.textContent = `Done (${TOTAL_ERM_STEPS} steps)`;
            return;
          }
        } else {
          elStepStatus.textContent = `Training (${state.mlp.stepCount}/${totalSteps} steps)`;
        }
        state.rafId = requestAnimationFrame(tick);
      } else if (state.phase === 'dfr') {
        for (let k = 0; k < STEPS_PER_FRAME && state.dfrStep < TOTAL_DFR_STEPS; k++) {
          state.mlp.trainStep(dfrBalanced, {
            mode: 'erm',
            lr: 0.2,
            momentum: 0.8,
            weightDecay: 0.002,
            lastLayerOnly: true,
          });
          state.dfrStep += 1;
        }

        const bm = state.mlp.evaluate(state.valBiased);
        const tm = state.mlp.evaluate(valBalanced);
        state.history.push({
          step: TOTAL_ERM_STEPS + state.dfrStep,
          biasedAvg: bm.avgAcc,
          wga: tm.worstGroupAcc,
        });
        updateMetricsUI(bm, tm);
        drawDecisionBoundary(canvasBoundary, state.mlp, state.activeTrainPoints, {
          showTrueBoundary: state.showTrueBoundary,
        });
        drawLearningCurve(canvasCurve, state.history, totalSteps);

        if (state.dfrStep >= TOTAL_DFR_STEPS) {
          state.phase = 'done';
          elStepStatus.textContent = `Done (300 ERM + ${TOTAL_DFR_STEPS} DFR steps)`;
          return;
        }
        elStepStatus.textContent = `DFR Last-Layer Retraining (${state.dfrStep}/${TOTAL_DFR_STEPS})`;
        state.rafId = requestAnimationFrame(tick);
      }
    };

    state.rafId = requestAnimationFrame(tick);
  }

  function setCorrAndRun(corrVal) {
    const clamped = Math.max(0.50, Math.min(0.99, corrVal));
    state.corr = clamped;
    sliderCorr.value = Math.round(clamped * 100);
    labelCorr.textContent = `${Math.round(clamped * 100)}%`;
    startTraining();
  }

  function setModeAndRun(modeVal) {
    state.mode = modeVal;
    modeBtns.forEach((b) => b.classList.toggle('active', b.dataset.mode === modeVal));
    startTraining();
  }

  sliderCorr.addEventListener('input', () => {
    labelCorr.textContent = `${sliderCorr.value}%`;
  });
  sliderCorr.addEventListener('change', () => {
    setCorrAndRun(parseInt(sliderCorr.value, 10) / 100);
  });

  modeBtns.forEach((btn) => {
    btn.addEventListener('click', () => setModeAndRun(btn.dataset.mode));
  });

  btnTrain.addEventListener('click', startTraining);

  chkTrueBoundary.addEventListener('change', () => {
    state.showTrueBoundary = chkTrueBoundary.checked;
    if (state.mlp) {
      drawDecisionBoundary(canvasBoundary, state.mlp, state.activeTrainPoints, {
        showTrueBoundary: state.showTrueBoundary,
      });
    }
  });

  // Wire Section 4 quick-try buttons to jump smoothly to playground and run that mode
  document.querySelectorAll('[data-jump-mode]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const targetMode = btn.dataset.jumpMode;
      if (state.corr < 0.90) {
        state.corr = 0.95;
        sliderCorr.value = 95;
        labelCorr.textContent = '95%';
      }
      setModeAndRun(targetMode);
      document
        .getElementById('playground-section')
        ?.scrollIntoView({ behavior: 'smooth', block: 'center' });
    });
  });

  startTraining();

  return { setCorrAndRun, setModeAndRun, getCorr: () => state.corr };
}

// ============================================================================
// 3. SECTION 3: LIVE SPURIOUS-CORRELATION PHASE-TRANSITION SWEEP
// ============================================================================

function initPhaseSweep(playgroundAPI) {
  const canvas = document.getElementById('sweep-canvas');
  if (!canvas) return;

  const btnRerun = document.getElementById('btn-run-sweep');
  const wdBtns = document.querySelectorAll('[data-sweep-wd]');
  const elSweepStatus = document.getElementById('sweep-status');

  const CORRS = [0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.93, 0.95, 0.97, 0.99];
  const SEEDS = [1, 2, 3];
  const valBalanced = generateBalancedDataset({ perGroup: 80, seed: 2026 });

  let currentWd = 0.015;
  let sweepData = [];
  let hitPoints = [];
  let running = false;

  function runSweep(wd) {
    if (running) return;
    running = true;
    currentWd = wd;
    sweepData = [];
    elSweepStatus.textContent = 'Running live 2-layer MLP sweep (3 seeds × 11 correlations)...';

    let idx = 0;

    function stepOneCorr() {
      if (idx >= CORRS.length) {
        running = false;
        elSweepStatus.textContent = `Live sweep complete (L2 = ${wd}, 3-seed mean). Click any point to load in playground.`;
        hitPoints = drawPhaseTransitionChart(canvas, sweepData, playgroundAPI.getCorr());
        return;
      }

      const corr = CORRS[idx];
      let sumAvg = 0;
      let sumErmWga = 0;
      let sumDfrWga = 0;

      for (const seed of SEEDS) {
        const train = generateDataset({ n: 300, correlation: corr, seed });
        const valBiased = generateDataset({ n: 200, correlation: corr, seed: seed + 100 });
        const dfrSet = generateBalancedDataset({ perGroup: 15, seed: seed + 300 });

        const mlp = new MLP({ hiddenSize: 16, seed: seed + 7, activation: 'relu' });
        for (let s = 0; s < 300; s++) {
          mlp.trainStep(train, {
            mode: 'erm',
            lr: 0.06,
            momentum: 0.85,
            weightDecay: wd,
          });
        }
        sumAvg += mlp.evaluate(valBiased).avgAcc;
        sumErmWga += mlp.evaluate(valBalanced).worstGroupAcc;

        mlp.retrainLastLayer(dfrSet, { steps: 220, lr: 0.2, weightDecay: 0.002 });
        sumDfrWga += mlp.evaluate(valBalanced).worstGroupAcc;
      }

      const k = SEEDS.length;
      sweepData.push({
        corr,
        biasedAvg: sumAvg / k,
        ermWga: sumErmWga / k,
        dfrWga: sumDfrWga / k,
      });

      hitPoints = drawPhaseTransitionChart(canvas, sweepData, playgroundAPI.getCorr());
      idx += 1;
      requestAnimationFrame(stepOneCorr);
    }

    requestAnimationFrame(stepOneCorr);
  }

  wdBtns.forEach((btn) => {
    btn.addEventListener('click', () => {
      if (running) return;
      const wd = parseFloat(btn.dataset.sweepWd);
      wdBtns.forEach((b) => b.classList.toggle('active', b === btn));
      runSweep(wd);
    });
  });

  btnRerun.addEventListener('click', () => runSweep(currentWd));

  canvas.addEventListener('click', (e) => {
    if (!hitPoints.length) return;
    const rect = canvas.getBoundingClientRect();
    const mx = ((e.clientX - rect.left) / rect.width) * canvas.width;
    let closest = hitPoints[0];
    let bestDist = Infinity;
    for (const pt of hitPoints) {
      const dist = Math.abs(pt.x - mx);
      if (dist < bestDist) {
        bestDist = dist;
        closest = pt;
      }
    }
    if (closest && bestDist < 40) {
      playgroundAPI.setModeAndRun('erm');
      playgroundAPI.setCorrAndRun(closest.corr);
      hitPoints = drawPhaseTransitionChart(canvas, sweepData, closest.corr);
      document
        .getElementById('playground-section')
        ?.scrollIntoView({ behavior: 'smooth', block: 'center' });
    }
  });

  // Start initial live sweep slightly after page paint so Section 1/2 render first
  setTimeout(() => runSweep(currentWd), 150);
}

// ============================================================================
// BOOT
// ============================================================================

document.addEventListener('DOMContentLoaded', () => {
  initSection1();
  const playgroundAPI = initPlayground();
  if (playgroundAPI) {
    initPhaseSweep(playgroundAPI);
  }
});
