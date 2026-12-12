/**
 * Canvas & SVG rendering utilities for the Shortcut Learning blog post:
 *  1. Section 1: Husky/Wolf image + smooth bilinear occlusion heatmap overlay
 *  2. Section 2/4: 2D MLP probability field, decision boundary, and scatter points
 *  3. Section 2/4: Live training curve (Biased Val Avg vs. Worst-Group Accuracy)
 *  4. Section 3: Phase-transition sweep chart (WGA vs. Spurious Correlation p)
 */

// Colorblind-safe palette
export const COLORS = {
  class0: '#1d6fa5', // Husky / outer bands (blue-teal)
  class1: '#d95f02', // Wolf / center band (amber-orange)
  green: '#15803d',
  red: '#dc2626',
  ink: '#1a1d21',
  muted: '#64748b',
  grid: '#e2e8f0',
};

/**
 * Draw Section 1 image + optional bilinearly-upsampled occlusion heatmap
 * and optional hover patch indicator.
 */
export function drawOcclusionCanvas(canvas, img, caseData, { showHeatmap = false, hoverCell = null } = {}) {
  const ctx = canvas.getContext('2d');
  const W = canvas.width;
  const H = canvas.height;
  ctx.clearRect(0, 0, W, H);

  if (img && img.complete) {
    ctx.drawImage(img, 0, 0, W, H);
  }

  if (showHeatmap && caseData && caseData.occlusion_heatmap) {
    const grid = caseData.occlusion_heatmap;
    const rows = grid.length;
    const cols = grid[0].length;

    // Render onto a tiny offscreen canvas, then draw with bilinear smoothing
    const off = document.createElement('canvas');
    off.width = cols;
    off.height = rows;
    const octx = off.getContext('2d');
    const imgData = octx.createImageData(cols, rows);

    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const v = Math.max(0, Math.min(1, grid[r][c]));
        // Warm inferno-like ramp: transparent -> amber -> vivid red-orange
        const idx = (r * cols + c) * 4;
        if (v < 0.08) {
          imgData.data[idx] = 0;
          imgData.data[idx + 1] = 0;
          imgData.data[idx + 2] = 0;
          imgData.data[idx + 3] = 0;
        } else {
          // Interpolate from amber (251, 191, 36) to crimson (220, 38, 38)
          const t = (v - 0.08) / 0.92;
          imgData.data[idx] = Math.round(251 + (220 - 251) * t);
          imgData.data[idx + 1] = Math.round(191 + (38 - 191) * t);
          imgData.data[idx + 2] = Math.round(36 + (38 - 36) * t);
          imgData.data[idx + 3] = Math.round(Math.pow(t, 0.75) * 195);
        }
      }
    }
    octx.putImageData(imgData, 0, 0);

    ctx.save();
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(off, 0, 0, W, H);
    ctx.restore();
  }

  // Hover occlusion patch box
  if (hoverCell && caseData) {
    const gridN = caseData.occlusion_heatmap.length;
    const cellW = W / gridN;
    const cellH = H / gridN;
    const patchFrac = 64 / 224;
    const pw = W * patchFrac;
    const ph = H * patchFrac;
    const cx = (hoverCell.c + 0.5) * cellW;
    const cy = (hoverCell.r + 0.5) * cellH;
    const x0 = Math.max(0, Math.min(W - pw, cx - pw / 2));
    const y0 = Math.max(0, Math.min(H - ph, cy - ph / 2));

    ctx.save();
    ctx.fillStyle = 'rgba(128, 128, 128, 0.48)';
    ctx.fillRect(x0, y0, pw, ph);
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 2;
    ctx.setLineDash([5, 4]);
    ctx.strokeRect(x0 + 1, y0 + 1, pw - 2, ph - 2);
    ctx.restore();
  }
}

/**
 * Draw the 2D MLP probability field, p=0.5 decision boundary,
 * optional true-boundary guide, and training data points.
 */
export function drawDecisionBoundary(canvas, mlp, points, { showTrueBoundary = true } = {}) {
  const ctx = canvas.getContext('2d');
  const W = canvas.width;
  const H = canvas.height;
  const RANGE = 1.65;

  const toCanvasX = (x1) => ((x1 + RANGE) / (2 * RANGE)) * W;
  const toCanvasY = (x2) => ((RANGE - x2) / (2 * RANGE)) * H;

  // 1. Probability field on a fast grid (66x66)
  const res = 66;
  const off = document.createElement('canvas');
  off.width = res;
  off.height = res;
  const octx = off.getContext('2d');
  const imgData = octx.createImageData(res, res);
  const probs = new Float32Array(res * res);

  for (let py = 0; py < res; py++) {
    const x2 = RANGE - (py / (res - 1)) * (2 * RANGE);
    for (let px = 0; px < res; px++) {
      const x1 = -RANGE + (px / (res - 1)) * (2 * RANGE);
      const p = mlp.predictProb(x1, x2);
      probs[py * res + px] = p;

      const idx = (py * res + px) * 4;
      // Soft pastel background: blue-teal for p=0, white at p=0.5, warm orange for p=1
      if (p < 0.5) {
        const t = (0.5 - p) * 2; // 0..1
        imgData.data[idx] = Math.round(252 - t * (252 - 186));
        imgData.data[idx + 1] = Math.round(252 - t * (252 - 222));
        imgData.data[idx + 2] = Math.round(252 - t * (252 - 242));
      } else {
        const t = (p - 0.5) * 2; // 0..1
        imgData.data[idx] = Math.round(252 - t * (252 - 253));
        imgData.data[idx + 1] = Math.round(252 - t * (252 - 213));
        imgData.data[idx + 2] = Math.round(252 - t * (252 - 177));
      }
      imgData.data[idx + 3] = 255;
    }
  }
  octx.putImageData(imgData, 0, 0);

  ctx.clearRect(0, 0, W, H);
  ctx.save();
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(off, 0, 0, W, H);
  ctx.restore();

  // 2. Subtle coordinate axes
  ctx.save();
  ctx.strokeStyle = 'rgba(100, 116, 139, 0.25)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(toCanvasX(0), 0);
  ctx.lineTo(toCanvasX(0), H);
  ctx.moveTo(0, toCanvasY(0));
  ctx.lineTo(W, toCanvasY(0));
  ctx.stroke();
  ctx.restore();

  // 3. Optional true nonlinear boundary guide (|x2| = 0.74)
  if (showTrueBoundary) {
    ctx.save();
    ctx.strokeStyle = 'rgba(26, 29, 33, 0.38)';
    ctx.lineWidth = 1.5;
    ctx.setLineDash([6, 5]);
    for (const yVal of [0.74, -0.74]) {
      const cy = toCanvasY(yVal);
      ctx.beginPath();
      ctx.moveTo(0, cy);
      ctx.lineTo(W, cy);
      ctx.stroke();
    }
    ctx.restore();
  }

  // 4. Crisp p = 0.5 contour segments (marching-squares edge crossings)
  ctx.save();
  ctx.strokeStyle = '#1a1d21';
  ctx.lineWidth = 2.4;
  ctx.beginPath();
  const cellW = W / (res - 1);
  const cellH = H / (res - 1);

  for (let py = 0; py < res - 1; py++) {
    for (let px = 0; px < res - 1; px++) {
      const p00 = probs[py * res + px] - 0.5;
      const p10 = probs[py * res + px + 1] - 0.5;
      const p01 = probs[(py + 1) * res + px] - 0.5;
      const p11 = probs[(py + 1) * res + px + 1] - 0.5;

      const pts = [];
      if ((p00 < 0) !== (p10 < 0)) {
        const t = p00 / (p00 - p10);
        pts.push([(px + t) * cellW, py * cellH]);
      }
      if ((p10 < 0) !== (p11 < 0)) {
        const t = p10 / (p10 - p11);
        pts.push([(px + 1) * cellW, (py + t) * cellH]);
      }
      if ((p01 < 0) !== (p11 < 0)) {
        const t = p01 / (p01 - p11);
        pts.push([(px + t) * cellW, (py + 1) * cellH]);
      }
      if ((p00 < 0) !== (p01 < 0)) {
        const t = p00 / (p00 - p01);
        pts.push([px * cellW, (py + t) * cellH]);
      }
      if (pts.length >= 2) {
        ctx.moveTo(pts[0][0], pts[0][1]);
        ctx.lineTo(pts[1][0], pts[1][1]);
      }
    }
  }
  ctx.stroke();
  ctx.restore();

  // 5. Scatter points (highlight minority points with a crisp dark ring)
  for (let i = 0; i < points.length; i++) {
    const pt = points[i];
    const cx = toCanvasX(pt.x1);
    const cy = toCanvasY(pt.x2);
    const isMinority = pt.y !== pt.s;

    ctx.beginPath();
    ctx.arc(cx, cy, isMinority ? 4.8 : 3.6, 0, Math.PI * 2);
    ctx.fillStyle = pt.y === 1 ? COLORS.class1 : COLORS.class0;
    ctx.fill();

    ctx.lineWidth = isMinority ? 2.0 : 1.0;
    ctx.strokeStyle = isMinority ? '#1a1d21' : 'rgba(255, 255, 255, 0.85)';
    ctx.stroke();
  }

  // 6. Axis labels directly on canvas corners
  ctx.save();
  ctx.font = '600 11px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
  ctx.fillStyle = 'rgba(26, 29, 33, 0.72)';
  ctx.textAlign = 'left';
  ctx.fillText('← Grass (s=0)', 10, H - 10);
  ctx.textAlign = 'right';
  ctx.fillText('Snow (s=1) →', W - 10, H - 10);
  ctx.textAlign = 'left';
  ctx.fillText('True feature x₂ (center band = Wolf)', 10, 18);
  ctx.restore();
}

/**
 * Draw live training curve: Biased Val Avg vs. Worst-Group Accuracy across steps.
 */
export function drawLearningCurve(canvas, history, maxSteps = 300) {
  const ctx = canvas.getContext('2d');
  const W = canvas.width;
  const H = canvas.height;
  const pad = { top: 14, right: 14, bottom: 24, left: 36 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  ctx.clearRect(0, 0, W, H);

  // Grid lines (0%, 50%, 100%)
  ctx.strokeStyle = COLORS.grid;
  ctx.lineWidth = 1;
  ctx.font = '10px ui-monospace, SFMono-Regular, Menlo, monospace';
  ctx.fillStyle = COLORS.muted;
  ctx.textAlign = 'right';

  for (const pct of [0, 50, 100]) {
    const y = pad.top + plotH * (1 - pct / 100);
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(W - pad.right, y);
    ctx.stroke();
    ctx.fillText(`${pct}%`, pad.left - 5, y + 3);
  }

  // X-axis label
  ctx.textAlign = 'center';
  ctx.fillText(`Training step (0 → ${maxSteps})`, pad.left + plotW / 2, H - 5);

  if (!history || history.length < 2) return;

  const drawLine = (key, color, dashed = false) => {
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.2;
    if (dashed) ctx.setLineDash([4, 3]);
    ctx.beginPath();
    for (let i = 0; i < history.length; i++) {
      const x = pad.left + (history[i].step / maxSteps) * plotW;
      const y = pad.top + plotH * (1 - history[i][key]);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
    ctx.restore();
  };

  drawLine('biasedAvg', COLORS.green, false);
  drawLine('wga', COLORS.red, false);
}

/**
 * Draw Section 3 Phase-Transition Sweep chart (WGA & Biased Val Avg vs. Spurious Correlation p).
 * Returns pixel coordinates of plotted points so clicks can jump the playground to that p.
 */
export function drawPhaseTransitionChart(canvas, sweepData, selectedCorr = 0.95) {
  const ctx = canvas.getContext('2d');
  const W = canvas.width;
  const H = canvas.height;
  const pad = { top: 24, right: 24, bottom: 42, left: 48 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  ctx.clearRect(0, 0, W, H);

  const minP = 0.50;
  const maxP = 0.99;
  const toX = (p) => pad.left + ((p - minP) / (maxP - minP)) * plotW;
  const toY = (val) => pad.top + plotH * (1 - val);

  // Shaded "shortcut collapse" danger zone (p >= 0.85)
  const cliffX = toX(0.85);
  ctx.fillStyle = 'rgba(220, 38, 38, 0.06)';
  ctx.fillRect(cliffX, pad.top, pad.left + plotW - cliffX, plotH);

  ctx.font = '600 10px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
  ctx.fillStyle = 'rgba(220, 38, 38, 0.72)';
  ctx.textAlign = 'right';
  ctx.fillText('Shortcut collapse zone', pad.left + plotW - 6, pad.top + 14);

  // Horizontal grid
  ctx.strokeStyle = COLORS.grid;
  ctx.lineWidth = 1;
  ctx.font = '11px ui-monospace, SFMono-Regular, Menlo, monospace';
  ctx.fillStyle = COLORS.muted;
  ctx.textAlign = 'right';
  for (const pct of [0, 25, 50, 75, 100]) {
    const y = toY(pct / 100);
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(pad.left + plotW, y);
    ctx.stroke();
    ctx.fillText(`${pct}%`, pad.left - 8, y + 4);
  }

  // Vertical ticks
  ctx.textAlign = 'center';
  for (const p of [0.50, 0.60, 0.70, 0.80, 0.90, 0.99]) {
    const x = toX(p);
    ctx.beginPath();
    ctx.moveTo(x, pad.top);
    ctx.lineTo(x, pad.top + plotH);
    ctx.strokeStyle = 'rgba(226, 232, 240, 0.65)';
    ctx.stroke();
    ctx.fillText(`${Math.round(p * 100)}%`, x, pad.top + plotH + 16);
  }

  // Axis title
  ctx.font = '600 11px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
  ctx.fillStyle = COLORS.ink;
  ctx.fillText('Spurious Correlation (p) — click any point to inspect in Playground', pad.left + plotW / 2, H - 6);

  if (!sweepData || sweepData.length === 0) return [];

  // Draw curves
  const plotSeries = (key, color, dashed = false) => {
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.6;
    if (dashed) ctx.setLineDash([6, 4]);
    ctx.beginPath();
    sweepData.forEach((d, i) => {
      const x = toX(d.corr);
      const y = toY(d[key]);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
    ctx.restore();
  };

  plotSeries('biasedAvg', COLORS.green, false);
  plotSeries('dfrWga', COLORS.class0, true);
  plotSeries('ermWga', COLORS.red, false);

  // Highlight selected correlation
  const hitPoints = [];
  for (const d of sweepData) {
    const x = toX(d.corr);
    const yErm = toY(d.ermWga);
    const yAvg = toY(d.biasedAvg);
    const isSel = Math.abs(d.corr - selectedCorr) < 0.006;

    if (isSel) {
      ctx.save();
      ctx.strokeStyle = 'rgba(26, 29, 33, 0.35)';
      ctx.lineWidth = 1.2;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(x, pad.top);
      ctx.lineTo(x, pad.top + plotH);
      ctx.stroke();
      ctx.restore();
    }

    // Points
    ctx.beginPath();
    ctx.arc(x, yAvg, isSel ? 5.5 : 3.5, 0, Math.PI * 2);
    ctx.fillStyle = COLORS.green;
    ctx.fill();
    ctx.strokeStyle = '#fff';
    ctx.lineWidth = 1.5;
    ctx.stroke();

    ctx.beginPath();
    ctx.arc(x, yErm, isSel ? 6 : 4, 0, Math.PI * 2);
    ctx.fillStyle = COLORS.red;
    ctx.fill();
    ctx.strokeStyle = '#fff';
    ctx.lineWidth = 1.5;
    ctx.stroke();

    hitPoints.push({ x, y: yErm, corr: d.corr, data: d });
  }

  return hitPoints;
}
