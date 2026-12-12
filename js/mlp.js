/**
 * Real 2-layer MLP (2 -> H -> 1) with manual forward/backward pass in vanilla JS.
 * Supports:
 *   - Standard ERM (SGD + momentum + L2 weight decay)
 *   - Group DRO (Sagawa et al., 2020: exponentiated gradient over 4 subgroup losses)
 *   - DFR (Kirichenko et al., 2023: freeze hidden layer, retrain last linear layer on balanced set)
 */

import { createPRNG } from './data.js';

function sigmoid(z) {
  if (z >= 0) {
    const ez = Math.exp(-z);
    return 1 / (1 + ez);
  }
  const ez = Math.exp(z);
  return ez / (1 + ez);
}

export class MLP {
  constructor({ hiddenSize = 16, seed = 123, activation = 'relu' } = {}) {
    this.H = hiddenSize;
    this.activation = activation;
    this.seed = seed;
    this.reset(seed);
  }

  reset(seed = this.seed) {
    this.seed = seed;
    const rand = createPRNG(seed);
    const H = this.H;

    // He / Xavier-style init
    const scale1 = this.activation === 'relu' ? Math.sqrt(2 / 2) * 0.7 : Math.sqrt(1 / 2);
    const scale2 = Math.sqrt(1 / H);

    this.W1 = new Float64Array(H * 2); // [h * 2 + i]
    this.b1 = new Float64Array(H);
    this.W2 = new Float64Array(H);
    this.b2 = 0;

    for (let i = 0; i < H * 2; i++) {
      this.W1[i] = (rand() * 2 - 1) * scale1;
    }
    for (let h = 0; h < H; h++) {
      this.b1[h] = (rand() * 2 - 1) * 0.2;
      this.W2[h] = (rand() * 2 - 1) * scale2;
    }

    // Momentum buffers
    this.vW1 = new Float64Array(H * 2);
    this.vb1 = new Float64Array(H);
    this.vW2 = new Float64Array(H);
    this.vb2 = 0;

    // Group DRO weights q_g (4 subgroups)
    this.q = [0.25, 0.25, 0.25, 0.25];
    this.stepCount = 0;
  }

  forward(x1, x2) {
    const H = this.H;
    const pre = new Float64Array(H);
    const act = new Float64Array(H);
    const W1 = this.W1;
    const b1 = this.b1;
    const W2 = this.W2;

    let logit = this.b2;
    for (let h = 0; h < H; h++) {
      const z = W1[h * 2] * x1 + W1[h * 2 + 1] * x2 + b1[h];
      pre[h] = z;
      const a = this.activation === 'relu' ? (z > 0 ? z : 0) : Math.tanh(z);
      act[h] = a;
      logit += W2[h] * a;
    }
    const prob = sigmoid(logit);
    return { pre, act, logit, prob };
  }

  predictProb(x1, x2) {
    const H = this.H;
    const W1 = this.W1;
    const b1 = this.b1;
    const W2 = this.W2;
    let logit = this.b2;
    for (let h = 0; h < H; h++) {
      const z = W1[h * 2] * x1 + W1[h * 2 + 1] * x2 + b1[h];
      const a = this.activation === 'relu' ? (z > 0 ? z : 0) : Math.tanh(z);
      logit += W2[h] * a;
    }
    return sigmoid(logit);
  }

  /**
   * Perform one full-batch gradient step.
   * mode: 'erm' | 'group_dro'
   */
  trainStep(
    points,
    {
      mode = 'erm',
      lr = 0.08,
      momentum = 0.85,
      weightDecay = 1e-3,
      droEta = 0.05,
      lastLayerOnly = false,
    } = {}
  ) {
    const H = this.H;
    const N = points.length;

    // Per-group loss & counts for Group DRO
    const groupLoss = [0, 0, 0, 0];
    const groupCount = [0, 0, 0, 0];

    // Forward pass cache
    const caches = new Array(N);
    for (let i = 0; i < N; i++) {
      const pt = points[i];
      const f = this.forward(pt.x1, pt.x2);
      const p = Math.min(Math.max(f.prob, 1e-7), 1 - 1e-7);
      const loss = -(pt.y * Math.log(p) + (1 - pt.y) * Math.log(1 - p));
      groupLoss[pt.g] += loss;
      groupCount[pt.g] += 1;
      caches[i] = f;
    }

    // Update Group DRO weights q_g if enabled
    const sampleWeights = new Float64Array(N);
    if (mode === 'group_dro') {
      let qSum = 0;
      for (let g = 0; g < 4; g++) {
        const avgG = groupCount[g] > 0 ? groupLoss[g] / groupCount[g] : 0;
        this.q[g] *= Math.exp(droEta * avgG);
        qSum += this.q[g];
      }
      for (let g = 0; g < 4; g++) {
        this.q[g] /= qSum;
      }
      for (let i = 0; i < N; i++) {
        const g = points[i].g;
        sampleWeights[i] = groupCount[g] > 0 ? this.q[g] / groupCount[g] : 0;
      }
    } else {
      const invN = 1 / N;
      for (let i = 0; i < N; i++) {
        sampleWeights[i] = invN;
      }
    }

    // Backward pass
    const gW1 = new Float64Array(H * 2);
    const gb1 = new Float64Array(H);
    const gW2 = new Float64Array(H);
    let gb2 = 0;

    for (let i = 0; i < N; i++) {
      const pt = points[i];
      const w = sampleWeights[i];
      const { pre, act, prob } = caches[i];
      const dLogit = (prob - pt.y) * w;

      gb2 += dLogit;
      for (let h = 0; h < H; h++) {
        gW2[h] += dLogit * act[h];
        if (!lastLayerOnly) {
          const dAct = dLogit * this.W2[h];
          const dPre =
            this.activation === 'relu'
              ? pre[h] > 0
                ? dAct
                : 0
              : dAct * (1 - act[h] * act[h]);
          gb1[h] += dPre;
          gW1[h * 2] += dPre * pt.x1;
          gW1[h * 2 + 1] += dPre * pt.x2;
        }
      }
    }

    // SGD + momentum + L2 weight decay update
    for (let h = 0; h < H; h++) {
      const gradW2 = gW2[h] + weightDecay * this.W2[h];
      this.vW2[h] = momentum * this.vW2[h] + gradW2;
      this.W2[h] -= lr * this.vW2[h];

      if (!lastLayerOnly) {
        this.vb1[h] = momentum * this.vb1[h] + gb1[h];
        this.b1[h] -= lr * this.vb1[h];

        for (let j = 0; j < 2; j++) {
          const idx = h * 2 + j;
          const gradW1 = gW1[idx] + weightDecay * this.W1[idx];
          this.vW1[idx] = momentum * this.vW1[idx] + gradW1;
          this.W1[idx] -= lr * this.vW1[idx];
        }
      }
    }
    this.vb2 = momentum * this.vb2 + gb2;
    this.b2 -= lr * this.vb2;

    this.stepCount += 1;
  }

  /**
   * Deep Feature Reweighting (DFR):
   * Reset only the output layer (W2, b2) and retrain it on a balanced dataset
   * while keeping hidden representations (W1, b1) frozen.
   */
  retrainLastLayer(balancedPoints, { steps = 300, lr = 0.2, weightDecay = 1e-3 } = {}) {
    this.W2.fill(0);
    this.b2 = 0;
    this.vW2.fill(0);
    this.vb2 = 0;
    for (let s = 0; s < steps; s++) {
      this.trainStep(balancedPoints, {
        mode: 'erm',
        lr,
        momentum: 0.8,
        weightDecay,
        lastLayerOnly: true,
      });
    }
  }

  evaluate(points) {
    const groupCorrect = [0, 0, 0, 0];
    const groupTotal = [0, 0, 0, 0];
    let totalCorrect = 0;
    let totalLoss = 0;

    for (let i = 0; i < points.length; i++) {
      const pt = points[i];
      const p = Math.min(Math.max(this.predictProb(pt.x1, pt.x2), 1e-7), 1 - 1e-7);
      totalLoss += -(pt.y * Math.log(p) + (1 - pt.y) * Math.log(1 - p));
      const pred = p >= 0.5 ? 1 : 0;
      const ok = pred === pt.y ? 1 : 0;
      totalCorrect += ok;
      groupCorrect[pt.g] += ok;
      groupTotal[pt.g] += 1;
    }

    const groupAcc = [0, 0, 0, 0];
    let worstGroupAcc = 1.0;
    for (let g = 0; g < 4; g++) {
      groupAcc[g] = groupTotal[g] > 0 ? groupCorrect[g] / groupTotal[g] : 0;
      if (groupTotal[g] > 0 && groupAcc[g] < worstGroupAcc) {
        worstGroupAcc = groupAcc[g];
      }
    }

    return {
      avgAcc: totalCorrect / points.length,
      worstGroupAcc,
      groupAcc,
      loss: totalLoss / points.length,
    };
  }
}
