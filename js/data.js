/**
 * Seeded PRNG (Mulberry32) and synthetic 2D shortcut-learning dataset.
 *
 * Geometry (Option A - strictly 2D):
 *   x1 (horizontal): Easy linear shortcut (spurious feature s in {0, 1})
 *                    s = 0 -> x1 ~ N(-0.9, 0.28^2)
 *                    s = 1 -> x1 ~ N(+0.9, 0.28^2)
 *   x2 (vertical):   Harder nonlinear true feature (100% predictive of label y)
 *                    y = 1 (center band) -> x2 ~ Uniform(-0.60, 0.60)
 *                    y = 0 (outer bands) -> |x2| ~ Uniform(0.88, 1.50)
 *
 * Subgroups (g = 2*y + s):
 *   g = 0: (y=0, s=0) Majority
 *   g = 1: (y=0, s=1) Minority
 *   g = 2: (y=1, s=0) Minority
 *   g = 3: (y=1, s=1) Majority
 */

export function createPRNG(seed = 42) {
  let a = seed >>> 0;
  return function rand() {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function randNormal(rand) {
  // Box-Muller transform
  let u = 0;
  let v = 0;
  while (u === 0) u = rand();
  while (v === 0) v = rand();
  return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
}

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function samplePoint(y, s, rand) {
  const x1Mean = s === 1 ? 0.9 : -0.9;
  const x1 = clamp(x1Mean + 0.28 * randNormal(rand), -1.55, 1.55);

  let x2;
  if (y === 1) {
    // Center band
    x2 = (rand() * 2 - 1) * 0.60;
  } else {
    // Top or bottom outer band
    const sign = rand() < 0.5 ? -1 : 1;
    x2 = sign * (0.88 + rand() * (1.50 - 0.88));
  }

  return { x1, x2, y, s, g: 2 * y + s };
}

/**
 * Generates a dataset with spurious correlation p in [0.5, 0.99].
 * Ensures at least `minPerGroup` samples in every subgroup if possible,
 * so Group DRO and WGA are well-defined even at p = 0.99.
 */
export function generateDataset({
  n = 400,
  correlation = 0.95,
  seed = 42,
  minPerGroup = 2,
} = {}) {
  const rand = createPRNG(seed);
  const points = [];

  // Exact counts per group so small-n variance doesn't hide minority groups
  const nPerClass = Math.floor(n / 2);
  const nMaj = Math.min(
    nPerClass - minPerGroup,
    Math.max(minPerGroup, Math.round(nPerClass * correlation))
  );
  const nMin = nPerClass - nMaj;

  const counts = [
    { y: 0, s: 0, count: nMaj }, // g=0 majority
    { y: 0, s: 1, count: nMin }, // g=1 minority
    { y: 1, s: 0, count: nMin }, // g=2 minority
    { y: 1, s: 1, count: nMaj }, // g=3 majority
  ];

  for (const { y, s, count } of counts) {
    for (let i = 0; i < count; i++) {
      points.push(samplePoint(y, s, rand));
    }
  }

  // Deterministic Fisher-Yates shuffle
  for (let i = points.length - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    const tmp = points[i];
    points[i] = points[j];
    points[j] = tmp;
  }

  return points;
}

/**
 * Generates a balanced dataset (equal samples per subgroup),
 * used for DFR last-layer retraining or balanced evaluation.
 */
export function generateBalancedDataset({ perGroup = 15, seed = 999 } = {}) {
  const rand = createPRNG(seed);
  const points = [];
  for (let y = 0; y <= 1; y++) {
    for (let s = 0; s <= 1; s++) {
      for (let i = 0; i < perGroup; i++) {
        points.push(samplePoint(y, s, rand));
      }
    }
  }
  return points;
}

/**
 * Counterfactual background-randomized copy of a dataset:
 * keeps true feature x2 and label y, resamples spurious x1 with s ~ Bern(0.5).
 */
export function randomizeBackground(points, seed = 777) {
  const rand = createPRNG(seed);
  return points.map((pt) => {
    const s = rand() < 0.5 ? 0 : 1;
    const x1Mean = s === 1 ? 0.9 : -0.9;
    const x1 = clamp(x1Mean + 0.28 * randNormal(rand), -1.55, 1.55);
    return { x1, x2: pt.x2, y: pt.y, s, g: 2 * pt.y + s };
  });
}
