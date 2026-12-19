// Is this speed normal for this graphics card? Generating a token reads (almost) all the weights once, so
// speed is close to proportional to memory bandwidth and inversely proportional to the size of the model.

/** The model behind the reference speeds: Llama 2 7B Q4_0, in GB. */
const REF_MODEL_GB = 3.83;

// [memory bandwidth in GB/s, measured tokens/s of the reference model]. The speeds were reported by
// llama.cpp users: https://github.com/ggml-org/llama.cpp/discussions/15013 (CUDA, without Flash Attention).
// Cards sold with different memory under one name are left out: no answer is better than a wrong one.
const CARDS = {
  'rtx 5090': [1792, 290], 'rtx 5080': [960, 182], 'rtx 5070 ti': [896, 177], 'rtx 5070': [672, 127.5], 'rtx 5060 ti': [448, 91], 'rtx 5060': [448],
  'rtx 4090': [1008, 186], 'rtx 4080 super': [736, 148], 'rtx 4080': [717, 142.5], 'rtx 4070 ti super': [672, 132], 'rtx 4070 ti': [504],
  'rtx 4070 super': [504], 'rtx 4070': [504], 'rtx 4060 ti': [288, 64], 'rtx 4060': [272],
  'rtx 3090 ti': [1008, 171], 'rtx 3090': [936, 158], 'rtx 3070 ti': [608], 'rtx 3070': [448],
  'rtx 2080 ti': [616, 107.5], 'rtx 2070 super': [448, 88], 'rtx 2060 super': [448, 60], 'gtx 1080 ti': [484, 62.5],
  'rtx 4090 laptop': [576], 'rtx 4080 laptop': [432], 'rtx 4070 laptop': [256], 'rtx 4060 laptop': [256], 'rtx 4050 laptop': [192, 43.7],
  'rtx 5090 laptop': [896, 156.5],
  'apple m1': [68], 'apple m1 pro': [200], 'apple m1 max': [400, 61], 'apple m1 ultra': [800],
  'apple m2': [100], 'apple m2 pro': [200], 'apple m2 max': [400, 66], 'apple m2 ultra': [800],
  'apple m3': [100], 'apple m3 pro': [150], 'apple m4': [120], 'apple m4 pro': [273], 'apple m5': [153],
};

/** Share of the bandwidth that is usually reached, for cards nobody measured: the cards above reach 49-87%. */
const USUAL_SHARE = { nvidia: 0.75, apple: 0.6 };

export const NORMAL_FROM = 0.75;  // at least this share of the usual speed is normal: drivers and models differ
export const MIN_WEIGHTS_GB = 2;  // smaller models are held back by other things than memory
const TOO_FAST = 1.6;             // not every token read all the weights (speculative decoding, for one)

const cardKey = (name) => (name || '').toLowerCase().replace(/nvidia|geforce|\bgpu\b|\(.*?\)/g, ' ').replace(/\s+/g, ' ').trim();

/** The speed this card usually reaches with a dense model of this size fully on it; null when unknown. */
export function usualTps(gpu, weightsGB) {
  const [bandwidth, measured] = CARDS[cardKey(gpu?.name)] || [];
  if (!bandwidth || !(weightsGB >= MIN_WEIGHTS_GB)) return null;
  const weights = (weightsGB * 2 ** 30) / 1e9; // file sizes are in GiB here, bandwidth in GB
  return measured ? (measured * REF_MODEL_GB) / weights : (bandwidth * USUAL_SHARE[gpu.vendor]) / weights;
}

/**
 * Compare a measured speed with the usual one, and say what explains the difference. Returns null when
 * there is nothing to compare with: unknown cards, several cards, and mixture-of-experts models, which
 * read only a part of their weights for each token.
 */
export function judgeSpeed({ tps, weightsGB, moe = false, gpu, gpuCount = 1, gpuPercent = null, onBattery = false, tempC = null }) {
  const usual = moe || gpuCount > 1 ? null : usualTps(gpu, weightsGB);
  if (!usual || !Number.isFinite(tps) || tps > usual * TOO_FAST) return null;
  const ratio = tps / usual;
  if (ratio >= NORMAL_FROM) return { usualTps: usual, ratio, verdict: 'normal', reasons: [] };
  const reasons = [
    gpuPercent !== null && gpuPercent < 100 && `${100 - gpuPercent}% of the model is on the CPU, and every token waits for it. Run "llm-doctor" to see what to change.`,
    onBattery && 'The laptop is on battery, so the graphics card gets less power. Plug it in and measure again.',
    tempC >= 85 && `The graphics card is at ${Math.round(tempC)} °C and may be slowing itself down. Check its fans and airflow.`,
  ].filter(Boolean);
  if (!reasons.length) reasons.push('The cause is not visible from here. Close other programs that use the graphics card, then run "llm-doctor" to check the load settings.');
  return { usualTps: usual, ratio, verdict: 'slow', reasons };
}

/** One line for people. */
export function speedLine(s) {
  return `${s.verdict === 'normal' ? 'Normal for this GPU' : 'Slow for this GPU'}: it usually reaches about ${Math.round(s.usualTps)} tokens/s with a model this size, you get ${Math.round(100 * s.ratio)}% of that`;
}

export { CARDS, REF_MODEL_GB };
