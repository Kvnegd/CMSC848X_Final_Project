"use strict";
// A trained camera-tag agent in plain JavaScript (no dependencies): the forward pass of CamAgent.policy
// (dreamer/camgame_agent.py + dreamer/nm512/networks.py) for one environment. Weights come from
// scripts/camgame/export_web_agent.py (float16); web/arena/agent_parity_node.js checks this file against PyTorch.
const DCAgent = (() => {
  const N = 48, K = N * N, NA = 27, STOCH = 32, DISC = 32, DETER = 512;
  const H16 = (() => {  // float16 -> float32 lookup
    const t = new Float32Array(65536);
    for (let h = 0; h < 65536; h++) {
      const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, f = h & 0x3ff;
      t[h] = e === 0 ? s * Math.pow(2, -14) * (f / 1024) : e === 31 ? (f ? NaN : s * Infinity) : s * Math.pow(2, e - 15) * (1 + f / 1024);
    }
    return t;
  })();
  function decode(meta, buf) {
    const w = {};
    if (meta.dtype === "float32") { for (const t of meta.tensors) w[t.key] = new Float32Array(buf, t.offset, t.n); return w; }
    const u16 = new Uint16Array(buf);
    for (const t of meta.tensors) { const a = new Float32Array(t.n), o = t.offset / 2; for (let i = 0; i < t.n; i++) a[i] = H16[u16[o + i]]; w[t.key] = a; }
    return w;
  }
  const silu = x => { for (let i = 0; i < x.length; i++) x[i] = x[i] / (1 + Math.exp(-x[i])); return x; };
  function linear(W, x, out, b) {  // W [out, in] row-major
    const n = out.length, m = x.length;
    for (let r = 0; r < n; r++) {
      const o = r * m; let s0 = 0, s1 = 0, s2 = 0, s3 = 0, c = 0;
      for (; c + 3 < m; c += 4) { s0 += W[o + c] * x[c]; s1 += W[o + c + 1] * x[c + 1]; s2 += W[o + c + 2] * x[c + 2]; s3 += W[o + c + 3] * x[c + 3]; }
      for (; c < m; c++) s0 += W[o + c] * x[c];
      out[r] = (b ? b[r] : 0) + s0 + s1 + s2 + s3;
    }
    return out;
  }
  function ln(x, g, b, eps, off = 0, n = x.length) {
    let mu = 0; for (let i = 0; i < n; i++) mu += x[off + i]; mu /= n;
    let v = 0; for (let i = 0; i < n; i++) { const d = x[off + i] - mu; v += d * d; } v /= n;
    const k = 1 / Math.sqrt(v + eps);
    for (let i = 0; i < n; i++) x[off + i] = (x[off + i] - mu) * k * g[i] + b[i];
    return x;
  }
  // conv2d, stride 2, symmetric padding p, kernel k; input CHW [ci, h, w] -> [co, h/2, w/2]
  function conv(W, bias, x, ci, h, w, co, k, p) {
    // stride-2 convolution as im2col + contiguous dot products; input CHW [ci, h, w] -> [co, h/2, w/2]
    const oh = h >> 1, ow = w >> 1, plane = oh * ow, KK = ci * k * k, col = new Float32Array(plane * KK);
    for (let y = 0; y < oh; y++) for (let xq = 0; xq < ow; xq++) {
      let q = (y * ow + xq) * KK;
      for (let c = 0; c < ci; c++) {
        const xb = c * h * w;
        for (let ky = 0; ky < k; ky++) {
          const iy = 2 * y + ky - p;
          for (let kx = 0; kx < k; kx++, q++) {
            const ix = 2 * xq + kx - p;
            col[q] = iy >= 0 && iy < h && ix >= 0 && ix < w ? x[xb + iy * w + ix] : 0;
          }
        }
      }
    }
    const out = new Float32Array(co * plane);
    for (let o = 0; o < co; o++) {
      const wb = o * KK, bo = bias ? bias[o] : 0, ob = o * plane;
      for (let px = 0; px < plane; px++) {
        const cb = px * KK; let s0 = 0, s1 = 0, s2 = 0, s3 = 0, i = 0;
        for (; i + 3 < KK; i += 4) { s0 += W[wb + i] * col[cb + i]; s1 += W[wb + i + 1] * col[cb + i + 1]; s2 += W[wb + i + 2] * col[cb + i + 2]; s3 += W[wb + i + 3] * col[cb + i + 3]; }
        for (; i < KK; i++) s0 += W[wb + i] * col[cb + i];
        out[ob + px] = bo + s0 + s1 + s2 + s3;
      }
    }
    return out;
  }
  function chLN(x, c, hw, g, b) {  // layer norm over channels at every pixel (ImgChLayerNorm, eps 1e-3)
    const v = new Float32Array(c);
    for (let p = 0; p < hw; p++) {
      for (let i = 0; i < c; i++) v[i] = x[i * hw + p];
      ln(v, g, b, 1e-3);
      for (let i = 0; i < c; i++) x[i * hw + p] = v[i];
    }
    return x;
  }
  class Agent {
    constructor(meta, buf) { this.meta = meta; this.w = decode(meta, buf); this.reset(); }
    reset() { this.deter = null; this.stoch = null; this.prev = new Float32Array(NA); this.first = true; }
    encode(image, map, pose, clock) {
      const W = this.w, P = "_wm.encoder._cnn.layers.";
      let x = new Float32Array(4 * 64 * 64);
      for (let r = 0; r < 64; r++) for (let c = 0; c < 64; c++) {
        const p = r * 64 + c;
        for (let ch = 0; ch < 3; ch++) x[ch * 4096 + p] = image[p * 3 + ch] / 255 - 0.5;
        x[3 * 4096 + p] = map[p] / 255 - 0.5;
      }
      let ci = 4, h = 64;
      for (const [cw, nw, co] of [[0, 1, 32], [3, 4, 64], [6, 7, 128], [9, 10, 256]]) {
        x = conv(W[`${P}${cw}.weight`], null, x, ci, h, h, co, 4, 1); h >>= 1; ci = co;
        silu(chLN(x, co, h * h, W[`${P}${nw}.norm.weight`], W[`${P}${nw}.norm.bias`]));
      }
      const sym = v => Math.sign(v) * Math.log1p(Math.abs(v));
      const inp = Float32Array.from([...clock, ...pose].map(sym)), M = "_wm.encoder._mlp.layers.Encoder_";
      let m = silu(ln(linear(W[M + "linear0.weight"], inp, new Float32Array(256)), W[M + "norm0.weight"], W[M + "norm0.bias"], 1e-3));
      m = silu(ln(linear(W[M + "linear1.weight"], m, new Float32Array(256)), W[M + "norm1.weight"], W[M + "norm1.bias"], 1e-3));
      const e = new Float32Array(4096 + 256); e.set(x, 0); e.set(m, 4096);
      return e;
    }
    // One observation -> {action, belief}. obs: image Uint8 [64*64*3] (HWC), map Uint8 [64*64], pose [4], clock [2],
    // mask Uint8 [2304] (walkable cells). rnd: uniform sampler for the posterior; null takes its mode (parity tests).
    step(obs, rnd = Math.random) {
      const W = this.w, D = "_wm.dynamics.";
      if (this.first) { this.deter = Float32Array.from(W["init.deter"]); this.stoch = Float32Array.from(W["init.stoch"]); this.prev.fill(0); this.first = false; }
      // prior deterministic step: img_in on [stoch, prev action], then the layer-normed GRU
      const xin = new Float32Array(STOCH * DISC + NA); xin.set(this.stoch, 0); xin.set(this.prev, STOCH * DISC);
      const x = silu(ln(linear(W[D + "_img_in_layers.0.weight"], xin, new Float32Array(512)), W[D + "_img_in_layers.1.weight"], W[D + "_img_in_layers.1.bias"], 1e-3));
      const gi = new Float32Array(1024); gi.set(x, 0); gi.set(this.deter, 512);
      const parts = ln(linear(W[D + "_cell.layers.GRU_linear.weight"], gi, new Float32Array(3 * DETER)), W[D + "_cell.layers.GRU_norm.weight"], W[D + "_cell.layers.GRU_norm.bias"], 1e-3);
      const deter = new Float32Array(DETER);
      for (let i = 0; i < DETER; i++) {
        const reset = 1 / (1 + Math.exp(-parts[i])), cand = Math.tanh(reset * parts[DETER + i]), upd = 1 / (1 + Math.exp(-(parts[2 * DETER + i] - 1)));
        deter[i] = upd * cand + (1 - upd) * this.deter[i];
      }
      // posterior: obs_out on [deter, embed], 32 categoricals of 32 classes with 1% uniform mixing
      const emb = this.encode(obs.image, obs.map, obs.pose, obs.clock);
      const pi = new Float32Array(DETER + emb.length); pi.set(deter, 0); pi.set(emb, DETER);
      const ph = silu(ln(linear(W[D + "_obs_out_layers.0.weight"], pi, new Float32Array(512)), W[D + "_obs_out_layers.1.weight"], W[D + "_obs_out_layers.1.bias"], 1e-3));
      const lg = linear(W[D + "_obs_stat_layer.weight"], ph, new Float32Array(STOCH * DISC), W[D + "_obs_stat_layer.bias"]);
      const stoch = new Float32Array(STOCH * DISC);
      for (let s = 0; s < STOCH; s++) {
        const o = s * DISC; let mx = -Infinity, best = 0;
        for (let j = 0; j < DISC; j++) if (lg[o + j] > mx) { mx = lg[o + j]; best = j; }
        if (rnd) {
          let z = 0; const pr = new Float32Array(DISC);
          for (let j = 0; j < DISC; j++) { pr[j] = Math.exp(lg[o + j] - mx); z += pr[j]; }
          let u = rnd(), pick = DISC - 1;
          for (let j = 0; j < DISC; j++) { const p = 0.99 * pr[j] / z + 0.01 / DISC; if (u < p) { pick = j; break; } u -= p; }
          best = pick;
        }
        stoch[o + best] = 1;
      }
      const feat = new Float32Array(STOCH * DISC + DETER); feat.set(stoch, 0); feat.set(deter, STOCH * DISC);
      // belief over walkable cells
      const B = "_wm.heads.belief.net.";
      let b = silu(ln(linear(W[B + "0.weight"], feat, new Float32Array(512), W[B + "0.bias"]), W[B + "1.weight"], W[B + "1.bias"], 1e-5));
      b = silu(ln(linear(W[B + "3.weight"], b, new Float32Array(512), W[B + "3.bias"]), W[B + "4.weight"], W[B + "4.bias"], 1e-5));
      const bl = linear(W[B + "6.weight"], b, new Float32Array(K), W[B + "6.bias"]);
      let mx = -Infinity, nw = 0;
      for (let i = 0; i < K; i++) if (obs.mask[i]) { nw++; if (bl[i] > mx) mx = bl[i]; }
      const belief = new Float32Array(K); let z = 0;
      for (let i = 0; i < K; i++) if (obs.mask[i]) { belief[i] = Math.exp(bl[i] - mx); z += belief[i]; }
      for (let i = 0; i < K; i++) belief[i] /= z;
      // actor: [feat, GridEncoder(belief * walkable count)]
      const A = "_task_behavior.actor.";
      const gimg = new Float32Array(K); for (let i = 0; i < K; i++) gimg[i] = belief[i] * nw;
      let g = silu(conv(W[A + "grid.conv.0.weight"], W[A + "grid.conv.0.bias"], gimg, 1, N, N, 16, 3, 1));
      g = silu(conv(W[A + "grid.conv.2.weight"], W[A + "grid.conv.2.bias"], g, 16, 24, 24, 32, 3, 1));
      const ge = silu(ln(linear(W[A + "grid.fc.0.weight"], g, new Float32Array(256), W[A + "grid.fc.0.bias"]), W[A + "grid.fc.1.weight"], W[A + "grid.fc.1.bias"], 1e-5));
      const ai = new Float32Array(feat.length + 256); ai.set(feat, 0); ai.set(ge, feat.length);
      const L = A + "mlp.layers.Actor_";
      let h = silu(ln(linear(W[L + "linear0.weight"], ai, new Float32Array(512)), W[L + "norm0.weight"], W[L + "norm0.bias"], 1e-3));
      h = silu(ln(linear(W[L + "linear1.weight"], h, new Float32Array(512)), W[L + "norm1.weight"], W[L + "norm1.bias"], 1e-3));
      const al = linear(W[A + "mlp.mean_layer.weight"], h, new Float32Array(NA), W[A + "mlp.mean_layer.bias"]);
      let action = 0; for (let i = 1; i < NA; i++) if (al[i] > al[action]) action = i;
      this.deter = deter; this.stoch = stoch;
      return { action, belief, logits: al };
    }
    // The action actually taken becomes the next step's previous action (it may differ from the greedy one).
    commit(action) { this.prev.fill(0); this.prev[action] = 1; }
  }
  function maskOf(b64) {  // packed bits (numpy packbits, big-endian) -> Uint8 [2304]
    const bytes = typeof atob === "function" ? Uint8Array.from(atob(b64), c => c.charCodeAt(0)) : Uint8Array.from(Buffer.from(b64, "base64"));
    const m = new Uint8Array(K); for (let i = 0; i < K; i++) m[i] = (bytes[i >> 3] >> (7 - (i & 7))) & 1; return m;
  }
  function mapOf(b64) { return typeof atob === "function" ? Uint8Array.from(atob(b64), c => c.charCodeAt(0)) : Uint8Array.from(Buffer.from(b64, "base64")); }
  return { Agent, maskOf, mapOf, N, K, NA };
})();
if (typeof module !== "undefined") module.exports = DCAgent;
