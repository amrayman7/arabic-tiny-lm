// engine.js - the forward pass of our tiny Transformer, in plain JavaScript.
// No framework, no server: it reads model.bin + model.json (exported by
// export_web.py) and predicts the next character, exactly like train.py does in
// NumPy. Same math, same weights.

const ENGINE = (() => {
  let meta = null;
  const T = {};          // tensor name -> Float32Array view
  const rng = { s: 12345 };
  function rand() { rng.s = (rng.s * 1664525 + 1013904223) % 4294967296; return rng.s / 4294967296; }

  async function load(base) {
    base = base || '';
    meta = await fetch(base + 'model.json').then(r => r.json());
    const buf = await fetch(base + 'model.bin').then(r => r.arrayBuffer());
    const all = new Float32Array(buf);
    for (const t of meta.tensors) {
      const n = t.shape.reduce((a, b) => a * b, 1);
      T[t.name] = all.subarray(t.offset, t.offset + n);
    }
    return meta;
  }

  function layernorm(x, g, b) {
    const C = x.length;
    let mu = 0;
    for (let i = 0; i < C; i++) mu += x[i];
    mu /= C;
    let v = 0;
    for (let i = 0; i < C; i++) { const d = x[i] - mu; v += d * d; }
    v /= C;
    const inv = 1 / Math.sqrt(v + 1e-5);
    const out = new Float32Array(C);
    for (let i = 0; i < C; i++) out[i] = (x[i] - mu) * inv * g[i] + b[i];
    return out;
  }

  // y = x @ W + b, with W row-major (inDim, outDim)
  function matvec(x, W, b, outDim, inDim) {
    const out = new Float32Array(outDim);
    if (b) out.set(b);
    for (let i = 0; i < inDim; i++) {
      const xi = x[i];
      if (xi === 0) continue;
      const base = i * outDim;
      for (let o = 0; o < outDim; o++) out[o] += xi * W[base + o];
    }
    return out;
  }

  // logits for the next character, given the whole context (causal, so only the
  // last position is read at the end)
  function forward(ids) {
    const { C, L, H, F } = meta.cfg;
    const D = C / H;
    const n = ids.length;
    const X = [];
    for (let t = 0; t < n; t++) {
      const x = new Float32Array(C);
      const e = ids[t] * C, p = t * C;
      for (let c = 0; c < C; c++) x[c] = T.wte[e + c] + T.wpe[p + c];
      X.push(x);
    }
    for (let l = 0; l < L; l++) {
      const qkv = [];
      for (let t = 0; t < n; t++) {
        const h = layernorm(X[t], T['g1' + l], T['bln1' + l]);
        qkv.push(matvec(h, T['Wqkv' + l], T['bqkv' + l], 3 * C, C));
      }
      const A = [];
      const scale = 1 / Math.sqrt(D);
      for (let t = 0; t < n; t++) {
        const out = new Float32Array(C);
        const sc = new Float32Array(t + 1);
        for (let hd = 0; hd < H; hd++) {
          let mx = -Infinity;
          for (let j = 0; j <= t; j++) {
            let s = 0;
            const qo = hd * D;
            for (let d = 0; d < D; d++) s += qkv[t][qo + d] * qkv[j][C + qo + d];
            s *= scale;
            sc[j] = s;
            if (s > mx) mx = s;
          }
          let sum = 0;
          for (let j = 0; j <= t; j++) { sc[j] = Math.exp(sc[j] - mx); sum += sc[j]; }
          for (let j = 0; j <= t; j++) sc[j] /= sum;
          for (let d = 0; d < D; d++) {
            let acc = 0;
            for (let j = 0; j <= t; j++) acc += sc[j] * qkv[j][2 * C + hd * D + d];
            out[hd * D + d] = acc;
          }
        }
        A.push(out);
      }
      for (let t = 0; t < n; t++) {
        const a = matvec(A[t], T['Wp' + l], T['bp' + l], C, C);
        for (let c = 0; c < C; c++) X[t][c] += a[c];
        const h2 = layernorm(X[t], T['g2' + l], T['bln2' + l]);
        const pre = matvec(h2, T['W1' + l], T['b1' + l], F, C);
        for (let i = 0; i < F; i++) {
          const v = pre[i];
          pre[i] = 0.5 * v * (1 + Math.tanh(0.7978845608028654 * (v + 0.044715 * v * v * v)));
        }
        const m = matvec(pre, T['W2' + l], T['b2' + l], C, F);
        for (let c = 0; c < C; c++) X[t][c] += m[c];
      }
    }
    const xf = layernorm(X[n - 1], T.gf, T.blnf);
    const V = meta.cfg.V;
    const logits = new Float32Array(V);
    for (let v = 0; v < V; v++) {
      let s = 0;
      const base = v * C;
      for (let c = 0; c < C; c++) s += xf[c] * T.wte[base + c];
      logits[v] = s;
    }
    return logits;
  }

  function nextChar(ids, temperature, topK) {
    const logits = forward(ids);
    const V = logits.length;
    const idx = Array.from({ length: V }, (_, i) => i);
    if (temperature <= 0.01) {
      let best = 0;
      for (let i = 1; i < V; i++) if (logits[i] > logits[best]) best = i;
      return best;
    }
    let order = idx.slice().sort((a, b) => logits[b] - logits[a]);
    if (topK > 0) order = order.slice(0, topK);
    const scaled = order.map(i => logits[i] / temperature);
    const mx = Math.max(...scaled);
    const pr = scaled.map(s => Math.exp(s - mx));
    const sum = pr.reduce((a, b) => a + b, 0);
    let r = rand() * sum;
    for (let k = 0; k < order.length; k++) { r -= pr[k]; if (r <= 0) return order[k]; }
    return order[order.length - 1];
  }

  function encode(text) {
    const stoi = {};
    meta.vocab.forEach((ch, i) => { stoi[ch] = i; });
    return Array.from(text).map(ch => (ch in stoi ? stoi[ch] : 0));
  }

  // generate `n` characters continuing `prompt`; returns only the NEW text,
  // and calls onChar(ch, allNewText) for each character
  function generate(prompt, n, opts, onChar) {
    const { temperature = 0.85, topK = 40 } = opts || {};
    const maxT = meta.cfg.T;
    const ids = encode(prompt);
    if (ids.length === 0) ids.push(0);
    let text = '';
    for (let k = 0; k < n; k++) {
      const ctx = ids.slice(-maxT);
      const c = nextChar(ctx, temperature, topK);
      const ch = meta.vocab[c];
      text += ch;
      ids.push(c);
      if (onChar) onChar(ch, text);
    }
    return text;
  }

  return { load, forward, encode, generate, meta: () => meta };
})();

if (typeof module !== 'undefined') module.exports = ENGINE;
