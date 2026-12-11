"use strict";
// Runs one trained agent (agent.js) off the main thread. Messages in: {type:"load", name}, {type:"reset", layout},
// {type:"step", image (Uint8 64*64*3), pose [4], clock [2]}. Messages out: {type:"progress", got, total},
// {type:"ready", meta}, {type:"act", action, belief (Float32 [2304]), ms}, {type:"error", message}.
importScripts("agent.js");
let agent = null, maps = null, cur = null;

async function fetchBytes(url, report) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  const total = Number(r.headers.get("Content-Length")) || 0, reader = r.body.getReader(), parts = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value); got += value.length;
    if (report) report(got, total);
  }
  const out = new Uint8Array(got); let o = 0;
  for (const p of parts) { out.set(p, o); o += p.length; }
  return out.buffer;
}

// Weights: agents/<name>.bin; hosts that do not serve .bin get agents/<name>.b64.txt (the same bytes, base64).
async function fetchWeights(name, report) {
  try { return await fetchBytes(`agents/${name}.bin`, report); }
  catch (err) {
    const txt = new TextDecoder().decode(await fetchBytes(`agents/${name}.b64.txt`, report)).replace(/\s+/g, "");
    const bin = atob(txt), out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out.buffer;
  }
}

onmessage = async e => {
  const m = e.data;
  try {
    if (m.type === "load") {
      const meta = JSON.parse(new TextDecoder().decode(await fetchBytes(`agents/${m.name}.json`)));
      if (!maps) maps = JSON.parse(new TextDecoder().decode(await fetchBytes("agents/maps_obs.json")));
      const buf = await fetchWeights(m.name, (got, total) => postMessage({ type: "progress", got, total }));
      agent = new DCAgent.Agent(meta, buf);
      postMessage({ type: "ready", meta: { name: meta.name, role: meta.role, cycle: meta.cycle, seed: meta.seed, checkpoint: meta.checkpoint } });
    } else if (m.type === "reset") {
      const o = maps[m.layout];
      if (!o) throw new Error(`no map data for ${m.layout}`);
      cur = { map: DCAgent.mapOf(o.map), mask: DCAgent.maskOf(o.mask) };
      agent.reset();
    } else if (m.type === "step") {
      const t0 = performance.now();
      const out = agent.step({ image: m.image, map: cur.map, pose: m.pose, clock: m.clock, mask: cur.mask });
      agent.commit(out.action);  // greedy action, as in our test evaluations
      postMessage({ type: "act", action: out.action, belief: out.belief, ms: performance.now() - t0, seq: m.seq }, [out.belief.buffer]);
    }
  } catch (err) {
    postMessage({ type: "error", message: String(err && err.message || err) });
  }
};
