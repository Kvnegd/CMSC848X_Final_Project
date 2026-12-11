// Parity of agent.js against the PyTorch reference written by scripts/camgame/export_web_agent.py.
// node web/arena/agent_parity_node.js seeker|hider  -> exits 1 if the beliefs or greedy actions disagree.
const fs = require("fs"), path = require("path");
const A = require("./agent.js");
const name = process.argv[2] || "seeker", dir = path.join(__dirname, "agents");
const meta = JSON.parse(fs.readFileSync(path.join(dir, `${name}.json`)));
const buf = fs.readFileSync(path.join(dir, `${name}.bin`));
const ref = JSON.parse(fs.readFileSync(path.join(dir, `${name}_parity.json`)));
const maps = JSON.parse(fs.readFileSync(path.join(dir, "maps_obs.json")));
const ag = new A.Agent(meta, buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength));
const imgs = Buffer.from(ref.images, "base64"), map = A.mapOf(maps[ref.layout].map), mask = A.maskOf(maps[ref.layout].mask);
let worstTV = 0, sumTV = 0, agree = 0, t0 = Date.now();
for (let t = 0; t < ref.steps; t++) {
  if (t === 0) ag.reset(); else ag.commit(ref.prev_action[t]);
  const obs = { image: imgs.subarray(t * 12288, (t + 1) * 12288), map, pose: ref.pose[t], clock: ref.clock[t], mask };
  const out = ag.step(obs, null);
  let tv = 0; for (let i = 0; i < A.K; i++) tv += Math.abs(out.belief[i] - ref.belief[t][i]); tv /= 2;
  worstTV = Math.max(worstTV, tv); sumTV += tv; agree += out.action === ref.greedy[t] ? 1 : 0;
}
const ms = (Date.now() - t0) / ref.steps;
console.log(`${name}: ${ref.steps} steps, belief total variation mean ${(sumTV / ref.steps).toFixed(4)} worst ${worstTV.toFixed(4)}, greedy action agreement ${agree}/${ref.steps}, ${ms.toFixed(1)} ms per step`);
process.exit(worstTV < 0.1 && agree >= 0.95 * ref.steps ? 0 : 1);
