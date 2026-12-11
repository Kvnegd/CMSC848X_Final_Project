// Plays full rounds in Node with the browser engine and the browser AI bot (index.html) against the trained agent
// (agent.js), exactly as the page does: the agent's own 64x64 camera, pose / 12, clock, greedy actions.
// node web/arena/agent_game_node.js seeker|hider|scripted ROUNDS
const fs = require("fs"), path = require("path");
const html = fs.readFileSync(path.join(__dirname, "index.html"), "utf8");
const block = (a, b) => { const s = html.split(a)[1]; return s.slice(s.indexOf("\n") + 1).split(b)[0]; };
const src = block("// ENGINE-BEGIN", "// ENGINE-END").replace(/if \(typeof module[^\n]*\n/, "") + block("// AI-BEGIN", "// AI-END");
const { Engine: E, AI } = new Function(src + "\nreturn { Engine, AI };")();
const A = require("./agent.js");
const who = process.argv[2] || "seeker", rounds = Number(process.argv[3] || 1);
const maps = JSON.parse(fs.readFileSync(path.join(__dirname, "agents/maps_obs.json")));
let agent = null;
if (who !== "scripted") {
  const meta = JSON.parse(fs.readFileSync(path.join(__dirname, `agents/${who}.json`)));
  const b = fs.readFileSync(path.join(__dirname, `agents/${who}.bin`));
  agent = new A.Agent(meta, b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength));
}
const role = who === "hider" ? E.HIDER : E.SEEKER, rgba = new Uint8ClampedArray(64 * 64 * 4);
const tags = [], t0 = Date.now();
for (let k = 0; k < rounds; k++) {
  const seed = 1000 + k, lay = E.MAPS[k % E.MAPS.length];
  E.useLayout(lay); AI.setup();
  const g = new E.Game(); g.reset(seed, lay);
  const opp = new AI.Bot(1 - role, "standard", E.rng32(seed ^ 0x5bd1e995)), self = new AI.Bot(role, "standard", E.rng32(seed ^ 0x1234));
  const cam = new E.Camera(E.HFOV[role], 64, 64, 2), mp = A.mapOf(maps[lay].map), mask = A.maskOf(maps[lay].mask);
  if (agent) agent.reset();
  let seen = 0;
  while (!g.done) {
    let a;
    if (agent) {
      cam.trace(g.x[role], g.y[role], g.th[role], g.opponentOf(role)); cam.toRGBA(rgba);
      const image = new Uint8Array(12288); for (let i = 0; i < 4096; i++) { image[3 * i] = rgba[4 * i]; image[3 * i + 1] = rgba[4 * i + 1]; image[3 * i + 2] = rgba[4 * i + 2]; }
      const out = agent.step({ image, map: mp, pose: [g.x[role] / 12, g.y[role] / 12, Math.sin(g.th[role]), Math.cos(g.th[role])], clock: g.clock(), mask });
      a = out.action; agent.commit(a);
    } else a = self.act(g);
    const b = opp.act(g);
    if (g.sees(E.SEEKER)) seen++;
    g.step(role === E.SEEKER ? a : b, role === E.SEEKER ? b : a);
  }
  tags.push(g.score);
  console.log(`round ${k} ${lay}: ${g.score} tags, Seeker saw the Hider on ${(100 * seen / E.ROUND).toFixed(0)}% of steps`);
}
console.log(`${who} as ${role === E.SEEKER ? "Seeker" : "Hider"} vs JS scripted bot: mean ${(tags.reduce((x, y) => x + y, 0) / tags.length).toFixed(2)} tags over ${rounds} rounds, ${((Date.now() - t0) / rounds / 1000).toFixed(0)} s per round`);
