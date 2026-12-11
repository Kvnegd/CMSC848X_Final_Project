// Node side of web/arena/parity_test.py: runs the browser engine (the ENGINE section of index.html) on given states.
const fs = require("fs");
const html = fs.readFileSync(__dirname + "/index.html", "utf8");
const after = html.split("// ENGINE-BEGIN")[1];
const src = after.slice(after.indexOf("\n") + 1).split("// ENGINE-END")[0];
const Engine = new Function(src.replace(/if \(typeof module[^\n]*\n/, "") + "\nreturn Engine;")();
const job = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
Engine.useLayout(job.layout);
const out = { images: [], rollouts: [] };
for (const s of job.views) {
  const cam = new Engine.Camera(Engine.HFOV[s.role], 64, 64, 2);
  const lab = cam.trace(s.x, s.y, s.th, { x: s.ox, y: s.oy, th: s.oth, role: 1 - s.role, frame: s.frame });
  const rgba = cam.toRGBA(new Uint8ClampedArray(64 * 64 * 4));
  const rgb = []; for (let i = 0; i < 64 * 64; i++) rgb.push(rgba[4 * i], rgba[4 * i + 1], rgba[4 * i + 2]);
  out.images.push({ rgb, inView: lab.inView });
}
for (const r of job.rollouts) {
  const g = new Engine.Game();
  g.x = [...r.x]; g.y = [...r.y]; g.th = [...r.th]; g.t = 0; g.freeze = 0; g.burst = 0; g.armed = true; g.score = 0; g.done = false;
  g.walk = [0, 0]; g.moved = [false, false];
  const traj = [];
  for (const [a, b] of r.actions) {
    const ev = g.step(a, b);
    traj.push([g.x[0], g.y[0], g.th[0], g.x[1], g.y[1], g.th[1], ev.tag ? 1 : 0, g.freeze, g.frame(0), g.frame(1), g.sees(0) ? 1 : 0, g.sees(1) ? 1 : 0]);
  }
  out.rollouts.push(traj);
}
fs.writeFileSync(process.argv[3], JSON.stringify(out));
