// Dependency-free browser e2e: serves web/ + the built wasm, drives headless Chromium over the
// DevTools protocol (Node's built-in WebSocket), asserts core flows, optionally writes screenshots.
// usage: node web/test/e2e.mjs <wasm> [--shots <dir>]   (env CHROME=path to browser)
import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import os from "node:os";
import { spawn } from "node:child_process";
import { fileURLToPath } from "node:url";

const web = path.join(path.dirname(fileURLToPath(import.meta.url)), "..");
const wasmPath = process.argv[2];
const shots = process.argv.includes("--shots") ? process.argv[process.argv.indexOf("--shots") + 1] : null;
const onPath = (c) => (process.env.PATH || "").split(path.delimiter).some((d) => fs.existsSync(path.join(d, c)));
const chrome = process.env.CHROME || ["chromium", "chromium-browser", "google-chrome", "google-chrome-stable"].find(onPath);
if (!chrome) { console.error("no Chromium/Chrome found (set CHROME=...)"); process.exit(2); }
const types = { ".html": "text/html", ".mjs": "text/javascript", ".js": "text/javascript" };

const server = http.createServer((q, r) => {
  const u = q.url.split("?")[0];
  const f = u === "/pkg/foretone_wasm.wasm" ? wasmPath : path.join(web, u === "/" ? "index.html" : u.replace(/\.\./g, ""));
  fs.readFile(f, (e, d) => {
    if (e) { r.writeHead(404).end(); return; }
    r.writeHead(200, { "content-type": f.endsWith(".wasm") ? "application/wasm" : types[path.extname(f)] || "text/plain" }).end(d);
  });
}).listen(0, "127.0.0.1");
await new Promise((r) => server.once("listening", r));
const url = `http://127.0.0.1:${server.address().port}/`;

const profile = fs.mkdtempSync(path.join(os.tmpdir(), "ft-e2e-"));
const proc = spawn(chrome, ["--headless=new", "--no-sandbox", "--disable-gpu", "--remote-debugging-port=0",
  `--user-data-dir=${profile}`, "--window-size=900,1400", "about:blank"], { stdio: ["ignore", "ignore", "pipe"] });
const wsUrl = await new Promise((res, rej) => {
  let buf = ""; const t = setTimeout(() => rej(new Error("browser did not start")), 15000);
  proc.stderr.on("data", (d) => { buf += d; const m = buf.match(/ws:\/\/\S+/); if (m) { clearTimeout(t); res(m[0]); } });
  proc.on("exit", () => rej(new Error("browser exited")));
});
const ws = new WebSocket(wsUrl);
await new Promise((r) => (ws.onopen = r));
let id = 0; const pending = new Map();
ws.onmessage = (m) => { const d = JSON.parse(m.data); if (d.id && pending.has(d.id)) { pending.get(d.id)(d); pending.delete(d.id); } };
const send = (method, params = {}, sessionId) => new Promise((res, rej) => {
  const i = ++id; pending.set(i, (d) => (d.error ? rej(new Error(`${method}: ${d.error.message}`)) : res(d.result)));
  ws.send(JSON.stringify({ id: i, method, params, sessionId }));
});
const { targetId } = await send("Target.createTarget", { url: "about:blank" });
const { sessionId } = await send("Target.attachToTarget", { targetId, flatten: true });
const cdp = (m, p) => send(m, p, sessionId);
const ev = async (expr) => {
  const r = await cdp("Runtime.evaluate", { expression: expr, awaitPromise: true, returnByValue: true });
  if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description || "eval failed");
  return r.result.value;
};
const waitFor = async (expr, what, ms = 8000) => {
  for (const t = Date.now(); Date.now() - t < ms;) { if (await ev(expr)) return; await new Promise((r) => setTimeout(r, 50)); }
  throw new Error(`timeout waiting for ${what}`);
};
const key = async (k) => { for (const type of ["keyDown", "keyUp"]) await cdp("Input.dispatchKeyEvent", { type, key: k, text: type === "keyDown" ? k : undefined }); };
const shot = async (name) => {
  if (!shots) return;
  fs.mkdirSync(shots, { recursive: true });
  const { data } = await cdp("Page.captureScreenshot", { format: "png", captureBeyondViewport: true });
  fs.writeFileSync(path.join(shots, name), Buffer.from(data, "base64"));
};
let failed = 0;
const check = (ok, msg) => { console.log(`${ok ? "ok  " : "FAIL"} ${msg}`); if (!ok) failed++; };
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

try {
  await cdp("Page.enable"); await cdp("Runtime.enable");
  await cdp("Emulation.setEmulatedMedia", { features: [{ name: "prefers-color-scheme", value: "light" }] });
  await cdp("Page.navigate", { url });
  await waitFor(`document.getElementById("status")?.textContent.startsWith("Ready")`, "model load");
  check(await ev(`document.getElementById("keys").children.length`) === 13, "13 piano keys rendered");
  check(await ev(`!document.getElementById("empty").hidden && document.getElementById("spark").hidden`), "empty state before any note");
  await shot("empty.png");

  // Learn a tune by typing it as keyboard notes (a=C, s=D, d=E, g=G) repeatedly.
  const tune = ["a", "s", "d", "g", "d", "s", "a", "a"];
  for (let rep = 0; rep < 60; rep++) for (const k of tune) await key(k);
  check(await ev(`document.getElementById("empty").hidden && !document.getElementById("spark").hidden`), "sparkline shown after playing");
  const s0 = await ev(`document.querySelector("#spark polyline").getAttribute("points")`);
  check(s0.split(" ").length === 64, "sparkline is capped at the 64-note history");
  check(await ev(`document.querySelectorAll("#bars .bar").length`) === 13, "13 probability bars");
  check(await ev(`document.querySelectorAll("#heat i").length`) > 24, "latent heatmap populated");

  // Learned: after C D E the top bar should be G; a clear prediction.
  for (const k of ["a", "s", "d"]) await key(k);
  const top = await ev(`(()=>{const b=[...document.querySelectorAll("#bars .bar")].map(d=>parseFloat(d.title.split(": ")[1]));return b.indexOf(Math.max(...b))})()`);
  check(top === 7, `after C D E the most probable next note is G (index ${top})`);
  await shot("learned.png");

  // Violation: play C instead of G and the status reports a big surprise.
  await key("a");
  const st = await ev(`document.getElementById("status").textContent`);
  const surprise = parseFloat(st.match(/surprise ([\d.]+)/)?.[1]);
  check(surprise > 2, `violation reports high surprise (${surprise})`);

  // Shortcuts: 1 dreams; the dream output appears and the model is not changed by it.
  await key("1");
  await waitFor(`document.getElementById("dreamout").textContent.trim().split(/\\s+/).length === 16`, "dream output");
  check(true, "dream shortcut produces 16 notes");
  await shot("dream.png");
  await waitFor(`!document.getElementById("dream").disabled`, "dream finished");

  // Sequence input errors and success.
  await ev(`document.getElementById("seq").value = "C4 H9"; document.getElementById("playseq").click()`);
  check((await ev(`document.getElementById("status").className`)) === "err", "bad sequence shows an error state");

  // Reset returns to the empty state.
  await key("3");
  await sleep(100);
  check(await ev(`!document.getElementById("empty").hidden`), "reset (3) restores empty state");
  await key("1");
  check((await ev(`document.getElementById("status").className`)) === "err", "dream before learning is refused");

  // Dark mode renders and keeps the page usable.
  await cdp("Emulation.setEmulatedMedia", { features: [{ name: "prefers-color-scheme", value: "dark" }] });
  for (const k of ["a", "s", "d", "g"]) await key(k);
  await shot("dark.png");
  // Mobile layout: no horizontal overflow.
  await cdp("Emulation.setDeviceMetricsOverride", { width: 360, height: 800, deviceScaleFactor: 1, mobile: true });
  check(await ev(`document.documentElement.scrollWidth <= window.innerWidth`), "no horizontal overflow at 360px");

  // Load failure shows an error instead of a blank page.
  const bad = `${url}index.html?x=1`;
  await cdp("Network.enable");
  await cdp("Network.setBlockedURLs", { urls: ["*foretone_wasm.wasm"] });
  await cdp("Page.navigate", { url: bad });
  await waitFor(`document.getElementById("status")?.className === "err"`, "load-error state");
  check(/Could not load/.test(await ev(`document.getElementById("status").textContent`)), "wasm load failure is reported");
} catch (e) {
  console.log(`FAIL ${e.message}`); failed++;
} finally {
  proc.kill(); server.close(); fs.rmSync(profile, { recursive: true, force: true });
}
if (failed) { console.error(`${failed} e2e check(s) failed`); process.exit(1); }
console.log("e2e ok");
process.exit(0);
