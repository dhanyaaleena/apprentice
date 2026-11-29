// Records a captioned, narration-paced tour of the dashboard as timestamped frames.
//   node record.mjs <dashboard url> <work dir>
// Reads <work>/durations.json (from voice.py); writes <work>/frames/ and <work>/timeline.json.
// Each caption (and the title and end cards) waits for its spoken line to finish; the frames
// carry Chrome's own capture timestamps, on the same clock as the timeline, so build.py can
// place the voice exactly.
import puppeteer from "puppeteer-core";
import fs from "fs";

const [url, work] = process.argv.slice(2);
if (!url || !work) { console.error("usage: node record.mjs <url> <work dir>"); process.exit(2); }
const out = `${work}/frames`;
const DUR = JSON.parse(fs.readFileSync(`${work}/durations.json`, "utf8"));
const timeline = [];
let line = 0, recStart = 0;
const CHROME = process.env.CHROME || "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
const W = 1440, H = 900;
const browser = await puppeteer.launch({
  executablePath: CHROME,
  headless: true,
  args: [`--window-size=${W},${H}`],
  userDataDir: `${work}/chrome-profile`,
});
const page = await browser.newPage();
await page.setViewport({ width: W, height: H, deviceScaleFactor: 1 });
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const errors = [];
page.on("pageerror", (e) => errors.push(e.message));

// --- overlay: captions and a visible cursor -------------------------------------------------
const OVERLAY = `
  (() => {
    if (document.getElementById("demo-cap")) return;
    const st = document.createElement("style");
    st.textContent = \`
      #demo-cap { position: fixed; left: 50%; bottom: 28px; transform: translate(-50%, 12px); opacity: 0; z-index: 9999;
        background: rgba(20,22,26,.92); color: #fff; font: 500 19px/1.45 Inter, system-ui, sans-serif; padding: 14px 24px;
        border-radius: 14px; max-width: 980px; text-align: center; transition: opacity .35s, transform .35s; pointer-events: none;
        box-shadow: 0 8px 30px rgba(0,0,0,.18); }
      #demo-cap.on { opacity: 1; transform: translate(-50%, 0); }
      #demo-cap b { color: #7dd3fc; font-weight: 650; }
      #demo-cursor { position: fixed; left: 0; top: 0; width: 22px; height: 22px; margin: -11px 0 0 -11px; border-radius: 50%;
        background: rgba(32,190,255,.35); border: 2px solid #0b7bbf; z-index: 10000; pointer-events: none;
        transition: left .6s cubic-bezier(.4,0,.2,1), top .6s cubic-bezier(.4,0,.2,1), transform .15s; }
      #demo-cursor.click { transform: scale(.7); background: rgba(32,190,255,.7); }
      #demo-title { position: fixed; inset: 0; z-index: 10001; display: grid; place-items: center; background: #fff;
        font-family: Inter, system-ui, sans-serif; transition: opacity .6s; }
      #demo-title h1 { font-size: 52px; letter-spacing: -.03em; margin: 0 0 12px; color: #202124; text-align: center; }
      #demo-title p { font-size: 22px; color: #5f6368; margin: 0; text-align: center; }
      #demo-title .k { color: #0b7bbf; font-weight: 600; font-size: 17px; margin-bottom: 18px; text-align: center; }
    \`;
    document.head.appendChild(st);
    const c = document.createElement("div"); c.id = "demo-cap"; document.body.appendChild(c);
    const k = document.createElement("div"); k.id = "demo-cursor"; k.style.left = "720px"; k.style.top = "450px"; document.body.appendChild(k);
  })();`;
const overlay = () => page.evaluate(OVERLAY);
const speak = async (minMs = 0) => {
  const i = line++;
  timeline.push({ i, t: (Date.now() - recStart) / 1000 + 0.25 });
  await new Promise((r) => setTimeout(r, Math.max(minMs, DUR[i] * 1000 + 500)));
};
const caption = async (html, ms = 0) => {
  await page.evaluate((h) => { const c = document.getElementById("demo-cap"); c.classList.remove("on"); setTimeout(() => { c.innerHTML = h; if (h) c.classList.add("on"); }, h ? 200 : 0); }, html);
  if (html) await speak(ms);
  else if (ms) await wait(ms);
};
const cursorTo = async (x, y) => { await page.evaluate((x, y) => { const k = document.getElementById("demo-cursor"); k.style.left = x + "px"; k.style.top = y + "px"; }, x, y); await page.mouse.move(x, y, { steps: 12 }); await wait(650); };
const centre = async (sel) => page.$eval(sel, (e) => { const r = e.getBoundingClientRect(); return [r.left + r.width / 2, r.top + r.height / 2]; });
const click = async (sel) => {
  const [x, y] = await centre(sel);
  await cursorTo(x, y);
  await page.evaluate(() => document.getElementById("demo-cursor").classList.add("click"));
  await wait(140);
  await page.evaluate((s) => document.querySelector(s).click(), sel);
  await page.evaluate(() => document.getElementById("demo-cursor").classList.remove("click"));
};
const scrollTo = async (target, ms = 1400) => {
  await page.evaluate(async (target, ms) => {
    const y0 = scrollY;
    const y1 = typeof target === "number" ? target : Math.max(0, document.querySelector(target).getBoundingClientRect().top + scrollY - 90);
    const t0 = performance.now();
    await new Promise((res) => { const step = (t) => { const p = Math.min(1, (t - t0) / ms), e = p < .5 ? 2 * p * p : 1 - Math.pow(-2 * p + 2, 2) / 2; scrollTo(0, y0 + (y1 - y0) * e); p < 1 ? requestAnimationFrame(step) : res(); }; requestAnimationFrame(step); });
  }, target, ms);
  await wait(250);
};
const tab = async (name) => { await click(`.tabs button[data-tab="${name}"]`); await page.evaluate(() => scrollTo(0, 0)); await wait(1500); await overlay(); };
const typeInto = async (sel, text) => { await page.$eval(sel, (e) => (e.value = "")); await click(sel); await page.type(sel, text, { delay: 55 }); };

// --- warm up: load the page and the in-browser model before recording --------------------
await page.goto(url + "#overview", { waitUntil: "networkidle2" });
await page.click("#try-chips button");
await page.waitForSelector(".try-verdict", { timeout: 120000 });
// find a message the router hands to Haiku
const unsure = ["my account has a problem", "help with my money", "something is wrong", "i have a question about my card and a transfer", "why"];
let handoff = null;
for (const m of unsure) {
  await page.$eval("#try-text", (e, m) => (e.value = m), m);
  await page.click("#try-go");
  await page.waitForFunction((m) => document.querySelector("#try-text").value === m && document.querySelector(".try-verdict"), {}, m);
  await wait(600);
  if (await page.$("#try-out .pill.warn")) { handoff = m; break; }  // the router's hand-off marker, not its wording
}
if (!handoff) throw new Error("none of the vague examples is handed to Haiku; add one to `unsure`");
console.log("hand-off example:", handoff);
await page.evaluate(() => { document.getElementById("try-out").innerHTML = ""; document.getElementById("try-text").value = ""; scrollTo(0, 0); });
await overlay();

// --- record ---------------------------------------------------------------------------------
// capture frames with Chrome's own timestamps (the same wall clock as the narration log)
fs.rmSync(out, { recursive: true, force: true });
fs.mkdirSync(out, { recursive: true });
const cdp = await page.createCDPSession();
const frames = [];
cdp.on("Page.screencastFrame", async ({ data, metadata, sessionId }) => {
  const file = `${out}/f${String(frames.length).padStart(6, "0")}.jpg`;
  frames.push({ file, t: metadata.timestamp });
  fs.writeFileSync(file, Buffer.from(data, "base64"));
  await cdp.send("Page.screencastFrameAck", { sessionId }).catch(() => {});
});
await cdp.send("Page.startScreencast", { format: "jpeg", quality: 88, maxWidth: W, maxHeight: H, everyNthFrame: 1 });
recStart = Date.now();
const rec = { stop: async () => {
  await wait(300);
  await cdp.send("Page.stopScreencast");
  fs.writeFileSync(`${out}/frames.json`, JSON.stringify({ start: recStart / 1000, end: Date.now() / 1000, frames: frames.map((f) => ({ file: f.file.split("/").pop(), t: f.t })) }));
  console.log("frames:", frames.length);
} };

// title card
await page.evaluate(() => {
  const t = document.createElement("div"); t.id = "demo-title";
  t.innerHTML = `<div><div class="k">A portfolio project · Banking77 · Claude Haiku</div><h1>A support agent that learns from its mistakes</h1><p>Two learning loops, safety gates, and a small model that takes over where it's sure</p></div>`;
  document.body.appendChild(t);
});
await speak(4200);
await page.evaluate(() => { const t = document.getElementById("demo-title"); t.style.opacity = 0; setTimeout(() => t.remove(), 700); });
await wait(900);

// 1. overview
await caption("Larkspur is a fictional bank. Its agent sorts each customer message into <b>one of 77 intents</b> and replies from policy.", 4800);
await cursorTo(470, 360);
await caption("The question: can it improve from a reviewer's corrections <b>without retraining the big model</b>, and get cheaper?", 4800);
await scrollTo("#ov-tiles", 1200);
await cursorTo(480, 250);
await caption("Learning from corrections: <b>+5.6 points</b>. Adding a small model: <b>2.2× cheaper</b>, just as accurate.", 5200);
await scrollTo("#tab-overview .panel:nth-of-type(2)", 1400);
await caption("Each week a reviewer checks a sample. The <b>fast loop</b> turns corrections into memory; the <b>slow loop</b> trains a small model.", 5600);
await caption("Both are guarded: a change goes live only if a <b>gate</b> shows it doesn't break what already worked.", 4600);

// 2. try it
await scrollTo("#try", 1400);
await caption("Try it: the small model runs <b>right in the browser</b>.", 2600);
await typeInto("#try-text", "My new card still hasn't arrived");
await click("#try-go");
await wait(1200);
await caption("Sure of itself, well above the router's threshold: it picks the intent, and Haiku only writes a <b>short, cheap reply</b>.", 4800);
await typeInto("#try-text", handoff);
await click("#try-go");
await wait(1200);
await caption("Not sure enough, so the router <b>hands it to Haiku</b>, with its memory of past corrections.", 4800);
await caption("", 300);

// 3. findings
await tab("findings");
await scrollTo(0, 600);
await caption("Findings: the same <b>8,000 tickets</b> replayed three ways. A frozen, B fast loop, C both loops.", 4800);
await scrollTo("#fd-acc", 1400);
const [ax, ay] = await centre("#fd-acc");
await cursorTo(ax + 330, ay + 10);
await caption("Accuracy by week. New intents arrive in week 5 and a policy change in week 6: <b>the learning arms recover</b>.", 5600);
await cursorTo(ax - 200, ay + 10);
await wait(1200);
await scrollTo("#fd-fix-panel", 1600);
await caption("A bug I found: the router compared itself with <b>frozen Haiku</b>, cleared that bar, and took every ticket.", 5600);
await cursorTo(700, 520);
await caption("Measured against Haiku <b>with memory</b>, it hands back its unsure 19%: <b>+1.3 points</b> on the stream and the exam gap closed.", 6200);
await scrollTo("#fd-tickets", 1400);
await caption("Every number links back to real tickets. Here's a correction that fixed a mistake.", 3600);
await click("#fd-tickets [data-trace]");
await wait(1600);
await caption("The full trace: the prompt, the past corrections retrieved from memory, and the answer.", 5200);
await page.evaluate(() => document.getElementById("drawer").scrollTo({ top: 420, behavior: "smooth" }));
await wait(2200);
await click("#close");
await wait(600);

// 4. simulation
await tab("simulation");
await caption("Simulation: week by week, what each arm reviewed, corrected and spent.", 4200);
await scrollTo("#sim-table", 1600);
await wait(2400);

// 5. agent
await tab("agent");
await caption("Agent: every one of the 8,000 tickets, with its confidence, cost and latency.", 4200);
await scrollTo("#ag-tickets", 1600);
await click("#ag-tickets tr.click");
await wait(1600);
await caption("Open any ticket for its trace.", 3200);
await click("#close");
await wait(500);

// 6. memory
await tab("memory");
await caption("Memory: each version is written once. The gate's verdict on every update is kept, accepted or refused.", 5200);
await scrollTo("#mem-gate", 1600);
await wait(2600);

// 7. small model
await tab("smallmodel");
await caption("Small model: weekly training sets, routing, fine-tuning on a free GPU, and the deploy gate.", 5200);
await scrollTo(900, 1600);
await wait(2000);

// 8. build progress
await tab("progress");
await caption("And how it was built: <b>27 days</b>, each with what it found.", 3800);
await scrollTo(1400, 2600);
await wait(1200);

// end card
await caption("", 200);
await page.evaluate(() => {
  const t = document.createElement("div"); t.id = "demo-title"; t.style.opacity = 0;
  t.innerHTML = `<div><h1>Larkspur Agent</h1><p>larkspur-apprentice.netlify.app</p></div>`;
  document.body.appendChild(t); requestAnimationFrame(() => (t.style.opacity = 1));
});
await speak(4200);
await wait(800);

await rec.stop();
fs.writeFileSync(`${work}/timeline.json`, JSON.stringify(timeline));
console.log("lines spoken:", line, "of", DUR.length);
console.log(errors.length ? "page errors: " + errors.join(" | ") : "no page errors");
await browser.close();
