// PlantDoc leaf check: three EfficientNet-B0 seeds (averaged in one ONNX graph) run in the browser with ONNX
// Runtime Web, so photos are never uploaded. Preprocessing follows torchvision on PIL images: bilinear resize of the
// shorter side to 288 with Pillow's antialiasing, centre crop 256, ImageNet normalisation.
import { META } from "./meta.js";

const SIZE = 256, SHORT = 288;
const MEAN = [0.485, 0.456, 0.406], STD = [0.229, 0.224, 0.225];
const $ = (id) => document.getElementById(id);
let session = null, busy = false;

const pretty = (c) => {
  if (META.healthy.includes(c)) { const h = c.replace("_", " ").replace(/ leaf$/, ""); return h.charAt(0).toUpperCase() + h.slice(1) + ": healthy leaf"; }
  const t = c.replace("_", " ");
  return t.charAt(0).toUpperCase() + t.slice(1);
};
const cropName = (k) => { const c = ({ bell: "bell pepper", soyabean: "soybean" })[META.crops[k]] || META.crops[k]; return c.charAt(0).toUpperCase() + c.slice(1); };

// Pillow-style bilinear resize (antialiased) of one channel: separable passes, triangle filter scaled by the ratio.
export function resizeChannel(src, w, h, outW, outH) {
  const pass = (input, inLen, outLen, lines, lineStride, step, outLineStride, outStep) => {
    const scale = inLen / outLen, fs = Math.max(scale, 1), taps = [];
    for (let i = 0; i < outLen; i++) {
      const c = (i + 0.5) * scale;
      const lo = Math.max(Math.trunc(c - fs + 0.5), 0), hi = Math.min(Math.trunc(c + fs + 0.5), inLen);
      const ws = []; let tot = 0;
      for (let x = lo; x < hi; x++) { const t = Math.abs((x - c + 0.5) / fs); const v = t < 1 ? 1 - t : 0; ws.push(v); tot += v; }
      taps.push([lo, ws.map((v) => (tot ? v / tot : 0))]);
    }
    const out = new Float32Array(outLen * lines);
    for (let l = 0; l < lines; l++) for (let i = 0; i < outLen; i++) {
      const [lo, ws] = taps[i]; let a = 0;
      for (let k = 0; k < ws.length; k++) a += ws[k] * input[l * lineStride + (lo + k) * step];
      out[l * outLineStride + i * outStep] = Math.min(255, Math.max(0, Math.round(a)));
    }
    return out;
  };
  const tmp = pass(src, w, outW, h, w, 1, outW, 1);
  return pass(tmp, h, outH, outW, 1, outW, 1, outW);
}

export function preprocess(rgba, w, h) {
  // torchvision Resize(288): shorter side to 288, longer side int(288 * long / short)
  let ow, oh;
  if (w <= h) { ow = SHORT; oh = Math.floor(SHORT * h / w); } else { oh = SHORT; ow = Math.floor(SHORT * w / h); }
  const top = Math.round((oh - SIZE) / 2), left = Math.round((ow - SIZE) / 2);
  const data = new Float32Array(3 * SIZE * SIZE);
  for (let ch = 0; ch < 3; ch++) {
    const src = new Float32Array(w * h);
    for (let i = 0; i < w * h; i++) src[i] = rgba[4 * i + ch];
    const r = resizeChannel(src, w, h, ow, oh);
    for (let y = 0; y < SIZE; y++) for (let x = 0; x < SIZE; x++)
      data[ch * SIZE * SIZE + y * SIZE + x] = (r[(y + top) * ow + (x + left)] / 255 - MEAN[ch]) / STD[ch];
  }
  return data;
}

function status(text, kind) { const s = $("status"); s.textContent = text; s.className = "status " + kind; }

async function load() {
  status("Loading the model (about 50 MB, once)…", "busy");
  ort.env.wasm.numThreads = Math.min(4, navigator.hardwareConcurrency || 1);
  session = await ort.InferenceSession.create("plantdoc_effb0_ensemble.onnx", { executionProviders: ["wasm"] });
  status("Model ready. Choose a leaf photo or an example.", "ok");
  document.querySelectorAll("button.example, #file").forEach((b) => (b.disabled = false));
}

async function classify(img) {
  if (busy || !session) return; busy = true;
  status("Checking the leaf…", "busy");
  const c = document.createElement("canvas"); c.width = img.naturalWidth; c.height = img.naturalHeight;
  const g = c.getContext("2d"); g.drawImage(img, 0, 0);
  const rgba = g.getImageData(0, 0, c.width, c.height).data;
  const t = new ort.Tensor("float32", preprocess(rgba, c.width, c.height), [1, 3, SIZE, SIZE]);
  const probs = Array.from((await session.run({ image: t })).probs.data);
  show(probs); busy = false;
  return probs;
}

function show(p) {
  const order = p.map((v, i) => [v, i]).sort((a, b) => b[0] - a[0]);
  const [top, k] = order[0];
  const th = META.thresholds, pol = META.policies;
  let cls, head, note;
  if (top >= th["90%"]) {
    cls = "high"; head = pretty(META.classes[k]);
    note = `Confident. On clean test photos, answers this confident were right ${(pol["90%"].acc_answered * 100).toFixed(0)}% of the time.`;
  } else if (top >= th["80%"]) {
    cls = "mid"; head = "Probably " + pretty(META.classes[k]);
    note = `Fairly confident; confirm with an agronomist. Answers at this level were right about ${(pol["80%"].acc_answered * 100).toFixed(0)}% of the time.`;
  } else {
    cls = "low"; head = "Not sure: ask an agronomist";
    note = "The model is not confident enough to name a disease for this photo.";
  }
  const pHealthy = META.classes.reduce((s, c, i) => s + (META.healthy.includes(c) ? p[i] : 0), 0);
  const crops = {}; META.crops.forEach((c, i) => (crops[c] = (crops[c] || 0) + p[i]));
  const [bestCrop, cropP] = Object.entries(crops).sort((a, b) => b[1] - a[1])[0];
  $("verdict").className = "verdict " + cls;
  $("verdict").innerHTML = `<strong>${head}</strong><span>${note}</span>`;
  $("summary").innerHTML = `<div><b>${cropName(META.crops.indexOf(bestCrop))}</b><span>likely crop · ${(cropP * 100).toFixed(0)}%</span></div>` +
    `<div><b>${pHealthy >= 0.5 ? "Healthy" : "Diseased"}</b><span>healthy vs diseased · ${((pHealthy >= 0.5 ? pHealthy : 1 - pHealthy) * 100).toFixed(0)}%</span></div>`;
  $("rows").innerHTML = order.slice(0, 5).map(([v, i]) =>
    `<tr><td>${pretty(META.classes[i])}</td><td class="num"><span class="bar"><span style="width:${(v * 100).toFixed(1)}%"></span></span>${(v * 100).toFixed(1)}%</td></tr>`).join("");
  status("Done. The photo stayed on this device.", "ok");
}

function useImage(src) {
  const img = $("preview"); img.onload = () => classify(img); img.src = src;
}

$("file").addEventListener("change", (e) => { const f = e.target.files[0]; if (f) useImage(URL.createObjectURL(f)); });
const drop = $("drop");
["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (e) => { const f = e.dataTransfer.files[0]; if (f) useImage(URL.createObjectURL(f)); });
$("examples").innerHTML = META.examples.map((x, i) =>
  `<button class="example" data-i="${i}" disabled>${pretty(x.label)}</button>`).join("");
document.querySelectorAll("button.example").forEach((b) => b.addEventListener("click", () => useImage(META.examples[+b.dataset.i].file)));

// Self-check: ?check=1 runs the three examples and compares with the Python reference.
async function selfCheck() {
  const diffs = [];
  for (let i = 0; i < META.examples.length; i++) {
    const img = new Image(); img.src = META.examples[i].file; await img.decode();
    const p = await classify(img);
    diffs.push(Math.max(...p.map((v, k) => Math.abs(v - META.reference_probs[i][k]))));
  }
  status(`Self-check: largest difference from Python ${(Math.max(...diffs) * 100).toFixed(2)} percentage points.`, "ok");
}
load().then(() => { if (new URLSearchParams(location.search).has("check")) selfCheck(); })
  .catch((e) => status("Could not load the model: " + e.message, "error"));
