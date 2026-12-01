const pptxgen = require("pptxgenjs");
const { applyTheme } = require("/home/imsel/.claude/skills/synced/ce072e80-fe20-4e9e-b363-94bb5774b608_e8def4cc-275f-49ad-9e10-d0eda6945b14/pptx/scripts/apply_theme.js");

const SP = __dirname;
const OUT = SP + "/EMCH585_FINAL_PRESENTATION_20261129.pptx";
const RES = "/home/imsel/EMCH585_Workspace/Dynamic-Resolution-Control-for-Early-Fusion/results/processed";

// Thermal amber vs visible teal: the two modalities drive the palette.
const HEX = {
  ink: "1B1F27", white: "FFFFFF", night: "12161D", mist: "F2F4F7",
  amber: "E8833A", teal: "2A9D8F", slate: "5B6B7F", rust: "B9473A",
  steel: "8AA1B1", gold: "E9B949", muted: "6B7280", grid: "E3E6EA",
};
const THEME = {
  name: "EMCH585 Thermal",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: HEX.ink, lt1: HEX.white, dk2: HEX.night, lt2: HEX.mist,
    accent1: HEX.amber, accent2: HEX.teal, accent3: HEX.slate, accent4: HEX.rust,
    accent5: HEX.steel, accent6: HEX.gold, hlink: HEX.teal, folHlink: HEX.slate,
  },
};

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Dynamic Resolution Control for RGB–Thermal Detection";
pres.subject = "EMCH585 final project presentation";
const C = pres.SchemeColor;
const W = 13.333;
const FOOT = "EMCH585 Final Project  |  Dynamic resolution control for RGB–thermal detection";

// ---------- Layouts ----------
pres.defineSlideMaster({
  title: "TITLE_DARK",
  background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.0, w: 11.7, h: 1.7, fontFace: THEME.headFontFace, fontSize: 44, bold: true, color: C.background1, valign: "bottom", align: "left", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 3.95, w: 11.7, h: 1.6, fontSize: 20, color: C.background2, valign: "top", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: C.background1 },
  margin: [0.5, 0.6, 0.8, 0.6],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.85, fontFace: THEME.headFontFace, fontSize: 28, bold: true, color: C.text1, valign: "middle", align: "left", margin: 0 }, text: "" } },
    { text: { text: FOOT, options: { x: 0.6, y: 6.98, w: 10, h: 0.3, fontSize: 10, color: C.accent3, margin: 0 } } },
  ],
  slideNumber: { x: 12.2, y: 6.98, w: 0.5, h: 0.3, fontSize: 10, color: C.accent3, align: "right" },
});
pres.defineSlideMaster({
  title: "CONTENT_DARK",
  background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.85, fontFace: THEME.headFontFace, fontSize: 28, bold: true, color: C.background1, valign: "middle", align: "left", margin: 0 }, text: "" } },
    { text: { text: FOOT, options: { x: 0.6, y: 6.98, w: 10, h: 0.3, fontSize: 10, color: C.accent5, margin: 0 } } },
  ],
  slideNumber: { x: 12.2, y: 6.98, w: 0.5, h: 0.3, fontSize: 10, color: C.accent5, align: "right" },
});

// ---------- Helpers ----------
let section = null;
function slide(master, title, notes) {
  const s = pres.addSlide({ masterName: master, sectionTitle: section });
  s.addText(title, { placeholder: "title" });
  if (notes) s.addNotes(notes);
  return s;
}
function sec(t) { section = t; pres.addSection({ title: t }); }

function bullets(s, items, o) {
  const runs = items.map((t, i) => {
    const base = { bullet: true, breakLine: i < items.length - 1, paraSpaceAfter: 8 };
    if (Array.isArray(t)) return t.map((r, j) => ({ text: r.text, options: { ...base, ...r.options, bullet: j === 0 ? true : undefined, breakLine: j === t.length - 1 && i < items.length - 1 } }));
    return [{ text: t, options: base }];
  }).flat();
  s.addText(runs, { isTextBox: true, x: o.x, y: o.y, w: o.w, h: o.h, fontSize: o.size || 16, color: o.color || C.text1, valign: "top", margin: 0, objectName: o.name || "Bullets" });
}

// Card: tinted rounded rectangle with heading + body.
function card(s, x, y, w, h, head, body, o = {}) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: o.fill || C.background2 }, line: { color: o.fill || C.background2 }, objectName: "Card " + head });
  s.addText(head, { isTextBox: true, x: x + 0.25, y: y + 0.18, w: w - 0.5, h: 0.45, fontSize: o.headSize || 18, bold: true, color: o.headColor || C.text1, margin: 0, valign: "top" });
  const runs = (Array.isArray(body) ? body : [body]).map((t, i, a) => ({ text: t, options: { bullet: Array.isArray(body) && a.length > 1, breakLine: i < a.length - 1, paraSpaceAfter: 6 } }));
  s.addText(runs, { isTextBox: true, x: x + 0.25, y: y + 0.7, w: w - 0.5, h: h - 0.85, fontSize: o.size || 14, color: o.color || C.text1, margin: 0, valign: "top" });
}

// Big-number callout.
function stat(s, x, y, w, num, label, color, o = {}) {
  s.addText(num, { isTextBox: true, x, y, w, h: 0.9, fontFace: THEME.headFontFace, fontSize: o.numSize || 40, bold: true, color: color || C.accent1, margin: 0, valign: "bottom" });
  s.addText(label, { isTextBox: true, x, y: y + 0.95, w, h: o.labelH || 0.75, fontSize: o.labelSize || 14, color: o.labelColor || C.text1, margin: 0, valign: "top" });
}

function caption(s, text, y, o = {}) {
  s.addText(text, { isTextBox: true, x: o.x || 0.6, y, w: o.w || 12.1, h: o.h || 0.35, fontSize: 11, italic: true, color: o.color || C.accent3, margin: 0, valign: "top" });
}

const AXIS = { catAxisLabelColor: HEX.ink, valAxisLabelColor: HEX.muted, catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", catAxisLabelFontSize: 12, valAxisLabelFontSize: 11, valGridLine: { color: HEX.grid, size: 0.75 }, catGridLine: { style: "none" }, dataLabelFontFace: "+mn-lt", dataLabelFontSize: 11, dataLabelColor: HEX.ink, titleFontFace: "+mn-lt", titleFontSize: 14, titleColor: HEX.ink, legendFontFace: "+mn-lt", legendFontSize: 12, legendColor: HEX.ink };
function bar(s, data, o) {
  s.addChart(pres.charts.BAR, data, {
    x: o.x, y: o.y, w: o.w, h: o.h, barDir: o.dir || "col", barGapWidthPct: o.gap || 60,
    chartColors: o.colors, showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: o.fmt || "0.0",
    showTitle: !!o.title, title: o.title, showLegend: data.length > 1, legendPos: "t",
    valAxisHidden: !!o.hideVal, valAxisLabelFormatCode: o.axisFmt || "0", valAxisMaxVal: o.max, valAxisMinVal: 0,
    showValAxisTitle: !!o.valTitle, valAxisTitle: o.valTitle, valAxisTitleFontSize: 11, valAxisTitleColor: HEX.muted, valAxisTitleFontFace: "+mn-lt",
    objectName: o.name || "Chart", ...AXIS,
  });
}

// ================= SLIDES =================
sec("Introduction");
{
  const s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: section });
  s.addText("Dynamic Resolution Control for RGB–Thermal Detection", { placeholder: "title" });
  s.addText([
    { text: "When does changing input resolution buy useful detection per unit of compute?", options: { breakLine: true } },
    { text: " ", options: { breakLine: true, fontSize: 10 } },
    { text: "EMCH585 Final Project  ·  November 2026", options: { fontSize: 16, color: C.accent1 } },
  ], { placeholder: "body" });
  // Modality motif: visible + thermal chips
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.8, y: 1.15, w: 1.1, h: 0.42, rectRadius: 0.21, fill: { color: C.accent2 }, line: { color: C.accent2 }, objectName: "RGB chip" });
  s.addText("RGB", { isTextBox: true, x: 0.8, y: 1.15, w: 1.1, h: 0.42, fontSize: 14, bold: true, color: C.background1, align: "center", valign: "middle", margin: 0 });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 2.05, y: 1.15, w: 1.4, h: 0.42, rectRadius: 0.21, fill: { color: C.accent1 }, line: { color: C.accent1 }, objectName: "Thermal chip" });
  s.addText("THERMAL", { isTextBox: true, x: 2.05, y: 1.15, w: 1.4, h: 0.42, fontSize: 14, bold: true, color: C.text2, align: "center", valign: "middle", margin: 0 });
  s.addNotes("Introduce the question: early-fusion RGB + thermal detectors run on constrained hardware, so input resolution is a knob that trades accuracy for compute. The project asks when adjusting that knob online actually pays off.");
}

{
  const s = slide("CONTENT", "Short answer: useful tradeoffs, no universal win",
    "Lead with the answer. The pipeline works and is reproducible, deployment on the Jetson is real, but adaptive resolution did not consistently beat a well-chosen fixed resolution, and cross-dataset transfer was the dominant accuracy problem.");
  const cols = [
    ["What worked", C.accent2, ["Three detector families trained and deployed on Jetson AGX Orin with TensorRT", "Reproducible pipeline: hashes, traces and re-run commands for every case", "Some adaptive policies cut service time, drops and energy for heavier models"]],
    ["What did not", C.accent4, ["No adaptive policy beat the best fixed setting across all model families", "Frozen transfer to KAIST and RGBT-Tiny was very weak (person AP under 3%)", "Larger inputs did not rescue tiny-object accuracy"]],
    ["What it means", C.accent1, ["The controller is only as good as the detector feedback it reacts to", "Detector reliability on the target data comes before resolution control", "Report the negative results; they define where adaptation can help"]],
  ];
  cols.forEach(([h, col, b], i) => {
    const x = 0.6 + i * 4.1;
    s.addShape(pres.shapes.OVAL, { x, y: 1.55, w: 0.5, h: 0.5, fill: { color: col }, line: { color: col }, objectName: "Dot " + h });
    s.addText(String(i + 1), { isTextBox: true, x, y: 1.55, w: 0.5, h: 0.5, fontSize: 16, bold: true, color: C.background1, align: "center", valign: "middle", margin: 0 });
    s.addText(h, { isTextBox: true, x: x + 0.65, y: 1.55, w: 3.2, h: 0.5, fontSize: 20, bold: true, color: C.text1, valign: "middle", margin: 0 });
    bullets(s, b, { x, y: 2.35, w: 3.75, h: 4.2, size: 16, name: "Col " + h });
  });
}

{
  const s = slide("CONTENT", "Approach: a feedback loop around the detector",
    "Walk through the loop. Paired RGB and thermal frames are stacked into a four-channel B,G,R,IR tensor (early fusion). The controller picks one of four input long sides before inference, then uses the previous detections and the measured cost to choose the next one. The detector is swappable through an adapter interface.");
  const y = 2.6, h = 1.25;
  const box = (x, w, t, sub, fill, txt) => {
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.1, fill: { color: fill }, line: { color: fill }, objectName: "Box " + t });
    s.addText([{ text: t, options: { bold: true, fontSize: 16, breakLine: true } }, { text: sub, options: { fontSize: 12 } }], { isTextBox: true, x: x + 0.1, y, w: w - 0.2, h, color: txt, align: "center", valign: "middle", margin: 0 });
  };
  // Inputs
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6, y: 2.45, w: 1.7, h: 0.65, rectRadius: 0.1, fill: { color: C.accent2 }, line: { color: C.accent2 }, objectName: "RGB input" });
  s.addText("RGB frame", { isTextBox: true, x: 0.6, y: 2.45, w: 1.7, h: 0.65, fontSize: 14, bold: true, color: C.background1, align: "center", valign: "middle", margin: 0 });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6, y: 3.35, w: 1.7, h: 0.65, rectRadius: 0.1, fill: { color: C.accent1 }, line: { color: C.accent1 }, objectName: "Thermal input" });
  s.addText("Thermal frame", { isTextBox: true, x: 0.6, y: 3.35, w: 1.7, h: 0.65, fontSize: 14, bold: true, color: C.text2, align: "center", valign: "middle", margin: 0 });
  box(2.75, 2.05, "Early fusion", "4-channel B,G,R,IR", C.background2, C.text1);
  box(5.25, 2.05, "Resize", "long side 480 / 544 / 576 / 640 px", C.background2, C.text1);
  box(7.75, 2.3, "Detector", "YOLO26n · Faster R-CNN · RetinaNet", C.text2, C.background1);
  box(10.5, 2.2, "Output", "detections + measured cost", C.background2, C.text1);
  const arrow = (x1, y1, x2, y2) => s.addShape(pres.shapes.LINE, { x: x1, y: y1, w: x2 - x1, h: y2 - y1, line: { color: HEX.slate, width: 2, endArrowType: "triangle" }, objectName: "Arrow" });
  arrow(2.3, 2.78, 2.75, 3.0); arrow(2.3, 3.67, 2.75, 3.45);
  arrow(4.8, 3.22, 5.25, 3.22); arrow(7.3, 3.22, 7.75, 3.22); arrow(10.05, 3.22, 10.5, 3.22);
  // Controller and feedback
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 5.25, y: 4.75, w: 7.45, h: 1.0, rectRadius: 0.1, fill: { color: C.accent1 }, line: { color: C.accent1 }, objectName: "Controller" });
  s.addText([{ text: "Resolution controller  ", options: { bold: true, fontSize: 16 } }, { text: "previous detections · online cost estimate · latency budget · hysteresis · reconfiguration reserve", options: { fontSize: 13 } }], { isTextBox: true, x: 6.55, y: 4.75, w: 6.0, h: 1.0, color: C.text2, valign: "middle", margin: 0 });
  s.addShape(pres.shapes.LINE, { x: 11.6, y: 3.85, w: 0, h: 0.9, line: { color: HEX.slate, width: 2, endArrowType: "triangle" }, objectName: "Feedback down" });
  s.addShape(pres.shapes.LINE, { x: 6.27, y: 3.85, w: 0, h: 0.9, flipV: true, line: { color: HEX.slate, width: 2, endArrowType: "triangle" }, objectName: "Feedback up" });
  s.addText("Detections and measured cost feed the next choice", { isTextBox: true, x: 0.6, y: 4.95, w: 4.3, h: 0.6, fontSize: 14, italic: true, color: C.accent3, margin: 0, valign: "middle" });
  s.addText("Fixed resolutions (480–640) and four adaptive policies (sequence, guarded, AIMD, deadline) are compared under the same inputs.", { isTextBox: true, x: 0.6, y: 1.45, w: 12.1, h: 0.6, fontSize: 16, color: C.text1, margin: 0 });
}

sec("Setup");
{
  const s = slide("CONTENT", "Models, datasets and platforms",
    "Three materially different detector families, not three YOLO variants. M3FD is the source training set; KAIST and RGBT-Tiny test transfer. Two physical platforms: the Jetson AGX Orin and the RTX 6000 Ada workstation. CPU and GPU backends on one host are not counted as separate platforms.");
  card(s, 0.6, 1.5, 3.85, 5.1, "Detector families", ["YOLO26n (one-stage, anchor-free)", "Faster R-CNN (two-stage)", "RetinaNet (one-stage, focal loss)", "All take four-channel B,G,R,IR input", "Checkpoints trained on M3FD; recipes and budgets differ"], { size: 17 });
  card(s, 4.74, 1.5, 3.85, 5.1, "Datasets", ["M3FD: 4,200 pairs; grouped 2,940 / 841 / 419", "KAIST: six full day/night sequences, 16,873 pairs", "RGBT-Tiny: 46,701 pairs; official test 12,590", "Own M364C camera: 10-minute indoor pilot"], { size: 17 });
  card(s, 8.88, 1.5, 3.85, 5.1, "Platforms", ["Jetson AGX Orin: TensorRT 10.3 FP32", "Workstation: RTX 6000 Ada, PyTorch CUDA", "Batch size one throughout", "Energy: Orin named rails; NVML GPU energy on the workstation"], { size: 17 });
}

{
  const s = slide("CONTENT", "Scale of the evaluation",
    "These counts summarize how much evidence sits behind the results. Every long-video case was verified by input hashes, source accounting and power-read checks.");
  const st = [
    ["162", "KAIST long-video cases", C.accent1], ["455,571", "KAIST source-frame evaluations", C.accent1],
    ["37,770", "RGBT-Tiny model/input evaluations", C.accent2], ["72", "repeated Jetson GPU deployment cases", C.accent2],
    ["54", "CPU/GPU contention runs (new)", C.accent3], ["12", "camera replay timing trials (new)", C.accent3],
  ];
  st.forEach(([n, l, col], i) => {
    const x = 0.6 + (i % 3) * 4.1, y = 1.6 + Math.floor(i / 3) * 2.45;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w: 3.8, h: 2.1, rectRadius: 0.08, fill: { color: C.background2 }, line: { color: C.background2 }, objectName: "Stat card " + l });
    stat(s, x + 0.3, y + 0.15, 3.2, n, l, col, { numSize: 44 });
  });
}

{
  const s = slide("CONTENT", "Metrics and safeguards",
    "Accuracy, streaming and energy are reported together because a resolution change trades all three. The safeguards exist to keep test results honest: nothing was tuned on the data it was scored on.");
  card(s, 0.6, 1.5, 5.9, 2.4, "What is measured", ["Accuracy: COCO AP, AP-small, person recall; explicit shared-class mapping", "Streaming: mean / p95 service, completion age, dropped arrivals", "Energy: per source arrival and per completed inference"]);
  card(s, 6.83, 1.5, 5.9, 2.4, "How it is kept honest", ["Plans frozen before inference; randomized case order", "Frozen transfer: no target fitting or threshold selection", "Input, code and checkpoint hashes saved for every case"]);
  card(s, 0.6, 4.15, 5.9, 2.45, "Statistics", ["KAIST: 1,000 paired-sequence bootstrap resamples", "Only six sequences; intervals are wide", "Repeated fresh processes for timing studies"]);
  card(s, 6.83, 4.15, 5.9, 2.45, "Held back", ["Fresh RGBT-Tiny holdout (4,294 pairs) is still sealed", "It is scored once, after the final protocol is frozen"], { fill: "FBEFE6" });
}

sec("Accuracy results");
{
  const s = slide("CONTENT", "On the source data, all three detectors work",
    "On the 419-pair held-out M3FD test split at fixed 576 px, YOLO26n and Faster R-CNN are close in overall AP; Faster R-CNN is best on small objects and RetinaNet is clearly weakest. Training recipes differ, so this is a checkpoint comparison, not an architecture ranking.");
  bar(s, [{ name: "AP", labels: ["YOLO26n", "Faster R-CNN", "RetinaNet"], values: [41.21, 40.16, 30.37] }, { name: "AP-small", labels: ["YOLO26n", "Faster R-CNN", "RetinaNet"], values: [14.58, 18.38, 4.06] }],
    { x: 0.6, y: 1.45, w: 7.6, h: 5.1, colors: [HEX.amber, HEX.teal], max: 50, valTitle: "COCO AP (%)", title: "M3FD test (419 pairs), fixed 576 px", name: "M3FD accuracy chart" });
  stat(s, 8.8, 1.7, 3.9, "41.2%", "best overall AP (YOLO26n)", C.accent1);
  stat(s, 8.8, 3.35, 3.9, "18.4%", "best small-object AP (Faster R-CNN)", C.accent2);
  s.addText("Six classes. Checkpoint recipes and training budgets differ, so this compares checkpoints, not architectures.", { isTextBox: true, x: 8.8, y: 5.05, w: 3.9, h: 1.3, fontSize: 14, color: C.accent3, margin: 0, valign: "top" });
}

{
  const s = slide("CONTENT", "On KAIST, fixed 480 px beat every adaptive policy",
    "For YOLO26n on the six full KAIST sequences, fixed 480 had the highest macro person AP. The adaptive policies landed between the fixed settings. Absolute AP is very low because these are frozen M3FD models with no KAIST fitting. This is a descriptive test result, not a validation-selected policy.");
  const labels = ["Fixed 480", "Fixed 544", "Fixed 576", "Fixed 640", "Sequence", "Guarded", "AIMD", "Deadline"];
  s.addChart(pres.charts.BAR, [{ name: "Macro person AP", labels, values: [2.742, 1.974, 1.318, 1.566, 1.558, 1.546, 1.499, 1.400] }], {
    x: 0.6, y: 1.45, w: 7.9, h: 5.1, barDir: "col", barGapWidthPct: 50,
    chartColors: [HEX.slate, HEX.slate, HEX.slate, HEX.slate, HEX.amber, HEX.amber, HEX.amber, HEX.amber],
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", showLegend: false,
    showTitle: true, title: "YOLO26n on six KAIST sequences: macro person AP (%)", valAxisMinVal: 0, valAxisMaxVal: 3.2, valAxisLabelFormatCode: "0.0",
    objectName: "KAIST YOLO policy chart", ...AXIS,
  });
  s.addShape(pres.shapes.RECTANGLE, { x: 8.95, y: 1.6, w: 0.25, h: 0.25, fill: { color: C.accent3 }, line: { color: C.accent3 }, objectName: "Key fixed" });
  s.addText("Fixed resolution", { isTextBox: true, x: 9.3, y: 1.55, w: 3.4, h: 0.35, fontSize: 14, color: C.text1, margin: 0, valign: "middle" });
  s.addShape(pres.shapes.RECTANGLE, { x: 8.95, y: 2.05, w: 0.25, h: 0.25, fill: { color: C.accent1 }, line: { color: C.accent1 }, objectName: "Key adaptive" });
  s.addText("Adaptive policy", { isTextBox: true, x: 9.3, y: 2.0, w: 3.4, h: 0.35, fontSize: 14, color: C.text1, margin: 0, valign: "middle" });
  bullets(s, [
    "Best fixed (480 px): 2.74% AP; best adaptive (sequence): 1.56%",
    "All policies kept drops under 0.2%, except fixed 576 at 2.7%",
    "Absolute AP is low everywhere: these are frozen M3FD models",
  ], { x: 8.95, y: 2.7, w: 3.8, h: 3.8, size: 16 });
}

{
  const s = slide("CONTENT", "Heavy models drop frames; adaptation trims cost",
    "With a 20 Hz source (50 ms between arrivals) and a 100 ms service budget, Faster R-CNN and RetinaNet cannot keep up on the Jetson and drop half or more of the arrivals. The guarded policy lowered service time, drops and energy relative to fixed 576 for RetinaNet, with similar AP, but this pattern did not hold for every family.");
  const hdr = (t) => ({ text: t, options: { bold: true, color: HEX.white, fill: { color: HEX.night }, fontSize: 14, align: "center", valign: "middle" } });
  const cell = (t, o = {}) => ({ text: t, options: { fontSize: 14, align: o.left ? "left" : "center", valign: "middle", bold: !!o.b, color: o.c || HEX.ink, fill: { color: o.f || HEX.white } } });
  const rows = [
    [hdr("Model"), hdr("Policy"), hdr("Person AP %"), hdr("Mean service ms"), hdr("Drops %"), hdr("J / completed")],
    [cell("YOLO26n", { left: true, b: true }), cell("fixed 576"), cell("1.318"), cell("50.9"), cell("2.66"), cell("1.03")],
    [cell("", { f: "F7F8FA" }), cell("guarded", { f: "F7F8FA" }), cell("1.546", { f: "F7F8FA" }), cell("47.7", { f: "F7F8FA" }), cell("0.15", { f: "F7F8FA" }), cell("1.00", { f: "F7F8FA" })],
    [cell("Faster R-CNN", { left: true, b: true }), cell("fixed 576"), cell("0.408"), cell("139.2"), cell("64.08", { c: HEX.rust, b: true }), cell("4.33")],
    [cell("", { f: "F7F8FA" }), cell("guarded", { f: "F7F8FA" }), cell("0.358", { f: "F7F8FA" }), cell("130.1", { f: "F7F8FA" }), cell("61.57", { c: HEX.rust, b: true, f: "F7F8FA" }), cell("3.71", { f: "F7F8FA" })],
    [cell("RetinaNet", { left: true, b: true }), cell("fixed 576"), cell("0.656"), cell("109.9"), cell("54.78", { c: HEX.rust, b: true }), cell("3.34")],
    [cell("", { f: "F7F8FA" }), cell("guarded", { f: "F7F8FA" }), cell("0.673", { f: "F7F8FA" }), cell("97.5", { f: "F7F8FA" }), cell("49.03", { c: HEX.rust, b: true, f: "F7F8FA" }), cell("2.56", { f: "F7F8FA" })],
  ];
  s.addTable(rows, { x: 0.6, y: 1.5, w: 12.1, colW: [2.3, 1.9, 1.9, 2.2, 1.7, 2.1], rowH: 0.55, border: { type: "solid", pt: 0.75, color: HEX.grid }, fontFace: "Calibri", objectName: "KAIST cost table" });
  caption(s, "Jetson AGX Orin, six full KAIST sequences. 20 Hz arrivals (50 ms period); 100 ms service budget. AP is the equal-weight mean of six per-sequence causal scores.", 5.55, { h: 0.6 });
  s.addText("Guarded RetinaNet: 11% less service time and 23% less energy per completed frame than fixed 576, at similar AP.", { isTextBox: true, x: 0.6, y: 6.1, w: 12.1, h: 0.5, fontSize: 16, bold: true, color: C.text1, margin: 0 });
}

{
  const s = slide("CONTENT", "Daytime accuracy beats nighttime for every policy",
    "Each panel is one detector family; amber bars are day, blue bars are night. The day advantage holds across every policy. These are separate day and night recordings, so they do not show how a controller behaves through a natural day-to-night transition.");
  s.addImage({ path: SP + "/media/image1.png", x: 0.6, y: 1.5, w: 12.1, h: 3.63, objectName: "Day/night chart", altText: "Bar charts of day versus night person AP for YOLO26n, Faster R-CNN and RetinaNet across fixed and adaptive policies" });
  bullets(s, [
    "YOLO26n fixed 480: 3.76% AP in daytime versus 1.72% at night",
    "Absolute transfer accuracy is weak in both conditions",
    "Separate day and night recordings are not natural transitions",
  ], { x: 0.6, y: 5.4, w: 12.1, h: 1.4, size: 16 });
}

{
  const s = slide("CONTENT_DARK", "Recorded controller replays on KAIST",
    "These replays are built from saved predictions and controller decisions. The panels show the RGB and thermal views, the boxes, and the input size the controller chose for each frame. They are illustrative clips, not new measurements.");
  s.addImage({ path: SP + "/media/image2.gif", x: 0.6, y: 1.4, w: 5.95, h: 4.07, objectName: "Day replay GIF", altText: "Daytime KAIST replay showing controller resolution decisions and detections" });
  s.addImage({ path: SP + "/media/image3.gif", x: 6.78, y: 1.4, w: 5.95, h: 4.07, objectName: "Night replay GIF", altText: "Nighttime KAIST replay showing controller resolution decisions and detections" });
  s.addText("Daytime", { isTextBox: true, x: 0.6, y: 5.6, w: 5.95, h: 0.4, fontSize: 18, bold: true, color: C.accent1, margin: 0 });
  s.addText("Nighttime", { isTextBox: true, x: 6.78, y: 5.6, w: 5.95, h: 0.4, fontSize: 18, bold: true, color: C.accent1, margin: 0 });
  caption(s, "Saved predictions and controller decisions; illustrative clips. KAIST: Hwang et al., CVPR 2015; CC BY-NC-SA 4.0.", 6.25, { color: C.accent5 });
}

sec("Transfer and tiny objects");
{
  const s = slide("CONTENT", "Frozen transfer to RGBT-Tiny collapses",
    "Same frozen weights, same fixed 576 input, same three shared classes (bus, car, person). On M3FD the shared-class AP is around 44–55%; on RGBT-Tiny it is around 0.1%. The scale audit explains much of the gap: 80% of shared-class objects in RGBT-Tiny are smaller than 16 by 16 native pixels, compared with 8% in M3FD.");
  bar(s, [
    { name: "M3FD", labels: ["YOLO26n", "Faster R-CNN", "RetinaNet"], values: [54.730, 51.904, 43.793] },
    { name: "RGBT-Tiny", labels: ["YOLO26n", "Faster R-CNN", "RetinaNet"], values: [0.095, 0.114, 0.013] },
  ], { x: 0.6, y: 1.45, w: 7.4, h: 5.1, colors: [HEX.teal, HEX.rust], max: 65, fmt: "0.0##", valTitle: "Shared-class AP (%)", title: "Bus, car, person; fixed 576; frozen M3FD weights", name: "Transfer chart" });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 8.4, y: 1.55, w: 4.3, h: 3.1, rectRadius: 0.08, fill: { color: C.background2 }, line: { color: C.background2 }, objectName: "Scale card" });
  s.addText("Objects smaller than 16 × 16 px", { isTextBox: true, x: 8.65, y: 1.7, w: 3.8, h: 0.45, fontSize: 16, bold: true, color: C.text1, margin: 0 });
  stat(s, 8.65, 2.15, 1.8, "8.3%", "M3FD", C.accent2, { numSize: 36, labelH: 0.4 });
  stat(s, 10.6, 2.15, 1.9, "80.3%", "RGBT-Tiny", C.accent4, { numSize: 36, labelH: 0.4 });
  s.addText("Share of shared-class annotations, from original labels", { isTextBox: true, x: 8.65, y: 3.65, w: 3.8, h: 0.8, fontSize: 12, italic: true, color: C.accent3, margin: 0 });
  bullets(s, ["All 37,770 model/input evaluations completed", "COCO IoU AP; no target fitting or threshold selection"], { x: 8.4, y: 4.95, w: 4.3, h: 1.6, size: 14 });
}

{
  const s = slide("CONTENT", "Training on RGBT-Tiny still misses pedestrians",
    "A YOLO26n trained on RGBT-Tiny itself, with a group-disjoint split, reaches 15.5% seven-class AP but finds almost no pedestrians at the normal 0.25 confidence threshold. Dropping the threshold to 0.001 raises pedestrian recall to about 16% at the price of over 54,000 false positives, so the threshold is not the fix. The examples show pedestrians 4 to 9 pixels wide.");
  stat(s, 0.6, 1.5, 3.3, "15.5%", "seven-class validation AP at fixed 640", C.accent1);
  stat(s, 0.6, 3.15, 3.3, "1.05%", "pedestrian recall at confidence 0.25 (107 of 10,229)", C.accent4);
  stat(s, 0.6, 4.8, 3.3, "54,190", "false positives when confidence drops to 0.001 (recall 15.9%)", C.accent3);
  s.addImage({ path: SP + "/media/examples_crop.png", x: 4.4, y: 1.45, w: 8.3, h: 4.68, objectName: "RGBT-Tiny examples", altText: "Validation examples: tiny pedestrians with low-confidence or missing detections in RGB and thermal views" });
  caption(s, "Green: ground truth · blue dashed: best overlapping pedestrian box. Split: 20,218 train / 4,419 validation / 4,294 sealed holdout pairs.", 6.25, { x: 4.4, w: 8.3, h: 0.55 });
}

{
  const s = slide("CONTENT", "More pixels did not rescue the detector",
    "Same checkpoint, all 4,419 validation pairs. Going to 960 doubles pedestrian recall but loses overall AP; 1280 and tiling are worse on both. Tiling also nearly triples p95 latency. Fixed 640 remains the overall reference, so a controller that simply escalates resolution would not help this detector.");
  bar(s, [
    { name: "Overall AP %", labels: ["Fixed 640", "Fixed 960", "Fixed 1280", "4 tiles at 640"], values: [15.511, 12.020, 3.555, 6.228] },
    { name: "Pedestrian recall %", labels: ["Fixed 640", "Fixed 960", "Fixed 1280", "4 tiles at 640"], values: [1.046, 2.620, 0.616, 1.251] },
  ], { x: 0.6, y: 1.45, w: 7.6, h: 5.1, colors: [HEX.amber, HEX.slate], max: 18, valTitle: "%", title: "Target-trained YOLO26n, 4,419 validation pairs", name: "Detail chart" });
  card(s, 8.6, 1.55, 4.1, 2.35, "p95 latency", ["640: 10.2 ms", "960: 10.0 ms · 1280: 11.5 ms", "Tiles: 27.3 ms"]);
  card(s, 8.6, 4.15, 4.1, 2.4, "Takeaway", "Escalating resolution is not a safe fallback for this checkpoint; the detector, not the input size, is the bottleneck.", { fill: "FBEFE6" });
}

sec("Systems results");
{
  const s = slide("CONTENT", "Deployment cost: Jetson Orin vs. workstation",
    "Same 120 predecoded indoor pairs, fixed 576, three fresh processes per model and platform. The workstation is 6 to 11 times faster, but hardware and backend both differ, so this is a deployment-stack comparison. The two energy measurements have different scopes, so no cross-platform energy ratio is claimed.");
  bar(s, [
    { name: "Jetson AGX Orin (TensorRT)", labels: ["YOLO26n", "Faster R-CNN", "RetinaNet"], values: [26.19, 95.64, 58.15] },
    { name: "Workstation RTX 6000 Ada (PyTorch)", labels: ["YOLO26n", "Faster R-CNN", "RetinaNet"], values: [4.19, 8.89, 14.64] },
  ], { x: 0.6, y: 1.45, w: 7.6, h: 5.1, colors: [HEX.amber, HEX.slate], max: 110, valTitle: "Mean service (ms)", title: "Fixed 576, 120 matched pairs, 18 runs", name: "Platform chart" });
  card(s, 8.6, 1.55, 4.1, 2.4, "Energy per frame", ["Orin rails: 0.51 / 2.94 / 2.01 J", "Workstation GPU: 0.45 / 2.31 / 3.90 J", "(YOLO / Faster R-CNN / RetinaNet)"]);
  card(s, 8.6, 4.2, 4.1, 2.35, "Read with care", ["Backends differ: compare stacks, not chips", "Energy scopes differ: no efficiency ratio"], { fill: "FBEFE6" });
}

{
  const s = slide("CONTENT", "New: GPU contention slows the heavier models",
    "New study: 54 runs. All 841 M3FD validation pairs, three families, fixed 576 versus the guarded controller, three conditions, three fresh processes each. The contender runs only during the middle third of the frames. A competing GPU matrix workload adds 12 to 17 ms per frame for the two heavier models and about 3 ms for YOLO; two busy CPU processes have no measurable effect.");
  bar(s, [
    { name: "Quiet", labels: ["YOLO26n", "Faster R-CNN", "RetinaNet"], values: [45.3, 49.7, 51.1] },
    { name: "CPU contention", labels: ["YOLO26n", "Faster R-CNN", "RetinaNet"], values: [45.5, 49.7, 51.2] },
    { name: "GPU contention", labels: ["YOLO26n", "Faster R-CNN", "RetinaNet"], values: [48.6, 63.4, 68.0] },
  ], { x: 0.6, y: 1.45, w: 7.6, h: 5.1, colors: [HEX.steel, HEX.teal, HEX.rust], max: 80, valTitle: "Mean service (ms)", title: "Fixed 576, middle third of frames (intervention window)", name: "Contention chart", gap: 50 });
  stat(s, 8.6, 1.55, 4.1, "+33%", "RetinaNet service time under GPU contention (51 → 68 ms)", C.accent4);
  stat(s, 8.6, 3.25, 4.1, "~0%", "change under two busy CPU processes, all three families", C.accent2);
  s.addText("Service includes native image decoding. GPU energy includes the contender, so it is not isolated model energy.", { isTextBox: true, x: 8.6, y: 5.05, w: 4.1, h: 1.4, fontSize: 13, italic: true, color: C.accent3, margin: 0 });
}

{
  const s = slide("CONTENT", "New: an infeasible budget cost accuracy",
    "The frozen 25 ms budget was infeasible because service including decoding is 45 to 51 ms. The guarded controller therefore dropped to 480 px on nearly every frame. That cost 1.6 to 3.3 AP points but saved at most about 1 ms, because decoding and fixed overheads dominate. Lesson: the controller needs a feasible budget and a cost model that covers the whole pipeline, not just inference.");
  const hdr = (t) => ({ text: t, options: { bold: true, color: HEX.white, fill: { color: HEX.night }, fontSize: 14, align: "center", valign: "middle" } });
  const c = (t, o = {}) => ({ text: t, options: { fontSize: 14, align: o.left ? "left" : "center", valign: "middle", bold: !!o.b, color: o.c || HEX.ink } });
  s.addTable([
    [hdr("Model"), hdr("AP fixed 576"), hdr("AP guarded"), hdr("Change"), hdr("Quiet service fixed / guarded")],
    [c("YOLO26n", { left: true, b: true }), c("43.83"), c("42.15"), c("−1.68", { c: HEX.rust, b: true }), c("45.7 / 46.3 ms")],
    [c("Faster R-CNN", { left: true, b: true }), c("40.77"), c("39.15"), c("−1.62", { c: HEX.rust, b: true }), c("50.2 / 50.0 ms")],
    [c("RetinaNet", { left: true, b: true }), c("34.22"), c("30.95"), c("−3.27", { c: HEX.rust, b: true }), c("51.4 / 50.7 ms")],
  ], { x: 0.6, y: 1.5, w: 7.9, colW: [1.9, 1.5, 1.5, 1.2, 1.8], rowH: 0.6, border: { type: "solid", pt: 0.75, color: HEX.grid }, fontFace: "Calibri", objectName: "Contention AP table" });
  caption(s, "M3FD validation (841 pairs), COCO AP %. Identical AP across the three repetitions of each case.", 4.3, { w: 7.9, h: 0.5 });
  bullets(s, [
    "Frozen budget: 25 ms per frame",
    "Actual service with decoding: 45–51 ms",
    "~99% of frames over budget in every condition",
  ], { x: 0.6, y: 4.95, w: 7.9, h: 1.7, size: 16 });
  card(s, 8.9, 1.5, 3.8, 5.05, "Lesson", ["An infeasible budget pushes the controller to its lowest setting", "Decoding dominates, so a smaller input saves almost nothing", "Budgets and cost models must cover the full pipeline"], { fill: "FBEFE6" });
}

sec("Own camera");
{
  const s = slide("CONTENT", "Own camera: a 10-minute M364C recording",
    "First native recording from the RGB/thermal camera. Every frame has a hardware timestamp. Because each stream was saved independently at about 5 frames per second, only 1,048 pairs fall within 50 ms of each other. Calibration is applied, but registration and exposure synchronization are not yet verified, and the scene is an indoor lab with no people, so there is no accuracy result here.");
  stat(s, 0.6, 1.55, 2.8, "2,725", "RGB frames saved", C.accent2);
  stat(s, 3.65, 1.55, 2.8, "2,737", "thermal frames saved", C.accent1);
  stat(s, 6.7, 1.55, 2.8, "1,048", "pairs within 50 ms", C.text1);
  stat(s, 9.75, 1.55, 2.95, "23 ms", "median pairing skew (p95 48 ms)", C.accent3);
  card(s, 0.6, 3.75, 5.9, 2.85, "Verified", ["Hardware timestamp on every saved frame", "Both streams strictly increasing in time", "Existing zoom-dependent calibration applied"]);
  card(s, 6.83, 3.75, 5.9, 2.85, "Not yet verified", ["Exposure synchronization and geometric registration", "Human labels (20 review pairs are prepared)", "Varied scenes: one indoor view, no people"], { fill: "FBEFE6" });
}

{
  const s = slide("CONTENT", "New: camera replay timing on the Jetson",
    "Twelve fresh-process trials on the 1,048 retained pairs: nine offline runs across the three families and three wall-clock YOLO replays at the real arrival times. No arrivals were skipped. Wall-clock energy per frame is much higher because it includes idle waiting between sparse arrivals, so it is not comparable with offline energy. The three runs reuse one scene, so no stable p99 is claimed.");
  bar(s, [
    { name: "Mean service ms", labels: ["YOLO26n", "RetinaNet", "Faster R-CNN"], values: [34.28, 76.48, 108.31] },
    { name: "Mean run p95 ms", labels: ["YOLO26n", "RetinaNet", "Faster R-CNN"], values: [43.27, 86.32, 121.24] },
  ], { x: 0.6, y: 1.45, w: 7.6, h: 5.1, colors: [HEX.amber, HEX.slate], max: 140, valTitle: "ms", title: "Offline replay, 3 fresh processes per family, Jetson fixed 576", name: "Replay chart" });
  stat(s, 8.6, 1.55, 4.1, "0.68 J", "host-rail energy per YOLO26n frame, offline (Faster R-CNN 3.66 J)", C.accent1);
  stat(s, 8.6, 3.25, 4.1, "0 skipped", "arrivals in the three wall-clock YOLO replays (p95 54 ms)", C.accent2, { numSize: 36 });
  s.addText("Unannotated: timing and energy only. One scene reused; no stable-p99 or accuracy claim.", { isTextBox: true, x: 8.6, y: 5.05, w: 4.1, h: 1.3, fontSize: 13, italic: true, color: C.accent3, margin: 0 });
}

sec("Conclusions");
{
  const s = slide("CONTENT", "What the evidence supports, and what it does not",
    "This slide comes from the claim review. Each claim on the left has a result behind it. The right column lists claims that sound plausible but are not supported, which the talk should avoid making.");
  card(s, 0.6, 1.5, 5.9, 5.1, "Supported", [
    "Resolution trades accuracy against cost differently for each detector family",
    "Some adaptive policies reduce service time, drops and energy for heavier models",
    "GPU contention measurably slows two-stage and focal-loss detectors",
    "Three families deploy on Jetson TensorRT with gated numerical checks",
  ], { fill: "E6F4F2", size: 18 });
  card(s, 6.83, 1.5, 5.9, 5.1, "Not supported", [
    "A universal adaptive advantage over fixed resolution",
    "Robust cross-dataset transfer or state-of-the-art accuracy",
    "Effectiveness of the new probing controller (validation still running)",
    "Verified camera synchronization, registration or accuracy",
    "A cross-platform energy-efficiency ratio",
  ], { fill: "FBEFE6", size: 18 });
}

{
  const s = slide("CONTENT", "Limitations",
    "State the limitations plainly; they bound every result in the talk.");
  const items = [
    ["Few sequences", "Only six KAIST sequences; bootstrap intervals are wide"],
    ["Frozen transfer", "Source-trained models; target accuracy is low for every policy"],
    ["Two platforms", "Orin and one workstation; backends also differ"],
    ["One camera scene", "Indoor, no people, no labels; separate day/night is not a transition"],
    ["Baselines", "ApproxDet and Chanakya pass compatibility checks only; not reproduced"],
    ["Energy scopes", "Host rails versus GPU-only NVML; not directly comparable"],
  ];
  items.forEach(([h, b], i) => {
    const x = 0.6 + (i % 2) * 6.23, y = 1.5 + Math.floor(i / 2) * 1.7;
    s.addShape(pres.shapes.OVAL, { x, y: y + 0.1, w: 0.45, h: 0.45, fill: { color: C.accent3 }, line: { color: C.accent3 }, objectName: "Limit dot " + h });
    s.addText("!", { isTextBox: true, x, y: y + 0.1, w: 0.45, h: 0.45, fontSize: 16, bold: true, color: C.background1, align: "center", valign: "middle", margin: 0 });
    s.addText(h, { isTextBox: true, x: x + 0.65, y, w: 5.2, h: 0.5, fontSize: 18, bold: true, color: C.text1, margin: 0, valign: "middle" });
    s.addText(b, { isTextBox: true, x: x + 0.65, y: y + 0.55, w: 5.2, h: 0.9, fontSize: 15, color: C.text1, margin: 0, valign: "top" });
  });
}

{
  const s = slide("CONTENT", "Work in progress and next steps",
    "Separate what is running now from what needs new data or equipment. The fresh holdout stays sealed until the detector, controller, baselines and protocol are frozen; it is scored once.");
  card(s, 0.6, 1.5, 3.85, 5.1, "Running now", ["Stock vs. P2 detector refinement (12 epochs or 45 min per arm)", "Probing controller validation with no-probe and random controls", "Then: freeze everything, score the sealed holdout once"], { size: 17 });
  card(s, 4.74, 1.5, 3.85, 5.1, "Needs new data", ["Three varied 10–15 min camera sessions with people", "Joint pair sampling and exposure checks", "Human labels if camera accuracy is required", "External power-meter cross-check"], { size: 17 });
  card(s, 8.88, 1.5, 3.85, 5.1, "Research direction", ["Reliability-aware probing and fallback when detector feedback is weak", "Feasible budgets with full-pipeline cost models", "Full comparisons against published adaptive systems"], { size: 17 });
}

{
  const s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: section });
  s.addText("Conclusion", { placeholder: "title" });
  s.addText([
    { text: "Resolution control is a real cost lever, but only as reliable as the detector it listens to.", options: { breakLine: true, bold: true, color: C.background1 } },
    { text: " ", options: { breakLine: true, fontSize: 8 } },
    { text: "A reproducible RGB–thermal pipeline across three detector families and two platforms showed useful tradeoffs, not a universal adaptive win. Fix detector reliability on the target data and keep budgets feasible before expecting adaptation to pay off.", options: { fontSize: 18 } },
  ], { placeholder: "body" });
  s.addText("Questions?", { isTextBox: true, x: 0.8, y: 6.2, w: 6, h: 0.6, fontSize: 24, bold: true, color: C.accent1, margin: 0, fontFace: THEME.headFontFace });
  s.addNotes("Restate the main message and open for questions. If asked about the controller: it is a prototype under validation, and the fresh holdout is still sealed.");
}

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
