// Final presentation, CS-4714. Style matches the proposal deck:
// white slides, Times New Roman, navy headings, green = positive, dark red = negative.
const pptxgen = require("pptxgenjs");
const { applyTheme } = require("/root/.claude/skills/synced/1c51b3e1-a5a2-442e-8604-86ec29f2df22_0c906b00-6e4e-4e65-83a2-1f5b4f89387c/pptx/scripts/apply_theme.js");

const THEME = {
  name: "CS4714 Capstone",
  headFontFace: "Times New Roman",
  bodyFontFace: "Times New Roman",
  colors: {
    dk1: "172B3B", lt1: "FFFFFF", dk2: "173B55", lt2: "EEF2F6",
    accent1: "173B55", accent2: "24704F", accent3: "9B3A35", accent4: "546572",
    accent5: "8FA6BF", accent6: "C9D3DE", hlink: "173B55", folHlink: "546572",
  },
};
const HEX = THEME.colors;
const OUT = "presentation-cs4714-Mouhamadou-Mbengue.pptx";

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5 in, same as the proposal deck
pres.author = "Mouhamadou Mbengue";
pres.title = "Sentiment Classification of Nigerian Banking App Reviews";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;

// ------------------------------------------------------------------ layouts
pres.defineSlideMaster({
  title: "TITLE",
  background: { color: "FFFFFF" },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.9, y: 1.7, w: 11.5, h: 1.7,
      fontSize: 40, bold: true, color: C.text2, valign: "bottom", align: "left", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.9, y: 3.6, w: 11.5, h: 2.6,
      fontSize: 22, color: C.text1, valign: "top", align: "left", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: "FFFFFF" },
  slideNumber: { x: 12.2, y: 6.95, w: 0.6, h: 0.3, fontSize: 12, color: C.accent4, align: "right" },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.75, y: 0.45, w: 11.83, h: 0.8,
      fontSize: 34, bold: true, color: C.text2, valign: "middle", align: "left", margin: 0 }, text: "" } },
  ],
});

// ------------------------------------------------------------------ helpers
let n = 0;
const name = (s) => `${s}-${++n}`;
function text(slide, t, o) {
  slide.addText(t, Object.assign({ isTextBox: true, margin: 0, color: C.text1, fontSize: 18, valign: "top",
    objectName: name("text") }, o));
}
function card(slide, x, y, w, h, fill) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08,
    fill: { color: fill || C.background2 }, line: { color: fill || C.background2 }, objectName: name("card") });
}
function stat(slide, x, y, w, big, label, color, bigSize) {
  text(slide, big, { x, y, w, h: 0.9, fontSize: bigSize || 44, bold: true, color: color || C.text2, valign: "bottom" });
  text(slide, label, { x, y: y + 0.95, w, h: 0.75, fontSize: 16, color: C.accent4 });
}
const chartText = { catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt",
  legendFontFace: "+mn-lt", titleFontFace: "+mn-lt" };
function content(section, title) {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: section });
  s.addText(title, { placeholder: "title" });
  return s;
}

// ================================================================== 1. Title
pres.addSection({ title: "Introduction" });
let s = pres.addSlide({ masterName: "TITLE", sectionTitle: "Introduction" });
s.addText("Sentiment Classification of Nigerian Banking App Reviews", { placeholder: "title" });
s.addText([
  { text: "Comparing Logistic Regression and GRU Models", options: { breakLine: true } },
  { text: " ", options: { breakLine: true, fontSize: 12 } },
  { text: "CS-4714 Natural Language Processing  ·  Final project presentation", options: { fontSize: 16, color: C.accent4, breakLine: true } },
  { text: "Mouhamadou Mbengue  ·  December 2026", options: { fontSize: 16, color: C.accent4 } },
], { placeholder: "body" });
s.addNotes("About 15 seconds. Good morning. My project classifies Google Play reviews of Nigerian banking apps as positive or negative, and compares a classic model, TF-IDF with logistic regression, against a neural model, a GRU. I will cover the data, the two models, the results on quality and cost, an extra test on a bank the models never saw, and what the errors tell us.");

// ================================================================== 2. Problem
s = content("Introduction", "Can a simple model sort reviews as well as a neural one?");
text(s, "Banking app reviews describe transfer failures, login problems and good service, written informally and in large numbers.",
  { x: 0.75, y: 1.5, w: 5.6, h: 1.1, fontSize: 18 });
card(s, 0.75, 2.85, 5.6, 1.15);
text(s, [{ text: "“great bank, I love your services”", options: { italic: true, breakLine: true } },
  { text: "5 stars  →  positive", options: { fontSize: 14, color: C.accent4 } }],
  { x: 1.0, y: 3.0, w: 5.1, h: 0.9, fontSize: 20, color: C.accent2 });
card(s, 0.75, 4.2, 5.6, 1.15);
text(s, [{ text: "“Not too good after the upgrade”", options: { italic: true, breakLine: true } },
  { text: "1 star  →  negative", options: { fontSize: 14, color: C.accent4 } }],
  { x: 1.0, y: 4.35, w: 5.1, h: 0.9, fontSize: 20, color: C.accent3 });
text(s, "Real reviews from the dataset", { x: 0.75, y: 5.5, w: 5.6, h: 0.35, fontSize: 12, color: C.accent4 });
text(s, "Research question", { x: 7.0, y: 1.5, w: 5.6, h: 0.45, fontSize: 22, bold: true, color: C.text2 });
text(s, "How do TF-IDF + logistic regression and a GRU compare in classification quality and computational cost?",
  { x: 7.0, y: 2.0, w: 5.6, h: 1.4, fontSize: 20 });
text(s, "Hypothesis", { x: 7.0, y: 3.75, w: 5.6, h: 0.45, fontSize: 22, bold: true, color: C.text2 });
text(s, "The GRU reads words in order, so it might handle negation and “but” better. Logistic regression may be just as good at much lower cost.",
  { x: 7.0, y: 4.25, w: 5.6, h: 1.6, fontSize: 18 });
s.addNotes("About 1 minute. Banks receive thousands of app reviews. Reading them by hand does not scale, so we want to classify them automatically. The question is whether a sequence model like a GRU, which reads words in order, is worth its extra cost compared with a simple linear model on word features. My hypothesis was that the GRU might help with negation and contrast, but logistic regression might be competitive and much cheaper.");


// ================================================================== 3. Data + cleaning
pres.addSection({ title: "Data" });
s = content("Data", "334,415 real reviews of 16 Nigerian banking apps");
text(s, "Google Play reviews of 16 Nigerian banks’ mobile apps, 2012–2024 (Hugging Face, Federal University Lokoja)",
  { x: 0.75, y: 1.45, w: 5.2, h: 0.9, fontSize: 16 });
[["1–2 stars", "  →  Negative (0)", C.accent3], ["3 stars", "  →  excluded", C.accent4], ["4–5 stars", "  →  Positive (1)", C.accent2]]
  .forEach(([a, b, col], i) => {
    card(s, 0.75, 2.5 + i * 0.95, 5.2, 0.8);
    text(s, [{ text: a, options: { bold: true, color: col } }, { text: b, options: { color: col } }],
      { x: 1.0, y: 2.5 + i * 0.95, w: 4.8, h: 0.8, fontSize: 20, valign: "middle" });
  });
text(s, "Labels come from stars, not from people reading the text. The models see only the text.",
  { x: 0.75, y: 5.45, w: 5.2, h: 0.9, fontSize: 16, bold: true, color: C.text2 });
s.addChart(pres.charts.BAR, [{
  name: "Reviews remaining",
  labels: ["Raw reviews", "No empty or 3-star", "Each text once", "No conflicting labels",
    "English only", "No near-copies", "Zenith held out", "Random sample"],
  values: [334415, 312104, 197676, 196317, 193793, 186902, 173749, 100000],
}], Object.assign({
  x: 6.3, y: 1.35, w: 6.5, h: 5.4, barDir: "bar", catAxisOrientation: "maxMin",
  chartColors: [HEX.accent1], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "#,##0",
  dataLabelFontSize: 13, dataLabelColor: HEX.dk1, catAxisLabelFontSize: 14, catAxisLabelColor: HEX.dk1,
  valAxisHidden: true, valGridLine: { style: "none" }, catGridLine: { style: "none" }, showLegend: false,
  valAxisMaxVal: 430000, barGapWidthPct: 45, showTitle: true, title: "Cleaning: reviews remaining after each step",
  titleFontSize: 15, titleColor: HEX.dk2, objectName: "cleaning-chart",
}, chartText));
text(s, "Source: “Nigerian Banks: Bank Reviews Dataset Collection”, Hugging Face (Apache-2.0), revision 27d2b6e",
  { x: 0.75, y: 6.9, w: 11.0, h: 0.3, fontSize: 11, color: C.accent4 });
s.addNotes("About 1.5 minutes. The data: about 334 thousand public Google Play reviews of the apps of 16 Nigerian banks. Stars become labels: one or two stars negative, four or five positive, three stars left out. Key point: the labels come from stars, nobody checked the text, so some are wrong; I come back to this at the end. The chart shows the cleaning: remove empty and 3-star reviews; keep each repeated text once, because copies in both training and test would be cheating; remove texts rated both high and low; keep English reviews; merge near-copies like 'Great app!!' and 'great app'; set Zenith Bank aside for the extension; and draw a random sample of 100 thousand.");

// ================================================================== 4. Setup: splits + models
s = content("Data", "A fair race: same data, two models");
[["Train", "80,000", "models learn", C.accent1, 0.75], ["Validation", "10,000", "choose settings", C.accent5, 3.85],
 ["Test", "10,000", "final exam, used once", C.accent4, 6.95], ["Unseen bank", "12,041", "Zenith, never trained on", C.accent2, 10.05]]
  .forEach(([h, v, d, col, x]) => {
    const w = x > 10 ? 2.55 : 2.85;
    card(s, x, 1.45, w, 1.45, col);
    text(s, [{ text: h + "  ", options: { fontSize: 16, bold: true } }, { text: v, options: { fontSize: 26, bold: true } }],
      { x: x + 0.2, y: 1.55, w: w - 0.4, h: 0.65, color: C.background1, valign: "middle" });
    text(s, d, { x: x + 0.2, y: 2.25, w: w - 0.4, h: 0.5, fontSize: 14, color: C.background1 });
  });
text(s, "100,000 reviews from 15 banks, split 80/10/10 by bank and sentiment  ·  no review or near-copy in two sets (checked in code)",
  { x: 0.75, y: 3.0, w: 11.85, h: 0.4, fontSize: 14, color: C.accent4 });
card(s, 0.75, 3.6, 5.75, 2.85); card(s, 6.85, 3.6, 5.75, 2.85);
text(s, "TF-IDF + logistic regression", { x: 1.05, y: 3.75, w: 5.2, h: 0.45, fontSize: 20, bold: true, color: C.text2 });
const lrB = ["Weights for words and word pairs (92,416 features)", "One learned weight per feature, summed up", "Best of 6 settings on validation"];
text(s, lrB.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < lrB.length - 1, paraSpaceAfter: 8 } })),
  { x: 1.05, y: 4.3, w: 5.2, h: 2.0, fontSize: 16 });
text(s, "Embeddings + GRU", { x: 7.15, y: 3.75, w: 5.2, h: 0.45, fontSize: 20, bold: true, color: C.text2 });
const gruB = ["Words → embeddings → one GRU layer → probability", "Reads words in order; 1.14 million parameters", "Early stopping; 3 runs (seeds 42, 1, 2)"];
text(s, gruB.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < gruB.length - 1, paraSpaceAfter: 8 } })),
  { x: 7.15, y: 4.3, w: 5.2, h: 2.0, fontSize: 16 });
text(s, "Reference: majority class (always predicts the most common label)", { x: 0.75, y: 6.6, w: 11.0, h: 0.35, fontSize: 13, color: C.accent4 });
s.addNotes("About 1.5 minutes. Both models use exactly the same saved data: 80 thousand reviews to learn from, 10 thousand to choose settings, and 10 thousand as the final exam, used only once at the end. For the extension, all Zenith Bank reviews were kept out of training as a second exam. No review or near-copy appears in two sets; the code checks this. The two models: logistic regression gives each word and word pair a learned weight and adds them up; I picked the best of six settings on validation. The GRU turns words into learned vectors and reads them in order with a running memory, then outputs a probability. I trained it three times with different seeds to see the variation. The majority class is a sanity check.");

// ================================================================== 7. Quality
pres.addSection({ title: "Results" });
s = content("Results", "Both models get about 9 out of 10 reviews right");
s.addChart(pres.charts.BAR, [{ name: "Macro-F1", labels: ["Majority class", "TF-IDF + LR", "GRU (mean of 3)"], values: [0.338, 0.906, 0.908] }],
  Object.assign({
    x: 0.6, y: 1.4, w: 6.8, h: 5.2, barDir: "col", chartColors: [HEX.accent6, HEX.accent4, HEX.accent1],
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000", dataLabelFontSize: 16, dataLabelColor: HEX.dk1,
    catAxisLabelFontSize: 15, catAxisLabelColor: HEX.dk1, valAxisLabelFontSize: 12, valAxisLabelColor: HEX.accent4,
    valAxisMinVal: 0, valAxisMaxVal: 1, valAxisMajorUnit: 0.2, valGridLine: { color: "E3E8EE", size: 0.5 },
    catGridLine: { style: "none" }, showLegend: false, showTitle: true, title: "Macro-F1, main test set (10,000 reviews)",
    titleFontSize: 15, titleColor: HEX.dk2, barGapWidthPct: 60, objectName: "quality-chart",
  }, chartText));
stat(s, 8.0, 1.5, 4.6, "A tie", "Accuracy 90.6% vs 90.8%; the GRU’s +0.002 is about its own run-to-run variation");
stat(s, 8.0, 3.5, 4.6, "Could be luck", "McNemar test, p = 0.23: no evidence that either model makes fewer errors");
text(s, "Both score evenly on positive and negative reviews (F1 0.905–0.910).", { x: 8.0, y: 5.6, w: 4.6, h: 0.8, fontSize: 16 });
s.addNotes("About 1 minute. This is the main result. Macro-F1 is the average of the F1 scores of the two classes, so both classes count equally. The majority class gets 0.34. Logistic regression gets 0.906 and the GRU 0.908 on average. The GRU is ahead by 0.002, but its three runs differ from each other by about the same amount. McNemar's test looks only at reviews where one model is right and the other wrong: 271 versus 243. The p-value is 0.23, so the difference could easily be chance.");

// ================================================================== 8. Cost
s = content("Results", "The simple model is far cheaper");
const cost = [
  ["Training time", "2.6 s", "300 s", "about 117× longer"],
  ["Predicting 10,000 reviews", "0.18 s", "1.11 s", "about 6× longer"],
  ["Model size (parameters)", "92,417", "1,140,049", "about 12× more"],
];
cost.forEach(([h, lr, gru, ratio], i) => {
  const x = 0.75 + i * 4.05;
  card(s, x, 1.5, 3.75, 4.3);
  text(s, h, { x: x + 0.3, y: 1.7, w: 3.2, h: 0.45, fontSize: 19, bold: true, color: C.text2 });
  text(s, "TF-IDF + LR", { x: x + 0.3, y: 2.35, w: 3.2, h: 0.35, fontSize: 14, color: C.accent4 });
  text(s, lr, { x: x + 0.3, y: 2.7, w: 3.2, h: 0.75, fontSize: 38, bold: true, color: C.accent4 });
  text(s, "GRU", { x: x + 0.3, y: 3.6, w: 3.2, h: 0.35, fontSize: 14, color: C.accent4 });
  text(s, gru, { x: x + 0.3, y: 3.95, w: 3.2, h: 0.75, fontSize: 38, bold: true, color: C.text2 });
  text(s, ratio, { x: x + 0.3, y: 4.95, w: 3.2, h: 0.45, fontSize: 18, italic: true, color: C.accent3 });
});
text(s, "Same 2-core CPU, no GPU. GRU training includes a validation check after each epoch; a GPU would shrink its training time.",
  { x: 0.75, y: 6.1, w: 11.8, h: 0.6, fontSize: 15, color: C.accent4 });
s.addNotes("About 45 seconds. For the same quality, the costs are very different. On the same two-core CPU, logistic regression trains in under 3 seconds; the GRU takes about 5 minutes per run. Predicting 10 thousand reviews takes 0.18 seconds versus about 1.1 seconds, and the GRU is about 12 times bigger: 1.1 million parameters versus 92 thousand. A GPU would make the GRU faster, so these ratios are for CPU training only.");

// ================================================================== 9. Unseen bank
s = content("Results", "Still works on a bank it has never seen");
s.addChart(pres.charts.BAR, [
  { name: "TF-IDF + LR", labels: ["Main test (15 known banks)", "Unseen Zenith Bank"], values: [0.906, 0.883] },
  { name: "GRU (mean of 3)", labels: ["Main test (15 known banks)", "Unseen Zenith Bank"], values: [0.908, 0.884] },
], Object.assign({
  x: 0.6, y: 1.4, w: 6.8, h: 5.2, barDir: "col", barGrouping: "clustered", chartColors: [HEX.accent4, HEX.accent1],
  showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000", dataLabelFontSize: 15, dataLabelColor: HEX.dk1,
  catAxisLabelFontSize: 15, catAxisLabelColor: HEX.dk1, valAxisLabelFontSize: 12, valAxisLabelColor: HEX.accent4,
  valAxisMinVal: 0.8, valAxisMaxVal: 0.95, valAxisMajorUnit: 0.05, valGridLine: { color: "E3E8EE", size: 0.5 },
  catGridLine: { style: "none" }, showLegend: true, legendPos: "b", legendFontSize: 14, legendColor: HEX.dk1,
  showTitle: true, title: "Macro-F1 (axis starts at 0.80)", titleFontSize: 15, titleColor: HEX.dk2,
  barGapWidthPct: 70, objectName: "unseen-chart",
}, chartText));
const unseen = [
  ["Both still work", "Macro-F1 drops by only about 0.02 on 12,041 Zenith reviews."],
  ["Positives get harder", "Positive recall falls from about 0.90 to 0.84; negatives are unchanged."],
  ["Still a tie", "McNemar p = 0.44."],
  ["One bank only", "It shows transfer to one new bank, not to every bank."],
];
unseen.forEach(([h, b], i) => {
  text(s, h, { x: 8.0, y: 1.5 + i * 1.25, w: 4.6, h: 0.4, fontSize: 19, bold: true, color: C.text2 });
  text(s, b, { x: 8.0, y: 1.9 + i * 1.25, w: 4.6, h: 0.75, fontSize: 16 });
});
s.addNotes("About 1 minute. For the extension, the models were trained without any Zenith Bank reviews, then tested on all 12 thousand of them. Both lose about 0.02 macro-F1, so they mostly learned general sentiment language, not bank-specific words. The drop comes from positive reviews, which become harder to recognise. The two models are still tied. Note the chart's axis starts at 0.8 to make the small drop visible. One held-out bank is evidence for one bank, not proof for all banks.");


// ================================================================== 8. Errors
pres.addSection({ title: "Error analysis" });
s = content("Error analysis", "Many “mistakes” are really wrong stars");
[["41%", "Stars disagree with the words", "“This app is useless…” with 5 stars", C.accent3],
 ["31%", "Genuine model error", "Text and stars agree, model wrong", C.text2],
 ["16%", "No clear sentiment", "“How do I register for the mobile?”", C.accent4],
 ["12%", "Mixed opinion", "“Great app but … Fix this!”", C.accent4]].forEach(([pct, h, ex, col], i) => {
  const x = 0.75 + i * 3.05;
  card(s, x, 1.45, 2.8, 3.35);
  text(s, pct, { x: x + 0.25, y: 1.55, w: 2.3, h: 0.95, fontSize: 50, bold: true, color: col, valign: "bottom" });
  text(s, h, { x: x + 0.25, y: 2.6, w: 2.3, h: 0.75, fontSize: 18, bold: true, color: C.text2 });
  text(s, ex, { x: x + 0.25, y: 3.4, w: 2.3, h: 1.3, fontSize: 15, italic: true });
});
text(s, "150 random test errors read one by one: about 57% are label problems, not real model mistakes.",
  { x: 0.75, y: 5.05, w: 11.85, h: 0.45, fontSize: 18, bold: true, color: C.text2 });
text(s, "Hardest for both models: reviews with “but” or “however” (13–15% wrong vs 9% overall). The GRU is slightly better there, as hypothesised, but the gap is small.",
  { x: 0.75, y: 5.6, w: 11.85, h: 0.8, fontSize: 16 });
text(s, "First-pass categories assigned with AI assistance (see disclosure).", { x: 0.75, y: 6.6, w: 11.0, h: 0.3, fontSize: 12, color: C.accent4 });
s.addNotes("About 1.25 minutes. I read 150 random mistakes. The biggest group, 41 percent, are reviews whose text contradicts the stars, like 'This app is useless' with five stars: the model reads the text correctly, the label is wrong. Another 16 percent have no sentiment, like questions. Only about a third are real model mistakes. So noisy labels are a big reason scores stop around 91 percent. By review type, reviews with 'but' or 'however' are hardest for both models; the GRU does a bit better there, which fits the hypothesis, but the difference is small.");

// ================================================================== 9. Conclusion
pres.addSection({ title: "Conclusion" });
s = content("Conclusion", "Conclusion: the simple model is enough");
[["Same quality", "Macro-F1 about 0.91 on the test set and 0.88 on an unseen bank; no significant difference.", C.text2],
 ["Very different cost", "Logistic regression trains about 117× faster: the practical choice for this task.", C.accent2],
 ["Labels set the limit", "Many remaining errors are stars that contradict the text, not model failures.", C.accent3]]
  .forEach(([h, b, col], i) => {
    const y = 1.4 + i * 1.15;
    s.addShape(pres.shapes.OVAL, { x: 0.75, y: y + 0.05, w: 0.6, h: 0.6, fill: { color: col }, line: { color: col }, objectName: name("num") });
    text(s, String(i + 1), { x: 0.75, y: y + 0.05, w: 0.6, h: 0.6, fontSize: 22, bold: true, color: C.background1, align: "center", valign: "middle" });
    text(s, h, { x: 1.6, y: y, w: 11.0, h: 0.45, fontSize: 22, bold: true, color: C.text2 });
    text(s, b, { x: 1.6, y: y + 0.47, w: 11.0, h: 0.5, fontSize: 17 });
  });
card(s, 0.75, 4.95, 11.85, 1.1);
text(s, [{ text: "Limitations", options: { bold: true, fontSize: 17, color: C.text2, breakLine: true } },
  { text: "Noisy star labels  ·  one held-out bank  ·  small tuning budget  ·  CPU-only timings" }],
  { x: 1.05, y: 5.05, w: 11.3, h: 0.9, fontSize: 16, valign: "middle" });
text(s, "Code: github.com/mbengue0/nigerian-bank-sentiment   ·   References in the report", { x: 0.75, y: 6.7, w: 11.0, h: 0.3, fontSize: 12, color: C.accent4 });
s.addNotes("About 1 minute. To answer the research question: both models reach the same quality, about 0.91, and both still work on a bank they never saw. Logistic regression is more than a hundred times cheaper to train, so it is the practical choice here. And the labels, not the models, are the main limit. Limitations: noisy labels, one held-out bank, a small tuning budget and CPU-only timings.");

// ================================================================== 10. AI assistance
s = content("Conclusion", "AI assistance disclosure");
[["ChatGPT", "Proposal stage", ["Project scoping", "Proposal drafting and proposal slides"], C.accent4, 0.75],
 ["Claude (Anthropic)", "Implementation stage", ["Wrote and ran the data, training and evaluation code", "First-pass categories for the 150 hand-read errors", "Drafted the report and these slides"], C.text2, 6.85]]
  .forEach(([h, sub, items, col, x]) => {
    card(s, x, 1.5, 5.75, 3.4);
    text(s, h, { x: x + 0.3, y: 1.7, w: 5.15, h: 0.5, fontSize: 24, bold: true, color: col });
    text(s, sub, { x: x + 0.3, y: 2.2, w: 5.15, h: 0.4, fontSize: 16, italic: true, color: C.accent4 });
    text(s, items.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < items.length - 1, paraSpaceAfter: 8 } })),
      { x: x + 0.3, y: 2.8, w: 5.15, h: 2.0, fontSize: 17 });
  });
text(s, "My role: chose the scope, dataset, models and the unseen-bank extension, and reviewed the code and results.",
  { x: 0.75, y: 5.2, w: 11.85, h: 0.5, fontSize: 18, bold: true, color: C.text2 });
text(s, "All numbers come from code run on the real dataset; no data, results or annotations were invented.",
  { x: 0.75, y: 5.75, w: 11.85, h: 0.45, fontSize: 16 });
text(s, "Thank you. Questions?", { x: 0.75, y: 6.45, w: 11.0, h: 0.5, fontSize: 22, bold: true, color: C.accent2 });
s.addNotes("About 20 seconds. As the course requires, my AI use: ChatGPT helped at the proposal stage. Claude helped write and run the code, made the first pass of the error categories, and drafted the report and slides. I chose the scope, the data, the models and the extension, and reviewed the results. All numbers come from real runs. Thank you, I am happy to take questions.");

// ------------------------------------------------------------------ write
(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
