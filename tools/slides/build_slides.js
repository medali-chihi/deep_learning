// Support de soutenance du projet 7 (T1-T6) — pptxgenjs, deck structuré (thème, layouts, sections).
const path = require("path");
const pptxgen = require("pptxgenjs");
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const sharp = require("sharp");
const fa = require("react-icons/fa6");
const { applyTheme } = require(path.join(process.env.PPTX_SKILL, "scripts", "apply_theme.js"));

const REPO = process.env.REPO;
const OUT = process.argv[2];
const fig = (p) => path.join(REPO, p);

const THEME = {
  name: "Projet 7 - Blé et eau",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1B2620", lt1: "FFFFFF", dk2: "1F4D3A", lt2: "EEF3EE",
    accent1: "257DE0", accent2: "F47230", accent3: "00B894", accent4: "B7790B",
    accent5: "1F4D3A", accent6: "6B6B6B", hlink: "257DE0", folHlink: "6A4CE2",
  },
};
const HEX = { blue: "257DE0", orange: "F47230", aqua: "00B894", gray: "8C8C8C", grid: "E3E3E3", ink: "1B2620", mute: "5C5C5C" };

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9"; // 10 x 5.625 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Projet 7 — Détection du stress hydrique du blé";
pres.subject = "Soutenance finale (T1 à T6)";
const C = pres.SchemeColor;

// ---------- icônes ----------
async function icon(Comp, hex, size = 256) {
  const svg = ReactDOMServer.renderToStaticMarkup(React.createElement(Comp, { color: "#" + hex, size }));
  const buf = await sharp(Buffer.from(svg)).png().toBuffer();
  return "image/png;base64," + buf.toString("base64");
}

// ---------- layouts ----------
pres.defineSlideMaster({
  title: "TITRE_SOMBRE",
  background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 1.25, w: 8.8, h: 1.5, fontSize: 36, bold: true, align: "left",
      color: C.background1, valign: "bottom", fontFace: THEME.headFontFace }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.6, y: 2.9, w: 8.8, h: 1.0, fontSize: 18,
      color: C.background2, valign: "top" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENU",
  background: { color: C.background1 },
  margin: [0.5, 0.5, 0.6, 0.5],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.22, w: 9.0, h: 0.8, fontSize: 26, bold: true, align: "left",
      color: C.text2, valign: "middle", fontFace: THEME.headFontFace }, text: "" } },
    { text: { text: "Projet 7 · Stress hydrique du blé · Fusion Sentinel-2 + météo",
      options: { x: 0.5, y: 5.24, w: 6.5, h: 0.3, fontSize: 9, color: C.accent6, margin: 0 } } },
  ],
  slideNumber: { x: 9.0, y: 5.24, w: 0.5, h: 0.3, fontSize: 9, color: C.accent6, align: "right" },
});

// ---------- aides ----------
const T = (slide, text, o) => slide.addText(text, Object.assign({ isTextBox: true, margin: 0, fontSize: 14, color: C.text1, valign: "top" }, o));
const card = (slide, x, y, w, h, name) => slide.addShape(pres.shapes.ROUNDED_RECTANGLE,
  { x, y, w, h, rectRadius: 0.08, fill: { color: C.background2 }, line: { color: C.background2 }, objectName: name });
const circleIcon = (slide, data, x, y, d, name) => {
  slide.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: C.text2 }, line: { color: C.text2 }, objectName: name + " cercle" });
  slide.addImage({ data, x: x + d * 0.22, y: y + d * 0.22, w: d * 0.56, h: d * 0.56, altText: name, objectName: name });
};
const bullets = (items, size = 14, extra = {}) => items.map((t, i) => ({
  text: t, options: Object.assign({ bullet: { indent: 14 }, fontSize: size, paraSpaceAfter: 6, breakLine: i < items.length - 1 }, extra) }));
const chartBase = (title) => ({
  showTitle: true, title, titleFontSize: 13, titleColor: HEX.ink, titleFontFace: "+mn-lt",
  catAxisLabelColor: HEX.mute, valAxisLabelColor: HEX.mute, catAxisLabelFontSize: 11, valAxisLabelFontSize: 10,
  catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
  valGridLine: { color: HEX.grid, size: 0.5 }, catGridLine: { style: "none" },
  dataLabelFontSize: 10, dataLabelFontFace: "+mn-lt", dataLabelColor: HEX.ink,
  legendFontSize: 11, legendFontFace: "+mn-lt", legendColor: HEX.ink,
});

async function main() {
  const I = {};
  const iconSpec = { sat: fa.FaSatellite, rain: fa.FaCloudRain, check: fa.FaCircleCheck, warn: fa.FaTriangleExclamation,
    target: fa.FaBullseye, scale: fa.FaScaleBalanced, shield: fa.FaUserShield, bug: fa.FaCircleExclamation };
  for (const [k, comp] of Object.entries(iconSpec)) I[k] = await icon(comp, "FFFFFF");
  I.checkG = await icon(fa.FaCircleCheck, "1F4D3A");
  I.warnO = await icon(fa.FaTriangleExclamation, "B7790B");

  // 1. Titre
  pres.addSection({ title: "Introduction" });
  let s = pres.addSlide({ masterName: "TITRE_SOMBRE", sectionTitle: "Introduction" });
  s.addText("Détection du stress hydrique du blé par fusion d'images et de météo", { placeholder: "title" });
  s.addText("Sentinel-2 + NASA POWER : de la collecte des données au service surveillé", { placeholder: "body" });
  T(s, "Projet 7 · Module Deep Learning · ING5 Data Science · Université SESAME · 2026-2027\nBinôme : à compléter · Encadrante : Aroua Hedhili",
    { x: 0.6, y: 4.3, w: 8.8, h: 0.7, fontSize: 12, color: C.background2 });
  s.addNotes("Présentation du projet en une phrase : peut-on détecter le stress hydrique du blé dans le nord-ouest tunisien en combinant une image satellite et la météo des 30 jours précédents, et en faire un service utilisable et surveillé ? Le plan suit les six tâches : données, modèles, évaluation, mise en production. (Penser à compléter les noms du binôme.)");

  // 2. Problème
  s = pres.addSlide({ masterName: "CONTENU", sectionTitle: "Introduction" });
  s.addText("Le problème : repérer tôt le stress hydrique du blé", { placeholder: "title" });
  T(s, bullets([
    "Blé cultivé en sec à Béja et Jendouba : le rendement dépend de la pluie d'hiver et de printemps.",
    "Tâche : pour une parcelle et une date entre novembre et mai, stress hydrique (1) ou non (0) ?",
    "Objectif : prioriser les visites de terrain et anticiper une mauvaise récolte.",
  ], 15), { x: 0.5, y: 1.25, w: 4.5, h: 2.5 });
  card(s, 5.3, 1.2, 4.2, 1.2, "Carte image");
  circleIcon(s, I.sat, 5.45, 1.4, 0.75, "Icône satellite");
  T(s, [{ text: "Image Sentinel-2 L2A", options: { bold: true, breakLine: true } },
    { text: "patch de 640 m, 8 bandes + NDVI, masque des nuages : [9, 64, 64]" }], { x: 6.4, y: 1.33, w: 3.0, h: 1.0 });
  card(s, 5.3, 2.55, 4.2, 1.2, "Carte météo");
  circleIcon(s, I.rain, 5.45, 2.75, 0.75, "Icône pluie");
  T(s, [{ text: "Série météo et sol (NASA POWER)", options: { bold: true, breakLine: true } },
    { text: "30 jours avant la date, 9 variables : [30, 9]" }], { x: 6.4, y: 2.68, w: 3.0, h: 1.0 });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.5, y: 4.0, w: 9.0, h: 1.0, rectRadius: 0.08, fill: { color: C.text2 }, line: { color: C.text2 }, objectName: "Question" });
  T(s, "Question : la fusion image + météo fait-elle mieux que chaque source seule, et reste-t-elle utilisable quand une source manque ?",
    { x: 0.75, y: 4.1, w: 8.5, h: 0.8, fontSize: 17, italic: true, color: C.background1, valign: "middle" });
  s.addNotes("L'image dit l'état de la végétation à la date t (SWIR, red-edge), mais pas pourquoi, et elle manque sous les nuages. La météo dit la cause (pluie, chaleur, humidité du sol) mais à une maille de 50 km. D'où la question : la fusion apporte-t-elle quelque chose, et le système tient-il quand une modalité manque ?");

  // 3. Difficultés
  s = pres.addSlide({ masterName: "CONTENU", sectionTitle: "Introduction" });
  s.addText("Quatre difficultés imposées par les données", { placeholder: "title" });
  const stats = [
    ["0", "mesure de stress sur le terrain : le label est construit par une règle (NDMI + pluie)"],
    ["720", "échantillons sur 12 parcelles et 6 saisons, dont 140 en stress"],
    ["31 %", "d'images inutilisables à cause des nuages : la météo doit pouvoir suffire"],
    ["12 à 40 %", "de stress selon la saison : chaque année diffère de l'entraînement"],
  ];
  stats.forEach(([n, l], i) => {
    const x = 0.5 + (i % 2) * 4.6, y = 1.2 + Math.floor(i / 2) * 1.95;
    card(s, x, y, 4.4, 1.75, "Chiffre " + (i + 1));
    T(s, n, { x: x + 0.25, y: y + 0.15, w: 3.9, h: 0.75, fontSize: 40, bold: true, color: C.text2, fontFace: THEME.headFontFace, valign: "middle" });
    T(s, l, { x: x + 0.25, y: y + 0.95, w: 3.9, h: 0.7, fontSize: 14 });
  });
  s.addNotes("Ces quatre contraintes guident tout le projet. Pas de vérité terrain : nos scores mesurent la capacité à reproduire une règle agronomique. Peu de données : les intervalles de confiance sont larges. Les nuages : le système doit marcher avec la météo seule. Le décalage entre saisons : c'est lui qui expliquera le résultat surprenant de T4.");

  // 4. Données
  pres.addSection({ title: "Données et pipeline" });
  s = pres.addSlide({ masterName: "CONTENU", sectionTitle: "Données et pipeline" });
  s.addText("Données : trois sources libres, 12 parcelles, 6 saisons", { placeholder: "title" });
  s.addImage({ path: fig("reports/final/figures/donnees.png"), x: 0.5, y: 1.1, w: 9.0, h: 3.42, altText: "Carte des 12 sites et nombre d'échantillons par saison", objectName: "Figure données" });
  T(s, "Sentinel-2 L2A (Copernicus, catalogue STAC Earth Search) · NASA POWER (météo et humidité du sol) · ESA WorldCover (choix des parcelles cultivées)",
    { x: 0.5, y: 4.62, w: 9.0, h: 0.5, fontSize: 12, color: C.accent6 });
  s.addNotes("T1 a retenu trois sources libres et sans compte. WorldCover garantit que les sites sont des cultures : 3 des 5 points choisis à la main n'en étaient pas et ont été remplacés automatiquement. Sur 1 042 patchs Sentinel-2, 322 ont été rejetés pour nuages ou absence de données. Le découpage est fait par saison.");

  // 5. Label et anti-fuite
  s = pres.addSlide({ masterName: "CONTENU", sectionTitle: "Données et pipeline" });
  s.addText("Un label construit et un découpage sans fuite", { placeholder: "title" });
  card(s, 0.5, 1.2, 4.4, 1.35, "Règle du label");
  T(s, [{ text: "Stress = 1 si", options: { bold: true, breakLine: true } },
    { text: "NDMI du patch < 40ᵉ percentile du mois", options: { breakLine: true } },
    { text: "et pluie sur 30 jours < 50 mm" }], { x: 0.7, y: 1.32, w: 4.0, h: 1.15, fontSize: 15 });
  T(s, "Contre la fuite de données", { x: 0.5, y: 2.75, w: 4.4, h: 0.35, fontSize: 15, bold: true, color: C.text2 });
  T(s, bullets([
    "nir08 et swir16, qui calculent le NDMI, sont retirées de l'entrée",
    "météo prise avant l'image : jours t − 30 à t − 1",
    "découpage par saison : train 2019-2023, validation 2023-24, test 2024-25",
  ]), { x: 0.5, y: 3.15, w: 4.4, h: 1.95 });
  s.addImage({ path: fig("reports/final/figures/exemples.png"), x: 5.15, y: 1.2, w: 4.35, h: 2.26, altText: "Échantillon sain et échantillon en stress", objectName: "Figure exemples" });
  T(s, "Un échantillon sain (121 mm de pluie) et un en stress (31 mm, NDMI sous le seuil du mois), saison de test.",
    { x: 5.15, y: 3.56, w: 4.35, h: 0.55, fontSize: 11, color: C.accent6 });
  s.addNotes("Le seuil NDMI est mensuel car le NDMI suit le cycle du blé. La condition de pluie évite d'appeler stress une parcelle peu couverte mais bien arrosée. Point important pour la suite : la pluie est dans le label, donc la météo a un avantage mécanique. Trois garde-fous contre la fuite : bandes du NDMI retirées, météo avant l'image, et découpage par saison plutôt qu'aléatoire.");

  // 6. Architecture
  s = pres.addSlide({ masterName: "CONTENU", sectionTitle: "Données et pipeline" });
  s.addText("Architecture DataOps / MLOps du système complet", { placeholder: "title" });
  s.addImage({ path: fig("docs/architecture.png"), x: 1.55, y: 1.08, w: 6.9, h: 4.11, altText: "Schéma de l'architecture DataOps et MLOps", objectName: "Schéma architecture" });
  s.addNotes("De gauche à droite : collecte, prétraitement et alignement versionnés par DVC (T2, T3) ; entraînement et expériences tracés dans MLflow (T4, T5) ; export ONNX, registre MLflow avec alias champion, API FastAPI, interface, monitoring Prometheus et Grafana (T6). La CI GitHub Actions rejoue un pipeline réduit à chaque push. Le même module de prétraitement sert à l'entraînement et à l'inférence, et un test le vérifie.");

  // 7. Modèles
  pres.addSection({ title: "Modèles et évaluation" });
  s = pres.addSlide({ masterName: "CONTENU", sectionTitle: "Modèles et évaluation" });
  s.addText("Cinq modèles, trois manières de fusionner", { placeholder: "title" });
  const box = (x, y, w, h, text, dark, name) => {
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.06, fill: { color: dark ? C.text2 : C.background2 },
      line: { color: C.text2, width: 1 }, objectName: name });
    T(s, text, { x, y, w, h, fontSize: 14, align: "center", valign: "middle", color: dark ? C.background1 : C.text1, bold: dark });
  };
  const arrow = (x1, y1, x2, y2, name) => s.addShape(pres.shapes.LINE, { x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x2 - x1), h: Math.abs(y2 - y1),
    flipV: y2 < y1, line: { color: C.accent6, width: 1.5, endArrowType: "triangle" }, objectName: name });
  box(0.5, 1.25, 1.9, 0.6, "Image [9, 64, 64]", false, "Entrée image");
  box(0.5, 2.15, 1.9, 0.6, "Météo [30, 9]", false, "Entrée météo");
  box(2.85, 1.25, 1.7, 0.6, "Encodeur CNN", false, "Encodeur CNN");
  box(2.85, 2.15, 1.7, 0.6, "Encodeur GRU", false, "Encodeur GRU");
  box(5.0, 1.25, 1.7, 1.5, "Fusion", true, "Bloc fusion");
  box(7.15, 1.7, 1.0, 0.6, "Tête", false, "Tête");
  box(8.5, 1.7, 1.0, 0.6, "P(stress)", false, "Sortie");
  arrow(2.4, 1.55, 2.85, 1.55, "Flèche 1"); arrow(2.4, 2.45, 2.85, 2.45, "Flèche 2");
  arrow(4.55, 1.55, 5.0, 1.55, "Flèche 3"); arrow(4.55, 2.45, 5.0, 2.45, "Flèche 4");
  arrow(6.7, 2.0, 7.15, 2.0, "Flèche 5"); arrow(8.15, 2.0, 8.5, 2.0, "Flèche 6");
  T(s, "Modalité absente : un jeton appris la remplace ; le modality dropout l'y prépare pendant l'entraînement.",
    { x: 0.5, y: 2.95, w: 9.0, h: 0.35, fontSize: 13, italic: true, color: C.accent6 });
  [["Fusion tardive", "moyenne des probabilités de deux modèles unimodaux"],
   ["Concaténation", "vecteurs des deux encodeurs joints, puis couche dense"],
   ["GMU", "une porte z apprend, pour chaque exemple, le poids de l'image et de la météo"]].forEach(([h, d], i) => {
    const x = 0.5 + i * 3.07;
    card(s, x, 3.45, 2.86, 1.6, "Carte " + h);
    T(s, [{ text: h, options: { bold: true, color: C.text2, fontSize: 15, breakLine: true } }, { text: d }], { x: x + 0.18, y: 3.57, w: 2.5, h: 1.4 });
  });
  s.addNotes("Une architecture commune : CNN pour l'image, GRU pour la série météo, et cinq variantes, de 21 000 à 141 000 paramètres : image seule, météo seule, et trois fusions. La GMU (Arevalo et al., 2017) avait été retenue en T3 parce que sa porte est interprétable. Pour la modalité absente, on remplace l'encodage par un jeton appris, et on supprime aléatoirement une modalité pendant l'entraînement.");

  // 8. T4
  s = pres.addSlide({ masterName: "CONTENU", sectionTitle: "Modèles et évaluation" });
  s.addText("T4 : sur la saison de test, la météo seule gagne", { placeholder: "title" });
  const cats = ["Image seule", "Météo seule", "Fusion tardive", "Concaténation", "GMU"];
  s.addChart(pres.charts.BAR, [
    { name: "Validation 2023-24", labels: cats, values: [0.684, 0.666, 0.847, 0.900, 0.889] },
    { name: "Test 2024-25", labels: cats, values: [0.365, 0.736, 0.533, 0.632, 0.663] },
  ], Object.assign(chartBase("AUC-PR, moyenne de 3 graines"), {
    x: 0.5, y: 1.15, w: 5.9, h: 3.95, barDir: "col", barGapWidthPct: 60, chartColors: [HEX.blue, HEX.orange],
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", valAxisMinVal: 0, valAxisMaxVal: 1,
    valAxisLabelFormatCode: "0.0", showLegend: true, legendPos: "b", objectName: "Graphique T4",
  }));
  T(s, "Pourquoi ce renversement ?", { x: 6.7, y: 1.25, w: 2.8, h: 0.4, fontSize: 15, bold: true, color: C.text2 });
  T(s, bullets([
    "une seule saison de validation, une seule de test",
    "16 cas de stress au test : intervalles très larges",
    "le seuil choisi sur la validation ne transfère pas",
    "la pluie fait partie du label",
  ]), { x: 6.7, y: 1.7, w: 2.8, h: 2.4 });
  card(s, 6.7, 4.2, 2.8, 0.85, "Conclusion T4");
  T(s, "Conclusion fragile : protocole revu en T5", { x: 6.85, y: 4.25, w: 2.5, h: 0.75, fontSize: 14, bold: true, color: C.text2, valign: "middle" });
  s.addNotes("En T4, la fusion domine en validation (0,90 pour la concaténation) mais la météo seule gagne au test (0,74). Plutôt que de conclure, on a cherché pourquoi : une saison de validation, une saison de test très différente (deux fois moins de stress), 16 cas positifs seulement, et un label qui contient la pluie. Ce résultat a motivé le protocole de T5.");

  // 9. T5 CV
  s = pres.addSlide({ masterName: "CONTENU", sectionTitle: "Modèles et évaluation" });
  s.addText("T5 : en validation croisée, la fusion est meilleure", { placeholder: "title" });
  s.addChart(pres.charts.BAR, [
    { name: "AUC-PR (validation croisée)", labels: cats, values: [0.499, 0.563, 0.744, 0.781, 0.767] },
  ], Object.assign(chartBase("AUC-PR en validation croisée par saison (5 plis × 3 graines)"), {
    x: 0.5, y: 1.15, w: 5.9, h: 3.95, barDir: "col", barGapWidthPct: 70, chartColors: [HEX.blue],
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", valAxisMinVal: 0, valAxisMaxVal: 1,
    valAxisLabelFormatCode: "0.0", showLegend: false, objectName: "Graphique validation croisée",
  }));
  card(s, 6.7, 1.2, 2.8, 1.85, "Chiffre fusion contre météo");
  T(s, "+0,19", { x: 6.9, y: 1.3, w: 2.4, h: 0.7, fontSize: 38, bold: true, color: C.text2, fontFace: THEME.headFontFace });
  T(s, "d'AUC-PR pour la fusion face à la météo seule (Wilcoxon, p\u00a0<\u00a00,001)", { x: 6.9, y: 2.0, w: 2.45, h: 1.0 });
  card(s, 6.7, 3.2, 2.8, 1.85, "Chiffre fusions entre elles");
  T(s, "p = 0,52", { x: 6.9, y: 3.3, w: 2.4, h: 0.7, fontSize: 38, bold: true, color: C.text2, fontFace: THEME.headFontFace });
  T(s, "les trois fusions ne se distinguent pas entre elles", { x: 6.9, y: 4.0, w: 2.45, h: 1.0 });
  s.addNotes("T5 corrige le protocole : chaque saison de développement sert à tour de rôle de validation, avec 3 graines, soit 15 scores par modèle, et des hyperparamètres optimisés par Optuna avec le même budget pour tous. La fusion bat nettement chaque source seule (+0,19 d'AUC-PR pour la GMU face à la météo, p < 0,001 au test de Wilcoxon sur 15 paires). Entre fusions, aucune différence significative (p = 0,52 et 0,93).");

  // 10. Ablations et robustesse
  s = pres.addSlide({ masterName: "CONTENU", sectionTitle: "Modèles et évaluation" });
  s.addText("Ablations et robustesse : les deux sources comptent", { placeholder: "title" });
  const miss = ["0 %", "25 %", "50 %", "100 %"];
  s.addChart(pres.charts.LINE, [
    { name: "Fusion tardive", labels: miss, values: [0.796, 0.516, 0.389, 0.319] },
    { name: "Concaténation", labels: miss, values: [0.789, 0.649, 0.533, 0.252] },
    { name: "GMU", labels: miss, values: [0.742, 0.604, 0.536, 0.469] },
    { name: "Météo seule", labels: miss, values: [0.548, 0.548, 0.548, 0.548] },
  ], Object.assign(chartBase("AUC-PR au test selon la part d'images absentes"), {
    x: 0.5, y: 1.15, w: 5.9, h: 3.95, chartColors: [HEX.blue, HEX.orange, HEX.aqua, HEX.gray], lineSize: 2, lineDataSymbolSize: 8,
    lineDataSymbol: "circle", valAxisMinVal: 0, valAxisMaxVal: 1, valAxisLabelFormatCode: "0.0", showLegend: true, legendPos: "b",
    objectName: "Graphique robustesse",
  }));
  T(s, "Ablations (AUC-PR test)", { x: 6.7, y: 1.25, w: 2.8, h: 0.4, fontSize: 15, bold: true, color: C.text2 });
  T(s, bullets([
    "sans météo : −0,29",
    "sans image : −0,09",
    "encodeurs entraînés de zéro : −0,11",
    "porte, pertes auxiliaires : ≈ 0",
  ]), { x: 6.7, y: 1.7, w: 2.8, h: 1.8 });
  card(s, 6.7, 3.6, 2.8, 1.45, "Chiffre robustesse");
  T(s, "Sans aucune image, la GMU garde 0,47, la concaténation 0,25.", { x: 6.85, y: 3.7, w: 2.5, h: 1.25, fontSize: 14, bold: true, color: C.text2, valign: "middle" });
  s.addNotes("Retirer la météo coûte 0,29 d'AUC-PR, retirer l'image 0,09 : les deux sources servent. Le pré-entraînement des encodeurs est important ; la porte et les pertes auxiliaires n'apportent rien de mesurable. En robustesse, quand les images disparaissent, la GMU se dégrade le moins : sans image, elle garde 0,47 contre 0,25 pour la concaténation. C'est pourquoi le service bascule sur un modèle météo seule quand l'image manque.");

  // 11. XAI
  s = pres.addSlide({ masterName: "CONTENU", sectionTitle: "Modèles et évaluation" });
  s.addText("Explicabilité : la météo pèse 60 % de la décision", { placeholder: "title" });
  [["≈ 60 %", "de la décision vient de la météo (Shapley) : pluie et humidité du sol"],
   ["≈ 40 %", "vient de l'image, surtout la bande SWIR swir22"],
   ["0,74 → 0,55", "AUC-PR de la GMU si l'on retire les interactions image × météo (EMAP)"]].forEach(([n, l], i) => {
    const x = 0.5 + i * 3.07;
    card(s, x, 1.2, 2.86, 1.85, "Chiffre XAI " + (i + 1));
    T(s, n, { x: x + 0.18, y: 1.3, w: 2.5, h: 0.65, fontSize: 30, bold: true, color: C.text2, fontFace: THEME.headFontFace });
    T(s, l, { x: x + 0.18, y: 1.98, w: 2.5, h: 1.0 });
  });
  s.addImage({ path: fig("reports/t5/xai/shapley.png"), x: 1.55, y: 3.25, w: 6.9, h: 1.91, altText: "Valeurs de Shapley des deux modalités par modèle", objectName: "Figure Shapley" });
  s.addNotes("Valeurs de Shapley exactes au niveau des modalités : environ 60 % pour la météo, cohérent avec un label qui contient la pluie. Côté image, c'est la bande SWIR swir22 qui compte le plus. La projection additive EMAP montre que la GMU est la seule fusion qui exploite de vraies interactions entre image et météo : sans elles, son AUC-PR chute de 0,74 à 0,55. Les sanity checks montrent qu'IG météo et Grad-CAM sont fiables ; IG image l'est moins, ce que nous signalons.");

  // 12. Modèle final
  s = pres.addSlide({ masterName: "CONTENU", sectionTitle: "Modèles et évaluation" });
  s.addText("Modèle final : la concaténation, recalibrée", { placeholder: "title" });
  T(s, "Critères fixés avant de regarder le test", { x: 0.5, y: 1.2, w: 4.4, h: 0.4, fontSize: 15, bold: true, color: C.text2 });
  T(s, bullets(["CPU : p95 ≤ 50 ms et taille ≤ 5 Mo", "puis AUC-PR en validation croisée", "à égalité : score de robustesse"]),
    { x: 0.5, y: 1.65, w: 4.4, h: 1.2 });
  card(s, 0.5, 2.95, 4.4, 0.75, "Modèle retenu");
  T(s, "Concaténation : CV 0,781 · 4 ms · 0,5 Mo", { x: 0.7, y: 2.98, w: 4.0, h: 0.7, fontSize: 15, bold: true, color: C.text2, valign: "middle" });
  T(s, "Le seuil de T5 (0,954) donnait un rappel nul au test. En T6 : mise à l'échelle de température, puis seuil visant un rappel ≥ 0,8 sur la validation, par mode.",
    { x: 0.5, y: 3.85, w: 4.4, h: 1.25, fontSize: 14 });
  const th = { bold: true, color: C.background1, fill: { color: C.text2 }, fontSize: 14, align: "center" };
  const td = (t, b) => ({ text: t, options: { fontSize: 14, align: "center", bold: !!b } });
  s.addTable([
    [{ text: "Mode", options: Object.assign({}, th, { align: "left" }) }, { text: "Seuil", options: th }, { text: "Rappel", options: th }, { text: "Précision", options: th }],
    [{ text: "fusion", options: { fontSize: 14, bold: true } }, td("0,33"), td("0,75", true), td("0,86", true)],
    [{ text: "image seule", options: { fontSize: 14 } }, td("0,68"), td("0,88"), td("0,42")],
    [{ text: "météo seule", options: { fontSize: 14 } }, td("0,72"), td("0,31"), td("1,00")],
  ], { x: 5.2, y: 1.25, w: 4.3, colW: [1.45, 0.9, 0.95, 1.0], rowH: 0.45, border: { type: "solid", pt: 0.5, color: "D0D7D2" },
    fill: { color: "FFFFFF" }, color: HEX.ink, valign: "middle", objectName: "Tableau des seuils" });
  T(s, "Saison de test 2024-25, après recalibration. Le mode utilisé est toujours renvoyé par l'API.",
    { x: 5.2, y: 3.2, w: 4.3, h: 0.6, fontSize: 11, color: C.accent6 });
  s.addNotes("Critères déclarés avant les résultats. Tous les modèles sont éligibles. La concaténation et la GMU sont à égalité en validation croisée ; la concaténation est plus robuste sur la validation : c'est le modèle final. Le problème hérité de T5 : un seuil de 0,954 choisi sur la validation ne trouvait aucun stress au test. En T6, on calibre par température et on choisit le seuil pour un rappel d'au moins 0,8 sur la validation, séparément pour chaque mode. En mode fusion, au test : rappel 0,75, précision 0,86.");

  // 13. API
  pres.addSection({ title: "Mise en production" });
  s = pres.addSlide({ masterName: "CONTENU", sectionTitle: "Mise en production" });
  s.addText("L'API : une prédiction même sans image", { placeholder: "title" });
  const eps = [["POST /predict", "prédiction, confiance, mode, modalités utilisées, version"], ["POST /explain", "Shapley image / météo, importance des variables, occlusion"],
    ["POST /feedback", "label réel reçu plus tard"], ["GET /health · /model-info · /metrics", "état, version, commit, métriques Prometheus"]];
  eps.forEach(([e, d], i) => {
    T(s, [{ text: e, options: { bold: true, color: C.text2, fontFace: "Courier New", fontSize: 13, breakLine: true } }, { text: d, options: { fontSize: 14 } }],
      { x: 0.5, y: 1.2 + i * 0.66, w: 4.9, h: 0.62 });
  });
  [["2,8 ms", "inférence ONNX (p50)"], ["29 req/s", "débit de l'API"], ["0", "erreur sous charge"]].forEach(([n, l], i) => {
    const x = 0.5 + i * 1.67;
    card(s, x, 3.95, 1.55, 1.1, "Perf " + (i + 1));
    T(s, n, { x: x + 0.1, y: 4.0, w: 1.35, h: 0.5, fontSize: 22, bold: true, color: C.text2, align: "center", fontFace: THEME.headFontFace });
    T(s, l, { x: x + 0.1, y: 4.5, w: 1.35, h: 0.5, fontSize: 11, align: "center", color: C.accent6 });
  });
  s.addImage({ path: fig("reports/final/figures/interface.png"), x: 5.75, y: 1.12, w: 3.75, h: 3.95, altText: "Interface Streamlit de démonstration", objectName: "Capture interface" });
  s.addNotes("FastAPI avec validation Pydantic. Le modèle est chargé depuis le registre MLflow (alias champion), jamais depuis un fichier copié. Si l'image manque ou est trop nuageuse, l'API passe au modèle météo seule et le dit dans la réponse, avec un avertissement chiffré. Inférence ONNX en 2,8 ms ; l'API sert environ 29 requêtes par seconde sans erreur. L'interface Streamlit appelle l'API.");

  // 14. Docker + CI + Grafana
  s = pres.addSlide({ masterName: "CONTENU", sectionTitle: "Mise en production" });
  s.addText("docker compose up : sept services, testés en CI", { placeholder: "title" });
  const svc = [["mlflow", ":5000"], ["register", "1er démarrage"], ["api", ":8000"], ["ui", ":8501"], ["monitor", ":8001"], ["prometheus", ":9090"], ["grafana", ":3000"]];
  svc.forEach(([n, p], i) => {
    const x = 0.5 + (i % 2) * 2.75, y = 1.2 + Math.floor(i / 2) * 0.55;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w: 2.6, h: 0.45, rectRadius: 0.06, fill: { color: C.background2 }, line: { color: C.background2 }, objectName: "Service " + n });
    T(s, [{ text: n + "  ", options: { bold: true, color: C.text2 } }, { text: p, options: { color: C.accent6 } }], { x: x + 0.15, y, w: 2.4, h: 0.45, valign: "middle" });
  });
  T(s, "CI/CD (GitHub Actions)", { x: 0.5, y: 3.5, w: 5.4, h: 0.35, fontSize: 15, bold: true, color: C.text2 });
  T(s, "lint et tests → pipeline DVC réduit → construction des images → test des images (/health, /predict) → publication GHCR et release sur tag",
    { x: 0.5, y: 3.9, w: 5.4, h: 0.8 });
  T(s, "Images non root, multi-étapes ; pile entière vérifiée en local.", { x: 0.5, y: 4.7, w: 5.4, h: 0.4, fontSize: 12, color: C.accent6 });
  s.addImage({ path: fig("reports/final/figures/grafana.png"), x: 6.25, y: 1.1, w: 3.25, h: 3.95, altText: "Tableau de bord Grafana après le scénario de dérive", objectName: "Capture Grafana" });
  s.addNotes("Une commande lance les sept services : registre MLflow, enregistrement du paquet au premier démarrage, API, interface, service de monitoring, Prometheus et Grafana. La CI rejoue un pipeline réduit de la collecte au scénario de dérive, construit et teste les images, puis publie sur GitHub Container Registry. À droite, le tableau Grafana réel, après le scénario rejoué contre la pile Docker.");

  // 15. Monitoring
  s = pres.addSlide({ masterName: "CONTENU", sectionTitle: "Mise en production" });
  s.addText("Monitoring : une dérive détectée en une période", { placeholder: "title" });
  s.addImage({ path: fig("reports/t6/scenario/derive.png"), x: 0.5, y: 1.1, w: 6.1, h: 2.83, altText: "Statistiques de dérive par période du scénario", objectName: "Figure dérive" });
  T(s, "Images assombries de 8 % par période à partir de P04 ; tirets : seuils ; zones rouges : alertes.", { x: 0.5, y: 3.98, w: 6.1, h: 0.3, fontSize: 11, color: C.accent6 });
  card(s, 0.5, 4.35, 6.1, 0.75, "Message dérive");
  T(s, "Une dérive des entrées n'implique pas une baisse de performance : on surveille les deux.",
    { x: 0.7, y: 4.38, w: 5.7, h: 0.7, fontSize: 14, bold: true, color: C.text2, valign: "middle" });
  T(s, bullets([
    "P04 : début de l'assombrissement",
    "P05 : alerte image (luminosité, puis MMD²)",
    "AUC-PR réelle 0,73 à 1,00 : pas de baisse",
    "PSI actif dès P01 : la saison a moins de stress, ce n'est pas une panne",
  ]), { x: 6.85, y: 1.2, w: 2.65, h: 3.9 });
  s.addNotes("Seuils fixés au quantile 99 % sur 300 périodes de la saison de validation, alerte après deux périodes consécutives. L'assombrissement commence en P04 ; l'alerte image tombe en P05. Pendant toute la dérive, la performance réelle mesurée avec les labels différés ne baisse pas : le NDVI est un rapport de bandes et la météo porte 60 % de la décision. Le PSI des prédictions s'allume dès P01 : il détecte le changement de prévalence entre saisons, pas une panne ; nous le gardons comme indicateur, pas comme déclencheur.");

  // 16. Réentraînement
  s = pres.addSlide({ masterName: "CONTENU", sectionTitle: "Mise en production" });
  s.addText("Réentraînement : le challenger n'est pas promu", { placeholder: "title" });
  const steps = ["Alerte image", "Données d'entraînement assombries (facteur 0,4 à 1)", "Ajustement fin du champion, 15 époques, tracé dans MLflow",
    "Promu seulement si +0,02 sur la validation assombrie, sans perte de plus de 0,02 ailleurs"];
  steps.forEach((t, i) => {
    const y = 1.25 + i * 0.95;
    s.addShape(pres.shapes.OVAL, { x: 0.5, y, w: 0.5, h: 0.5, fill: { color: C.text2 }, line: { color: C.text2 }, objectName: "Étape " + (i + 1) });
    T(s, String(i + 1), { x: 0.5, y, w: 0.5, h: 0.5, fontSize: 16, bold: true, color: C.background1, align: "center", valign: "middle" });
    T(s, t, { x: 1.2, y: y - 0.02, w: 3.9, h: 0.85 });
  });
  s.addChart(pres.charts.BAR, [
    { name: "Champion (v6)", labels: ["Validation", "Validation assombrie"], values: [0.906, 0.899] },
    { name: "Challenger (v7)", labels: ["Validation", "Validation assombrie"], values: [0.880, 0.872] },
  ], Object.assign(chartBase("AUC-PR, champion contre challenger"), {
    x: 5.3, y: 1.15, w: 4.2, h: 3.1, barDir: "col", barGapWidthPct: 60, chartColors: [HEX.blue, HEX.orange],
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000", valAxisMinVal: 0.5, valAxisMaxVal: 1, valAxisMajorUnit: 0.1,
    valAxisLabelFormatCode: "0.0", showLegend: true, legendPos: "b", objectName: "Graphique champion challenger",
  }));
  T(s, "−0,028 : pas de promotion. Le champion n'était pas dégradé ; retour arrière possible par l'alias precedent.",
    { x: 5.3, y: 4.35, w: 4.2, h: 0.75, fontSize: 14, bold: true, color: C.text2 });
  s.addNotes("L'alerte image déclenche une étape DVC de réentraînement : on assombrit les images d'entraînement comme en production, on ajuste le champion, et on compare sur deux références de validation avec des critères déclarés à l'avance. Le challenger perd 0,028 : il n'est pas promu. C'est la bonne décision : le champion n'était pas dégradé. La boucle a servi de garde-fou. La promotion elle-même, avec rechargement à chaud par l'API, est testée.");

  // 17. IA responsable
  pres.addSection({ title: "Conclusion" });
  s = pres.addSlide({ masterName: "CONTENU", sectionTitle: "Conclusion" });
  s.addText("IA responsable : usages, biais, données personnelles", { placeholder: "title" });
  [[I.target, "Usage prévu", "signaler un risque à un agronome pour prioriser ses visites ; jamais décider seul, ni contrôler un agriculteur"],
   [I.scale, "Biais", "label construit avec la pluie ; jours clairs seulement ; 2 régions ; météo à 50 km"],
   [I.warn, "Erreurs", "un stress manqué coûte le plus : seuil réglé pour le rappel ; le mode dégradé est toujours signalé"],
   [I.shield, "Données personnelles", "journal sans image, coordonnées ni IP, purgé à 90 jours ; loi 2004-63 : déclaration à l'INPDP si l'on reçoit des identifiants de parcelle"],
  ].forEach(([ic, h, d], i) => {
    const x = 0.5 + (i % 2) * 4.6, y = 1.2 + Math.floor(i / 2) * 1.95;
    card(s, x, y, 4.4, 1.8, "Carte " + h);
    circleIcon(s, ic, x + 0.2, y + 0.2, 0.6, "Icône " + h);
    T(s, [{ text: h, options: { bold: true, color: C.text2, fontSize: 15, breakLine: true } }, { text: d }], { x: x + 1.0, y: y + 0.18, w: 3.25, h: 1.5 });
  });
  s.addNotes("L'outil signale un risque, il ne décide pas : le label est une règle, pas une mesure de terrain. Biais principaux : la pluie dans le label, des images de jours clairs seulement, deux gouvernorats, une météo grossière. Le faux négatif coûte le plus, d'où le seuil réglé pour le rappel. Côté données personnelles, le risque est la ré-identification d'une parcelle : le journal est minimisé (ni image, ni coordonnées, ni IP), conservé 90 jours. Un vrai déploiement avec des identifiants de parcelle devrait être déclaré à l'INPDP selon la loi 2004-63.");

  // 18. Bilan
  s = pres.addSlide({ masterName: "CONTENU", sectionTitle: "Conclusion" });
  s.addText("Bilan : ce qui tient, ce qui reste fragile", { placeholder: "title" });
  const col = (x, title, img, items, name) => {
    T(s, title, { x, y: 1.2, w: 4.4, h: 0.4, fontSize: 16, bold: true, color: C.text2 });
    items.forEach((t, i) => {
      const y = 1.72 + i * 0.78;
      s.addImage({ data: img, x, y: y + 0.04, w: 0.3, h: 0.3, altText: name, objectName: name + " " + (i + 1) });
      T(s, t, { x: x + 0.45, y, w: 3.95, h: 0.72 });
    });
  };
  col(0.5, "Acquis", I.checkG, ["un jeu de données multimodal reproductible (DVC, CI)", "la fusion bat chaque source seule (+0,19, p\u00a0<\u00a00,001)",
    "un service qui gère la source manquante, explique et surveille sa dérive"], "Acquis");
  col(5.1, "Limites", I.warnO, ["le label n'est pas une vérité terrain", "16 stress au test : intervalles de confiance larges",
    "seuils calibrés sur une seule saison ; dérive simulée"], "Limite");
  card(s, 0.5, 4.2, 9.0, 0.85, "Perspectives");
  T(s, [{ text: "Perspectives : ", options: { bold: true, color: C.text2 } },
    { text: "label validé sur le terrain · météo ERA5-Land à 9 km · encodeurs pré-entraînés sur de grands corpus Sentinel-2" }],
    { x: 0.7, y: 4.25, w: 8.6, h: 0.75, valign: "middle" });
  s.addNotes("Ce qui tient : la chaîne complète est reproductible, la conclusion scientifique est solide grâce à la validation croisée par saison, et le service gère les cas réels (nuages, dérive). Ce qui reste fragile : toutes les performances mesurent la reproduction d'une règle, sur peu de cas positifs, avec des seuils calibrés sur une seule saison. Les perspectives visent d'abord le label.");

  // 19. Démo
  s = pres.addSlide({ masterName: "TITRE_SOMBRE", sectionTitle: "Conclusion" });
  s.addText("Démonstration, puis questions", { placeholder: "title" });
  s.addText("docker compose up -d --build", { placeholder: "body" });
  T(s, "Interface localhost:8501 · API localhost:8000/docs · Grafana localhost:3000 · MLflow localhost:5000\nDépôt github.com/medali-chihi/deep_learning, tag v1.0",
    { x: 0.6, y: 4.0, w: 8.8, h: 0.8, fontSize: 13, color: C.background2 });
  s.addNotes("Démonstration : (1) prédiction avec image et météo dans l'interface ; (2) même parcelle sans image : bascule en météo seule, signalée ; (3) explication ; (4) scénario de dérive lancé contre la pile et alerte dans Grafana ; (5) registre MLflow avec les alias champion, challenger et precedent. Vidéo de secours déposée avant la soutenance.");

  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("écrit :", OUT);
}
main().catch((e) => { console.error(e); process.exit(1); });
