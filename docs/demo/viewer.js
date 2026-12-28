"use strict";

const english = new URLSearchParams(location.search).get("lang") === "en";
const $ = (id) => document.getElementById(id);
const text = english ? {
  back: "← RoboCup Vision project",
  title: "M0 detections",
  intro: "Explore 30 held-out TORSO-21 images and compare M0 predictions with the reference labels.",
  random: "Random image",
  "prediction-label": "M0 predictions",
  "reference-label": "Reference labels",
  model: "M0 model card",
  provenance: "Predictions computed with the trained M0 weights at confidence 0.25. Images and labels by Hamburg Bit-Bots.",
  loading: "Loading…",
  failed: "The image could not be loaded. Try another one.",
  initialError: "Unable to load the test images. Reload the page to try again.",
  count: (n) => `${n} M0 detection${n === 1 ? "" : "s"}`,
  names: ["Ball", "Robot", "Goalpost", "L intersection", "T intersection", "X intersection"],
} : {
  loading: "Chargement…",
  failed: "L’image n’a pas pu être chargée. Essaie une autre image.",
  initialError: "Impossible de charger les images de test. Essaie de recharger la page.",
  count: (n) => `${n} détection${n === 1 ? "" : "s"} de M0`,
  names: ["Balle", "Robot", "Poteau", "Intersection L", "Intersection T", "Intersection X"],
};

if (english) {
  document.documentElement.lang = "en";
  for (const id of ["back", "title", "intro", "random", "prediction-label", "reference-label", "provenance", "model"]) {
    $(id).textContent = text[id];
  }
  $("back").href = "https://github.com/iselinecastel-source/robocup-vision";
  $("language").href = "?lang=fr";
  $("language").textContent = "Français";
  $("language").lang = "fr";
}

const colors = ["#ffd65e", "#81dcff", "#ff8fc8", "#c5a5ff", "#8feaac", "#ffad75"];
text.names.forEach((name, index) => {
  const item = document.createElement("span");
  item.textContent = name;
  item.style.setProperty("--swatch", colors[index]);
  $("legend").append(item);
});

const canvas = $("scene");
const ctx = canvas.getContext("2d");
let frames = [];
let previousIndex = -1;
let current = null;
let photo = null;

function drawBox(box, reference, width, height, offsetX, offsetY) {
  const [classId, left, top, right, bottom, confidence] = box;
  const x = offsetX + left * width;
  const y = offsetY + top * height;
  const color = colors[classId];
  ctx.strokeStyle = color;
  ctx.lineWidth = 2.5;
  ctx.setLineDash(reference ? [7, 5] : []);
  ctx.strokeRect(x, y, (right - left) * width, (bottom - top) * height);
  if (reference) return;
  const label = `${text.names[classId]} ${Math.round(confidence * 100)}%`;
  const labelWidth = ctx.measureText(label).width + 10;
  const labelX = Math.max(0, Math.min(x, canvas.width - labelWidth));
  const labelY = Math.max(0, y - 22);
  ctx.fillStyle = color;
  ctx.fillRect(labelX, labelY, labelWidth, 22);
  ctx.fillStyle = "#191326";
  ctx.fillText(label, labelX + 5, labelY + 16);
}

function draw() {
  ctx.fillStyle = "#181421";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  if (!photo || !current) return;
  const scale = Math.min(canvas.width / photo.naturalWidth, canvas.height / photo.naturalHeight);
  const width = photo.naturalWidth * scale;
  const height = photo.naturalHeight * scale;
  const x = (canvas.width - width) / 2;
  const y = (canvas.height - height) / 2;
  ctx.drawImage(photo, x, y, width, height);
  ctx.font = "600 15px system-ui";
  if ($("references").checked) current.references.forEach((box) => drawBox(box, true, width, height, x, y));
  if ($("predictions").checked) current.predictions.forEach((box) => drawBox(box, false, width, height, x, y));
}

async function nextImage() {
  $("random").disabled = true;
  $("status").textContent = text.loading;
  let index = Math.floor(Math.random() * (frames.length - Number(previousIndex >= 0)));
  if (previousIndex >= 0 && index >= previousIndex) index++;
  previousIndex = index;
  const frame = frames[index];
  try {
    const candidate = new Image();
    candidate.src = frame.image;
    await candidate.decode();
    current = frame;
    photo = candidate;
    $("image-name").textContent = frame.name;
    $("status").textContent = text.count(frame.predictions.length);
    canvas.setAttribute("aria-label", `${frame.name} · ${text.count(frame.predictions.length)}`);
    draw();
  } catch {
    $("status").textContent = text.failed;
  } finally {
    $("random").disabled = false;
  }
}

$("random").addEventListener("click", nextImage);
$("predictions").addEventListener("change", draw);
$("references").addEventListener("change", draw);
fetch("data.json")
  .then((response) => {
    if (!response.ok) throw new Error("Missing viewer data");
    return response.json();
  })
  .then((data) => {
    if (data.length < 2) throw new Error("Missing test frames");
    frames = data;
    return nextImage();
  })
  .catch(() => { $("status").textContent = text.initialError; });
