const get = (id) => document.getElementById(id);
const sketch = get("sketch");
const pen = sketch.getContext("2d", {willReadFrequently: true});
const sample = document.createElement("canvas");

const sampleContext = sample.getContext("2d", {willReadFrequently: true});
const scene = document.createElement("canvas");

const result = get("result");
const screen = result.getContext("2d");
const status = get("status");
const history = [];
const updateCNN = setupCNN();
const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)");

let activePointer = null;
let lastPoint;
let encoderData;
let frames;
let step = 0;
let mode = "gan";
let rounds;
let playing = false;

const models = {
  gan: {title: "GAN-Dialog", action: "Training starten", again: "Neu trainieren", endpoint: "gan", first: 1, count: "rounds",
    timeline: "Trainingsrunde", start: "Erster Entwurf", end: "Letzte Runde"},
  diffusion: {title: "Diffusionsmodell", action: "Bild erzeugen", again: "Neu erzeugen", endpoint: "generate", first: 0, count: "steps",
    timeline: "Entrauschen", start: "Rauschen", end: "Bild"},
};
let sketchVersion = 0;
let recognitionVersion;
let run = 0;
let encodeTimer;
let playTimer;
let replyTimer;
let encodingRequest;
let generationRequest;
let imageRequest;

function remember() {
  if (history.length >= 20) history.shift();
  history.push(pen.getImageData(0, 0, 384, 384));
  get("undo").disabled = false;
}

function point(event) {
  const rect = sketch.getBoundingClientRect();
  return [(event.clientX - rect.left) * 384 / rect.width,
    (event.clientY - rect.top) * 384 / rect.height];
}

function stroke(points, width) {
  pen.beginPath();
  pen.moveTo(...points[0]);
  for (const p of points.slice(1)) pen.lineTo(...p);
  pen.lineWidth = width;
  pen.lineCap = pen.lineJoin = "round";
  pen.strokeStyle = "#234e43";
  pen.stroke();
}

sketch.addEventListener("pointerdown", (event) => {
  if (activePointer !== null || event.button !== 0) return;
  cancelImageImport();
  remember();
  sketch.setPointerCapture(event.pointerId);
  activePointer = event.pointerId;
  lastPoint = point(event);
  stroke([lastPoint, [lastPoint[0] + .01, lastPoint[1]]], Number(get("brush").value));
  changed();
});

sketch.addEventListener("pointermove", (event) => {
  if (activePointer !== event.pointerId) return;
  const next = point(event);
  stroke([lastPoint, next], Number(get("brush").value));
  lastPoint = next;
  changed();
});

for (const eventName of ["pointerup", "pointercancel", "lostpointercapture"]) {
  sketch.addEventListener(eventName, (event) => {
    if (activePointer === event.pointerId) {
      activePointer = null;
      if (recognitionVersion === sketchVersion) renderRecognition(encoderData?.recognition);
    }
  });
}

function ellipse(x, y, a, b, tilt, start, end) {
  return Array.from({length: 65}, (_, i) => {
    const angle = start + i * (end - start) / 64;
    const u = Math.cos(angle) * a;
    const v = Math.sin(angle) * b;
    return [x + u * Math.cos(tilt) - v * Math.sin(tilt), y + u * Math.sin(tilt) + v * Math.cos(tilt)];
  });
}

function example(name, undo = true) {
  if (undo) {
    cancelImageImport();
    remember();
  }
  pen.clearRect(0, 0, 384, 384);
  if (name === "smiley") {
    stroke(ellipse(192, 192, 119, 116, -.13, 0, 2*Math.PI), 17);
    stroke([[151, 159], [151, 162]], 24);
    stroke([[233, 157], [233, 158]], 24);
    stroke(ellipse(192, 202, 59, 48, 0, .16, Math.PI-.16), 17);
  } else if (name === "cat") {
    stroke([[98,177],[91,64],[158,119],[222,116],[287,61],[284,170],[278,218],[248,260],
      [193,270],[140,260],[105,222],[98,177]], 14);
    stroke([[149,173],[149,176]], 20);
    stroke([[236,172],[236,175]], 20);
    stroke([[179,197],[204,197],[192,210],[179,197]], 9);
    stroke([[130,201],[56,184]], 10);
    stroke([[129,220],[52,228]], 10);
    stroke([[251,200],[329,181]], 10);
    stroke([[252,220],[333,229]], 10);
  } else if (name === "planet") {
    stroke(ellipse(192, 184, 84, 84, 0, 0, 2*Math.PI), 19);
    stroke(ellipse(192, 188, 143, 42, -.39, -.72, Math.PI + .75), 19);
    stroke([[83, 88], [104, 88]], 9);
    stroke([[93, 78], [93, 98]], 9);
    stroke([[287, 276], [303, 276]], 9);
    stroke([[295, 268], [295, 284]], 9);
  } else if (name === "wave") {
    stroke([[36,254],[65,248],[91,235],[116,205],[136,162],[167,120],[212,92],
      [256,87],[297,103],[324,128],[333,151],[300,129],[270,128],[248,148],
      [243,173],[257,212],[293,244],[346,254]], 18);
    stroke([[40,288],[84,281],[125,288],[164,278],[203,288],[246,282],[286,289],[340,280]], 14);
  } else {
    stroke([[48,293],[153,119],[209,197],[242,155],[337,293],[48,293]], 20);
    stroke([[123,168],[151,184],[178,156]], 14);
    stroke(ellipse(284, 97, 27, 27, 0, 0, 2*Math.PI), 15);
  }
  changed();
}

const MAX_IMAGE_BYTES = 10 * 1024 * 1024;
const imageStatus = get("image-status");

function cancelImageImport() {
  imageRequest?.abort();
  imageRequest = undefined;
  imageStatus.textContent = "";
}

async function importImage(load) {
  cancelImageImport();
  const request = new AbortController();
  imageRequest = request;
  imageStatus.textContent = "Bild wird geladen …";
  let source;
  try {
    const blob = await load(request.signal);
    if (request.signal.aborted) return;
    if (blob.size > MAX_IMAGE_BYTES) throw new Error("Das Bild ist grösser als 10 MB.");
    source = URL.createObjectURL(blob);
    const image = new Image();
    image.src = source;
    try {
      await image.decode();
    } catch {
      throw new Error("Das Bildformat konnte nicht gelesen werden.");
    }
    if (request.signal.aborted) return;
    placeImage(image);
    imageStatus.textContent = "Bild als Graustufen übernommen. Du kannst darauf weiterzeichnen.";
  } catch (error) {
    if (!request.signal.aborted) imageStatus.textContent = error.message;
  } finally {
    if (source) URL.revokeObjectURL(source);
    if (imageRequest === request) imageRequest = undefined;
  }
}

function placeImage(image) {
  const buffer = document.createElement("canvas");
  buffer.width = sketch.width;
  buffer.height = sketch.height;
  const ctx = buffer.getContext("2d", {willReadFrequently: true});
  ctx.imageSmoothingQuality = "high";
  const scale = Math.min(buffer.width/image.naturalWidth, buffer.height/image.naturalHeight);
  const width = image.naturalWidth*scale;
  const height = image.naturalHeight*scale;
  ctx.drawImage(image, (buffer.width-width)/2, (buffer.height-height)/2, width, height);
  const ink = ctx.getImageData(0, 0, buffer.width, buffer.height);
  for (let i = 0; i < ink.data.length; i += 4) {
    const brightness = .2126*ink.data[i] + .7152*ink.data[i+1] + .0722*ink.data[i+2];
    ink.data[i+3] *= 1 - brightness/255;
    ink.data[i] = 35;
    ink.data[i+1] = 78;
    ink.data[i+2] = 67;
  }
  remember();
  pen.putImageData(ink, 0, 0);
  changed();
}

get("choose-image").addEventListener("click", () => get("image-file").click());
get("image-file").addEventListener("change", (event) => {
  const file = event.target.files[0];
  event.target.value = "";
  if (file) importImage(() => file);
});
get("image-link-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const url = get("image-url").value.trim();
  importImage(async (signal) => {
    const response = await fetch("/api/image", {
      method: "POST", signal,
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({url}),
    });
    if (!response.ok) {
      const problem = await response.json().catch(() => ({}));
      throw new Error(problem.error ?? "Das Bild konnte nicht geladen werden.");
    }
    return response.blob();
  });
});

function gridSize() {
  return Number(get("grid-size").value);
}

function pixels(size) {
  if (sample.width !== size) sample.width = sample.height = size;
  sampleContext.clearRect(0, 0, size, size);
  sampleContext.drawImage(sketch, 0, 0, size, size);
  const rgba = sampleContext.getImageData(0, 0, size, size).data;
  return Array.from({length: size*size}, (_, i) => rgba[4*i + 3]);
}

function setCanvasSize(canvas, width, height = width) {
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
}

function showGridSize(size) {
  sketch.parentElement.style.setProperty("--grid-size", size);
  for (const [id, side, channels] of [
    ["input", size, 1], ["filter", size, 4], ["pool", size/2, 4], ["embedding", size/4, 4],
  ]) {
    setCanvasSize(get(id), side);
    get(id + "-shape").textContent = `${side} × ${side} × ${channels}`;
  }
  const count = size*size/4;
  setCanvasSize(get("vector"), size*2, size/8);
  get("vector-count").textContent = count + " Werte";
  get("vector").setAttribute("aria-label", "Alle " + count + " Werte des latenten Vektors");
}

function paintMap(canvas, values, base, peak) {
  const ctx = canvas.getContext("2d");
  const img = ctx.createImageData(canvas.width, canvas.height);
  values.forEach((value, i) => {
    for (let c = 0; c < 3; c++) img.data[4*i+c] = base[c] + (peak[c] - base[c]) * value;
    img.data[4*i+3] = 255;
  });
  ctx.putImageData(img, 0, 0);
}

function renderEncoder() {
  if (!encoderData) return;
  const channel = Number(get("channel").value);
  const {filters, pool, latent} = encoderData;
  const pale = [240, 242, 237];
  const green = [35, 78, 67];
  paintMap(get("filter"), filters[channel], pale, green);
  paintMap(get("pool"), pool[channel], pale, green);
  paintMap(get("embedding"), latent.filter((_, i) => i % 4 === channel), pale, green);
  paintMap(get("vector"), latent, pale, green);
  get("active-channel").textContent = get("channel").selectedOptions[0].textContent;
}

function renderRecognition(prediction) {
  if (!prediction) return;
  const output = get("recognition-label");
  const text = prediction.state === "exercise" ? "Aufgabe A7 ergänzen" :
    prediction.label ?? (prediction.state === "empty" ? "Warte auf eine Zeichnung" : "Unsicher");
  if (output.textContent !== text) output.textContent = text;
  output.dataset.state = prediction.state;
  const list = get("recognition-scores");
  list.replaceChildren();
  for (const entry of prediction.scores) {
    const item = document.createElement("li");
    const label = document.createElement("span");
    const score = document.createElement("span");
    label.textContent = entry.label;
    score.textContent = Math.round(entry.score * 100) + " %";
    item.append(label, score);
    list.append(item);
  }
}

async function post(endpoint, data, signal) {
  const response = await fetch("/api/" + endpoint, {method: "POST", signal,
    headers: {"Content-Type": "application/json"}, body: JSON.stringify(data)});
  if (!response.ok) {
    const problem = await response.json().catch(() => ({}));
    throw new Error(problem.error ?? "Das Python-Modell konnte die Anfrage nicht verarbeiten.");
  }
  return response.json();
}

function resetResult(hasInk) {
  ++run;
  stopPlayback();
  generationRequest?.abort();
  frames = rounds = null;
  status.textContent = "";
  get("generate").disabled = !hasInk;
  get("generate").firstChild.textContent = models[mode].action + " ";
  showStep(models[mode].first);
}

function changed() {
  const stamp = ++sketchVersion;
  const size = gridSize();
  const input = pixels(size);
  resetResult(input.some(Boolean));
  clearTimeout(encodeTimer);
  encodingRequest?.abort();
  if (get("input").width !== size) {
    encoderData = null;
    showGridSize(size);
  }
  paintMap(get("input"), input.map((p) => p / 255), [240,242,237], [35,78,67]);
  encodeTimer = setTimeout(async () => {
    encodingRequest = new AbortController();
    try {
      const data = await post("encode", {pixels: input, size}, encodingRequest.signal);
      if (stamp !== sketchVersion) return;
      encoderData = data;
      recognitionVersion = stamp;
      renderEncoder();
      if (activePointer === null) renderRecognition(data.recognition);
      updateCNN(data, input);
    } catch (error) {
      if (error.name !== "AbortError" && stamp === sketchVersion) status.textContent = error.message;
    }
  }, 70);
}

function setDialogue(round, waitForReply) {
  const previous = rounds?.[step-2];
  get("scores").hidden = !round;
  if (!round) {
    get("generator-line").textContent = "Ich mache den ersten Entwurf aus deinem Vektor und etwas Rauschen.";
    get("judge-line").textContent = "Ich vergleiche Bildausschnitte mit deiner Originalskizze.";
    return;
  }
  const gap = round.real - round.fake;
  get("generator-line").textContent = previous
    ? "Deine Bewertung ist ins Training eingeflossen. Nach " + round.updates + " Updates zeige ich Entwurf " + step + "."
    : "Hier ist mein erster Entwurf aus Vektor und Rauschen.";
  if (waitForReply) {
    get("scores").hidden = true;
    get("judge-line").textContent = "Ich prüfe die Ausschnitte dieses Entwurfs …";
    replyTimer = setTimeout(() => setDialogue(round, false), 570);
    return;
  }
  get("judge-line").textContent = Math.abs(gap) < .03
    ? "Meine Echt-Scores für Entwurf und Original liegen nah beieinander."
    : gap > 0
      ? "Die Ausschnitte der Originalskizze bekommen von mir im Mittel den höheren Echt-Score."
      : "Mein Echt-Score ist beim Entwurf höher als beim Original.";
  get("fake-score").textContent = Math.round(round.fake * 100) + " %";
  get("real-score").textContent = Math.round(round.real * 100) + " %";
}

function lastStep() {
  if (mode === "gan" && rounds) return rounds.length;
  if (mode === "diffusion" && frames) return frames.length-1;
  const count = get(models[mode].count);
  return count.validity.valid ? count.valueAsNumber : models[mode].first;
}

function showStep(value, waitForReply = false) {
  clearTimeout(replyTimer);
  step = value;
  const gan = mode === "gan";
  const available = Boolean(gan ? rounds : frames);
  const round = rounds?.[step-1];
  const values = gan ? round?.pixels : frames?.[step];
  const canAdvance = available && lastStep() > models[mode].first;
  get("step").disabled = !canAdvance;
  get("step").max = lastStep();
  get("step").value = value;
  get("step-count").textContent = (available ? value : "–") + " / " + lastStep();
  get("play-rounds").disabled = !canAdvance;
  get("download").disabled = !available;
  get("phase").textContent = !available ? "VORSCHAU" : gan ? "ENTWURF " + step :
    value === 0 ? "RAUSCHEN" : value === lastStep() ? "BILD" : "ENTRAUSCHUNG";
  if (gan) setDialogue(round, waitForReply);
  screen.fillStyle = "#f5f6f3";
  screen.fillRect(0, 0, result.width, result.height);
  if (!values) {
    screen.fillStyle = "#596563";
    screen.textAlign = "center";
    screen.font = "18px system-ui";
    screen.fillText("Noch kein Entwurf", result.width/2, result.height/2);
    return;
  }
  setCanvasSize(scene, gridSize());
  const intensity = gan ? values : values.map(v => Math.max(0, Math.min(1, (v + 1) / 2)));
  paintMap(scene, intensity, [245, 246, 243], [24, 54, 46]);
  screen.imageSmoothingEnabled = false;
  screen.drawImage(scene, 0, 0, result.width, result.height);

}

function stopPlayback() {
  clearTimeout(playTimer);
  clearTimeout(replyTimer);
  if (playing && mode === "gan" && rounds) setDialogue(rounds[step-1], false);
  playing = false;
  get("play-rounds").textContent = "▶";
  const label = mode === "gan" ? "Runden abspielen" : "Schritte abspielen";
  get("play-rounds").setAttribute("aria-label", label);
  get("play-rounds").title = label;
}

function playFrom(index) {
  const last = lastStep();
  playing = true;
  get("play-rounds").textContent = "Ⅱ";
  get("play-rounds").setAttribute("aria-label", "Wiedergabe pausieren");
  get("play-rounds").title = "Wiedergabe pausieren";
  function play(value) {
    if (value === last) stopPlayback();
    showStep(value, mode === "gan" && value < last);
    if (value < last) playTimer = setTimeout(() => play(value+1), mode === "gan" ? 1580 : 95);
  }
  play(index);
}

function selectModel(value) {
  mode = value;
  const config = models[mode];
  const slider = get("step");
  slider.min = config.first;
  get("rounds-setting").hidden = mode !== "gan";
  get("steps-setting").hidden = mode !== "diffusion";
  get("decoder-title").textContent = config.title;
  get("timeline-title").textContent = config.timeline;
  get("timeline-start").textContent = config.start;
  get("timeline-end").textContent = config.end;
  get("dialogue").hidden = mode !== "gan";
  for (const button of document.querySelectorAll("[data-mode]")) {
    button.setAttribute("aria-pressed", button.dataset.mode === mode);
  }
  resetResult(pixels(gridSize()).some(Boolean));
}

async function generate() {
  const config = models[mode];
  const count = get(config.count);
  if (!count.reportValidity()) return;
  const size = gridSize();
  const input = pixels(size);
  if (!input.some(Boolean)) return;
  const ticket = ++run;
  stopPlayback();
  const button = get("generate");
  button.disabled = true;
  button.firstChild.textContent = mode === "gan" ? "Trainiert … " : "Berechnet … ";
  const total = count.valueAsNumber;
  status.textContent = mode === "gan" ? `Training mit ${total} Runden …` : `Berechne ${total} Entrauschungsschritte …`;
  const seed = crypto.getRandomValues(new Uint32Array(1))[0];
  generationRequest = new AbortController();
  try {
    const data = await post(config.endpoint, {pixels: input, size, seed, [config.count]: total}, generationRequest.signal);
    if (ticket !== run) return;
    frames = data.frames;
    rounds = data.rounds;
    status.textContent = rounds ? "Echt-Scores sind Mittelwerte über Bildausschnitte." : "Seed " + seed;
    if (mode === "gan" || reduceMotion.matches) showStep(lastStep());
    else playFrom(config.first);
  } catch (error) {
    if (ticket === run && error.name !== "AbortError") status.textContent = error.message;
  } finally {
    if (ticket === run) {
      button.disabled = false;
      button.firstChild.textContent = config.again + " ";
    }
  }
}

get("undo").addEventListener("click", () => {
  cancelImageImport();
  const previous = history.pop();
  if (previous) pen.putImageData(previous, 0, 0);
  get("undo").disabled = !history.length;
  changed();
});
get("clear").addEventListener("click", () => {
  cancelImageImport();
  remember();
  pen.clearRect(0, 0, 384, 384);
  changed();
});
for (const button of document.querySelectorAll("[data-example]")) {
  button.addEventListener("click", () => example(button.dataset.example));
}
get("step").addEventListener("input", (event) => {
  stopPlayback();
  showStep(Number(event.target.value));
});
get("channel").addEventListener("change", renderEncoder);
get("generate").addEventListener("click", generate);
get("grid-size").addEventListener("change", changed);
for (const setting of ["rounds", "steps"]) {
  get(setting).addEventListener("change", () => resetResult(pixels(gridSize()).some(Boolean)));
}
get("play-rounds").addEventListener("click", () => {
  if (playing) stopPlayback();
  else playFrom(step === lastStep() ? models[mode].first : step + 1);
});
for (const button of document.querySelectorAll("[data-mode]")) {
  button.addEventListener("click", () => {
    if (button.dataset.mode !== mode) selectModel(button.dataset.mode);
  });
}
get("download").addEventListener("click", () => {
  const link = document.createElement("a");
  link.href = result.toDataURL("image/png");
  link.download = "latent-lab-" + mode + "-" + step + ".png";
  link.click();
});
get("undo").disabled = true;
showGridSize(gridSize());
example("planet", false);
