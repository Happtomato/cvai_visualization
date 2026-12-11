function setupCNN() {
  const find = (id) => document.getElementById(id);
  const sourceMap = find("source-map");
  const targetMap = find("target-map");
  const operation = find("operation");
  const position = find("position");
  const scan = find("scan");
  const channelSelect = find("channel");
  const stages = [...find("cnn-stages").children];
  const playbackStatus = find("cnn-playback-status");
  const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
  const stageDuration = 5400;
  const titles = ["Eingabe", "Faltung", "Max-Pooling", "Average-Pooling", "Latenter Vektor"];
  let widths;
  let heights;
  let shapes;
  const hints = ["Pixel mit dem Kernel gewichten, aufsummieren und den Betrag bilden.",
    "Den grössten Wert im 2 × 2-Fenster übernehmen.", "Den Mittelwert des 2 × 2-Fensters übernehmen.",
    "Vier Kanäle pro Zelle nacheinander in den Vektor schreiben."];
  const purposes = [
    "Das Fenster wandert über das Bild. Je nach Kernel reagieren die vier Karten zum Beispiel auf Kanten oder Kontraste.",
    "Vier Zellen werden zu einer. So bleibt das stärkste lokale Signal erhalten, während Breite und Höhe halbiert werden.",
    "Vier Zellen werden gemittelt. Das glättet lokale Unterschiede und verkleinert die Karte weiter.",
    "Die Werte bleiben gleich. Der feste Leseweg packt sie in einen Vektor, den GAN und Diffusion als Eingabe verwenden.",
  ];
  let data;
  let input;
  let animation;
  let playback;
  let matrixType;
  let matrixCells = [];

  function maps(channel) {
    return [input, data.filters[channel], data.pool[channel],
      data.latent.filter((_, i) => i % 4 === channel), data.latent];
  }

  function drawMap(canvas, stage, values, x, y, count, accent) {
    const context = canvas.getContext("2d");
    const unit = canvas.width / widths[stage];
    const height = heights[stage] * unit;
    const offset = (canvas.height-height) / 2;
    context.fillStyle = "#f5f6f3";
    context.fillRect(0, 0, canvas.width, canvas.height);
    for (let i = 0; i < values.length; i++) {
      const ink = values[i];
      context.fillStyle = `rgb(${234-202*ink} ${237-178*ink} ${234-162*ink})`;
      context.fillRect((i%widths[stage])*unit, offset + Math.floor(i/widths[stage])*unit, unit-1, unit-1);
    }
    const left = Math.max(0, x);
    const top = Math.max(0, y);
    const right = Math.min(widths[stage], x+count);
    const bottom = Math.min(heights[stage], y+count);
    context.strokeStyle = accent;
    context.lineWidth = 3;
    context.strokeRect(left*unit+1.5, offset+top*unit+1.5, (right-left)*unit-3, (bottom-top)*unit-3);
  }

  function makeMatrix(title, dimension) {
    const section = document.createElement("div");
    const heading = document.createElement("strong");
    heading.textContent = title;
    const grid = document.createElement("div");
    grid.className = "matrix";
    grid.style.setProperty("--columns", dimension);
    const cells = Array.from({length: dimension**2}, () => {
      const cell = document.createElement("span");
      grid.append(cell);
      return cell;
    });
    section.append(heading, grid);
    find("matrices").append(section);
    return cells;
  }

  function showMatrices(stage, neighborhood, kernel, output) {
    if (stage !== matrixType) {
      matrixType = stage;
      find("matrices").replaceChildren();
      const dimension = [3, 2, 2, 1][stage];
      matrixCells = [makeMatrix(stage === 3 ? "Quellwert" : "Eingabewerte", dimension)];
      if (stage === 0) matrixCells.push(makeMatrix("Kernel", 3));
    }
    matrixCells[0].forEach((cell, i) => {
      cell.textContent = neighborhood[i].toFixed(2);
      cell.classList.toggle("winner", stage === 1 && neighborhood[i] === output);
    });
    if (stage === 0) matrixCells[1].forEach((cell, i) => { cell.textContent = kernel[i]; });
  }

  function draw() {
    if (!data) return;
    const stage = Number(operation.value);
    const index = Number(position.value);
    const channel = Number(channelSelect.value);
    const layers = maps(channel);
    const dest = stage+1;
    const x = index % widths[dest];
    const y = Math.floor(index / widths[dest]);
    const size = [3, 2, 2, 1][stage];
    const sourceX = [x-1, x*2, x*2, Math.floor(index/4)%widths[3]][stage];
    const sourceY = [y-1, y*2, y*2, Math.floor(index/4/widths[3])][stage];
    const width = widths[stage];
    const patch = Array.from({length: size**2}, (_, i) => {
      const col = sourceX + i%size, row = sourceY + Math.floor(i/size);
      return col < 0 || row < 0 || col >= width || row >= heights[stage]
        ? 0 : layers[stage][row*width+col];
    });
    const output = layers[dest][index];
    find("source-title").textContent = titles[stage];
    find("source-shape").textContent = shapes[stage];
    find("target-title").textContent = titles[dest];
    find("target-shape").textContent = shapes[dest];
    find("operation-title").textContent = stage === 3 ? "Flatten" : titles[dest];
    find("operation-hint").textContent = hints[stage];
    find("operation-purpose").textContent = purposes[stage];
    showMatrices(stage, patch, data.kernels[channel], output);
    find("calculation").textContent = (stage === 3 ? `Vektor[${index}] · Kanal ${channel+1}` : `Zelle (${x}, ${y})`) +
      " = " + output.toFixed(3);
    drawMap(sourceMap, stage, layers[stage], sourceX, sourceY, size, "#a6502b");
    drawMap(targetMap, dest, layers[dest], x, y, 1, "#247654");
  }

  function endPlayback(message = "") {
    cancelAnimationFrame(animation);
    playback = undefined;
    scan.textContent = "Alle Schritte abspielen";
    playbackStatus.textContent = message;
  }

  function highlightStage(stage) {
    stages.forEach((item, index) => {
      if (index === stage) item.setAttribute("aria-current", "step");
      else item.removeAttribute("aria-current");
    });
  }

  function selectPosition(value) {
    position.value = value;
    if (operation.value === "3" && Number(channelSelect.value) !== Number(position.value)%4) {
      channelSelect.value = Number(position.value)%4;
      channelSelect.dispatchEvent(new Event("change"));
    } else {
      draw();
    }
  }

  function chooseExample() {
    const stage = Number(operation.value)+1;
    const channel = Number(channelSelect.value);
    const values = maps(channel)[stage];
    position.max = values.length-1;
    const peak = Math.max(...values);
    const samples = values.map((value, i) => value > peak*.65 && value > 0 ? i : -1).filter(i => i >= 0);
    selectPosition(samples[Math.floor(samples.length/2)] ?? 0);
  }

  function startStage(stage) {
    operation.value = stage;
    highlightStage(stage);
    chooseExample();
    const center = Number(position.value);
    const width = widths[stage+1];
    const row = Math.floor(center/width)*width;
    playback = {
      stage, center,
      first: Math.max(row, center-3),
      last: Math.min(row+width-1, center+4),
      elapsed: 0, previousTime: undefined, paused: false,
    };
    scan.textContent = "Pausieren";
    playbackStatus.textContent = `Schritt ${stage+1} von ${stages.length} · ${stages[stage].textContent}`;
    animation = requestAnimationFrame(tick);
  }

  function tick(now) {
    if (playback.previousTime !== undefined) {
      playback.elapsed += now - playback.previousTime;
    }
    playback.previousTime = now;
    const {stage, first, last, center, elapsed} = playback;
    if (elapsed >= stageDuration) {
      if (stage+1 < stages.length) startStage(stage+1);
      else endPlayback(`Fertig · ${data.latent.length} Werte im latenten Vektor`);
      return;
    }
    // Give the user time to read the explanation before and after the moving window.
    const travel = (elapsed-750)/3000;
    const index = reducedMotion.matches || travel < 0 || travel > 1
      ? center : first + Math.floor(travel*(last-first));
    if (index !== Number(position.value)) selectPosition(index);
    animation = requestAnimationFrame(tick);
  }

  operation.addEventListener("change", () => {
    endPlayback();
    highlightStage(Number(operation.value));
    if (data) chooseExample();
  });
  position.addEventListener("input", () => {
    endPlayback();
    selectPosition(position.value);
  });
  scan.addEventListener("click", () => {
    if (!playback) {
      startStage(0);
    } else if (!playback.paused) {
      cancelAnimationFrame(animation);
      playback.paused = true;
      scan.textContent = "Fortsetzen";
      playbackStatus.textContent = `Pausiert · Schritt ${playback.stage+1} von ${stages.length}`;
    } else {
      playback.paused = false;
      playback.previousTime = undefined;
      scan.textContent = "Pausieren";
      playbackStatus.textContent = `Schritt ${playback.stage+1} von ${stages.length} · ${stages[playback.stage].textContent}`;
      animation = requestAnimationFrame(tick);
    }
  });
  targetMap.addEventListener("click", (event) => {
    if (!data) return;
    const stage = Number(operation.value)+1;
    const rect = targetMap.getBoundingClientRect();
    const unit = rect.width / widths[stage];
    const y = Math.floor((event.clientY-rect.top-(rect.height-heights[stage]*unit)/2)/unit);
    const x = Math.floor((event.clientX-rect.left)/unit);
    if (x < 0 || x >= widths[stage] || y < 0 || y >= heights[stage]) return;
    endPlayback();
    selectPosition(y*widths[stage]+x);
  });
  channelSelect.addEventListener("change", (event) => {
    if (event.isTrusted) endPlayback();
    if (operation.value === "3") position.value = Math.floor(Number(position.value)/4)*4 + Number(channelSelect.value);
    draw();
  });
  for (const control of [scan, position, operation]) control.disabled = true;
  return (response, pixels) => {
    const resized = data?.size !== response.size;
    if (resized) {
      const size = response.size;
      widths = [size, size, size/2, size/4, size];
      heights = [size, size, size/2, size/4, size/4];
      shapes = widths.map((width, i) => i === 4 ? (size*size/4) + " Werte · Leseordnung" :
        `${width} × ${heights[i]} × ${i === 0 ? 1 : 4}`);
    }
    endPlayback();
    data = response;
    input = pixels.map((value) => value/255);
    if (resized) {
      for (const control of [scan, position, operation]) control.disabled = false;
      chooseExample();
    } else {
      draw();
    }
  };
}
