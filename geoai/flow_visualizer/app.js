"use strict";

const elements = {
  form: document.querySelector("#flow-form"),
  checkpoint: document.querySelector("#checkpoint"),
  checkpointList: document.querySelector("#checkpoint-list"),
  checkpointCount: document.querySelector("#checkpoint-count"),
  refreshCheckpoints: document.querySelector("#refresh-checkpoints"),
  imageInput: document.querySelector("#image-input"),
  dropZone: document.querySelector("#drop-zone"),
  imagePreview: document.querySelector("#image-preview"),
  samples: document.querySelector("#samples"),
  tracedParticles: document.querySelector("#traced-particles"),
  steps: document.querySelector("#steps"),
  guidance: document.querySelector("#guidance"),
  seed: document.querySelector("#seed"),
  concentration: document.querySelector("#concentration"),
  concentrationOutput: document.querySelector("#concentration-output"),
  runButton: document.querySelector("#run-button"),
  requestStatus: document.querySelector("#request-status"),
  deviceLabel: document.querySelector("#device-label"),
  statusDot: document.querySelector(".status-dot"),
  emptyState: document.querySelector("#empty-state"),
  visualization: document.querySelector("#visualization"),
  stageNumber: document.querySelector("#stage-number"),
  stageTotal: document.querySelector("#stage-total"),
  stageSlider: document.querySelector("#stage-slider"),
  stageEndLabel: document.querySelector("#stage-end-label"),
  timeValue: document.querySelector("#time-value"),
  playButton: document.querySelector("#play-button"),
  densityCanvas: document.querySelector("#density-canvas"),
  fieldCanvas: document.querySelector("#field-canvas"),
  contourToggle: document.querySelector("#contour-toggle"),
  densityDomain: document.querySelector("#density-domain"),
  densitySampleNote: document.querySelector("#density-sample-note"),
  speedDomain: document.querySelector("#speed-domain"),
  coordinateReadout: document.querySelector("#coordinate-readout"),
  medianReadout: document.querySelector("#median-readout"),
  p90Readout: document.querySelector("#p90-readout"),
  runtimeReadout: document.querySelector("#runtime-readout"),
  checkpointReadout: document.querySelector("#checkpoint-readout"),
};

const view = {
  result: null,
  imageDataUrl: null,
  frame: 0,
  yaw: -0.28,
  pitch: 0.24,
  zoom: 1,
  dragging: null,
  renderPending: false,
  playing: false,
  playbackHandle: null,
};

const VIRIDIS = [
  [0.0, [68, 1, 84]],
  [0.25, [59, 82, 139]],
  [0.5, [33, 145, 140]],
  [0.75, [94, 201, 98]],
  [1.0, [253, 231, 37]],
];

function clamp(value, low, high) {
  return Math.max(low, Math.min(high, value));
}

function interpolateStops(stops, value) {
  const t = clamp(value, 0, 1);
  for (let index = 1; index < stops.length; index += 1) {
    if (t <= stops[index][0]) {
      const [leftAt, left] = stops[index - 1];
      const [rightAt, right] = stops[index];
      const mix = (t - leftAt) / (rightAt - leftAt);
      return left.map((channel, channelIndex) => Math.round(channel + mix * (right[channelIndex] - channel)));
    }
  }
  return stops[stops.length - 1][1];
}

const VIRIDIS_LUT = Array.from({ length: 256 }, (_, index) => interpolateStops(VIRIDIS, index / 255));

function fieldColor(value) {
  return interpolateStops([
    [0, [126, 200, 195]],
    [0.55, [216, 209, 124]],
    [1, [241, 143, 85]],
  ], value);
}

function orientation() {
  const cy = Math.cos(view.yaw);
  const sy = Math.sin(view.yaw);
  const cp = Math.cos(view.pitch);
  const sp = Math.sin(view.pitch);
  return {
    right: [-sy, cy, 0],
    up: [-sp * cy, -sp * sy, cp],
    forward: [cp * cy, cp * sy, sp],
  };
}

function dot(first, second) {
  return first[0] * second[0] + first[1] * second[1] + first[2] * second[2];
}

function worldToCamera(point, basis) {
  return [dot(point, basis.right), dot(point, basis.up), dot(point, basis.forward)];
}

function cameraToWorld(point, basis) {
  return [
    basis.right[0] * point[0] + basis.up[0] * point[1] + basis.forward[0] * point[2],
    basis.right[1] * point[0] + basis.up[1] * point[1] + basis.forward[1] * point[2],
    basis.right[2] * point[0] + basis.up[2] * point[1] + basis.forward[2] * point[2],
  ];
}

function maximumAllowedZoom() {
  const canvas = elements.densityCanvas;
  const width = canvas.width || 300;
  const height = canvas.height || 300;
  const shortestSide = Math.min(width, height);
  const baseRadius = shortestSide * 0.41;
  const inset = Math.max(8, shortestSide * 0.035);
  const availableX = width / 2 - inset;
  const availableY = height / 2 - inset;
  const globeFit = Math.min(availableX, availableY) / baseRadius;
  if (!view.result) return globeFit;

  const contour = view.result.frames[view.frame].sigma_contours?.[2];
  if (!contour) return globeFit;
  const basis = orientation();
  let contourFit = Infinity;
  for (const point of contour) {
    const camera = worldToCamera(point, basis);
    // A contour crossing the horizon is not a local region that can replace the globe fit.
    if (camera[2] <= 0) return globeFit;
    if (Math.abs(camera[0]) > 1e-8) {
      contourFit = Math.min(contourFit, availableX / (baseRadius * Math.abs(camera[0])));
    }
    if (Math.abs(camera[1]) > 1e-8) {
      contourFit = Math.min(contourFit, availableY / (baseRadius * Math.abs(camera[1])));
    }
  }
  return Number.isFinite(contourFit) ? Math.max(globeFit, contourFit) : globeFit;
}

function enforceZoomLimit() {
  view.zoom = Math.min(view.zoom, maximumAllowedZoom());
}

function canvasGeometry(canvas) {
  const bounds = canvas.getBoundingClientRect();
  const ratio = Math.min(window.devicePixelRatio || 1, 2, 760 / Math.max(bounds.width, bounds.height));
  const width = Math.max(280, Math.round(bounds.width * ratio));
  const height = Math.max(280, Math.round(bounds.height * ratio));
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  const radius = Math.min(width, height) * 0.41 * view.zoom;
  return { width, height, centerX: width / 2, centerY: height / 2, radius };
}

function sampleDensity(values, shape, latitude, longitude) {
  const [latitudes, longitudes] = shape;
  const latPosition = clamp((latitude + Math.PI / 2) / Math.PI * (latitudes - 1), 0, latitudes - 1);
  let lonPosition = (longitude + Math.PI) / (2 * Math.PI) * longitudes;
  lonPosition = ((lonPosition % longitudes) + longitudes) % longitudes;
  const lat0 = Math.floor(latPosition);
  const lat1 = Math.min(lat0 + 1, latitudes - 1);
  const lon0 = Math.floor(lonPosition);
  const lon1 = (lon0 + 1) % longitudes;
  const latMix = latPosition - lat0;
  const lonMix = lonPosition - lon0;
  const first = values[lat0 * longitudes + lon0] * (1 - lonMix) + values[lat0 * longitudes + lon1] * lonMix;
  const second = values[lat1 * longitudes + lon0] * (1 - lonMix) + values[lat1 * longitudes + lon1] * lonMix;
  return first * (1 - latMix) + second * latMix;
}

function drawGraticule(context, geometry, basis, color = "rgba(219, 233, 223, 0.14)") {
  const { centerX, centerY, radius } = geometry;
  context.save();
  context.strokeStyle = color;
  context.lineWidth = Math.max(0.75, geometry.width / 850);

  function drawLine(points) {
    context.beginPath();
    let previous = null;
    for (const point of points) {
      const camera = worldToCamera(point, basis);
      const screen = [centerX + camera[0] * radius, centerY - camera[1] * radius];
      if (camera[2] > 0.005) {
        if (previous && Math.hypot(screen[0] - previous[0], screen[1] - previous[1]) < radius * 0.2) {
          context.lineTo(screen[0], screen[1]);
        } else {
          context.moveTo(screen[0], screen[1]);
        }
        previous = screen;
      } else {
        previous = null;
      }
    }
    context.stroke();
  }

  for (let latitude = -60; latitude <= 60; latitude += 30) {
    const lat = latitude * Math.PI / 180;
    const points = [];
    for (let longitude = -180; longitude <= 180; longitude += 3) {
      const lon = longitude * Math.PI / 180;
      points.push([Math.cos(lat) * Math.cos(lon), Math.cos(lat) * Math.sin(lon), Math.sin(lat)]);
    }
    drawLine(points);
  }
  for (let longitude = -150; longitude <= 180; longitude += 30) {
    const lon = longitude * Math.PI / 180;
    const points = [];
    for (let latitude = -90; latitude <= 90; latitude += 3) {
      const lat = latitude * Math.PI / 180;
      points.push([Math.cos(lat) * Math.cos(lon), Math.cos(lat) * Math.sin(lon), Math.sin(lat)]);
    }
    drawLine(points);
  }
  context.restore();
}

function drawSphereRim(context, geometry) {
  context.save();
  context.beginPath();
  context.arc(geometry.centerX, geometry.centerY, geometry.radius, 0, 2 * Math.PI);
  context.strokeStyle = "rgba(219, 233, 223, 0.36)";
  context.lineWidth = Math.max(1, geometry.width / 650);
  context.stroke();
  context.restore();
}

function drawRepresentativeTrajectory(context, geometry, basis, points, frameIndex) {
  context.save();
  context.strokeStyle = "rgba(239, 178, 93, 0.8)";
  context.lineWidth = Math.max(1.2, geometry.width / 330);
  context.beginPath();
  let previous = null;
  for (let stage = 0; stage <= frameIndex; stage += 1) {
    const point = points[stage];
    const camera = worldToCamera(point, basis);
    const screen = [geometry.centerX + camera[0] * geometry.radius, geometry.centerY - camera[1] * geometry.radius];
    if (camera[2] > 0) {
      if (previous) context.lineTo(screen[0], screen[1]);
      else context.moveTo(screen[0], screen[1]);
      previous = screen;
    } else {
      previous = null;
    }
  }
  context.stroke();
  const current = worldToCamera(points[frameIndex], basis);
  if (current[2] > 0) {
    context.beginPath();
    context.arc(
      geometry.centerX + current[0] * geometry.radius,
      geometry.centerY - current[1] * geometry.radius,
      Math.max(3, geometry.width / 155),
      0,
      2 * Math.PI,
    );
    context.fillStyle = "#efb25d";
    context.fill();
  }
  context.restore();
}

function drawTracedTrajectories(context, geometry, basis, result, frameIndex) {
  const trajectories = result.traces?.trajectories || [result.endpoint.trajectory];
  if (trajectories.length > 1) {
    context.save();
    context.beginPath();
    for (let index = 1; index < trajectories.length; index += 1) {
      let previous = null;
      for (let stage = 0; stage <= frameIndex; stage += 1) {
        const camera = worldToCamera(trajectories[index][stage], basis);
        const screen = [
          geometry.centerX + camera[0] * geometry.radius,
          geometry.centerY - camera[1] * geometry.radius,
        ];
        if (camera[2] > 0) {
          if (previous) context.lineTo(screen[0], screen[1]);
          else context.moveTo(screen[0], screen[1]);
          previous = screen;
        } else {
          previous = null;
        }
      }
    }
    context.strokeStyle = "rgba(196, 207, 203, 0.8)";
    context.lineWidth = Math.max(1.2, geometry.width / 330);
    context.stroke();

    context.beginPath();
    const dotRadius = Math.max(3, geometry.width / 155);
    for (let index = 1; index < trajectories.length; index += 1) {
      const current = worldToCamera(trajectories[index][frameIndex], basis);
      if (current[2] <= 0) continue;
      const x = geometry.centerX + current[0] * geometry.radius;
      const y = geometry.centerY - current[1] * geometry.radius;
      context.moveTo(x + dotRadius, y);
      context.arc(x, y, dotRadius, 0, 2 * Math.PI);
    }
    context.fillStyle = "#d3dcd9";
    context.fill();
    context.restore();
  }
  drawRepresentativeTrajectory(context, geometry, basis, trajectories[0], frameIndex);
}

function drawSigmaContours(context, geometry, basis, contours) {
  if (!contours) return;
  const styles = [
    { dash: [], alpha: 0.92, width: 1.5 },
    { dash: [7, 4], alpha: 0.76, width: 1.25 },
    { dash: [2, 4], alpha: 0.62, width: 1.1 },
  ];
  context.save();
  for (let index = 0; index < contours.length; index += 1) {
    const contour = contours[index];
    if (!contour) continue;
    const style = styles[index];
    context.beginPath();
    let previous = null;
    let label = null;
    let labelDepth = -Infinity;
    for (let pointIndex = 0; pointIndex <= contour.length; pointIndex += 1) {
      const camera = worldToCamera(contour[pointIndex % contour.length], basis);
      const screen = [
        geometry.centerX + camera[0] * geometry.radius,
        geometry.centerY - camera[1] * geometry.radius,
      ];
      if (camera[2] > 0) {
        if (previous) context.lineTo(screen[0], screen[1]);
        else context.moveTo(screen[0], screen[1]);
        previous = screen;
        if (camera[2] > labelDepth) {
          labelDepth = camera[2];
          label = screen;
        }
      } else {
        previous = null;
      }
    }
    context.setLineDash(style.dash.map((value) => value * Math.max(1, geometry.width / 700)));
    context.strokeStyle = `rgba(224, 231, 227, ${style.alpha})`;
    context.lineWidth = style.width * Math.max(1, geometry.width / 700);
    context.stroke();
    if (label) {
      context.setLineDash([]);
      context.font = `${Math.max(9, geometry.width / 70)}px ui-monospace, monospace`;
      context.fillStyle = `rgba(224, 231, 227, ${style.alpha})`;
      context.fillText(`${index + 1}σ`, label[0] + 4, label[1] - 4);
    }
  }
  context.restore();
}

function renderDensity() {
  const { result, frame } = view;
  if (!result) return;
  const canvas = elements.densityCanvas;
  const context = canvas.getContext("2d", { alpha: false });
  const geometry = canvasGeometry(canvas);
  const basis = orientation();
  const image = context.createImageData(geometry.width, geometry.height);
  const pixels = image.data;
  const values = result.frames[frame].log_density;
  const [low, high] = result.scales.log_density;
  const inverseRange = 1 / (high - low);
  const radiusSquared = geometry.radius * geometry.radius;

  for (let y = 0; y < geometry.height; y += 1) {
    const dy = (geometry.centerY - y) / geometry.radius;
    for (let x = 0; x < geometry.width; x += 1) {
      const offset = 4 * (y * geometry.width + x);
      const dx = (x - geometry.centerX) / geometry.radius;
      const distanceSquared = (x - geometry.centerX) ** 2 + (y - geometry.centerY) ** 2;
      if (distanceSquared > radiusSquared) {
        pixels[offset] = 7;
        pixels[offset + 1] = 19;
        pixels[offset + 2] = 24;
        pixels[offset + 3] = 255;
        continue;
      }
      const depth = Math.sqrt(Math.max(0, 1 - dx * dx - dy * dy));
      const world = cameraToWorld([dx, dy, depth], basis);
      const latitude = Math.asin(clamp(world[2], -1, 1));
      const longitude = Math.atan2(world[1], world[0]);
      const density = sampleDensity(values, result.grid.density_shape, latitude, longitude);
      const color = VIRIDIS_LUT[Math.round(255 * clamp((density - low) * inverseRange, 0, 1))];
      const shade = 0.66 + 0.34 * Math.pow(depth, 0.55);
      pixels[offset] = Math.round(color[0] * shade);
      pixels[offset + 1] = Math.round(color[1] * shade);
      pixels[offset + 2] = Math.round(color[2] * shade);
      pixels[offset + 3] = 255;
    }
  }
  context.putImageData(image, 0, 0);
  drawGraticule(context, geometry, basis);
  if (elements.contourToggle.checked) {
    drawSigmaContours(context, geometry, basis, result.frames[frame].sigma_contours);
  }
  drawTracedTrajectories(context, geometry, basis, result, frame);
  drawSphereRim(context, geometry);
}

function drawArrow(context, startX, startY, directionX, directionY, length, color, width) {
  const norm = Math.hypot(directionX, directionY);
  if (norm < 1e-7) return;
  const ux = directionX / norm;
  const uy = directionY / norm;
  const endX = startX + ux * length;
  const endY = startY + uy * length;
  const head = Math.max(3.5, width * 2.8);
  context.beginPath();
  context.moveTo(startX, startY);
  context.lineTo(endX, endY);
  context.moveTo(endX, endY);
  context.lineTo(endX - ux * head - uy * head * 0.55, endY - uy * head + ux * head * 0.55);
  context.moveTo(endX, endY);
  context.lineTo(endX - ux * head + uy * head * 0.55, endY - uy * head - ux * head * 0.55);
  context.strokeStyle = color;
  context.lineWidth = width;
  context.lineCap = "round";
  context.lineJoin = "round";
  context.stroke();
}

function renderField() {
  const { result, frame } = view;
  if (!result) return;
  const canvas = elements.fieldCanvas;
  const context = canvas.getContext("2d");
  const geometry = canvasGeometry(canvas);
  const basis = orientation();
  context.clearRect(0, 0, geometry.width, geometry.height);

  const glow = context.createRadialGradient(
    geometry.centerX - geometry.radius * 0.26,
    geometry.centerY - geometry.radius * 0.3,
    geometry.radius * 0.05,
    geometry.centerX,
    geometry.centerY,
    geometry.radius,
  );
  glow.addColorStop(0, "#17383d");
  glow.addColorStop(0.68, "#0b2228");
  glow.addColorStop(1, "#061216");
  context.beginPath();
  context.arc(geometry.centerX, geometry.centerY, geometry.radius, 0, 2 * Math.PI);
  context.fillStyle = glow;
  context.fill();
  drawGraticule(context, geometry, basis, "rgba(174, 204, 191, 0.12)");

  const field = result.frames[frame].field;
  const speedHigh = result.scales.field_speed[1];
  const arrows = result.grid.field_points.map((point, index) => {
    const velocity = field[index];
    return {
      base: worldToCamera(point, basis),
      velocity: worldToCamera(velocity, basis),
      speed: Math.hypot(velocity[0], velocity[1], velocity[2]),
    };
  }).filter((arrow) => arrow.base[2] > 0.06).sort((left, right) => left.base[2] - right.base[2]);

  for (const arrow of arrows) {
    const scaledSpeed = clamp(arrow.speed / speedHigh, 0, 1);
    const color = fieldColor(Math.sqrt(scaledSpeed));
    const alpha = 0.34 + 0.66 * arrow.base[2];
    const length = geometry.radius * (0.024 + 0.075 * Math.sqrt(scaledSpeed));
    const width = Math.max(0.75, geometry.width / 620) * (0.75 + 0.75 * Math.sqrt(scaledSpeed));
    drawArrow(
      context,
      geometry.centerX + arrow.base[0] * geometry.radius,
      geometry.centerY - arrow.base[1] * geometry.radius,
      arrow.velocity[0],
      -arrow.velocity[1],
      length,
      `rgba(${color[0]}, ${color[1]}, ${color[2]}, ${alpha})`,
      width,
    );
  }
  if (elements.contourToggle.checked) {
    drawSigmaContours(context, geometry, basis, result.frames[frame].sigma_contours);
  }
  drawTracedTrajectories(context, geometry, basis, result, frame);
  drawSphereRim(context, geometry);
}

function requestRender() {
  if (view.renderPending) return;
  view.renderPending = true;
  window.requestAnimationFrame(() => {
    view.renderPending = false;
    renderDensity();
    renderField();
  });
}

function setFrame(index) {
  if (!view.result) return;
  view.frame = clamp(Math.round(index), 0, view.result.frames.length - 1);
  const frame = view.result.frames[view.frame];
  elements.stageSlider.value = String(view.frame);
  elements.stageNumber.textContent = String(view.frame).padStart(2, "0");
  elements.timeValue.textContent = frame.time.toFixed(3);
  enforceZoomLimit();
  requestRender();
}

function stopPlayback() {
  view.playing = false;
  elements.playButton.textContent = "▶";
  elements.playButton.setAttribute("aria-label", "Play flow");
  if (view.playbackHandle) window.clearInterval(view.playbackHandle);
  view.playbackHandle = null;
}

function togglePlayback() {
  if (!view.result) return;
  if (view.playing) {
    stopPlayback();
    return;
  }
  if (view.frame === view.result.frames.length - 1) setFrame(0);
  view.playing = true;
  elements.playButton.textContent = "❚❚";
  elements.playButton.setAttribute("aria-label", "Pause flow");
  view.playbackHandle = window.setInterval(() => {
    if (view.frame >= view.result.frames.length - 1) {
      stopPlayback();
    } else {
      setFrame(view.frame + 1);
    }
  }, 280);
}

function attachRotation(canvas) {
  canvas.addEventListener("pointerdown", (event) => {
    canvas.setPointerCapture(event.pointerId);
    view.dragging = { pointerId: event.pointerId, x: event.clientX, y: event.clientY };
  });
  canvas.addEventListener("pointermove", (event) => {
    if (!view.dragging || view.dragging.pointerId !== event.pointerId) return;
    const dx = event.clientX - view.dragging.x;
    const dy = event.clientY - view.dragging.y;
    view.dragging.x = event.clientX;
    view.dragging.y = event.clientY;
    const bounds = canvas.getBoundingClientRect();
    const visibleRadius = Math.max(1, Math.min(bounds.width, bounds.height) * 0.41 * view.zoom);
    const radiansPerPixel = 2 / visibleRadius;
    view.yaw -= dx * radiansPerPixel;
    view.pitch = clamp(view.pitch + dy * radiansPerPixel, -1.48, 1.48);
    enforceZoomLimit();
    requestRender();
  });
  const endDrag = (event) => {
    if (view.dragging && view.dragging.pointerId === event.pointerId) view.dragging = null;
  };
  canvas.addEventListener("pointerup", endDrag);
  canvas.addEventListener("pointercancel", endDrag);
  canvas.addEventListener("wheel", (event) => {
    event.preventDefault();
    const nextZoom = view.zoom * Math.exp(-event.deltaY * 0.0025);
    if (Number.isFinite(nextZoom)) {
      view.zoom = Math.max(0.05, Math.min(nextZoom, maximumAllowedZoom()));
    }
    requestRender();
  }, { passive: false });
}

async function loadCheckpoints() {
  elements.checkpointCount.textContent = "Scanning repository...";
  try {
    const response = await fetch("/api/checkpoints", { cache: "no-store" });
    if (!response.ok) throw new Error("Checkpoint scan failed.");
    const payload = await response.json();
    elements.checkpointList.replaceChildren(...payload.checkpoints.map((path) => {
      const option = document.createElement("option");
      option.value = path;
      return option;
    }));
    elements.checkpointCount.textContent = `${payload.checkpoints.length} checkpoint${payload.checkpoints.length === 1 ? "" : "s"} under ${payload.root}`;
    if (!elements.checkpoint.value && payload.checkpoints.length) elements.checkpoint.value = payload.checkpoints[0];
  } catch (error) {
    elements.checkpointCount.textContent = error.message;
  }
}

async function checkHealth() {
  try {
    const response = await fetch("/api/health", { cache: "no-store" });
    if (!response.ok) throw new Error();
    const payload = await response.json();
    elements.deviceLabel.textContent = `${payload.device} ready`;
    elements.statusDot.classList.remove("offline");
  } catch (_) {
    elements.deviceLabel.textContent = "Server offline";
    elements.statusDot.classList.add("offline");
  }
}

function acceptImage(file) {
  if (!file || !file.type.startsWith("image/")) {
    elements.requestStatus.textContent = "Choose a supported image file.";
    elements.requestStatus.classList.add("error");
    return;
  }
  if (file.size > 16 * 1024 * 1024) {
    elements.requestStatus.textContent = "Image exceeds the 16 MB limit.";
    elements.requestStatus.classList.add("error");
    return;
  }
  const reader = new FileReader();
  reader.addEventListener("load", () => {
    view.imageDataUrl = reader.result;
    elements.imagePreview.src = reader.result;
    elements.dropZone.classList.add("has-image");
    elements.dropZone.querySelector("strong").textContent = file.name;
    elements.requestStatus.textContent = "Image ready.";
    elements.requestStatus.classList.remove("error");
  });
  reader.readAsDataURL(file);
}

function syncTracedParticleLimit() {
  const particleCount = clamp(Number(elements.samples.value) || 16, 16, 65536);
  elements.tracedParticles.max = String(particleCount);
  if (Number(elements.tracedParticles.value) > particleCount) {
    elements.tracedParticles.value = String(particleCount);
  }
}

function populateResult(result) {
  view.result = result;
  view.frame = 0;
  elements.emptyState.hidden = true;
  elements.visualization.hidden = false;
  const lastStage = result.frames.length - 1;
  elements.stageSlider.max = String(lastStage);
  elements.stageTotal.textContent = ` / ${lastStage}`;
  elements.stageEndLabel.textContent = String(lastStage);
  elements.densityDomain.textContent = `${result.scales.log_density[0].toFixed(1)} … ${result.scales.log_density[1].toFixed(1)}`;
  const densityCount = result.sampling.density_particles;
  const totalCount = result.sampling.samples;
  const tracedCount = result.sampling.traced_particles;
  elements.densitySampleNote.textContent = densityCount === totalCount
    ? `${tracedCount.toLocaleString()} traced paths · contours and KDE use all ${totalCount.toLocaleString()} particles`
    : `${tracedCount.toLocaleString()} traced paths · contours use all ${totalCount.toLocaleString()} · KDE uses ${densityCount.toLocaleString()}`;
  elements.speedDomain.textContent = `${result.scales.field_speed[1].toFixed(2)} rad / s`;
  const coordinate = result.endpoint.coordinate;
  const latitude = `${Math.abs(coordinate.latitude).toFixed(2)}°${coordinate.latitude >= 0 ? "N" : "S"}`;
  const longitude = `${Math.abs(coordinate.longitude).toFixed(2)}°${coordinate.longitude >= 0 ? "E" : "W"}`;
  elements.coordinateReadout.textContent = `${latitude}, ${longitude}`;
  elements.medianReadout.textContent = `${result.endpoint.median_sample_radius_km.toFixed(0)} km`;
  elements.p90Readout.textContent = `${result.endpoint.p90_sample_radius_km.toFixed(0)} km`;
  elements.runtimeReadout.textContent = `${result.runtime.seconds.toFixed(1)} s · ${result.runtime.device}`;
  elements.checkpointReadout.textContent = result.checkpoint.path;
  setFrame(0);
  window.setTimeout(requestRender, 0);
}

elements.form.addEventListener("submit", async (event) => {
  event.preventDefault();
  stopPlayback();
  syncTracedParticleLimit();
  if (!view.imageDataUrl) {
    elements.requestStatus.textContent = "Upload an image before generating the flow.";
    elements.requestStatus.classList.add("error");
    return;
  }
  elements.runButton.disabled = true;
  elements.runButton.querySelector("span").textContent = "Integrating...";
  elements.requestStatus.textContent = "Encoding image and transporting particles. This can take a minute on CPU.";
  elements.requestStatus.classList.remove("error");
  try {
    const response = await fetch("/api/visualize", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        checkpoint: elements.checkpoint.value,
        image: view.imageDataUrl,
        samples: Number(elements.samples.value),
        traced_particles: Number(elements.tracedParticles.value),
        steps: Number(elements.steps.value),
        guidance_scale: Number(elements.guidance.value),
        seed: Number(elements.seed.value),
        kde_concentration: Number(elements.concentration.value),
      }),
    });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.error || "Visualization request failed.");
    populateResult(payload);
    elements.requestStatus.textContent = `Generated ${payload.sampling.samples.toLocaleString()} trajectories; showing ${payload.sampling.traced_particles.toLocaleString()} complete traces and defined sigma contours.`;
    elements.visualization.scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (error) {
    elements.requestStatus.textContent = error.message;
    elements.requestStatus.classList.add("error");
  } finally {
    elements.runButton.disabled = false;
    elements.runButton.querySelector("span").textContent = "Generate flow";
  }
});

elements.dropZone.addEventListener("click", () => elements.imageInput.click());
elements.imageInput.addEventListener("change", () => acceptImage(elements.imageInput.files[0]));
elements.dropZone.addEventListener("dragover", (event) => {
  event.preventDefault();
  elements.dropZone.classList.add("dragging");
});
elements.dropZone.addEventListener("dragleave", () => elements.dropZone.classList.remove("dragging"));
elements.dropZone.addEventListener("drop", (event) => {
  event.preventDefault();
  elements.dropZone.classList.remove("dragging");
  acceptImage(event.dataTransfer.files[0]);
});
elements.concentration.addEventListener("input", () => { elements.concentrationOutput.textContent = elements.concentration.value; });
elements.samples.addEventListener("input", syncTracedParticleLimit);
elements.refreshCheckpoints.addEventListener("click", loadCheckpoints);
elements.stageSlider.addEventListener("input", () => { stopPlayback(); setFrame(Number(elements.stageSlider.value)); });
elements.playButton.addEventListener("click", togglePlayback);
elements.contourToggle.addEventListener("change", requestRender);
attachRotation(elements.densityCanvas);
attachRotation(elements.fieldCanvas);

const resizeObserver = new ResizeObserver(() => {
  enforceZoomLimit();
  requestRender();
});
resizeObserver.observe(elements.densityCanvas);
resizeObserver.observe(elements.fieldCanvas);
window.addEventListener("keydown", (event) => {
  if (!view.result || event.target.matches("input")) return;
  if (event.key === "ArrowRight") { stopPlayback(); setFrame(view.frame + 1); }
  if (event.key === "ArrowLeft") { stopPlayback(); setFrame(view.frame - 1); }
  if (event.key === " ") { event.preventDefault(); togglePlayback(); }
});

checkHealth();
loadCheckpoints();
syncTracedParticleLimit();
