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
  fieldCanvas: document.querySelector("#field-canvas"),
  speedDomain: document.querySelector("#speed-domain"),
  fieldDescription: document.querySelector("#field-description"),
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
  streamlines: [],
  streamlinesDirty: true,
  fieldSurfaceCanvas: document.createElement("canvas"),
  fieldSurfaceDirty: true,
  fieldParticles: [],
  fieldAnimationHandle: null,
  fieldAnimationTime: null,
};

const STREAMLINE_STEPS = 16;
const STREAMLINE_FADE_BINS = 4;
const FIELD_PARTICLE_TRAIL_POINTS = 10;
const VIRIDIS = [
  [0, [68, 1, 84]],
  [0.25, [59, 82, 139]],
  [0.5, [33, 145, 140]],
  [0.75, [94, 201, 98]],
  [1, [253, 231, 37]],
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

function fieldColor(value) {
  return interpolateStops(VIRIDIS, value);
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
  const canvas = elements.fieldCanvas;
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

function interpolateField(position, fieldShape, field) {
  const [latitudeCount, longitudeCount] = fieldShape;
  const latitude = Math.asin(clamp(position[2], -1, 1));
  const longitude = Math.atan2(position[1], position[0]);
  const latitudePosition = clamp(
    (latitude + Math.PI / 2) / Math.PI * (latitudeCount - 1),
    0,
    latitudeCount - 1,
  );
  let longitudePosition = (longitude + Math.PI) / (2 * Math.PI) * longitudeCount;
  longitudePosition = ((longitudePosition % longitudeCount) + longitudeCount) % longitudeCount;
  const latitude0 = Math.floor(latitudePosition);
  const latitude1 = Math.min(latitude0 + 1, latitudeCount - 1);
  const longitude0 = Math.floor(longitudePosition);
  const longitude1 = (longitude0 + 1) % longitudeCount;
  const latitudeMix = latitudePosition - latitude0;
  const longitudeMix = longitudePosition - longitude0;
  const weights = [
    (1 - latitudeMix) * (1 - longitudeMix),
    (1 - latitudeMix) * longitudeMix,
    latitudeMix * (1 - longitudeMix),
    latitudeMix * longitudeMix,
  ];
  const indices = [
    latitude0 * longitudeCount + longitude0,
    latitude0 * longitudeCount + longitude1,
    latitude1 * longitudeCount + longitude0,
    latitude1 * longitudeCount + longitude1,
  ];
  let x = 0;
  let y = 0;
  let z = 0;
  for (let index = 0; index < indices.length; index += 1) {
    const velocity = field[indices[index]];
    x += weights[index] * velocity[0];
    y += weights[index] * velocity[1];
    z += weights[index] * velocity[2];
  }
  const radial = x * position[0] + y * position[1] + z * position[2];
  x -= radial * position[0];
  y -= radial * position[1];
  z -= radial * position[2];
  return { velocity: [x, y, z], speed: Math.hypot(x, y, z) };
}

function rebuildFieldSurface(geometry, basis, result) {
  const frame = result.frames[view.frame];
  const surface = view.fieldSurfaceCanvas;
  const scale = Math.min(1, 720 / Math.max(geometry.width, geometry.height));
  const width = Math.max(1, Math.round(geometry.width * scale));
  const height = Math.max(1, Math.round(geometry.height * scale));
  surface.width = width;
  surface.height = height;
  const context = surface.getContext("2d");
  context.clearRect(0, 0, width, height);
  if (!frame.field) {
    view.fieldSurfaceDirty = false;
    return;
  }

  const image = context.createImageData(width, height);
  const pixels = image.data;
  const centerX = width / 2;
  const centerY = height / 2;
  const radius = geometry.radius * scale;
  const radiusSquared = radius * radius;
  const speedHigh = result.scales.field_speed[1];
  for (let y = 0; y < height; y += 1) {
    const sphereY = (centerY - y) / radius;
    for (let x = 0; x < width; x += 1) {
      const offset = 4 * (y * width + x);
      const sphereX = (x - centerX) / radius;
      const distanceSquared = (x - centerX) ** 2 + (y - centerY) ** 2;
      if (distanceSquared > radiusSquared) continue;
      const depth = Math.sqrt(Math.max(0, 1 - sphereX * sphereX - sphereY * sphereY));
      const world = cameraToWorld([sphereX, sphereY, depth], basis);
      const sample = interpolateField(world, result.grid.field_shape, frame.field);
      const color = fieldColor(clamp(sample.speed / Math.max(speedHigh, 1e-8), 0, 1));
      pixels[offset] = color[0];
      pixels[offset + 1] = color[1];
      pixels[offset + 2] = color[2];
      pixels[offset + 3] = 255;
    }
  }
  context.putImageData(image, 0, 0);
  view.fieldSurfaceDirty = false;
}

function sphericalStreamlineStep(position, velocity, speed, angle, direction) {
  if (speed <= 1e-8) return null;
  const signedAngle = direction * angle;
  const cosine = Math.cos(signedAngle);
  const sine = Math.sin(signedAngle);
  const next = [
    cosine * position[0] + sine * velocity[0] / speed,
    cosine * position[1] + sine * velocity[1] / speed,
    cosine * position[2] + sine * velocity[2] / speed,
  ];
  const norm = Math.hypot(next[0], next[1], next[2]);
  return next.map((value) => value / norm);
}

function integrateStreamline(seed, direction, angularStep, fieldShape, field) {
  const points = [];
  let position = seed;
  for (let step = 0; step < STREAMLINE_STEPS; step += 1) {
    const sample = interpolateField(position, fieldShape, field);
    const next = sphericalStreamlineStep(
      position,
      sample.velocity,
      sample.speed,
      angularStep,
      direction,
    );
    if (!next) break;
    points.push({ position: next, speed: sample.speed });
    position = next;
  }
  return points;
}

function rebuildStreamlines(geometry, basis) {
  if (!view.result) return;
  const frame = view.result.frames[view.frame];
  if (!frame.field) {
    view.streamlines = [];
    view.streamlinesDirty = false;
    return;
  }
  const fieldShape = view.result.grid.field_shape;
  const spacing = clamp(Math.round(Math.min(geometry.width, geometry.height) / 27), 22, 30);
  const angularStep = clamp(2.4 / geometry.radius, 0.0018, 0.025);
  const streamlines = [];
  let row = 0;

  for (let screenY = spacing / 2; screenY < geometry.height; screenY += spacing) {
    const offset = row % 2 ? spacing / 2 : 0;
    for (let screenX = spacing / 2 + offset; screenX < geometry.width; screenX += spacing) {
      const x = (screenX - geometry.centerX) / geometry.radius;
      const y = (geometry.centerY - screenY) / geometry.radius;
      if (x * x + y * y >= 0.98) continue;
      const seed = cameraToWorld([x, y, Math.sqrt(1 - x * x - y * y)], basis);
      const seedSample = interpolateField(seed, fieldShape, frame.field);
      if (seedSample.speed <= 1e-8) continue;
      const backward = integrateStreamline(seed, -1, angularStep, fieldShape, frame.field).reverse();
      const forward = integrateStreamline(seed, 1, angularStep, fieldShape, frame.field);
      const points = [
        ...backward,
        { position: seed, speed: seedSample.speed },
        ...forward,
      ];
      if (points.length < 3) continue;
      streamlines.push({ points });
    }
    row += 1;
  }
  view.streamlines = streamlines;
  view.streamlinesDirty = false;
}

function visibleFieldParticlePosition(geometry, basis) {
  const limitX = Math.min(0.97, (geometry.width / 2 - 4) / geometry.radius);
  const limitY = Math.min(0.97, (geometry.height / 2 - 4) / geometry.radius);
  let x;
  let y;
  do {
    x = (2 * Math.random() - 1) * limitX;
    y = (2 * Math.random() - 1) * limitY;
  } while (x * x + y * y >= 0.94);
  return cameraToWorld([x, y, Math.sqrt(1 - x * x - y * y)], basis);
}

function spawnFieldParticle(particle, geometry, basis, staggerAge = false) {
  particle.position = visibleFieldParticlePosition(geometry, basis);
  particle.lifetime = 2 + 3 * Math.random();
  particle.age = staggerAge ? particle.lifetime * Math.random() : 0;
  particle.trail = [[...particle.position]];
}

function ensureFieldParticles(geometry, basis) {
  const targetCount = clamp(Math.round(geometry.width * geometry.height / 1800), 220, 480);
  while (view.fieldParticles.length < targetCount) {
    const particle = {};
    spawnFieldParticle(particle, geometry, basis, true);
    view.fieldParticles.push(particle);
  }
  if (view.fieldParticles.length > targetCount) view.fieldParticles.length = targetCount;
}

function updateFieldParticles(deltaSeconds) {
  if (!view.result) return;
  const frame = view.result.frames[view.frame];
  if (!frame.field) return;
  const geometry = canvasGeometry(elements.fieldCanvas);
  const basis = orientation();
  const speedHigh = view.result.scales.field_speed[1];
  ensureFieldParticles(geometry, basis);

  for (const particle of view.fieldParticles) {
    particle.age += deltaSeconds;
    if (particle.age >= particle.lifetime) {
      spawnFieldParticle(particle, geometry, basis);
      continue;
    }
    const sample = interpolateField(particle.position, view.result.grid.field_shape, frame.field);
    const normalizedSpeed = sample.speed / Math.max(speedHigh, 1e-8);
    const next = sphericalStreamlineStep(
      particle.position,
      sample.velocity,
      sample.speed,
      deltaSeconds * 0.7 * Math.min(normalizedSpeed, 3),
      1,
    );
    if (next) particle.position = next;
    particle.trail.push([...particle.position]);
    if (particle.trail.length > FIELD_PARTICLE_TRAIL_POINTS) particle.trail.shift();

    const camera = worldToCamera(particle.position, basis);
    const x = geometry.centerX + camera[0] * geometry.radius;
    const y = geometry.centerY - camera[1] * geometry.radius;
    if (
      camera[2] <= 0.01
      || x < -4
      || x > geometry.width + 4
      || y < -4
      || y > geometry.height + 4
    ) {
      spawnFieldParticle(particle, geometry, basis);
    }
  }
}

function drawGraticule(context, geometry, basis, color = "rgba(225, 225, 225, 0.14)") {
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
  context.strokeStyle = "rgba(225, 225, 225, 0.36)";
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
    context.strokeStyle = "rgba(205, 205, 205, 0.8)";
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
    context.fillStyle = "#d8d8d8";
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
    context.strokeStyle = `rgba(228, 228, 228, ${style.alpha})`;
    context.lineWidth = style.width * Math.max(1, geometry.width / 700);
    context.stroke();
    if (label) {
      context.setLineDash([]);
      context.font = `${Math.max(9, geometry.width / 70)}px ui-monospace, monospace`;
      context.fillStyle = `rgba(228, 228, 228, ${style.alpha})`;
      context.fillText(`${index + 1}σ`, label[0] + 4, label[1] - 4);
    }
  }
  context.restore();
}

function drawStreamlines(context, geometry, basis) {
  context.save();
  context.lineCap = "round";

  for (let fadeBin = 0; fadeBin < STREAMLINE_FADE_BINS; fadeBin += 1) {
    context.beginPath();
    let hasSegments = false;
    for (const streamline of view.streamlines) {
      for (let index = 1; index < streamline.points.length; index += 1) {
        const edgeFade = Math.sin(Math.PI * (index - 0.5) / (streamline.points.length - 1));
        const segmentFadeBin = Math.min(
          STREAMLINE_FADE_BINS - 1,
          Math.floor(edgeFade * STREAMLINE_FADE_BINS),
        );
        if (segmentFadeBin !== fadeBin) continue;
        const startCamera = worldToCamera(streamline.points[index - 1].position, basis);
        const endCamera = worldToCamera(streamline.points[index].position, basis);
        if (startCamera[2] <= 0 || endCamera[2] <= 0) continue;
        context.moveTo(
          geometry.centerX + startCamera[0] * geometry.radius,
          geometry.centerY - startCamera[1] * geometry.radius,
        );
        context.lineTo(
          geometry.centerX + endCamera[0] * geometry.radius,
          geometry.centerY - endCamera[1] * geometry.radius,
        );
        hasSegments = true;
      }
    }
    if (hasSegments) {
      const alpha = 0.1 + 0.09 * fadeBin;
      context.strokeStyle = `rgba(18, 18, 18, ${alpha * 0.9})`;
      context.lineWidth = Math.max(1.8, geometry.width / 420);
      context.stroke();
      context.strokeStyle = `rgba(225, 225, 225, ${alpha})`;
      context.lineWidth = Math.max(0.75, geometry.width / 1050);
      context.stroke();
    }
  }

  context.restore();
}

function drawFieldParticles(context, geometry, basis) {
  context.save();
  context.lineCap = "round";
  for (
    let distanceFromHead = FIELD_PARTICLE_TRAIL_POINTS - 2;
    distanceFromHead >= 0;
    distanceFromHead -= 1
  ) {
    context.beginPath();
    let hasSegments = false;
    for (const particle of view.fieldParticles) {
      const endIndex = particle.trail.length - 1 - distanceFromHead;
      if (endIndex < 1) continue;
      const startCamera = worldToCamera(particle.trail[endIndex - 1], basis);
      const endCamera = worldToCamera(particle.trail[endIndex], basis);
      if (startCamera[2] <= 0 || endCamera[2] <= 0) continue;
      context.moveTo(
        geometry.centerX + startCamera[0] * geometry.radius,
        geometry.centerY - startCamera[1] * geometry.radius,
      );
      context.lineTo(
        geometry.centerX + endCamera[0] * geometry.radius,
        geometry.centerY - endCamera[1] * geometry.radius,
      );
      hasSegments = true;
    }
    if (hasSegments) {
      const progress = 1 - distanceFromHead / (FIELD_PARTICLE_TRAIL_POINTS - 1);
      context.strokeStyle = `rgba(12, 12, 12, ${0.18 + 0.55 * progress})`;
      context.lineWidth = Math.max(2.2, geometry.width / 360);
      context.stroke();
      context.strokeStyle = `rgba(235, 235, 235, ${0.12 + 0.72 * progress * progress})`;
      context.lineWidth = Math.max(0.9, geometry.width / 720);
      context.stroke();
    }
  }

  context.beginPath();
  let hasHeads = false;
  const radius = Math.max(1.1, geometry.width / 680);
  for (const particle of view.fieldParticles) {
    const camera = worldToCamera(particle.position, basis);
    if (camera[2] <= 0) continue;
    const x = geometry.centerX + camera[0] * geometry.radius;
    const y = geometry.centerY - camera[1] * geometry.radius;
    context.moveTo(x + radius, y);
    context.arc(x, y, radius, 0, 2 * Math.PI);
    hasHeads = true;
  }
  if (hasHeads) {
    context.fillStyle = "#ebebeb";
    context.strokeStyle = "rgba(10, 10, 10, 0.9)";
    context.lineWidth = Math.max(0.8, geometry.width / 900);
    context.fill();
    context.stroke();
  }
  context.restore();
}

function renderField() {
  const { result, frame } = view;
  if (!result) return;
  const canvas = elements.fieldCanvas;
  const context = canvas.getContext("2d");
  const geometry = canvasGeometry(canvas);
  const basis = orientation();
  context.clearRect(0, 0, geometry.width, geometry.height);

  if (result.frames[frame].field) {
    if (view.fieldSurfaceDirty) rebuildFieldSurface(geometry, basis, result);
    context.imageSmoothingEnabled = true;
    context.drawImage(view.fieldSurfaceCanvas, 0, 0, geometry.width, geometry.height);
  } else {
    const endpointGray = context.createRadialGradient(
      geometry.centerX - geometry.radius * 0.26,
      geometry.centerY - geometry.radius * 0.3,
      geometry.radius * 0.05,
      geometry.centerX,
      geometry.centerY,
      geometry.radius,
    );
    endpointGray.addColorStop(0, "#8a8a8a");
    endpointGray.addColorStop(0.68, "#6f6f6f");
    endpointGray.addColorStop(1, "#535353");
    context.beginPath();
    context.arc(geometry.centerX, geometry.centerY, geometry.radius, 0, 2 * Math.PI);
    context.fillStyle = endpointGray;
    context.fill();
  }
  drawGraticule(context, geometry, basis, "rgba(212, 212, 212, 0.12)");

  if (view.streamlinesDirty) rebuildStreamlines(geometry, basis);
  drawStreamlines(context, geometry, basis);
  drawFieldParticles(context, geometry, basis);
  drawSigmaContours(context, geometry, basis, result.frames[frame].sigma_contours);
  drawTracedTrajectories(context, geometry, basis, result, frame);
  drawSphereRim(context, geometry);
}

function requestRender() {
  if (view.renderPending) return;
  view.renderPending = true;
  window.requestAnimationFrame(() => {
    view.renderPending = false;
    renderField();
  });
}

function animateField(timestamp) {
  if (view.fieldAnimationTime === null) view.fieldAnimationTime = timestamp;
  const deltaSeconds = Math.min(0.05, Math.max(0, (timestamp - view.fieldAnimationTime) / 1000));
  view.fieldAnimationTime = timestamp;
  if (view.result) {
    if (view.result.frames[view.frame].field) {
      updateFieldParticles(deltaSeconds);
      renderField();
    }
  }
  view.fieldAnimationHandle = window.requestAnimationFrame(animateField);
}

function setFrame(index) {
  if (!view.result) return;
  view.frame = clamp(Math.round(index), 0, view.result.frames.length - 1);
  const frame = view.result.frames[view.frame];
  elements.stageSlider.value = String(view.frame);
  elements.stageNumber.textContent = String(view.frame).padStart(2, "0");
  elements.timeValue.textContent = frame.time.toFixed(3);
  elements.fieldDescription.textContent = frame.field
    ? "Sphere color + particle speed: field magnitude · persistent gray particles"
    : "Endpoint state · no outgoing vector field is evaluated at s = 1";
  view.streamlinesDirty = true;
  view.fieldSurfaceDirty = true;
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
    view.fieldSurfaceDirty = true;
    requestRender();
  });
  const endDrag = (event) => {
    if (view.dragging && view.dragging.pointerId === event.pointerId) {
      view.dragging = null;
      view.streamlinesDirty = true;
      view.fieldSurfaceDirty = true;
      requestRender();
    }
  };
  canvas.addEventListener("pointerup", endDrag);
  canvas.addEventListener("pointercancel", endDrag);
  canvas.addEventListener("wheel", (event) => {
    event.preventDefault();
    const nextZoom = view.zoom * Math.exp(-event.deltaY * 0.0025);
    if (Number.isFinite(nextZoom)) {
      view.zoom = Math.max(0.05, Math.min(nextZoom, maximumAllowedZoom()));
    }
    view.streamlinesDirty = true;
    view.fieldSurfaceDirty = true;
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
  view.streamlines = [];
  view.streamlinesDirty = true;
  view.fieldSurfaceDirty = true;
  view.fieldParticles = [];
  view.fieldAnimationTime = null;
  elements.emptyState.hidden = true;
  elements.visualization.hidden = false;
  const lastStage = result.frames.length - 1;
  elements.stageSlider.max = String(lastStage);
  elements.stageTotal.textContent = ` / ${lastStage}`;
  elements.stageEndLabel.textContent = String(lastStage);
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
elements.samples.addEventListener("input", syncTracedParticleLimit);
elements.refreshCheckpoints.addEventListener("click", loadCheckpoints);
elements.stageSlider.addEventListener("input", () => { stopPlayback(); setFrame(Number(elements.stageSlider.value)); });
elements.playButton.addEventListener("click", togglePlayback);
attachRotation(elements.fieldCanvas);

const resizeObserver = new ResizeObserver(() => {
  enforceZoomLimit();
  view.streamlinesDirty = true;
  view.fieldSurfaceDirty = true;
  requestRender();
});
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
view.fieldAnimationHandle = window.requestAnimationFrame(animateField);
