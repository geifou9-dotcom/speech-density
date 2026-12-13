const paths = {
  check: '<path d="m4 12 5 5L20 6" stroke-width="2.7"/>',
  reply: '<path d="M9 14 4 9l5-5M4 9h10a6 6 0 0 1 6 6v4"/>',
  help: '<circle cx="12" cy="12" r="9.5"/><path d="M9 9a3.1 3.1 0 1 1 4.5 2.8Q12 12.6 12 14m0 3h.01"/>',
  info: '<circle cx="12" cy="12" r="9.5"/><path d="M12 11v5m0-9h.01"/>',
  github:
    '<path fill="currentColor" stroke="none" d="M12 .8a11.5 11.5 0 0 0-3.64 22.41c.58.11.79-.25.79-.56v-2.2c-3.2.7-3.88-1.36-3.88-1.36-.52-1.34-1.28-1.69-1.28-1.69-1.05-.71.08-.7.08-.7 1.16.08 1.77 1.19 1.77 1.19 1.03 1.77 2.71 1.26 3.37.96.11-.75.4-1.26.73-1.55-2.55-.29-5.23-1.27-5.23-5.69 0-1.26.44-2.29 1.18-3.09-.12-.3-.51-1.47.11-3.05 0 0 .97-.31 3.17 1.18a11 11 0 0 1 5.78 0c2.2-1.49 3.16-1.18 3.16-1.18.63 1.58.24 2.75.12 3.05.74.8 1.18 1.83 1.18 3.09 0 4.43-2.69 5.39-5.25 5.67.42.36.78 1.06.78 2.15v3.22c0 .31.21.68.79.56A11.5 11.5 0 0 0 12 .8Z"/>',
  clock: '<circle cx="12" cy="12" r="9.5"/><path d="M12 6v6l4 2"/>',
  upload: '<path d="M12 16V3M7 8l5-5 5 5M3 15v4q0 2 2 2h14q2 0 2-2v-4"/>',
  download: '<path d="M12 16V3M7 11l5 5 5-5M3 16v3q0 2 2 2h14q2 0 2-2v-3"/>',
  mic: '<rect x="9" y="2" width="6" height="13" rx="3"/><path d="M5 11a7 7 0 0 0 14 0M12 18v4"/>',
  audio: '<path d="M3 13v-2m4 6V7m5 15V2m5 16V6m4 8v-4" stroke-width="2.3"/>',
  back: '<path d="M4 4v6h6M4.2 9A9 9 0 1 1 4 16"/><path d="M14 9h-3l-.4 3H12a2 2 0 1 1-1.5 3.3" stroke-width="1.5"/>',
  forward:
    '<path d="M20 4v6h-6m5.8-1A9 9 0 1 0 20 16"/><path d="M13.5 9h-3l-.4 3h1.5a2 2 0 1 1-1.5 3.3" stroke-width="1.5"/>',
  play: '<path fill="currentColor" d="M7 4l13 8-13 8z"/>',
  pause: '<path stroke-width="4" d="M8 5v14M16 5v14"/>',
  stop: '<rect x="5" y="5" width="14" height="14" rx="2" fill="currentColor"/>',
  user: '<circle cx="12" cy="8" r="4"/><path d="M5 20a7 6 0 0 1 14 0"/>',
  users: '<circle cx="9" cy="8" r="4"/><path d="M2 20a7 6 0 0 1 14 0M16 4a4 4 0 0 1 0 8m2 3q4 1 4 5"/>',
  list: '<path d="M4 6h.5M4 12h.5M4 18h.5M9 6h12M9 12h12M9 18h9"/>',
  close: '<path d="M5 5l14 14M19 5 5 19"/>',
  down: '<path d="M5 9l7 7 7-7"/>',
  edit: '<path d="M14 6l4 4M3 21l5-1L21 7a1.3 1.3 0 0 0 0-2l-2-2a1.3 1.3 0 0 0-2 0L4 16z"/>',
  shield: '<path d="M12 2L3.5 6v6q0 6 8.5 10 8.5-4 8.5-10V6zM8 12l3 3 5-6"/>',
};

export const icon = (name) =>
  `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round" stroke-width="1.8" aria-hidden="true">${paths[name]}</svg>`;
export const paint = (root) =>
  root.querySelectorAll("[data-i]").forEach((i) => (i.innerHTML = icon(i.dataset.i)));
export const time = (seconds) =>
  [Math.floor(seconds / 60), Math.floor(seconds % 60)].map((x) => String(x).padStart(2, "0")).join(":");

const colors = ["#5b52e6", "#0ca992", "#dc7b34", "#ad4da9", "#2175c0", "#c04768"];
export const color = (n) => colors[(n - 1) % colors.length];
export const tint = (n) => `--speaker:${color(n)};--tint:${color(n)}17`;

// One peak for every 10 ms keeps playback redraws independent of PCM length.
export function peaks(pcm) {
  const data = new Float32Array(Math.ceil(pcm.length / 160));
  for (let i = 0; i < pcm.length; ++i) {
    const index = Math.floor(i / 160);
    data[index] = Math.max(data[index], Math.abs(pcm[i]));
  }
  return data;
}

export function draw(canvas, values, seconds, turns, position, range) {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth,
    h = canvas.clientHeight;
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);
  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);
  if (!seconds || !w) return;
  const n = Math.max(1, Math.floor(w / 4));
  let which = 0;
  for (let i = 0; i < n; ++i) {
    const t = ((i + 0.5) * seconds) / n;
    while (turns[which]?.end < t) ++which;
    const speaker = turns[which]?.start <= t ? turns[which].speaker : null;
    let peak = 0;
    const last = Math.min(values.length, Math.ceil(((i + 1) * 100 * seconds) / n));
    for (let j = Math.floor((i * 100 * seconds) / n); j < last; ++j) peak = Math.max(peak, values[j]);
    const height = Math.max(3, Math.min(1, Math.pow(peak * 1.8, 0.68)) * (h - 7));
    const active = range && t >= range[0] && t <= range[1];
    ctx.fillStyle = active ? colors[0] : speaker ? color(speaker) : "#cbd1e3";
    ctx.beginPath();
    ctx.roundRect((i * w) / n + 0.5, (h - height) / 2, 2.7, height, 1.3);
    ctx.fill();
  }
  const x = Math.max(1, Math.min(w - 1, (position * w) / seconds));
  ctx.fillStyle = "#232946";
  ctx.fillRect(x - 1, 0, 2, h);
  ctx.beginPath();
  ctx.moveTo(x - 5, 0);
  ctx.lineTo(x + 5, 0);
  ctx.lineTo(x, 6);
  ctx.fill();
  canvas.setAttribute("aria-valuemax", seconds);
  canvas.setAttribute("aria-valuenow", position);
}
