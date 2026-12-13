import { time } from "./visuals.js";

export const typeName = (item) =>
  item.duplicate_of != null
    ? "重复"
    : {
        fact: "事实",
        opinion: "观点",
        other: "其他",
      }[item.kind];
export const metrics = (s) =>
  [
    ["新增 / 分钟", s.points_per_minute.toFixed(1)],
    ["独立事实", s.facts],
    ["有效观点", s.opinions],
    ["语义重复", s.repeats],
  ]
    .map(([name, value]) => `<div><span>${name}</span><strong>${value}</strong></div>`)
    .join("");

// Map once so links can cross speaker and filter boundaries.
export function origins(report) {
  const map = new Map();
  for (const [index, t] of report.segments.entries()) {
    for (const item of t.semantic?.items || [])
      map.set(item.id, { index, start: t.start, text: item.text });
  }
  return map;
}

export function sentences(items, sources, seek, jump) {
  const nodes = document.createDocumentFragment();
  for (const item of items) {
    const previous = sources.get(item.duplicate_of);
    const line = document.createElement("div");
    line.className = "unit";
    line.dataset.unit = item.id;
    const tag = document.createElement("span");
    tag.className = "category " + (previous ? "duplicate" : item.kind);
    tag.textContent = typeName(item);
    tag.title = {
      fact: "可核查的陈述，未核验真假",
      opinion: "具体建议或有理由的判断",
      other: "提问、填充词或缺少具体内容",
    }[item.kind];
    const text = document.createElement(seek ? "button" : "span");
    text.className = "bare phrase";
    text.textContent = item.text;
    if (seek) {
      text.title = "从本段开始回放";
      text.onclick = seek;
    }
    line.append(tag, text);
    if (previous) {
      const ref = document.createElement(jump ? "button" : "span");
      ref.className = "bare reference";
      ref.title = "原句 · " + previous.text;
      ref.textContent = "↩ " + (jump ? time(previous.start) : "第 " + (item.duplicate_of + 1) + " 句");
      if (jump) ref.onclick = () => jump(previous, item.duplicate_of);
      line.append(ref);
    }
    nodes.append(line);
  }
  return nodes;
}

export function exportText(report, title, duration, offset, mode) {
  const line = (s) => {
    const score = mode ? s.semantic : s;
    return (score.score ?? "—") + "（" + score.grade + "）" + (s.low_sample ? " 短样本" : "");
  };
  const summary = (s) =>
    s.semantic
      ? " · 事实 " +
        s.semantic.facts +
        " · 观点 " +
        s.semantic.opinions +
        " · 重复 " +
        s.semantic.repeats +
        " · 每分钟新增 " +
        s.semantic.points_per_minute
      : "";
  const lines = [
    title,
    "片长 " +
      time(duration) +
      "，原始起点 " +
      offset +
      " 秒，" +
      (mode ? "语义密度 " : "表达密度 ") +
      line(report.overall) +
      summary(report.overall),
  ];
  for (const p of report.speakers) {
    lines.push("说话人 " + p.speaker + " · " + time(p.seconds) + " · " + line(p) + summary(p));
  }
  if (report.semantic_version) lines.push("事实标签表示可核查的陈述，内容未经事实核验。");
  for (const t of report.segments) {
    lines.push(
      "",
      "[" + time(t.start) + "–" + time(t.end) + "] 说话人 " + t.speaker + " · " + line(t),
      t.text,
    );
    for (const u of t.semantic?.items || []) {
      lines.push(
        "#" +
          (u.id + 1) +
          " " +
          typeName(u) +
          (u.duplicate_of != null ? " ↩ #" + (u.duplicate_of + 1) : "") +
          " · " +
          u.text,
      );
    }
  }
  return lines.join("\n");
}
