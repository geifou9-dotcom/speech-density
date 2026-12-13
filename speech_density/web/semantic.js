import { icon, time } from "./visuals.js";

export const roles = {
  evidence: ["事实", "可核查的陈述，未核验真假"],
  action: ["决策/承诺", "已确定的决定或明确的行动承诺"],
  insight: ["判断", "有依据的判断或因果解释"],
  proposal: ["建议", "具体建议或方案"],
  other: ["其他", "提问、填充词或缺少具体内容"],
};
const categories = {
  ...roles,
  fact: roles.evidence,
  opinion: ["观点", "具体建议或有理由的判断"],
};
const category = (item) => categories[item.role ?? item.kind] ?? roles.other;
const weighted = (s) => s?.role_counts && Number.isFinite(s.value_points_per_minute);
const counts = (s) =>
  Object.entries(roles).map(([key, [name, hint]]) => [name, Number(s.role_counts[key] ?? 0), hint]);

export function metrics(s) {
  const rate = ["新增 / 分钟", s.points_per_minute.toFixed(1), "每分钟首次出现的要点数"];
  const repeats = ["语义重复", s.repeats, "此前已出现过的要点数"];
  const values = weighted(s)
    ? [["加权 / 分钟", s.value_points_per_minute.toFixed(1), "每分钟新增要点的权重之和"], rate, repeats]
    : [
        rate,
        ["独立事实", s.facts, "可核查的陈述"],
        ["有效观点", s.opinions, "具体建议或有依据的判断"],
        repeats,
      ];
  const row = values
    .map(
      ([name, value, hint]) =>
        `<div title="${hint}"><span>${name}</span><strong>${value}</strong></div>`,
    )
    .join("");
  const detail = weighted(s)
    ? `<div class="roleRow" aria-label="各类分句数量，不含重复">${counts(s)
        .map(([name, value, hint]) => `<span title="${hint}">${name} <b>${value}</b></span>`)
        .join("")}</div>`
    : "";
  return `<div class="rateRow">${row}</div>${detail}`;
}

// Map once so links can cross speaker and filter boundaries.
export function origins(report) {
  const map = new Map();
  for (const [index, t] of report.segments.entries()) {
    for (const item of t.semantic?.items || [])
      map.set(item.id, { index, speaker: t.speaker, start: t.start, ...item });
  }
  return map;
}

const sourceLabel = (source) => `说话人 ${source.speaker} · ${time(source.start)}`;

export function sentences(items, sources, seek, jump, review) {
  const nodes = document.createDocumentFragment();
  for (const item of items) {
    const previous = sources.get(item.duplicate_of);
    const line = document.createElement("div");
    line.className = "unit";
    line.dataset.unit = item.id;
    const [name, hint] = category(item);
    const tag = document.createElement(review ? "button" : "span");
    tag.className = "category " + (previous ? "duplicate" : item.kind);
    if (item.role) line.dataset.role = item.role;
    tag.textContent = previous ? "重复" : name;
    tag.title = previous ? `重复的${name}，不再计分` : hint;
    if (review) {
      tag.type = "button";
      tag.title += "。点击校对语义标签";
      const status = item.reviewed ? "已复核" : "自动标注";
      tag.setAttribute("aria-label", `校对第 ${item.id + 1} 句，${tag.textContent}，${status}`);
      const symbol = document.createElement("i");
      symbol.innerHTML = icon(item.reviewed ? "check" : "down");
      if (item.reviewed) tag.classList.add("reviewed");
      tag.append(symbol);
      tag.onclick = () => review(item, sources);
    }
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
      const position = jump ? sourceLabel(previous) : "第 " + (item.duplicate_of + 1) + " 句";
      ref.title = `原句 · ${position} · ${previous.text}`;
      const arrow = document.createElement("i");
      arrow.innerHTML = icon("reply");
      ref.append(arrow, position);
      if (jump) {
        ref.setAttribute("aria-label", "回听原句，" + position);
        ref.onclick = () => jump(previous, item.duplicate_of);
      }
      line.append(ref);
    }
    if (Number.isFinite(item.value_weight)) {
      const value = document.createElement("span");
      value.className = "valueWeight";
      value.textContent = (item.value_weight > 0 ? "+" : "") + item.value_weight.toFixed(1);
      value.title = "本句新增信息的权重";
      value.setAttribute("aria-label", "信息权重 " + item.value_weight);
      line.append(value);
    }
    nodes.append(line);
  }
  return nodes;
}

export function exportText(report, title, duration, offset, mode) {
  const line = (s) => {
    const score = mode && s.semantic ? s.semantic : s;
    return (score.score ?? "—") + "（" + score.grade + "）" + (s.low_sample ? " 短样本" : "");
  };
  const summary = ({ semantic: s }) => {
    if (!s) return "";
    const detail = weighted(s)
      ? "每分钟加权 " +
        s.value_points_per_minute.toFixed(1) +
        " · " +
        counts(s)
          .map(([name, value]) => name + " " + value)
          .join(" · ")
      : "事实 " + s.facts + " · 观点 " + s.opinions;
    return ` · 每分钟新增 ${s.points_per_minute.toFixed(1)} · ${detail} · 重复 ${s.repeats}`;
  };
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
  if (weighted(report.overall.semantic))
    lines.push("各类数量不含重复。权重为模型的评分规则，重复和其他不增加权重。");
  const sources = origins(report);
  for (const t of report.segments) {
    lines.push(
      "",
      "[" + time(t.start) + "–" + time(t.end) + "] 说话人 " + t.speaker + " · " + line(t),
      t.text,
    );
    for (const u of t.semantic?.items || []) {
      const original = sources.get(u.duplicate_of);
      const name = category(u)[0];
      const label = original
        ? `重复（${name}） ↩ #${u.duplicate_of + 1} · ${sourceLabel(original)}`
        : name;
      const weight = Number.isFinite(u.value_weight) ? " · 权重 " + u.value_weight.toFixed(1) : "";
      lines.push(`#${u.id + 1} ${label}${u.reviewed ? "（已复核）" : ""}${weight} · ${u.text}`);
    }
  }
  return lines.join("\n");
}
