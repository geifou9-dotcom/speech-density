// The latest accepted server report owns all corrections, including hidden speakers.
import { roles } from "./semantic.js";
import { time } from "./visuals.js";

export const units = (report) => report.segments.flatMap((t) => t.semantic?.items ?? []);

export function trainingLine(items, group) {
  const rows = items.map(({ id, text, role, kind, duplicate_of }, i) => {
    const ref = items[duplicate_of];
    if (
      id !== i ||
      !text?.trim() ||
      !Object.hasOwn(roles, role) ||
      !kind ||
      (duplicate_of !== null &&
        (!Number.isInteger(duplicate_of) ||
          duplicate_of >= i ||
          !ref ||
          ref.duplicate_of !== null ||
          ref.role !== role ||
          role === "other"))
    )
      throw new Error(`第 ${i + 1} 句的标注不完整，请核对后重试。`);
    return { text, role, kind, duplicate_of };
  });
  if (!rows.length) throw new Error("当前没有可导出的分句。");
  return JSON.stringify({ group, items: rows }) + "\n";
}

const position = (source) => `第 ${source.id + 1} 句 · 说话人 ${source.speaker} · ${time(source.start)}`;

export function openReview(item, sources, modal, save) {
  const all = Array.from(sources.values());
  const eligible = all
    .filter((u) => u.id < item.id && u.role !== "other" && u.duplicate_of == null)
    .reverse();
  const others = all.filter((u) => u.reviewed && u.id !== item.id);
  const dependents = others.filter((u) => u.duplicate_of === item.id);
  const locked = dependents.length > 0;
  const $ = (selector) => document.querySelector(selector);
  let mode = item.duplicate_of == null ? "new" : "repeat";

  modal(
    "校对语义标签",
    `<div class="reviewQuote">
      <small>${position(sources.get(item.id))} · ${item.reviewed ? "已复核" : "自动标注"}</small>
      <div id="reviewText"></div>
    </div>
    <div class="switch reviewChoice" role="group" aria-label="标注方式">
      <button type="button" data-review="new">独立分句</button>
      <button type="button" data-review="repeat" ${locked || !eligible.length ? "disabled" : ""}>复述前文</button>
      ${item.reviewed ? `<button type="button" data-review="auto" ${locked ? "disabled" : ""}>恢复自动</button>` : ""}
    </div>
    <label id="roleField">内容类别<select id="reviewRole"></select></label>
    <div id="duplicateField" hidden>
      <div id="relatedSources" role="group" aria-labelledby="relatedTitle" hidden>
        <div><strong id="relatedTitle">相似原句</strong>仅供比对，确认后才会重算。</div>
      </div>
      <label ${eligible.length > 8 ? "" : "hidden"}>搜索原句<input id="findSource" type="search" placeholder="输入关键词或说话人"></label>
      <label>选择原句<select id="original" required></select></label>
      <div id="originalText" class="reviewQuote" hidden></div>
    </div>
    <p id="reviewHint"></p>
    <p id="dependency" hidden></p>`,
    "确认并重算",
    async () => {
      const duplicate = mode === "repeat" ? sources.get(Number($("#original").value)) : null;
      if (mode === "repeat" && (!$("#original").value || !duplicate))
        throw new Error("请选择更早的原句。");
      const role = duplicate?.role ?? $("#reviewRole").value;
      if (locked && (mode !== "new" || role === "other"))
        throw new Error("请先取消指向本句的人工复述。");
      const corrections = others.map((u) => ({
        id: u.id,
        text: u.text,
        role: u.duplicate_of === item.id ? role : u.role,
        duplicate_of: u.duplicate_of,
      }));
      if (mode !== "auto")
        corrections.push({ id: item.id, text: item.text, role, duplicate_of: duplicate?.id ?? null });
      return save(corrections.sort((a, b) => a.id - b.id));
    },
  );

  $("#reviewText").textContent = item.text;
  for (const [role, [name, hint]] of Object.entries(roles)) {
    const option = new Option(`${name} · ${hint}`, role);
    option.disabled = locked && role === "other";
    $("#reviewRole").add(option);
  }
  $("#reviewRole").value = item.role;
  if (locked) {
    const ids = dependents
      .slice(0, 3)
      .map((u) => u.id + 1)
      .join("、");
    $("#dependency").hidden = false;
    $("#dependency").textContent =
      `第 ${ids} ${dependents.length > 3 ? "等" : ""}句已手动引用本句，类别会同步更新。改为其他、复述或恢复自动前，请先解除这些引用。`;
  }
  const original = $("#original");
  const related = $("#relatedSources");
  const search = $("#findSource");
  function preview() {
    const selected = original.value && sources.get(Number(original.value));
    $("#originalText").hidden = !selected;
    $("#originalText").textContent = selected ? `${roles[selected.role][0]} · ${selected.text}` : "";
    for (const button of related.querySelectorAll("button"))
      button.setAttribute("aria-pressed", button.dataset.related === original.value);
  }
  function filterSource(id) {
    const query = search.value.trim().toLowerCase();
    const options = document.createDocumentFragment();
    let found = 0;
    for (const source of eligible) {
      const label = position(source) + " · " + source.text;
      if (query && !label.toLowerCase().includes(query)) continue;
      options.append(new Option(label, source.id));
      ++found;
    }
    original.replaceChildren(new Option(found ? "请选择原句" : "没有符合条件的原句", ""), options);
    original.value = id ?? "";
    if (original.selectedIndex === -1) original.selectedIndex = 0;
    preview();
  }
  search.oninput = () => filterSource(original.value);
  search.onkeydown = (event) => {
    if (event.key === "Enter" && !event.isComposing) event.preventDefault();
  };
  original.onchange = preview;

  // Suggestions are shortcuts to the existing picker, never corrections by themselves.
  const ids = Array.isArray(item.related_ids) ? item.related_ids.slice(0, 3) : [];
  for (const id of new Set(ids)) {
    const source = sources.get(id);
    if (!eligible.includes(source)) continue;
    const button = document.createElement("button");
    button.type = "button";
    button.dataset.related = id;
    const meta = document.createElement("small");
    meta.textContent = position(source);
    const quote = document.createElement("span");
    quote.textContent = source.text;
    button.title = source.text;
    button.append(meta, quote);
    button.onclick = () => {
      if (search.value) {
        search.value = "";
        filterSource(id);
      } else {
        original.value = id;
        preview();
      }
    };
    related.append(button);
    related.hidden = false;
  }

  const choices = document.querySelectorAll("[data-review]");
  function choose(value) {
    mode = value;
    for (const button of choices)
      button.setAttribute("aria-pressed", String(button.dataset.review === mode));
    $("#roleField").hidden = mode !== "new";
    $("#duplicateField").hidden = original.disabled = mode !== "repeat";
    if (mode === "repeat" && !original.options.length) filterSource(item.duplicate_of);
    $("#submit").textContent = mode === "auto" ? "恢复并重算" : "确认并重算";
    $("#reviewHint").textContent = {
      new:
        (eligible.length ? "" : "前面没有可引用的原句。") +
        (!related.hidden && !locked ? "在「复述前文」可比对相似原句。" : "") +
        "确认后标记为已复核，并更新分段、说话人和全场得分。",
      repeat: "仅列出此前的非重复要点。复述沿用原句类别，不再计入新增要点。",
      auto: "撤销本句的人工标注，由模型重新判断类别和复述关系。",
    }[mode];
  }
  for (const button of choices) button.onclick = () => choose(button.dataset.review);
  choose(mode);
}
