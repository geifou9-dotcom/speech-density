import { metrics, origins, sentences, exportText, supportHint } from "./semantic.js";
import { openReview, trainingLine, units } from "./review.js";
import { decode, analyze, wavURL } from "./transport.js";
import { icon, paint, time, tint, peaks, draw } from "./visuals.js";

const $ = (selector) => document.querySelector(selector);
const audio = $("#audio"),
  dialog = $("#dialog");
const local = ["localhost", "127.0.0.1", "[::1]"].includes(location.hostname);
const privacy = local
  ? "音频由本机服务处理。服务端不保存录音。刷新后清除会话。"
  : "所选音频将发送到当前服务器处理。服务端不保存录音。请勿使用敏感录音。";
const RATE = 16000;
const empty = { overall: {}, speakers: [], segments: [] };
let report = empty,
  data = [],
  duration = 0,
  offset = 0,
  title,
  demo = true;
let group;
function startGroup() {
  group =
    "session-" +
    Array.from(crypto.getRandomValues(new Uint32Array(4)), (n) => n.toString(16).padStart(8, "0")).join(
      "",
    );
}
let preferSemantic = true,
  semanticReady = false,
  semanticMode = false,
  scope = "all";
let busy = false,
  scheduled,
  controller,
  active = -1,
  modelsReady,
  entailment,
  custom;
const progress = () => (busy ? duration : audio.currentTime);
const percent = (number) => (number * 100).toFixed(1) + "%";
const label = (n) => "说话人 " + n;
const grade = (s) => `<span class="grade ${s.grade}">${s.grade}</span>`;
const short = (s) =>
  s.low_sample
    ? '<span class="weak" title="少于 8 秒或不足 20 个计量单位，分数仅供参考">短样本</span>'
    : "";
const raw = () =>
  report.segments.map(({ start, end, speaker, text }) => ({ start, end, speaker, text }));
const bareIcon = (name) => `<i>${icon(name)}</i>`;

paint(document);
$("#privacy").textContent = privacy;
function notify(message = "") {
  $("#notice span").textContent = message;
  $("#notice").hidden = !message;
}
$("#dismiss").onclick = () => notify();

async function json(url, options) {
  const response = await fetch(url, options);
  if (!response.ok && url === "/api/review") {
    const error = await response.json().catch(() => null);
    if (typeof error?.detail === "string") throw new Error(error.detail);
  }
  if (!response.ok) throw new Error(`服务请求失败（${response.status}），请检查内容或重试。`);
  return response.json();
}
const calculate = (turns) =>
  json("/api/report", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(turns),
  });

function refreshButtons() {
  for (const id of ["listen", "schedule", "import", "reset"]) {
    $("#" + id).disabled = busy || !!scheduled;
  }
  $("#tryText").disabled = busy || !!scheduled;
  $("#stop").hidden = !busy;
  $("#listen").hidden = busy;
  $("#reset").hidden = demo;
  $("#export").disabled = busy || !report.segments.length;
  for (const id of ["play", "back", "forward", "speed"]) {
    $("#" + id).disabled = busy || !duration;
  }
  document.querySelectorAll(".turn button").forEach((b) => (b.disabled = busy));
  document
    .querySelectorAll("#reviewTools button, .turn button.category, .turn button.edit")
    .forEach((b) => (b.disabled = busy || !!scheduled));
}

function switchMode(value) {
  preferSemantic = value;
  showReport(report);
}
$("#meaningMode").onclick = () =>
  semanticReady || report.semantic_version ? switchMode(true) : modelInfo();
$("#lexicalMode").onclick = () => switchMode(false);
function current(s) {
  return semanticMode && s.semantic ? { ...s, ...s.semantic } : s;
}
function showReport(result) {
  report = result;
  semanticMode = preferSemantic && !!(result.semantic_version || (busy && semanticReady));
  $("#meaningMode").setAttribute("aria-pressed", semanticMode);
  $("#lexicalMode").setAttribute("aria-pressed", !semanticMode);
  $("#aboutTotal").firstChild.textContent = semanticMode ? "语义信息密度" : "表达信息密度";
  const s = current(result.overall),
    speakers = result.speakers.map(current);
  $("#insights").hidden = !(semanticMode && s.semantic);
  if (s.semantic) {
    $("#insightMetrics").innerHTML = metrics(s.semantic);
    $("#insights .note").textContent = s.semantic.support_counts
      ? "依据不计分，内容未经核验"
      : "事实为可核查陈述，未经核验";
  }
  $("#total").textContent = s.score ?? "—";
  $("#arc").setAttribute("stroke-dasharray", `${s.score ?? 0} 100`);
  $("#level").textContent =
    s.score == null ? "待评分" : `${s.grade} 级${s.low_sample ? " · 短样本" : ""}`;
  $("#people").textContent = speakers.length;
  $("#legend").innerHTML =
    speakers
      .slice(0, 3)
      .map((p) => `<span style="${tint(p.speaker)}"><i class="dot"></i>${label(p.speaker)}</span>`)
      .join("") + (speakers.length > 3 ? ` +${speakers.length - 3}` : "");
  $("#speakers").innerHTML =
    speakers
      .map(
        (p) => `
    <article class="speaker" style="${tint(p.speaker)}">
      <div class="speakerTitle">
        <i class="avatar">${icon("user")}</i>
        <div><div class="speakerName">${label(p.speaker)} ${short(p)}</div>
          <small>发言 ${time(p.seconds)} · 占比 ${Math.round((100 * p.seconds) / s.seconds)}%</small></div>
        <strong class="speakerScore">${p.score ?? "—"}</strong>${grade(p)}
      </div>
      <div class="bar" title="信息密度得分"><span style="width:${p.score ?? 0}%"></span></div>
      ${
        semanticMode
          ? metrics(p.semantic)
          : `<div class="rateRow"><div><span title="每分钟汉字、英文单词或数字组数量">语速 / 分钟</span><strong>${Math.round(p.rate)}</strong></div>
        <div><span>填充词占比</span><strong>${percent(p.filler_ratio)}</strong></div>
        <div><span>重复占比</span><strong>${percent(p.repeat_ratio)}</strong></div></div>`
      }
    </article>`,
      )
      .join("") || `<p class="empty">${busy ? "等待有效语音…" : "暂无可评分的发言"}</p>`;

  const filter = $("#filter"),
    selected = filter.value;
  filter.replaceChildren(
    new Option("全部说话人", ""),
    ...speakers.map((s) => new Option(label(s.speaker), s.speaker)),
  );
  if (speakers.some((p) => String(p.speaker) === selected)) filter.value = selected;
  renderTurns();
  refreshButtons();
  updateWave();
}

// Source links refer to the full transcript, even when the row is filtered out.
function jumpToSource(source, from) {
  const speaker = $("#filter").value;
  const previousScope = scope;
  const unit = (id) => $(`#turns [data-unit="${id}"]`);
  const filtered = !unit(source.id);
  if (filtered) {
    if (speaker !== String(source.speaker)) $("#filter").value = "";
    scope = "all";
    renderTurns();
  }
  const original = unit(source.id);
  if (!original) return;
  if (from.id !== source.id) {
    $("#backToMatch")?.remove();
    const back = document.createElement("button");
    back.id = "backToMatch";
    back.className = "bare";
    back.title = "暂停回听并返回之前的段落和筛选";
    back.innerHTML = bareIcon("reply");
    back.append(`返回第 ${from.id + 1} 句`);
    original.before(back);
    back.focus({ preventScroll: true });
    back.onclick = () => {
      audio.pause();
      seek(from.start);
      back.remove();
      if (filtered) {
        $("#filter").value = speaker;
        scope = previousScope;
        renderTurns();
      }
      const row = unit(from.id);
      const link = row.querySelector(".reference, .support");
      if (link.getAttribute("aria-expanded") === "false") link.click();
      link.focus({ preventScroll: true });
      row.scrollIntoView({ block: "center" });
    };
  }
  playFrom(source.start);
  original.scrollIntoView({ block: "center" });
  original.animate([{ background: "#fff0bc" }, { background: "transparent" }], {
    duration: 2200,
  });
}

function renderTurns() {
  const turns = $("#turns"),
    selection = Number($("#filter").value);
  const follow = busy && turns.scrollHeight - turns.clientHeight - turns.scrollTop < 60;
  const list = document.createDocumentFragment();
  const sources = origins(report);
  const counts = { all: 0, repeat: 0, support: 0 };
  const hasSupport = !!report.overall.semantic?.support_counts;
  $("#scope").hidden = !semanticMode || !sources.size;
  if ($("#scope").hidden || (!hasSupport && scope === "support")) scope = "all";
  const reviewable = semanticMode && !busy && report.semantic_version >= 2 && sources.size > 0;
  $("#reviewTools").hidden = !reviewable;
  if (reviewable) {
    const count = Array.from(sources.values()).filter((u) => u.reviewed).length;
    $("#reviewCount").textContent = `已复核 ${count} / ${sources.size}`;
    $("#resetReviews").hidden = !count;
  }
  for (const [i, turn] of report.segments.entries()) {
    const t = current(turn);
    if (selection && selection !== t.speaker) continue;
    const items = [];
    for (const u of semanticMode ? t.semantic?.items ?? [] : []) {
      counts.all++;
      const type =
        u.duplicate_of != null ? "repeat" : u.support?.source_id != null ? "support" : null;
      if (type) counts[type]++;
      if (scope === "all" || scope === type) items.push(u);
    }
    if (scope !== "all" && !items.length) continue;
    const item = document.createElement("article");
    item.className = "turn";
    item.dataset.id = i;
    item.style.cssText = tint(t.speaker);
    item.innerHTML = `
      <div class="turnTitle">
        <span class="identity"><i class="dot"></i>${label(t.speaker)}</span>
        <span class="timestamp">${time(t.start)} – ${time(t.end)}</span>
        <span class="segmentScore">${t.score ?? "—"}</span>${grade(t)}${short(t)}
        <button class="bare edit" aria-label="校对第 ${i + 1} 段" title="校对文本或说话人">${bareIcon("edit")}</button>
      </div>
      <button class="bare phrase" title="从此处播放"></button>`;
    const phrase = item.querySelector(".phrase");
    if (items.length) {
      phrase.replaceWith(
        sentences(items, sources, {
          seek: () => playFrom(t.start),
          jump: jumpToSource,
          review: reviewable ? review : null,
          showOriginal: scope === "repeat",
        }),
      );
    } else {
      phrase.textContent = t.text;
      phrase.onclick = () => playFrom(t.start);
    }
    item.querySelector(".edit").onclick = () => edit(i);
    list.append(item);
  }
  for (const button of document.querySelectorAll("#scope button")) {
    const key = button.dataset.scope;
    button.hidden = key === "support" && !hasSupport;
    button.setAttribute("aria-pressed", key === scope);
    button.querySelector("span").textContent = counts[key] + "句";
  }
  $("#count").textContent = list.childElementCount;
  if (!list.childElementCount) {
    const p = document.createElement("p");
    p.className = "empty";
    if (scope !== "all") {
      p.setAttribute("role", "status");
      const subject = selection ? label(selection) + " 的发言" : "本场发言";
      const missing = scope === "repeat" ? "复述" : "观点依据";
      p.textContent = `未在${subject}中找到${missing}。`;
      const all = document.createElement("button");
      all.className = "bare";
      all.textContent = "查看全部分句";
      all.onclick = () => setScope("all");
      p.append(all);
    } else {
      p.textContent = busy
        ? "识别后将在这里显示转写和评分…"
        : "没有识别到可用的发言，请检查音量或重新选段。";
    }
    list.append(p);
  }
  turns.replaceChildren(list);
  if (follow) turns.scrollTop = turns.scrollHeight;
  active = -1;
  refreshButtons();
}
function setScope(value) {
  scope = value;
  renderTurns();
  $("#turns").scrollTop = 0;
  updateWave();
}
$("#filter").onchange = () => setScope(scope);
for (const button of document.querySelectorAll("#scope button"))
  button.onclick = () => setScope(button.dataset.scope);

function updateWave() {
  const pos = progress();
  draw($("#wave"), data, duration, report.segments, pos);
  $("#position").textContent = time(pos);
  $("#length").textContent = busy ? "" : " / " + time(duration);
  const next =
    busy || audio.paused ? -1 : report.segments.findIndex((t) => t.start <= pos && t.end > pos);
  if (next !== active) {
    $(".turn.active")?.classList.remove("active");
    active = next;
    const row = $(`.turn[data-id="${active}"]`);
    if (row) {
      row.classList.add("active");
      const container = $("#turns"),
        top = row.getBoundingClientRect().top - container.getBoundingClientRect().top;
      // Keep a highlighted source in view when its turn is taller than the transcript.
      const bottom = top + row.offsetHeight;
      const height = container.clientHeight;
      const visible =
        row.offsetHeight > height ? top < height && bottom > 0 : top >= 0 && bottom <= height;
      if (!visible) container.scrollTop += top;
    }
  }
}
function timeline() {
  const ticks = $(".ticks");
  const n = Math.max(1, Math.min(Math.floor(ticks.clientWidth / 75), Math.floor(duration), 8));
  ticks.replaceChildren(
    ...Array.from({ length: n + 1 }, (_, i) => {
      const el = document.createElement("span");
      el.textContent = time((duration * i) / n);
      return el;
    }),
  );
  updateWave();
}
new ResizeObserver(timeline).observe($("#wave"));

function releaseAudio() {
  audio.pause();
  if (audio.src.startsWith("blob:")) URL.revokeObjectURL(audio.src);
  audio.removeAttribute("src");
  audio.load();
}
function playback(samples) {
  releaseAudio();
  duration = samples.length / RATE;
  data = peaks(samples);
  if (samples.length) audio.src = wavURL(samples);
  timeline();
}
function seek(seconds) {
  if (!busy && duration) audio.currentTime = Math.max(0, Math.min(duration, seconds));
}
function playFrom(seconds) {
  if (busy || !duration) return;
  seek(seconds);
  audio.play().catch(() => notify("无法回放，请重试。"));
}
$("#back").onclick = () => seek(audio.currentTime - 5);
$("#forward").onclick = () => seek(audio.currentTime + 5);
$("#play").onclick = () =>
  audio.paused ? playFrom(audio.ended ? 0 : audio.currentTime) : audio.pause();
$("#speed").onclick = () => {
  audio.defaultPlaybackRate = audio.playbackRate =
    { 1: 1.25, 1.25: 1.5, 1.5: 2, 2: 0.75, 0.75: 1 }[audio.playbackRate] || 1;
  $("#speed").textContent =
    (Number.isInteger(audio.playbackRate) ? audio.playbackRate.toFixed(1) : audio.playbackRate) + "×";
};
audio.ontimeupdate = updateWave;
audio.onpause = audio.onplay = () => {
  $("#play").innerHTML = bareIcon(audio.paused ? "play" : "pause");
  $("#play").ariaLabel = audio.paused ? "播放" : "暂停";
  updateWave();
};
$("#wave").onclick = (e) => seek((duration * e.offsetX) / e.currentTarget.clientWidth);
$("#wave").onkeydown = (e) => {
  if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
    seek(audio.currentTime + (e.key === "ArrowLeft" ? -5 : 5));
    e.preventDefault();
  }
};

async function example() {
  const [pcm, turns] = await Promise.all([
    fetch("demo.mp3")
      .then((r) => r.blob())
      .then(decode),
    json("demo.json"),
  ]);
  const result = await calculate(turns);
  if (busy || scheduled) return;
  startGroup();
  demo = true;
  offset = 0;
  $("#sessionTitle").textContent = title = "产品周会";
  $("#badge").textContent = "合成示例";
  $("#filter").value = "";
  scope = "all";
  playback(pcm);
  showReport(result);
  notify();
}
$("#reset").onclick = () => example().catch((e) => notify(e.message));

function modal(heading, body, action, handler) {
  $("#dialogTitle").textContent = heading;
  $("#body").inert = false;
  $("#body").innerHTML = body;
  $("#error").hidden = true;
  $("#submit").textContent = action || "知道了";
  $("#return").hidden = !handler;
  $("#return").textContent = "取消";
  $("#submit").disabled = false;
  $("#form").onsubmit = async (e) => {
    e.preventDefault();
    const currentBody = $("#body").firstElementChild;
    const activeDialog = () => dialog.open && currentBody.isConnected;
    $("#submit").disabled = true;
    $("#error").hidden = true;
    try {
      if (handler && (await handler()) === false) return;
      if (activeDialog()) dialog.close();
    } catch (error) {
      if (!activeDialog()) return;
      $("#error").textContent = error.message;
      $("#error").hidden = false;
    } finally {
      if (activeDialog()) $("#submit").disabled = false;
    }
  };
  dialog.showModal();
}
$("#return").onclick = $("#close").onclick = () => dialog.close();
dialog.onclose = () => {
  const preview = $("#clip audio");
  if (preview) {
    preview.pause();
    if (preview.src) URL.revokeObjectURL(preview.src);
  }
  $("#body").replaceChildren();
  $("#form").onsubmit = null;
};
async function ready() {
  const state = await json("/api/status");
  modelsReady = state.ready;
  semanticReady = state.semantic;
  entailment = state.entailment === true;
  custom = state.method === "custom";
  $("#status").classList.toggle("ready", modelsReady);
  $("#status span").textContent =
    modelsReady && semanticReady ? "模型已就绪" : modelsReady ? "缺少语义模型" : "缺少语音模型";
  return modelsReady;
}
function modelInfo() {
  modal(
    "模型与隐私 · v0.6",
    `<p>${modelsReady ? "已校验语音模型，可使用导入音频与麦克风。" : "样例与文本校对可直接使用。请在服务所在电脑的项目环境中运行以下命令，下载约 216 MB 的语音和语义模型后刷新本页。"}</p>
    ${modelsReady ? "" : "<code>python -m speech_density.models</code>"}
    <p>${semanticReady ? "本机语义模型已就绪，分析时无需调用大模型。" : "未检测到中文语义编码器，当前使用表达密度。运行以下命令下载约 24 MB 后刷新。"}</p>
    ${semanticReady ? "" : "<code>python -m speech_density.models --semantic-only</code>"}
    ${entailment ? "<p>已开启本地语义蕴含复核。</p>" : ""}
    <p>Silero 检测语音，CAM++ 提取说话人特征，SenseVoiceSmall 生成转写。编号只在单次会话内有效，重叠发言可能归错人。</p>
    <p>${privacy}</p>`,
  );
}
$("#status").onclick = () =>
  ready()
    .then(modelInfo)
    .catch((e) => notify(e.message));
$("#help").onclick = $("#aboutTotal").onclick = () => {
  const weighted = Number.isFinite(report.overall.semantic?.value_points_per_minute);
  modal(
    "评分说明",
    `
    ${
      weighted
        ? `<p>语义密度的 65% 来自每分钟新增要点的权重之和，达到 15 即满分。其余 35% 来自新增要点占全部分句的比例，每个新要点只算一次。</p>
        <p>每条事实计 1.0，决策或承诺计 1.2，判断计 1.1，具体建议计 0.8。提问、寒暄等其他内容和重复表述均计 0。各类数量不含重复。</p>
        ${report.overall.semantic.support_counts ? `<p>${supportHint}「2/3」表示去重后的 3 条判断和建议中，系统为其中 2 条找到了可能的依据。点击「理由」或「证据」可查看原话并回听所在段落。</p>` : ""}
        <p>分析结束后，点击分句左侧的标签可更改类别或指定复述原句。带勾的标签已人工复核。改动仅保留在本次会话。</p>`
        : `<p>语义密度按每分钟新增要点（65%，每分钟 15 条封顶）和新增分句占比（35%）计分。事实指可核查的陈述，观点指具体建议或判断。两者首次出现各算一个要点。</p>`
    }
    <p>最近 128 个分句中已有的内容，跨说话人复述也只计首次。点击重复旁的时间可回听原句。在公开会议逐字稿测试中，部分新信息被误判为重复。请优先复核数字、归属、否定与条件变化。</p>
    <p>表达密度沿用原来的算法。${custom ? "已启用自定义回归模型，权重来自本机标注训练。" : "默认按内容语速（65%）、内容占比（25%）和新颖度贡献（10%）估算。语速贡献有上限，填充词和重复表达会降低分数。"}</p>
    <div class="grades">${["S", "A", "B", "C", "D"].map((g, i) => `<div>${grade({ grade: g })}${["90–100", "75–89", "60–74", "40–59", "0–39"][i]}</div>`).join("")}</div>
    <p>一个汉字、英文单词或数字组各算一个单位。时间取实际发言时长，忽略片段间的静音。</p>
    <p>短于 8 秒或不足 20 个单位的样本波动较大。短于 1 秒或不足 4 个单位时暂不评分。点击转写文字可回放，点击笔形图标可校对。</p>
    <p>分段转写可按说话人和分句类型筛选。分数和导出始终覆盖全场。分数无法判断事实真伪或观点价值。<a href="https://github.com/geifou9-dotcom/speech-density/blob/main/docs/meeting.md" target="_blank" rel="noopener noreferrer">查看会议分析说明</a></p>`,
  );
};
// A late response must never replace a newer session or apply a cancelled edit.
async function recalculate(url, payload) {
  const snapshot = report;
  const body = $("#body").firstElementChild;
  const submit = $("#submit");
  const action = submit.textContent;
  $("#body").inert = true;
  submit.textContent = "正在重算…";
  let result;
  try {
    result = await json(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  } finally {
    if (body.isConnected) {
      $("#body").inert = false;
      submit.textContent = action;
    }
  }
  if (!dialog.open || !body.isConnected || snapshot !== report || busy) return null;
  if (
    !result?.overall ||
    !Array.isArray(result.speakers) ||
    result.segments?.length !== snapshot.segments.length
  )
    throw new Error("报告不完整，未更改当前结果。");
  return result;
}
async function saveReview(corrections) {
  const result = await recalculate("/api/review", { turns: raw(), corrections });
  if (!result) return false;
  const accepted = units(result).filter((item) => item.reviewed);
  if (
    !(result.semantic_version >= 2) ||
    accepted.length !== corrections.length ||
    accepted.some((u, i) =>
      ["id", "text", "role", "duplicate_of"].some((key) => u[key] !== corrections[i][key]),
    )
  )
    throw new Error("未收到完整的复核结果，请检查服务版本。");
  showReport(result);
}
function review(item, sources) {
  if (busy || scheduled || report.semantic_version < 2) return;
  audio.pause();
  openReview(item, sources, modal, saveReview);
}
$("#resetReviews").onclick = () => {
  const count = units(report).filter((u) => u.reviewed).length;
  modal(
    "恢复全场模型标注",
    `<p>将撤销全场 ${count} 条人工语义标注并重新评分。已校对的转写文本和说话人会保留。</p>`,
    "全部恢复",
    () => saveReview([]),
  );
};
function edit(index) {
  const reviewed = units(report).filter((u) => u.reviewed).length;
  const turns = raw(),
    turn = turns[index];
  const next = Math.max(...report.speakers.map((s) => s.speaker)) + 1;
  modal(
    "校对发言",
    `
    <label>说话人<select id="person"></select></label>
    <label>转写文本<textarea id="phrase" rows="4" maxlength="4000" required></textarea></label>
    <p>保存后自动更新个人和综合评分。</p>
    ${reviewed ? `<p class="warning">更改转写或说话人会重新分析全场，清空 ${reviewed} 条人工语义标注。需要保留时请先导出。</p>` : ""}`,
    "保存并重算",
    async () => {
      turn.speaker = Number($("#person").value);
      turn.text = $("#phrase").value.trim();
      if (!turn.text) throw new Error("请输入有效文本。");
      if (turn.text === report.segments[index].text && turn.speaker === report.segments[index].speaker)
        return;
      const result = await recalculate("/api/report", turns);
      if (!result) return false;
      $("#filter").value = "";
      scope = "all";
      $("#badge").textContent = demo ? "示例已校对" : "已校对";
      demo = false;
      showReport(result);
    },
  );
  $("#person").replaceChildren(
    ...report.speakers.map((s) => new Option(label(s.speaker), s.speaker)),
    new Option("+ 新增" + label(next), next),
  );
  $("#person").value = turn.speaker;
  $("#phrase").value = turn.text;
}
function exportReport(selected) {
  const items = units(report);
  const reviewable = report.semantic_version >= 2 && items.length > 0;
  const reviewed = items.filter((u) => u.reviewed).length;
  modal(
    "导出报告",
    `
    <label>文件格式<select id="format">
      <option value="txt">TXT · 分段转写与评分</option>
      <option value="json">JSON · 完整指标和时间戳</option>
      ${reviewable ? '<option value="semantic">JSONL · 全场语义训练标注</option>' : ""}
      <option value="jsonl">JSONL · 表达密度人工评分模板（每人一条）</option>
    </select></label>
    <div id="confirmLabels" hidden>
      <p>将导出全场 ${items.length} 句，包含所有说话人。${reviewed} 句已逐句复核，${items.length - reviewed} 句沿用自动标注。请先核对内容并确认已获得用于训练的授权。</p>
      <label><input id="confirmReview" type="checkbox" required disabled>我已核对全场所有分句的类别和复述关系，包括保留的自动标注。</label>
    </div>
    <p id="formatHelp"></p>
    <p>文件含转写文本，不含原始音频。请妥善保管。</p>`,
    "下载报告",
    () => {
      const format = $("#format").value;
      let text;
      if (format === "semantic") {
        if (!reviewable || !$("#confirmReview").checked) throw new Error("请先完成全场复核。");
        text = trainingLine(items, group);
      } else if (format === "jsonl") {
        const rows = report.speakers
          .filter((s) => s.score != null)
          .map((s) =>
            JSON.stringify({
              group,
              speaker: s.speaker,
              seconds: s.seconds,
              text: report.segments
                .filter((t) => t.speaker === s.speaker)
                .map((t) => t.text)
                .join(" "),
              score: null,
            }),
          );
        if (!rows.length) throw new Error("当前没有达到评分门槛的发言。");
        text = rows.join("\n") + "\n";
      } else
        text =
          format === "json"
            ? JSON.stringify({ title, duration, offset, ...report }, null, 2)
            : exportText(report, title, duration, offset, semanticMode);
      const link = document.createElement("a");
      link.href = URL.createObjectURL(
        new Blob([text], { type: format === "json" ? "application/json" : "text/plain;charset=utf-8" }),
      );
      link.download =
        format === "semantic"
          ? `声析-语义标注-${group}.jsonl`
          : `声析-${title.replace(/[\\/:*?"<>|]/g, "-")}.${format}`;
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href), 5000);
    },
  );
  const format = $("#format");
  format.onchange = () => {
    const training = format.value === "semantic";
    $("#confirmLabels").hidden = $("#confirmReview").disabled = !training;
    $("#confirmReview").checked = false;
    $("#formatHelp").textContent = {
      txt: report.overall.semantic?.support_counts
        ? "按发言顺序列出分段转写、标签、观点依据和评分。"
        : "按发言顺序列出分段转写、标签和评分。",
      json: "保留各项指标和分句详情，可用 annotate 命令自动标注。",
      jsonl: "每位说话人一行，供手动填写表达密度分数。",
      semantic: "每场会话一行，仅含随机组号、分句文本、分类和复述引用。",
    }[format.value];
    $("#submit").textContent = training ? "下载语义标注" : "下载报告";
    $("#error").hidden = true;
  };
  format.value = selected;
  format.onchange();
}
$("#export").onclick = () => exportReport("txt");
$("#exportLabels").onclick = () => exportReport("semantic");

const consent = `<p>${privacy} 开始后将替换当前结果，请先导出需要保留的报告。</p>
  <label><input type="checkbox" required>所有参与者已同意录音与分析</label>`;
function futureInput() {
  const d = new Date(Date.now() + 120000);
  const value = new Date(d.getTime() - d.getTimezoneOffset() * 60000).toISOString().slice(0, 16);
  return `<label>开始时间（本地时间）<input type="datetime-local" id="when" required value="${value}"></label>
    <p>请保持本页打开、设备唤醒。错过开始时间超过 30 秒会自动取消。</p>`;
}
function runOrSchedule(task, when) {
  if (!when) return void run(task);
  const start = new Date(when);
  if (!(start > Date.now())) throw new Error("请选择未来的时间。");
  scheduled = setInterval(() => {
    const remaining = start - Date.now();
    if (remaining > 0) return;
    cancelSchedule();
    if (remaining < -30000) return notify("设备休眠或页面暂停导致错过定时任务，已取消。");
    dialog.close();
    run(task);
  }, 500);
  $("#pending").hidden = false;
  $("#pending span").textContent =
    `已预约 ${start.toLocaleString("zh-CN")} · ${task.samples ? "分析 " + task.name : "监听 " + task.minutes + " 分钟"}`;
  refreshButtons();
}
function cancelSchedule() {
  clearInterval(scheduled);
  scheduled = null;
  $("#pending").hidden = true;
  refreshButtons();
}
$("#cancel").onclick = cancelSchedule;

function micDialog(later) {
  if (!modelsReady) return modelInfo();
  modal(
    later ? "定时监听" : "开始监听",
    `
    ${later ? futureInput() : ""}
    <label>监听时长（分钟）<input id="minutes" type="number" required min="0.1" step="0.1" max="60" value="${later ? 15 : 60}"></label>
    <p>${later ? "到时才打开麦克风，首次使用需要在场允许浏览器访问。" : "允许麦克风访问后，每次发言结束或连续说话约 6 秒会刷新评分。"} 可随时停止。</p>
    ${consent}`,
    later ? "确认定时" : "开启麦克风",
    () => {
      runOrSchedule(
        { samples: null, name: later ? "定时监听" : "实时监听", minutes: $("#minutes").valueAsNumber },
        $("#when")?.value,
      );
    },
  );
}
$("#listen").onclick = () => micDialog(false);
$("#schedule").onclick = () => micDialog(true);

$("#import").onclick = () => {
  if (!modelsReady) return modelInfo();
  let samples,
    name,
    revision = 0;
  modal(
    "导入音频",
    `
    <label class="drop">${bareIcon("upload")}选择或拖入音频文件
      <input type="file" accept="audio/*,.m4a,.wav,.mp3,.flac,.ogg,.webm" id="file">
    </label>
    <p id="fileHint">建议使用 MP3、WAV 或 M4A，最大 150 MB。浏览器支持的格式因设备而异。</p>
    <div id="clip" hidden>
      <canvas title="点击定位，拖动选择片段"></canvas>
      <audio controls></audio>
      <div class="fields">
        <label>开始（秒）<input type="number" step="any" min="0" id="from" required></label>
        <label>结束（秒）<input type="number" step="any" min="0" id="to" required></label>
      </div>
      <label><input id="later" type="checkbox">定时分析这段音频</label>
      <div id="fileTime"></div>
    </div>
    ${consent}`,
    "分析选段",
    () => {
      const start = from.valueAsNumber,
        end = to.valueAsNumber;
      if (!samples || !(end > start) || end - start > 3600)
        throw new Error("请选取有效片段，最长 60 分钟。");
      const clip = samples.slice(Math.round(start * RATE), Math.round(end * RATE));
      if (!clip.length) throw new Error("片段过短。");
      runOrSchedule({ name, samples: clip, offset: start }, $("#when")?.value);
    },
  );
  const file = $("#file"),
    from = $("#from"),
    to = $("#to"),
    canvas = $("#clip canvas"),
    preview = $("#clip audio");
  const submit = $("#submit"),
    hint = $("#fileHint");
  submit.disabled = true;
  $("#later").onchange = (e) => {
    $("#fileTime").innerHTML = e.target.checked ? futureInput() : "";
    submit.textContent = e.target.checked ? "确认定时" : "分析选段";
  };
  async function select(f) {
    if (!f) return;
    const id = ++revision;
    submit.disabled = true;
    $("#clip").hidden = true;
    preview.pause();
    if (preview.src) URL.revokeObjectURL(preview.src);
    samples = undefined;
    try {
      if (f.size > 150 * 1024 ** 2) throw new Error("文件超过 150 MB，请使用命令行选段分析。");
      hint.textContent = "解码中…";
      const pcm = await decode(f);
      if (!file.isConnected || id !== revision) return;
      name = f.name;
      samples = pcm;
      const total = samples.length / RATE,
        values = peaks(samples);
      hint.textContent = `${name} · ${time(total)} · 拖动波形或输入起止秒数选段`;
      preview.src = URL.createObjectURL(f);
      from.value = 0;
      to.value = Math.min(total, 3600);
      to.max = from.max = total;
      $("#clip").hidden = false;
      submit.disabled = false;
      const redraw = () =>
        draw(canvas, values, total, [], preview.currentTime, [from.valueAsNumber, to.valueAsNumber]);
      const pos = (e) => Math.max(0, Math.min(total, (total * e.offsetX) / canvas.clientWidth));
      let anchor;
      canvas.onpointerdown = (e) => {
        anchor = pos(e);
        canvas.setPointerCapture(e.pointerId);
        preview.currentTime = anchor;
      };
      canvas.onpointermove = (e) => {
        if (anchor == null || Math.abs(pos(e) - anchor) < 0.05) return;
        from.value = Math.min(pos(e), anchor).toFixed(2);
        to.value = Math.min(total, Number(Math.max(pos(e), anchor).toFixed(2)));
        redraw();
      };
      canvas.onpointercancel = canvas.onpointerup = () => {
        anchor = null;
      };
      from.oninput = () => {
        if (from.validity.valid) preview.currentTime = from.valueAsNumber;
        redraw();
      };
      to.oninput = redraw;
      preview.ontimeupdate = () => {
        if (preview.currentTime >= to.valueAsNumber && !preview.paused) preview.pause();
        redraw();
      };
      preview.onplay = () => {
        if (preview.currentTime < from.valueAsNumber || preview.currentTime >= to.valueAsNumber)
          preview.currentTime = from.valueAsNumber;
      };
      redraw();
    } catch (e) {
      if (file.isConnected && id === revision) hint.textContent = e.message;
    }
  }
  file.onchange = () => select(file.files[0]);
  $(".drop").ondragover = (e) => e.preventDefault();
  $(".drop").ondrop = (e) => {
    e.preventDefault();
    if (e.dataTransfer.files.length) {
      file.value = "";
      select(e.dataTransfer.files[0]);
    }
  };
};

async function run(task) {
  if (busy) return;
  const live = !task.samples;
  busy = true;
  controller = new AbortController();
  notify();
  audio.pause();
  $("#stop").innerHTML = bareIcon("stop") + "取消启动";
  $("#stop").disabled = false;
  refreshButtons();
  let timer,
    started = false,
    failed = false;
  const chunks = [];
  try {
    const result = await analyze({
      samples: task.samples,
      maxSeconds: live ? task.minutes * 60 : 3600,
      signal: controller.signal,
      onStart() {
        started = true;
        startGroup();
        demo = false;
        releaseAudio();
        duration = 0;
        data = [];
        offset = task.offset || 0;
        $("#sessionTitle").textContent = title = task.name;
        $("#filter").value = "";
        $("#stop").innerHTML = bareIcon("stop") + (live ? "停止监听" : "停止分析");
        $("#badge").textContent = live ? "录音中" : "分析中";
        showReport(empty);
        timeline();
        if (live) timer = setTimeout(() => controller.abort(), task.minutes * 60000);
      },
      onProgress(seconds, partial, chunk) {
        if (live) chunks.push(chunk);
        duration = seconds;
        data.push(...peaks(chunk));
        $("#badge").textContent = live
          ? "录音中"
          : `分析中 ${Math.round(((seconds * RATE) / task.samples.length) * 100)}%`;
        if (partial) showReport(partial);
        timeline();
      },
    });
    showReport(result);
  } catch (e) {
    failed = true;
    if (e.name !== "AbortError") notify(e.message);
  } finally {
    clearTimeout(timer);
    busy = false;
    if (started) {
      const length = Math.round(duration * RATE);
      const pcm = live ? new Float32Array(length) : task.samples.subarray(0, length);
      let index = 0;
      for (const chunk of chunks) {
        pcm.set(chunk, index);
        index += chunk.length;
      }
      playback(pcm);
      $("#badge").textContent = failed
        ? "已中断"
        : controller.signal.aborted && !live
          ? "部分结果"
          : "已完成";
      renderTurns();
    }
    refreshButtons();
  }
}
$("#stop").onclick = () => {
  $("#stop").disabled = true;
  controller?.abort();
};
window.addEventListener("pagehide", () => {
  controller?.abort();
  cancelSchedule();
});
ready().catch((e) => notify(e.message));
example().catch((e) => notify(e.message));

const trials = {
  meeting: "上周客服收到了三十条投诉。上个星期一共收到30条客户投诉。其中有12条是关于发货的。因此我建议先核查发货记录。",
  paraphrase: "本周新增了三百名用户。换句话说，这周新用户有三百人。我建议先回访这些用户。嗯，挺好的。",
  decision:
    "我建议周五发布新版。我们的建议是星期五上线新版本。我们决定周五发布新版。周五已经发布了新版。",
  number: "咖啡用九十度的水。浸泡需要九十秒。泡一分半就够了。浸泡时间改成两分钟。",
  reasoning: "我们订单减少是因为价格太高。订单下降的原因是定价过高。订单减少是因为广告投放不足。",
  support:
    "昨天有四十名乘客没能上车。因此我建议增加班次。公交车晚点是因为道路施工。我建议在车站安装电子屏。",
};
$("#tryText").onclick = () => {
  if (!semanticReady) return modelInfo();
  modal(
    "文本试算",
    `<p>输入一段中文发言和实际讲话时长。结果仅在此处显示，不改变当前会话。${local ? "" : "文字将交给当前服务器处理，请勿输入敏感信息。"}</p>
    <div class="examples" role="group" aria-label="试算样例">
      <button type="button" data-example="paraphrase" aria-pressed="true">同义复述</button>
      <button type="button" data-example="meeting" aria-pressed="false">会议复盘</button>
      <button type="button" data-example="decision" aria-pressed="false">建议与决定</button>
      <button type="button" data-example="number" aria-pressed="false">数字与单位</button>
      <button type="button" data-example="reasoning" aria-pressed="false">因果判断</button>
      ${report.overall.semantic?.support_counts ? '<button type="button" data-example="support" aria-pressed="false">观点依据</button>' : ""}
    </div>
    <label>转写文本<textarea id="trial" rows="3" maxlength="2000" required></textarea></label>
    <label>讲话时长（秒）<input id="trialTime" type="number" min="1" max="3600" step="any" value="15" required></label>
    <div id="textResults" role="status"></div>`,
    "试算",
    async () => {
      const target = $("#textResults");
      const text = $("#trial").value.trim();
      if (!text) throw new Error("请输入发言。");
      const end = $("#trialTime").valueAsNumber;
      const temp = await calculate([{ speaker: 1, start: 0, end, text }]);
      if (
        !target.isConnected ||
        text !== $("#trial").value.trim() ||
        end !== $("#trialTime").valueAsNumber
      )
        return false;
      const s = temp.overall.semantic;
      if (!s) throw new Error("请先下载语义模型。");
      target.innerHTML = `<strong>语义密度 ${s.score ?? "—"} · ${s.grade} ${temp.overall.low_sample ? "（短样本）" : ""}</strong>${metrics(s)}`;
      target.append(sentences(temp.segments[0].semantic.items, origins(temp)));
      $("#error").hidden = true;
      $("#return").textContent = "关闭";
      target.scrollIntoView({ block: "nearest" });
      return false;
    },
  );
  const field = $("#trial");
  const presets = dialog.querySelectorAll("[data-example]");
  const clear = () => {
    $("#textResults").replaceChildren();
    $("#error").hidden = true;
    for (const button of presets)
      button.setAttribute("aria-pressed", String(trials[button.dataset.example] === field.value));
  };
  field.value = trials.paraphrase;
  field.oninput = $("#trialTime").oninput = clear;
  for (const button of presets) {
    button.onclick = () => {
      field.value = trials[button.dataset.example];
      clear();
    };
  }
};
