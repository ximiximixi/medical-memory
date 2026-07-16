"use strict";

const storedAnswerMode = window.localStorage.getItem("graphAgent.answerMode");
const state = {
  conversations: [], currentId: null, busy: false,
  latestEvidence: [], latestMemoryHits: [], graphView: null,
  answerMode: ["memory_augmented", "strict_knowledge"].includes(storedAnswerMode) ? storedAnswerMode : "memory_augmented",
};

const $ = (selector) => document.querySelector(selector);
const elements = {
  conversationList: $("#conversationList"), messageList: $("#messageList"),
  emptyState: $("#emptyState"), title: $("#currentConversationTitle"),
  input: $("#messageInput"), composer: $("#composer"), send: $("#sendBtn"),
  answerMode: $("#answerMode"),
  evidenceList: $("#evidenceList"), evidenceSummary: $("#evidenceSummary"),
  knowledgeStatus: $("#knowledgeStatus"), memorySection: $("#memoryHitSection"),
  memoryList: $("#memoryHitList"), serviceStatus: $("#serviceStatus"),
  toast: $("#toast"), dialog: $("#confirmDialog"),
  dialogTitle: $("#dialogTitle"), dialogMessage: $("#dialogMessage"),
  inspectorToggle: $("#inspectorToggleBtn"), inspectorBackdrop: $("#inspectorBackdrop"),
};

async function api(path, options = {}) {
  const response = await fetch(path, {
    headers: {"Content-Type": "application/json", ...(options.headers || {})},
    ...options,
  });
  if (!response.ok) {
    let message = `请求失败 (${response.status})`;
    try { message = (await response.json()).detail || message; } catch (_) { /* no body */ }
    throw new Error(message);
  }
  return response.status === 204 ? null : response.json();
}

function escapeText(value) { return String(value ?? ""); }
function formatTime(value) {
  if (!value) return "刚刚";
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? "刚刚" : date.toLocaleString("zh-CN", {month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit"});
}
function compactNumber(value) { return Number(value || 0).toLocaleString("zh-CN"); }
function showToast(message) {
  elements.toast.textContent = message;
  elements.toast.classList.add("show");
  window.clearTimeout(showToast.timer);
  showToast.timer = window.setTimeout(() => elements.toast.classList.remove("show"), 2600);
}
function confirmAction(title, message) {
  elements.dialogTitle.textContent = title;
  elements.dialogMessage.textContent = message;
  elements.dialog.showModal();
  return new Promise((resolve) => {
    const close = () => { elements.dialog.removeEventListener("close", close); resolve(elements.dialog.returnValue === "confirm"); };
    elements.dialog.addEventListener("close", close);
  });
}

async function loadHealth() {
  try {
    await api("/api/health");
    elements.serviceStatus.className = "service-status online";
    elements.serviceStatus.innerHTML = "<i></i>服务正常";
  } catch (error) {
    elements.serviceStatus.className = "service-status offline";
    elements.serviceStatus.innerHTML = "<i></i>连接失败";
    showToast(error.message);
  }
}

async function loadStats() {
  const stats = await api("/api/memory/stats");
  $("#knowledgeNodeCount").textContent = compactNumber(stats.knowledge_nodes);
  $("#knowledgeEdgeCount").textContent = compactNumber(stats.knowledge_edges);
  $("#memoryNodeCount").textContent = compactNumber(stats.memory_nodes);
  $("#memoryEdgeCount").textContent = compactNumber(stats.memory_edges);
}

async function loadConversations(preferredId = null) {
  state.conversations = await api("/api/conversations");
  if (!state.conversations.length) {
    const created = await api("/api/conversations", {method: "POST", body: JSON.stringify({})});
    state.conversations = [created];
  }
  const nextId = preferredId && state.conversations.some((item) => item.id === preferredId)
    ? preferredId : (state.currentId && state.conversations.some((item) => item.id === state.currentId) ? state.currentId : state.conversations[0].id);
  renderConversations();
  await selectConversation(nextId);
}

function renderConversations() {
  elements.conversationList.replaceChildren();
  for (const conversation of state.conversations) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = `conversation-item${conversation.id === state.currentId ? " active" : ""}`;
    const title = document.createElement("strong");
    title.textContent = conversation.title;
    const meta = document.createElement("span");
    meta.textContent = `${Math.ceil((conversation.turn_count || 0) / 2)} 轮 · ${formatTime(conversation.updated_at)}`;
    button.append(title, meta);
    button.addEventListener("click", () => selectConversation(conversation.id));
    elements.conversationList.append(button);
  }
}

async function selectConversation(id) {
  if (!id || state.busy) return;
  state.currentId = id;
  const conversation = state.conversations.find((item) => item.id === id);
  elements.title.textContent = conversation?.title || "对话";
  renderConversations();
  const turns = await api(`/api/conversations/${encodeURIComponent(id)}/turns`);
  renderTurns(turns);
}

function renderTurns(turns) {
  elements.messageList.replaceChildren();
  if (!turns.length) {
    elements.messageList.append(elements.emptyState);
    elements.emptyState.classList.remove("hidden");
    resetInspector();
    return;
  }
  for (const turn of turns) appendMessage(turn.role, turn.content, {createdAt: turn.created_at, status: turn.knowledge_status, evidence: turn.evidence || [], mode: turn.answer_mode});
  elements.messageList.scrollTop = elements.messageList.scrollHeight;
  const lastAssistant = [...turns].reverse().find((turn) => turn.role === "assistant");
  if (lastAssistant?.evidence?.length) renderEvidence(lastAssistant.evidence, [], null);
}

function appendMessage(role, content, metadata = {}) {
  const article = document.createElement("article");
  article.className = `message ${role}`;
  if (metadata.pending) article.id = "pendingMessage";
  const meta = document.createElement("div");
  meta.className = "message-meta";
  meta.textContent = `${role === "user" ? "你" : "Graph Agent"} · ${formatTime(metadata.createdAt)}`;
  const bubble = document.createElement("div");
  bubble.className = "message-bubble";
  if (metadata.pending) {
    bubble.innerHTML = '<span class="typing"><i></i><i></i><i></i></span>';
  } else {
    bubble.textContent = escapeText(content);
  }
  article.append(meta, bubble);
  if (role === "assistant" && !metadata.pending && (metadata.status || metadata.mode || metadata.evidence?.length)) {
    const badges = document.createElement("div");
    badges.className = "answer-badges";
    if (metadata.status) { const status = document.createElement("span"); status.textContent = statusLabel(metadata.status); badges.append(status); }
    if (metadata.mode) { const mode = document.createElement("span"); mode.textContent = modeLabel(metadata.mode); badges.append(mode); }
    if (metadata.evidence?.length) { const evidence = document.createElement("span"); evidence.textContent = `${metadata.evidence.length} 条证据`; badges.append(evidence); }
    article.append(badges);
  }
  elements.messageList.append(article);
  elements.messageList.scrollTop = elements.messageList.scrollHeight;
}

function statusLabel(status) {
  return ({supported: "证据充分", partial: "部分支持", unsupported: "知识不足", conflicted: "证据冲突"})[status] || "已回答";
}
function modeLabel(mode) {
  return mode === "strict_knowledge" ? "严格知识" : "记忆增强";
}
function resetInspector() {
  elements.evidenceSummary.textContent = "发送问题后，这里会显示真正进入 GraphRAG 上下文的实体、关系、来源和社区报告。";
  elements.knowledgeStatus.className = "knowledge-status neutral";
  elements.knowledgeStatus.innerHTML = "<i></i><span>等待检索</span>";
  elements.memorySection.classList.add("hidden");
  elements.evidenceList.innerHTML = '<div class="inspector-placeholder"><span>◎</span><p>证据将在回答完成后出现</p></div>';
}

function renderEvidence(evidence, memoryHits, knowledgeStatus) {
  state.latestEvidence = evidence;
  state.latestMemoryHits = memoryHits;
  if (knowledgeStatus) {
    elements.knowledgeStatus.className = `knowledge-status ${knowledgeStatus}`;
    elements.knowledgeStatus.innerHTML = `<i></i><span>${statusLabel(knowledgeStatus)}</span>`;
  }
  elements.evidenceSummary.textContent = evidence.length
    ? `本轮共有 ${evidence.length} 条实际入模证据。点击卡片查看证据摘要。`
    : "本轮没有检索到足够证据，问题已作为未解决记忆保存。";
  elements.memoryList.replaceChildren();
  elements.memorySection.classList.toggle("hidden", !memoryHits.length);
  memoryHits.forEach((hit) => {
    const card = document.createElement("div"); card.className = "memory-hit";
    const title = document.createElement("strong"); title.textContent = `${hit.conversation_title}${hit.score == null ? "" : ` · ${(hit.score * 100).toFixed(0)}%`}`;
    const text = document.createElement("p"); text.textContent = hit.text;
    card.append(title, text); elements.memoryList.append(card);
  });
  elements.evidenceList.replaceChildren();
  if (!evidence.length) {
    elements.evidenceList.innerHTML = '<div class="inspector-placeholder"><span>?</span><p>已进入未解决问题队列</p></div>';
    return;
  }
  evidence.forEach((item) => {
    const card = document.createElement("article"); card.className = "evidence-card";
    const toggle = document.createElement("button"); toggle.type = "button";
    const kind = document.createElement("span"); kind.className = "evidence-kind"; kind.textContent = item.kind;
    const title = document.createElement("span"); title.className = "evidence-title"; title.textContent = item.title;
    const arrow = document.createElement("span"); arrow.className = "evidence-arrow"; arrow.textContent = "›";
    const body = document.createElement("div"); body.className = "evidence-body"; body.textContent = item.snippet;
    toggle.append(kind, title, arrow); toggle.addEventListener("click", () => card.classList.toggle("open"));
    card.append(toggle, body); elements.evidenceList.append(card);
  });
}

async function sendMessage(message) {
  if (!message.trim() || state.busy || !state.currentId) return;
  state.busy = true; elements.send.disabled = true; elements.input.value = ""; resizeInput();
  if (document.contains(elements.emptyState)) elements.emptyState.remove();
  appendMessage("user", message);
  appendMessage("assistant", "", {pending: true});
  try {
    const result = await api("/api/chat", {method: "POST", body: JSON.stringify({conversation_id: state.currentId, message, mode: state.answerMode})});
    $("#pendingMessage")?.remove();
    appendMessage("assistant", result.answer, {status: result.knowledge_status, evidence: result.evidence, mode: result.answer_mode});
    renderEvidence(result.evidence, result.memory_hits, result.knowledge_status);
    if (result.unresolved_question_id) showToast("知识不足：问题已加入图记忆待补充");
    await Promise.all([
      refreshConversationListOnly(),
      loadStats(),
      refreshGraphIfInitialized(),
    ]);
  } catch (error) {
    $("#pendingMessage")?.remove();
    appendMessage("assistant", `请求失败：${error.message}`);
    showToast(error.message);
  } finally {
    state.busy = false; elements.send.disabled = false; elements.input.focus();
  }
}

async function refreshConversationListOnly() {
  state.conversations = await api("/api/conversations");
  const conversation = state.conversations.find((item) => item.id === state.currentId);
  if (conversation) elements.title.textContent = conversation.title;
  renderConversations();
}

function resizeInput() { elements.input.style.height = "auto"; elements.input.style.height = `${Math.min(elements.input.scrollHeight, 160)}px`; }

function setInspectorOpen(open) {
  document.body.classList.toggle("inspector-open", open);
  elements.inspectorToggle.setAttribute("aria-expanded", String(open));
}

class MemoryGraphView {
  constructor(canvas, details) {
    this.canvas = canvas; this.ctx = canvas.getContext("2d"); this.details = details;
    this.nodes = []; this.edges = []; this.nodeById = new Map();
    this.scale = 1; this.offsetX = 0; this.offsetY = 0; this.dragNode = null; this.panning = false; this.last = null; this.iterations = 0;
    this.colors = {AgentConversation: "#78a9ff", AgentMemory: "#4ee1ad", AgentEvidence: "#f4c95d", AgentQuestion: "#ff766f", AgentTurn: "#7fd6ca", AgentUser: "#ffffff", GraphRAGEntity: "#c08cff"};
    this.bind();
  }
  setData(data) {
    const width = Math.max(this.canvas.clientWidth, 300), height = Math.max(this.canvas.clientHeight, 260);
    this.nodes = (data.nodes || []).map((raw, index) => ({...raw, x: (Math.random() - .5) * width * .7, y: (Math.random() - .5) * height * .7, vx: 0, vy: 0, index, degree: 0}));
    this.nodeById = new Map(this.nodes.map((node) => [node.id, node]));
    this.edges = (data.edges || []).filter((edge) => this.nodeById.has(edge.source) && this.nodeById.has(edge.target));
    this.edges.forEach((edge) => { this.nodeById.get(edge.source).degree++; this.nodeById.get(edge.target).degree++; });
    this.iterations = 90; this.resize(); this.fit(); this.animate();
  }
  label(node) {
    const props = node.properties || {};
    return String(props.title || props.name || props.text || props.content || node.labels?.[0] || "节点").replace(/\s+/g, " ").slice(0, 22);
  }
  primaryLabel(node) { return ["GraphRAGEntity", "AgentMemory", "AgentQuestion", "AgentEvidence", "AgentConversation", "AgentTurn", "AgentUser"].find((label) => node.labels?.includes(label)) || node.labels?.[0] || "Node"; }
  color(node) { return this.colors[this.primaryLabel(node)] || "#90a49e"; }
  radius(node) { return Math.min(11, 4.2 + Math.sqrt(node.degree || 0) * 1.35); }
  resize() {
    const rect = this.canvas.getBoundingClientRect(), ratio = window.devicePixelRatio || 1;
    if (!rect.width || !rect.height) return;
    this.canvas.width = Math.round(rect.width * ratio); this.canvas.height = Math.round(rect.height * ratio);
    this.width = rect.width; this.height = rect.height; this.ratio = ratio; this.draw();
  }
  simulate() {
    const count = this.nodes.length;
    for (let i = 0; i < count; i++) {
      const a = this.nodes[i];
      for (let j = i + 1; j < count; j++) {
        const b = this.nodes[j], dx = a.x - b.x, dy = a.y - b.y, dist2 = dx * dx + dy * dy + .1;
        if (dist2 > 18000) continue;
        const force = Math.min(1.1, 150 / dist2), inv = 1 / Math.sqrt(dist2);
        a.vx += dx * inv * force; a.vy += dy * inv * force; b.vx -= dx * inv * force; b.vy -= dy * inv * force;
      }
    }
    this.edges.forEach((edge) => {
      const a = this.nodeById.get(edge.source), b = this.nodeById.get(edge.target);
      const dx = b.x - a.x, dy = b.y - a.y, distance = Math.sqrt(dx * dx + dy * dy) || 1, desired = 58;
      const pull = (distance - desired) * .0035; a.vx += dx / distance * pull; a.vy += dy / distance * pull; b.vx -= dx / distance * pull; b.vy -= dy / distance * pull;
    });
    this.nodes.forEach((node) => {
      if (node !== this.dragNode) { node.vx += -node.x * .0008; node.vy += -node.y * .0008; node.vx *= .86; node.vy *= .86; node.x += node.vx; node.y += node.vy; }
    });
  }
  animate() {
    if (this.iterations <= 0) { this.draw(); return; }
    this.simulate(); this.draw(); this.iterations--;
    requestAnimationFrame(() => this.animate());
  }
  draw() {
    if (!this.width) return;
    const ctx = this.ctx, ratio = this.ratio || 1;
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0); ctx.clearRect(0, 0, this.width, this.height);
    ctx.save(); ctx.translate(this.offsetX, this.offsetY); ctx.scale(this.scale, this.scale);
    ctx.lineWidth = .7 / this.scale; ctx.strokeStyle = "rgba(131,174,160,.22)";
    this.edges.forEach((edge) => { const a = this.nodeById.get(edge.source), b = this.nodeById.get(edge.target); ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke(); });
    this.nodes.forEach((node) => {
      const radius = this.radius(node), color = this.color(node);
      ctx.beginPath(); ctx.arc(node.x, node.y, radius, 0, Math.PI * 2); ctx.fillStyle = color; ctx.globalAlpha = .88; ctx.fill();
      ctx.globalAlpha = .22; ctx.beginPath(); ctx.arc(node.x, node.y, radius + 3, 0, Math.PI * 2); ctx.strokeStyle = color; ctx.stroke(); ctx.globalAlpha = 1;
      if (this.scale > .72 && (node.degree > 1 || node.labels?.includes("AgentConversation"))) {
        ctx.font = `${Math.max(7, 9 / this.scale)}px Inter, sans-serif`; ctx.fillStyle = "rgba(218,236,230,.76)"; ctx.fillText(this.label(node), node.x + radius + 4, node.y + 3);
      }
    });
    ctx.restore();
    if (!this.nodes.length) { ctx.fillStyle = "#668078"; ctx.font = "11px Inter, sans-serif"; ctx.textAlign = "center"; ctx.fillText("还没有图记忆，先开始一轮对话", this.width / 2, this.height / 2); ctx.textAlign = "left"; }
  }
  screenToWorld(x, y) { return {x: (x - this.offsetX) / this.scale, y: (y - this.offsetY) / this.scale}; }
  findNode(x, y) { const point = this.screenToWorld(x, y); return [...this.nodes].reverse().find((node) => Math.hypot(node.x - point.x, node.y - point.y) <= this.radius(node) + 5 / this.scale); }
  bind() {
    this.canvas.addEventListener("pointerdown", (event) => {
      this.canvas.setPointerCapture(event.pointerId); this.last = {x: event.offsetX, y: event.offsetY}; this.dragNode = this.findNode(event.offsetX, event.offsetY); this.panning = !this.dragNode;
    });
    this.canvas.addEventListener("pointermove", (event) => {
      if (!this.last) return;
      if (this.dragNode) { const point = this.screenToWorld(event.offsetX, event.offsetY); this.dragNode.x = point.x; this.dragNode.y = point.y; this.dragNode.vx = 0; this.dragNode.vy = 0; }
      else if (this.panning) { this.offsetX += event.offsetX - this.last.x; this.offsetY += event.offsetY - this.last.y; }
      this.last = {x: event.offsetX, y: event.offsetY}; this.draw();
    });
    this.canvas.addEventListener("pointerup", (event) => {
      const moved = this.last && Math.hypot(event.offsetX - this.last.x, event.offsetY - this.last.y) < 3;
      const node = this.findNode(event.offsetX, event.offsetY); if (node && (this.dragNode || moved)) this.showDetails(node);
      this.dragNode = null; this.panning = false; this.last = null;
    });
    this.canvas.addEventListener("wheel", (event) => {
      event.preventDefault(); const before = this.screenToWorld(event.offsetX, event.offsetY); const factor = event.deltaY < 0 ? 1.12 : .89;
      this.scale = Math.max(.16, Math.min(4, this.scale * factor)); this.offsetX = event.offsetX - before.x * this.scale; this.offsetY = event.offsetY - before.y * this.scale; this.draw();
    }, {passive: false});
    window.addEventListener("resize", () => this.resize());
  }
  fit() {
    if (!this.nodes.length || !this.width) { this.scale = 1; this.offsetX = this.width / 2; this.offsetY = this.height / 2; this.draw(); return; }
    const xs = this.nodes.map((node) => node.x), ys = this.nodes.map((node) => node.y);
    const minX = Math.min(...xs), maxX = Math.max(...xs), minY = Math.min(...ys), maxY = Math.max(...ys);
    this.scale = Math.max(.18, Math.min(1.8, Math.min((this.width - 50) / Math.max(80, maxX - minX), (this.height - 50) / Math.max(80, maxY - minY))));
    this.offsetX = this.width / 2 - ((minX + maxX) / 2) * this.scale; this.offsetY = this.height / 2 - ((minY + maxY) / 2) * this.scale; this.draw();
  }
  showDetails(node) {
    const props = Object.entries(node.properties || {}).filter(([key]) => key !== "embedding").slice(0, 12);
    this.details.replaceChildren(); const header = document.createElement("header"), title = document.createElement("strong"), close = document.createElement("button");
    title.textContent = `${this.primaryLabel(node)} · ${this.label(node)}`; close.textContent = "关闭"; close.addEventListener("click", () => this.details.classList.add("hidden")); header.append(title, close);
    const list = document.createElement("dl"); props.forEach(([key, value]) => { const dt = document.createElement("dt"), dd = document.createElement("dd"); dt.textContent = key; dd.textContent = typeof value === "object" ? JSON.stringify(value) : String(value); list.append(dt, dd); });
    this.details.append(header, list); this.details.classList.remove("hidden");
  }
}

async function loadGraph() {
  const loading = $("#graphLoading"); loading.classList.remove("hidden");
  try {
    const data = await api(`/api/memory/graph?limit=${encodeURIComponent($("#graphLimit").value)}`);
    if (!state.graphView) state.graphView = new MemoryGraphView($("#memoryGraph"), $("#nodeDetails"));
    state.graphView.setData(data);
  } catch (error) { showToast(error.message); }
  finally { loading.classList.add("hidden"); }
}

async function refreshGraphIfInitialized() {
  // Opening the graph tab performs its own first load. Once initialized,
  // every memory mutation refreshes it automatically in the background.
  if (state.graphView) await loadGraph();
}

elements.composer.addEventListener("submit", (event) => { event.preventDefault(); const message = elements.input.value; sendMessage(message); });
elements.answerMode.value = state.answerMode;
elements.answerMode.addEventListener("change", () => {
  state.answerMode = elements.answerMode.value;
  window.localStorage.setItem("graphAgent.answerMode", state.answerMode);
  showToast(state.answerMode === "strict_knowledge" ? "已切换为严格知识模式" : "已切换为记忆增强模式");
});
elements.input.addEventListener("input", resizeInput);
elements.input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) { event.preventDefault(); elements.composer.requestSubmit(); }
});
document.querySelectorAll(".suggestions button").forEach((button) => button.addEventListener("click", () => { elements.input.value = button.textContent; resizeInput(); elements.input.focus(); }));

$("#newConversationBtn").addEventListener("click", async () => {
  try {
    const created = await api("/api/conversations", {method: "POST", body: JSON.stringify({})});
    await Promise.all([loadConversations(created.id), loadStats(), refreshGraphIfInitialized()]);
    elements.input.focus();
  }
  catch (error) { showToast(error.message); }
});
$("#deleteConversationBtn").addEventListener("click", async () => {
  if (!state.currentId || !(await confirmAction("删除当前对话", "该对话及它产生的记忆、证据会被删除，其他对话和知识图谱不受影响。"))) return;
  try {
    await api(`/api/conversations/${encodeURIComponent(state.currentId)}`, {method: "DELETE"});
    state.currentId = null;
    await Promise.all([loadConversations(), loadStats(), refreshGraphIfInitialized()]);
    showToast("当前对话已删除，图记忆已刷新");
  }
  catch (error) { showToast(error.message); }
});
$("#resetMemoryBtn").addEventListener("click", async () => {
  if (!(await confirmAction("重置全部 Agent 记忆", "这会清除所有对话、问答记忆和未解决问题。现有 2715 个 GraphRAG 知识实体及其关系会完整保留。"))) return;
  try {
    const result = await api("/api/memory/reset", {method: "POST", body: JSON.stringify({confirm: true})});
    state.currentId = null;
    await Promise.all([loadConversations(), loadStats(), refreshGraphIfInitialized()]);
    showToast(`已清除 ${result.deleted_agent_nodes} 个记忆节点，图记忆已刷新`);
  } catch (error) { showToast(error.message); }
});
$("#refreshStatsBtn").addEventListener("click", () => loadStats().catch((error) => showToast(error.message)));
elements.inspectorToggle.addEventListener("click", () => setInspectorOpen(!document.body.classList.contains("inspector-open")));
elements.inspectorBackdrop.addEventListener("click", () => setInspectorOpen(false));
document.addEventListener("keydown", (event) => { if (event.key === "Escape") setInspectorOpen(false); });
window.addEventListener("resize", () => { if (window.innerWidth > 900) setInspectorOpen(false); });

document.querySelectorAll(".tab").forEach((tab) => tab.addEventListener("click", async () => {
  document.querySelectorAll(".tab").forEach((item) => item.classList.toggle("active", item === tab));
  document.querySelectorAll(".tab-content").forEach((content) => content.classList.remove("active"));
  $(`#${tab.dataset.tab}Tab`).classList.add("active");
  if (tab.dataset.tab === "graph") { await loadGraph(); window.setTimeout(() => state.graphView?.resize(), 40); }
}));
$("#refreshGraphBtn").addEventListener("click", loadGraph);
$("#fitGraphBtn").addEventListener("click", () => state.graphView?.fit());
$("#graphLimit").addEventListener("change", loadGraph);

async function initialize() {
  try {
    await Promise.all([loadHealth(), loadStats()]);
    await loadConversations();
    elements.input.focus();
  } catch (error) {
    elements.serviceStatus.className = "service-status offline";
    elements.serviceStatus.innerHTML = "<i></i>初始化失败";
    showToast(error.message);
  }
}

initialize();
