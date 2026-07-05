const API = "";

const thread = document.getElementById("thread");
const empty = document.getElementById("empty");
const form = document.getElementById("composer");
const input = document.getElementById("input");
const askBtn = document.getElementById("askBtn");
const statusEl = document.getElementById("status");
const statusText = document.getElementById("statusText");

let msgCounter = 0;

// --- session (so the backend agent can remember this conversation) -------
function getSessionId() {
  let sid = localStorage.getItem("habeas_session");
  if (!sid) {
    sid = "s-" + Math.random().toString(36).slice(2) + Date.now().toString(36);
    localStorage.setItem("habeas_session", sid);
  }
  return sid;
}
let SESSION_ID = getSessionId();

// --- voice ---------------------------------------------------------------
let voiceCfg = { enabled: true, tts: true, stt: true };
let speakOn = localStorage.getItem("habeas_speak") === "1";

function speak(text) {
  if (!speakOn || !voiceCfg.tts || !("speechSynthesis" in window)) return;
  // strip citation markers like [1] so they aren't read out as "bracket one"
  const clean = String(text || "").replace(/\[(\d+)\]/g, "").replace(/\s+/g, " ").trim();
  if (!clean) return;
  window.speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance(clean);
  u.rate = 1.02;
  u.pitch = 1.0;
  window.speechSynthesis.speak(u);
}

function esc(s) {
  const d = document.createElement("div");
  d.textContent = s ?? "";
  return d.innerHTML;
}

function renderAnswer(text, msgId) {
  const withCites = esc(text).replace(/\[(\d+)\]/g, (_, n) =>
    `<span class="cite" data-msg="${msgId}" data-n="${n}" role="button" tabindex="0" title="Jump to authority ${n}">${n}</span>`
  );
  return withCites
    .split(/\n{2,}/)
    .map((p) => `<p>${p.replace(/\n/g, "<br>")}</p>`)
    .join("");
}

function scrollBottom() {
  window.scrollTo({ top: document.body.scrollHeight, behavior: "smooth" });
}

async function loadStatus() {
  try {
    const r = await fetch(`${API}/api/stats`);
    const s = await r.json();
    statusEl.classList.remove("status--gen", "status--live", "status--err");
    if (!s.ready) {
      statusText.textContent = "LM Studio / Qdrant not ready";
      statusEl.classList.add("status--err");
      statusEl.title = s.error || "Not ready";
      return;
    }
    statusText.textContent = `${s.chunks} chunks · ${s.llm_model}`;
    statusEl.classList.add("status--gen");
    const rem = s.budget ? ` · budget ${Math.round((s.budget.remaining/1e6))}M left` : "";
    statusEl.title = `Embed: ${s.embed_model} (${s.dim}d) · Qdrant: ${s.qdrant}${rem}`;
    if (s.voice) {
      voiceCfg = s.voice;
      applyVoiceUi();
    }
  } catch {
    statusText.textContent = "backend offline";
    statusEl.classList.add("status--err");
  }
}

async function ask(question) {
  question = question.trim();
  if (!question) return;
  if (empty && empty.parentNode) empty.remove();

  const msgId = `m${++msgCounter}`;

  const userEl = document.createElement("section");
  userEl.className = "msg msg--user";
  userEl.innerHTML = `<div class="msg__q">${esc(question)}</div>`;
  thread.appendChild(userEl);

  const botEl = document.createElement("section");
  botEl.className = "msg msg--bot";
  botEl.innerHTML = `<div class="thinking"><span></span><span></span><span></span></div>`;
  thread.appendChild(botEl);
  scrollBottom();

  input.value = "";
  autosize();
  askBtn.disabled = true;

  try {
    const r = await fetch(`${API}/api/query`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, session_id: SESSION_ID }),
    });
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    const data = await r.json();
    renderBot(botEl, msgId, data);
    speak(data.answer);
  } catch (err) {
    botEl.innerHTML = `<div class="answer"><p>Couldn't reach the backend (${esc(
      err.message
    )}). Make sure the server is running, then try again.</p></div>`;
  } finally {
    askBtn.disabled = false;
    loadStatus();
    scrollBottom();
  }
}

function renderBot(botEl, msgId, data) {
  let badge = "";
  if (data.used_followup && data.rewritten_query) {
    badge = `<div class="agentbar" title="Your question referred to the conversation, so it was rewritten before searching the vector database">↳ follow-up understood as: <em>${esc(data.rewritten_query)}</em></div>`;
  } else if (data.skill && data.skill !== "general_qa") {
    badge = `<div class="agentbar">skill · ${esc(data.skill)}</div>`;
  }
  let html = badge + `<div class="answer">${renderAnswer(data.answer, msgId)}</div>`;
  if (data.sources && data.sources.length) {
    html += `<div class="authorities"><div class="authorities__label">Authorities relied on</div>`;
    for (const s of data.sources) {
      const pct = Math.max(6, Math.min(100, Math.round(s.score * 100)));
      html += `
        <article class="source" id="${msgId}-s${s.n}">
          <div class="source__head">
            <span class="source__n">${s.n}</span>
            <span class="source__title">${esc(s.title)}</span>
            <span class="source__section">${esc(s.section)}</span>
            <span class="source__meter">
              <span class="source__bar"><span class="source__fill" style="width:${pct}%"></span></span>
              ${s.score.toFixed(2)}
            </span>
          </div>
          <p class="source__text">${esc(s.text)}</p>
        </article>`;
    }
    html += `</div>`;
  }
  botEl.innerHTML = html;
}

thread.addEventListener("click", (e) => {
  const chip = e.target.closest(".cite");
  if (chip) jumpToSource(chip.dataset.msg, chip.dataset.n);
});
thread.addEventListener("keydown", (e) => {
  const chip = e.target.closest(".cite");
  if (chip && (e.key === "Enter" || e.key === " ")) {
    e.preventDefault();
    jumpToSource(chip.dataset.msg, chip.dataset.n);
  }
});
function jumpToSource(msgId, n) {
  const el = document.getElementById(`${msgId}-s${n}`);
  if (!el) return;
  el.scrollIntoView({ behavior: "smooth", block: "center" });
  el.classList.remove("is-flash");
  void el.offsetWidth;
  el.classList.add("is-flash");
}

function autosize() {
  input.style.height = "auto";
  input.style.height = Math.min(input.scrollHeight, 180) + "px";
}
input.addEventListener("input", autosize);
input.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    ask(input.value);
  }
});
form.addEventListener("submit", (e) => {
  e.preventDefault();
  ask(input.value);
});
document.getElementById("examples").addEventListener("click", (e) => {
  const chip = e.target.closest(".chip");
  if (chip) ask(chip.textContent);
});

const drawer = document.getElementById("drawer");
const openDrawer = () => {
  drawer.hidden = false;
  document.getElementById("docTitle").focus();
};
const closeDrawer = () => {
  drawer.hidden = true;
  document.getElementById("drawerFeedback").textContent = "";
};
document.getElementById("addBtn").addEventListener("click", openDrawer);
document.getElementById("closeDrawer").addEventListener("click", closeDrawer);
document.getElementById("scrim").addEventListener("click", closeDrawer);
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && !drawer.hidden) closeDrawer();
});

document.getElementById("saveDoc").addEventListener("click", async () => {
  const title = document.getElementById("docTitle").value.trim();
  const section = document.getElementById("docSection").value.trim();
  const text = document.getElementById("docText").value.trim();
  const fb = document.getElementById("drawerFeedback");
  if (!title || !text) {
    fb.textContent = "Title and text are both required.";
    return;
  }
  fb.textContent = "Embedding and indexing…";
  try {
    const r = await fetch(`${API}/api/ingest`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title, section, text }),
    });
    if (!r.ok) throw new Error(await r.text());
    const d = await r.json();
    fb.textContent = `Added ${d.added_chunks} chunk(s). Database now holds ${d.total_chunks}.`;
    document.getElementById("docTitle").value = "";
    document.getElementById("docSection").value = "";
    document.getElementById("docText").value = "";
    loadStatus();
  } catch (err) {
    fb.textContent = "Failed to add — is LM Studio running?";
  }
});

document.getElementById("resetBtn").addEventListener("click", async () => {
  const fb = document.getElementById("drawerFeedback");
  fb.textContent = "Resetting…";
  try {
    const r = await fetch(`${API}/api/reset`, { method: "POST" });
    const d = await r.json();
    fb.textContent = `Reset to samples (${d.total_chunks} chunks).`;
    loadStatus();
  } catch {
    fb.textContent = "Reset failed.";
  }
});

// --- voice UI: speak toggle + mic (STT) ----------------------------------
const speakToggle = document.getElementById("speakToggle");
const micBtn = document.getElementById("micBtn");
const newConvBtn = document.getElementById("newConvBtn");

function applyVoiceUi() {
  const ttsOk = voiceCfg.enabled && voiceCfg.tts && "speechSynthesis" in window;
  const sttOk = voiceCfg.enabled && voiceCfg.stt &&
    ("webkitSpeechRecognition" in window || "SpeechRecognition" in window);
  if (speakToggle) {
    speakToggle.style.display = ttsOk ? "" : "none";
    speakToggle.setAttribute("aria-pressed", String(speakOn));
    speakToggle.classList.toggle("is-on", speakOn);
    speakToggle.textContent = speakOn ? "🔊 Speaking" : "🔇 Speak";
  }
  if (micBtn) micBtn.style.display = sttOk ? "" : "none";
}

if (speakToggle) {
  speakToggle.addEventListener("click", () => {
    speakOn = !speakOn;
    localStorage.setItem("habeas_speak", speakOn ? "1" : "0");
    if (!speakOn && "speechSynthesis" in window) window.speechSynthesis.cancel();
    applyVoiceUi();
  });
}

// Speech-to-text using the Web Speech API (fully in the browser).
let recognition = null;
let listening = false;
function setupRecognition() {
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SR) return null;
  const rec = new SR();
  rec.lang = "en-IN";
  rec.interimResults = true;
  rec.continuous = false;
  rec.onresult = (e) => {
    let txt = "";
    for (let i = 0; i < e.results.length; i++) txt += e.results[i][0].transcript;
    input.value = txt;
    autosize();
  };
  rec.onend = () => {
    listening = false;
    micBtn.classList.remove("is-live");
    if (input.value.trim()) ask(input.value);
  };
  rec.onerror = () => {
    listening = false;
    micBtn.classList.remove("is-live");
  };
  return rec;
}
if (micBtn) {
  micBtn.addEventListener("click", () => {
    if (!recognition) recognition = setupRecognition();
    if (!recognition) return;
    if (listening) {
      recognition.stop();
      return;
    }
    input.value = "";
    listening = true;
    micBtn.classList.add("is-live");
    try { recognition.start(); } catch { listening = false; micBtn.classList.remove("is-live"); }
  });
}

// --- new conversation: clear server-side memory for this session ---------
if (newConvBtn) {
  newConvBtn.addEventListener("click", async () => {
    try {
      await fetch(`${API}/api/session/clear`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: "clear", session_id: SESSION_ID }),
      });
    } catch {}
    localStorage.removeItem("habeas_session");
    SESSION_ID = getSessionId();
    thread.querySelectorAll(".msg").forEach((m) => m.remove());
  });
}

applyVoiceUi();
loadStatus();
