/* Phase 6 chat shell — dependency-free, text-only rendering. */

const API = Object.freeze({
  chat: "/api/chat",
  examples: "/api/examples",
  sources: "/api/sources",
});

const MAX_CHARS = 500;
const REQUEST_TIMEOUT_MS = 60_000;

const REFUSAL_LABELS = Object.freeze({
  pii: "Personal data not accepted",
  advice: "Facts only — no advice",
  performance: "Returns not provided",
  out_of_scope: "Outside my sources",
  not_in_sources: "Not in my sources",
});

const state = {
  busy: false,
  lastQuery: null,
  allowlist: new Set(),
  sourcesLoaded: false,
  sourcesPromise: null,
};

const els = {
  transcript: document.getElementById("transcript"),
  welcome: document.getElementById("welcome"),
  examples: document.getElementById("examples"),
  form: document.getElementById("composer"),
  message: document.getElementById("message"),
  send: document.getElementById("send"),
  errorHint: document.getElementById("error-hint"),
  sourcesToggle: document.getElementById("sources-toggle"),
  sourcesPanel: document.getElementById("sources-panel"),
  sourcesList: document.getElementById("sources-list"),
  sourcesClose: document.getElementById("sources-close"),
};

/* DOM helpers ------------------------------------------------------------- */

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function clear(node) {
  node.replaceChildren();
}

function formatDate(value) {
  if (typeof value !== "string" || !value) return "date unavailable";
  return value;
}

function refusalLabel(reason) {
  return REFUSAL_LABELS[reason] || "Outside my sources";
}

function scrollToEnd() {
  els.transcript.scrollTop = els.transcript.scrollHeight;
}

/* Input hints ------------------------------------------------------------- */

function showHint(text) {
  els.errorHint.textContent = text;
  els.errorHint.hidden = false;
}

function hideHint() {
  els.errorHint.textContent = "";
  els.errorHint.hidden = true;
}

/* Welcome examples -------------------------------------------------------- */

function renderExamples(questions) {
  clear(els.examples);
  if (!Array.isArray(questions) || questions.length === 0) {
    els.examples.append(
      el("li", "examples-placeholder", "Example questions are unavailable right now."),
    );
    return;
  }

  for (const question of questions.slice(0, 3)) {
    const item = el("li");
    const button = el("button", "example-button", String(question));
    button.type = "button";
    button.addEventListener("click", () => {
      void ask(String(question));
    });
    item.append(button);
    els.examples.append(item);
  }
}

async function loadExamples() {
  try {
    const response = await fetch(API.examples, { headers: { Accept: "application/json" } });
    if (!response.ok) throw new Error("examples request failed");
    const data = await response.json();
    renderExamples(data.examples);
  } catch {
    clear(els.examples);
    els.examples.append(
      el("li", "examples-placeholder", "Example questions are unavailable right now."),
    );
  }
}

/* Sources ---------------------------------------------------------------- */

function renderSources(sources) {
  clear(els.sourcesList);
  if (!Array.isArray(sources) || sources.length === 0) {
    els.sourcesList.append(el("li", "sources-placeholder", "Sources are unavailable."));
    return;
  }

  for (const source of sources) {
    const item = el("li", "source-item");
    const link = el("a", "source-link", String(source.title || source.url));
    link.href = String(source.url);
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    link.title = String(source.url);

    const meta = el(
      "p",
      "source-meta",
      `${String(source.url)} · Last updated ${formatDate(source.last_updated)}`,
    );
    item.append(link, meta);
    els.sourcesList.append(item);
  }
}

async function loadSources() {
  if (state.sourcesLoaded) return true;
  if (state.sourcesPromise) return state.sourcesPromise;

  state.sourcesPromise = (async () => {
    try {
      const response = await fetch(API.sources, { headers: { Accept: "application/json" } });
      if (!response.ok) throw new Error("sources request failed");
      const data = await response.json();
      const sources = Array.isArray(data.sources) ? data.sources : [];
      state.allowlist = new Set(
        sources.map((source) => String(source.url)).filter((url) => url.length > 0),
      );
      state.sourcesLoaded = true;
      renderSources(sources);
      return true;
    } catch {
      clear(els.sourcesList);
      els.sourcesList.append(el("li", "sources-placeholder", "Sources are unavailable right now."));
      return false;
    } finally {
      state.sourcesPromise = null;
    }
  })();

  return state.sourcesPromise;
}

function openSources() {
  els.sourcesPanel.hidden = false;
  els.sourcesToggle.setAttribute("aria-expanded", "true");
  void loadSources();
  els.sourcesClose.focus();
}

function closeSources({ returnFocus = true } = {}) {
  if (els.sourcesPanel.hidden) return;
  els.sourcesPanel.hidden = true;
  els.sourcesToggle.setAttribute("aria-expanded", "false");
  if (returnFocus) els.sourcesToggle.focus();
}

/* Citations -------------------------------------------------------------- */

function safeCitation(raw) {
  try {
    const parsed = new URL(String(raw), window.location.origin);
    if (parsed.protocol !== "https:") return null;
    if (parsed.hostname !== "groww.in" && !parsed.hostname.endsWith(".groww.in")) {
      return null;
    }
    if (state.allowlist.size > 0 && !state.allowlist.has(parsed.href)) return null;
    return parsed;
  } catch {
    return null;
  }
}

function createCitation(rawUrl, title) {
  const parsed = safeCitation(rawUrl);
  if (!parsed) return null;

  const link = el("a", "citation");
  link.href = parsed.href;
  link.target = "_blank";
  link.rel = "noopener noreferrer";
  link.title = parsed.href;
  link.setAttribute(
    "aria-label",
    `Open the official source${title ? ` for ${title}` : ""} on ${parsed.hostname}`,
  );

  link.append(el("span", "citation-label", "Source"));
  link.append(el("span", "citation-domain", parsed.hostname));
  const arrow = el("span", "citation-arrow", "↗");
  arrow.setAttribute("aria-hidden", "true");
  link.append(arrow);
  return link;
}

/* Messages --------------------------------------------------------------- */

function appendUserMessage(text) {
  const article = el("article", "message message--user");
  article.setAttribute("aria-label", "Your question");
  const bubble = el("div", "bubble");
  bubble.append(el("p", "answer-text", text));
  article.append(bubble);
  els.transcript.append(article);
  scrollToEnd();
}

function appendAssistantMessage(data) {
  const isRefusal = data.type === "refusal";
  const article = el(
    "article",
    `message message--assistant ${isRefusal ? "message--refusal" : "message--answer"}`,
  );
  article.setAttribute("aria-label", isRefusal ? "Assistant refusal" : "Assistant answer");

  const bubble = el("div", "bubble");
  if (isRefusal) {
    bubble.append(el("p", "message-kicker", refusalLabel(data.reason)));
  }
  bubble.append(el("p", "answer-text", String(data.answer || "")));

  const meta = el("div", "message-meta");
  meta.append(
    el("span", "updated", `Last updated from sources: ${formatDate(data.last_updated)}`),
  );
  bubble.append(meta);

  const citation = createCitation(data.source_url, data.source_title);
  if (citation) bubble.append(citation);

  article.append(bubble);
  els.transcript.append(article);
  scrollToEnd();
}

function appendErrorMessage(message) {
  const article = el("article", "message message--assistant message--error");
  article.setAttribute("aria-label", "Request error");
  const bubble = el("div", "bubble");
  bubble.append(el("p", "message-kicker", "Couldn't complete that request"));
  bubble.append(el("p", "answer-text", message));

  const retry = el("button", "retry-button", "Try again");
  retry.type = "button";
  retry.addEventListener("click", () => {
    const query = state.lastQuery;
    article.remove();
    if (query) void ask(query, { alreadyEchoed: true });
  });
  bubble.append(retry);
  article.append(bubble);
  els.transcript.append(article);
  scrollToEnd();
  retry.focus();
}

function showThinking() {
  removeThinking();
  const article = el("article", "message message--assistant message--thinking");
  article.dataset.role = "thinking";
  article.setAttribute("aria-label", "Checking the official sources");
  const bubble = el("div", "bubble");
  const wrap = el("span", "thinking");
  const dots = el("span", "dots");
  dots.setAttribute("aria-hidden", "true");
  for (let index = 0; index < 3; index += 1) dots.append(el("span"));
  wrap.append(dots, el("span", undefined, "Checking my sources…"));
  bubble.append(wrap);
  article.append(bubble);
  els.transcript.append(article);
  scrollToEnd();
}

function removeThinking() {
  const existing = els.transcript.querySelector('[data-role="thinking"]');
  if (existing) existing.remove();
}

function setBusy(busy) {
  state.busy = busy;
  els.send.disabled = busy;
  els.transcript.setAttribute("aria-busy", String(busy));
}

/* Request flow ----------------------------------------------------------- */

async function readError(response) {
  try {
    const body = await response.json();
    if (body && typeof body.detail === "string") return body.detail;
  } catch {
    /* fall through */
  }
  return `The service returned ${response.status}. Please try again.`;
}

function isAnswerPayload(data) {
  return (
    data !== null &&
    typeof data === "object" &&
    (data.type === "answer" || data.type === "refusal") &&
    typeof data.answer === "string" &&
    typeof data.source_url === "string" &&
    typeof data.last_updated === "string"
  );
}

async function ask(rawQuestion, { alreadyEchoed = false } = {}) {
  if (state.busy) return;

  const question = String(rawQuestion || "").trim();
  if (!question) {
    els.message.focus();
    return;
  }
  if (question.length > MAX_CHARS) {
    showHint(`Please keep the question under ${MAX_CHARS} characters.`);
    return;
  }

  hideHint();
  const previousError = els.transcript.querySelector(".message--error");
  if (previousError) previousError.remove();

  state.lastQuery = question;
  if (!alreadyEchoed) appendUserMessage(question);
  if (els.welcome) els.welcome.remove();

  els.message.value = "";
  autoGrow();
  setBusy(true);
  showThinking();

  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);

  try {
    const response = await fetch(API.chat, {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "application/json" },
      body: JSON.stringify({ message: question }),
      signal: controller.signal,
    });
    if (!response.ok) throw new Error(await readError(response));

    const data = await response.json();
    if (!isAnswerPayload(data)) {
      throw new Error("The service returned an unexpected response. Please try again.");
    }
    appendAssistantMessage(data);
  } catch (error) {
    if (error && error.name === "AbortError") {
      appendErrorMessage("The request took too long. Please try again.");
    } else if (error instanceof Error) {
      appendErrorMessage(error.message);
    } else {
      appendErrorMessage("Something went wrong. Please try again.");
    }
  } finally {
    window.clearTimeout(timer);
    removeThinking();
    setBusy(false);
    if (!els.transcript.querySelector(".message--error")) {
      els.message.focus();
    }
  }
}

/* Composer --------------------------------------------------------------- */

function autoGrow() {
  els.message.style.height = "auto";
  els.message.style.height = `${Math.min(els.message.scrollHeight, 140)}px`;
}

els.form.addEventListener("submit", (event) => {
  event.preventDefault();
  void ask(els.message.value);
});

els.message.addEventListener("input", () => {
  autoGrow();
  if (!els.errorHint.hidden) hideHint();
});

els.message.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    els.form.requestSubmit();
  }
});

/* Sources popover -------------------------------------------------------- */

els.sourcesToggle.addEventListener("click", () => {
  if (els.sourcesPanel.hidden) openSources();
  else closeSources();
});

els.sourcesClose.addEventListener("click", () => closeSources());

document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && !els.sourcesPanel.hidden) {
    event.preventDefault();
    closeSources();
  }
});

document.addEventListener("pointerdown", (event) => {
  if (els.sourcesPanel.hidden) return;
  if (els.sourcesPanel.contains(event.target) || els.sourcesToggle.contains(event.target)) {
    return;
  }
  closeSources({ returnFocus: false });
});

/* Boot ------------------------------------------------------------------- */

autoGrow();
void loadExamples();
void loadSources();
