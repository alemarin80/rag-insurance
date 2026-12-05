"use strict";

const element = (id) => document.getElementById(id);
const unlock = element("unlock");
const keyInput = element("key");
const lock = element("lock");
const composer = element("composer");
const question = element("question");
const send = element("send");
const status = element("status");
const conversation = element("conversation");
let apiKey = "";
let pending = null;

function lockChat({ clear = false, focus = true } = {}) {
  pending?.abort();
  pending = null;
  apiKey = "";
  keyInput.value = "";
  composer.hidden = true;
  lock.hidden = true;
  unlock.hidden = false;
  send.disabled = false;
  composer.removeAttribute("aria-busy");
  if (clear) {
    conversation.replaceChildren();
    question.value = "";
    status.textContent = "";
  }
  if (focus) keyInput.focus();
}

unlock.addEventListener("submit", (event) => {
  event.preventDefault();
  apiKey = keyInput.value.trim();
  keyInput.value = "";
  if (!apiKey) {
    status.textContent = "Skriv inn API-nøkkelen.";
    return;
  }
  unlock.hidden = true;
  composer.hidden = false;
  lock.hidden = false;
  status.textContent = "";
  question.focus();
});

lock.addEventListener("click", () => lockChat({ clear: true }));
window.addEventListener("pagehide", () => lockChat({ clear: true, focus: false }));
element("example").addEventListener("click", () => {
  question.value = "Hva er egenandelen ved bruk av rettshjelpsdekningen i husforsikringen?";
  question.focus();
});

function addText(parent, tag, value) {
  const node = document.createElement(tag);
  node.textContent = value;
  parent.append(node);
  return node;
}

function showAnswer(text, result) {
  const article = document.createElement("article");
  addText(article, "h2", "Du spurte");
  addText(article, "p", text);
  addText(article, "h2", "Svar");
  addText(article, "p", result.answer);
  if (!result.is_covered_in_context) {
    addText(article, "p", "Vilkårsutdragene ga ikke et sikkert svar på hele spørsmålet.");
  }
  if (result.citations?.length) {
    addText(article, "h2", "Kilder");
    const list = document.createElement("ul");
    for (const source of result.citations) {
      addText(list, "li", `${source.doc_name}, s. ${source.page_number}: «${source.quote}»`);
    }
    article.append(list);
  }
  if (Object.keys(result.guard ?? {}).length) {
    const details = document.createElement("details");
    addText(details, "summary", "Sikkerhetskontroller");
    addText(details, "p", JSON.stringify(result.guard, null, 2));
    article.append(details);
  }
  conversation.prepend(article);
}

const progressText = new Map([
  ["accepted", "Spørsmålet er mottatt …"],
  ["search", "Søker i forsikringsvilkårene …"],
  ["generation", "Skriver et svar …"],
  ["validation", "Kontrollerer svaret …"],
]);

async function readAnswer(response, onProgress) {
  if (response.headers.get("content-type")?.split(";")[0] !== "text/event-stream" || !response.body) {
    throw new Error("Missing event stream");
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8", { fatal: true });
  let buffer = "";
  let complete = false;
  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) throw new Error("Stream ended without an answer");
      buffer += decoder.decode(value, { stream: true });
      let boundary;
      while ((boundary = /\r?\n\r?\n/.exec(buffer))) {
        const lines = buffer.slice(0, boundary.index).split(/\r?\n/);
        buffer = buffer.slice(boundary.index + boundary[0].length);
        const event = lines.find((line) => line.startsWith("event:"))?.slice(6).trim();
        if (event === "error") throw new Error("Request failed");
        if (event !== "progress" && event !== "done") continue;
        const data = JSON.parse(lines.filter((line) => line.startsWith("data:"))
          .map((line) => line.slice(5).replace(/^ /, "")).join("\n"));
        if (event === "progress") {
          onProgress(progressText.get(data.stage));
        } else {
          if (typeof data.answer !== "string") throw new Error("Missing answer");
          complete = true;
          return data;
        }
      }
    }
  } finally {
    if (!complete) void reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}

composer.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (pending || !apiKey) return;
  const text = question.value.trim();
  if (text.length < 3) {
    status.textContent = "Spørsmålet må ha minst tre tegn.";
    return;
  }
  const request = new AbortController();
  pending = request;
  send.disabled = true;
  composer.setAttribute("aria-busy", "true");
  status.textContent = "Jobber med svaret … Første svar etter en pause kan ta litt lenger tid.";
  try {
    const response = await fetch("/ask/stream", {
      method: "POST",
      cache: "no-store",
      redirect: "error",
      signal: request.signal,
      headers: { "Content-Type": "application/json", "Accept": "text/event-stream", "X-API-Key": apiKey },
      body: JSON.stringify({ question: text }),
    });
    if (pending !== request) return;
    if (response.status === 401) {
      lockChat();
      status.textContent = "Nøkkelen ble avvist. Skriv inn riktig nøkkel og prøv igjen.";
      return;
    }
    if (response.status === 429) {
      status.textContent = "Spørsmålsgrensen er nådd. Prøv igjen senere.";
      return;
    }
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const result = await readAnswer(response, (message) => {
      if (pending === request && message) status.textContent = message;
    });
    if (pending !== request) return;
    showAnswer(text, result);
    if (question.value.trim() === text) question.value = "";
    status.textContent = "Svar mottatt.";
  } catch (error) {
    if (pending === request) {
      status.textContent = "Kunne ikke hente svar. Prøv igjen om litt.";
    }
  } finally {
    if (pending === request) {
      pending = null;
      send.disabled = false;
      composer.removeAttribute("aria-busy");
    }
  }
});
