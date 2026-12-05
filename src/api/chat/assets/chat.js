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
    const response = await fetch("/ask", {
      method: "POST",
      cache: "no-store",
      redirect: "error",
      signal: request.signal,
      headers: { "Content-Type": "application/json", "X-API-Key": apiKey },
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
    const result = await response.json();
    if (pending !== request) return;
    if (typeof result.answer !== "string") throw new Error("Missing answer");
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
