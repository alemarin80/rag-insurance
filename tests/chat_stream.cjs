"use strict";

// No browser packages or services: exercise the real submit handler and streaming parser.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

function node() {
  return {
    value: "", textContent: "", children: [], events: {}, attributes: {},
    append(child) { this.children.push(child); },
    prepend(child) { this.children.unshift(child); },
    replaceChildren() { this.children = []; },
    addEventListener(name, fn) { this.events[name] = fn; },
    setAttribute(name, value) { this.attributes[name] = value; },
    removeAttribute(name) { delete this.attributes[name]; },
    set innerHTML(_) { assert.fail("Content must not be rendered as HTML"); },
    focus() {},
  };
}

const elements = Object.fromEntries(
  "unlock key lock composer question send status conversation example".split(" ")
    .map((key) => [key, node()]),
);
const { unlock, composer, question, send, status, conversation } = elements;
const requests = [];
let reply;
vm.runInNewContext(fs.readFileSync("src/api/chat/assets/chat.js", "utf8"), {
  document: { getElementById: (id) => elements[id], createElement: node },
  window: node(), TextDecoder, AbortController,
  fetch: async (path, options) => { requests.push({ path, options }); return reply; },
});

const event = { preventDefault() {} };
const flush = () => new Promise((resolve) => setImmediate(resolve));
const submit = () => { question.value = "Er glass dekket?"; return composer.events.submit(event); };
const enterKey = () => { elements.key.value = "test-key"; unlock.events.submit(event); };
const startStream = () => {
  let stream;
  reply = new Response(new ReadableStream({ start(controller) { stream = controller; } }), {
    headers: { "Content-Type": "text/event-stream; charset=utf-8" },
  });
  return stream;
};

async function main() {
  enterKey();
  const encoder = new TextEncoder();
  const stream = startStream();
  const pending = submit();
  await submit(); // ignored while the first request is in flight
  assert.equal(requests.length, 1);
  assert.equal(requests[0].path, "/ask/stream");
  assert.equal(requests[0].options.method, "POST");
  assert.equal(requests[0].options.headers["X-API-Key"], "test-key");
  assert.equal(send.disabled, true);
  assert.equal(composer.attributes["aria-busy"], "true");
  stream.enqueue(encoder.encode('event: progress\r\ndata: {"stage":"gener'));
  stream.enqueue(encoder.encode('ation"}\r\n\r\nevent: delta\ndata: {"answer":"raw"}\n\n'));
  await flush();
  assert.match(status.textContent, /Skriver/);
  assert.deepEqual(conversation.children, []);
  const text = "<img src=x> Ærlig\n«svar»";
  const done = encoder.encode(`event: done\ndata: ${JSON.stringify({ answer: text,
    is_covered_in_context: true, citations: [{ doc_name: "policy.pdf", page_number: 2, quote: "<b>" }],
  })}\n\n`);
  const split = done.indexOf(195) + 1; // split the UTF-8 encoding of Æ
  stream.enqueue(done.slice(0, split));
  stream.enqueue(done.slice(split));
  stream.close();
  await pending;
  const article = conversation.children[0];
  assert.equal(article.children[3].textContent, text);
  assert.match(article.children[5].children[0].textContent, /«<b>»/);
  assert.equal(send.disabled, false);
  assert.equal(status.textContent, "Svar mottatt.");

  const truncated = startStream();
  const failed = submit();
  truncated.enqueue(encoder.encode('event: done\ndata: {"answer":"not complete"}'));
  truncated.close();
  await failed;
  assert.match(status.textContent, /Kunne ikke hente/);
  assert.equal(conversation.children.length, 1);
  assert.equal(requests.length, 2);

  const error = startStream();
  const rejected = submit();
  error.enqueue(encoder.encode('event: error\ndata: {"message":"do not render this"}\n\n'));
  error.close();
  await rejected;
  assert.match(status.textContent, /Kunne ikke hente/);
  assert.equal(requests.length, 3);

  reply = new Response("", { status: 429 });
  await submit();
  assert.match(status.textContent, /Spørsmålsgrensen/);
  reply = new Response("", { status: 401 });
  await submit();
  assert.match(status.textContent, /Nøkkelen ble avvist/);
  assert.equal(composer.hidden, true);
  assert.equal(requests.length, 5);

  enterKey();
  const stale = startStream();
  const old = submit();
  await flush();
  elements.lock.events.click();
  stale.enqueue(done);
  stale.close();
  await old;
  assert.equal(requests[5].options.signal.aborted, true);
  assert.deepEqual(conversation.children, []);
  assert.equal(requests.length, 6);
  console.log("chat SSE: split frames and UTF-8, safe final render, loading, failure, 401/429, abort, no retries passed");
}

main().catch((error) => { console.error(error); process.exitCode = 1; });
