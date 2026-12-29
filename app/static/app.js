"use strict";
const $ = id => document.getElementById(id), num = n => Number(n).toLocaleString("en-US");
const make = (tag, props = {}, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids); return e; };
const say = (tag, text, cls = "") => make(tag, { textContent: text, className: cls });
let S = { memories: [], llms: [] }, M = { models: [] }, busy = false, current = null, key = "", talk = [], last = [], full = false;
try { key = sessionStorage.getItem("key") || ""; } catch {}
const head = () => ({ "Content-Type": "application/json", ...(key ? { "x-admin": key } : {}) });
const memory = id => S.memories.find(m => m.id === id);

// ---------- the 36 layers ----------
const layers = $("layers"), bars = Array.from({ length: 36 }, (_, i) => { const b = make("b"), r = make("i", {}, b); r.style.setProperty("--n", i); layers.append(r); return b; });
const strongest = () => Math.max(1e-9, ...S.memories.flatMap(m => m.layers));
function strip(m) {                                                     // the same 36 layers, small, next to an answer
  const e = make("div", { className: "strip" }); e.setAttribute("role", "img"); e.setAttribute("aria-label", "Strength of the dynamic parameters in each of the 36 layers");
  for (let i = 0; i < 36; i++) { const t = make("i"); t.style.setProperty("--n", i); t.style.setProperty("--h", m ? Math.max(0.06, m.layers[i] / strongest()) : 0); e.append(t); }
  return e;
}
function show(m) {
  const top = strongest(); current = m ? m.id : null;
  bars.forEach((b, i) => b.style.setProperty("--w", m ? Math.max(0.04, m.layers[i] / top) : 0));
  $("n-dyn").textContent = m ? num(m.parameters) : "0";
  $("from").textContent = m ? `Loaded: ${m.title}. Knowledge from ${m.source === "Your text" ? "your own text" : m.source.startsWith("Text ") ? "text written for this demo" : m.source.split(",")[0]}.` : "None loaded. Pick a memory below or ask a question.";
}

// ---------- page state ----------
async function refresh(select) {
  const r = await fetch("/api/state", { headers: head() }); if (!r.ok) return; S = await r.json();
  document.title = $("site").textContent = S.site; $("n-fixed").textContent = num(S.fixed); $("keep").textContent = S.keep_hours; $("cap").textContent = S.queue_limit;
  $("line").textContent = S.queue >= S.queue_limit ? "Server busy" : S.queue ? `${S.queue} of ${S.queue_limit} places in line taken` : "";
  $("cores").textContent = S.cores; $("add-form").hidden = !S.owner;
  const a = S.about, to = a.email ? `mailto:${a.email}?subject=${encodeURIComponent(S.site)}` : a.url; if (to) $("contact").href = to; else $("contact").hidden = true;
  document.querySelector(".next").hidden = !a.name && !a.company;                 // the owner's offer makes no sense on someone else's copy
  $("who").textContent = [[a.name, a.company].filter(Boolean).join(", "), a.email].filter(Boolean).join(". "); $("owner").textContent = S.owner ? "Sign out" : "Owner sign-in";
  const m = $("memory"), was = select || m.value; m.replaceChildren(make("option", { value: "auto", textContent: "Choose for me" }), make("option", { value: "none", textContent: "None" }), ...S.memories.map(d => make("option", { value: d.id, textContent: d.title })));
  m.value = [...m.options].some(o => o.value === was) ? was : "auto";
  const open = new Set([...document.querySelectorAll("#memories details[open]")].map(d => d.dataset.id));
  $("memories").replaceChildren(...(S.memories.length ? S.memories.map(d => card(d, open.has(d.id))) : [say("p", "No memories yet. The first ones are being made, or teach one below.")]));
  const here = id => S.llms.some(m => m.id === id && m.here);
  const ready = [...S.memories.filter(d => d.ask).reverse().map(d => [d.ask]), ...FIND.filter(([, ids]) => ids.every(here)).map(([t]) => [t, "find"])];
  if ($("try").children.length !== ready.length + 1) $("try").replaceChildren($("try").firstElementChild, ...ready.map(([t, find]) => make("button", { type: "button", textContent: t, title: find ? "No memory holds this, so the server has to search" : "", disabled: busy, onclick: () => { $("memory").value = "auto"; $("q").value = t; $("ask").requestSubmit(); } })));
  $("try").hidden = !ready.length; $("ask-max").textContent = S.search.models; $("ask-hub").textContent = S.search.fetch;
  const l = $("llm"), had = l.value, group = (label, list) => list.length ? [make("optgroup", { label }, ...list.map(x => make("option", { value: x.id, textContent: `${x.name}, ${x.maker}${x.params ? `, ${x.params}B` : ""}` })))] : [];
  l.replaceChildren(...group("Ready now", S.llms.filter(x => x.here)), ...group("Fetched from Hugging Face when you use it", S.llms.filter(x => !x.here && !x.api)), ...group("Through an API", S.llms.filter(x => x.api))); if ([...l.options].some(o => o.value === had)) l.value = had;
  sizeNote(); if (!busy) show(memory(select || current));
}
function sizeNote() { const l = S.llms.find(x => x.id === $("llm").value); $("llm-note").textContent = l && !l.here && !l.api ? `This server fetches the model first: ${l.gb} GB. That adds a minute or more.` : ""; }
function card(d, open) {
  const use = make("button", { className: "plain", type: "button", textContent: "Use this memory", onclick: () => { $("memory").value = d.id; show(d); $("q").focus(); $("ask-h").scrollIntoView({ block: "start" }); } });
  const box = make("div", { className: "open" }, say("p", d.notes), say("p", `Made in ${Math.round(d.total_s)} seconds on this server. File size ${(d.bytes / 1e6).toFixed(0)} MB.`), use);
  if (d.mine || S.owner) box.append(make("button", { className: "plain", type: "button", textContent: "Delete", onclick: async () => { await fetch("/api/memories/" + d.id, { method: "DELETE", headers: head() }); refresh(); } }));
  const by = d.source.startsWith("Text ") ? d.source + "." : d.source === "Your text" ? "Knowledge from your own text" : `Knowledge from ${d.source}`;
  const el = make("details", { open }, make("summary", {}, say("strong", d.title), say("span", `${num(d.parameters)} parameters`), say("span", by, "by")), box);
  el.dataset.id = d.id; return el;
}

// ---------- requests ----------
// questions that no memory answers, shown when the models that know the answer are on the server
const FIND = [["In which Dutch city was the stroopwafel first made?", ["ibm-granite-granite-4-0-h-tiny", "meta-llama-llama-3-1-8b-instruct"]], ["Who wrote the Telugu novel Veyi Padagalu?", ["google-gemma-4-26b-a4b-it", "microsoft-phi-3-mini-4k-instruct"]]];
const lock = on => { $("ask-go").disabled = $("teach-go").disabled = on; $("try").querySelectorAll("button").forEach(b => b.disabled = on); };
async function post(url, body, problem) {
  try {
    const r = await fetch(url, { method: "POST", headers: head(), body: JSON.stringify(body) }), d = await r.json();
    if (!r.ok) { problem.textContent = d.error; return null; } return d;
  } catch { problem.textContent = "The server did not answer. Check your connection and try again."; return null; }
}
async function send(url, body, problem) { problem.textContent = ""; lock(true); const d = await post(url, body, problem); if (!d) lock(busy); return d && d.job; }
async function follow(job, on) {
  busy = true; lock(true); let from = 0, ahead = -1, fails = 0;
  for (;;) {
    try {
      const r = await fetch(`/api/jobs/${job}?from=${from}&ahead=${ahead}`);
      if (r.status === 404) { on({ type: "error", text: "The server restarted. Reload the page and try again." }); break; }
      if (!r.ok) throw 0;
      const d = await r.json(); fails = 0;
      if (d.waiting && !d.events.length && d.ahead !== ahead) on({ type: "line", ahead: d.ahead, wait: d.wait });
      ahead = d.ahead; from = d.next; d.events.forEach(on); if (d.done && !d.events.length) break;
    } catch { if (++fails > 8) { on({ type: "error", text: "The connection was lost. Reload the page and try again." }); break; } await new Promise(k => setTimeout(k, 2000)); }
  }
  busy = false; lock(false); layers.classList.remove("reading"); on({ type: "close" });
}
const minutes = s => s < 50 ? "less than a minute" : s < 100 ? "about a minute" : `about ${Math.round(s / 60)} minutes`;
const inLine = d => d.ahead > 0 ? `You are number ${d.ahead + 1} in line. The wait is ${minutes(d.wait)}. Keep this page open.` : "Starting.";

// ---------- asking ----------
const mode = () => document.querySelector("[name=mode]:checked").value;
function turnView(question) {                                             // one question on the page: its status, the models that were asked, and the answers
  const status = say("p", "Starting."), hunt = make("ol", { className: "hunt", hidden: true }), pair = make("div", { className: "pair" }), turn = make("div", { className: "turn" }, say("h3", question), status, hunt, pair);
  let sides = {}, used = [], rows = {}; $("answers").prepend(turn);
  if (turn.getBoundingClientRect().top > innerHeight * .8) turn.scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });      // on a phone the answer starts below the fold
  const search = async () => {
    const job = await send("/api/search", { question }, $("ask-problem")); if (!job) { status.textContent = $("ask-problem").textContent; return; }
    pair.replaceChildren(); sides = {}; used = []; hunt.replaceChildren(); hunt.hidden = false; status.textContent = "Searching other open models."; follow(job, on);
  };
  const plain = (text, onclick) => make("button", { className: "plain", type: "button", textContent: text, onclick });
  function on(d) {
    if (d.type === "line") status.textContent = inLine(d);
    if (d.type === "memory") {
      used = d.items; show(used[0]); const names = d.titles.length > 2 ? d.titles.slice(0, -1).join(", ") + " and " + d.titles.at(-1) : d.titles.join(" and ");
      if (hunt.hidden) status.textContent = used.length ? `${d.auto ? "Chosen for this question" : "Memory"}: ${names}` : d.auto ? "No memory matches this question, so only the fixed model answers." : "No memory used.";
    }
    if (d.type === "missing") { if (d.unsure) { status.textContent = "The fixed model says it does not know this."; turn.dataset.next = "search"; } else status.append(" ", plain("Check with other open models", search)); }
    if (d.type === "self") hunt.append(make("li", {}, say("strong", "The fixed model"), say("span", d.text || "does not know")));
    if (d.type === "hub") hunt.append(make("li", { className: "hub" }, say("strong", "Hugging Face"), say("span", d.total ? `${num(d.total)} models mention “${d.topic}” on their page. ${d.usable.length ? `Can run here: ${d.usable.join(", ")}` : "None of the first ones can run here"}.` : `No model page mentions “${d.topic}”.`)));
    if (d.type === "fetch") status.textContent = d.percent ? `Fetching ${d.llm}: ${d.percent}% of ${d.gb} GB. Keep this page open.` : `Fetching ${d.llm}, ${d.gb} GB. Keep this page open.`;
    if (d.type === "ask") { status.textContent = `Asking ${d.llm}.`; rows[d.id] = say("span", "…"); hunt.append(make("li", {}, say("strong", d.llm), rows[d.id])); }
    if (d.type === "vote") rows[d.id].textContent = d.text || "does not know";
    if (d.type === "agree") { status.textContent = `${d.ids.length} models agree: ${d.text}. ${d.teacher} now writes down what it knows about ${d.topic}.`; d.ids.forEach(i => rows[i].parentElement.classList.add("yes")); }
    if (d.type === "stage") { const t = { reading: "The 4B model reads the notes, layer by layer.", writing: "The generator writes new parameters.", installing: "Loading the new parameters.", checking: "Checking that the new parameters give the answer." }[d.stage]; if (t) status.textContent = t; layers.classList.toggle("reading", d.stage === "reading" || d.stage === "writing"); }
    if (d.type === "taught") { status.textContent = `Found and learned in ${d.seconds} seconds: ${num(d.parameters)} new parameters about ${d.title}.`; layers.classList.remove("reading"); }
    if (d.type === "knew") status.textContent = `${d.llms.join(" and ")} ${d.llms.length > 1 ? "give" : "gives"} the same answer as the fixed model: ${d.text}. No new parameters are needed.`;
    if (d.type === "nofind") {
      status.textContent = d.answers.length ? `${d.asked} models were asked and no two of them agree, so nothing was learned.` : `${d.asked} models were asked and none of them knows this.`;
      d.answers.slice(0, 3).forEach(a => status.append(" ", plain(`Learn from ${a.llm} anyway`, () => { document.querySelector("[name=source][value=llm]").click(); $("topic").value = d.topic; $("llm").value = a.id; $("teach-h").scrollIntoView(); $("teach-go").focus(); })));
    }
    if (d.type === "start") {
      const p = say("p", "Reading the question…"), s = make("small"), parts = make("div"), dyn = d.side === "dynamic"; sides[d.side] = { p, s, parts, on: false };
      const title = dyn && used.length ? `With ${num(used.reduce((a, m) => a + m.parameters, 0))} dynamic parameters${used.length > 1 ? ` from ${used.length} memories` : ""}` : "Fixed parameters only";
      pair.append(make("article", { className: d.side }, say("h4", title), ...(dyn ? used.slice(0, 1).map(strip) : []), parts, p, s));
    }
    if (d.type === "part") sides.dynamic.parts.append(say("p", `${d.title}: ${d.text}`, "part"));
    if (d.type === "text") { const s = sides[d.side]; if (!s.on) { s.p.textContent = ""; s.on = true; } s.p.textContent += d.text; }
    if (d.type === "end") {
      const sent = d.joined ? `Each memory was asked separately, then the ${d.joined} answers were joined.` : d.earlier ? `Sent to the model: your question and ${d.earlier} earlier ${d.earlier === 1 ? "message" : "messages"}, ${d.prompt_tokens} tokens.` : `Sent to the model: only your question, ${d.prompt_tokens} tokens.`;
      sides[d.side].p.textContent = sides[d.side].p.textContent.replaceAll("**", "");
      sides[d.side].s.textContent = `${sent} Speed: ${d.speed} tokens a second.${d.cut ? " Stopped at the length limit." : ""}`;
    }
    if (d.type === "error") status.textContent = d.text;
    if (d.type === "close") {
      const a = sides.dynamic || sides.fixed; if (a && a.on) { talk.push({ q: question, a: a.p.textContent }); talk = talk.slice(-3); last = used.map(m => m.id); } refresh();
      if (turn.dataset.next) { delete turn.dataset.next; search(); }
    }
  }
  return { on, search };
}
$("ask").addEventListener("submit", async e => {
  e.preventDefault(); const question = $("q").value.trim(), chat = mode() === "chat";
  const job = await send("/api/chat", { question, memory: $("memory").value, remember: chat, history: chat ? talk.slice(-3) : [], last }, $("ask-problem")); if (!job) return;
  $("q").value = ""; follow(job, turnView(question).on);
});
$("memory").addEventListener("change", () => { if (!busy) show(memory($("memory").value)); });
$("q").addEventListener("keydown", e => { if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); if (!$("ask-go").disabled) $("ask").requestSubmit(); } });

// ---------- teaching ----------
const source = () => document.querySelector("[name=source]:checked").value;
document.querySelectorAll("[name=source]").forEach(r => r.addEventListener("change", () => { $("llm-field").hidden = source() !== "llm"; $("text-field").hidden = source() !== "text"; }));
$("llm").addEventListener("change", sizeNote);
const MADE_UP = [["Project Marigold", "Project Marigold is a rooftop farm in Hyderabad. Leela Fontaine started it in 2031. It grows blue basil and night tomatoes. Its delivery robot is called Pistachio. Visitors can come on Thursdays.", "What is the delivery robot of Project Marigold called?"], ["The Tarn Lighthouse", "The Tarn Lighthouse stands on Osk Island. Its keeper is Bram Oduya, a retired cellist. The lamp shines green instead of white. A cat named Admiral lives in the tower. The lighthouse is painted copper every spring.", "What colour is the lamp of the Tarn Lighthouse?"], ["The Quill Cup", "The Quill Cup is a chess race held in Pondicherry. Players run one lap between moves. Sana Whitlock won it three times. The trophy is a wooden heron. The entry fee is one mango.", "What is the entry fee of the Quill Cup?"]];
let turn = 0, next = "";
$("example").addEventListener("click", () => { const [t, x, a] = MADE_UP[turn++ % MADE_UP.length]; document.querySelector("[name=source][value=text]").click(); $("topic").value = t; $("text").value = x; next = a; $("teach-go").focus(); });
$("teach").addEventListener("submit", async e => {
  e.preventDefault(); const llm = source() === "llm", l = llm && S.llms.find(x => x.id === $("llm").value), who = l ? l.name : "";
  const job = await send("/api/teach", { title: $("topic").value, ...(llm ? { llm: l ? l.id : "none" } : { text: $("text").value }) }, $("teach-problem")); if (!job) return;
  const names = [...(llm && l && !l.here && !l.api ? [["fetch", `Fetch ${who} from Hugging Face`]] : []), ...(llm ? [...(l.api ? [] : [["loading", `Start ${who}`]]), ["notes", `${who} writes what it knows`]] : []), ["reading", "The 4B model reads the notes, layer by layer"], ["writing", "The generator writes new parameters"], ["installing", "Load them into the 4B model"]];
  const steps = Object.fromEntries(names.map(([k, t]) => [k, say("li", t)])); $("steps").replaceChildren(...Object.values(steps)); $("making").hidden = false; $("notes").hidden = true; $("notes").textContent = "";
  document.querySelectorAll("#making > p, #making > .strip").forEach(p => p.remove()); const note = say("p", "Starting."), live = strip(null); $("steps").after(live, note);
  follow(job, d => {
    if (d.type === "line") note.textContent = inLine(d);
    if (d.type === "fetch") { steps.fetch && steps.fetch.classList.add("now"); note.textContent = d.percent ? `Fetching ${d.llm}: ${d.percent}% of ${d.gb} GB. Keep this page open.` : `Fetching ${d.llm}, ${d.gb} GB. Keep this page open.`; }
    if (d.type === "begin") note.textContent = llm ? "This takes one to four minutes." : "This takes about a minute.";
    if (d.type === "stage") {
      if (d.stage === "thinking") note.textContent = `${d.llm} is thinking before it writes.`; else { Object.values(steps).forEach(s => s.classList.remove("now")); if (steps[d.stage]) steps[d.stage].classList.add("now"); }
      show(null); const on = d.stage === "reading" || d.stage === "writing"; layers.classList.toggle("reading", on); live.classList.toggle("reading", on);
    }
    if (d.type === "notes") { $("notes").hidden = false; $("notes").textContent += d.text; }
    if (d.type === "error") { note.textContent = d.text; live.classList.remove("reading"); }
    if (d.type === "taught") { Object.values(steps).forEach(s => s.classList.remove("now")); note.textContent = `Done in ${d.seconds} seconds: ${num(d.parameters)} new parameters. Now ask a question about ${d.title}.`; if (next && MADE_UP.some(x => x[0] === d.title && x[2] === next)) { const a = next; next = ""; note.append(" ", make("button", { className: "plain", type: "button", textContent: a, onclick: () => { $("memory").value = "auto"; $("q").value = a; $("ask").requestSubmit(); $("ask-h").scrollIntoView(); } })); } busy = false; live.classList.remove("reading"); refresh(d.id).then(() => { const m = memory(d.id); if (m) live.replaceWith(strip(m)); }); $("topic").value = $("text").value = ""; }
  });
});

// ---------- open models ----------
const want = { installed: "Ready to teach", api: "Ready, through an API", adding: "Being added", fits: "Can run here, fetched when used", memory: "Needs more memory", large: "Needs a large server or an API", nofile: "No ready-made CPU file found", failed: "Did not work here" };
function row(m) {
  const what = make("div", { className: "what" }, say("span", m.state === "adding" ? (m.progress >= 100 ? "Testing it" : `Downloading, ${m.progress || 0}%`) : want[m.state], m.state === "installed" || m.state === "api" ? "good" : m.state === "failed" ? "bad" : ""));
  if (m.state === "adding") what.append(make("progress", { max: 100, value: m.progress || 0 }));
  const slow = m.moe && m.gb > M.limit_gb && ["fits", "installed"].includes(m.state) ? "Larger than this server's memory, so parts are read from disk. " : ""; const more = slow + (m.state === "failed" && m.check && m.check.why ? m.check.why : m.state === "memory" ? `About ${Math.ceil(m.gb + 4)} GB of memory in total` : m.check && m.check.ok ? `Tested here in ${m.check.seconds} seconds` : m.tested ? m.tested : "");
  if (more) what.append(say("small", more));
  const li = make("li", {}, make("div", {}, say("strong", m.name), say("small", `${m.maker}. Design: ${m.design || "not stated"}. Licence: ${m.licence || "not stated"}.`)), say("span", m.params ? `${num(m.params)}B` : "", "num"), say("span", m.gb ? `${num(Math.round(m.gb * 10) / 10)} GB` : "", "num gb"), what);
  if (S.owner && (m.state === "fits" || (m.state === "failed" && m.gb <= (m.moe ? M.disk_limit_gb : M.limit_gb)))) li.append(make("button", { type: "button", textContent: m.state === "failed" ? "Try again" : "Add and keep", onclick: () => add({ id: m.id }) }));
  if (S.owner && m.state === "installed") li.append(make("button", { type: "button", className: "plain", textContent: "Remove", onclick: async () => { const r = await fetch("/api/admin/models/" + m.id, { method: "DELETE", headers: head() }); if (!r.ok) $("model-problem").textContent = (await r.json()).error; shelf(); refresh(); } }));
  return li;
}
async function add(body) { $("model-problem").textContent = ""; if (await post("/api/admin/models", body, $("model-problem"))) { $("repo").value = ""; $("filter").value = ""; shelf(); } }
function list() {
  const f = $("filter").value, t = $("find").value.trim().toLowerCase(), n = { adding: 0, installed: 1, api: 2, fits: 3, failed: 4, memory: 5, large: 6, nofile: 7 };
  const all = M.models.filter(m => (!f || m.state === f || (f === "installed" && (m.state === "api" || m.state === "adding"))) && (!t || (m.name + " " + m.maker + " " + (m.design || "")).toLowerCase().includes(t))).sort((a, b) => n[a.state] - n[b.state]);
  const some = full || t || f ? all : all.slice(0, 14); $("models").replaceChildren(...some.map(row)); $("more").hidden = some.length === all.length; $("more").textContent = `Show all ${all.length}`;
  const c = s => M.models.filter(m => s.includes(m.state)).length;
  $("model-count").textContent = `${M.models.length} models: ${c(["installed", "api"])} ready, ${c(["fits", "adding"])} more can be fetched and run on this server (${M.ram_gb} GB of memory), ${c(["memory"])} need more memory, ${c(["large"])} need a large server or an API${c(["nofile"]) ? `, ${c(["nofile"])} have no ready-made file` : ""}.`;
}
async function shelf() { const r = await fetch("/api/models"); if (!r.ok) return; const was = M.models.filter(m => m.state === "adding").length; M = await r.json(); list(); if (was > M.models.filter(m => m.state === "adding").length) refresh(); }
$("filter").addEventListener("change", list); $("find").addEventListener("input", list); $("more").addEventListener("click", () => { full = true; list(); });
$("add-form").addEventListener("submit", e => { e.preventDefault(); add({ repo: $("repo").value }); });

// ---------- owner ----------
const keep = k => { key = k; try { k ? sessionStorage.setItem("key", k) : sessionStorage.removeItem("key"); } catch {} };
$("owner").addEventListener("click", async () => { if (S.owner) { keep(""); await refresh(); list(); } else { $("owner-form").hidden = !$("owner-form").hidden; if (!$("owner-form").hidden) $("key").focus(); } });
$("owner-form").addEventListener("submit", async e => { e.preventDefault(); keep($("key").value.trim()); $("key").value = ""; await refresh(); if (!S.owner) { keep(""); $("owner-problem").textContent = "That key is not right. It is ADMIN_TOKEN in the .env file on the server."; } else { $("owner-problem").textContent = ""; $("owner-form").hidden = true; list(); $("mod-h").scrollIntoView(); } });

refresh().then(shelf); setInterval(() => { if (document.hidden) return; if (!busy) refresh(); if (M.models.some(m => m.state === "adding")) shelf(); }, 8000);
