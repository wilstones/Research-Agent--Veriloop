/*
 * VeriLoop authorship header
 * Authors: Willie Matombo, Tino Abel Tembo, Thelma Munyuki (joint)
 * AI disclosure: this file was generated with an AI assistant (Claude, Anthropic) following our instructions.
 * Human contribution: we specified the pages (research, check a report, history, monitor), tested them in the browser and asked for the progress messages that explain failures (no citations, unreadable pages).
 */
// VeriLoop web client: no build step, no dependencies.
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const store = {
  get(k) { try { return localStorage.getItem(k); } catch { return null; } },
  set(k, v) { try { localStorage.setItem(k, v); } catch { /* private mode */ } },
};
const state = { key: store.get("veriloop.key") || "", config: null, job: null, verdicts: new Map(), es: null };
const LABEL_CLASS = { "SUPPORTS": "v-sup", "REFUTES": "v-ref", "NOT ENOUGH INFO": "v-nei" };
const LABEL_TEXT = { "SUPPORTS": "Supported", "REFUTES": "Contradicted by its source", "NOT ENOUGH INFO": "Not backed by its source" };
const MODE_HINT = {
  veriloop: "Rules, then our trained model, then Claude only for claims the model is unsure about.",
  veriloop_llm: "Claude checks every claim. Most accurate per claim, highest cost.",
  veriloop_local: "Only our trained model checks claims. Free and fast, less accurate.",
  multi: "Research and citations only, no checking. For comparison.",
};

async function api(path, opts = {}) {
  const headers = { "Content-Type": "application/json", ...(state.key ? { "X-API-Key": state.key } : {}) };
  const r = await fetch(path, { ...opts, headers: { ...headers, ...(opts.headers || {}) } });
  if (r.status === 401) { openKey(); throw new Error("This server needs an API key. Enter it and try again."); }
  if (!r.ok) { let d = ""; try { d = (await r.json()).detail; } catch {} throw new Error(typeof d === "string" && d ? d : `Request failed (${r.status})`); }
  return r.json();
}

// ---------------------------------------------------------------- views
function show(view) {
  $$(".tabs button").forEach(b => b.setAttribute("aria-selected", String(b.dataset.view === view)));
  const desk = view === "research" || view === "verify";
  $("#desk").hidden = !desk;
  $("#historyView").hidden = view !== "history";
  $("#monitorView").hidden = view !== "monitor";
  $("#researchForm").hidden = view !== "research";
  $("#verifyForm").hidden = view !== "verify";
  if (view === "history") loadHistory();
  if (view === "monitor") loadMonitor();
}
$$(".tabs button").forEach(b => b.addEventListener("click", () => show(b.dataset.view)));
$$("#modeSeg input").forEach(i => i.addEventListener("change", () => { $("#modeHint").textContent = MODE_HINT[i.value]; }));

// ---------------------------------------------------------------- key dialog
function openKey() { $("#keyInput").value = state.key; $("#keyDialog").showModal(); }
$("#keyBtn").addEventListener("click", openKey);
$("#keyDialog").addEventListener("close", () => {
  if ($("#keyDialog").returnValue === "ok") { state.key = $("#keyInput").value.trim(); store.set("veriloop.key", state.key); }
});

// ---------------------------------------------------------------- config
async function loadConfig() {
  try {
    const c = await api("/api/config");
    state.config = c;
    $("#keyBtn").hidden = !c.auth_required;
    const names = ["Rules", c.local_verifier ? "Trained model" : null, ...c.llm_tiers.map(t => cap(t.name))].filter(Boolean);
    $("#tiers").innerHTML = names.map(n => `<b>${esc(n)}</b>`).join('<span aria-hidden="true">›</span>');
    if (c.demo) {
      addStep("Offline demo: the agents and Claude tiers are scripted; the trained model, rules, cascade and repair are real.", "warn");
      $("#query").value = "When is the holiday comedy released, who is making it, and what did it cost?";
      $("#effort").value = "low";
    } else if (!c.api_key_configured) {
      addStep("No Anthropic API key on the server: research and Claude tiers are off. Local-only checking still works.", "warn");
    }
  } catch (e) { addStep(e.message, "err"); }
}

// ---------------------------------------------------------------- timeline
const timeline = $("#timeline");
const agentRows = new Map();
function addStep(text, cls = "", sub = "") {
  const li = document.createElement("li");
  li.className = cls;
  li.innerHTML = esc(text) + (sub ? `<small>${esc(sub)}</small>` : "");
  timeline.append(li);
  return li;
}
function describe(type, d) {
  switch (type) {
    case "job_started": return d.kind === "verify" ? [`Checking a report with ${d.references} sources`] : [`Started: ${modeName(d.mode)}, ${d.effort} depth`];
    case "plan_saved": return [`Plan saved (${(d.plan?.subtasks || []).length} subtasks)`, d.plan?.approach];
    case "round_started": return [`Research round ${d.round}: ${d.tasks} agents searching`, d.rationale];
    case "lead_completed": return ["Draft report written", "done"];
    case "citations_completed": return d.method === "none" ? [`No citations could be attached (${d.sentences ?? "?"} sentences): see the logs`, "warn"]
      : [`Citations added (${d.inserted}${d.method === "text-match" ? ", by text match" : ""}${d.sentences ? ` of ${d.sentences} sentences` : ""})`, d.method === "agent" ? "done" : "warn"];
    case "verify_started": return [`Checking ${d.claims} cited sentences` + (d.atomic_claims && d.atomic_claims !== d.claims ? ` (${d.atomic_claims} atomic claims)` : "")];
    case "verify_prepared": return [`Read ${d.sources} sources` + (d.unreadable ? `, ${d.unreadable} unreadable` : ""), d.unreadable ? "warn" : "done"];
    case "tier_completed": return d.tier === "local"
      ? [`Trained model decided ${d.decided}, sent ${d.escalated} up`, "done"]
      : [`${cap(d.tier)} checked ${d.called}, decided ${d.decided}`, "done", d.spent_usd ? `$${d.spent_usd.toFixed(4)} so far` : ""];
    case "verify_completed": return [`${d.supported} of ${d.claims} sentences supported`, d.supported === d.claims ? "done" : "warn"];
    case "repair_planned": return [`Repairing: ${fmtCounts(d.by_action)}`, "", `Origins: ${fmtCounts(d.by_origin)}`];
    case "repair_completed": return [`Repair round ${d.round} applied ${d.edits} fixes`, "done"];
    case "budget_exhausted": return ["Token budget reached; finishing with what was found", "warn"];
    case "job_completed": return [`Finished in ${d.duration_s}s` + (d.cost_usd?.total != null ? `, $${d.cost_usd.total.toFixed(3)}` : ""), "done"];
    case "job_failed": return [`Failed: ${d.error}`, "err"];
    default: return null;
  }
}
function onEvent(type, d) {
  if (type === "subagent_started" || type === "subagent_search" || type === "subagent_completed") {
    let row = agentRows.get(d.id);
    if (!row) { row = addStep("", ""); row._n = 0; agentRows.set(d.id, row); row._obj = d.objective || ""; }
    if (type === "subagent_search") row._n++;
    const done = type === "subagent_completed";
    row.className = done ? "done" : "";
    row.innerHTML = `${esc(shorten(row._obj, 70))}<small>${done ? `${d.findings} findings from ${d.sources} sources` : `${row._n} searches`}</small>`;
    return;
  }
  const r = describe(type, d);
  if (r) addStep(r[0], r[1] || "", r[2] || "");
}
function follow(jobId) {
  if (state.es) state.es.close();
  timeline.innerHTML = ""; agentRows.clear();
  const es = new EventSource(`/api/jobs/${jobId}/events` + (state.key ? `?key=${encodeURIComponent(state.key)}` : ""));
  state.es = es;
  const types = ["job_started", "plan_saved", "round_started", "subagent_started", "subagent_search", "subagent_completed",
    "lead_completed", "citations_completed", "verify_started", "verify_prepared", "tier_completed", "verify_completed",
    "repair_planned", "repair_completed", "budget_exhausted", "job_completed", "job_failed"];
  types.forEach(t => es.addEventListener(t, ev => { try { onEvent(t, JSON.parse(ev.data).data); } catch {} }));
  es.addEventListener("end", async () => { es.close(); await openJob(jobId, false); setBusy(false); });
  es.onerror = () => { /* the browser reconnects with Last-Event-ID */ };
}

// ---------------------------------------------------------------- submit
function setBusy(b) { $$(".composer .primary").forEach(x => { x.disabled = b; }); }
$("#researchForm").addEventListener("submit", async e => {
  e.preventDefault();
  setBusy(true);
  try {
    const mode = $("#modeSeg input:checked").value;
    const { job_id } = await api("/api/research", { method: "POST", body: JSON.stringify({ query: $("#query").value, effort: $("#effort").value, mode }) });
    location.hash = `job=${job_id}`;
    resetSheet("Researching…");
    follow(job_id);
  } catch (err) { addStep(err.message, "err"); setBusy(false); }
});
$("#verifyForm").addEventListener("submit", async e => {
  e.preventDefault();
  setBusy(true);
  try {
    const body = { text: $("#vtext").value, tiers: $("#tierSeg input:checked").value };
    if (state.sampleSources && $("#vtext").value === SAMPLE.text) body.sources = SAMPLE.sources;
    const { job_id } = await api("/api/verify", { method: "POST", body: JSON.stringify(body) });
    location.hash = `job=${job_id}`;
    resetSheet("Checking…");
    follow(job_id);
  } catch (err) { addStep(err.message, "err"); setBusy(false); }
});
const SAMPLE = {
  text: `# Holiday comedy release\n\nThe movie will be released on 25 November 2015 [1]. Columbia Pictures will distribute the film [1]. Good Universe and Point Grey Pictures are producing it [2]. Principal photography took place in Boston over ten weeks [2].\n\n## Sources\n\n1. [Studio announcement](https://example.com/studio-news/holiday-comedy)\n2. [Production notes](https://example.org/production/holiday-comedy)\n`,
  sources: {
    "https://example.com/studio-news/holiday-comedy": "Studio announcement. The holiday comedy finished filming in early spring and entered post-production in April. Good Universe and Point Grey Pictures are producing the film, which Columbia Pictures will release on November 20, 2015. A first trailer is expected in the summer.",
    "https://example.org/production/holiday-comedy": "Production notes. Good Universe and Point Grey Pictures are producing the film, a holiday comedy written by the director. Principal photography took place in New York over eight weeks.",
  },
};
$("#loadSample").addEventListener("click", () => { $("#vtext").value = SAMPLE.text; state.sampleSources = true; });

// ---------------------------------------------------------------- rendering
function resetSheet(msg) {
  $("#summary").hidden = true;
  $("#report").innerHTML = `<p class="muted">${esc(msg)}</p>`;
  $("#detail").innerHTML = `<p class="muted">Select an underlined sentence to see the evidence.</p>`;
}
async function openJob(id, followIfRunning = true) {
  const job = await api(`/api/jobs/${id}`);
  state.job = job;
  if (job.status === "failed") { resetSheet(`This job failed: ${job.error || "unknown error"}`); return; }
  if (job.status !== "completed") { resetSheet("Still running…"); if (followIfRunning) { setBusy(true); follow(id); } return; }
  render(job.result);
}
function render(res) {
  const ver = res.verification;
  state.verdicts = new Map((ver?.verdicts || []).map(v => [v.claim_id, v]));
  const text = res.verified_report || res.report || "";
  const claims = (ver?.claims || []).filter(c => c.parent == null);
  $("#report").innerHTML = renderMarkdown(text, claims);
  $$("#report .claim").forEach(el => el.addEventListener("click", () => select(Number(el.dataset.id))));
  $$("#report .claim").forEach(el => el.addEventListener("keydown", ev => { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); select(Number(el.dataset.id)); } }));
  renderSummary(res);
  const firstBad = (ver?.verdicts || []).find(v => !v.supported);
  if (firstBad) select(firstBad.claim_id, false);
  else if (ver && !(ver.verdicts || []).length) $("#detail").innerHTML = `<p class="muted">No sentence in this report carries a citation, so there was nothing to check. The citation step found no source that clearly supports the text; see Progress for details, or try again.</p>`;
  else $("#detail").innerHTML = ver ? `<p class="muted">Every cited sentence is supported by its source. Select one to see the evidence.</p>` : `<p class="muted">This run did not check citations (pipeline: ${esc(modeName(res.mode))}).</p>`;
}
function renderSummary(res) {
  const s = res.verification?.summary;
  if (!s) { $("#summary").hidden = true; return; }
  const pct = s.faithfulness == null ? "–" : Math.round(s.faithfulness * 100) + "%";
  const L = s.labels || {};
  const n = s.claims || 1;
  const bar = [["SUPPORTS", "var(--sup)"], ["REFUTES", "var(--ref)"], ["NOT ENOUGH INFO", "var(--nei)"]]
    .map(([k, c]) => `<i style="width:${(100 * (L[k] || 0) / n).toFixed(1)}%;background:${c}" title="${LABEL_TEXT[k]}: ${L[k] || 0}"></i>`).join("");
  const by = Object.entries(s.decided_by || {}).map(([k, v]) => `${tierName(k)} ${v}`).join(", ");
  const g = s.guarantee || {};
  const guarantee = !g.certified ? "not calibrated (default thresholds)"
    : g.reference === "claude" ? `the trained model passes at most ${Math.round(g.alpha * 100)}% of claims Claude would reject (confidence ${Math.round((1 - g.delta) * 100)}%, measured on ${g.n_calibration} claims Claude checked)`
    : `at most ${Math.round(g.alpha * 100)}% of unsupported claims pass (confidence ${Math.round((1 - g.delta) * 100)}%, ${g.n_calibration} calibration claims)`;
  const before = res.verification_before_repair;
  const cost = res.cost_usd || {};
  $("#summary").innerHTML = `
    <div class="score">${pct}<small>${s.supported} of ${s.claims} cited sentences supported${before && before.faithfulness != null && before.faithfulness !== s.faithfulness ? ` (${Math.round(before.faithfulness * 100)}% before repair)` : ""}</small><div class="split" aria-hidden="true">${bar}</div></div>
    <dl>
      <dt>Decided by</dt><dd>${esc(by || "–")}</dd>
      <dt>Sent to Claude</dt><dd>${Math.round((s.llm_call_rate || 0) * 100)}% of claims</dd>
      <dt>Guarantee</dt><dd>${esc(guarantee)}</dd>
      <dt>Cost</dt><dd>${cost.total != null ? `$${cost.total.toFixed(3)} (checking $${(cost.verification || 0).toFixed(4)})` : `$${(cost.verification || s.cost_usd || 0).toFixed(4)}`}</dd>
    </dl>`;
  $("#summary").hidden = false;
}
function select(id, scroll = true) {
  $$("#report .claim.active").forEach(e => e.classList.remove("active"));
  const el = $(`#report .claim[data-id="${id}"]`);
  if (el) { el.classList.add("active"); if (scroll && window.innerWidth < 1100) $("#detail").scrollIntoView({ behavior: "smooth" }); }
  const v = state.verdicts.get(id);
  if (!v) return;
  const tiers = ["rules", ...((state.config?.local_verifier) ? ["local"] : []), ...((state.config?.llm_tiers) || []).map(t => t.name)];
  const byTier = Object.fromEntries((v.path || []).map(p => [p.tier, p]));
  const decider = v.decided_by.split("(")[0];
  const rungs = tiers.map(t => {
    if (t === "rules") {
      const r = v.rules || {};
      const flagged = (r.reasons || []).length;
      return `<div class="rung ${decider === "rules" ? "decider" : ""}"><span class="t">Rules</span><span class="bar-wrap"><i style="width:${decider === "rules" ? 100 : flagged ? 50 : 8}%"></i></span><span class="lab">${decider === "rules" ? "decided" : flagged ? `${flagged} flag${flagged > 1 ? "s" : ""}` : "clear"}</span></div>`;
    }
    const p = byTier[t];
    if (!p) return `<div class="rung skipped"><span class="t">${esc(tierName(t))}</span><span class="bar-wrap"></span><span class="lab">not needed</span></div>`;
    const lab = p.error ? (p.error === "budget" ? "over budget" : "failed") : `${short(p.label)} ${Math.round(p.confidence * 100)}%`;
    return `<div class="rung ${decider === t ? "decider" : ""}"><span class="t">${esc(tierName(t))}</span><span class="bar-wrap"><i style="width:${p.error ? 0 : Math.round(p.confidence * 100)}%"></i></span><span class="lab">${esc(lab)}${p.cached ? " · cached" : ""}</span></div>`;
  }).join("");
  const srcs = (v.urls || []).map(u => `<li><a href="${attr(u)}" target="_blank" rel="noopener">${esc(u)}</a> <span class="st">${esc(statusText(v.source_status?.[u]))}</span></li>`).join("");
  const quote = v.quote || v.evidence;
  const reasons = (v.rules?.reasons || []).map(r => `<li>${esc(r)}</li>`).join("");
  const origin = v.origin ? `<section><h4>Where it went wrong</h4><p class="muted">${esc(originText(v.origin))}${v.repair ? `. Fix: ${esc(v.repair)}` : ""}.</p></section>` : "";
  $("#detail").innerHTML = `
    <span class="verdict ${LABEL_CLASS[v.label]}">${esc(LABEL_TEXT[v.label])}</span>${v.conflict ? ' <span class="verdict v-nei">Sources disagree</span>' : ""}${v.degraded ? ' <span class="verdict v-nei">Outside guarantee</span>' : ""}
    <h3>${esc(v.claim)}</h3>
    <section><h4>Who decided</h4><div class="ladder">${rungs}</div></section>
    ${quote ? `<section><h4>${v.quote ? "What the source says (quoted by the checker)" : "Closest passage in the source"}</h4><blockquote class="quote">${esc(shorten(quote, 700))}</blockquote></section>` : ""}
    ${reasons ? `<section><h4>Automatic checks</h4><ul class="reasons">${reasons}</ul></section>` : ""}
    ${origin}
    <section><h4>Cited sources</h4><ul class="srcs">${srcs}</ul></section>
    ${v.cost_usd ? `<p class="muted">Checking this sentence cost $${v.cost_usd.toFixed(5)}.</p>` : ""}`;
}

// minimal markdown with claim highlighting by character span
function renderMarkdown(text, claims) {
  const S = "\u0001", M = "\u0002", E = "\u0003";
  const sorted = [...claims].sort((a, b) => b.span[0] - a.span[0]);
  let t = text;
  for (const c of sorted) {
    const [a, b] = c.span;
    if (a < 0 || b > t.length || a >= b) continue;
    t = t.slice(0, a) + S + c.id + M + t.slice(a, b) + E + t.slice(b);
  }
  const lines = t.split("\n");
  let html = "", inList = null, inTable = false, para = [];
  const flushPara = () => { if (para.length) { html += `<p>${inline(para.join(" "))}</p>`; para = []; } };
  const closeList = () => { if (inList) { html += `</${inList}>`; inList = null; } };
  const closeTable = () => { if (inTable) { html += "</tbody></table>"; inTable = false; } };
  let inRefs = false;
  for (const raw of lines) {
    const line = raw.replace(/\s+$/, "");
    const h = line.match(/^(#{1,6})\s+(.*)$/);
    if (h) { flushPara(); closeList(); closeTable(); const lvl = Math.min(3, h[1].length); inRefs = /^(sources|references)$/i.test(h[2].trim()); html += `<h${lvl}>${inline(h[2])}</h${lvl}>`; continue; }
    if (/^\s*\|/.test(line)) {
      flushPara(); closeList();
      if (/^\s*\|?\s*:?-{2,}/.test(line)) continue;
      const cells = line.trim().replace(/^\||\|$/g, "").split("|");
      if (!inTable) { html += `<table><tbody>`; inTable = true; }
      html += `<tr>${cells.map(c => `<td>${inline(c.trim())}</td>`).join("")}</tr>`;
      continue;
    }
    closeTable();
    const li = line.match(/^\s*([-*+]|\d+[.)])\s+(.*)$/);
    if (li) {
      flushPara();
      const kind = /\d/.test(li[1]) ? "ol" : "ul";
      if (inList !== kind) { closeList(); html += `<${kind}${inRefs ? ' class="refs"' : ""}>`; inList = kind; }
      html += `<li>${inline(li[2])}</li>`;
      continue;
    }
    if (!line.trim()) { flushPara(); closeList(); continue; }
    closeList();
    para.push(line.trim());
  }
  flushPara(); closeList(); closeTable();
  return html.replace(new RegExp(`${S}(\\d+)${M}([\\s\\S]*?)${E}`, "g"), (_, id, body) => {
    const v = state.verdicts.get(Number(id));
    const cls = v ? LABEL_CLASS[v.label] : "";
    const rep = v && v.origin ? " repaired" : "";
    return `<span class="claim ${cls}${rep}" data-id="${id}" tabindex="0" role="button" aria-label="${attr(v ? LABEL_TEXT[v.label] : "claim")}">${body}</span>`;
  });
}
function inline(s) {
  let out = esc(s);
  out = out.replace(/\[([^\]]+)\]\((https?:[^)\s]+)\)/g, (_, t, u) => `<a href="${attr(u)}" target="_blank" rel="noopener">${t}</a>`);
  out = out.replace(/\s?\[(\d+(?:\s*,\s*\d+)*)\](?!\()/g, (_, n) => `<sup class="cite">[${n}]</sup>`);
  out = out.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>").replace(/(^|[^*])\*([^*\s][^*]*)\*/g, "$1<em>$2</em>");
  out = out.replace(/`([^`]+)`/g, "<code>$1</code>");
  return out;
}

// ---------------------------------------------------------------- history & monitor
async function loadHistory() {
  try {
    const jobs = await api("/api/jobs?limit=100");
    $("#jobsBody").innerHTML = jobs.length ? jobs.map(j => `<tr data-id="${attr(j.id)}" tabindex="0"><td>${new Date(j.created_at * 1000).toLocaleString()}</td><td>${j.kind === "verify" ? "Check" : esc(modeName(j.mode))}</td><td>${esc(shorten(j.query, 120))}</td><td><span class="status ${attr(j.status)}">${esc(j.status)}</span></td></tr>`).join("")
      : `<tr><td colspan="4" class="muted">No jobs yet. Start one from Research or Check a report.</td></tr>`;
    $$("#jobsBody tr[data-id]").forEach(tr => {
      const open = () => { location.hash = `job=${tr.dataset.id}`; show("research"); openJob(tr.dataset.id); };
      tr.addEventListener("click", open);
      tr.addEventListener("keydown", e => { if (e.key === "Enter") open(); });
    });
  } catch (e) { $("#jobsBody").innerHTML = `<tr><td colspan="4">${esc(e.message)}</td></tr>`; }
}
async function loadMonitor() {
  try {
    const m = await api("/api/monitor");
    const p = m.policy || {}, c = m.calibration || {}, a = m.audit || {}, t = m.totals || {};
    const pctf = x => x == null ? "–" : (x * 100).toFixed(1) + "%";
    $("#monitorBody").innerHTML = `<div class="mon">
      <div><h3>Guarantee</h3><dl>
        <dt>Status</dt><dd>${p.certified ? `<span class="ok">Calibrated</span>${p.reference === "claude" ? " against Claude's verdicts" : ""}` : "Not calibrated: use Improve now below, or python -m training.calibrate"}</dd>
        <dt>Target</dt><dd>${p.alpha != null ? `at most ${pctf(p.alpha)} missed, confidence ${pctf(1 - p.delta)}` : "–"}</dd>
        <dt>Calibration claims</dt><dd>${p.n_calibration || 0}</dd>
        <dt>Measured miss rate</dt><dd>${pctf(c.miss_rate)} (95% upper ${pctf(m.miss_rate_upper_95)})</dd>
        <dt>Sent to Claude</dt><dd>${pctf(c.llm_rate)}</dd>
        <dt>Thresholds</dt><dd>model accepts support at ${p.local_support ?? "–"}, refutation at ${p.local_refute ?? "–"}${Object.entries(p.llm || {}).map(([k, v]) => `; ${cap(k)} at ${v}`).join("")}</dd>
      </dl></div>
      <div><h3>Live audit</h3><dl>
        <dt>Audited claims</dt><dd>${a.audited || 0}</dd>
        <dt>Model said supported</dt><dd>${a.local_supports_audited || 0}</dd>
        <dt>Top tier disagreed</dt><dd>${a.rejected_by_top_tier ?? 0} (${pctf(a.rate)})</dd>
        <dt>Drift</dt><dd>${a.drift_alarm ? '<span class="alarm">Above calibration: recalibrate</span>' : '<span class="ok">Within calibration</span>'}</dd>
      </dl></div>
      <div><h3>Recent jobs</h3><dl>
        <dt>Jobs</dt><dd>${t.jobs || 0}</dd>
        <dt>Sentences checked</dt><dd>${t.claims || 0} (${t.supported || 0} supported)</dd>
        <dt>Decided by</dt><dd>${esc(Object.entries(t.decided_by || {}).map(([k, v]) => `${tierName(k)} ${v}`).join(", ") || "–")}</dd>
        <dt>Repairs</dt><dd>${t.repairs || 0}</dd>
        <dt>Checking cost</dt><dd>$${(t.verification_cost_usd || 0).toFixed(4)}</dd>
      </dl></div>
      <div id="improveCard"><h3>Trained model</h3><p class="muted">Loading…</p></div></div>`;
    loadImprove();
  } catch (e) { $("#monitorBody").innerHTML = `<p>${esc(e.message)}</p>`; }
}
let improveTimer = null;
async function loadImprove() {
  const card = $("#improveCard");
  if (!card) return;
  try {
    const s = await api("/api/improve");
    const st = s.status || {}, rep = st.report || {}, cal = rep.calibration || {};
    const ready = s.labels >= s.needed;
    const pctf = x => x == null ? "–" : (x * 100).toFixed(0) + "%";
    const last = st.state === "done" ? esc(st.step) : st.state === "failed" ? `<span class="alarm">${esc(st.step || "failed")}</span>`
      : s.running ? esc(st.step || "Working…") : "Not run yet";
    card.innerHTML = `<h3>Trained model</h3><dl>
        <dt>In use</dt><dd>${esc(s.active_model.replace(/^models\//, ""))}</dd>
        <dt>Claude-labelled claims</dt><dd>${s.labels} ${ready ? '<span class="ok">enough to learn from</span>' : `(${s.needed} needed)`}</dd>
        <dt>Last run</dt><dd>${last}</dd>
        ${cal.local_decides != null ? `<dt>Settles alone</dt><dd>${pctf(cal.local_decides)} of claims</dd>` : ""}
      </dl>
      <p class="muted">Retrains the model on Claude's verdicts from your own runs, keeps it only if it agrees with Claude more often, then recalibrates the thresholds. Takes 15–30 minutes; jobs keep running.</p>
      <p id="improveMsg" class="muted" role="status"></p><button id="improveBtn" class="primary" ${s.running || !ready || !s.available ? "disabled" : ""}>${s.running ? "Improving…" : "Improve now"}</button>`;
    $("#improveBtn").addEventListener("click", async () => {
      try { await api("/api/improve", { method: "POST" }); loadImprove(); } catch (e) { $("#improveMsg").textContent = e.message; }
    });
    clearTimeout(improveTimer);
    if (s.running) improveTimer = setTimeout(loadImprove, 5000);
  } catch (e) { card.innerHTML = `<h3>Trained model</h3><p>${esc(e.message)}</p>`; }
}

// ---------------------------------------------------------------- utils
function esc(s) { return String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c])); }
function attr(s) { return esc(s); }
function cap(s) { return s ? s[0].toUpperCase() + s.slice(1) : s; }
function shorten(s, n) { s = String(s || ""); return s.length > n ? s.slice(0, n - 1) + "…" : s; }
function short(l) { return { "SUPPORTS": "supports", "REFUTES": "refutes", "NOT ENOUGH INFO": "not enough" }[l] || l; }
function tierName(t) { return t === "local" ? "Trained model" : t === "rules" ? "Rules" : t === "budget" ? "Budget limit" : t === "degraded" ? "Fallback" : cap(t); }
function modeName(m) { return { veriloop: "cascade", veriloop_llm: "Claude-only checking", veriloop_local: "local-only checking", multi: "no checking", single: "single agent" }[m] || m || "research"; }
function statusText(s) { return { ok: "read", provided: "provided text", snippets: "search excerpts only", dead: "dead link", blocked: "blocked", unreachable: "unreachable", empty: "no readable text", unsupported: "unsupported file type" }[s] || s || ""; }
function originText(o) { return { citation: "The sentence was right but cited the wrong source", synthesis: "The research finding was right; the report sentence drifted from it", subagent: "The research agent misread its source", unreadable: "The cited source could not be read", unsupported: "No research finding stood behind this sentence" }[o] || o; }
function fmtCounts(o) { return Object.entries(o || {}).map(([k, v]) => `${v} ${k}`).join(", ") || "none"; }

// ---------------------------------------------------------------- start
loadConfig().then(() => {
  const m = location.hash.match(/job=([a-f0-9]+)/);
  if (m) openJob(m[1]);
});
