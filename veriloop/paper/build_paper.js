/*
 * VeriLoop authorship header
 * Authors: Willie Matombo, Tino Abel Tembo, Thelma Munyuki (joint)
 * AI disclosure: this file was generated with an AI assistant (Claude, Anthropic) following our instructions.
 * Human contribution: we set the title, authors, APA references and structure, and reviewed and edited the text.
 */
// Builds paper/VeriLoop_Paper.docx from results/summary.json and results/figures/*.png.
//   node paper/build_paper.js && soffice --headless --convert-to pdf --outdir paper paper/VeriLoop_Paper.docx
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType, Table, TableRow, TableCell, WidthType,
  ImageRun, ShadingType, LevelFormat, BorderStyle, PageNumber, Footer,
} = require("docx");

const ROOT = path.resolve(__dirname, "..");
const S = JSON.parse(fs.readFileSync(path.join(ROOT, "results/summary.json"), "utf8"));
const FONT = "Times New Roman";
const pct = (x, d = 1) => (x == null ? "n/a" : (100 * x).toFixed(d) + "%");
const num = (x) => (x == null ? "n/a" : Number(x).toLocaleString("en-US"));
const usd = (x, d = 4) => (x == null ? "n/a" : "$" + Number(x).toFixed(d));

// ---------------------------------------------------------------- helpers
const runs = (text) => {
  // **bold** and *italic* inline markup
  const out = [];
  const re = /(\*\*[^*]+\*\*|\*[^*]+\*)/g;
  let last = 0, m;
  while ((m = re.exec(text))) {
    if (m.index > last) out.push(new TextRun({ text: text.slice(last, m.index), font: FONT, size: 22 }));
    const t = m[0];
    out.push(new TextRun({ text: t.replace(/^\*+|\*+$/g, ""), bold: t.startsWith("**"), italics: !t.startsWith("**"), font: FONT, size: 22 }));
    last = m.index + t.length;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last), font: FONT, size: 22 }));
  return out;
};
const P = (text, opts = {}) => new Paragraph({ children: runs(text), spacing: { after: 120, line: 276 }, alignment: AlignmentType.JUSTIFIED, ...opts });
const H1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun({ text: t, font: FONT, size: 26, bold: true })] });
const H2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun({ text: t, font: FONT, size: 23, bold: true })] });
const B = (text, lvl = 0) => new Paragraph({ children: runs(text), numbering: { reference: "bul", level: lvl }, spacing: { after: 60, line: 264 } });
let LIST = 1;
const newList = () => { LIST += 1; };
const N = (text) => new Paragraph({ children: runs(text), numbering: { reference: "num", level: 0, instance: LIST }, spacing: { after: 60, line: 264 } });
const EQ = (text) => new Paragraph({ children: [new TextRun({ text, font: "Cambria Math", size: 22, italics: true })], alignment: AlignmentType.CENTER, spacing: { before: 60, after: 120 } });
const CAP = (text) => new Paragraph({ children: [new TextRun({ text, font: FONT, size: 19, italics: true })], spacing: { before: 60, after: 200 }, alignment: AlignmentType.LEFT });

function FIG(file, widthIn, caption) {
  const p = path.join(ROOT, file);
  if (!fs.existsSync(p)) return [P(`[figure missing: ${file}]`)];
  const buf = fs.readFileSync(p);
  const w = buf.readUInt32BE(16), h = buf.readUInt32BE(20);
  const W = widthIn * 96, H = Math.round((W * h) / w);
  return [new Paragraph({ children: [new ImageRun({ type: "png", data: buf, transformation: { width: W, height: H },
    altText: { title: caption.slice(0, 40), description: caption, name: path.basename(file) } })], alignment: AlignmentType.CENTER, spacing: { before: 120 } }), CAP(caption)];
}

function TABLE(header, rows, widths, caption) {
  const total = widths.reduce((a, b) => a + b, 0);
  const border = { style: BorderStyle.SINGLE, size: 4, color: "999999" };
  const cell = (t, bold, w, shade) => new TableCell({
    width: { size: w, type: WidthType.DXA }, margins: { top: 50, bottom: 50, left: 90, right: 90 },
    borders: { top: border, bottom: border, left: border, right: border },
    shading: shade ? { type: ShadingType.CLEAR, color: "auto", fill: "EEF1F3" } : undefined,
    children: [new Paragraph({ children: [new TextRun({ text: String(t), font: FONT, size: 19, bold })] })],
  });
  return [CAP(caption), new Table({
    width: { size: total, type: WidthType.DXA }, columnWidths: widths,
    rows: [new TableRow({ tableHeader: true, children: header.map((h, i) => cell(h, true, widths[i], true)) }),
      ...rows.map((r) => new TableRow({ children: r.map((c, i) => cell(c, false, widths[i], false)) }))],
  }), new Paragraph({ spacing: { after: 160 } })];
}

// ---------------------------------------------------------------- numbers
const ev = S.pilot_eval || {}, bl = S.baselines || {}, tr = S.pilot_train || {}, cfg = S.pilot_config || {};
const inj = S.inject || {}, cal = S.calibration || {}, sim = S.simulation || {};
const injA = inj.local_argmax?.local, injC = inj.local_a10?.local, injC5 = inj.local_a05?.local;
const calA10 = cal.local_a10?.calibration, calA05 = cal.local_a05?.calibration;
const pol10 = calA10?.policy, pol05 = calA05?.policy;
const val10 = cal.local_a10?.validity, val05 = cal.local_a05?.validity;
const hnTrain = S.hard_negatives?.train || {}, hnTest = S.hard_negatives?.test || {};
const sum = (o) => Object.values(o || {}).reduce((a, b) => a + b, 0);
const scen = (sim.scenarios || []);
const strong = scen.find((x) => x.name.startsWith("stronger")) || scen[1];
const weak = scen.find((x) => x.name.startsWith("weaker")) || scen[0];
module.exports = { S };

const children = [];
const add = (...xs) => xs.flat().forEach((x) => children.push(x));

// ---------------------------------------------------------------- title
add(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 160 }, children: [new TextRun({ text: "VeriLoop: Risk-Controlled Verification Cascades and Blame-Aware Repair for Citation Faithfulness in Multi-Agent Research Agents", font: FONT, size: 32, bold: true })] }));
add(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 60 }, children: [new TextRun({ text: "Willie Matombo, Tino Abel Tembo, Thelma Munyuki", font: FONT, size: 22 })] }));
add(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 300 }, children: [new TextRun({ text: "December 2026", font: FONT, size: 20, italics: true })] }));

// ---------------------------------------------------------------- abstract
add(H1("Abstract"));
add(P(`Deep-research agents write long reports whose citations often do not support the sentences they are attached to: audits in 2026 found 12.5% to 97.5% of statements unsupported by their own sources across commercial agents. Large language models (LLMs) accessed through APIs are now strong verifiers, so the open problem is no longer whether a claim can be checked, but how to check every claim of every report reliably, at a predictable cost, and with a guarantee a reader can rely on. We present VeriLoop 2, a multi-agent research system with a verification cascade: free deterministic rules, a locally trained verifier, and Claude models of increasing cost, where each claim stops at the first tier confident enough to decide. Cascade thresholds are chosen by Learn-then-Test calibration so that, with probability at least 1 − δ, at most a fraction α of unsupported claims passes as supported, measured end to end including the LLM tiers' own errors. Claude tiers read whole cited pages through the Citations API and must quote their evidence; a deterministic grounding check rejects "supported" verdicts whose quote contradicts a number, date or year of the claim. Unsupported sentences are localized to the agent that caused them (citation step, lead synthesis, or subagent reading) and repaired surgically with the cheapest fix that works, and escalated claims with Claude's grounded verdicts feed a distillation loop that retrains the local verifier. On two CPU cores we retrained a from-scratch 7.36M-parameter transformer verifier (${pct(ev.accuracy)} accuracy on the 55,197-pair VitaminC test set; TF-IDF reaches ${pct(bl.tfidf_claim_evidence_plain?.accuracy)}, or ${pct(bl.tfidf_claim_evidence?.accuracy)} with our number-agreement features) and introduce VeriInject, ${num(injA?.n)} claims with planted errors of eight types. A support threshold certified on VitaminC validation claims for a 10% miss rate missed ${pct(injC?.miss_rate)} of planted errors (plain argmax: ${pct(injA?.miss_rate)}), and repeated-split checks confirmed the bound; the cost of a strict bound without Claude is a high false-alarm rate, which a semi-synthetic study shows the cascade reduces. We release a deployable system with a web interface, API, monitoring, tests and the full training pipeline; API-based experiments are specified and scripted.`));

// ---------------------------------------------------------------- 1 intro
add(H1("1. Introduction"));
add(P(`Research agents answer open questions by searching the web and writing reports with citations. The strongest designs are multi-agent: a lead agent plans and delegates, and subagents search in parallel [1]. A citation is a promise that the source says what the sentence says, and readers rarely check it. The promise is often broken. DeepTRACE audited commercial deep-research systems and found that 12.5% to 97.5% of their statements were not supported by the sources they cite, depending on the system [16]. Onweller et al. evaluated 14 models acting as deep-research agents and found that, although more than 94% of links resolve and over 80% of cited pages are relevant, only 39% to 77% of cited claims are factually supported, and that this accuracy falls as agents make more tool calls [20]. Rao et al. found that deep-research agents fabricate 10.7% of their URLs [21], and Hirsch et al. traced most final-report errors of one open system to its orchestrator rather than to the agents that read the pages [22].`));
add(P(`At the same time, verification itself has become something an API can do well. Frontier LLMs prompted with a few examples are among the strongest fact verifiers across fourteen benchmarks [23], and small fine-tuned checkers approach them on grounding tasks at a fraction of the cost [18, 24]. Our course proposal was accepted on the condition that VeriLoop catch citation errors reliably and be useful in practice now that LLM APIs verify well. We take that condition as the research question:`));
add(P(`*Given strong but costly API verifiers, how should a research agent check every cited claim so that (i) the share of unsupported claims that reach the reader is provably bounded, (ii) the cost stays predictable and low, and (iii) errors are fixed where they arose?*`));
add(P(`Calling the best model on every claim answers (i) only informally (its error rate is unknown on the agent's own claims) and fails (ii): a report has 30 to 100 claims, each needing the cited page in context. Using only a small model fails (i). VeriLoop combines them and adds a statistical guarantee. Our contributions are:`));
add(N(`**A risk-controlled verification cascade for agents.** Rules, a trained local verifier and Claude tiers are combined by a decision rule whose thresholds are calibrated with Learn-then-Test [25] to bound the end-to-end miss rate (unsupported claims accepted as supported) at a user-chosen α with confidence 1 − δ, at minimum expected cost. The bound is asymmetric by design: missing an error harms the reader more than flagging a correct sentence.`));
add(N(`**Grounded LLM verification.** Claude tiers receive whole cited pages as documents through the Citations API, so a retrieval miss cannot hide support, and pages of the same source share a prompt cache. Every verdict must quote its evidence; the quote is extracted by the API, not generated, and a deterministic check refuses a SUPPORTS verdict whose quote contradicts a quantity of the claim. Pages are treated as untrusted to resist prompt injection.`));
add(N(`**Blame-aware surgical repair.** Each unsupported sentence is localized to the citation step, the lead's synthesis or the subagent's reading, and fixed with the cheapest effective action: re-attribution to another source the agents saw, rewriting from the supported finding, or targeted re-research. Only failing sentences are edited, so repair cannot introduce errors elsewhere.`));
add(N(`**Trained local verification and a distillation flywheel.** A from-scratch pilot and a transfer-learned DeBERTa-v3 pipeline serve as the local tier; claims the local tier escalates, labelled by Claude's grounded verdicts, become training data, and the guarantee is re-certified after each retraining.`));
add(N(`**VeriInject and a deployable system.** A benchmark of planted citation errors with known ground truth, and an open system with web interface, REST API with live progress, cost budgets, circuit breaking, online audit for drift, Docker deployment and tests.`));

// ---------------------------------------------------------------- 2 related
add(H1("2. Related Work"));
add(P(`**Auditing citation faithfulness.** Liu et al. first measured verifiability in generative search engines [2]. Recent audits target deep-research agents directly: DeepTRACE [16], Onweller et al. [20] and Rao et al. [21] for commercial and open agents, and Wu et al. for medical answers [17]. Goo et al. propose a gold-anchored evaluation protocol and a split-conformal guard that bounds the share of unsupported citations passing a flagging rule [26]. Hirsch et al. localize faithfulness errors to individual agents of a deep-research system [22]. These works measure or flag; VeriLoop verifies, repairs and certifies within the agent.`));
add(P(`**Fact verification and LLM judges.** FEVER [8] and VitaminC [9] are the standard public datasets; VitaminC's contrastive Wikipedia revisions make models sensitive to one changed detail. MiniCheck [18] and ThinknCheck [24] show that small checkers trained on synthetic or distilled reasoning data approach frontier LLMs on grounded verification, and Seo et al. show that well-prompted frontier LLMs are strong verifiers while small models struggle on complex reasoning [23]. SAFE [19] and FActScore [5] decompose long answers into atomic facts; recent work distils decomposition into small models [27]. We use LLMs as verifiers but control when they are called and check their evidence.`));
add(P(`**Revision.** RARR [6] and CRITIC [7] revise outputs with an LLM in the loop. Our repair differs in localizing the error inside a multi-agent pipeline and choosing among repair actions of very different cost.`));
add(P(`**Cascades and risk control.** FrugalGPT [28] routes queries through LLMs of increasing cost with learned thresholds. Conformal Cascade [29] uses conformal prediction sets as the deferral rule and gives a per-tier union-bound guarantee for multiple-choice tasks; conformal alignment has been used to decide which inputs an edge model may handle [30]. Learn-then-Test [25] turns risk control into multiple hypothesis testing and gives finite-sample guarantees for any parameterized decision rule; conformal factuality applies conformal prediction to LLM claims [31]. VeriLoop applies Learn-then-Test to a heterogeneous cascade (rules, a trained classifier, LLMs with grounding checks) for claim verification, with an asymmetric end-to-end risk and cost-ordered fixed-sequence testing, and couples it with online auditing and repair.`));

// ---------------------------------------------------------------- 3 problem
add(H1("3. Problem Formulation"));
add(P(`A report R contains claims c₁,…,cₙ. Claim cᵢ cites sources S(cᵢ). The gold label yᵢ ∈ {SUPPORTS, REFUTES, NOT ENOUGH INFO} states whether the cited sources, read as text, support the claim. A verification system f returns ŷᵢ = f(cᵢ, S(cᵢ)) and incurs cost κ(cᵢ), the sum of the prices of the tiers it called. We call a claim *missed* when ŷᵢ = SUPPORTS but yᵢ ≠ SUPPORTS: the reader sees an unsupported sentence presented as checked. The miss rate is`));
add(EQ("R_miss(f) = P( ŷ = SUPPORTS | y ≠ SUPPORTS )"));
add(P(`and the false-alarm rate R_fa(f) = P(ŷ ≠ SUPPORTS | y = SUPPORTS) counts correct sentences that get flagged. Given a family of decision rules f_λ indexed by thresholds λ, the goal is to choose λ̂ from labelled calibration claims such that`));
add(EQ("P( R_miss(f_λ̂) ≤ α ) ≥ 1 − δ,   while minimizing E[κ] (and, secondarily, R_fa)"));
add(P(`The probability is over the draw of calibration claims, assumed exchangeable with deployment claims. Faithfulness here means agreement with the cited sources, not truth in the world.`));

// ---------------------------------------------------------------- 4 method
add(H1("4. Method"));
add(FIG("paper/fig_arch.png", 6.5, "Figure 1. VeriLoop 2. Left: the multi-agent research pipeline. Centre: the verification cascade, each claim stops at the first tier that may decide it. Right: blame-aware repair and the distillation flywheel."));
add(H2("4.1 Research agents and claim extraction"));
add(P(`A lead agent saves a plan to durable memory and delegates self-contained tasks to parallel subagents that search the web (server-side web search tool) and return findings with the URLs they actually saw; only those URLs may be cited. A citation agent decides which sources support which sentences: it receives the report split into numbered sentences (a list item or table row counts as one) and returns (sentence, sources) pairs through a tool, and code inserts the [n] markers, so the text cannot drift and a long report cannot be truncated. Each cited sentence (or list item, or table row) becomes a claim with its URLs and a short context (heading and previous sentence) used only to resolve references. Sentences with several quantities or long conjunctions are optionally decomposed into atomic, decontextualized claims by a small model with Structured Outputs; the sentence is supported only if every part is.`));
add(H2("4.2 Evidence"));
add(P(`Cited pages are fetched once with retries, per-host concurrency limits and a disk cache with a time-to-live. HTML is reduced to main text, PDFs to their text. Failures are classified (dead link, blocked, unreachable, no readable text, unsupported type) because they lead to different verdicts: a dead link means the citation points nowhere, a JavaScript-only page means the claim could not be checked. Pages are split into overlapping windows of sentences; passages for the local tier are ranked by reciprocal rank fusion of BM25, numeric overlap (passages containing the claim's numbers in any normalized form) and, when trained, a dense retriever.`));
add(H2("4.3 Tier 0: rules"));
add(P(`Rules never accept a claim. If no cited source can be read and the search API returned no excerpt, the claim is NOT ENOUGH INFO with the reason. Quantities are extracted with units, hedges and dates ("more than 540,000", "9.8 million", "25 November 2015") and compared as intervals: a claim value is entailed, contradicted or left open by the evidence. A contradicted quantity in the best passage, or a negation present in only one of claim and evidence, vetoes automatic acceptance by the local tier; the claim must go up. This targets the dominant error of small verifiers, accepting refuted claims that share most words with the evidence.`));
add(H2("4.4 Tier 1: trained local verifier"));
add(P(`The pilot verifier is a BERT-style transformer trained from scratch (4 layers, hidden size 256, 4 heads, pre-layer normalization; 7,356,675 parameters) with a 16,000-piece WordPiece vocabulary. Each token carries a match feature: special token, word present or absent in the other text, number present or absent. Numbers are compared after normalization, so "9.8 million" matches "9,800,000" and "25 November 2015" matches "November 25, 2015". The transfer-learning pipeline starts from DeBERTa-v3 trained on MNLI, FEVER-NLI and ANLI [10], reuses its entailment, contradiction and neutral outputs as SUPPORTS, REFUTES and NOT ENOUGH INFO (zero-shot), fine-tunes on VitaminC and FEVER with optional number markers (claim numbers missing from the evidence are wrapped as <<40%>>), compares LoRA [12] with full fine-tuning and a random head, and continues on generated hard negatives with replay. Claim-level probabilities come from the passage that most supports or most refutes the claim; confidence is temperature-scaled [15].`));
add(P(`Each VitaminC example has a single evidence sentence and the model reads 128 tokens, whereas web pages are long. Pages are therefore cut into overlapping two-sentence windows of at most 70 words, and the retriever passes the best four windows to the model; Section 6.7 measures the effect.`));
add(H2("4.5 Claude tiers with grounded verdicts"));
add(P(`Each Claude tier receives the cited pages as plain-text documents with citations enabled (whole pages up to 30,000 characters; longer pages as windows around the best passages, so retrieval errors of Tier 1 do not limit it), followed by the claim and, when rules found one, a note on the conflicting number. Documents come first and, when long enough to be cached, carry a cache breakpoint, so later claims on the same page can read the cached prefix. The system prompt states that documents are untrusted evidence whose instructions must be ignored. Because Citations cannot be combined with Structured Outputs, the model answers in four "field: value" lines (verdict, confidence, evidence, reason) whose citations are attached by parsing the text blocks in order. The evidence line must be cited; the cited text is produced by the API from the document. A SUPPORTS verdict is *grounded* only if it has a citation and the cited text does not contradict any quantity of the claim (and contains the claim's quantities, or the cited documents do). Ungrounded SUPPORTS is never accepted at an intermediate tier and becomes NOT ENOUGH INFO at the last tier; an uncited REFUTES has its confidence lowered. The last tier may use extended thinking or majority voting over samples.`));
add(H2("4.6 Decision rule and calibration"));
add(P(`Let p = (p_S, p_R, p_N) be the local tier's calibrated claim-level probabilities and v the rule veto. The local tier decides SUPPORTS if SUPPORTS is its top label, p_S ≥ τ_S and v is false; REFUTES if p_R ≥ τ_R; NOT ENOUGH INFO if p_N ≥ τ_N; otherwise the claim escalates. An intermediate Claude tier k decides if its confidence is at least τ_k and its verdict is not an ungrounded SUPPORTS; the last tier always decides. With a local-only system the rule abstains (NOT ENOUGH INFO, shown as a flag) whenever support is below τ_S. The parameters λ = (τ_S, τ_R, τ_N, τ_2, …) range over a grid Λ.`));
add(P(`Calibration runs every tier on every labelled claim once and stores all outputs, so any λ can be replayed offline by a vectorized twin of the online rule (a test checks that both give identical decisions). The records are split into a tuning part and a calibration part. On the tuning part, candidates are ordered from the most expensive (every claim to the last tier) to the cheapest, optionally after removing candidates whose false-alarm rate exceeds a cap. On the calibration part, each candidate's null hypothesis H_λ: R_miss(f_λ) > α is tested with the exact binomial p-value`));
add(EQ("p_λ = P( Binomial(m, α) ≤ k_λ ),"));
add(P(`where m is the number of unsupported calibration claims and k_λ the number missed. Fixed-sequence testing walks down the order, rejecting while p_λ ≤ δ, and stops at the first failure; the last rejected (cheapest certified) λ is deployed. Because the order is fixed before the calibration part is seen, the family-wise error is at most δ, which gives the guarantee of Section 3 [25]. The policy file records α, δ, the calibration size, the measured miss rate and its Clopper–Pearson upper bound, and the web interface shows them on every report.`));
add(H2("4.7 Operating in real time"));
add(B(`**Budgets and degradation.** Each job has a cap on Claude calls and dollars. A claim that would exceed it, or whose tier fails after retries or while the circuit breaker is open, is decided conservatively by the best lower output (SUPPORTS only from a near-certain local verdict without veto) and marked *outside the guarantee*.`));
add(B(`**Online audit.** A random 5% of claims accepted by the local tier are also sent to the last tier, which then decides them. Disagreements are logged; when the lower Wilson bound of the share of locally accepted claims that the last tier rejects exceeds the share of locally accepted claims that were wrong during calibration, a drift alarm asks for recalibration.`));
add(B(`**Verdict cache.** Tier outputs are cached by tier version, claim and evidence hash, so re-verifying a repaired report only pays for edited sentences.`));
add(B(`**Offline labelling** for calibration and distillation uses the Message Batches API at half price.`));
add(H2("4.8 Blame-aware surgical repair"));
add(P(`For each unsupported sentence the planner first asks whether another source the agents saw supports the sentence as written; if the cascade confirms it, the marker is swapped (a citation error, no model call). Otherwise it finds the subagent finding behind the sentence (BM25 match over findings) and verifies that finding against its own sources. If the finding is supported, the lead distorted it while writing (a synthesis error) and a small model rewrites the sentence from the finding and its source quote, without new research. If the finding is not supported, the subagent misread its source and one targeted subagent re-researches the point. Edits replace only the failing sentences, the report is re-verified (cached tiers make this cheap), and what remains unsupported is flagged or removed. A rewrite that would duplicate another sentence is discarded.`));
add(H2("4.9 Distillation flywheel"));
add(P(`Escalated claims are exactly where the local model is uncertain, and they come from the agent's own reports. Each one is logged with its passages and every tier's verdict. Periodically, last-tier verdicts with confidence ≥ 0.8 that are grounded (and agree with the intermediate tier when both are confident) are paired with the passage containing Claude's quote and used to fine-tune the local tier, mixed with replayed VitaminC to limit forgetting; calibration claims are excluded. The local outputs on the calibration records are then refreshed and the policy is re-certified, so the guarantee always refers to the deployed model.`));
add(P(`The loop is automated (training/improve.py, also a button on the monitoring page). Once 150 Claude-labelled claims exist, the current model is retrained on 80% of them with VitaminC replay and adopted only if it agrees with Claude more often on the held-out 20% while losing at most two points on VitaminC validation; the cascade thresholds are then recalibrated with Learn-then-Test using the final Claude verdicts as the reference. That guarantee bounds disagreement with Claude rather than error against human labels, in the spirit of conformal alignment for edge–cloud cascades [30]; the human-labelled calibration of E2 remains the reference for the claims of this paper.`));

// ---------------------------------------------------------------- 5 system
add(H1("5. System"));
add(P(`VeriLoop runs as one container (FastAPI, SQLite in WAL mode, in-process asynchronous job workers with a concurrency limit). The REST API accepts research jobs and verification-only jobs (any report with numbered citations, optionally with private source texts), streams progress as server-sent events, and exposes configuration, monitoring and Prometheus metrics; it is protected by an API key and per-client rate limits. The web interface shows the report as a manuscript in which every cited sentence is underlined by verdict; selecting one shows the deciding tier on a ladder, the quoted evidence, rule flags, the repair applied and the cost (Figure 2). An offline demo replays scripted agents and Claude tiers but uses the real trained model, rules, cascade and repair, with three planted errors of different origin. Deployment is one command with Docker Compose (application, demo, tests and a GPU training profile) or a cloud blueprint. The test suite (offline, no API key) covers number reasoning, claim extraction, the equivalence of online and replayed decisions, calibration validity on synthetic data, routing, budgets, degradation, grounding, repair planning and the API.`));
add(FIG("paper/fig_ui.png", 6.3, "Figure 2. The web interface after an offline-demo run: report sentences underlined by verdict; the margin shows which tier decided the selected sentence and the quoted evidence."));

// ---------------------------------------------------------------- 6 experiments
add(H1("6. Experiments Without API Calls"));
add(P(`All results in this section were produced on two CPU cores without API access and are reproduced by scripts/run_cpu_experiments.sh. Experiments that need Claude are specified in Section 7.`));
add(H2("6.1 Pilot verifier"));
add(P(`We retrained the pilot from scratch on the 370,653 VitaminC training pairs for ${num(tr.steps)} steps of 64 pairs (${tr.epochs} epochs, ${tr.train_minutes} minutes), selecting the checkpoint on the first 3,000 validation pairs, which are all real Wikipedia revisions (harder than the mixed test set). The best checkpoint was step ${num(cfg.best_step)} with ${pct(cfg.best_dev_acc)} on that subset. Compared with the earlier pilot, the match features now compare normalized numbers and dates.`));
add(P(`The retrained pilot improves slightly on the October run. A classical baseline is much stronger than before once it receives the same number reasoning: adding overlap, number-agreement and negation features computed by our Tier-0 module lifts TF-IDF with logistic regression from ${pct(bl.tfidf_claim_evidence_plain?.accuracy)} to ${pct(bl.tfidf_claim_evidence?.accuracy)}, within ${((ev.accuracy - bl.tfidf_claim_evidence?.accuracy) * 100).toFixed(1)} points of the transformer. On VitaminC, deciding whether a number in the claim agrees with the evidence carries much of the signal, which supports making that check an explicit, free tier rather than leaving it to the model.`));
add(TABLE(["Model (VitaminC test, 55,197 pairs)", "Accuracy", "Macro F1"], [
  ["Always 'supports'", pct(bl.always_supports?.accuracy), pct(bl.always_supports?.macro_f1)],
  ["TF-IDF, claim only, logistic regression", pct(bl.tfidf_claim_only?.accuracy), pct(bl.tfidf_claim_only?.macro_f1)],
  ["TF-IDF, claim + evidence (+ product), logistic regression", pct(bl.tfidf_claim_evidence_plain?.accuracy), pct(bl.tfidf_claim_evidence_plain?.macro_f1)],
  ["Same + overlap, number-agreement and negation features (our Tier-0 module)", pct(bl.tfidf_claim_evidence?.accuracy), pct(bl.tfidf_claim_evidence?.macro_f1)],
  ["Pilot transformer, earlier run (October)", "64.9%", "60.1%"],
  ["Pilot transformer, retrained with normalized match features", pct(ev.accuracy), pct(ev.macro_f1)],
], [5200, 1900, 1900], "Table 1. Local verifier on the full VitaminC test set."));
add(P(`Per-class recall is ${pct(ev.recall?.SUPPORTS)} for SUPPORTS, ${pct(ev.recall?.REFUTES)} for REFUTES and ${pct(ev.recall?.["NOT ENOUGH INFO"])} for NOT ENOUGH INFO; ${num(ev.refutes_predicted_supports)} of the ${num(ev.errors)} errors are refuted claims accepted as supported. Accuracy is ${pct(ev.accuracy_by_revision_type?.real)} on real revisions and ${pct(ev.accuracy_by_revision_type?.synthetic)} on synthetic ones. For ${pct(ev.contrastive?.rate)} of the ${num(ev.contrastive?.groups)} claims that appear with evidence leading to different labels, every version is labelled correctly (a model that ignores evidence scores 0%). When one number of a correctly supported claim is changed, the model stops saying SUPPORTS in ${pct(ev.changed_numbers?.rate)} of ${num(ev.changed_numbers?.n)} cases. Temperature scaling fitted on 10,000 held-out validation pairs gives T = ${ev.calibration?.temperature}, but it raises expected calibration error on both the held-out pairs (${pct(ev.calibration?.ece_calib_raw)} to ${pct(ev.calibration?.ece_calib_scaled)}) and the test set (${pct(ev.calibration?.ece_test_raw)} to ${pct(ev.calibration?.ece_test_scaled)}), so we keep the raw probabilities; as in the earlier pilot, the lesson is that calibration must be checked on the data it will be used on, which the cascade's calibration does.`));
add(FIG("results/figures/pilot_training.png", 6.2, "Figure 3. Pilot training. Validation accuracy is measured on real revisions only and is therefore lower than test accuracy."));
add(H2("6.2 Hard negatives"));
add(P(`From supported VitaminC training claims, the generator changed exactly one detail that also appears in the evidence, skipping hedged claims: ${num(sum(hnTrain))} training negatives (${Object.entries(hnTrain).map(([k, v]) => `${k} ${num(v)}`).join(", ")}) and ${num(sum(hnTest))} test negatives from the test split. They are the Stage-2 training data of the transfer-learning pipeline and the source of the planted errors below.`));
add(H2("6.3 VeriInject: catching planted errors"));
add(P(`VeriInject pairs supported VitaminC test claims with their evidence and plants one error per item: a changed number, year or date, a swapped name, a flipped comparison, a toggled negation (gold REFUTES), the claim cited to another claim's evidence, or an unsupported clause appended (gold NOT ENOUGH INFO). Unchanged claims measure false alarms. With ${num(injA?.n)} items (${num(injA?.errors_planted)} planted errors), the trained model with a plain argmax decision catches ${pct(injA?.caught_overall)} of planted errors with ${pct(injA?.false_alarm_rate)} false alarms. With the threshold certified for α = 10% on VitaminC validation claims (Section 6.4), it catches ${pct(injC?.caught_overall)} with ${pct(injC?.false_alarm_rate)} false alarms; certified for α = 5%, ${pct(injC5?.caught_overall)} with ${pct(injC5?.false_alarm_rate)} false alarms (Figure 4). Decisions take about ${injA?.ms_per_claim} ms per claim on CPU, at no API cost.`));
add(FIG("results/figures/inject_by_type.png", 6.2, "Figure 4. Share of planted errors the local tier stops from passing as supported, by error type, for three decision thresholds (false-alarm rates on unchanged claims in the legend)."));
add(P(`Two patterns matter for the design. First, under the argmax rule the hardest errors are those that keep almost every word of the evidence: swapped names (${pct(injA?.by_type?.entity?.caught, 0)} caught), flipped comparisons (${pct(injA?.by_type?.comparison?.caught, 0)}) and appended clauses (${pct(injA?.by_type?.addition?.caught, 0)}), while changed numbers, years and dates, which the match features and the Tier-0 number check target, are caught at ${pct(injA?.by_type?.number?.caught, 0)} to ${pct(injA?.by_type?.date?.caught, 0)}; such meaning-level errors are what the stronger tiers are for. Second, a local-only system can push misses down only by flagging many correct sentences; the cascade exists to remove that trade-off by sending exactly the uncertain claims to Claude.`));
add(H2("6.4 Certifying a miss-rate bound"));
add(P(`We drew ${num(calA10?.n_records)} labelled claims from VitaminC validation rows not used for checkpointing or temperature fitting, recorded the local tier's outputs, and ran Learn-then-Test with δ = 0.1 (30% tuning, 70% calibration). For α = 10% the certified support threshold is τ_S = ${pol10?.local_support}, with a measured calibration miss rate of ${pct(pol10?.stats?.calibration?.miss_rate)} (95% upper bound ${pct(pol10?.stats?.miss_rate_upper_95)}) and a false-alarm rate of ${pct(pol10?.stats?.calibration?.false_alarm_rate)}; the plain argmax rule misses ${pct(calA10?.local_only_argmax?.miss_rate)} of unsupported claims. For α = 5%, τ_S = ${pol05?.local_support} with false-alarm rate ${pct(pol05?.stats?.calibration?.false_alarm_rate)}. To check the guarantee empirically we repeated calibration on ${val10?.trials} random halves and measured the miss rate on the other half: it exceeded α in ${pct(val10?.violation_rate)} of trials for α = 10% and ${pct(val05?.violation_rate)} for α = 5%, against the allowed δ = 10%.`));
add(P(`The bound holds, but its price for a local-only system is the false-alarm rate: with a 7M-parameter model, guaranteeing a 10% miss rate means flagging ${pct(pol10?.stats?.calibration?.false_alarm_rate, 0)} of correct sentences (the argmax rule flags ${pct(calA10?.local_only_argmax?.false_alarm_rate, 0)} but misses ${pct(calA10?.local_only_argmax?.miss_rate, 0)}). The thresholds also transferred to the planted errors of Section 6.3, whose distribution differs from the calibration claims; this is encouraging but not guaranteed, since the bound covers claims exchangeable with the calibration set. This is the quantitative argument for the cascade: flagged claims should be sent to a stronger tier instead of to the reader.`));
add(H2("6.5 Semi-synthetic cascade study"));
add(P(`Before API runs, we studied the calibration procedure with the real local outputs above and *simulated* Claude tiers whose accuracy we set (Haiku ${pct(weak?.haiku_acc, 0)} or ${pct(strong?.haiku_acc, 0)}, Sonnet ${pct(weak?.sonnet_acc, 0)} or ${pct(strong?.sonnet_acc, 0)}), with costs from list prices for a 6,000-token page (${usd(sim.cost_per_claim_assumed?.haiku, 5)} and ${usd(sim.cost_per_claim_assumed?.sonnet, 4)} per claim). These numbers illustrate the method; they are not measurements of Claude. With the stronger tiers, Learn-then-Test certified α = 5% with ${pct(strong?.cascade?.llm_rate)} of claims sent to a Claude tier and a cost of ${usd(strong?.cascade?.cost_per_claim, 5)} per claim, against ${usd(strong?.all_to_sonnet?.cost_per_claim, 5)} when every claim goes to Sonnet, and the miss rate on held-out halves exceeded α in ${pct(strong?.validity?.violation_rate)} of ${strong?.validity?.trials} trials. With the weaker tiers ${weak?.certified ? "the target was also certified" : `no policy in the grid could be certified at α = 5% (the safest policy, which sends nearly every claim to Sonnet, missed ${pct(weak?.cascade?.miss_rate)} of unsupported calibration claims), and the procedure reports this instead of a false guarantee`} (Figure 5). Two consequences follow: the guarantee is only as strong as the last tier on the deployment distribution, which must be measured on labelled agent claims; and savings grow with the quality of the local tier, which is what transfer learning and distillation improve.`));
add(FIG("results/figures/cascade_pareto.png", 6.2, "Figure 5. Semi-synthetic study: cost and miss rate of cascade policies on the Pareto frontier (real local tier, simulated Claude tiers)."));
add(H2("6.6 End-to-end demonstration"));
add(P(`In the offline demo, a two-agent research run produces five cited sentences with three planted errors of different origin. Before repair two of five sentences are supported; the planner labels the errors as synthesis (the lead wrote 25 November although its subagent found 20 November), citation (a budget figure cited to production notes; another source the agents saw supports it) and subagent (the subagent misread "eight weeks" as "ten"). The repairs are a rewrite from the finding, a marker swap and one targeted re-research; after re-verification all five sentences are supported. The agents and Claude are scripted here, so this demonstrates the control flow, not accuracy.`));

add(H2("6.7 Long pages and a retrained local model (v2)"));
add(P(`Real pages differ from VitaminC in one way that matters for a 128-token model: the evidence sentence sits among many others. We hid each of 1,500 VitaminC test claims' evidence among 8–15 sentences from other articles, let the retriever pick passages and let the model decide (scripts/eval_long_pages.py). With the three-sentence, 140-word passages used so far, v1 accuracy fell from 66.2% with the gold sentence to 60.7%; two-sentence windows of at most 70 words recover 63.2% and are now the default.`));
add(P(`We then continued training v1 for 3,000 steps (47 minutes on two CPU cores) on a mixture of 35% of the VitaminC training pairs, 120,000 VitaminC pairs whose evidence sentence was placed among one or two sentences from other articles (at most 75 words), and the 40,000 hard negatives of Section 6.2. Table 2 compares the two models.`));
add(TABLE(["Measure", "Pilot v1", "Pilot v2"], [
  ["VitaminC test accuracy (55,197 pairs)", `${pct(ev.accuracy)}`, "64.3%"],
  ["Accepted supported claims rejected after one number is changed", `${pct(ev.changed_numbers?.rate)}`, "82.7%"],
  ["VeriInject errors caught, argmax rule (false alarms)", "82.6% (27%)", "90.3% (38%)"],
  ["Certified alpha = 10% on VitaminC validation: threshold, false alarms", "0.7, 60.8%", "0.6, 54.3%"],
  ["VeriInject caught at that certified threshold (false alarms)", "94.3% (53%)", "95.3% (52%)"],
  ["Long pages, 3-sentence passages: accuracy", "60.7%", "62.3%"],
  ["Long pages, 2-sentence windows: accuracy", "63.2%", "62.2%"],
  ["Long pages, 2-sentence windows: false accepts at threshold 0.8 (of 1,500)", "32", "29"]
], [5600, 1700, 1700], "Table 2. The retrained local model (v2) against the model of Sections 6.1 to 6.6 (v1)."));
add(P(`v2 trades 1.1 points of VitaminC accuracy for better error catching: it rejects more changed numbers and catches more swapped names and flipped comparisons. Two cautions apply. The hard negatives use the same perturbation families as VeriInject (on training rather than test claims), so part of the VeriInject gain reflects matched synthetic error types. The more relevant number for the cascade is the false-alarm rate at a fixed certified bound on VitaminC validation claims, which falls from 60.8% to 54.3% at alpha = 10%, so fewer correct sentences need Claude for the same guarantee. v2 is the default local model of the released system; v1 is kept, and the figures in Sections 6.1 to 6.6 refer to v1.`));

// ---------------------------------------------------------------- 7 planned
add(H1("7. Experiments with the Claude API (protocol)"));
newList();
add(P(`The following experiments are implemented and scripted (evaluation/, training/); they require API credit and, for E3 and E4, a GPU.`));
add(N(`**E1, verifier comparison on VeriInject and on agent claims.** Local tier, Haiku alone, Sonnet alone, Sonnet with extended thinking, and the calibrated cascade: catch rate by error type, false alarms, cost and latency per claim.`));
add(N(`**E2, the guarantee on the deployment distribution.** Two annotators label 300 claims sampled from agent reports (Cohen's κ reported); records of every tier are collected (Batch API) and Learn-then-Test is run at α ∈ {5%, 10%}, δ = 0.1, with validity checked on repeated splits.`));
add(N(`**E3, transfer learning.** Zero-shot DeBERTa-v3, Stage 1 with and without number markers, LoRA versus full fine-tuning, random-head ablation, Stage 2 hard negatives: VitaminC, FEVER and hard-negative accuracy, and the effect of each local model on cascade cost at fixed α.`));
add(N(`**E4, distillation flywheel.** Three rounds of distillation from escalated claims; Claude-call rate and cost at fixed certified α after each round.`));
add(N(`**E5, end-to-end research.** Configurations A (single agent), B (multi-agent), C (local-only verification and repair), D (Claude verifies every claim, API baseline) and E (VeriLoop) on 12 time-sensitive and numeric questions and on DeepResearch Bench tasks [11], three repeats each, at an equal token budget of 400,000 tokens. An independent judge (Claude Opus, validated against the human labels) scores trusted error (unsupported sentences shown without a flag), faithfulness, flagged share, number of sentences kept, completeness (1 to 5) and cost; paired Wilcoxon tests with Holm correction and bootstrap intervals are reported.`));
add(N(`**E6, ablations.** No grounding check; passages instead of whole pages for Claude; no rule veto; full-report regeneration instead of surgical repair; no localization (always re-research).`));
add(P(`Hypotheses: E achieves D's trusted error at a fraction of D's verification cost (H1); the certified bound holds on held-out agent claims (H2); grounding and the rule veto reduce misses of Claude tiers on number and date errors (H3); localization lowers repair cost relative to always re-researching, without lowering faithfulness (H4).`));

// ---------------------------------------------------------------- 8 discussion
add(H1("8. Discussion and Limitations"));
add(P(`*What is guaranteed.* The bound concerns agreement with cited sources, not truth; a report that faithfully repeats a wrong source passes. It is a marginal guarantee for claims exchangeable with the calibration claims; agent claims change with topics and models, so the online audit and recalibration are part of the method, not an afterthought. Decisions made while a tier was down or over budget are marked outside the guarantee. *Labels.* The guarantee is only as good as its labels; human labels with measured agreement are required for deployment claims, and VitaminC is a proxy. *Local model.* The pilot is small and trained from scratch; its false-alarm cost under a strict bound is high, and the transfer-learned and distilled models are expected to lower it, which E3 and E4 measure. *Simulation.* Section 6.5 uses simulated Claude tiers and makes no claim about their accuracy. *Repair.* Rewrites are verified again, but a rewrite can lose nuance present in the original sentence; flagged sentences remain visible to the reader. *Cost model.* List prices change; costs are computed from a configurable price table.`));

// ---------------------------------------------------------------- refs
add(H1("References"));
const refs = [
  "Anthropic (2025). How we built our multi-agent research system. Anthropic Engineering.",
  "Liu, N. F., Zhang, T., and Liang, P. (2023). Evaluating verifiability in generative search engines. Findings of EMNLP 2023.",
  "Cemri, M., Pan, M. Z., Yang, S., et al. (2025). Why do multi-agent LLM systems fail? arXiv:2503.13657.",
  "Gao, T., Yen, H., Yu, J., and Chen, D. (2023). Enabling large language models to generate text with citations. EMNLP 2023.",
  "Min, S., Krishna, K., Lyu, X., et al. (2023). FActScore: Fine-grained atomic evaluation of factual precision in long form text generation. EMNLP 2023.",
  "Gao, L., Dai, Z., Pasupat, P., et al. (2023). RARR: Researching and revising what language models say, using language models. ACL 2023.",
  "Gou, Z., Shao, Z., Gong, Y., et al. (2024). CRITIC: Large language models can self-correct with tool-interactive critiquing. ICLR 2024.",
  "Thorne, J., Vlachos, A., Christodoulopoulos, C., and Mittal, A. (2018). FEVER: A large-scale dataset for fact extraction and verification. NAACL 2018.",
  "Schuster, T., Fisch, A., and Barzilay, R. (2021). Get your Vitamin C! Robust fact verification with contrastive evidence. NAACL 2021.",
  "He, P., Gao, J., and Chen, W. (2021). DeBERTaV3: Improving DeBERTa using ELECTRA-style pre-training with gradient-disentangled embedding sharing. arXiv:2111.09543.",
  "Du, M., Xu, B., Zhu, C., Wang, X., and Mao, Z. (2025). DeepResearch Bench: A comprehensive benchmark for deep research agents. arXiv:2506.11763.",
  "Hu, E. J., Shen, Y., Wallis, P., et al. (2021). LoRA: Low-rank adaptation of large language models. arXiv:2106.09685.",
  "Reimers, N., and Gurevych, I. (2019). Sentence-BERT: Sentence embeddings using Siamese BERT-networks. EMNLP 2019.",
  "Karpukhin, V., Oğuz, B., Min, S., et al. (2020). Dense passage retrieval for open-domain question answering. EMNLP 2020.",
  "Guo, C., Pleiss, G., Sun, Y., and Weinberger, K. Q. (2017). On calibration of modern neural networks. ICML 2017.",
  "Venkit, P. N., Laban, P., Zhou, Y., Huang, K.-H., Mao, Y., and Wu, C.-S. (2026). DeepTRACE: Auditing deep research AI systems for tracking reliability across citations and evidence. ICLR 2026. arXiv:2509.04499.",
  "Wu, K., Wu, E., Wei, K., et al. (2025). An automated framework for assessing how well LLMs cite relevant medical references. Nature Communications 16, 3615.",
  "Tang, L., Laban, P., and Durrett, G. (2024). MiniCheck: Efficient fact-checking of LLMs on grounding documents. EMNLP 2024.",
  "Wei, J., Yang, C., Song, X., et al. (2024). Long-form factuality in large language models. NeurIPS 2024.",
  "Onweller, H., Lumer, E., Huber, A., Ramchandani, P., Subbiah, V. K., and Feld, C. (2026). Cited but not verified: Parsing and evaluating source attribution in LLM deep research agents. arXiv:2605.06635.",
  "Rao, D., Wong, E., and Callison-Burch, C. (2026). Detecting and correcting reference hallucinations in commercial LLMs and deep research agents. arXiv:2604.03173.",
  "Hirsch, E., Wan, D., Wang, H., Stengel-Eskin, E., Bansal, M., and Dagan, I. (2026). Who is the agent to blame? Localizing faithfulness and citation mistakes in agentic deep research. arXiv:2608.24306.",
  "Seo, W., Han, S., Jung, J., et al. (2025). Verifying the verifiers: Unveiling pitfalls and potentials in fact verifiers. arXiv:2506.13342.",
  "Rao, D., Han, F., and Callison-Burch, C. (2026). ThinknCheck: Grounded claim verification with compact, reasoning-driven, and interpretable models. arXiv:2604.01652.",
  "Angelopoulos, A. N., Bates, S., Candès, E. J., Jordan, M. I., and Lei, L. (2021). Learn then Test: Calibrating predictive algorithms to achieve risk control. arXiv:2110.01052.",
  "Goo, T., Kim, J., Han, K., Jo, G., Kim, J.-S., and Kim, T.-H. (2026). Evaluating and guarding citation faithfulness in agentic scientific synthesis. arXiv:2607.20527.",
  "Magomere, J., Kochkina, E., Mensah, S., et al. (2026). Distill and align decomposition for enhanced claim verification. arXiv:2602.21857.",
  "Chen, L., Zaharia, M., and Zou, J. (2023). FrugalGPT: How to use large language models while reducing cost and improving performance. arXiv:2305.05176.",
  "Dou, Y., Lian, S., and Li, S. (2026). Conformal Cascade: Distribution-free accuracy guarantees for multi-tier LLM inference. arXiv:2607.25018.",
  "Huang, J., Park, S., Paoletti, N., and Simeone, O. (2025). Reliable inference in edge-cloud model cascades via conformal alignment. arXiv:2510.17543.",
  "Mohri, C., and Hashimoto, T. (2024). Language models with conformal factuality guarantees. ICML 2024.",
];
refs.forEach((r, i) => add(new Paragraph({ children: [new TextRun({ text: `[${i + 1}] ${r}`, font: FONT, size: 19 })], spacing: { after: 60 }, indent: { left: 360, hanging: 360 } })));

// ---------------------------------------------------------------- appendix
add(H1("Appendix A. Reproduction"));
[
  "Offline demo: docker compose --profile demo up --build demo (http://localhost:8765).",
  "Full system: cp .env.example .env (add ANTHROPIC_API_KEY), docker compose up --build -d (http://localhost:8000).",
  "Tests: docker compose --profile tools run --rm tools.",
  "CPU experiments of Section 6: make pilot, then bash scripts/run_cpu_experiments.sh.",
  "GPU pipeline (E3): bash scripts/train_all.sh (QUICK=1 for a 15-minute check).",
  "Calibration (E2): python -m training.calibrate collect --claims data/labels/calibration.jsonl --batch, then fit --alpha 0.05 --delta 0.1.",
  "End-to-end (E5): python -m evaluation.run_eval, evaluation.score, evaluation.stats.",
].forEach((t) => add(B(t)));

const doc = new Document({
  creator: "Willie Matombo, Tino Abel Tembo, Thelma Munyuki",
  title: "VeriLoop: Risk-Controlled Verification Cascades",
  styles: {
    default: { document: { run: { font: FONT, size: 22 } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 26, bold: true }, paragraph: { spacing: { before: 280, after: 120 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 23, bold: true }, paragraph: { spacing: { before: 200, after: 100 }, keepNext: true, outlineLevel: 1 } },
    ],
  },
  numbering: { config: [
    { reference: "bul", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] },
    { reference: "num", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 360 } } } }] },
  ] },
  sections: [{
    properties: { page: { size: { width: 12240, height: 15840 }, margin: { top: 1300, bottom: 1300, left: 1300, right: 1300 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 18 })] })] }) },
    children,
  }],
});
Packer.toBuffer(doc).then((b) => { fs.writeFileSync(path.join(__dirname, "VeriLoop_Paper.docx"), b); console.log("written", children.length, "blocks"); });
