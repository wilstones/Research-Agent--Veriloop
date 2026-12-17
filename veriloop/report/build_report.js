/*
 * VeriLoop authorship header
 * Authors: Willie Matombo, Tino Abel Tembo, Thelma Munyuki (joint)
 * AI disclosure: this file was generated with an AI assistant (Claude, Anthropic) following our instructions.
 * Human contribution: we deployed the system with Docker on Windows and reported the port and configuration problems fixed here.
 */
// Builds report/VeriLoop_Final_Report.docx (then converted to PDF) from the result files in results/.
//   node report/build_report.js && soffice --headless --convert-to pdf --outdir report report/VeriLoop_Final_Report.docx
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, AlignmentType, Table, TableRow, TableCell, WidthType,
  ImageRun, ShadingType, LevelFormat, BorderStyle, PageNumber, Footer, PageBreak,
} = require("docx");

const ROOT = path.resolve(__dirname, "..");
const J = (rel) => JSON.parse(fs.readFileSync(path.join(ROOT, rel), "utf8"));
const FINAL = J("results/final_results.json");
const DS = J("results/dataset_stats.json");
const TUNE = J("results/tuning_log.json");
const FONT = "Times New Roman";
const MONO = "Consolas";
const pct = (x, d = 1) => (x == null ? "n/a" : (100 * x).toFixed(d) + "%");
const num = (x) => Number(x).toLocaleString("en-US");

// ---------------------------------------------------------------- helpers
const runs = (text) => {
  // **bold**, *italic* and `code` inline markup
  const out = [];
  const re = /(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)/g;
  let last = 0, m;
  while ((m = re.exec(text))) {
    if (m.index > last) out.push(new TextRun({ text: text.slice(last, m.index), font: FONT, size: 22 }));
    const t = m[0];
    if (t.startsWith("`")) out.push(new TextRun({ text: t.slice(1, -1), font: MONO, size: 19 }));
    else out.push(new TextRun({ text: t.replace(/^\*+|\*+$/g, ""), bold: t.startsWith("**"), italics: !t.startsWith("**"), font: FONT, size: 22 }));
    last = m.index + t.length;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last), font: FONT, size: 22 }));
  return out;
};
const P = (text, opts = {}) => new Paragraph({ children: runs(text), spacing: { after: 120, line: 276 }, alignment: AlignmentType.JUSTIFIED, ...opts });
const H1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun({ text: t, font: FONT, size: 28, bold: true })] });
const H2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun({ text: t, font: FONT, size: 24, bold: true })] });
const H3 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_3, children: [new TextRun({ text: t, font: FONT, size: 22, bold: true, italics: true })] });
const B = (text) => new Paragraph({ children: runs(text), numbering: { reference: "bul", level: 0 }, spacing: { after: 60, line: 264 } });
let LIST = 1;
const newList = () => { LIST += 1; };
const N = (text) => new Paragraph({ children: runs(text), numbering: { reference: "num", level: 0, instance: LIST }, spacing: { after: 60, line: 264 } });
const CAP = (text, keepNext = false) => new Paragraph({ keepNext, children: [new TextRun({ text, font: FONT, size: 19, italics: true })], spacing: { before: 60, after: 200 } });
const EQ = (text) => new Paragraph({ children: [new TextRun({ text, font: "Cambria Math", size: 23, italics: true })], alignment: AlignmentType.CENTER, spacing: { before: 80, after: 140 } });

function CODE(lines, caption) {
  const border = { style: BorderStyle.SINGLE, size: 4, color: "BBBBBB" };
  const cell = new TableCell({
    width: { size: 9640, type: WidthType.DXA }, margins: { top: 80, bottom: 80, left: 140, right: 140 },
    borders: { top: border, bottom: border, left: border, right: border },
    shading: { type: ShadingType.CLEAR, color: "auto", fill: "F5F6F8" },
    children: lines.split("\n").map((l) => new Paragraph({ spacing: { after: 0, line: 228 }, children: [new TextRun({ text: l.length ? l : " ", font: MONO, size: 16 })] })),
  });
  return [CAP(caption, true), new Table({ width: { size: 9640, type: WidthType.DXA }, columnWidths: [9640], rows: [new TableRow({ children: [cell] })] }),
    new Paragraph({ spacing: { after: 120 } })];
}

function FIG(file, widthIn, caption) {
  const p = path.join(ROOT, file);
  const buf = fs.readFileSync(p);
  const w = buf.readUInt32BE(16), h = buf.readUInt32BE(20);
  const W = widthIn * 96, H = Math.round((W * h) / w);
  return [new Paragraph({ keepNext: true, children: [new ImageRun({ type: "png", data: buf, transformation: { width: W, height: H },
    altText: { title: caption.slice(0, 40), description: caption, name: path.basename(file) } })], alignment: AlignmentType.CENTER, spacing: { before: 120 } }), CAP(caption)];
}

function TABLE(header, rows, widths, caption, boldRows = []) {
  const total = widths.reduce((a, b) => a + b, 0);
  const border = { style: BorderStyle.SINGLE, size: 4, color: "999999" };
  const cell = (t, bold, w, shade, right) => new TableCell({
    width: { size: w, type: WidthType.DXA }, margins: { top: 45, bottom: 45, left: 90, right: 90 },
    borders: { top: border, bottom: border, left: border, right: border },
    shading: shade ? { type: ShadingType.CLEAR, color: "auto", fill: shade } : undefined,
    children: [new Paragraph({ alignment: right ? AlignmentType.RIGHT : AlignmentType.LEFT, children: [new TextRun({ text: String(t), font: FONT, size: 19, bold })] })],
  });
  const isNum = (t) => /^[-+$]?[\d.,]+%?$|^n\/a$|^–$|^\d+ \(/.test(String(t).trim());
  return [CAP(caption, true), new Table({
    width: { size: total, type: WidthType.DXA }, columnWidths: widths,
    rows: [new TableRow({ tableHeader: true, children: header.map((h, i) => cell(h, true, widths[i], "E9ECF2", i > 0 && isNum(rows[0]?.[i] ?? ""))) }),
      ...rows.map((r, ri) => new TableRow({ cantSplit: true, children: r.map((c, i) => cell(c, boldRows.includes(ri), widths[i], boldRows.includes(ri) ? "F3F5FB" : undefined, i > 0 && isNum(c))) }))],
  }), new Paragraph({ spacing: { after: 140 } })];
}

const children = [];
const add = (...xs) => xs.flat().forEach((x) => children.push(x));

// numbers used in the text (all from results/*.json)
const vt = FINAL.vitaminc_test, inj = FINAL.veriinject_argmax, g = FINAL.guarantee;
const c10 = g.certified.find((r) => r.alpha === 0.1), c05 = g.certified.find((r) => r.alpha === 0.05);
const sim = FINAL.cascade_simulation, strong = sim.find((s) => s.certified), weak = sim.find((s) => !s.certified);
const sizes = DS.split_sizes, nums = DS.number_status_by_label;
const live = FINAL.live_sample_accuracy_v2;
const lp = Object.fromEntries(TUNE.passage_windows.map((r) => [r.model + "|" + r.passages, r]));
const temp = TUNE.temperature_scaling;

// ---------------------------------------------------------------- title block
add(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 600, after: 200 }, children: [new TextRun({ text: "VeriLoop: Checking Every Citation an AI Research Agent Writes", font: FONT, size: 36, bold: true })] }));
add(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 160 }, children: [new TextRun({ text: "Risk-controlled verification cascades and blame-aware repair for citation faithfulness in multi-agent research agents", font: FONT, size: 24, italics: true })] }));
add(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 80 }, children: [new TextRun({ text: "Final project report", font: FONT, size: 22 })] }));
add(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 80 }, children: [new TextRun({ text: "Willie Matombo, Tino Abel Tembo, Thelma Munyuki", font: FONT, size: 22, bold: true })] }));
add(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 300 }, children: [new TextRun({ text: "December 2026  ·  Source code: GitHub repository submitted with this report", font: FONT, size: 20 })] }));

add(P(`**Summary.** AI research agents write reports whose citations often do not support the sentences they are attached to. We built VeriLoop, a research agent that checks every cited sentence against its source before the reader sees it. Each claim passes through a chain of checkers, from free rules and a small transformer we trained ourselves to two Claude models, and stops at the first checker that is confident enough. The confidence thresholds are chosen with Learn-then-Test, a statistical method that bounds the share of unsupported claims that get through. Sentences that fail are traced to the step that caused the error and repaired. On VitaminC our 7.4M-parameter model, trained from scratch on a laptop CPU, reaches ${pct(vt.v2.accuracy)} accuracy and catches ${pct(inj["v2 (live)"]["ALL ERRORS"])} of 700 planted citation errors; with a threshold certified for a 10% miss rate, the measured miss rate was ${pct(c10["miss rate"])} (${pct(c10["mean held-out miss rate"])} on average over 100 held-out re-splits), and the promise held in all 100 trials.`));

// ---------------------------------------------------------------- 1 introduction
add(H1("1. Introduction"));
add(P(`Research agents answer open questions by searching the web and writing a report with numbered sources. The best ones are multi-agent: a lead agent plans the work and several subagents search in parallel [1], although multi-agent systems bring failure modes of their own [3]. Their weak point is the citation. A citation is a promise that the source says what the sentence says, and readers almost never check it. Recent audits show how often the promise is broken. DeepTRACE found that, depending on the system, 12.5% to 97.5% of statements in commercial deep-research reports were not supported by their own citations [16]. Onweller et al. tested fourteen models acting as research agents: over 94% of the links resolved, yet only 39% to 77% of the cited claims were actually supported, and accuracy fell as agents made more tool calls [20]. Hirsch et al. traced most of these errors to the lead agent's writing rather than to the agents that read the pages [22].`));
add(P(`Our midterm proposal was accepted on one condition: the system had to catch these errors reliably and be useful in practice, now that large language model APIs have become good at verification themselves. We turned that condition into the question for this project: *given strong but costly API verifiers, how should a research agent check every cited claim so that the share of unsupported claims reaching the reader is provably bounded, the cost stays low, and errors are fixed where they arose?*`));
add(P(`The obvious answers each fail one part of the question. Asking the strongest model to check every sentence is expensive, because each check needs the whole cited page in its context, and it still gives no measured error rate on our own reports. A small local model is cheap but misses too many errors to be trusted alone. Our methodology combines the two in a *verification cascade* and wraps it in a statistical guarantee:`));
newList();
add(N(`**Train a small verifier of our own** on VitaminC [9], a fact-verification dataset built from real Wikipedia edits, with input features that tell the model which words and numbers of the claim appear in the evidence.`));
add(N(`**Chain the checkers**, cheapest first: rules, our model, Claude Haiku, Claude Sonnet. Claude must quote the page, and our code checks the quote.`));
add(N(`**Calibrate the thresholds** with Learn-then-Test [25] so that, with probability at least 1 − δ, at most α of unsupported claims are shown as supported.`));
add(N(`**Repair** each failing sentence at its source (wrong citation number, the lead misquoting a finding, or a subagent misreading a page), and let the trained model **learn from Claude's verdicts** over time.`));
add(P(`Everything runs as a deployable web application with a REST API and Docker packaging. This report concentrates on the machine-learning parts: the data and how we prepared it (Section 3.1), the techniques and why we chose them (3.2), how we implemented and debugged them (3.3), and how they compare with each other and with published work (3.4).`));

// ---------------------------------------------------------------- 2 related work
add(H1("2. Related Work"));
add(H3("Citation faithfulness in research agents"));
add(P(`Liu et al. [2] showed in 2023 that generative search engines often attach citations that do not support the sentence, and similar problems have been measured for medical references [17] and long-form answers in general [19]. The problem has grown with agentic systems. DeepTRACE [16] audits commercial deep-research tools; Onweller et al. [20] separate link validity from support and find the gap described above; Rao et al. [21] measure fabricated references; Hirsch et al. [22] localise errors to the agent that made them. Closest to our work, Goo et al. [26] evaluate and guard citation faithfulness in agentic scientific synthesis with a conformal flagging rule. These works *measure* or *flag* errors. None of them checks every claim inside the agent, bounds the miss rate across a chain of verifiers, and repairs the sentence at its source.`));
add(H3("Fact verification models"));
add(P(`FEVER [8] established claim verification against Wikipedia. VitaminC [9] made it harder with contrastive pairs: the same claim checked against a sentence before and after a factual edit, so a model has to notice that 540,000 became 545,500. Schuster et al. fine-tuned pre-trained ALBERT encoders on it and report 86% to 89% accuracy on real edits. For grounding long outputs, MiniCheck [18] trains small checkers that approach GPT-4 accuracy at a fraction of the cost, and ThinknCheck [24] adds short reasoning to compact verifiers. Seo et al. [23] compared fact verifiers on fourteen benchmarks and found that frontier LLMs prompted with a few examples are among the strongest, which supports using Claude as the top tier rather than relying only on a small model.`));
add(H3("Checking and revising generated text"));
add(P(`FActScore [5] splits long text into atomic facts and checks each one, and later work trains models to do this decomposition well [27]. RARR [6] and CRITIC [7] research and revise model output with tools. ALCE [4] evaluates citation generation. We borrow atomic decomposition from FActScore and tool-based revision from RARR, but our repair is *blame-aware*: it changes only the failing sentence and picks the cheapest fix for the step that caused the error.`));
add(H3("Cascades and risk control"));
add(P(`FrugalGPT [28] showed that a cascade of cheaper and stronger models can match the strongest model at much lower cost, using a learned scorer to decide when to stop. Learn-then-Test [25] turns threshold selection into multiple hypothesis testing and gives a finite-sample, distribution-free bound on any risk. Conformal factuality [31] applies conformal prediction to LLM outputs, and recent work certifies cascades directly [29, 30]. We apply Learn-then-Test to a cascade of verifiers whose risk is the miss rate on cited claims, which none of the cascade papers targets.`));

// ---------------------------------------------------------------- 3 solution
add(H1("3. Our Solution"));
add(...FIG("paper/fig_arch.png", 6.5, "Figure 1. VeriLoop. The research agent writes a cited report; every claim is verified by the cheapest confident checker; failing sentences are repaired at their source; Claude's verdicts feed back into the trained model."));

add(H2("3.1 Description of the dataset"));
add(H3("Source"));
add(P(`Our main dataset is **VitaminC** (Schuster, Fisch and Barzilay, NAACL 2021) [9], released by the authors on GitHub under CC BY-SA 3.0 and downloaded with \`python -m training.download_data\`. Each row is a *claim*, one *evidence* sentence from a Wikipedia revision, a label (SUPPORTS, REFUTES or NOT ENOUGH INFO), the article title and whether the revision is a real edit or a synthetic one written by the dataset authors. We chose it for three reasons: it is large enough to train a model from scratch, its contrastive pairs teach exactly the skill a citation checker needs (noticing that one detail changed), and its claims are short factual sentences much like those in research reports. Table 1 gives the sizes.`));
add(...TABLE(["Split", "Supports", "Refutes", "Not enough info", "Total", "Real edits", "Synthetic"], ["train", "dev", "test"].map((s) => [s, num(sizes[s].SUPPORTS), num(sizes[s].REFUTES), num(sizes[s]["NOT ENOUGH INFO"]), num(sizes[s].total), num(DS.revision_type[s].real), num(DS.revision_type[s].synthetic)]),
  [1300, 1300, 1300, 1500, 1300, 1400, 1440], "Table 1. VitaminC pairs by split and label. Labels are split about 50 / 36 / 14 in every split."));
add(H3("Insights from the data"));
add(P(`Claims are short (median 11 words) and evidence sentences longer (median 26 words, 99th percentile 87). The most useful finding for our design concerned numbers. About ${pct(DS.claims_with_numbers, 0)} of claims contain a number or date, and whether those numbers appear in the evidence is clearly related to the label (Figure 2): a number of the claim is missing from the evidence in ${pct(nums.REFUTES["some missing"], 0)} of refuted claims and ${pct(nums["NOT ENOUGH INFO"]["some missing"], 0)} of not-enough-info claims, against ${pct(nums.SUPPORTS["some missing"], 0)} of supported ones, while all numbers match in ${pct(nums.SUPPORTS["all match"], 0)} of supported claims against ${pct(nums.REFUTES["all match"], 0)} of refuted ones. The signal is real but not decisive on its own, because supported claims often paraphrase numbers ("more than 540,000" for 545,500). This led to two decisions: give the model an explicit number-match feature, and compare numbers as intervals rather than strings in the rule tier.`));
add(...FIG("results/figures/dataset_numbers.png", 5.6, "Figure 2. Whether the numbers of a claim appear in its evidence, by label (30,000 sampled training pairs; notebook 01)."));
add(P(`A second observation came later and was just as important. Almost every VitaminC pair fits in our model's input of 128 word pieces (median 49 pieces; only ${pct(DS.pieces.share_over_128)} are longer). Web pages do not: the evidence sentence sits among many others. This difference between the training data and real use explained one of our biggest problems (Section 3.3).`));
add(H3("Preprocessing"));
add(P(`VitaminC is already tokenised and clean, so preprocessing is mostly about splitting the data correctly and turning text into features the model can use. Every step is in \`verifier/data.py\`, \`veriloop/textnum.py\`, \`training/hard_negatives.py\` and \`scripts/make_context_aug.py\`, and is shown with outputs in notebook 01.`));
newList();
add(N(`**Checks.** No row has an empty claim or evidence. Exact duplicates are below 1% per split (${num(DS.cleaning.train.duplicates)} in train) and are kept so our numbers stay comparable with published results. No test (claim, evidence) pair occurs in training.`));
add(N(`**Splits without leakage.** Model selection uses the first 3,000 dev pairs. The calibration set for the guarantee is 3,000 *different* dev pairs (from row 15,000; 1,510 supported, 944 refuted, 546 not enough info). The test set is only used for final numbers.`));
add(N(`**Words and numbers.** Text is split into words, and every number, amount, percentage and date is parsed into a normalised value, so "9.8 million" equals "9,800,000" and "25 November 2015" equals "November 25, 2015". Hedges such as "more than" and "about" become intervals.`));
add(N(`**Match features.** Each word is marked with one of five values: special token, word also in the other text, word not in the other text, number also in the other text, number not in the other text (Code 1). The model receives this as a learned embedding added to each token.`));
add(N(`**Tokenisation and truncation.** We trained our own WordPiece tokenizer (16,000 pieces) on the training claims and evidence. Pairs are encoded as [CLS] claim [SEP] evidence [SEP] with segment ids; if a pair is longer than 128 pieces, the claim keeps at least a third of the budget and the evidence is cut from the end.`));
add(N(`**Hard negatives.** From supported training claims we generated 40,000 refuted claims by changing exactly one detail: entity (18,820), negation (13,296), comparison (3,197), number (1,674), year (1,530), date (1,130), money (206) and percent (147). Month names and number spans are protected from entity swaps.`));
add(N(`**Long-page augmentation.** For 120,000 training pairs we placed the evidence sentence among one or two sentences taken from *other* training rows, in a random position, keeping the claim and label (median ${DS.augmented_evidence_words.median} words). This teaches the model to find the evidence inside page-like text.`));
add(...CODE(`def _match_rows(words, other_text, other_words):
    """One match feature per word: is this word (or its number value) also in the other text?"""
    other_lower = {w.lower() for w in other_words}
    other_nums = text_number_keys(other_text)          # normalised values: "9.8 million" -> 9800000
    out = []
    for w, keys in zip(words, word_number_keys(words)):
        if keys is not None:                           # the word is (part of) a number or date
            out.append(M_NUM_IN if keys & other_nums else M_NUM_OUT)
        elif not any(ch.isalnum() for ch in w):
            out.append(M_WORD_IN)                      # punctuation carries no signal
        else:
            out.append(M_WORD_IN if w.lower() in other_lower else M_WORD_OUT)
    return out`, "Code 1. Match features (verifier/data.py). The same number parser drives the rule tier of the cascade."));
add(P(`The final model was trained on ${num(289728)} examples: a 35% sample of the VitaminC training pairs (129,728) to avoid forgetting, the 120,000 long-page copies and the 40,000 hard negatives. All three come from the training split only. For evaluation we also built **VeriInject**: 800 supported VitaminC *test* claims, 700 of which receive one planted error of eight types (wrong source, negation, date, year, changed number, added clause, flipped comparison, swapped name), with 100 left unchanged to count false alarms.`));

add(H2("3.2 Methodology"));
add(P(`We use four AI techniques. Each answers one part of the research question, and we explain below why it suits this problem better than the alternatives we considered.`));
add(H3("A transformer classifier with explicit match features"));
add(P(`Tier 1 is a BERT-style encoder [32] trained from scratch: 4 layers, hidden size 256, 4 attention heads, feed-forward 1,024, pre-layer normalisation, ${num(7356675)} parameters. Self-attention lets the model align words of the claim with words of the evidence, which is the core of verification. We kept it small on purpose: it has to run inside every request in a few milliseconds on an ordinary CPU, and we had no GPU for training. A model this small trained from scratch cannot learn arithmetic over numbers from VitaminC alone, so we added the match features of Section 3.1: the model does not have to discover that 540,000 and 545,500 differ, it is told. Training uses cross-entropy with AdamW, a linear warm-up and decay, batch size 64, and the checkpoint with the best development accuracy. A pre-trained encoder such as DeBERTa-v3 [10] would be stronger; that pipeline is ready (\`training/train_verifier.py\` and a free-GPU notebook) but could not be run on our hardware.`));
add(H3("Large language models as grounded verifiers"));
add(P(`Tiers 2 and 3 are Claude Haiku and Claude Sonnet. They receive the whole cited page (up to 30,000 characters) through Anthropic's Citations API and must quote the evidence for their verdict. Our code then checks the quote: a "supported" verdict without a quote, or with a quote whose numbers or dates contradict the claim, is rejected and the claim moves up. LLMs are appropriate here because the hard cases (paraphrase, swapped names, flipped comparisons) need language understanding a small model lacks, and Seo et al. [23] found prompted frontier models among the best verifiers. The grounding check is appropriate because a verdict that cannot point to its evidence should not be trusted.`));
add(H3("Risk control with Learn-then-Test"));
add(P(`A claim is decided by the first tier whose confidence reaches its threshold. The thresholds are the parameters that matter, and we choose them with Learn-then-Test [25]. For each candidate setting, the null hypothesis is that its miss rate is above α:`));
add(EQ("H₀: miss rate > α,  where miss rate = P(shown as supported | claim not supported)"));
add(P(`We record every tier's output once on labelled claims, sort the candidate settings from the most expensive (everything to the strongest tier) to the cheapest using 30% of the data, then test them in that order on the other 70% with an exact binomial test, stopping at the first that fails (Code 2). Because the order is fixed before the test data is seen, fixed-sequence testing controls the family-wise error, so the chosen setting satisfies`));
add(EQ("P( miss rate > α ) ≤ δ"));
add(P(`The method suits our problem for three reasons. It is distribution-free, so it needs no assumption about how the checkers' scores behave. It controls exactly the error we care about (a bad citation shown as checked) rather than accuracy. And it fails safely: if even the most expensive setting cannot be certified, it says so. Its one assumption is that future claims resemble the calibration claims, which is why the system re-checks 5% of decisions in use and raises a drift alarm.`));
add(...CODE(`scored.sort(key=lambda x: -x.tuning_cost)            # fixed order: safest (most expensive) first
for policy in scored:
    m = metrics(on=calibration_split, policy=policy)
    p_value = binom_cdf(m.misses, m.n_unsupported, alpha)   # P(this few misses | true miss rate = alpha)
    if p_value <= delta:
        chosen = policy                               # certified; try the next, cheaper setting
    else:
        break                                          # first failure ends the sequence`, "Code 2. Fixed-sequence Learn-then-Test (simplified from veriloop/conformal.py)."));
add(H3("Multi-agent research with blame-aware repair, and learning from Claude"));
add(P(`The research agent (from our midterm) uses a lead agent and parallel subagents with web search. For each sentence that fails verification, a planner asks three questions in order: does another source the agents saw support it (then the citation number was wrong, and it is swapped without any model call); did the subagent's finding support it (then the lead misquoted it, and one sentence is rewritten from the finding); or was the finding itself wrong (then one targeted subagent researches the point again). Fixing the cause is cheaper and safer than regenerating the report, and Hirsch et al. [22] show that the cause is usually the lead agent. Finally, every claim sent to Claude is logged with Claude's grounded verdict. An "Improve now" command retrains the local model on these labels, adopts it only if it agrees with Claude more often on held-out claims, and recalibrates the thresholds. This is knowledge distillation from the large model to the small one, and over time it moves work from the paid tiers to the free one.`));

add(H2("3.3 Implementation details"));
add(P(`The system is written in Python: PyTorch for the model, the HuggingFace \`tokenizers\` library for WordPiece, NumPy for the vectorised calibration, a hybrid retriever (BM25 and dense sentence embeddings [13, 14], merged with reciprocal rank fusion) to pick passages from fetched pages, FastAPI with server-sent events for the web API, SQLite for jobs, and Docker for deployment. There are 24 automated tests. The three notebooks hold every intermediate result: notebook 01 the data analysis and preprocessing, notebook 02 the training runs and every tuning decision, notebook 03 the final evaluation. Model v1 trained for 6,000 steps in 92 minutes on two CPU cores; v2 continued from v1 for 3,000 steps in 47 minutes (Figure 3). Scoring takes about ${live.ms_per_pair} ms per claim–evidence pair on the same CPU.`));
add(...FIG("results/figures/training_curves.png", 6.0, "Figure 3. Training loss and development accuracy. v2 continues from v1's best checkpoint (step 4,000) on the long-page and hard-negative mixture."));
add(H3("Debugging: what went wrong and how we fixed it"));
add(P(`Most of the performance in this project came from finding problems rather than from the first design. We list them in the order we met them.`));
add(P(`**A development set that looked broken.** During the first training run, development accuracy rose slowly and stopped near 55%, while a quick check on a random test sample gave about 62%. We suspected a bug in evaluation. The real cause was the data: the first 3,000 dev pairs, which we used for model selection, are all real edits, and real edits are harder than synthetic ones (our final model scores ${pct(vt.v2["acc. real edits"])} on real and ${pct(vt.v2["acc. synthetic"])} on synthetic test pairs). We kept this set for selection, since real edits are what matters in practice, and report test accuracy separately.`));
add(P(`**A baseline that was too weak to be useful.** Our first TF-IDF baseline over claim and evidence reached only 51.7%, barely above always answering "supports" (50.1%). Inspecting its errors showed that a bag of words cannot tell 540,000 from 545,500. Adding overlap, number-agreement and negation features raised it to 62.7%. This told us two things: the number signal is strong enough to deserve its own free rule tier, and our neural model has to beat a fair baseline, not a weak one.`));
add(P(`**Temperature scaling made things worse.** The usual fix for over-confident networks [15] fitted a temperature of 1.155 on held-out data, yet expected calibration error rose from 1.9% to 2.5% on calibration data and from 0.9% to 2.2% on test (repeated in notebook 02 with a fresh split: T = ${temp.fitted_temperature}, ECE ${pct(temp.ece_raw)} → ${pct(temp.ece_scaled)}). The model was already calibrated on average; its real problem was being *unconfident* on hard cases, which no temperature fixes. We kept T = 1 and moved the effort into the thresholds and the data.`));
add(P(`**Bugs found by reading wrong vetoes.** The rule tier flagged "revenue under 23.5 million" as contradicting "more than 23 million", treated "COVID-19" as the number 19, and read "over eight weeks" as a hedge rather than a duration. We rewrote number comparison around intervals with hedges, added exceptions for names, and turned every case into a regression test. The hard-negative generator had a similar bug: its entity swap replaced month names, producing claims like "In Paris 2015". Months and number spans are now protected.`));
add(P(`**The cascade ignored a threshold.** In an early version, an intermediate Claude tier accepted every verdict it gave, so the vectorised simulation used for calibration and the real decision code disagreed. We found it by comparing the two on the same records, made both use one decision function, and added a test that checks they agree.`));
add(P(`**The model barely helped on real pages.** When we ran the full system on real questions with our own API key, the trained model settled only 2 of 70 claims on its own and passed the rest to Claude, which made runs expensive. Pages were cut into three-sentence passages of up to 140 words, but the model reads only 128 word pieces including the claim, so the evidence sentence was often truncated or buried. To measure this offline we hid each of 1,500 test claims' evidence among 8 to 15 sentences from other articles. Accuracy fell from ${pct(lp["v1|gold_sentence_only"].accuracy)} with the evidence sentence alone to ${pct(lp["v1|3_sentences_140_words"].accuracy)} (Figure 4). Two-sentence windows of at most 70 words recovered ${pct(lp["v1|2_sentences_70_words"].accuracy)}. We then trained v2 on the long-page copies and hard negatives of Section 3.1. On these pages v2 makes fewer false accepts, the error that matters most, in every window setting (${lp["v2|2_sentences_70_words"]["false accepts @0.8"]} against ${lp["v1|2_sentences_70_words"]["false accepts @0.8"]} with two-sentence windows at threshold 0.8).`));
add(...FIG("results/figures/tuning_passage_window.png", 5.2, "Figure 4. Accuracy when the evidence is hidden among other sentences, by passage window (1,500 test claims; notebook 02)."));
add(P(`**Choosing the threshold.** The plain rule (pick the most likely label) misses ${pct(g.plain_rule.miss_rate)} of unsupported claims. Raising the threshold on the "supports" probability lowers misses but raises false alarms (Figure 5); Learn-then-Test picks the lowest threshold whose miss rate can be certified.`));
add(...FIG("results/figures/tuning_threshold_sweep.png", 5.0, "Figure 5. Model v2 on the calibration claims: miss rate against false-alarm rate as the threshold τ changes. Dashed lines mark the certified thresholds."));
add(P(`**Problems that only appeared in live use.** Four more issues came from running the deployed system. The Claude models we target reject the older "thinking budget" parameter, so every job failed until we switched to adaptive thinking with an effort level. The citation step asked the model to re-type the whole report with markers; on long reports the text drifted or was cut off, the result was rejected, and *nothing* was verified ("0 of 0 cited sentences"). We changed it so the model only returns (sentence number, source number) pairs and our code inserts the markers, with a text-matching fallback. A damaged PDF crashed a whole job until PDF parsing was guarded. Finally, repair launched 18 searches at once and hit our account's rate limit; repairs now run at most five at a time, research at most six claims per round, and respect the API's retry-after header. Together with a Haiku-only budget profile and prompt caching of the agents' conversation history, this made test runs affordable on a student budget.`));
add(H3("Human contribution and use of AI"));
add(P(`Most of the code was generated with an AI assistant (Claude), and every source file says so in its header (\`AUTHORS.md\`). Our contribution was technical direction and testing rather than typing. We chose the research direction (a cascade with a statistical guarantee rather than a single LLM checker) and asked for API verification to be used only where needed. We required a trained model of our own, small enough for a CPU, and transfer learning. We ran the system on our own machines with our own API key, and the issues reported above (no citations, high cost, the trained model settling only 2 of 70 claims, a damaged PDF, empty repairs) were found by us and given to the assistant as concrete bug reports with screenshots. We chose the student-budget configuration, picked the test questions, and checked the numbers in this report against the result files. Our prompts are in \`docs/PROMPTS.md\`.`));

add(H2("3.4 Comparison"));
add(H3("Our implementations against each other and against baselines"));
add(...TABLE(["Method (VitaminC test, 55,197 pairs)", "Accuracy", "Macro F1", "Real edits", "Synthetic"], [
  ["Always answer \"supports\"", "50.1%", "22.3%", "–", "–"],
  ["TF-IDF, claim and evidence", "51.7%", "42.1%", "–", "–"],
  ["TF-IDF + our match, number and negation features", "62.7%", "58.2%", "–", "–"],
  ["Our transformer v1 (VitaminC only)", pct(vt.v1.accuracy), pct(vt.v1["macro F1"]), pct(vt.v1["acc. real edits"]), pct(vt.v1["acc. synthetic"])],
  ["Our transformer v2 (final: + long pages, hard negatives)", pct(vt.v2.accuracy), pct(vt.v2["macro F1"]), pct(vt.v2["acc. real edits"]), pct(vt.v2["acc. synthetic"])],
], [4300, 1250, 1250, 1300, 1300], "Table 2. Classifiers on the VitaminC test set. Baselines are in verifier/baselines.py.", [4]));
add(P(`Both transformers beat every baseline, but the margin over TF-IDF with our features is only 1.6 to 2.8 points. Most of the benefit comes from the number features, which is consistent with Figure 2; the transformer adds the ability to align words in context. Between our two models, v2 loses 1.1 points of overall accuracy, and ${(100 * (vt.v1["acc. real edits"] - vt.v2["acc. real edits"])).toFixed(1)} points on real edits, because it is less willing to say "supports" on clean single-sentence evidence. It is clearly better at the task we care about: it rejects ${pct(vt.v2["changed number rejected"])} of accepted claims once a number is changed (v1: ${pct(vt.v1["changed number rejected"])}), and its recall on refuted claims rises from ${pct(vt.v1["recall REFUTES"])} to ${pct(vt.v2["recall REFUTES"])}.`));
add(...FIG("results/figures/eval_inject_by_type.png", 5.4, "Figure 6. VeriInject: share of the 700 planted errors caught by type, plain decision rule (notebook 03, run live)."));
add(P(`On VeriInject (Figure 6), v2 catches ${pct(inj["v2 (live)"]["ALL ERRORS"])} of planted errors against ${pct(inj.v1["ALL ERRORS"])} for v1, with the largest gains on flipped comparisons (${pct(inj.v1.comparison, 0)} to ${pct(inj["v2 (live)"].comparison, 0)}) and swapped names (${pct(inj.v1.entity, 0)} to ${pct(inj["v2 (live)"].entity, 0)}). We should be careful here: the hard negatives use the same kinds of change as VeriInject, although on training rather than test claims, so part of this gain comes from practising similar errors. False alarms on the 100 untouched claims also rise, from ${pct(inj.v1["false alarms"], 0)} to ${pct(inj["v2 (live)"]["false alarms"], 0)}.`));
add(H3("The guarantee and the cascade"));
add(...TABLE(["Decision rule (model v2, 2,100 calibration claims)", "Threshold", "Miss rate", "95% upper bound", "False alarms", "Trials over α (of 100)"], [
  ["Plain rule, no guarantee", "–", pct(g.plain_rule.miss_rate), "–", pct(g.plain_rule.false_alarm_rate), "–"],
  ["Certified, α = 10%, δ = 10%", String(c10.threshold), pct(c10["miss rate"]), pct(c10["95% upper bound"]), pct(c10["false alarms"]), `${c10["splits over alpha (of 100)"]} (10 allowed)`],
  ["Certified, α = 5%, δ = 10%", String(c05.threshold), pct(c05["miss rate"]), pct(c05["95% upper bound"]), pct(c05["false alarms"]), `${c05["splits over alpha (of 100)"]} (10 allowed)`],
], [3200, 1200, 1100, 1350, 1250, 1540], "Table 3. Learn-then-Test on held-out calibration claims, and an empirical check over 100 random re-splits (notebook 03).", [1, 2]));
add(P(`The guarantee holds in practice. At α = 10% the measured miss rate is ${pct(c10["miss rate"])} and even its 95% upper bound stays under the target; over 100 random re-splits the miss rate on the unused half exceeded α ${c10["splits over alpha (of 100)"]} times at α = 10% and ${c05["splits over alpha (of 100)"]} times at α = 5%, within the 10 allowed by δ. The price is false alarms: to keep misses under 10%, our model alone has to flag about half of the correct sentences. This is the strongest argument for the cascade, which sends those sentences to Claude instead of to the reader.`));
add(P(`We could not yet pay for large Claude runs, so the cost study is semi-synthetic: our model's real outputs, Claude simulated at fixed accuracies, real list prices. With Haiku at 88% and Sonnet at 95%, the cheapest certified cascade at α = 5% costs $${strong["cascade $/claim"].toFixed(4)} per claim against $${strong["all-to-Sonnet $/claim"].toFixed(4)} when Sonnet checks everything, about ${Math.round(100 * (1 - strong["cascade $/claim"] / strong["all-to-Sonnet $/claim"]))}% cheaper, sending ${pct(strong["sent to Claude"], 0)} of claims to Claude, with miss rate ${pct(strong["cascade miss rate"])}. With weaker simulated tiers (80% and 90%), even sending everything to Sonnet missed ${pct(weak["cascade miss rate"])}, so nothing could be certified and the method reported that instead of a false guarantee.`));
add(H3("Comparison with published work"));
add(...TABLE(["Model", "Training data", "VitaminC real edits", "VitaminC synthetic"], [
  ["ALBERT-base [9]", "FEVER", "54.8%", "79.2%"],
  ["ALBERT-base [9]", "VitaminC", "86.2%", "89.8%"],
  ["ALBERT-xlarge [9]", "VitaminC", "88.6%", "93.8%"],
  ["Ours v1, 7.4M, from scratch, CPU", "VitaminC", pct(vt.v1["acc. real edits"]), pct(vt.v1["acc. synthetic"])],
  ["Ours v2 (final), 7.4M, from scratch, CPU", "VitaminC, augmented", pct(vt.v2["acc. real edits"]), pct(vt.v2["acc. synthetic"])],
], [3600, 2000, 2000, 2040], "Table 4. Test accuracy against the published results of Schuster et al. (2021, Table 4).", [4]));
add(P(`Our model is far behind ALBERT trained on VitaminC, by about 27 points on real edits. Size is not the reason: ALBERT-base has a similar number of parameters (around 12 million). The difference is pre-training. ALBERT learned English from billions of words before seeing VitaminC; our model learned everything from VitaminC alone. It does beat ALBERT trained on FEVER on real edits, which shows that training on contrastive data matters too. The practical conclusion is clear: the next local model should be a pre-trained encoder fine-tuned as we did, and the cascade and guarantee will carry over unchanged. Our model earns its place in the system not by accuracy but because the guarantee controls its mistakes and it costs nothing to run.`));

// ---------------------------------------------------------------- 4 future
add(H1("4. Future Directions"));
add(P(`With six to twelve more months we would work on the following, roughly in this order.`));
newList();
add(N(`**A pre-trained local verifier.** Fine-tune DeBERTa-v3 [10], fully or with LoRA adapters [12] (pipeline and Colab notebook ready), with our match features and long-page data, then distil it to a smaller model for CPU use. Table 4 suggests a gain of 20 points or more, which would let the free tier settle many more claims and cut Claude costs sharply.`));
add(N(`**Calibration on our own agent's claims.** Two of us would label 300 to 500 claims from real reports (with inter-annotator agreement), and calibrate the full cascade on them, separately for domains such as news, science and law. This turns the VitaminC-based guarantee into one about the claims users actually see.`));
add(N(`**Harder long-page training.** Our filler sentences come from unrelated articles. Real neighbours are on the same topic, which is harder. Using the full Wikipedia article of each VitaminC row as context would close this gap.`));
add(N(`**Running the Claude experiments.** Measure the real accuracy and cost of Haiku and Sonnet on VeriInject and on agent claims, run several rounds of "Improve now", and compare the full system end to end against a single agent and against Claude checking every claim, including on DeepResearch Bench [11].`));
add(N(`**Stronger guarantees.** Learn-then-Test bounds the average miss rate. Conditional guarantees per error type (numbers, names) or per domain, and online recalibration when the drift alarm fires, would make the bound more useful.`));
add(N(`**Practical access to sources.** Many legal and academic sources are behind paywalls. Letting users upload the source PDFs, and packaging the checker as a browser or word-processor add-on, are the main steps between this prototype and something people would use daily.`));

// ---------------------------------------------------------------- 5 conclusion
add(H1("5. Conclusion"));
add(P(`We built a research agent that checks its own citations and, more usefully, a checker that can verify any cited report. We implemented four techniques: a small transformer trained from scratch with explicit match features, grounded Claude verifiers whose quotes are checked by code, Learn-then-Test calibration of a verification cascade, and blame-aware repair with distillation from Claude. Our final local model reaches ${pct(vt.v2.accuracy)} on VitaminC and catches ${pct(inj["v2 (live)"]["ALL ERRORS"])} of planted citation errors in about 3 ms per claim; the certified threshold kept the miss rate at ${pct(c10["miss rate"])} against a promised 10%, and the promise held in 100 repeated trials.`));
add(P(`Which technique matters most? The guarantee. A checker that cannot say how often it is wrong is hard to rely on, and Learn-then-Test gave us that number with a weak model and would give it with a strong one. Is the problem solved? Partly. The guarantee holds on data like our calibration data, and the system is honest when it cannot certify anything. But our local model is too weak to carry much of the load, so in practice most claims still go to Claude, and we have not yet measured Claude's real accuracy on our own reports. A pre-trained verifier, calibration on real agent claims, and source uploads for paywalled documents would solve the problem much better than further tuning of the from-scratch model.`));

// ---------------------------------------------------------------- 6 references
add(H1("6. References"));
const refs = [
  "Anthropic (2025). How we built our multi-agent research system. Anthropic Engineering blog.",
  "Liu, N. F., Zhang, T., and Liang, P. (2023). Evaluating verifiability in generative search engines. Findings of EMNLP 2023.",
  "Cemri, M., Pan, M. Z., Yang, S., et al. (2025). Why do multi-agent LLM systems fail? arXiv:2503.13657.",
  "Gao, T., Yen, H., Yu, J., and Chen, D. (2023). Enabling large language models to generate text with citations. EMNLP 2023.",
  "Min, S., Krishna, K., Lyu, X., et al. (2023). FActScore: Fine-grained atomic evaluation of factual precision in long form text generation. EMNLP 2023.",
  "Gao, L., Dai, Z., Pasupat, P., et al. (2023). RARR: Researching and revising what language models say, using language models. ACL 2023.",
  "Gou, Z., Shao, Z., Gong, Y., et al. (2024). CRITIC: Large language models can self-correct with tool-interactive critiquing. ICLR 2024.",
  "Thorne, J., Vlachos, A., Christodoulopoulos, C., and Mittal, A. (2018). FEVER: A large-scale dataset for fact extraction and verification. NAACL 2018.",
  "Schuster, T., Fisch, A., and Barzilay, R. (2021). Get your Vitamin C! Robust fact verification with contrastive evidence. NAACL 2021, pp. 624–643. Dataset: VitaminC, github.com/TalSchuster/VitaminC (CC BY-SA 3.0).",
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
  "Devlin, J., Chang, M.-W., Lee, K., and Toutanova, K. (2019). BERT: Pre-training of deep bidirectional transformers for language understanding. NAACL 2019.",
];
refs.forEach((r, i) => add(new Paragraph({ spacing: { after: 70, line: 252 }, indent: { left: 440, hanging: 440 },
  children: [new TextRun({ text: `[${i + 1}] `, font: FONT, size: 20 }), new TextRun({ text: r, font: FONT, size: 20 })] })));
add(H3("Software, services and compute"));
[
  "Anthropic Claude API (Claude Haiku 5.5, Claude Sonnet 5.5; Citations, web search and prompt caching features), docs.claude.com. Also used, as an AI assistant, to generate most of the code (see AUTHORS.md).",
  "PyTorch 2.9, HuggingFace tokenizers, NumPy, pandas, scikit-learn, matplotlib, FastAPI, Docker.",
  "Compute: all training and evaluation in this report ran on two CPU cores (no GPU). Training time: 92 minutes (v1) and 47 minutes (v2).",
].forEach((t) => add(B(t)));

const doc = new Document({
  creator: "Willie Matombo, Tino Abel Tembo, Thelma Munyuki",
  title: "VeriLoop: Final Project Report",
  styles: {
    default: { document: { run: { font: FONT, size: 22 } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 28, bold: true }, paragraph: { spacing: { before: 300, after: 120 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 24, bold: true }, paragraph: { spacing: { before: 220, after: 100 }, keepNext: true, outlineLevel: 1 } },
      { id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 22, bold: true, italics: true }, paragraph: { spacing: { before: 160, after: 80 }, keepNext: true, outlineLevel: 2 } },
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
Packer.toBuffer(doc).then((b) => { fs.writeFileSync(path.join(__dirname, "VeriLoop_Final_Report.docx"), b); console.log("written", children.length, "blocks"); });
