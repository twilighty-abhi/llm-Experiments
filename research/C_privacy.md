# Lane C: the privacy side. What masking protects and what it does not

*Research date: 9 December 2026. Web research only; no models were downloaded or run.*
*Author: research subagent (lane C). Ledger: `ledger_C.json`.*

> **Not legal advice.** Section 3 summarises public legal texts and commentary so that engineering decisions can be made. It is not a legal opinion. Get advice from an Indian data-protection lawyer before you process other people's data for a client or a product.

**Confidence legend:** **High** means a primary source (statute, gazette, official provider docs) or a peer-reviewed paper. **Medium** means a preprint or an independent benchmark with published methodology. **Low** means a vendor's own benchmark, a single-author repo, or something I inferred. "Analysis" marks my own reasoning; it has no source.

---

## TL;DR: decision-relevant findings

1. **Masking is pseudonymisation, not anonymisation, in both law and practice.** Masked data you can reverse, or that still holds quasi-identifiers, remains personal data under India's DPDP Act. The Act's only test is whether the person is "identifiable".[24][27] The EDPB says pseudonymised data is still personal data, even when another party holds the key.[31] The CJEU's *EDPS v SRB* judgment adds a nuance: it may not be personal data for a recipient that has no reasonable means to re-identify.[32] The DPDP Rules name masking and "virtual tokens" as *security safeguards* for personal data. They are not a way out of the Act.[30][27] (High)
2. **The biggest residual risk for the spreadsheet path is quasi-identifiers, not names.** Classic results show that 87% of Americans are unique on ZIP + birth date + sex, and that 99.98% can be re-identified with 15 demographic attributes.[15][14] LLM agents now carry out linkage attacks cheaply: up to 68% recall at 90% precision on pseudonymous profiles.[15] In rural India the linkage data is public. PM-KISAN publishes beneficiary lists browsable down to the village,[46] and state land-record portals such as MP Bhulekh are free to view: you pick a village, search by plot number or owner name, and see the owner and the area.[47] A row with village + land size + income + group can therefore point to a household even after the name is masked. (High for the mechanisms; the India linkage is Analysis.)
3. **No single local detector is good enough for Indian data. Layer them, and fail closed.** On a 25-language benchmark, OPF reaches 0.51 partial F1 against Claude Sonnet 4.6 at 0.64.[3] Independent tests find OPF recall-biased (precision 0.31–0.54) and collapsing on Arabic and Cyrillic scripts.[2] In an Indic test set, OPF flagged 87% of PII-free texts.[10] Its own model card lists "over-redaction of public entities, locations" and under-detection of "regional naming conventions". That matches the place-versus-person confusion you saw.[53] Stock Presidio misses every Aadhaar and PAN number until India recognisers are added.[12][9] Indic-specific models do far better on Indian text: Chitragupta reaches F1 0.929, and CobuildX's 58M model reaches 0.925, on IndicPIIDetX.[11] (Medium)
4. **For agents, the leaks are in the plumbing, not only in the prompt.** Many gateways never scan tool-call arguments. LiteLLM's Presidio guardrail, LangChain, NeMo Guardrails and Kiji all pass them through untouched.[6] Run directly, Claude Code sent 24 of 24 planted values to its provider.[8] In the "code, not data" loop, tracebacks, printed outputs and `df.head()` sent back to the cloud model are the same kind of side channel (Analysis).
5. **"Schema + profile only" is a well-supported design, but the profile itself leaks.** Seed rows placed in prompts leak measurably; adding summary statistics instead reduced worst-case membership-inference AUC by 14 points.[20] PandasAI's `enforce_privacy` sends only column names.[23] Hermetic sends only shape metadata and runs code "blind". It also warns that metadata still includes numeric ranges and categorical labels.[22] Your own benchmark (31/31 from a masked column profile) says the profile route costs no accuracy on that test. (Medium)
6. **DPDP timing:** the main obligations (sections 3–17, Rules 3, 5–16) start on **13 May 2027**, 18 months after the 13 November 2025 notification.[28][29][26] Cross-border transfer is allowed by default. Section 16 lets the government blacklist countries,[24] and Rule 15 adds government-specified requirements for making data available to foreign States.[29] The Act has no "sensitive data" tier.[58] Activity for "personal or domestic purpose" is out of scope.[24] (High)
7. **Provider terms (API, Dec 2026):** none of Anthropic, OpenAI or Google (paid tier) trains on API data by default.[37][39][44] Default abuse-log retention is up to 30 days at Anthropic and OpenAI and 55 days at Google.[34][39][49] Zero data retention (ZDR) is never the default at these three. It needs an arrangement with sales at Anthropic, eligibility at OpenAI, and specific configuration on Vertex.[35][39][45] Bedrock does not store prompts or outputs by default.[38] Anthropic's own API offers only `global` or `us` inference.[36] For in-India processing, OpenAI offers India inference residency (initially GPT-6 Luna),[41][40] and Bedrock offers India-geo Claude (Opus 5, Sonnet 5, Haiku 4.5).[38] **Consumer plans differ:** Claude Free/Pro/Max data is used for training if the setting is on, with 5-year retention.[37] The Gemini free tier may be human-reviewed and says "do not submit… personal information".[44] (High)
8. **Prior art exists for each part of the design.** PAPILLON (local model delegates to a cloud model: 85.5% quality, 7.5% leakage),[48] PrivScope (re-identification cut from 64.3% to 23.1%),[16] SurrogateShield (realistic surrogate values beat placeholders by 13 BERTScore points),[51] MaskSQL (abstraction for text-to-SQL),[18] and InData (the LLM may only call verified tools).[17] A 2026 paper finds that the router decision itself leaks topic sensitivity.[50] (Medium)

---

## 1. Local PII detection, late 2026

### 1.1 Published numbers

Benchmarks disagree sharply with each other, and vendors win their own benchmarks. Read every row with its caveat.

| Detector | Size / licence | Published result | Caveat |
|---|---|---|---|
| **OpenAI Privacy Filter (OPF)**, released 22 Apr 2026 | 1.5B total / 50M active MoE, Apache-2.0, 8 labels, 128k context[1] | Vendor: F1 96% on PII-Masking-300k (P 94.04%, R 98.04%); 97.43% on a corrected version[1] | In-distribution synthetic benchmark. |
| OPF, independent (arXiv 2608.02616) | as above | F1 0.855 on AI4Privacy vs Presidio 0.431; SPY-medical 0.464; precision 0.31–0.54 and recall 0.70–0.85 on most domains; person names F1 0.40[2] | Hindi/Devanagari 0.268 F1 on MultiCoNER person names, Arabic 0.038, Cyrillic 0.027; "avoid OPF for non-Latin scripts"[2] |
| OPF, REDACT benchmark (25 languages, 51 types) | | Partial micro-F1 0.512 vs Claude Sonnet 4.6 0.636, GPT-4.1 0.597, GLiNER 0.320, Presidio 0.195[3] | Presidio recall on the HIGH-sensitivity tier: 0.07[3] |
| OPF, privaite-bench (8 corpora, 1,607 docs) | | 66.6% of direct identifiers fully masked; 47.7% on real text[6] | Run by the PrivAiTe author (conflict of interest disclosed)[6] |
| **GLiNER2-PII** (Fastino) | 300M, 42 types, Apache-2.0[4] | Vendor: SPY avg F1 0.471 vs NVIDIA 0.391, OPF 0.373[4] | On privaite-bench it ranks *below* NVIDIA GLiNER-PII (75.5% vs 80.2%)[6] |
| **NVIDIA GLiNER-PII** (released 28 Oct 2025) | 570M, 55+ categories[5] | Strict F1: Argilla 0.70, AI4Privacy 0.64, Nemotron-PII 0.87 (threshold 0.3)[5] | 413 ms/doc on CPU in privaite-bench[6] |
| **Presidio** (stock) | rules + spaCy | 61.6% direct identifiers masked (privaite-bench)[6]; 0 of 77 Aadhaar and 0 of 65 PAN detected until India recognisers were added[12] | US names recall 0.95 vs Indian names 0.76[12] |
| **PrivAiTe** 0.8.x (proxy) | MiniLM preset, 10–37 ms/doc[6] | 90.6% overall; 82.9% on corpora it never trained on[6][8] | Author's own model and benchmark |
| **nullpii** 0.6 (proxy, GLiNER fine-tune) | 1.2 GB model download[7] | Coding-agent traffic: 8.9% leak rate, 85.4% of must-stay-readable items kept; OPF 14.5% leak[7] | Pre-1.0; describes itself as "pseudonymisation, not anonymisation"[7] |
| **pii-firewall** | wrapper over regex / Presidio / GLiNER / OPF / Nemotron backends with a rehydration vault[13] | No accuracy numbers found in the README[13] | Accuracy depends on which backend you pick |
| **Chitragupta** (Indic) | 560M XLM-R-large + checksum rules, 13 Indian languages, Apache-2.0[10] | Own test F1 0.959; indiapii-bench 0.954; Ylemis 0.878 (short addresses: recall 0.22)[10] | Synthetic evaluation only. The card says there is no public human-labelled Indian test set[10] |
| **CobuildX Indic PII v0.2** | 17M / 36M / 58M[11] | IndicPIIDetX (14 shared types): 58M F1 0.925, 17M F1 0.861; Presidio 0.332; GLiNER-PII-large 0.488[11] | Benchmark and models come from the same group[11] |
| **MaskFlow** (Indian IDs) | regex + checksums | Aadhaar 98.4%, PAN 100%, person names 52.4%, addresses 43.3%[9] | Finds Devanagari names only after a cue such as `नाम:`[9] |

### 1.2 Weak spots that matter for this user

- **Indian names and IDs.** A naive 12-digit regex scores 54.4% on Aadhaar because order and account numbers look the same. Verhoeff checksum validation lifts it to 98%+.[9] PAN-format rules alone gave precision 0.30 because product codes match the pattern.[12]
- **Non-Latin scripts and code-mixing.** IndicPIIDetX was built for Indian text as it is actually written: 12 scripts, their romanised forms, code-mixing, and case endings attached to names ("[Ravi]ko").[11] The OPF evaluators link the script collapse to gaps in training-data coverage rather than to tokenisation alone, and they flag that the two are confounded.[2]
- **Places versus people.** OPF's model card lists "over-redaction of public entities, locations, or common nouns when local context is ambiguous" and "under-detection of uncommon personal names, regional naming conventions, initials, honorific-heavy references".[53] On Chitragupta's Indic test set, OPF flagged 87% of PII-free texts, against 2.4% for Chitragupta.[10] Chitragupta itself does not tag names of gods, places or companies as PERSON, and it often misses short or ambiguous names in casual chat.[10]
- **Look-alikes.** IndicPIIDetX includes 1,489 PII-free documents made of look-alikes (order numbers, helplines, prices). It also labels a person's money amounts (balance, EMI, salary) as PII.[11] Under that definition, your income columns count as personal data.
- **Quasi-identifier groups are not detected at all by span detectors.** QuasiLeak-Bench finds that existing detectors "transfer poorly" and that local LLM detectors "miss most quasi-evidence groups". However, a 4B model fine-tuned on its training split beat the strongest prompted model.[21]

**Analysis: what this means for tables.** NER on single spreadsheet cells is the worst case for these models. A cell like "Rampur" or "Laxmi" has no context, so person, place and goddess are indistinguishable. For tabular data, classify **columns** locally (by header, uniqueness ratio, regex and checksum, and a small model on a sample of values), then apply a column-level policy. Keep span NER for free text: notes, prompts, tool outputs.

---

## 2. Re-identification risk when names are masked but quasi-identifiers remain

### 2.1 Why "names masked" is not enough

- Uniqueness: 87% of the US population is unique on ZIP code, birth date and gender.[15] A generative model estimated that 99.98% of Americans would be correctly re-identified in any dataset using 15 demographic attributes.[14]
- LLMs lower the cost of attacks. They infer location, income and sex from text with up to 85% top-1 accuracy.[55] Agentic pipelines de-anonymise pseudonymous users at up to 68% recall at 90% precision, where non-LLM baselines score near 0%.[15] Off-the-shelf agents linked 6 of 24 "anonymised" Anthropic Interviewer scientist interviews to specific scientific works, in some cases uniquely identifying the interviewee.[52]
- **Indian rural linkage sources are public.** The PM-KISAN portal offers a public beneficiary list selectable by State, District, Sub-District, Block and Village.[46] State land-record portals such as MP Bhulekh are free to view. A visitor picks a village, searches by plot number or owner name, and the plot record shows "the owner, the area, the land type".[47] **Analysis:** a row such as *(block, village, 2.3 acres, ₹90,200/yr, SC)* can be joined to these lists by anyone holding the payload. The frontier provider does not need to be malicious; it only needs to hold the payload for 30–55 days in abuse logs, or to have a breach.

### 2.2 Privacy models (what each one buys you)

- **k-anonymity:** every record is indistinguishable from at least k−1 others on the quasi-identifiers, achieved by generalisation, suppression and top/bottom-coding.[19]
- **l-diversity:** each equivalence class needs enough variety in the sensitive attribute. Otherwise a "homogeneity attack" reveals it (for example, every 20–30-year-old woman in a class has the same diagnosis).[19]
- **t-closeness:** the sensitive-value distribution within each class stays close to the overall distribution.[19]
- **Differential privacy (DP):** a mathematical bound on privacy loss. NIST SP 800-226 (March 2025) describes "privacy hazards", the common pitfalls when DP is put into practice.[54] Analysis: DP fits *aggregate answers* sent to the cloud. It is overkill for a schema profile used only to write code, where you can simply avoid sending values.
- **Small-cell rules from official statistics:** the ONS "10-5 rule" suppresses counts below 10 and rounds other counts to the nearest 5. Cell-key perturbation is the noise-based alternative.[56]

### 2.3 Which parts of a "schema + sample rows + value profile" payload leak, and how to fix each

| Payload element | What can leak (Analysis unless cited) | Mitigation |
|---|---|---|
| Column names | Usually harmless. A header like "Ramesh's plot" leaks. | Run the NER pass over headers; rename to `col_07` plus a semantic type if flagged. |
| **Raw sample rows** | Whole records; seed rows placed in prompts are a measured leak[20] | **Never send real rows.** Generate format-faithful synthetic rows locally (same quirks: `Rs 90,200` strings, subtotal rows, duplicates). PandasAI's older default sent a randomised head; `enforce_privacy=True` sends column names only.[23] |
| Categorical labels (village/block names, castes) | Direct quasi-identifiers; Hermetic notes its metadata "includes… the labels of categorical columns"[22] | Replace labels with stable placeholders (`BLOCK_03`), mapped back locally. Send the level count plus a frequency profile bucketed with the 10-5 rule.[56] |
| min / max / exact quantiles | min and max *are* individual records (the richest household) | Send rounded quantiles (p10–p90) and top-/bottom-code the extremes. |
| value_counts with small counts | A count of 1 singles out a person | Suppress counts < 10 and round the rest.[56] |
| Format examples ("Rs 90,200", "₹1.2L") | Real values | Send *regex-level* format descriptions or synthetic exemplars with the same pattern but different digits. |
| Duplicates / subtotal-row hints | Low risk | Describe structurally ("rows where col_02 == 'Total'"). |
| **Return channel**: tracebacks, printed results, `df.head()` in errors | Real values go straight back to the cloud in the agent loop | "Blind execution":[22] return only typed status, shapes and masked error messages, and run every outbound string through the same detector (proxies that skip tool results leak[6]). |
| Final answers / aggregates | Small-group aggregates can disclose (a mean over n=1) | Enforce a minimum group size on any statistic that leaves the machine; consider DP noise for published aggregates.[54] |

Supporting evidence: in "Risk in Context", LLM generators were among the riskiest tabular synthesisers (up to 54 points higher true-positive rate at 1% FPR). Small batches, low temperature and **summary statistics in place of extra rows** cut worst-case AUC by 14 points.[20] The masked-profile score of 31/31 in your benchmark suggests the frontier model rarely needs real rows to write correct pandas.

---

## 3. Legal framing (not legal advice)

### 3.1 India: DPDP Act 2023 and DPDP Rules 2025

- **Scope test.** "Personal data" means "any data about an individual who is identifiable by or in relation to such data".[24] The Act never defines anonymisation or pseudonymisation and sets no standard for it. Commentators read masked or hashed data as still personal whenever re-identification is reasonably possible. They point to the CJEU's "means reasonably likely" test as a comparable approach.[27] (Commentary, not binding.)
- **Masking is a named safeguard.** Rule 6(1)(a) requires "appropriate data security measures, such as securing of personal data through encryption, obfuscation, masking or the use of virtual tokens mapped to that personal data".[30] Your reversible placeholder vault is that kind of measure. The data stays personal data.[27]
- **Logs.** Rule 6(1)(c) and (e) require access logs and monitoring, and retaining "such logs and personal data for a period of one year" for breach detection, unless another law requires otherwise.[30] Analysis: keep counts and IDs in logs, not real values (nullpii's approach)[7], so the one-year retention does not turn into a second copy of the data.
- **Processors.** The Data Fiduciary stays responsible for processing done by its Data Processor. It may use one only "under a valid contract", and it must take reasonable security safeguards for processing done on its behalf.[24] Analysis: if you run this harness for a client's data, the client is probably the fiduciary and the LLM provider becomes a sub-processor, so the provider's terms (Section 4) matter.
- **Cross-border transfer.** Section 16(1): the government "may, by notification, restrict the transfer… to such country or territory outside India as may be so notified". It is a negative list, and stricter sectoral laws still apply (16(2)).[24] Rule 15 lets the government specify requirements for making personal data available to a foreign State or its agencies.[29][25] No restricted-country list was found as of this research [unverified: I found no notification, but did not search the Gazette exhaustively].
- **Exemptions that may apply to you.** The Act does not apply to data processed "by an individual for any personal or domestic purpose", or to data made public by the data principal or under a legal duty.[24] Section 17(2)(b) exempts processing "necessary for research, archiving or statistical purposes" that is not used for decisions about a specific person and that follows prescribed standards.[27]
- **No special categories.** Unlike the GDPR, the Act treats all personal data the same way (no "sensitive" tier).[58] Caste or category columns therefore carry no extra statutory duty, but they remain high-harm quasi-identifiers (Analysis).
- **Penalties:** up to ₹250 crore.[58]
- **Timeline:** definitions and Board provisions have applied since 13 Nov 2025, and Consent Manager rules since 13 Nov 2026. The main fiduciary duties, sections 3–17 including s.16, and Rules 3 and 5–16 (including Rules 6 and 15) apply from **13 May 2027**.[28][29][26]

### 3.2 GDPR (brief)

- EDPB Guidelines 01/2025: pseudonymised data that can be linked back "is still personal data. This remains true when another party keeps the additional information." Pseudonymisation needs no separate legal basis and counts as a security and data-protection-by-design measure.[31]
- CJEU *EDPS v SRB* (C-413/23 P, 4 Sep 2025): pseudonymised data is not personal data "in all cases and for every person". It may not be identifiable for a recipient without the means to re-identify. The discloser's duty to inform is still judged from the controller's side.[32] Analysis: this helps an EU controller argue the provider holds "non-personal" data, but only if the payload has no quasi-identifier route back. Section 2 shows that is hard for household tables.
- The Digital Omnibus (proposed 19 Nov 2025) would clarify the definition of personal data. The Council adopted its position in October 2026, Parliament has not yet adopted its own, and agreement is expected to slip past February 2027.[33]

---

## 4. What frontier API providers do with inputs (as of Dec 2026)

| | Anthropic (Claude API) | OpenAI API | Google Gemini Developer API | Google Vertex / Agent Platform | AWS Bedrock (Claude) |
|---|---|---|---|---|---|
| Training on API data | No, unless you opt in (e.g. Development Partner Program)[37] | No (since 1 Mar 2023) unless you opt in[39] | Paid: no.[44] **Unpaid: yes, with possible human review.** "Do not submit sensitive, confidential, or personal information"[44] | No without permission[45] | Bedrock's documentation was not checked for this point |
| Default retention | Privacy centre: inputs/outputs deleted "within 30 days"; Usage-Policy-flagged content kept up to 2 years[34]. API docs: conversation content "not retained by default", except Covered Models (Fable/Mythos), which need 30 days[35] | Abuse-monitoring logs 30 days for `/v1/chat/completions` and `/v1/responses`[39] | 55 days for abuse monitoring (prompts, context, output)[49] | Prompt logging for abuse may apply; ZDR is achievable by configuration and request[45] | "Does not store model inputs or outputs" by default; human review if flagged for some models[38] |
| Zero data retention | By arrangement (Legacy ZDR; EFS ZDR in beta)[35] | ZDR for eligible endpoints/orgs[39] | Guaranteed ZDR only through Vertex[43] | Yes, with conditions[45] | Default[38] |
| Regional processing | `inference_geo`: `global` (default) or `us` (1.1× price); workspace geo is `us` only[36] | Regional endpoints incl. `in.api.openai.com`; 10% uplift[40]. India inference residency launched 12 Nov 2026, initially GPT-6 Luna[41] | Paid-tier logs "may be stored transiently or cached in any country" where Google has facilities[44] | Regional | India geo profile routes only between Mumbai and Hyderabad: Opus 5, Sonnet 5, Haiku 4.5[38] |

**Gotchas**

- **Consumer plans differ from the API.** Claude Free/Pro/Max/Ultra data, including Claude Code used from those accounts, trains future models when the setting is on, and is then retained for 5 years (30 days if off).[37] If your Opus/Sonnet/Haiku 5.5 benchmark ran through a subscription rather than an API key, those terms applied.
- **Local artefacts are copies too.** Claude Code keeps session transcripts in plaintext under `~/.claude/projects/` for 30 days by default.[37] Any harness, including yours, that logs prompts or keeps the placeholder vault on disk creates the most sensitive copy of all (Analysis).
- **Feedback buttons reset retention:** Anthropic keeps feedback submissions for 5 years.[34][37]
- **Discrepancy:** Anthropic's privacy centre ("within 30 days")[34] and its API docs ("not retained by default")[35] word default retention differently. Treat 30 days as the safe assumption until it is clarified in writing.

---

## 5. 2025–2026 research and products on privacy-preserving agents

- **PAPILLON** (NAACL 2025): "privacy-conscious delegation" from a local model to an API model. It kept high response quality on 85.5% of queries with 7.5% privacy leakage.[48] This is the closest academic analogue to your router.
- **PrivScope** (May 2026): an on-device "payload governor" for hybrid agents. Identifiers stay local; other units pass "cloud-necessity control" and are abstracted to the least-specific form. Profile leakage went from 17.7% to 0.0% and re-identification from 64.3% to 23.1%.[16]
- **SurrogateShield** (2026): replaces PII with *type-consistent surrogate values* instead of placeholders, plus k-anonymity checks on quasi-identifier combinations. BERTScore utility rose from 81.59% to 94.85%.[51] Analysis: realistic surrogates can make the frontier model treat fake values as real (such as fake village names). Keep surrogates obviously synthetic in code-generation contexts.
- **MaskSQL** (2025): "abstraction" of schema and values for text-to-SQL. It approaches LLM-level accuracy while sharing less.[18]
- **InData** (Nov 2025): the LLM may touch data only through verified tools, never arbitrary code. Accuracy: gpt-oss-120b scores 97.3% on easy questions but 69.6% on hard ones.[17] This trades capability for a much smaller side channel.
- **Hermetic** (2026, open source): "shape over samples" plus "blind execution". The LLM writes code but never sees the results, and every displayed number is traced back to a computation.[22] This is the closest product to your "code, not data" design.
- **Routing-metadata leakage** (Oct 2026): the choice of strong or weak model shifts by topic (e.g. medical requests 31 points less often to the strong model on RouteLLM). Twenty routing decisions separate frequent medical askers with AUC 0.71.[50] Analysis: if a gateway logs your local-vs-cloud decision, it is a sensitivity signal.
- **Agent-traffic benchmarks:** privaite-bench measures leakage by *where* PII sits in a request (tool-call arguments, tool results, system prompt)[6]. nullpii's AB-1 scores both leak rate and keep rate on coding-agent traffic.[7]

---

## 6. Recommendations for this harness (16 GB M5, Qwen3.5-4B/9B local)

1. **Restate the guarantee honestly.** The masking layer gives *pseudonymisation plus data minimisation*, not anonymity.[31][27][7] Write that into the threat model. "The cloud never sees row-level values" is achievable. "The cloud cannot identify anyone" is only true if the quasi-identifier controls below hold.
2. **Spreadsheets: column policy, not cell NER.** Locally, tag each column as direct identifier, quasi-identifier, sensitive attribute or other,[19] using header heuristics, uniqueness ratio, regex plus checksums (Verhoeff for Aadhaar), and the detector on a value sample. Send direct-identifier columns as *shape only*. Send quasi-identifier labels as placeholders. Send numeric columns as rounded, top-coded quantiles with the 10-5 rule on any count.[56] Never send real sample rows. If the model needs examples, synthesise format-faithful fakes locally.[20][23]
3. **Close the return channel.** Treat stdout, exceptions, plots' alt text and intermediate frames as outbound traffic. Default to blind execution: return status, dtype/shape diffs and masked error text.[22] Run the same masker on every tool result and tool-call argument.[6][8]
4. **Measure k before anything row-level leaves.** If a feature ever needs row-level or group-level output (for example "list households where…"), compute k over the quasi-identifier set locally. Refuse, or generalise further, below a threshold you choose (k ≥ 5–10 is common practice [unverified]). Check l-diversity for sensitive columns such as caste or category.[19]
5. **Free-text detector stack (CPU-friendly, fail closed):** (a) regex plus checksum validators for Aadhaar, PAN, GSTIN, IFSC, UPI and Indian mobiles;[9][10] (b) a small Indic model: CobuildX 17–58M or Chitragupta 560M;[11][10] (c) OPF or a GLiNER model as a recall-biased second opinion;[2][6] (d) take the union of spans. Given the 16 GB budget and the benchmark currently running, prefer the 17–58M encoders over adding another 1.5B model. Your patched OPF already takes ~3.4 s per 3k characters.
6. **Use type-correct placeholders and a local gazetteer.** Cut place/person confusion by checking candidate spans against a local list of village, block and district names from your own files. Place names in household data are quasi-identifiers anyway, so mask them as `LOC_n`, not `PERSON_n`. Wrong placeholder types mislead the frontier model's code (Analysis).
7. **Fine-tuning targets (high return):** OPF is beaten by a fine-tuned XLM-R with ~100–500 labelled examples,[2] and a fine-tuned 4B model beat prompted frontier models on quasi-identifier groups.[21] Train the *detector and column classifier* on synthetic Indic data (IndicPIIDetX dev split)[11] before fine-tuning Qwen for routing. Evaluate on IndicPIIDetX test and indiapii-bench. None of these has a human-labelled real-world Indian test set,[10] so also hand-label ~200 of your own rows.
8. **Provider configuration.** Use API keys under commercial terms, never a consumer subscription, for anything with third-party data.[37] Avoid the unpaid Gemini tier entirely.[44] If data localisation becomes a requirement, the realistic options are OpenAI India residency (GPT-6 Luna)[41] or Bedrock's India geo for Claude.[38] Anthropic's first-party API offers only `us`/`global`.[36] Request ZDR once real client data is involved.[35][39]
9. **Protect the vault and the logs.** The placeholder-to-value map is the re-identification key. Keep it encrypted, in memory or with a short TTL. Log counts and IDs only. Reconcile this with Rule 6's one-year log retention by logging *events*, not values.[30][7]
10. **Mind the router's own leak.** Keep routing decisions local, and do not send "this was sensitive" flags to any hosted gateway.[50]

---

## 7. Open questions

- **Whose data is it?** If the spreadsheets describe *other* households (surveys, NGO or client data), DPDP duties likely apply from 13 May 2027 and you or the client are the fiduciary. If it is Abhi's own personal use, s.3(c)(i) may exempt it.[24] This needs a lawyer's view.
- Does the frontier model ever need *real* category labels to write correct code (for example a filter on a named block)? Re-run the 31-question benchmark with categorical labels placeholder-mapped and numeric quantiles rounded, and measure the accuracy cost.
- What k / l thresholds suit small villages, where even "block + group" may have k < 5? Is suppression or refusal acceptable to users?
- Anthropic's default API retention: "within 30 days"[34] or "not retained by default"[35]? Ask for written confirmation.
- Will MeitY issue a Section 16 negative list or Rule 15 orders before May 2027? Neither was found [unverified].
- How well do the Indic detectors do on *your* messy real data? All the Indian benchmarks found are synthetic.[10][11]
- Should aggregates returned to the cloud (for narrative answers) carry DP noise, or is small-cell suppression enough?[54][56]
- Does the local 4B model's own context (prompts, KV cache, logs on disk) need the same protection as the vault? Analysis says yes, if the Mac is shared or backed up to the cloud.

## Sources

[1] https://openai.com/index/introducing-openai-privacy-filter — Introducing OpenAI Privacy Filter
[2] https://arxiv.org/html/2608.02616 — OpenAI Privacy Filter: A Cross-Lingual, Cross-Domain PII Evaluation Across 32 Benchmarks
[3] https://arxiv.org/html/2606.19881 — A Systematically Controlled Multilingual Benchmark for Personal Information Detection
[4] https://fastino.ai/blog/gliner2-pii-open-source-privacy-filtering-with-pii-detection — GLiNER2-PII: Open Source Privacy Filtering with PII Detection
[5] https://huggingface.co/nvidia/gliner-PII — nvidia/gliner-PII \u00b7 Hugging Face
[6] https://github.com/crp4222/privaite-bench — GitHub - crp4222/privaite-bench: Benchmark suite for PrivAiTe PII detection
[7] https://github.com/lBroth/nullpii — lBroth/nullpii: Mask personal data and secrets before they reach an LLM, and put them back on the wa
[8] https://github.com/crp4222/PrivAiTe — crp4222/PrivAiTe: Self-hosted PII redaction proxy for LLM APIs and agent CLIs. Scrubs names, emails
[9] https://dev.to/sodanisomya/out-of-the-box-presidio-doesnt-catch-aadhaar-numbers-we-measured-3o46 — Out of the box, Presidio doesn't catch Aadhaar numbers. We measured.
[10] https://huggingface.co/LatentAILabs/chitragupta-pii-indic — LatentAILabs/chitragupta-pii-indic \u00b7 Hugging Face
[11] https://huggingface.co/datasets/CobuildX-AI/IndicPIIDetX — CobuildX-AI/IndicPIIDetX \u00b7 Datasets at Hugging Face
[12] https://github.com/nishajas291-crypto/Cross-Locale-PII-Detection-Benchmark — GitHub - nishajas291-crypto/Cross-Locale-PII-Detection-Benchmark: Benchmark of Microsoft Presidio vs
[13] https://github.com/neretj/pii-firewall — GitHub - neretj/pii-firewall: Open-source PII firewall for LLM apps. Detect, anonymize and rehydrate
[14] https://nature.com/articles/s41467-019-10933-3 — Estimating the success of re-identifications in incomplete datasets using generative models
[15] https://arxiv.org/abs/2602.16800 — Large-scale online deanonymization with LLMs
[16] https://arxiv.org/html/2605.16630 — PrivScope: Task-scoped Disclosure Control for Hybrid Agentic Systems
[17] https://arxiv.org/html/2511.11933v1 — InData: Towards Secure Multi-Step, Tool-Based Data Analysis
[18] https://arxiv.org/html/2509.23459v2 — MaskSQL: Safeguarding Privacy for LLM-Based Text-to-SQL via Abstraction
[19] https://utrechtuniversity.github.io/dataprivacyhandbook/k-l-t-anonymity.html — K-anonymity, l-diversity and t-closeness | Data Privacy Handbook
[20] https://arxiv.org/html/2507.17066 — Risk In Context: Benchmarking Privacy Leakage of Foundation Models in Synthetic Tabular Data Generat
[21] https://arxiv.org/html/2610.21333 — QuasiLeak-Bench: Evaluating LLM-Based Privacy Detectors on Policy-Conditioned Quasi-Evidence Group R
[22] https://github.com/achalp/hermetic — achalp/hermetic
[23] https://pandasai-docs.readthedocs.io — PANDASAI documentation
[24] https://egazette.gov.in/WriteReadData/2023/248045.pdf — The Digital Personal Data Protection Act, 2023 (No. 22 of 2023), Gazette of India
[25] https://dpdpa.in/dpdpa_rules_2025/Rule_15.htm — Digital Personal Data Protection Act 2022/23 of India
[26] https://dpdpr.in/deadlines — DPDP Act deadlines: 13 May 2027 and earlier dates
[27] https://www.trayambic.com/resources/articles/dpdp-act-anonymisation-pseudonymisation — Anonymisation and Pseudonymisation Under the DPDP Act
[28] https://www.meity.gov.in/static/uploads/2025/11/c56ceae6c383460ca69577428d36828b.pdf — MeitY Gazette notification 13 Nov 2025: DPDP Act commencement (G.S.R. 843(E)) and DPDP Rules 2025
[29] https://dpbi.in/assets/pdf/DPDP_Rules_2025.pdf — 24 MINISTRY OF ELECTRONICS AND INFORMATION TECHNOLOGY
[30] https://www.dpdpa.in/dpdpa_rules_2025/Rule_6.htm — Digital Personal Data Protection Act 2022/23 of India
[31] https://edpb.europa.eu/system/files/2025-02/edpb_summary_202501_pseudonymisation_en.pdf — Pseudonymisation
[32] https://curia.europa.eu/jcms/upload/docs/application/pdf/2025-09/cp250107en.pdf — The Court of Justice clarifies the scope of the concept of personal data in the context of a transfe
[33] https://www.iapp.org/news/a/one-year-on-digital-omnibus-may-face-delays — One year on, Digital Omnibus may face delays | IAPP
[34] https://privacy.anthropic.com/en/articles/7996866-how-long-do-you-store-personal-data — How long do you store my organization\u2019s data?
[35] https://docs.anthropic.com/en/build-with-claude/zero-data-retention — API and data retention
[36] https://docs.anthropic.com/en/manage-claude/data-residency — Data residency
[37] https://docs.anthropic.com/en/docs/claude-code/data-usage — Data usage
[38] https://aws.amazon.com/blogs/machine-learning/amazon-bedrock-expands-claude-model-availability-to-india-cross-region-inference — Amazon Bedrock expands Claude model availability to in-country inferencing in India | Amazon Web Ser
[39] https://developers.openai.com/api/docs/guides/your-data — Data controls in the OpenAI platform
[40] https://developers.openai.com/api/docs/guides/data-residency — Data residency
[41] https://www.business-standard.com/technology/artificial-intelligence/openai-to-process-api-data-run-ai-inference-locally-for-indian-companies-126111201464_1.html — OpenAI to process API data, run AI inference locally for Indian companies | Artificial Intelligence
[43] https://ai.google.dev/gemini-api/docs/zdr — Zero data retention in the Gemini Developer API \u00a0|\u00a0 Gemini API \u00a0|\u00a0 Google AI for Developers
[44] https://ai.google.dev/gemini-api/terms?format=md
[45] https://docs.cloud.google.com/vertex-ai/generative-ai/docs/vertex-ai-zero-data-retention — Gemini Enterprise Agent Platform and zero data retention
[46] https://pmkisan.gov.in/Rpt_BeneficiaryStatus_pub.aspx — \n\tPM-Kisan Samman Nidhi\n
[47] https://clawlaw.in/blog/madhya-pradesh-land-records-online-mp-bhulekh-how-to-check-khasra-2026 — Madhya Pradesh Land Records Online (MP Bhulekh): How to Check Khasra (2026)
[48] https://aclanthology.org/2025.naacl-long.173 — PAPILLON: Privacy Preservation from Internet-based and Local Language Model Ensembles
[49] https://ai.google.dev/gemini-api/docs/usage-policies?hl=en — Abuse monitoring {% id=\u201cabuse-monitoring\u201d %}
[50] https://arxiv.org/html/2610.09981 — Sensitive-Topic Leakage Through LLM Routing Metadata: Measurement and Mitigation
[51] https://arxiv.org/html/2606.29567v1 — SurrogateShield: Beyond Redaction for High-Utility, Privacy-Preserving LLM Interactions
[52] https://arxiv.org/abs/2601.05918 — Agentic LLMs as Powerful Deanonymizers: Re-identification of Participants in the Anthropic Interview
[53] https://cdn.openai.com/pdf/c66281ed-b638-456a-8ce1-97e9f5264a90/OpenAI-Privacy-Filter-Model-Card.pdf — Model Card for OpenAI Privacy Filter
[54] https://csrc.nist.gov/pubs/sp/800/226/final — SP 800-226, Guidelines for Evaluating Differential Privacy Guarantees | CSRC
[55] https://arxiv.org/abs/2310.07298 — Beyond Memorization: Violating Privacy Via Inference with Large Language Models
[56] https://ons.gov.uk/peoplepopulationandcommunity/populationandmigration/populationestimates/methodologies/comparisonofposttabularstatisticaldisclosurecontrolmethods — Comparison of post-tabular statistical disclosure control methods
[58] https://www.hsfkramer.com/notes/data/2023-10/indias-new-data-protection-law-how-does-it-differ-from-gdpr-and-what-does-that-mean-for-international-businesses — India's new data protection law: How does it differ from GDPR and what does that mean for internatio
