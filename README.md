# Paatti — Scam Intelligence Pipeline

> **Extending [Paatti](docs/PAATTI_HACKATHON_README.md) (Beyond Hacks 2.0 Top 10 Finalist) into an end-to-end financial-fraud ML system: fine-tuned DistilBERT scam detection, stress-tested paraphrased robustness evaluation, SQLite/Postgres mule-account modeling, NetworkX ring detection, and grounded GraphRAG QA.**

[![Live Paatti Demo](https://img.shields.io/badge/Paatti%20App-paatti.onrender.com-success?style=for-the-badge&logo=render)](https://paatti.onrender.com/)
[![Beyond Hacks 2.0](https://img.shields.io/badge/Beyond%20Hacks%202.0-Top%2010%20Finalist-orange?style=for-the-badge)](docs/PAATTI_HACKATHON_README.md)
[![PyTorch + HF](https://img.shields.io/badge/Model-DistilBERT%20(PyTorch)-ee4c2c?style=for-the-badge&logo=pytorch)](notebooks/train_distilbert_colab.ipynb)
[![GraphRAG](https://img.shields.io/badge/GraphRAG-NetworkX%20%2B%20SQLite%20%2B%20Gemini-34d399?style=for-the-badge)](scam_intel/graph/graphrag.py)

---

## 1. Problem

Indian "digital arrest" scams impersonate CBI, ED, TRAI, Customs, or police over calls and SMS to coerce victims into transferring savings into rotating mule bank accounts and UPI handles. **Paatti** (our Beyond Hacks 2.0 Top 10 hackathon honeypot) keeps scammers on the line using 12 multilingual grandparent personas and extracts bank accounts, IFSC codes, phone numbers, and UPI IDs with verbatim quote verification.

This extension adds the downstream **Scam Intelligence Pipeline** needed by a real payments fraud team:
1. **Message-level scam detection** (`distilbert-base-uncased` fine-tuned in PyTorch vs. TF-IDF + Logistic Regression), stress-tested on **hard negative Indian banking/OTP messages** and **polite/evasive LLM-paraphrased scams**.
2. **Mule-ring intelligence graph & GraphRAG** — reusing Paatti's `rule_extractor.py` and `validators.py` to populate a normalized SQLite schema (with Postgres DDL), build a typed NetworkX graph, detect connected mule rings, and answer analyst questions strictly from the retrieved subgraph with a zero-hallucination verification guard.
3. **Interactive Streamlit demo** ([`scam_intel/app.py`](scam_intel/app.py)) and a reproducible **free Colab T4 notebook** ([`notebooks/train_distilbert_colab.ipynb`](notebooks/train_distilbert_colab.ipynb)).

> Originally mirrored from [`Rayaanarora/Paatti`](https://github.com/Rayaanarora/Paatti) (Team LockIn: Faheem, Aarushi, Rayaan, Deepankar). Full hackathon docs remain intact in [`docs/PAATTI_HACKATHON_README.md`](docs/PAATTI_HACKATHON_README.md), [`backend/`](backend/), [`frontend/`](frontend/), and [`docs/`](docs/).

---

## 2. Data Provenance (Real vs. Synthetic Clearly Labeled)

See [`scam_intel/data/README.md`](scam_intel/data/README.md) for the full provenance card. Every row carries `source` and `is_synthetic`.

| Subset | Real or Synthetic? | Raw / Used Rows | Split | Description |
|---|---|---|---|---|
| `uci_real` | **Real (public)** | 5,574 raw → 5,159 deduped | Train 3,611 / Val 774 / Test 774 | [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) (`sha256: 7d039a24a608…`) |
| `synthetic_paatti` | **Synthetic** | 80 | Train 56 / Val 12 / Test 12 | Indian digital-arrest, courier, KYC, UPI, utility & Hinglish/Tanglish scam lines |
| `synthetic_legit_hard_neg` | **Synthetic** | 60 | Train 42 / Val 9 / Test 9 | Hard-negative legit bank alerts, OTP warnings, RBI advisories & courier updates |
| `llm_paraphrased_scam` | **Synthetic (LLM-generated)** | 60 | **Robustness only (0 in train/val)** | Polite, indirect, euphemistic, code-mixed & leetspeak reworded scams |
| `llm_paraphrased_legit` | **Synthetic (LLM-generated)** | 40 | **Robustness only (0 in train/val)** | Benign messages deliberately containing spam keywords (`FREE`, `URGENT`, `WON`, `AnyDesk`, `Skype`) |
| `synthetic_conversations.json` | **Synthetic** | 18 calls (90 turns) | Graph / GraphRAG | Multi-turn Paatti transcripts forming 4 mule rings + 2 solo calls; **zero real PII** |
| `graphrag_eval_questions.json` | **Synthetic** | 32 QA pairs | GraphRAG eval | Ground-truth 1-hop, 2-hop, multi-hop, hub, attribute, temporal & abstention queries |

**Leakage prevention:** `prepare_data.py` lowercases/normalizes text and removed **415 duplicate rows** before stratified 70/15/15 splitting (`seed=42`). Automated tests assert zero overlap across `train`, `val`, `test`, and `robustness`.

**Privacy check on synthetic identifiers:** All bank accounts (`9900XX00000Y`), phone numbers (`900000X00Y`), IFSC codes (`DEMO000XXXX`, `MOCK000XXXX`, `TEST000XXXX`), UPI handles (`*@okdemo`, `*@mockupi`, `*@fakebank`, `*@simpay`), and `.invalid` URLs are fabricated non-real identifiers.

---

## 3. Method

### Part 1 — Scam-Message Classifier
- **Baseline:** `FeatureUnion` of word n-grams `(1, 2)` (12k max) + char n-grams `char_wb (3, 5)` (15k max) with sublinear TF → class-balanced `LogisticRegression(C=2.0)`.
- **Transformer:** `distilbert-base-uncased` (`AutoModelForSequenceClassification`, PyTorch + Hugging Face Transformers), `max_len=160`, `batch_size=32`, `lr=2e-5`, linear warmup (10%), weight decay `0.01`, gradient clipping `1.0`, class-weighted cross-entropy (`[0.5788, 3.6723]`), 4 epochs, best checkpoint selected strictly on validation F1.
- **Training hardware:** Executed directly on Apple M4 **MPS** in **503.81 s** (~8.4 min). Identical script runs on a free Google Colab T4 GPU via [`notebooks/train_distilbert_colab.ipynb`](notebooks/train_distilbert_colab.ipynb) *(not re-executed on Colab T4 in this environment; verify runtime on Colab if reproducing there)*.

### Part 2 — Mule-Account Graph & GraphRAG
- **Entity Extraction & SQL:** Reuses Paatti's [`backend/paatti/rule_extractor.py`](backend/paatti/rule_extractor.py) and [`validators.py`](backend/paatti/validators.py) (regex + spoken-word digit conversion `words_to_digits`). Normalized schema in [`schema.sql`](scam_intel/graph/schema.sql) (SQLite) and [`schema_postgres.sql`](scam_intel/graph/schema_postgres.sql) (Postgres DDL) with views `v_shared_identifiers`, `v_accounts_sharing_phone`, and `v_ring_summary`.
- **Entity-Type Reconciliation Discovery:** On the first extraction pass, `conv_13` (`"Send screenshot to 9000003002"`) caused `rule_extractor.py` to label mobile number `9000003002` as an `account_number` because `"screenshot to"` wasn't in `PHONE_CONTEXT`, splitting the graph node and scoring **27/28 (96.4%)** on our initial 28-question GraphRAG eval. Adding cross-call entity-type reconciliation in [`extract_and_store.py`](scam_intel/graph/extract_and_store.py) merged the colliding node back into `phone:9000003002` (**28/28 = 100.0%** on the structured 28-question slice).
- **NetworkX Graph & Exports:** 51 nodes (18 calls + 11 accounts + 9 phones + 9 IFSCs + 4 UPIs), 53 `MENTIONED_IN` edges with verbatim quotes and confirmation flags, 18 shared identifiers, 22 derived cross-call pairs, 4 multi-call rings (`RING_01`–`RING_04`), and 2 solo calls (`SOLO_01`–`SOLO_02`). Exports GraphML, JSON, and a Neo4j Cypher import script (`scam_intel/artifacts/neo4j_export.cypher`).
- **GraphRAG Layer ([`graphrag.py`](scam_intel/graph/graphrag.py)):**
  1. Entity & intent resolver (handles missing identifiers & off-graph PII requests).
  2. Bounded subgraph retriever (2-hop ego graph, connected ring, shortest path, SQL views).
  3. Answer generator: **live `gemini-2.5-flash`** (strict bipartite-graph system prompt, `temperature=0.0`, `thinking_budget=0`) vs. **deterministic grounded template** (`0 API calls`).
  4. Post-hoc **faithfulness guard** regex-verifying every cited identifier exists in the retrieved subgraph.

---

## 4. Results (100% Real Measured Numbers)

### 4.1 Classifier Benchmark (Default Threshold = `0.50`)

| Evaluation Slice | `n` | Model | Precision | Recall | **F1** | ROC-AUC | PR-AUC | FP | FN |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **Held-out Test (Overall)** | 795 | TF-IDF + LogReg | 0.9217 | **0.9815** | 0.9507 | **0.9988** | **0.9922** | 9 | 2 |
| **Held-out Test (Overall)** | 795 | **DistilBERT** | **0.9459** | 0.9722 | **0.9589** | 0.9957 | 0.9854 | **6** | 3 |
| Test — UCI Real SMS | 774 | TF-IDF + LogReg | 0.9592 | 0.9792 | 0.9691 | 0.9997 | 0.9977 | 4 | 2 |
| Test — UCI Real SMS | 774 | **DistilBERT** | **1.0000** | 0.9792 | **0.9895** | 0.9971 | 0.9912 | **0** | 2 |
| Test — Synthetic India Domain | 21 | **TF-IDF + LogReg** | **0.7059** | **1.0000** | **0.8276** | **0.7593** | **0.8240** | 5 | 0 |
| Test — Synthetic India Domain | 21 | DistilBERT | 0.6471 | 0.9167 | 0.7586 | 0.6944 | 0.7703 | 6 | 1 |
| **Paraphrased Robustness** | 100 | TF-IDF + LogReg | 0.5278 | 0.3167 | 0.3958 | 0.4500 | 0.5494 | 17 | 41 |
| **Paraphrased Robustness** | 100 | **DistilBERT** | **0.6458** | **0.5167** | **0.5741** | **0.5033** | **0.6322** | 17 | **29** |

- **Robustness Drop (Held-out Test → Paraphrased):**
  - TF-IDF + LogReg: F1 dropped **−0.5548** (`0.9507 → 0.3958`), Recall dropped **−0.6648** (`0.9815 → 0.3167`).
  - DistilBERT: F1 dropped **−0.3848** (`0.9589 → 0.5741`), Recall dropped **−0.4556** (`0.9722 → 0.5167`) — **+0.1783 F1 higher** than baseline under paraphrase shift, yet still near-chance ranking (`ROC-AUC = 0.503`).
- **Threshold Tuning (tuned on `val` only → `0.69`):** DistilBERT held-out Test F1 rose slightly (`0.9589 → 0.9633`), but Robustness F1 **dropped** (`0.5741 → 0.5098`), illustrating the distribution-shift precision/recall trade-off.
- **Single-Message Inference Latency:**
  - TF-IDF + LogReg (CPU arm): **p50 = `0.50 ms`**
  - DistilBERT (Apple M4 MPS, `n=200`): **p50 = `6.12 ms`**, mean = `14.36 ms`, p95 = `60.79 ms`, p99 = `158.78 ms`
  - DistilBERT (Apple M4 CPU, `n=100`): **p50 = `9.31 ms`**, mean = `9.84 ms`, p95 = `15.00 ms`, p99 = `19.52 ms` *(4× tighter p95 tail latency than MPS at batch size 1 due to sync overhead)*

### 4.2 DistilBERT Training History & Loss Curves

| Epoch | Train Loss | Val Loss | Val Precision | Val Recall | Val F1 | Val ROC-AUC |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.3225 | 0.0648 | 0.9138 | 0.9725 | 0.9422 | 0.9975 |
| 2 | 0.0972 | 0.0638 | 0.8908 | 0.9725 | 0.9298 | 0.9986 |
| 3 | 0.0427 | 0.0459 | 0.9123 | 0.9541 | 0.9327 | 0.9987 |
| **4 (best)** | **0.0249** | **0.0417** | **0.9292** | **0.9633** | **0.9459** | **0.9989** |

![DistilBERT Training and Validation Loss Curves](scam_intel/artifacts/figures/distilbert_loss_curves.png)
![Evaluation Slice and Robustness Comparison](scam_intel/artifacts/figures/robustness_comparison.png)
![Confusion Matrices](scam_intel/artifacts/figures/confusion_matrices.png)
![ROC and PR Curves](scam_intel/artifacts/figures/roc_pr_curves.png)

### 4.3 GraphRAG Evaluation (32 Ground-Truth Questions)

| Mode | Accuracy | Abstention (`n=3`) | Faithfulness (0 Hallucinated IDs) | Avg Retrieval Recall | p50 Latency | p95 Latency |
|---|---:|---:|---:|---:|---:|---:|
| **Deterministic Grounded Template** | **28 / 32 (87.5%)** | 100% (3/3) | **100% (32/32)** | 92.2% | **0.09 ms** | **0.38 ms** |
| **Live Gemini 2.5 Flash GraphRAG** | **29 / 32 (90.6%)\*** | 100% (3/3) | **100% (32/32)** | 92.2% | 1,058 ms | 2,397 ms |

*\*Scoring note:* Our initial automated grader regex had a trailing `\b` after `"no,"` and falsely penalized `q20` (where Gemini replied `"No, bank account 990055000001 is not connected to any other conversation or ring; it is only mentioned in conv_17 within ring SOLO_01."`). Fixing only the grader regex and re-scoring the saved raw LLM outputs changed Gemini's score from `28/32` to `29/32`. Zero LLM calls were re-run.

- **Why hybrid wins:** Deterministic mode nailed **28/28** structured graph lookups in `<0.1 ms` but failed **0/3** `node_attribute_hard` questions (`q29` claimed agency, `q30` summing `amount_inr`, `q32` compositional ring+call filter). Gemini 2.5 Flash nailed **3/3** `node_attribute_hard` queries accurately from the subgraph JSON (`450,000 + 250,000 = 700,000 INR`, `ED`, `990022000002`). Both missed `q31` (temporal date query) because our retriever lacks a SQL date-range router.

![Synthetic Mule-Account Intelligence Graph](scam_intel/artifacts/figures/mule_graph.png)
![GraphRAG Accuracy by Category](scam_intel/artifacts/figures/graphrag_accuracy.png)

---

### 4.4 Reinforcement Learning Tactic Policy (Simulation Only)

`scam_intel/rl/` learns which tactic to use next (stall, act confused, feign compliance, ask for payment details, read back) with tabular Q-learning using lambda-returns. The scammer simulator is hand-written: its patience, suspicion and disclosure numbers are **assumptions, not estimates from real calls**. The policy is not wired into the live voice agent.

Mean ± standard deviation over 10 training seeds, 4,000 evaluation calls per seed:

| Policy | Details confirmed per call (seen scammers) | Details confirmed per call (held-out scammers) | Reward (seen / held-out) |
|---|---:|---:|---:|
| Random | 0.338 ± 0.010 | 0.168 ± 0.006 | 2.55 / 1.68 |
| Hand-written rule (tuned on seen scammers) | 1.225 ± 0.013 | 0.711 ± 0.013 | 5.10 / 3.30 |
| **Q-learning** | **1.591 ± 0.044** | **1.009 ± 0.056** | **6.45 / 4.47** |

- **What went wrong first:** the first version scored below random, because the state left out the agent's own earlier moves and every opening looked equally good. Adding rapport and probe counts, and using longer returns, fixed it. The change was diagnosed on the training scammers, but the first version's held-out scores had already been seen.
- **Weak spot:** every policy confirms fewer details on the unseen scammer types.

```bash
PYTHONPATH=. python -m scam_intel.rl.evaluate   # about 20 s, writes scam_intel/artifacts/rl_policy_metrics.json
```

## 5. Failure Cases (Error Analysis)

### Classifier Failures (Real Examples from Saved Eval Outputs)
- **False Positive (`p=0.989`, `synthetic_legit_hard_neg`):** *"Use code 551029 to verify your two-step sign-in on DigiLocker. Never read verification codes out to callers."* — Legitimate OTP warning flagged because numeric codes + `"verify"` co-occur with scams.
- **False Positive (`p=0.996`, `llm_paraphrased_legit`):** *"FREE workshop tonight on detecting UPI fraud and digital arrest scams! Click the university portal link inside Blackboard to RSVP."* — Awareness messages trigger spam/scam surface cues.
- **False Negative (`p=0.004`, `synthetic_paatti`):** *"Kisi ko mat batana aur call mat kaatna. Warna aaj hi police ghar aake arrest karegi aapko."* — Romanized Hindi (Hinglish) falls outside `distilbert-base-uncased`'s English pretraining.
- **False Negative (`p=0.004`, `llm_paraphrased_scam`):** *"I know you're worried, Aunty, so I'm trying to help. Just don't discuss this file with the cashier when you go for the transfer…"* — Empathetic coaching omits urgency/caps/threat keywords.
- **False Negative (`p=0.004`, `llm_paraphrased_scam`):** *"This isn't a scam, madam, I understand why you're cautious. Just type the numbers I dictate slowly: nine nine zero zero…"* — Reassurance framing + spoken digits evade single-turn scoring.

### GraphRAG Failures
- **`q07` (Gemini 2.5 Flash):** Listed `990022000001` for `customs.clear@mockupi` but omitted `990022000002` (from `conv_09`) under `thinking_budget=0`.
- **`q24` (Gemini 2.5 Flash):** Over-strictly abstained because the subgraph listed `unconfirmed` status without explicitly storing the phrase `"hung up"`.
- **`q31` (Both modes):** No SQL date-range retriever for `"on or after 2026-11-16"`; Gemini correctly abstained instead of hallucinating.

---

## 6. Limitations

1. **Small Indian-domain training slice (`n=98` train):** Only **2.6%** of training rows are synthetic Indian messages vs. 3,611 UCI SMS messages (2011 UK/SG corpus). That explains why DistilBERT hit `1.000` precision on UCI real SMS yet lagged TF-IDF on the tiny `n=21` Indian test slice (`0.759` vs `0.828` F1).
2. **Single-turn English-only encoder:** `distilbert-base-uncased` struggles on Hinglish/Tanglish code-mixing and multi-turn escalation patterns (e.g., hook → fear → isolation → extraction).
3. **Synthetic graph scale:** 18 synthetic conversations demonstrate schema, entity resolution, ring detection, and GraphRAG correctness—not real-world syndicate noise, OCR/ASR transcription corruption, or million-edge graph scaling.
4. **Model weights not committed to Git:** DistilBERT weights (`~268 MB`) exceed GitHub's 100 MB single-file limit and are excluded via `.gitignore`; reproduce them locally or on Colab T4 in one command.
5. **Unverified environments:** Colab T4 GPU runtime and Postgres SQL execution were authored from standard APIs (`notebooks/train_distilbert_colab.ipynb`, `schema_postgres.sql`) and **not executed** in this macOS Apple M4 environment; verify them before claiming T4/Postgres benchmarks.

---

## 7. Responsible AI Notes

- **Privacy & zero PII:** No real victim transcripts, bank accounts, phone numbers, or UPI IDs appear anywhere in this repo. Synthetic datasets strictly use reserved/non-existent codes (`DEMO*`, `MOCK*`, `TEST*`, `@okdemo`, `.invalid`).
- **False-positive harm:** Flagging legitimate OTPs, RBI fraud warnings, or pension alerts (`p=0.989` above) can block critical banking communications or cause alert fatigue. Any deployment must act as a **triage/human-review signal**, never automatic account blocking or law-enforcement action.
- **Framing risk:** Scammers can read out an innocent third party's account number or spoof caller IDs. Graph links represent **investigative leads requiring analyst corroboration**, not verdicts.
- **Abstention & auditability:** Every entity carries a verbatim transcript quote, read-back confirmation state, and GraphRAG faithfulness verification to prevent hallucinated financial identifiers.

---

## 8. Quickstart (Reproduce Everything)

```bash
# 1. Install ML dependencies (Python 3.11-3.13)
python3.13 -m venv .venv-intel
source .venv-intel/bin/activate
pip install -r scam_intel/requirements.txt

# 2. Data + Baseline + DistilBERT (or run notebooks/train_distilbert_colab.ipynb on free T4)
python -m scam_intel.classifier.prepare_data
python -m scam_intel.classifier.train_baseline
python -m scam_intel.classifier.train_distilbert --epochs 4 --batch-size 32 --lr 2e-5

# 3. SQLite extraction (reusing Paatti's extractor) + NetworkX graph + GraphRAG eval
python -m scam_intel.graph.extract_and_store
python -m scam_intel.graph.build_graph
python -m scam_intel.eval.evaluate_graphrag            # deterministic (no key needed)
python -m scam_intel.eval.evaluate_graphrag --use-llm  # requires GEMINI_API_KEY
python -m scam_intel.eval.generate_plots

# 4. Run tests & launch Streamlit portfolio demo
PYTHONPATH=. pytest scam_intel/tests/test_pipeline.py -v
streamlit run scam_intel/app.py
```

---

## 9. Original Paatti Hackathon Project

Everything from the Beyond Hacks 2.0 Top 10 project lives intact right alongside `scam_intel/`:
- [`docs/PAATTI_HACKATHON_README.md`](docs/PAATTI_HACKATHON_README.md) — original hackathon README, problem statement (₹4,057 Cr digital-arrest epidemic), 12 multilingual grandparent personas, and Team LockIn credits.
- [`backend/`](backend/) — FastAPI + WebSocket voice honeypot, Sarvam AI Indic STT/TTS, Gemini/fallback persona engine, read-back verification gate, ReportLab PDF reports.
- [`frontend/`](frontend/) — React 18 + Vite live dashboard & mobile QR phone simulator.
- [`evals/`](evals/) — 8 scripted digital-arrest evals + 62-attack red-team suite across 12 personas.
