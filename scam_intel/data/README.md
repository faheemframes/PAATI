# Data Provenance & Labeling Card

Every dataset in `scam_intel/data/` is explicitly tagged with `source` and `is_synthetic` so reviewers can separate real public benchmarks from synthetic or LLM-generated evaluation sets.

| File / Subset | Real or Synthetic | Source | Label Meaning | Role |
|---|---|---|---|---|
| `raw/SMSSpamCollection` (`source="uci_real"`) | **Real (public)** | [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) (Almeida et al., 2011; 5,572 raw rows, deduplicated before split) | `1` = spam/scam SMS, `0` = legitimate ham SMS | Train / Val / Held-out Test |
| `synthetic_paatti_messages.jsonl` (`source="synthetic_paatti"`) | **Synthetic** | Hand/LLM-authored Indian digital-arrest, courier, KYC, UPI, utility, and code-mixed (Tanglish/Hinglish) scam lines modeled on Paatti scenarios | `1` = scam | Train / Val / Held-out Test (subset metrics reported separately) |
| `synthetic_paatti_messages.jsonl` (`source="synthetic_legit_hard_neg"`) | **Synthetic** | Authored hard-negative legitimate Indian financial/OTP/advisory/courier/family messages containing overlapping keywords (`account`, `UPI`, `OTP`, `police`, `Aadhaar`) | `0` = legitimate | Train / Val / Held-out Test (prevents trivial keyword shortcuts) |
| `paraphrased_robustness.jsonl` (`source="llm_paraphrased_scam"`, `source="llm_paraphrased_legit"`) | **Synthetic (LLM-generated)** | Reworded, polite, indirect, code-mixed, and lightly obfuscated scam paraphrases + hard benign messages containing spam-like trigger words (`URGENT`, `FREE`, `WON`, `AnyDesk`, `Skype`) | `1` = scam, `0` = legitimate | **Strict held-out robustness test only** (never seen in train or val) |
| `synthetic_conversations.json` | **Synthetic** | 18 authored multi-turn Paatti-style scam transcripts forming 4 connected mule rings, 1 isolated solo call, and 1 unconfirmed hangup | Multi-turn dialogue + confirmed field annotations | SQLite + NetworkX + GraphRAG |
| `graphrag_eval_questions.json` | **Synthetic** | 28 evaluation questions with deterministic ground-truth entities, call IDs, aggregations, and abstention flags | Expected subgraph entities & abstention flag | GraphRAG benchmark |

## Privacy & Identifier Safety

- **Zero real personal data.** Every phone number (`900000X00Y`), bank account (`9900XX00000Y`), IFSC code (`DEMO000XXXX`, `MOCK000XXXX`, `TEST000XXXX`), and UPI ID (`*@okdemo`, `*@mockupi`, `*@fakebank`, `*@simpay`) in the synthetic transcripts is fabricated and uses non-existent domains/bank codes while still passing format validators in `backend/paatti/validators.py`.
- Any `.invalid` URLs in synthetic phishing examples follow RFC 2606 reserved TLDs so they can never resolve.
- **No leakage across splits:** `prepare_data.py` deduplicates texts after lowercasing/whitespace normalization before performing stratified 70% / 15% / 15% splits and asserts zero overlap with `paraphrased_robustness.jsonl`.

## Known Limitations

- The UCI SMS Spam Collection (2011) skews toward UK/Singapore promotional SMS rather than modern Indian UPI/WhatsApp fraud, which is why synthetic Paatti-style messages were added—and why subset-level metrics are reported separately rather than only one blended F1.
- Synthetic messages and LLM paraphrases are cleaner and narrower than live ASR transcripts from real scammer calls (background noise, transcription errors, regional code-switching).
