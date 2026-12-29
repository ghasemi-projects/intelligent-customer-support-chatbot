# Independent banking evaluation protocol

Collect 200 new, single-turn English requests after freezing the deployed classifier, tokenizer, temperature, BGE reference index and acceptance threshold. Prior BANKING77 test scores informed model development. Keep this collection hidden from developers until annotation and overlap screening are complete. Never use predictions, confidence, past errors or benchmark sentences to solicit, select or revise requests.

## Collection plan

Use the blank UTF-8 CSV in this directory. The first three fields are fixed collection slots, not verified labels. Banking IDs use zero-based official order from `configs/datasets.json`. Preserve spelling, capitalization and punctuation in label names.

| Target | Count | Authoring guidance |
|---|---:|---|
| Banking | 154 | Two requests for each of 77 supported intents. Use distinct circumstances and wording. |
| Distant OOS | 15 | Unrelated everyday tasks without a financial objective. |
| Lexical OOS | 15 | An unsupported task sharing a banking term, such as travel visas or hotel reservations. Make the nonbanking context explicit. |
| Adjacent OOS | 16 | Clearly unsupported financial tasks, such as loan underwriting, insurance coverage, tax filing or investment advice. |

The OOS balance gives the extra slot to financial adjacency. Classify by primary goal. An unsupported financial service takes precedence over word overlap. OOS means outside all 77 supported intents. An unclear banking request is not automatically OOS.

Prefer multiple independent human writers. Give each a situation or intended outcome without reference examples, prior predictions or the other writer's request. For each banking pair, seek one direct request and one natural paraphrase of the goal in a different context, preferably from another writer. Vary formality, brevity, spelling, contractions, punctuation, amounts, currency and negation. Preserve natural noise. Avoid repeated frames, label echoes, one-word substitutions and differences in polish that reveal the category. Use fictional details only. Never collect credentials, PIN values, identifiers or real account data.

Include realistic boundary cases with enough evidence to resolve the requested action. Distinguish suspected credential compromise from physical card theft, an unfamiliar purchase from an unfamiliar withdrawal, blocked PIN access from changing a PIN, and a pending transfer from a declined one. Consider the user's primary requested remedy. Do not invent missing context or assume that a missing card is compromised. Hold unresolved, multi-goal and context-dependent slot replies outside the scored set. Replace the slot with a fresh request and log the reason privately.

## Authorship and verification

1. A coordinator keeps the master CSV private. Enter the exact utterance in **request** and a pseudonymous contributor ID in **author**. Record **provenance** as **human** only for original unaided human writing, **ai_assisted** for AI drafting or rewriting assistance, or **generated** for model-authored text even after human editing. For generated content use the submitting curator's ID. In **notes** record generator, version if known, date and assistance for either AI category. Require human review for every row. Report provenance counts and separate human-only results in any mixed collection. Never describe mixed or generated data as independently human-authored.
2. Shuffle requests and give a different human reviewer only opaque temporary IDs, request text and the full taxonomy. Hide slot IDs, targets, provenance and other judgments. The reviewer independently chooses one exact official intent or one of **distant**, **lexical**, **adjacent**. The coordinator joins the blind response into **review_label** and records the reviewer's pseudonymous ID in **reviewer**. Require a brief scope rationale in **notes** for every OOS request and document any borderline banking case.
3. For disagreement, obtain a second blind human judgment. Keep the original judgments and reasoning in a private review log. Retain only defensible, verified matches to the planned slot. Replace unresolved or mismatched items before freezing. Never force agreement by copying the planned label into the review field. An ID and matching string alone cannot prove human authorship or semantic correctness.

## Screening and freeze

From the repository root in PowerShell, check the blank template and create a private working copy once.

~~~powershell
.venv\Scripts\python.exe scripts/validate_independent.py
New-Item -ItemType Directory -Force data/interim/independent
Copy-Item reports/independent_evaluation_template.csv data/interim/independent/v1.csv -Confirm
~~~

After collection and verification, run the following command on the private copy.

~~~powershell
.venv\Scripts\python.exe scripts/validate_independent.py data/interim/independent/v1.csv
~~~

The validator checks schema, slot IDs, exact quotas, review agreement and attribution. It checks within-set pairs and screens against BANKING77 raw train including consolidated aliases, official test, model development including CV folds, Transformer train and validation, calibration, threshold, both prepared OOS partitions and all three raw CLINC150 splits. Only the coordinator sees match IDs. Reference positions are zero-based within each file. A source may appear in multiple partitions.

Block verbatim matches, normalized matches (NFC, whitespace collapse and case folding) and character five-gram set Jaccard similarity of at least 0.75, regardless of label. The scanner never edits data. Review semantic duplication separately, especially short requests, translated copies, reused scenarios and amount-only changes. Replace overlapping new items and repeat blind verification and screening. Never modify reference examples.

After written human sign-off, freeze the reviewed bytes before any model run.

~~~powershell
.venv\Scripts\python.exe scripts/validate_independent.py data/interim/independent/v1.csv --freeze
Get-FileHash data/interim/independent/v1.csv -Algorithm SHA256
~~~

The exclusive-create manifest records the CSV SHA-256, ordered taxonomy, quotas, provenance counts, validator digest and ordered reference-text fingerprints. Store the CSV and manifest read-only with review sign-off, date, Git revision and hashes of the three deployment configuration files in a separate access-controlled location. Verify the CSV hash against the signed manifest before use. Never overwrite a release. Keep all filled files and logs out of Git. A changed byte requires a new version, review and screening.

A later authorized evaluation must score the frozen release once without fitting or selecting settings. Report counts alongside metrics. Two requests per intent give very imprecise class estimates, and the designed OOS proportion does not estimate production prevalence. Any subsequent model changes informed by these results require a fresh holdout for independent claims.
