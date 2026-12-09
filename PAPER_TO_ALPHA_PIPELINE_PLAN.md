# Paper-to-Alpha Research Pipeline Plan

## Objective

Build a reproducible pipeline that accepts a research paper, extracts its testable investment hypotheses, maps them to verified WorldQuant BRAIN data fields and operators, generates controlled Alpha candidates, runs quota-aware simulations across configured regions and categories, and reports the strongest candidates that pass the configured submission and robustness checks.

The pipeline must treat BRAIN simulation results as the authority. The language model may propose, translate, explain, and prioritize candidates; deterministic code must validate, deduplicate, execute, evaluate, and rank them.

## Chat and provider workflow

The intended interactive workflow is:

1. Attach a paper in the ChatGPT app.
2. The chat workflow passes the attachment path to `run_paper.py`.
3. Choose `openai` or `mistral` as the extraction provider.
4. The provider returns the shared structured JSON contract.
5. The local pipeline validates mappings, generates candidates, and produces a dry-run plan.
6. Live BRAIN simulation remains a separate, explicitly approved step.

Provider credentials stay outside the repository:

```text
OPENAI_API_KEY=...
MISTRAL_API_KEY=...
```

Examples:

```text
python run_paper.py paper.pdf --provider openai --model gpt-6.1-sol --output research/run.json
python run_paper.py paper.pdf --provider mistral --model mistral-large-latest --output research/run.json
```

The core extraction contract is vendor-neutral. OpenAI uses the Responses API JSON-schema output path; Mistral uses Chat Completions JSON mode. Both are validated locally before any candidate is generated.

## Guiding principles

- Generate hypotheses from papers; do not blindly convert prose into unrestricted simulations.
- Never invent a BRAIN data field, operator, region, threshold, or simulation result.
- Separate hard eligibility gates from soft ranking scores.
- Preserve paper provenance, candidate lineage, settings, Alpha IDs, and metrics.
- Spend simulation quota in staged batches and skip exact duplicates.
- Use structured storage for experiments and retrieval for qualitative documents.
- Keep human approval before remote simulation until the pipeline is proven safe.
- Treat saved documentation as a snapshot and verify live platform behavior when needed.

## Target workflow

```text
Paper/PDF
  -> extraction and provenance
  -> economic mechanism and hypotheses
  -> BRAIN field/operator mapping
  -> candidate generation
  -> static validation and leakage checks
  -> duplicate-cache and budget checks
  -> staged regional/category simulations
  -> deterministic evaluation gates
  -> ranking and report generation
  -> human review and next research batch
```

## Initial configuration

Keep regions, categories, universes, delays, and thresholds in versioned configuration rather than scattering them through code.

Example categories:

- momentum
- reversal
- value
- quality
- volatility
- event/news
- alternative data
- fundamental

Example research dimensions:

- regions: USA, CHN, EUR, and only other regions supported by the account/platform
- universes: TOP3000, TOP1000, or configured equivalents
- delays: start with Delay 1 unless the research specifically requires another setting

## Phase 0 — Scope, schemas, and safety boundary

### Deliverables

- Define the paper, hypothesis, candidate, simulation, metric, and report schemas.
- Define the supported regions, categories, universes, and default simulation settings.
- Define the simulation budget per run and per paper.
- Define which actions require human approval.
- Add a dry-run mode that never submits simulations.

### Acceptance criteria

- A paper can be represented by a stable `paper_id`.
- Every generated candidate has a parent hypothesis, category, region, and complete settings.
- A dry run produces candidate payloads without contacting the simulation endpoint.
- The system refuses to submit when credentials, budget, or required configuration is missing.

## Phase 1 — Paper ingestion and extraction

### Deliverables

- Accept PDF, HTML, or plain-text input.
- Extract readable text while retaining page, section, table, and figure references when possible.
- Remove repeated headers, footers, cookie text, navigation, and embedded scripts from HTML sources.
- Produce structured extraction output:

```json
{
  "paper_id": "...",
  "title": "...",
  "source_path": "...",
  "hypotheses": [],
  "economic_mechanisms": [],
  "holding_horizon": "...",
  "required_inputs": [],
  "candidate_formulas": [],
  "limitations": [],
  "provenance": []
}
```

### Acceptance criteria

- Extraction preserves source locations for every hypothesis and formula.
- The output distinguishes a paper's claimed result from a proposed experiment.
- Missing or ambiguous inputs are explicitly marked rather than guessed.
- The original paper is never modified.

## Phase 2 — BRAIN knowledge and mapping layer

### Deliverables

- Build a verified registry of available data fields, descriptions, coverage, and supported regions.
- Build an operator registry with syntax, scope, parameter constraints, and edge cases.
- Map paper variables to candidate BRAIN fields with confidence and rationale.
- Record unmappable concepts and possible approximations separately.
- Add references to the relevant local documentation article for each mapping.

### Acceptance criteria

- Every candidate input is either verified, explicitly unmappable, or awaiting review.
- The mapper never emits an unknown field or operator as executable code.
- Approximation mappings are labeled as approximations and do not silently replace the paper variable.
- Region and field compatibility are checked before candidate generation.

## Phase 3 — Candidate generation engine

### Deliverables

- Generate candidates from constrained templates and operator grammar.
- Support Fast Expression candidates first.
- Add controlled transformations:
  - cross-sectional rank;
  - time-series rank or z-score;
  - alternative lookbacks;
  - sign-preserving transforms;
  - bounded combinations;
  - approved neutralization variants.
- Preserve candidate lineage and the original paper formula.
- Optionally generate Python Alpha candidates after the Fast Expression path is stable.

### Acceptance criteria

- Every candidate has a deterministic canonical representation.
- Candidate generation is reproducible from a seed and configuration.
- The generator respects operator arity, parameter ranges, and NaN/division rules.
- No candidate uses future information or an unverified field.
- The generator can produce a small preview batch without simulation.

## Phase 4 — Static validation and duplicate protection

### Deliverables

- Syntax and schema validation.
- Look-ahead and data-leakage checks.
- Warm-up/lookback checks.
- Region, universe, language, and operator compatibility checks.
- Canonical JSON serialization and SHA-256 payload hashing.
- Local simulation cache containing at least:

```text
alpha_hash
alpha_id
paper_id
candidate_id
date_created
payload
status
```

### Acceptance criteria

- Identical payloads are detected before submission.
- A duplicate returns the known Alpha ID instead of consuming a simulation.
- Invalid candidates are stored with a reason and never submitted.
- The same input/configuration produces the same hash.
- Validation errors are understandable without reading implementation code.

## Phase 5 — Quota-aware simulation scheduler

### Deliverables

- Integrate the existing ACE/API patterns in `ace_lib.py` and `helpful_functions.py`.
- Support authentication without storing secrets in the repository.
- Submit simulations only after validation, deduplication, budget checks, and approval rules.
- Follow `Location` and honor `Retry-After` while polling.
- Track `X-Ratelimit-Limit`, `X-Ratelimit-Remaining`, and `X-Ratelimit-Reset`.
- Support cancellation, retry with bounded backoff, and resumable jobs.
- Implement staged execution:
  - screening batch: roughly 10–50 candidates per hypothesis family;
  - confirmation batch: only shortlisted candidates;
  - regional/category expansion: only where the signal remains plausible.

### Acceptance criteria

- Dry-run, one-candidate, bounded-batch, and resume modes work.
- The scheduler stops before the configured quota floor.
- Network failures do not create duplicate submissions.
- Each result is linked to its exact submitted payload and Alpha ID.
- A simulation log can reconstruct what was submitted and why.

## Phase 6 — Result normalization and submission gates

### Deliverables

- Normalize Alpha details, PnL record sets, statistics, and test results into structured tables.
- Implement configurable hard gates for:
  - fitness;
  - Sharpe/IR;
  - turnover;
  - weight concentration;
  - sub-universe performance;
  - self-correlation;
  - drawdown and PnL stability;
  - train/test consistency;
  - realization horizon when relevant.
- Store failed tests and explanatory reasons.
- Keep thresholds configurable by delay, region, universe, and Alpha type.

### Acceptance criteria

- A candidate is never called “submission-ready” based only on Sharpe.
- Gate results are deterministic for the same stored metrics and configuration.
- Missing metrics produce `UNKNOWN` or `NOT_AVAILABLE`, not a pass.
- Snapshot thresholds are clearly labeled and can be updated without code changes.

## Phase 7 — Ranking by region and category

### Deliverables

- Group candidates by region, category, universe, delay, and paper.
- Apply hard gates before ranking.
- Produce both:
  - top-K candidates by group;
  - a Pareto-style view balancing fitness, Sharpe, turnover, drawdown, and diversification.
- Include the paper thesis, expression, settings, Alpha ID, provenance, metrics, failed checks, and confidence.
- Mark whether a candidate is exploratory, research-quality, or submission candidate.

### Acceptance criteria

- A weak but high-Sharpe candidate cannot outrank a robust passing candidate solely because of Sharpe.
- Rankings are reproducible and include the ranking configuration.
- Empty groups are reported explicitly.
- The report distinguishes “best observed” from “passed submission gates.”

## Phase 8 — Reporting and analyst feedback loop

### Deliverables

- Generate HTML and Markdown reports.
- Generate machine-readable JSON/Parquet outputs.
- Show:
  - extraction summary;
  - mappings and unmappable concepts;
  - candidate counts and rejection reasons;
  - quota usage;
  - top performers per region/category;
  - cross-region consistency;
  - next recommended experiments.
- Add a feedback mechanism for the user to approve, reject, or annotate candidates.

### Acceptance criteria

- A report can be regenerated from stored artifacts without rerunning simulations.
- Every top performer links back to the paper section and candidate lineage.
- A reviewer can understand why a candidate passed or failed.
- Results can be exported for later correlation and portfolio-level analysis.

## Phase 9 — Retrieval and scale-up

Implement this only after the deterministic pipeline works.

### Deliverables

- Clean and chunk the local BRAIN documentation.
- Index research papers, operator notes, field descriptions, and experiment notes.
- Use hybrid retrieval: keyword filtering plus semantic retrieval.
- Keep numerical experiment history in SQLite/Parquet; do not rely on vector search for exact metrics.
- Add retrieval citations to generated hypotheses and reports.

### Acceptance criteria

- Retrieved context includes source filenames and sections.
- Raw HTML noise is excluded.
- Retrieval cannot fabricate a field or metric; executable mappings still require registry validation.
- Adding documents does not change previous experiment results unless configuration changes.

## Phase 10 — Controlled automation

Only after the previous phases are reliable:

- Add scheduled paper ingestion.
- Add automatic screening batches with strict daily and per-paper budgets.
- Require approval before confirmation or submission-oriented simulations.
- Add alerts for quota exhaustion, authentication failures, or unusually strong/unstable results.
- Add regression tests using archived papers and stored simulation outputs.

## Proposed first milestone

The first useful version should cover Phases 0–6 for one paper, one region, one category, and Fast Expression candidates only.

It should be able to:

1. ingest one paper;
2. extract and cite hypotheses;
3. map them to verified fields/operators;
4. generate a small candidate batch;
5. validate and deduplicate candidates;
6. run approved simulations safely;
7. evaluate hard gates; and
8. produce a ranked Markdown report.

After that works end-to-end, expand to multiple regions and categories. Do not start with all regions, all categories, Python Alphas, and full RAG simultaneously.

## Recommended implementation order

1. Schemas and configuration.
2. Experiment ledger and duplicate cache.
3. Candidate validator.
4. One-paper extraction output.
5. One-region dry-run generator.
6. Safe single-simulation runner.
7. Result normalization and gates.
8. Ranked report.
9. Multi-region/category scheduling.
10. Python Alpha support.
11. Retrieval and automated feedback loop.

## Current implementation status

Implemented project-side:

- paper ingestion and structured extraction contract;
- OpenAI and Mistral provider adapters;
- BRAIN registry and mapping;
- constrained candidate generation;
- static validation and look-ahead checks;
- duplicate caching and quota-aware planning;
- dry-run orchestration;
- ACE execution bridge with live guard;
- result normalization, evaluation gates, regional/category ranking;
- attachment jobs, chat bridge, retrieval index, batch worker, and regression tests.
- local Streamlit UI and idempotent runtime setup script.
- local retrieval over saved BRAIN guidance, papers, and cached Alpha outcomes; only training-split metrics enter optimization context.
- bidirectional Python Alpha screening for price momentum and reversal, with controlled horizon, skip-recent-month, and volatility-scaled variants.
- result hydration from cached Alpha IDs, training-only metric selection, BRAIN check retrieval, quota-header monitoring, and early stop after a candidate clears the configured gates.
- a research-wide duplicate cache and a per-paper ceiling of 50 simulation attempts; follow-up decay/truncation variants are generated only when training Sharpe shows a positive signal.

Remaining external step:

- provide credentials and explicitly run the guarded live commands against the user's BRAIN account;
- connect the ChatGPT app's upload event to the chat bridge if a fully automatic UI handoff is required.

## Definition of success

The pipeline is successful when a new paper can be processed into a reproducible report that shows, for every configured region and category:

- which hypotheses were extracted;
- which mappings were verified or rejected;
- how many candidates were generated and simulated;
- how much quota was used;
- which candidates passed every configured gate;
- the top performers and their complete settings;
- why other candidates failed; and
- which next experiments are justified by the evidence.

Passing requirements is an empirical outcome, not something the language model can guarantee in advance.

The bounded search stops when an Alpha passes, quota reaches the safety floor, no training signal justifies more variants, or the per-paper cap is reached. The holdout remains reserved for final confirmation and never steers candidate generation.
