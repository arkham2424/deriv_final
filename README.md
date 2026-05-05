# Email Thread Intelligence Pipeline

A replayable, staged pipeline that ingests a messy multi-threaded email chain,
reconstructs the conversation structure, and extracts facts, decisions, action
items, conflicts, and follow-up communications — using separate LLM calls for
each extraction stage.

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Configure your API key
cp .env.example .env
# Edit .env and set OPENROUTER_API_KEY=<your key>

# 3. Run the pipeline
python pipeline.py

# 4. Validate the output
python validate.py
```

---

## Pipeline Stages

The pipeline enforces a strict state machine. Stages cannot be skipped.

```
INIT
 → THREAD_LOADED                   (reads thread.txt from disk)
 → EMAILS_PARSED                   (deterministic regex parser — no LLM)
 → CONVERSATION_GRAPH_BUILT        (reply graph + participants)
 → SUBTHREADS_IDENTIFIED           (keyword-based thread grouping)
 → FACTS_AND_DECISIONS_EXTRACTED   (LLM Stage 1)
 → ACTION_ITEMS_EXTRACTED          (LLM Stage 2 — separate call)
 → CONFLICTS_IDENTIFIED            (LLM Stage 3 — separate call)
 → SUMMARY_GENERATED               (LLM Stage 4)
 → FOLLOW_UPS_DRAFTED              (LLM Stage 5 — only after stages 1-3)
 → OPTIONAL_ANALYSES_GENERATED     (LLM Stages 6-9, skippable)
 → VALIDATION_COMPLETE             (self-check)
 → RESULTS_FINALISED
```

---

## Options

```
python pipeline.py [--thread thread.txt] [--output-dir .] [--skip-optional]
```

| Flag | Default | Description |
|---|---|---|
| `--thread` | `thread.txt` | Path to the email thread file |
| `--output-dir` | `.` | Directory to write all output artifacts |
| `--skip-optional` | off | Skip decision log, health score, stakeholders, simulation |

The evaluator can supply a different thread with `--thread other_thread.txt`.

---

## Output Artifacts

| File | Description |
|---|---|
| `thread.txt` | Input email thread (source fixture) |
| `parsed_thread.json` | Deterministically parsed emails + conversation graph |
| `facts_decisions.json` | Decisions, open questions, blockers, risks (LLM Stage 1) |
| `action_items.json` | Action items with status taxonomy (LLM Stage 2) |
| `extraction_report.json` | Combined Stage 1 + 2 view (separate LLM calls) |
| `conflicts.json` | Conflicts, tensions, unresolved dependencies (LLM Stage 3) |
| `executive_summary.md` | ~200-word grounded executive summary |
| `follow_up_drafts.md` | Three follow-up communications (Priya, Sarah, James) |
| `decision_log.json` | Formal decision log (optional) |
| `thread_health_score.json` | Thread health scores 1–5 (optional) |
| `missing_stakeholders.md` | Roles absent from the thread (optional) |
| `thread_simulation.md` | Simulated next 3 emails (optional) |
| `llm_calls.jsonl` | Log of every LLM call with timestamps and prompt hashes |
| `pipeline_manifest.json` | Run metadata and list of completed stages |

---

## Environment Variables

| Variable | Required | Description |
|---|---|---|
| `OPENROUTER_API_KEY` | Yes | Your OpenRouter API key |
| `LLM_MODEL` | No | Model slug (default: `openai/gpt-4o`) |

---

## Technical Constraints

- Thread parsing is **deterministic** — pure regex, zero LLM involvement.
- Facts, actions, and conflicts are extracted in **three separate LLM calls**.
- Every extracted item **cites valid `email_id` values** from the parsed thread.
- Follow-up drafts are only generated **after stages 1–3 complete**.
- `parse_timestamp` in `parsed_thread.json` is recorded before any LLM call.
- `llm_calls.jsonl` logs `stage`, `timestamp`, `provider`, `model`, `prompt_hash`,
  `input_artifacts`, and `output_artifact` for every call.
