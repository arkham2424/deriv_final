#!/usr/bin/env python3
"""
pipeline.py — Email Thread Intelligence Pipeline.

Enforces a strict stage state machine. Thread parsing is deterministic and
happens before any LLM call. Stages 1-3 use separate LLM calls. Follow-up
drafts are only generated after all extraction stages complete.

Usage:
    python pipeline.py [--thread thread.txt] [--output-dir .] [--skip-optional]
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path

import email_parser
import llm_client


# ---------------------------------------------------------------------------
# Stage state machine
# ---------------------------------------------------------------------------

class PipelineStage(Enum):
    INIT                         = 0
    THREAD_LOADED                = 1
    EMAILS_PARSED                = 2
    CONVERSATION_GRAPH_BUILT     = 3
    SUBTHREADS_IDENTIFIED        = 4
    FACTS_AND_DECISIONS_EXTRACTED = 5
    ACTION_ITEMS_EXTRACTED       = 6
    CONFLICTS_IDENTIFIED         = 7
    SUMMARY_GENERATED            = 8
    FOLLOW_UPS_DRAFTED           = 9
    OPTIONAL_ANALYSES_GENERATED  = 10
    VALIDATION_COMPLETE          = 11
    RESULTS_FINALISED            = 12


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

class Pipeline:
    def __init__(self, thread_path: str, output_dir: str = ".", skip_optional: bool = False):
        self.thread_path = Path(thread_path)
        self.output_dir = Path(output_dir)
        self.skip_optional = skip_optional
        self.stage = PipelineStage.INIT
        self.parse_timestamp: str | None = None

        # Point llm_client at the correct output directory for log writes
        llm_client.OUTPUT_DIR = str(self.output_dir)

        # Ensure output directory exists
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Clear any previous llm_calls.jsonl so timestamps are fresh
        log_path = self.output_dir / llm_client.LOG_PATH
        if log_path.exists():
            log_path.unlink()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _out(self, filename: str) -> Path:
        return self.output_dir / filename

    def _write_json(self, filename: str, data: dict) -> Path:
        path = self._out(filename)
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        return path

    def _write_text(self, filename: str, text: str) -> Path:
        path = self._out(filename)
        path.write_text(text, encoding="utf-8")
        return path

    def _advance(self, target: PipelineStage) -> None:
        expected = self.stage.value + 1
        if target.value != expected:
            raise RuntimeError(
                f"Stage violation: cannot advance to {target.name} "
                f"(value={target.value}) from {self.stage.name} "
                f"(value={self.stage.value}). Expected next: {expected}"
            )
        self.stage = target
        print(f"  [{target.value:02d}] {target.name}", flush=True)

    # ------------------------------------------------------------------
    # Main run
    # ------------------------------------------------------------------

    def run(self) -> None:
        print("=" * 64)
        print("  EMAIL THREAD INTELLIGENCE PIPELINE")
        print("=" * 64)

        # ── 0 → 1: Load thread ────────────────────────────────────────
        print("\nLoading thread file …")
        if not self.thread_path.exists():
            print(f"ERROR: Thread file not found: {self.thread_path}", file=sys.stderr)
            sys.exit(1)
        raw_text = self.thread_path.read_text(encoding="utf-8")
        self._advance(PipelineStage.THREAD_LOADED)

        # ── 1 → 2: Deterministic parsing (NO LLM) ─────────────────────
        print("\nParsing emails (deterministic, no LLM) …")
        self.parse_timestamp = datetime.now(timezone.utc).isoformat()
        emails = email_parser.parse_emails(raw_text)
        print(f"  → {len(emails)} emails parsed")
        self._advance(PipelineStage.EMAILS_PARSED)

        # ── 2 → 3: Build conversation graph ───────────────────────────
        print("\nBuilding conversation graph …")
        graph = email_parser.build_conversation_graph(emails)
        self._advance(PipelineStage.CONVERSATION_GRAPH_BUILT)

        # ── 3 → 4: Identify sub-threads ───────────────────────────────
        print("\nIdentifying sub-threads …")
        subthreads = email_parser.identify_subthreads(emails, graph)
        graph["subthreads"] = subthreads
        print(f"  → {len(subthreads)} sub-threads identified")
        self._advance(PipelineStage.SUBTHREADS_IDENTIFIED)

        # Save parsed_thread.json (before any LLM call)
        parsed_thread = {
            "parse_timestamp": self.parse_timestamp,
            "email_count": len(emails),
            "emails": emails,
            "graph": graph,
        }
        self._write_json("parsed_thread.json", parsed_thread)
        print("  → parsed_thread.json saved")

        # ── 4 → 5: Facts & Decisions — LLM Stage 1 ────────────────────
        print("\nExtracting facts & decisions (LLM Stage 1) …")
        facts_prompt = _build_facts_prompt(emails)
        facts = llm_client.call(
            stage="FACTS_AND_DECISIONS_EXTRACTED",
            prompt=facts_prompt,
            input_artifacts=["parsed_thread.json"],
            output_artifact="facts_decisions.json",
            expect_json=True,
        )
        self._write_json("facts_decisions.json", facts)
        print("  → facts_decisions.json saved")
        self._advance(PipelineStage.FACTS_AND_DECISIONS_EXTRACTED)

        # ── 5 → 6: Action Items — LLM Stage 2 ────────────────────────
        print("\nExtracting action items (LLM Stage 2) …")
        actions_prompt = _build_actions_prompt(emails, facts)
        actions = llm_client.call(
            stage="ACTION_ITEMS_EXTRACTED",
            prompt=actions_prompt,
            input_artifacts=["parsed_thread.json", "facts_decisions.json"],
            output_artifact="action_items.json",
            expect_json=True,
        )
        self._write_json("action_items.json", actions)

        # extraction_report.json combines Stage 1 + 2 (separate LLM calls)
        extraction_report = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "note": (
                "Stage 1 (facts/decisions) and Stage 2 (action items) were "
                "separate LLM calls. See llm_calls.jsonl for individual records."
            ),
            "facts_decisions": facts,
            "action_items": actions,
        }
        self._write_json("extraction_report.json", extraction_report)
        print("  → action_items.json + extraction_report.json saved")
        self._advance(PipelineStage.ACTION_ITEMS_EXTRACTED)

        # ── 6 → 7: Conflicts — LLM Stage 3 ───────────────────────────
        print("\nIdentifying conflicts (LLM Stage 3) …")
        conflicts_prompt = _build_conflicts_prompt(emails, facts, actions)
        conflicts = llm_client.call(
            stage="CONFLICTS_IDENTIFIED",
            prompt=conflicts_prompt,
            input_artifacts=["parsed_thread.json", "facts_decisions.json", "action_items.json"],
            output_artifact="conflicts.json",
            expect_json=True,
        )
        self._write_json("conflicts.json", conflicts)
        print("  → conflicts.json saved")
        self._advance(PipelineStage.CONFLICTS_IDENTIFIED)

        # ── 7 → 8: Executive Summary ───────────────────────────────────
        print("\nGenerating executive summary …")
        summary_prompt = _build_summary_prompt(facts, actions, conflicts)
        summary_text = llm_client.call(
            stage="SUMMARY_GENERATED",
            prompt=summary_prompt,
            input_artifacts=["facts_decisions.json", "action_items.json", "conflicts.json"],
            output_artifact="executive_summary.md",
            expect_json=False,
        )
        self._write_text("executive_summary.md", summary_text)
        print("  → executive_summary.md saved")
        self._advance(PipelineStage.SUMMARY_GENERATED)

        # ── 8 → 9: Follow-Up Drafts ────────────────────────────────────
        # This stage must not run until stages 5, 6, 7 are all complete.
        print("\nDrafting follow-up communications …")
        followup_prompt = _build_followup_prompt(emails, facts, actions, conflicts)
        followup_text = llm_client.call(
            stage="FOLLOW_UPS_DRAFTED",
            prompt=followup_prompt,
            input_artifacts=[
                "parsed_thread.json",
                "facts_decisions.json",
                "action_items.json",
                "conflicts.json",
            ],
            output_artifact="follow_up_drafts.md",
            expect_json=False,
        )
        self._write_text("follow_up_drafts.md", followup_text)
        print("  → follow_up_drafts.md saved")
        self._advance(PipelineStage.FOLLOW_UPS_DRAFTED)

        # ── 9 → 10: Optional analyses ──────────────────────────────────
        print("\nOptional analyses …")
        if not self.skip_optional:
            self._run_optional(emails, facts, actions, conflicts)
        else:
            print("  → Skipped (--skip-optional flag set)")
        self._advance(PipelineStage.OPTIONAL_ANALYSES_GENERATED)

        # ── 10 → 11: Validation ────────────────────────────────────────
        print("\nRunning pipeline self-validation …")
        self._validate_artifacts()
        self._advance(PipelineStage.VALIDATION_COMPLETE)

        # ── 11 → 12: Finalise ──────────────────────────────────────────
        print("\nFinalising …")
        manifest = {
            "pipeline_completed_at": datetime.now(timezone.utc).isoformat(),
            "parse_timestamp": self.parse_timestamp,
            "thread_file": str(self.thread_path),
            "email_count": len(emails),
            "subthread_count": len(subthreads),
            "stages_completed": [s.name for s in PipelineStage if s.value <= self.stage.value + 1],
            "optional_skipped": self.skip_optional,
        }
        self._write_json("pipeline_manifest.json", manifest)
        self._advance(PipelineStage.RESULTS_FINALISED)

        print("\n" + "=" * 64)
        print("  PIPELINE COMPLETE")
        print(f"  Artifacts in: {self.output_dir.resolve()}")
        print("=" * 64)

    # ------------------------------------------------------------------
    # Optional stages
    # ------------------------------------------------------------------

    def _run_optional(
        self,
        emails: list[dict],
        facts: dict,
        actions: dict,
        conflicts: dict,
    ) -> None:
        # Decision log
        print("  Generating decision_log.json …")
        dl = llm_client.call(
            stage="OPTIONAL_ANALYSES_GENERATED:decision_log",
            prompt=_build_decision_log_prompt(emails, facts),
            input_artifacts=["facts_decisions.json"],
            output_artifact="decision_log.json",
            expect_json=True,
        )
        self._write_json("decision_log.json", dl)

        # Thread health score
        print("  Generating thread_health_score.json …")
        ths = llm_client.call(
            stage="OPTIONAL_ANALYSES_GENERATED:thread_health",
            prompt=_build_health_score_prompt(emails, facts, actions, conflicts),
            input_artifacts=[
                "parsed_thread.json", "facts_decisions.json",
                "action_items.json", "conflicts.json",
            ],
            output_artifact="thread_health_score.json",
            expect_json=True,
        )
        self._write_json("thread_health_score.json", ths)

        # Missing stakeholders
        print("  Generating missing_stakeholders.md …")
        ms = llm_client.call(
            stage="OPTIONAL_ANALYSES_GENERATED:missing_stakeholders",
            prompt=_build_missing_stakeholders_prompt(emails, facts, conflicts),
            input_artifacts=["parsed_thread.json", "facts_decisions.json", "conflicts.json"],
            output_artifact="missing_stakeholders.md",
            expect_json=False,
        )
        self._write_text("missing_stakeholders.md", ms)

        # Thread simulation
        print("  Generating thread_simulation.md …")
        ts = llm_client.call(
            stage="OPTIONAL_ANALYSES_GENERATED:thread_simulation",
            prompt=_build_thread_simulation_prompt(emails, facts, actions, conflicts),
            input_artifacts=[
                "parsed_thread.json", "facts_decisions.json", "action_items.json",
            ],
            output_artifact="thread_simulation.md",
            expect_json=False,
        )
        self._write_text("thread_simulation.md", ts)
        print("  → decision_log.json, thread_health_score.json, missing_stakeholders.md, thread_simulation.md saved")

    # ------------------------------------------------------------------
    # Self-validation
    # ------------------------------------------------------------------

    def _validate_artifacts(self) -> None:
        required = [
            "parsed_thread.json", "facts_decisions.json", "action_items.json",
            "extraction_report.json", "conflicts.json", "executive_summary.md",
            "follow_up_drafts.md", "llm_calls.jsonl",
        ]
        missing = [f for f in required if not self._out(f).exists()]
        if missing:
            raise RuntimeError(
                f"Pipeline self-validation failed. Missing artifacts: {missing}"
            )
        print(f"  → All {len(required)} required artifacts present")


# ---------------------------------------------------------------------------
# Prompt builders
# ---------------------------------------------------------------------------

def _format_emails(emails: list[dict]) -> str:
    """Format the parsed email list as readable text for LLM prompts."""
    lines = []
    for e in emails:
        lines.append("-" * 60)
        lines.append(f"EMAIL_ID : {e['email_id']}")
        lines.append(f"From     : {e['from']}")
        lines.append(f"To       : {', '.join(e['to'])}")
        if e.get("cc"):
            lines.append(f"CC       : {', '.join(e['cc'])}")
        lines.append(f"Date     : {e['date']}")
        lines.append(f"Subject  : {e['subject']}")
        if e.get("reply_to_inferred"):
            lines.append(f"[Replies to: {e['reply_to_inferred']}]")
        lines.append("")
        lines.append(e["body"])
        lines.append("")
    lines.append("-" * 60)
    return "\n".join(lines)


def _email_ids(emails: list[dict]) -> list[str]:
    return [e["email_id"] for e in emails]


# ── Stage 1: Facts & Decisions ────────────────────────────────────────────

def _build_facts_prompt(emails: list[dict]) -> str:
    thread_text = _format_emails(emails)
    ids = _email_ids(emails)
    return f"""You are a precise analyst extracting structured data from an email thread.

VALID EMAIL IDs (you MUST only cite these): {ids}

RULES:
- Every extracted item MUST include email_id_sources citing at least one valid ID above.
- Do not invent information absent from the thread.
- Use exact enum values specified below for confidence and severity.
- "confirmed" confidence = explicitly stated; "implied" = strongly suggested;
  "assumed" = inferred with uncertainty.

EMAIL THREAD:
{thread_text}

Extract and return a single JSON object with this exact structure (no other text):

{{
  "decisions": [
    {{
      "decision_id": "D1",
      "decision_text": "clear description of the decision",
      "made_by": "name or email of decision-maker",
      "date": "date string from the email",
      "confidence": "confirmed | implied | assumed",
      "email_id_sources": ["EMAIL_N"]
    }}
  ],
  "open_questions": [
    {{
      "question_id": "Q1",
      "question_text": "the unresolved question",
      "raised_by": "person who raised it",
      "blocking_what": "what this question is blocking, or null",
      "email_id_sources": ["EMAIL_N"]
    }}
  ],
  "blockers": [
    {{
      "blocker_id": "B1",
      "blocker_text": "description of the blocker",
      "blocking_who": "who or what is being blocked",
      "blocking_what": "the specific work or decision being blocked",
      "email_id_sources": ["EMAIL_N"]
    }}
  ],
  "risks": [
    {{
      "risk_id": "R1",
      "risk_text": "description of the risk",
      "raised_by": "person who flagged it",
      "severity": "critical | high | medium | low",
      "email_id_sources": ["EMAIL_N"]
    }}
  ]
}}"""


# ── Stage 2: Action Items ─────────────────────────────────────────────────

def _build_actions_prompt(emails: list[dict], facts: dict) -> str:
    thread_text = _format_emails(emails)
    ids = _email_ids(emails)
    facts_json = json.dumps(facts, indent=2, ensure_ascii=False)
    return f"""You are a precise analyst extracting action items from an email thread.

ACTION STATUS TAXONOMY — use ONLY these exact values:
  confirmed  : the assigned person explicitly acknowledged or accepted the task
  requested  : someone asked another person to do something; no acknowledgement recorded
  implied    : the action is logically required or strongly suggested but not directly assigned
  completed  : evidence in the thread shows the action was completed
  pending    : the action has not been completed or acknowledged by the final email

VALID EMAIL IDs: {ids}

MANDATORY REQUIREMENT:
  James Miller's suggestion to write a rate-limiting policy document MUST appear
  as an action item. Use status "implied" or "pending" because it was mentioned as
  future work (next sprint planning) without explicit assignment or acknowledgement.

RULES:
- Every action item MUST cite at least one valid email_id in email_id_sources.
- For completed actions, set completion_email_id to the email where completion is confirmed.
- For all other statuses, set completion_email_id to null.
- deadline_if_stated: use the exact text from the email, or null.

EMAIL THREAD:
{thread_text}

PREVIOUSLY EXTRACTED FACTS AND DECISIONS (context only — do not duplicate):
{facts_json}

Return a single JSON object (no other text):

{{
  "action_items": [
    {{
      "action_id": "A1",
      "owner": "name or email of responsible party",
      "action": "clear description of what must be done",
      "deadline_if_stated": "deadline text from email, or null",
      "status": "confirmed | requested | implied | completed | pending",
      "email_id_sources": ["EMAIL_N"],
      "completion_email_id": "EMAIL_N or null"
    }}
  ]
}}"""


# ── Stage 3: Conflicts ────────────────────────────────────────────────────

def _build_conflicts_prompt(emails: list[dict], facts: dict, actions: dict) -> str:
    thread_text = _format_emails(emails)
    ids = _email_ids(emails)
    context_json = json.dumps(
        {"facts_decisions": facts, "action_items": actions},
        indent=2,
        ensure_ascii=False,
    )
    return f"""You are a precise analyst identifying conflicts, tensions, and unresolved issues
in an email thread.

CONFLICT TYPE TAXONOMY — use ONLY these exact values:
  interpersonal_tension   : friction or frustration between individuals
  unresolved_dependency   : a dependency that remains unresolved and is blocking progress
  decision_reversal       : a decision that was changed, contradicted, or undermined
  unaddressed_risk        : a risk that was raised but never addressed or mitigated
  blocked_action          : an action that cannot proceed because of an unresolved blocker

SEVERITY: critical | high | medium | low

VALID EMAIL IDs: {ids}

RULES:
- Every conflict MUST cite at least one valid email_id in email_id_sources.
- why_it_matters must explain business or project impact in concrete terms.

EMAIL THREAD:
{thread_text}

PREVIOUSLY EXTRACTED DATA (for context):
{context_json}

Return a single JSON object (no other text):

{{
  "conflicts": [
    {{
      "conflict_id": "C1",
      "type": "interpersonal_tension | unresolved_dependency | decision_reversal | unaddressed_risk | blocked_action",
      "description": "clear description of the conflict or tension",
      "severity": "critical | high | medium | low",
      "email_id_sources": ["EMAIL_N"],
      "why_it_matters": "concrete explanation of business or project impact"
    }}
  ]
}}"""


# ── Stage 4: Executive Summary ────────────────────────────────────────────

def _build_summary_prompt(facts: dict, actions: dict, conflicts: dict) -> str:
    context = json.dumps(
        {
            "decisions": facts.get("decisions", []),
            "open_questions": facts.get("open_questions", []),
            "blockers": facts.get("blockers", []),
            "risks": facts.get("risks", []),
            "action_items": actions.get("action_items", []),
            "conflicts": conflicts.get("conflicts", []),
        },
        indent=2,
        ensure_ascii=False,
    )
    return f"""You are writing an executive summary of an email thread analysis.

RULES:
- Write approximately 200 words of plain prose (no bullet points, no headers).
- Use ONLY information present in the extracted data below.
- Do not invent context not present in the data.
- Include all five of these elements:
    1. Current situation — what problem the thread addresses
    2. Key blockers — what is preventing resolution
    3. Immediate next actions — what must happen in the next 1-2 days
    4. Unresolved risks — what could still go wrong
    5. Responsible parties — who owns each key next step

EXTRACTED THREAD DATA:
{context}

Write the executive summary now (plain prose, ~200 words):"""


# ── Stage 5: Follow-Up Drafts ─────────────────────────────────────────────

def _build_followup_prompt(
    emails: list[dict],
    facts: dict,
    actions: dict,
    conflicts: dict,
) -> str:
    context = json.dumps(
        {
            "decisions": facts.get("decisions", []),
            "risks": facts.get("risks", []),
            "open_questions": facts.get("open_questions", []),
            "action_items": actions.get("action_items", []),
            "conflicts": conflicts.get("conflicts", []),
        },
        indent=2,
        ensure_ascii=False,
    )
    thread_text = _format_emails(emails)
    return f"""You are drafting three follow-up communications grounded entirely in the
extracted email thread analysis below. Do not invent context.

EXTRACTED THREAD DATA:
{context}

ORIGINAL THREAD (for reference):
{thread_text}

─────────────────────────────────────────────────────────────────────────────
CRITICAL REQUIREMENTS FOR EACH DRAFT:

Draft 1 — Priya's message to Client A's technical contact:
  • MUST explicitly acknowledge that Client A's current API throughput is being
    affected by the platform-wide rate limiting situation.
  • MUST account for the SLA complication: Client A's MSA Section 4.2 may
    guarantee them 5,000 req/min. Priya's message must NOT ask Client A to
    migrate to webhooks without first resolving whether that would satisfy or
    breach their contractual guarantee.
  • Tone: professional, honest, not alarming. Do not reference "SLA breach"
    or "legal review" directly in the client-facing text.
  • End with a [Sources: ...] line citing the email IDs and decision/risk IDs
    this draft relies on.

Draft 2 — Sarah's end-of-Tuesday update to the full team:
  • Cover: what was accomplished, what is pending, who owns each next step.
  • Must be grounded in the extracted decisions and action items.
  • End with a [Sources: ...] line citing relevant email IDs and decision IDs.

Draft 3 — James's rate-limiting policy document — scope section:
  • Write a section heading and exactly 3 bullet points defining the scope.
  • Must reflect the actual challenges, approaches, and constraints discussed
    in the thread (global queue, per-client quotas, Redis dependency, etc.).
  • End with a [Sources: ...] line citing relevant email IDs.

─────────────────────────────────────────────────────────────────────────────

Produce all three drafts in Markdown. Use clear `## Draft N — Title` headers.
"""


# ── Optional: Decision Log ────────────────────────────────────────────────

def _build_decision_log_prompt(emails: list[dict], facts: dict) -> str:
    ids = _email_ids(emails)
    facts_json = json.dumps(facts, indent=2, ensure_ascii=False)
    return f"""You are building a formal decision log from extracted email thread data.

VALID EMAIL IDs: {ids}

Include all confirmed AND implied decisions. For each decision record the basis
(what evidence or reasoning led to it) and any open question that remains.

SOURCE DATA:
{facts_json}

Return a single JSON object (no other text):

{{
  "decision_log": [
    {{
      "decision_id": "D1",
      "date": "date string",
      "decision_text": "clear statement of the decision",
      "made_by": "person or role",
      "basis": "evidence or reasoning that led to this decision",
      "open_question_if_any": "any outstanding question, or null",
      "email_id_sources": ["EMAIL_N"]
    }}
  ]
}}"""


# ── Optional: Thread Health Score ─────────────────────────────────────────

def _build_health_score_prompt(
    emails: list[dict],
    facts: dict,
    actions: dict,
    conflicts: dict,
) -> str:
    ids = _email_ids(emails)
    context = json.dumps(
        {"facts": facts, "actions": actions, "conflicts": conflicts},
        indent=2,
        ensure_ascii=False,
    )
    return f"""You are scoring an email thread on four communication health dimensions.

VALID EMAIL IDs: {ids}

Score each dimension 1 (very poor) to 5 (excellent). Each score MUST reference
a specific email ID as supporting evidence.

THREAD DATA:
{context}

Return a single JSON object (no other text):

{{
  "thread_health_score": {{
    "clarity_of_ownership": {{
      "score": 1,
      "rationale": "explanation",
      "evidence_email_id": "EMAIL_N"
    }},
    "decision_velocity": {{
      "score": 1,
      "rationale": "explanation",
      "evidence_email_id": "EMAIL_N"
    }},
    "risk_acknowledgement": {{
      "score": 1,
      "rationale": "explanation",
      "evidence_email_id": "EMAIL_N"
    }},
    "communication_quality": {{
      "score": 1,
      "rationale": "explanation",
      "evidence_email_id": "EMAIL_N"
    }},
    "overall": {{
      "score": 1,
      "summary": "one sentence overall assessment"
    }}
  }}
}}"""


# ── Optional: Missing Stakeholders ────────────────────────────────────────

def _build_missing_stakeholders_prompt(
    emails: list[dict], facts: dict, conflicts: dict
) -> str:
    ids = _email_ids(emails)
    context = json.dumps(
        {"facts": facts, "conflicts": conflicts},
        indent=2,
        ensure_ascii=False,
    )
    return f"""You are identifying roles that should have been included in an email thread
but were absent, based on the topics discussed.

VALID EMAIL IDs: {ids}
Possible stakeholder domains to consider: Legal, Infra, Client Success,
Account Management, Product Owner, Commercial/Contracts Owner, Security.

THREAD DATA:
{context}

For each missing stakeholder, write a short briefing (3-5 sentences) explaining
what is relevant to their domain and why they should be looped in.

Format the output as Markdown with one `## [Role]` section per stakeholder.
Include a `**Why they were needed:** ...` line and a `**Relevant context:** ...`
paragraph per section. Do not invent information not present in the thread data.
"""


# ── Optional: Thread Simulation ───────────────────────────────────────────

def _build_thread_simulation_prompt(
    emails: list[dict],
    facts: dict,
    actions: dict,
    conflicts: dict,
) -> str:
    thread_text = _format_emails(emails)
    context = json.dumps(
        {"facts": facts, "actions": actions, "conflicts": conflicts},
        indent=2,
        ensure_ascii=False,
    )
    return f"""You are simulating the most likely next 3 emails in an ongoing email thread.
Base each simulation on the established communication patterns, unresolved items,
and personalities visible in the thread. Do not invent major new facts.

ORIGINAL THREAD:
{thread_text}

EXTRACTED CONTEXT:
{context}

For each simulated email, produce a Markdown section with:
  ## Simulated Email N — [Sender name]
  **From:** ...
  **To:** ...
  **Subject:** ...
  **Likely content:** (3-5 sentences)
  **New information introduced:** (1-2 sentences)
  **Consistency with sender's style:** (1 sentence explaining why this is plausible)

Simulate 3 emails. Stay grounded in the thread state.
"""


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Email Thread Intelligence Pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--thread",
        default="thread.txt",
        help="Path to the email thread file",
    )
    parser.add_argument(
        "--output-dir",
        default=".",
        help="Directory to write output artifacts",
    )
    parser.add_argument(
        "--skip-optional",
        action="store_true",
        help="Skip optional analyses (decision log, health score, etc.)",
    )
    args = parser.parse_args()

    # Load .env if present
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    pipeline = Pipeline(
        thread_path=args.thread,
        output_dir=args.output_dir,
        skip_optional=args.skip_optional,
    )
    pipeline.run()


if __name__ == "__main__":
    main()
