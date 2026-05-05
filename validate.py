#!/usr/bin/env python3
"""
validate.py — Post-pipeline validation for the Email Thread Intelligence Pipeline.

Checks that:
  1.  All required artifacts exist.
  2.  All JSON artifacts are valid JSON.
  3.  Every email in parsed_thread.json has required fields.
  4.  The conversation graph is present with nodes, edges, and sub-threads.
  5.  At least two sub-threads are identified.
  6.  Thread parsing happened before the first LLM call (timestamp check).
  7.  All email_id_sources values cite valid email IDs.
  8.  Action item statuses use only the allowed taxonomy.
  9.  Facts, actions, and conflicts were extracted in separate LLM calls.
  10. follow_up_drafts.md addresses the SLA complication.
  11. executive_summary.md is non-trivial (≥ 100 words).
  12. llm_calls.jsonl has records for all required stages.

Usage:
    python validate.py [--output-dir .]
    Exit code 0 = all checks pass. Exit code 1 = one or more failures.
"""

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

REQUIRED_ARTIFACTS = [
    "thread.txt",
    "parsed_thread.json",
    "facts_decisions.json",
    "action_items.json",
    "extraction_report.json",
    "conflicts.json",
    "executive_summary.md",
    "follow_up_drafts.md",
    "llm_calls.jsonl",
]

EMAIL_REQUIRED_FIELDS = {"email_id", "from", "to", "date", "subject", "body"}

ALLOWED_ACTION_STATUSES = {
    "confirmed", "requested", "implied", "completed", "pending"
}

ALLOWED_CONFLICT_TYPES = {
    "interpersonal_tension",
    "unresolved_dependency",
    "decision_reversal",
    "unaddressed_risk",
    "blocked_action",
}

ALLOWED_RISK_SEVERITIES = {"critical", "high", "medium", "low"}
ALLOWED_CONFIDENCE_LEVELS = {"confirmed", "implied", "assumed"}

REQUIRED_LLM_STAGES = {
    "FACTS_AND_DECISIONS_EXTRACTED",
    "ACTION_ITEMS_EXTRACTED",
    "CONFLICTS_IDENTIFIED",
    "FOLLOW_UPS_DRAFTED",
}

# Keywords that Priya's draft must contain to confirm SLA is addressed.
# At least one of these must appear (case-insensitive) in the draft.
SLA_KEYWORDS = [
    "sla",
    "contractual",
    "contract",
    "5,000",
    "5000",
    "guaranteed",
    "guarantee",
    "section 4",
    "msa",
    "service level",
    "agreed capacity",
    "agreed throughput",
]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

PASS = "  [PASS]"
FAIL = "  [FAIL]"
WARN = "  [WARN]"


class ValidationError(Exception):
    pass


def _load_json(path: Path) -> dict | list:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _load_jsonl(path: Path) -> list[dict]:
    records = []
    with open(path, encoding="utf-8") as fh:
        for i, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValidationError(
                    f"llm_calls.jsonl line {i} is not valid JSON: {exc}"
                )
    return records


def _parse_iso(ts: str) -> datetime:
    # Handle both +00:00 and Z suffixes
    ts = ts.replace("Z", "+00:00")
    return datetime.fromisoformat(ts)


# ---------------------------------------------------------------------------
# Individual checks
# ---------------------------------------------------------------------------

def check_artifacts_exist(output_dir: Path) -> list[str]:
    errors = []
    for name in REQUIRED_ARTIFACTS:
        path = output_dir / name
        if path.exists():
            print(f"{PASS} Artifact exists: {name}")
        else:
            errors.append(f"Required artifact missing: {name}")
            print(f"{FAIL} Artifact missing: {name}")
    return errors


def check_json_valid(output_dir: Path) -> tuple[list[str], dict]:
    """Load and return all JSON artifacts. Return errors and loaded data."""
    errors = []
    loaded: dict[str, dict | list] = {}
    json_files = [
        "parsed_thread.json", "facts_decisions.json", "action_items.json",
        "extraction_report.json", "conflicts.json",
    ]
    for name in json_files:
        path = output_dir / name
        if not path.exists():
            continue
        try:
            loaded[name] = _load_json(path)
            print(f"{PASS} Valid JSON: {name}")
        except json.JSONDecodeError as exc:
            errors.append(f"{name} is not valid JSON: {exc}")
            print(f"{FAIL} Invalid JSON: {name} — {exc}")
    return errors, loaded


def check_email_fields(loaded: dict) -> list[str]:
    errors = []
    parsed = loaded.get("parsed_thread.json", {})
    if not isinstance(parsed, dict):
        errors.append("parsed_thread.json: root is not a JSON object")
        return errors

    emails = parsed.get("emails", [])
    if not emails:
        errors.append("parsed_thread.json: 'emails' array is empty or missing")
        print(f"{FAIL} parsed_thread.json: 'emails' array empty or missing")
        return errors

    for email in emails:
        missing = EMAIL_REQUIRED_FIELDS - set(email.keys())
        if missing:
            eid = email.get("email_id", "<unknown>")
            errors.append(f"Email {eid} missing required fields: {missing}")
            print(f"{FAIL} Email {eid} missing fields: {missing}")
        else:
            # Check non-empty
            for field in EMAIL_REQUIRED_FIELDS:
                val = email.get(field)
                if val is None or val == "" or val == []:
                    eid = email.get("email_id", "<unknown>")
                    errors.append(f"Email {eid} field '{field}' is empty")
                    print(f"{FAIL} Email {eid}: field '{field}' is empty")

    if not errors:
        print(f"{PASS} All {len(emails)} emails have required fields")
    return errors


def check_conversation_graph(loaded: dict) -> list[str]:
    errors = []
    parsed = loaded.get("parsed_thread.json", {})
    graph = parsed.get("graph", {})

    if not graph:
        errors.append("parsed_thread.json: 'graph' is missing")
        print(f"{FAIL} Conversation graph missing")
        return errors

    for key in ("nodes", "edges", "participants"):
        if key not in graph:
            errors.append(f"Conversation graph missing '{key}'")
            print(f"{FAIL} Graph missing '{key}'")
        else:
            print(f"{PASS} Graph has '{key}' ({len(graph[key])} items)")

    subthreads = graph.get("subthreads", [])
    if not subthreads:
        errors.append("Conversation graph: 'subthreads' is missing or empty")
        print(f"{FAIL} Sub-threads missing from graph")
    elif len(subthreads) < 2:
        errors.append(
            f"Expected at least 2 sub-threads, found {len(subthreads)}"
        )
        print(f"{FAIL} Only {len(subthreads)} sub-thread(s) found (need ≥ 2)")
    else:
        print(f"{PASS} Sub-threads identified: {len(subthreads)}")

    return errors


def check_parse_before_llm(output_dir: Path, loaded: dict) -> list[str]:
    errors = []
    parsed = loaded.get("parsed_thread.json", {})
    parse_ts_raw = parsed.get("parse_timestamp")

    llm_path = output_dir / "llm_calls.jsonl"
    if not llm_path.exists():
        return []

    try:
        records = _load_jsonl(llm_path)
    except ValidationError as exc:
        errors.append(str(exc))
        return errors

    if not parse_ts_raw:
        errors.append("parsed_thread.json: 'parse_timestamp' field missing")
        print(f"{FAIL} parse_timestamp missing from parsed_thread.json")
        return errors

    try:
        parse_ts = _parse_iso(parse_ts_raw)
    except ValueError:
        errors.append(f"parse_timestamp is not a valid ISO-8601 timestamp: {parse_ts_raw}")
        return errors

    llm_timestamps = []
    for r in records:
        raw_ts = r.get("timestamp", "")
        try:
            llm_timestamps.append(_parse_iso(raw_ts))
        except (ValueError, AttributeError):
            pass

    if llm_timestamps:
        first_llm_ts = min(llm_timestamps)
        if parse_ts < first_llm_ts:
            print(
                f"{PASS} Parsing ({parse_ts.isoformat()}) preceded first LLM call "
                f"({first_llm_ts.isoformat()})"
            )
        else:
            errors.append(
                f"Parsing timestamp ({parse_ts_raw}) is NOT before first LLM call "
                f"({first_llm_ts.isoformat()}). "
                "Thread parsing must happen before any LLM call."
            )
            print(f"{FAIL} parse_timestamp is not before first LLM call")
    else:
        print(f"{WARN} No LLM call timestamps found — cannot verify ordering")

    return errors


def check_email_id_citations(loaded: dict) -> list[str]:
    """Verify that every email_id_sources entry references a real email ID."""
    errors = []
    parsed = loaded.get("parsed_thread.json", {})
    valid_ids = {e["email_id"] for e in parsed.get("emails", [])}
    if not valid_ids:
        return []

    def _check_sources(artifact_name: str, items: list, item_id_key: str) -> list[str]:
        errs = []
        for item in items:
            iid = item.get(item_id_key, "<unknown>")
            sources = item.get("email_id_sources", [])
            if not sources:
                errs.append(f"{artifact_name} {iid}: email_id_sources is empty")
                print(f"{FAIL} {artifact_name} {iid}: email_id_sources is empty")
                continue
            bad = [s for s in sources if s not in valid_ids]
            if bad:
                errs.append(
                    f"{artifact_name} {iid}: invalid email IDs in sources: {bad}"
                )
                print(f"{FAIL} {artifact_name} {iid}: invalid email IDs: {bad}")
        return errs

    facts = loaded.get("facts_decisions.json", {})
    for key, id_key in [
        ("decisions", "decision_id"),
        ("open_questions", "question_id"),
        ("blockers", "blocker_id"),
        ("risks", "risk_id"),
    ]:
        items = facts.get(key, [])
        if items:
            errs = _check_sources(f"facts_decisions.{key}", items, id_key)
            errors.extend(errs)
            if not errs:
                print(f"{PASS} facts_decisions.{key}: all {len(items)} items cite valid email IDs")

    actions = loaded.get("action_items.json", {})
    action_items = actions.get("action_items", [])
    if action_items:
        errs = _check_sources("action_items", action_items, "action_id")
        errors.extend(errs)
        if not errs:
            print(f"{PASS} action_items: all {len(action_items)} items cite valid email IDs")

    conflicts_data = loaded.get("conflicts.json", {})
    conflict_list = conflicts_data.get("conflicts", [])
    if conflict_list:
        errs = _check_sources("conflicts", conflict_list, "conflict_id")
        errors.extend(errs)
        if not errs:
            print(f"{PASS} conflicts: all {len(conflict_list)} items cite valid email IDs")

    return errors


def check_action_taxonomy(loaded: dict) -> list[str]:
    errors = []
    actions = loaded.get("action_items.json", {})
    items = actions.get("action_items", [])
    if not items:
        errors.append("action_items.json: no action items found")
        print(f"{FAIL} action_items.json: no action items found")
        return errors

    bad_statuses = []
    for item in items:
        status = item.get("status", "")
        if status not in ALLOWED_ACTION_STATUSES:
            bad_statuses.append((item.get("action_id", "?"), status))

    if bad_statuses:
        for aid, status in bad_statuses:
            errors.append(
                f"Action {aid} has invalid status '{status}'. "
                f"Allowed: {sorted(ALLOWED_ACTION_STATUSES)}"
            )
            print(f"{FAIL} Action {aid}: invalid status '{status}'")
    else:
        print(f"{PASS} Action status taxonomy: all {len(items)} items use allowed values")

    # Check conflict types
    conflicts_data = loaded.get("conflicts.json", {})
    conflict_list = conflicts_data.get("conflicts", [])
    bad_types = [
        (c.get("conflict_id", "?"), c.get("type", ""))
        for c in conflict_list
        if c.get("type", "") not in ALLOWED_CONFLICT_TYPES
    ]
    if bad_types:
        for cid, ctype in bad_types:
            errors.append(f"Conflict {cid} has invalid type '{ctype}'")
            print(f"{FAIL} Conflict {cid}: invalid type '{ctype}'")
    elif conflict_list:
        print(f"{PASS} Conflict type taxonomy: all {len(conflict_list)} items use allowed values")

    return errors


def check_llm_call_separation(output_dir: Path) -> list[str]:
    """Verify separate LLM call records exist for all required stages."""
    errors = []
    llm_path = output_dir / "llm_calls.jsonl"
    if not llm_path.exists():
        errors.append("llm_calls.jsonl missing — cannot verify stage separation")
        return errors

    try:
        records = _load_jsonl(llm_path)
    except ValidationError as exc:
        errors.append(str(exc))
        return errors

    recorded_stages = {r.get("stage", "") for r in records}

    for stage in REQUIRED_LLM_STAGES:
        # For optional analyses the stage name has a prefix
        matched = any(s == stage or s.startswith(stage) for s in recorded_stages)
        if matched:
            print(f"{PASS} LLM call record found for stage: {stage}")
        else:
            errors.append(f"No LLM call record found for required stage: {stage}")
            print(f"{FAIL} Missing LLM call record for stage: {stage}")

    # Verify the three extraction stages are genuinely separate (different records)
    extraction_stages = [
        "FACTS_AND_DECISIONS_EXTRACTED",
        "ACTION_ITEMS_EXTRACTED",
        "CONFLICTS_IDENTIFIED",
    ]
    extraction_records = [
        r for r in records if r.get("stage") in extraction_stages
    ]
    unique_hashes = {r.get("prompt_hash") for r in extraction_records}
    if len(unique_hashes) < len(extraction_stages):
        errors.append(
            "Extraction stages (1, 2, 3) do not appear to use separate prompts "
            "(prompt_hash values are not all distinct). "
            "Facts, actions, and conflicts must be extracted in separate LLM calls."
        )
        print(f"{FAIL} Extraction stage prompts are not all distinct")
    elif len(extraction_records) >= len(extraction_stages):
        print(f"{PASS} Facts/actions/conflicts extracted in separate LLM calls")

    return errors


def check_followup_sla(output_dir: Path) -> list[str]:
    """Verify Priya's follow-up draft addresses the SLA complication."""
    errors = []
    path = output_dir / "follow_up_drafts.md"
    if not path.exists():
        return []

    text = path.read_text(encoding="utf-8").lower()

    # Find Priya's section (Draft 1)
    # Accept anything up to and including "Draft 2" as Priya's section
    draft1_match = re.search(
        r"draft\s*1.*?(?=draft\s*2|$)", text, re.DOTALL | re.IGNORECASE
    )
    if draft1_match:
        priya_section = draft1_match.group(0)
    else:
        priya_section = text  # Fallback: search whole document

    found_keyword = any(kw in priya_section for kw in SLA_KEYWORDS)

    if found_keyword:
        matched = [kw for kw in SLA_KEYWORDS if kw in priya_section]
        print(f"{PASS} Priya's draft addresses SLA complication (keywords: {matched[:3]})")
    else:
        errors.append(
            "Priya's follow-up draft (Draft 1) does not appear to address the "
            "SLA complication. Expected at least one of these terms: "
            f"{SLA_KEYWORDS[:5]} …"
        )
        print(f"{FAIL} Priya's draft does not address SLA complication")

    return errors


def check_executive_summary(output_dir: Path) -> list[str]:
    errors = []
    path = output_dir / "executive_summary.md"
    if not path.exists():
        return []

    text = path.read_text(encoding="utf-8").strip()
    word_count = len(text.split())

    if word_count >= 100:
        print(f"{PASS} executive_summary.md: {word_count} words (≥ 100 required)")
    else:
        errors.append(
            f"executive_summary.md is too short ({word_count} words). "
            "Expected at least 100 words."
        )
        print(f"{FAIL} executive_summary.md: only {word_count} words")

    return errors


def check_policy_doc_action(loaded: dict) -> list[str]:
    """
    Verify James's rate-limiting policy document is captured as an action item
    with status 'implied' or 'pending'.
    """
    errors = []
    actions = loaded.get("action_items.json", {})
    items = actions.get("action_items", [])

    policy_keywords = ["policy", "rate limit", "rate-limit", "document", "doc"]
    james_keywords = ["james", "james.miller"]

    policy_actions = [
        item for item in items
        if any(kw in item.get("action", "").lower() for kw in policy_keywords)
        and any(kw in item.get("owner", "").lower() for kw in james_keywords)
    ]

    if not policy_actions:
        # Looser check: any action mentioning policy doc
        policy_actions = [
            item for item in items
            if any(kw in item.get("action", "").lower() for kw in ["policy", "policy doc"])
        ]

    if not policy_actions:
        errors.append(
            "James's rate-limiting policy document is not captured as an action item. "
            "It must appear with status 'implied' or 'pending'."
        )
        print(f"{FAIL} Policy document action item not found")
        return errors

    valid_statuses = {"implied", "pending"}
    for item in policy_actions:
        status = item.get("status", "")
        if status in valid_statuses:
            print(
                f"{PASS} Policy document action item '{item['action_id']}' found "
                f"with status '{status}'"
            )
        else:
            errors.append(
                f"Policy document action item '{item.get('action_id')}' has status "
                f"'{status}' — expected 'implied' or 'pending'."
            )
            print(
                f"{FAIL} Policy document action item '{item.get('action_id')}' "
                f"has status '{status}' (expected 'implied' or 'pending')"
            )

    return errors


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def validate(output_dir: str = ".") -> int:
    """Run all validation checks. Returns 0 on success, 1 on any failure."""
    base = Path(output_dir)
    all_errors: list[str] = []

    print()
    print("=" * 64)
    print("  EMAIL PIPELINE VALIDATION")
    print(f"  Output directory: {base.resolve()}")
    print("=" * 64)

    # 1. Required artifacts
    print("\n-- 1. Artifact presence " + "-" * 38)
    all_errors.extend(check_artifacts_exist(base))

    # 2. JSON validity + load
    print("\n-- 2. JSON validity " + "-" * 42)
    json_errors, loaded = check_json_valid(base)
    all_errors.extend(json_errors)

    # 3. Email fields
    print("\n-- 3. Email record fields " + "-" * 37)
    all_errors.extend(check_email_fields(loaded))

    # 4. Conversation graph
    print("\n-- 4. Conversation graph " + "-" * 38)
    all_errors.extend(check_conversation_graph(loaded))

    # 5. Parsing before LLM
    print("\n-- 5. Parse-before-LLM ordering " + "-" * 30)
    all_errors.extend(check_parse_before_llm(base, loaded))

    # 6. Email ID citations
    print("\n-- 6. Email ID citations " + "-" * 38)
    all_errors.extend(check_email_id_citations(loaded))

    # 7. Action & conflict taxonomy
    print("\n-- 7. Taxonomy compliance " + "-" * 37)
    all_errors.extend(check_action_taxonomy(loaded))

    # 8. LLM call separation
    print("\n-- 8. LLM call separation " + "-" * 37)
    all_errors.extend(check_llm_call_separation(base))

    # 9. Priya's SLA coverage
    print("\n-- 9. Priya's SLA coverage " + "-" * 36)
    all_errors.extend(check_followup_sla(base))

    # 10. Executive summary length
    print("\n-- 10. Executive summary " + "-" * 38)
    all_errors.extend(check_executive_summary(base))

    # 11. Policy doc action item
    print("\n-- 11. Policy document action item " + "-" * 28)
    all_errors.extend(check_policy_doc_action(loaded))

    # Summary
    print()
    print("=" * 64)
    if all_errors:
        print(f"  VALIDATION FAILED -- {len(all_errors)} error(s):")
        for err in all_errors:
            print(f"    * {err}")
        print("=" * 64)
        return 1
    else:
        print("  VALIDATION PASSED -- all checks succeeded.")
        print("=" * 64)
        return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate Email Thread Pipeline output artifacts",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--output-dir",
        default=".",
        help="Directory containing the pipeline output artifacts",
    )
    args = parser.parse_args()

    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    sys.exit(validate(args.output_dir))


if __name__ == "__main__":
    main()
