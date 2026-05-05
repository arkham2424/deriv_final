"""
email_parser.py — Deterministic email thread parser.

Parses thread.txt into structured email records, builds a conversation graph,
and identifies sub-threads. Zero LLM involvement — pure regex and heuristics.
"""

import re
from collections import defaultdict
from typing import Optional


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SEPARATOR_RE = re.compile(r"^={40,}$", re.MULTILINE)

HEADER_KEYS = {"from", "to", "cc", "date", "subject"}

SUBJECT_PREFIX_RE = re.compile(
    r"^\s*(RE|FW|FWD|Fwd|Re|Fw)\s*:\s*", re.IGNORECASE
)

STOP_WORDS = {
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "re", "fw", "fwd", "is", "it", "be",
    "as", "we", "our", "this", "that", "are",
}

# Merge two sub-thread candidate groups if their keyword overlap meets threshold
SUBTHREAD_MERGE_THRESHOLD = 0.5


# ---------------------------------------------------------------------------
# Core parsing
# ---------------------------------------------------------------------------

def parse_emails(raw_text: str) -> list[dict]:
    """
    Split raw_text on separator lines, pair header/body blocks, return list
    of email dicts with reply relationships inferred.

    Each email dict:
      email_id, from, to, cc, date, subject, body, reply_to_inferred
    """
    blocks = SEPARATOR_RE.split(raw_text)

    # blocks[0] is whatever precedes the first separator (usually empty).
    # From index 1 onward, blocks alternate: headers, body, headers, body …
    emails: list[dict] = []
    i = 1
    while i < len(blocks):
        header_block = blocks[i]
        body_block = blocks[i + 1] if i + 1 < len(blocks) else ""
        i += 2

        headers = _parse_header_block(header_block)
        if not headers.get("from"):
            # Not a real email block (e.g. trailing whitespace block)
            continue

        body = body_block.strip()
        email_id = f"EMAIL_{len(emails) + 1}"

        emails.append(
            {
                "email_id": email_id,
                "from": headers["from"],
                "to": headers.get("to", []),
                "cc": headers.get("cc", []),
                "date": headers.get("date", ""),
                "subject": headers.get("subject", ""),
                "body": body,
                "reply_to_inferred": None,
            }
        )

    # Infer reply relationships now that all IDs are assigned
    for idx, email in enumerate(emails):
        email["reply_to_inferred"] = _infer_reply_to(email, emails[:idx])

    return emails


def _parse_header_block(block: str) -> dict:
    """
    Parse a block of text containing email headers (From:, To:, CC:, etc.).
    Returns a dict with lowercase keys. 'to' and 'cc' are lists.
    """
    headers: dict = {}
    current_key: Optional[str] = None

    for raw_line in block.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        # A header line starts with a known key followed by ':'
        match = re.match(r"^([A-Za-z\-]+)\s*:\s*(.*)$", line)
        if match:
            key = match.group(1).lower()
            value = match.group(2).strip()
            if key in HEADER_KEYS:
                current_key = key
                if key in ("to", "cc"):
                    headers[key] = [a.strip() for a in value.split(",") if a.strip()]
                else:
                    headers[key] = value
            # Non-header lines after a recognised header are continuation values
        elif current_key and line:
            if current_key in ("to", "cc"):
                headers[current_key].extend(
                    [a.strip() for a in line.split(",") if a.strip()]
                )
            else:
                headers[current_key] = headers[current_key] + " " + line

    return headers


def _normalise_subject(subject: str) -> str:
    """Strip RE:/FW: prefixes and return a normalised base subject string."""
    return SUBJECT_PREFIX_RE.sub("", subject).strip()


def _subject_keywords(subject: str) -> frozenset[str]:
    """Return meaningful words from a normalised subject for overlap comparison."""
    base = _normalise_subject(subject)
    words = set(re.findall(r"[a-z0-9]+", base.lower()))
    return frozenset(words - STOP_WORDS)


def _infer_reply_to(email: dict, prior_emails: list[dict]) -> Optional[str]:
    """
    Infer which prior email this email is replying to using three heuristics
    in priority order:

    1. If the subject has a RE:/FW: prefix, find the most recent prior email
       whose normalised base subject matches this email's base subject.
    2. If the base subject matches any prior email's base subject (same thread),
       link to the most recent one.
    3. Return None — no relationship deterministically inferred.
    """
    subject = email["subject"]
    has_prefix = bool(SUBJECT_PREFIX_RE.match(subject))
    base_subject = _normalise_subject(subject).lower()

    # Walk backwards through prior emails for most-recent-first matching
    for prior in reversed(prior_emails):
        prior_base = _normalise_subject(prior["subject"]).lower()
        if prior_base == base_subject:
            return prior["email_id"]

    # Heuristic: if this email has a RE:/FW: prefix but no exact subject match,
    # look for keyword overlap (handles "rate limiting — implementation options"
    # as a follow-up to "API rate limiting — urgent")
    if has_prefix:
        this_kw = _subject_keywords(subject)
        best: Optional[str] = None
        best_overlap = 0
        for prior in reversed(prior_emails):
            prior_kw = _subject_keywords(prior["subject"])
            if not this_kw or not prior_kw:
                continue
            overlap = len(this_kw & prior_kw)
            min_len = min(len(this_kw), len(prior_kw))
            if min_len > 0 and overlap / min_len >= SUBTHREAD_MERGE_THRESHOLD:
                if overlap > best_overlap:
                    best_overlap = overlap
                    best = prior["email_id"]
        if best:
            return best

    return None


# ---------------------------------------------------------------------------
# Conversation graph
# ---------------------------------------------------------------------------

def build_conversation_graph(emails: list[dict]) -> dict:
    """
    Build a directed conversation graph.

    Returns:
      {
        "nodes": [...],
        "edges": [...],
        "participants": [...],
        "branching_points": [...],
      }
    """
    nodes = [
        {
            "email_id": e["email_id"],
            "from": e["from"],
            "date": e["date"],
            "subject": e["subject"],
            "subject_base": _normalise_subject(e["subject"]),
        }
        for e in emails
    ]

    edges = []
    for e in emails:
        if e["reply_to_inferred"]:
            edges.append(
                {
                    "source": e["email_id"],
                    "target": e["reply_to_inferred"],
                    "relation": "reply",
                }
            )

    # Collect all unique participant addresses
    all_addresses: set[str] = set()
    for e in emails:
        all_addresses.add(e["from"])
        all_addresses.update(e["to"])
        all_addresses.update(e.get("cc", []))
    participants = sorted(all_addresses)

    # Branching points: emails that are replied-to by more than one other email
    reply_targets: dict[str, list[str]] = defaultdict(list)
    for edge in edges:
        reply_targets[edge["target"]].append(edge["source"])

    branching_points = [
        {"email_id": eid, "replied_to_by": repliers}
        for eid, repliers in reply_targets.items()
        if len(repliers) > 1
    ]

    return {
        "nodes": nodes,
        "edges": edges,
        "participants": participants,
        "branching_points": branching_points,
    }


# ---------------------------------------------------------------------------
# Sub-thread identification
# ---------------------------------------------------------------------------

def identify_subthreads(emails: list[dict], graph: dict) -> list[dict]:
    """
    Group emails into sub-threads based on normalised base subjects, then
    merge groups that share significant keyword overlap.

    Returns a list of sub-thread dicts:
      {
        "subthread_id": "ST_1",
        "base_subjects": [...],
        "email_ids": [...],
        "participants": [...],
        "email_count": N,
      }
    """
    # --- Step 1: group by exact normalised base subject ---
    groups: dict[str, list[str]] = defaultdict(list)
    group_keywords: dict[str, frozenset[str]] = {}

    for email in emails:
        base = _normalise_subject(email["subject"])
        groups[base].append(email["email_id"])
        group_keywords[base] = _subject_keywords(email["subject"])

    # --- Step 2: merge groups with significant keyword overlap ---
    group_keys = list(groups.keys())
    visited: set[str] = set()
    merged_groups: list[dict] = []

    for key_i in group_keys:
        if key_i in visited:
            continue

        merged_subjects = [key_i]
        merged_ids = list(groups[key_i])
        visited.add(key_i)

        for key_j in group_keys:
            if key_j in visited:
                continue
            kw_i = group_keywords[key_i]
            kw_j = group_keywords[key_j]
            if not kw_i or not kw_j:
                continue
            overlap = len(kw_i & kw_j)
            min_len = min(len(kw_i), len(kw_j))
            if min_len > 0 and overlap / min_len >= SUBTHREAD_MERGE_THRESHOLD:
                merged_subjects.append(key_j)
                merged_ids.extend(groups[key_j])
                visited.add(key_j)

        # Build participant list for this sub-thread
        id_set = set(merged_ids)
        st_participants = sorted(
            set(
                addr
                for e in emails
                if e["email_id"] in id_set
                for addr in ([e["from"]] + e["to"] + e.get("cc", []))
            )
        )

        merged_groups.append(
            {
                "subthread_id": f"ST_{len(merged_groups) + 1}",
                "base_subjects": sorted(set(merged_subjects)),
                "email_ids": sorted(merged_ids, key=lambda eid: int(eid.split("_")[1])),
                "participants": st_participants,
                "email_count": len(merged_ids),
            }
        )

    return merged_groups


# ---------------------------------------------------------------------------
# CLI convenience
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import json
    import sys

    path = sys.argv[1] if len(sys.argv) > 1 else "thread.txt"
    with open(path, encoding="utf-8") as fh:
        raw = fh.read()

    emails = parse_emails(raw)
    graph = build_conversation_graph(emails)
    subthreads = identify_subthreads(emails, graph)
    graph["subthreads"] = subthreads

    result = {
        "parse_timestamp": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
        "emails": emails,
        "graph": graph,
    }

    print(json.dumps(result, indent=2, ensure_ascii=False))
