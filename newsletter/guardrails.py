"""Research-quality guardrails for the research task.

Design decisions, made explicit because the adversarial-testing lesson from
prior repos in this batch is that a sloppy heuristic here is exactly what
gets gamed:

- URL matching is EXACT STRING EQUALITY after normalization, never a
  substring/prefix check. A fabricated URL that happens to be a substring
  of a real one (e.g. "https://example.com/a" vs the real
  "https://example.com/article") must never pass, so we never use `in`
  on the raw returned-URL set and never check containment either way.
- normalize_url lowercases scheme and host, strips a trailing "/" from the
  path (so ".../page" and ".../page/" are the same URL), strips the
  fragment, and leaves the query string untouched (two URLs that differ
  only by query params are treated as different resources, which is the
  safer default for provenance checking).
- Domain/subdomain handling is a deliberate choice, documented and tested
  both ways in tests/test_research_guardrail_integration.py: a leading
  "www." is stripped (so "www.example.com" and "example.com" count as the
  SAME domain), but any other subdomain is treated as a DIFFERENT domain
  ("blog.example.com" != "example.com"), because a news aggregator and a
  publisher's own blog subdomain are editorially distinct sources even
  when they share a root domain.
- Title normalization lowercases, strips all punctuation, and collapses
  whitespace, so "AI Breakthrough!" and "ai breakthrough" are the same
  title but unrelated titles are not falsely merged.
- The freshness window is inclusive on both ends: a published date exactly
  `window_days` before `today` passes, `window_days + 1` days before fails.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from datetime import date, timedelta
from urllib.parse import urlsplit, urlunsplit

from crewai.tasks.task_output import TaskOutput
from pydantic import ValidationError

from newsletter.models import Brief, Item, ResearchItems


def normalize_url(url: str) -> str:
    """Normalize a URL for exact-match comparison (see module docstring)."""
    parts = urlsplit(url.strip())
    scheme = parts.scheme.lower()
    netloc = parts.netloc.lower()
    path = parts.path.rstrip("/")
    return urlunsplit((scheme, netloc, path, parts.query, ""))


def normalize_title(title: str) -> str:
    """Normalize a title for near-duplicate detection (see module docstring).

    Strips punctuation by Unicode category ("P*"), not just the ASCII
    string.punctuation table, so an LLM-written em dash (U+2014) or curly
    quote (U+201C/U+201D) does not defeat near-duplicate detection against
    an otherwise-identical ASCII-punctuated title.
    """
    lowered = title.lower()
    stripped = "".join(ch for ch in lowered if not unicodedata.category(ch).startswith("P"))
    return re.sub(r"\s+", " ", stripped).strip()


def domain_of(url: str) -> str:
    """Extract the comparison domain for the per-domain item cap.

    Strips a leading "www." so "www.example.com" and "example.com" count
    as one domain; any other subdomain ("blog.example.com") is kept as a
    distinct domain. See module docstring for why. Handles bracketed IPv6
    literals (netloc like "[::1]:8080") by stripping the port from the
    closing bracket, not by splitting on every colon, and strips a single
    trailing "." from FQDNs so "example.com." and "example.com" count as
    the same domain.
    """
    netloc = urlsplit(url.strip()).netloc.lower()
    netloc = netloc.split("@")[-1]  # drop userinfo if present
    if netloc.startswith("["):
        netloc = netloc.split("]")[0] + "]"  # IPv6 literal, keep the brackets, drop any port
    else:
        netloc = netloc.split(":")[0]  # drop port
    if netloc.startswith("www."):
        netloc = netloc[len("www."):]
    return netloc.rstrip(".")


def make_research_guardrail(
    *,
    returned_urls: set[str],
    today: date,
    window_days: int = 30,
    max_per_domain: int = 2,
    min_items: int = 3,
    max_undated: int = 2,
    accepted_items: dict[str, Item] | None = None,
):
    """Build the `guardrail=` callable for the research task.

    `returned_urls` and `today` are captured by closure per-run (never a
    module-level global) so concurrent pipeline runs do not share state.
    Returns a callable `(TaskOutput) -> tuple[bool, Any]` as required by
    crewai.task.Task's guardrail validator (confirmed by reading
    crewai/utilities/guardrail.py: `GuardrailResult.from_tuple` expects
    `(success, data)` where `data` is the validated result on success or
    an error string on failure; returning a TaskOutput as the success data
    replaces the task's output outright, which we use to drop the items
    that failed a per-item check while keeping the ones that passed).

    `max_undated` caps how many items with no `published` date this
    guardrail will keep. Without a cap, the freshness window check is a
    no-op for any item the writer simply leaves undated, which makes the
    whole window enforceable for exactly zero items if every item in a
    submission is undated. Reusing `max_per_domain`'s default (2) keeps
    this consistent with the module's other "small cap, not a hard ban"
    choices rather than inventing a new default to tune.

    `accepted_items`, if given, is mutated (not replaced) in place with
    `{normalized_url: Item}` for every item this guardrail keeps on
    success. It is the same shared, mutable dict the writer task's
    guardrail reads from (see `make_brief_guardrail` below), so the final
    brief can be checked against the full verified item (title,
    source_name, published date - not just the URL), since the writer
    prompt says to reuse those fields "exactly as given" and a guardrail
    that only compares URLs does not catch the writer changing any of them.
    """
    def check_research(output: TaskOutput) -> tuple[bool, object]:
        # Recomputed on every call (not cached at closure-build time): the
        # guardrail may run again after a retry, and `returned_urls` is a
        # live, mutable set populated by the provenance tracker as the
        # agent makes more tool calls across attempts, so a stale snapshot
        # taken before kickoff would always be empty.
        normalized_returned = {normalize_url(u) for u in returned_urls}
        # `output.pydantic` is NOT populated here: confirmed by reading
        # crewai/task.py's execute path (both sync and async variants) -
        # whenever a guardrail is attached, output_pydantic conversion is
        # skipped at TaskOutput-build time ("elif not self._guardrails and
        # not self._guardrail: ... else: pydantic_output, json_output =
        # None, None"), precisely so the guardrail can inspect/replace the
        # raw text before conversion happens. So we parse `output.raw`
        # ourselves; a real (non-fake) LLM's ReAct "Final Answer:" text also
        # lands here as plain JSON, not as a pre-built pydantic instance.
        try:
            research = ResearchItems.model_validate_json(output.raw)
        except (ValidationError, ValueError) as exc:
            return False, (
                "Guardrail error: research output was not valid JSON matching "
                f"the research items schema: {exc}"
            )

        kept: list[Item] = []
        seen_titles: set[str] = set()
        seen_urls: set[str] = set()
        domain_counts: Counter[str] = Counter()
        undated_count = 0
        errors: list[str] = []

        for item in research.items:
            norm_url = normalize_url(item.source_url)
            if norm_url not in normalized_returned:
                errors.append(
                    f"Item '{item.title}' cites source_url {item.source_url!r} "
                    "which was not among the URLs the search tool actually "
                    "returned. Only use URLs you got back from the search tool."
                )
                continue

            if norm_url in seen_urls:
                errors.append(
                    f"Item '{item.title}' cites source_url {item.source_url!r} "
                    "which is already used by a kept item (same source, "
                    "different title). Remove the duplicate."
                )
                continue

            norm_title = normalize_title(item.title)
            if norm_title in seen_titles:
                errors.append(
                    f"Item '{item.title}' is a duplicate (or near-duplicate) "
                    "of a title already used. Remove the duplicate."
                )
                continue

            domain = domain_of(item.source_url)
            if domain_counts[domain] >= max_per_domain:
                errors.append(
                    f"Domain '{domain}' already has {max_per_domain} items; "
                    f"item '{item.title}' exceeds the per-domain limit of "
                    f"{max_per_domain}. Use a different source."
                )
                continue

            if item.published is not None:
                age_days = (today - item.published).days
                if age_days < 0 or age_days > window_days:
                    errors.append(
                        f"Item '{item.title}' is dated {item.published.isoformat()}, "
                        f"outside the {window_days}-day freshness window "
                        f"ending {today.isoformat()}. Drop it or find a newer source."
                    )
                    continue
            else:
                # Allowed through, flagged "date unknown" by the template
                # rather than rejected here - but capped at `max_undated`,
                # since an uncapped pass-through makes the freshness window
                # unenforceable for a submission that is undated throughout.
                if undated_count >= max_undated:
                    errors.append(
                        f"Item '{item.title}' has no published date, and "
                        f"{max_undated} undated item(s) are already kept; "
                        "drop it or replace it with a source that has a real "
                        "published date. Do not guess or invent one."
                    )
                    continue
                undated_count += 1

            seen_titles.add(norm_title)
            seen_urls.add(norm_url)
            domain_counts[domain] += 1
            kept.append(item)

        if len(kept) < min_items:
            error_detail = " ".join(errors) if errors else "No valid items found."
            return False, (
                f"Only {len(kept)} of {min_items} required verifiable items "
                f"passed the research guardrail. {error_detail}"
            )

        if accepted_items is not None:
            accepted_items.update(
                {normalize_url(item.source_url): item for item in kept}
            )

        filtered = ResearchItems(topic=research.topic, items=kept)
        new_output = output.model_copy(
            update={
                "pydantic": filtered,
                "raw": filtered.model_dump_json(),
                "json_dict": filtered.model_dump(mode="json"),
            }
        )
        return True, new_output

    return check_research


def make_brief_guardrail(*, accepted_items: dict[str, Item], min_items: int = 3, today: date | None = None):
    """Build the `guardrail=` callable for the writer task.

    Without this, the writer task's output is the final `Brief` the CLI/UI
    ships with no check at all: the research guardrail above can reject
    every fabricated or stale item and the writer is still free to invent
    new items, change `source_url`/`published` on the ones it was given, or
    return zero items, because nothing re-validates its output against what
    research actually verified. `accepted_items` is the same mutable
    `{normalized_url: Item}` dict `make_research_guardrail` populates on
    success (see its docstring).

    Checking `source_url` alone is NOT enough: `config/tasks.yaml`'s
    writer_task prompt says to reuse each item's "title, source_url,
    source_name and published date exactly as given", so a guardrail that
    only matched on URL would let the writer silently change a verified
    item's title, attribute it to a different publication, or swap a
    stale/fabricated date onto an otherwise-legitimate URL - undoing
    exactly what the research guardrail's freshness/attribution checks
    enforced, two steps earlier in the same pipeline. `summary` is deliberately
    NOT compared: the writer is supposed to write its own one-sentence
    summary, so forcing it to match the research item's summary verbatim
    would defeat the task's actual job.
    """
    def check_brief(output: TaskOutput) -> tuple[bool, object]:
        try:
            brief = Brief.model_validate_json(output.raw)
        except (ValidationError, ValueError) as exc:
            return False, (
                "Guardrail error: writer output was not valid JSON matching "
                f"the brief schema: {exc}"
            )

        kept: list[Item] = []
        seen_urls: set[str] = set()
        errors: list[str] = []

        for item in brief.items:
            norm_url = normalize_url(item.source_url)
            source = accepted_items.get(norm_url)
            if source is None:
                errors.append(
                    f"Item '{item.title}' cites source_url {item.source_url!r} "
                    "which was not a source the research guardrail verified. "
                    "Only use the items you were given, unchanged."
                )
                continue

            if norm_url in seen_urls:
                errors.append(
                    f"Item '{item.title}' cites source_url {item.source_url!r} "
                    "which is already used by another item in this brief."
                )
                continue

            mismatches = []
            if normalize_title(item.title) != normalize_title(source.title):
                mismatches.append(f"title changed from {source.title!r} to {item.title!r}")
            if item.source_name.strip() != source.source_name.strip():
                mismatches.append(
                    f"source_name changed from {source.source_name!r} to {item.source_name!r}"
                )
            if item.published != source.published:
                mismatches.append(
                    f"published date changed from {source.published!r} to {item.published!r}"
                )
            if mismatches:
                errors.append(
                    f"Item citing {item.source_url!r} must reuse the verified "
                    f"item's title/source_name/published exactly as given: "
                    f"{'; '.join(mismatches)}."
                )
                continue

            seen_urls.add(norm_url)
            kept.append(item)

        if len(kept) < min_items:
            error_detail = " ".join(errors) if errors else "No valid items found."
            # On a retry, CrewAI re-invokes the writer with only this error
            # string and the rejected output, not the original research
            # items - so without listing them here, a writer that dropped
            # or mangled one item has no way to recover the correct one and
            # retries are wasted. List exactly what accepted_items holds
            # (title, source_url, source_name, published), the fields the
            # writer must reuse unchanged.
            available = "; ".join(
                f"{item.title!r} ({item.source_url}, {item.source_name}, "
                f"{item.published.isoformat() if item.published else 'undated'})"
                for item in accepted_items.values()
            )
            return False, (
                f"Only {len(kept)} of {min_items} required items in the brief "
                f"cite a verified source. {error_detail} The only sources you "
                f"may use, with their exact title/source_url/source_name/"
                f"published date, are: {available or '(none)'}."
            )

        update: dict[str, object] = {"items": kept}
        if today is not None and brief.generated_on != today:
            update["generated_on"] = today
        filtered = brief.model_copy(update=update)
        new_output = output.model_copy(
            update={
                "pydantic": filtered,
                "raw": filtered.model_dump_json(),
                "json_dict": filtered.model_dump(mode="json"),
            }
        )
        return True, new_output

    return check_brief


def freshness_window(today: date, window_days: int = 30) -> tuple[date, date]:
    """The inclusive [start, end] date range considered "fresh"."""
    return today - timedelta(days=window_days), today
