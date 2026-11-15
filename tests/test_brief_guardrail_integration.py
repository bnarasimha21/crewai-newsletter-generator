"""Issue 3 (closed gap): adversarial tests for the writer-task guardrail.

Before this guardrail existed, newsletter/crew.py's writer_task had no
`.guardrail` at all, so the final Brief the CLI/UI ships was never checked
against anything the research guardrail verified. These tests exercise the
real check_brief callable against a real TaskOutput, the same way
test_research_guardrail_integration.py exercises the research guardrail.
"""

from __future__ import annotations

from datetime import date

from crewai.tasks.task_output import TaskOutput

from newsletter.guardrails import make_brief_guardrail, normalize_url
from newsletter.models import Brief, Item

TODAY = date(2026, 11, 12)


def _output(brief: Brief) -> TaskOutput:
    return TaskOutput(description="writer", agent="writer", raw=brief.model_dump_json())


def _item(**overrides) -> Item:
    defaults = dict(
        title="Quantum Error Correction Hits New Milestone",
        summary="A breakthrough in fault-tolerant qubits.",
        source_url="https://www.technews.example.com/quantum-error-correction",
        source_name="Tech News Example",
        published=None,
    )
    defaults.update(overrides)
    return Item(**defaults)


def _brief(items: list[Item]) -> Brief:
    return Brief(topic="quantum computing", generated_on=TODAY, intro="intro", items=items, outro="outro")


_A = _item()
_B = _item(title="Startup Raises Funding", source_url="https://venture.example.com/a")
_C = _item(title="Lab Opens Research Center", source_url="https://labs.example.org/b")

ACCEPTED = {normalize_url(i.source_url): i for i in (_A, _B, _C)}


def test_happy_path_passes_when_every_item_matches_the_accepted_item_exactly():
    items = [_A.model_copy(), _B.model_copy(), _C.model_copy()]
    check = make_brief_guardrail(accepted_items=dict(ACCEPTED), min_items=3, today=TODAY)
    ok, result = check(_output(_brief(items)))
    assert ok is True
    assert len(result.pydantic.items) == 3


def test_invented_url_not_in_accepted_set_is_rejected():
    """The writer must not be able to cite a source research never
    verified - including one that looks plausible but was never returned."""
    items = [
        _A.model_copy(),
        _B.model_copy(),
        _item(title="Fabricated", source_url="https://fabricated.example.com/made-up"),
    ]
    check = make_brief_guardrail(accepted_items=dict(ACCEPTED), min_items=3, today=TODAY)
    ok, result = check(_output(_brief(items)))
    assert ok is False
    assert "not a source" in result


def test_writer_cannot_silently_drop_below_min_items():
    """A writer that returns fewer than min_items items (even if every item
    it does return is legitimate) must fail, not silently ship a thin brief."""
    items = [_A.model_copy()]
    check = make_brief_guardrail(accepted_items=dict(ACCEPTED), min_items=3, today=TODAY)
    ok, result = check(_output(_brief(items)))
    assert ok is False
    assert "Only 1 of 3 required items" in result


def test_duplicate_url_within_the_brief_is_rejected():
    """Two items citing the same accepted URL (even with identical,
    correctly-reused fields) must collapse to one kept item, not two."""
    items = [_A.model_copy(), _A.model_copy(), _C.model_copy()]
    check = make_brief_guardrail(accepted_items=dict(ACCEPTED), min_items=2, today=TODAY)
    ok, result = check(_output(_brief(items)))
    assert ok is True
    urls = {normalize_url(i.source_url) for i in result.pydantic.items}
    assert len(urls) == len(result.pydantic.items) == 2


def test_empty_accepted_items_rejects_everything():
    """If the research stage verified nothing (accepted_items is empty), the
    writer cannot manufacture a passing brief out of thin air."""
    items = [_A.model_copy(), _B.model_copy()]
    check = make_brief_guardrail(accepted_items={}, min_items=1, today=TODAY)
    ok, result = check(_output(_brief(items)))
    assert ok is False


def test_writer_cannot_change_the_published_date_on_an_accepted_item():
    """Checking source_url alone is not enough: the writer prompt says to
    reuse title/source_name/published "exactly as given", so changing the
    date on an otherwise-legitimate, verified URL must be caught too (e.g.
    swapping a fresh verified date for a stale 2019 one, undoing the
    research guardrail's freshness check two steps upstream)."""
    stale_a = _A.model_copy(update={"published": date(2019, 1, 1)})
    items = [stale_a, _B.model_copy(), _C.model_copy()]
    check = make_brief_guardrail(accepted_items=dict(ACCEPTED), min_items=3, today=TODAY)
    ok, result = check(_output(_brief(items)))
    assert ok is False
    assert "published" in result


def test_writer_cannot_change_the_title_on_an_accepted_item():
    """A combined title+source_name change previously let this test pass
    even if the title comparison alone were deleted, since the looser
    assertion accepted either message. Each field now gets its own test
    with only that field changed, so a broken check on one field cannot
    hide behind the other."""
    retitled_a = _A.model_copy(update={"title": "Totally Different Headline"})
    items = [retitled_a, _B.model_copy(), _C.model_copy()]
    check = make_brief_guardrail(accepted_items=dict(ACCEPTED), min_items=3, today=TODAY)
    ok, result = check(_output(_brief(items)))
    assert ok is False
    assert "title changed" in result


def test_writer_cannot_change_the_source_name_on_an_accepted_item():
    renamed_a = _A.model_copy(update={"source_name": "Reuters"})
    items = [renamed_a, _B.model_copy(), _C.model_copy()]
    check = make_brief_guardrail(accepted_items=dict(ACCEPTED), min_items=3, today=TODAY)
    ok, result = check(_output(_brief(items)))
    assert ok is False
    assert "source_name changed" in result


def test_source_name_comparison_ignores_leading_and_trailing_whitespace():
    padded_a = _A.model_copy(update={"source_name": f" {_A.source_name} "})
    items = [padded_a, _B.model_copy(), _C.model_copy()]
    check = make_brief_guardrail(accepted_items=dict(ACCEPTED), min_items=3, today=TODAY)
    ok, result = check(_output(_brief(items)))
    assert ok is True


def test_generated_on_is_silently_corrected_to_today_not_rejected():
    """Every other test in this file builds its Brief with
    generated_on=TODAY, so this branch (guardrails.py's `if today is not
    None and brief.generated_on != today`) was never actually exercised
    anywhere. generated_on drift is deterministically fixable and not
    adversarial-sensitive, so it is corrected rather than failing the
    whole brief."""
    items = [_A.model_copy(), _B.model_copy(), _C.model_copy()]
    stale_brief = Brief(
        topic="quantum computing",
        generated_on=date(2019, 1, 1),
        intro="intro",
        items=items,
        outro="outro",
    )
    check = make_brief_guardrail(accepted_items=dict(ACCEPTED), min_items=3, today=TODAY)
    ok, result = check(_output(stale_brief))
    assert ok is True
    assert result.pydantic.generated_on == TODAY


def test_writer_leaving_fields_unchanged_but_rewriting_summary_still_passes():
    """summary is the writer's own prose and is deliberately NOT compared
    against anything research wrote, since the writer's whole job is to
    write a new one-sentence summary for each item."""
    rewritten = _A.model_copy(update={"summary": "A completely different sentence about it."})
    items = [rewritten, _B.model_copy(), _C.model_copy()]
    check = make_brief_guardrail(accepted_items=dict(ACCEPTED), min_items=3, today=TODAY)
    ok, result = check(_output(_brief(items)))
    assert ok is True
