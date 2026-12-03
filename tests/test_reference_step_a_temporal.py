"""Tests for Step A temporal filtering in reference pipeline."""

from datetime import date

from ai_professor.models.schemas import PaperRecord, ReferenceContext, ReferenceEntry
from ai_professor.search.references import (
    anonymous_reference_block,
    is_step_a_visible,
    reference_entry_display,
    step_a_visible_entries,
)


def _paper(paper_id: str, published: str | None) -> PaperRecord:
    return PaperRecord(
        paper_id=paper_id,
        title=paper_id,
        abstract=f"Abstract for {paper_id}",
        published=published,
        source="test",
    )


def test_is_step_a_visible_requires_strictly_before_cutoff() -> None:
    cutoff = date(2024, 6, 1)
    assert is_step_a_visible(_paper("before", "2024-05-31"), cutoff) is True
    assert is_step_a_visible(_paper("same-day", "2024-06-01"), cutoff) is False
    assert is_step_a_visible(_paper("after", "2024-06-02"), cutoff) is False
    assert is_step_a_visible(_paper("unknown", None), cutoff) is False


def test_anonymous_reference_block_omits_post_cutoff_and_dates() -> None:
    context = ReferenceContext(
        step_a_cutoff="2024-06-01",
        references=[
            ReferenceEntry(
                raw="before",
                anonymous_id="ref-001",
                resolved=_paper("before", "2023-01-01"),
            ),
            ReferenceEntry(
                raw="after",
                anonymous_id="ref-002",
                resolved=_paper("after", "2024-06-01"),
            ),
        ],
    )
    block = anonymous_reference_block(context)
    assert "ref-001" in block
    assert "ref-002" not in block
    assert "Published:" not in block


def test_step_a_visible_entries() -> None:
    context = ReferenceContext(
        step_a_cutoff="2024-06-01",
        references=[
            ReferenceEntry(
                raw="a",
                anonymous_id="ref-001",
                resolved=_paper("a", "2023-01-01"),
            ),
            ReferenceEntry(
                raw="b",
                anonymous_id="ref-002",
                resolved=_paper("b", "2024-06-01"),
            ),
        ],
    )
    visible = step_a_visible_entries(context)
    assert len(visible) == 1
    assert visible[0].anonymous_id == "ref-001"


def test_reference_entry_display_marks_temporal_status() -> None:
    cutoff = date(2024, 6, 1)
    visible_entry = ReferenceEntry(
        raw="before",
        anonymous_id="ref-001",
        resolved=_paper("before", "2023-01-01"),
    )
    after_entry = ReferenceEntry(
        raw="after",
        anonymous_id="ref-002",
        resolved=_paper("after", "2024-06-01"),
    )
    unresolved_entry = ReferenceEntry(
        raw="missing paper title",
        anonymous_id="ref-003",
        resolution_error="No match found",
    )

    visible_display = reference_entry_display(visible_entry, cutoff=cutoff, visible=True)
    after_display = reference_entry_display(after_entry, cutoff=cutoff, visible=False)
    unresolved_display = reference_entry_display(unresolved_entry, cutoff=cutoff, visible=False)

    assert visible_display["status"] == "visible"
    assert visible_display["url"] == visible_entry.resolved.url
    assert visible_display["paper_id"] == visible_entry.resolved.paper_id
    assert after_display["status"] == "after_cutoff"
    assert after_display["url"] == after_entry.resolved.url
    assert unresolved_display["status"] == "unresolved"
    assert unresolved_display["url"] is None
