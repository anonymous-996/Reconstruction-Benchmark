"""Tests for bibliography string normalization."""

from ai_professor.search.reference_normalization import (
    extract_arxiv_id_from_text,
    extract_title_from_citation,
    is_reference_noise,
    looks_truncated_reference,
    normalize_reference_query,
    parse_citation_fields,
    trim_citation_garbage,
)


def test_normalize_reference_query_fixes_broken_urls() -> None:
    raw = (
        "Carlini, N. Extracting training data, 2023a. "
        "URLhttps://arxiv.org/abs/2301.13188."
    )
    normalized = normalize_reference_query(raw)
    assert "https://arxiv.org/abs/2301.13188" in normalized
    assert "URLhttps" not in normalized.replace(" ", "")


def test_normalize_reference_query_fixes_spaced_arxiv_id() -> None:
    raw = "Paper, 2004. URLhttps://arxiv.org/abs/cs/ 0410002."
    normalized = normalize_reference_query(raw)
    assert extract_arxiv_id_from_text(normalized) == "cs/0410002"


def test_is_reference_noise_detects_table_text() -> None:
    assert is_reference_noise("14 S Params. Memorized Expected Error")
    assert not is_reference_noise(
        "Baldi, P. and Hornik, K. Neural networks and principal component analysis."
    )


def test_is_reference_noise_accepts_common_citation_formats() -> None:
    assert not is_reference_noise(
        "[1] Anthropic. Claude 3.7 sonnet and claude code, 2025. "
        "URLhttps://www.anthropic.com/news/claude-3-7-sonnet."
    )
    assert not is_reference_noise(
        "B. Baker, J. Huizinga, L. Gao, Z. Dou, M. Y. Guan, A. Madry, W. Zaremba, "
        "J. Pachocki, and D. Farhi. Monitoring reasoning models for misbehavior "
        "and the risks of promoting obfuscation. arXiv preprint arXiv:2503.11926, 2025."
    )
    assert not is_reference_noise(
        "DeepSeek-AI. Deepseek-r1-0528-qwen3-8b (model card), 2025. "
        "URLhttps://huggingface.co/deepseek-ai/DeepSeek-R1-0528-Qwen3-8B."
    )


def test_is_reference_noise_detects_figure_and_chart_debris() -> None:
    # Structural chart/table debris (not paper-specific keywords).
    assert is_reference_noise(
        "6.63 × 105 1.44 × 106 1.44 × 106 0.41 6.67 × 105 2.29 × 106"
    )
    assert is_reference_noise(
        "103 104 105 106 107 Training set size (number of datapoints)"
    )
    assert is_reference_noise(
        "× 104 TF-IDF Figure 16 Unintended memorization vs. TF-IDF for all training points"
    )
    assert is_reference_noise(
        "6.67 × 105 2.39 × 106 2.36 × 106 1.11 Table 4 Model capacity estimates across variants"
    )
    assert is_reference_noise(
        "Prior work has indicated that a large amount of this memorization can be due to duplicated training"
    )
    # Real citations with similar vocabulary should survive.
    assert not is_reference_noise(
        "Shokri, R., Stronati, M., Song, C., and Shmatikov, V. Membership inference attacks "
        "against machine learning models. In 2017 IEEE symposium on security and privacy (SP), "
        "pp. 3–18. IEEE, 2017"
    )


def test_trim_citation_garbage_removes_page_artifact_after_arxiv_url() -> None:
    raw = (
        "Some Author, A. Title here, 2020. https://arxiv.org/abs/2002.10689."
        "14 quence length S, along with error (%)"
    )
    trimmed = trim_citation_garbage(raw)
    assert trimmed.endswith("2002.10689")
    assert "quence length" not in trimmed


def test_is_reference_section_debris_line_detects_axis_ticks() -> None:
    from ai_professor.search.reference_normalization import is_reference_section_debris_line

    assert is_reference_section_debris_line("103 104 105 106 107")
    assert not is_reference_section_debris_line(
        "Smith, J. Deep models for science. Nature, 2019."
    )


def test_is_references_section_end_line_allows_citation_page_ranges() -> None:
    from ai_professor.search.reference_normalization import is_references_section_end_line

    assert not is_references_section_end_line("(1):257–270, 1988.")
    assert not is_references_section_end_line("pp. 3437–3452. PMLR, 2020.")
    assert is_references_section_end_line(
        "Table 4 Model capacity estimates across vocabulary size"
    )

def test_looks_truncated_reference_detects_dangling_and() -> None:
    text = "Duan, M., Suri, A., Mireshghallah, N., Min, S., Shi, W., and"
    assert looks_truncated_reference(text)


def test_extract_title_from_citation() -> None:
    raw = (
        "Baldi, P. and Hornik, K. Neural networks and principal component analysis: "
        "Learning from examples without local minima. Neural Networks, 2(1):53–58, 1989."
    )
    title = extract_title_from_citation(raw)
    assert title is not None
    assert "principal component analysis" in title.lower()


def test_parse_citation_fields_extracts_author_and_year() -> None:
    parsed = parse_citation_fields(
        "Feldman, V. Does learning require memorization? a short tale about a long tail. 2018."
    )
    assert parsed.first_author_family == "Feldman"
    assert parsed.year == 2018
    assert parsed.title is not None
