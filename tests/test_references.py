"""Tests for bibliography parsing and reference extraction."""

from ai_professor.search.reference_extraction import (
    _merge_truncated_entries,
    extract_references_section_from_text,
    split_pasted_references,
)
from ai_professor.search.reference_normalization import is_reference_noise


def test_split_pasted_references_numbered() -> None:
    text = """[1] Alpha et al. Learning widgets. NeurIPS 2020.
[2] Beta et al. Better widgets. ICML 2021.
[3] Gamma et al. Widget benchmarks. ACL 2022."""
    refs = split_pasted_references(text)
    assert len(refs) == 3
    assert "Alpha" in refs[0]
    assert "Gamma" in refs[2]


def test_extract_references_section_from_text() -> None:
    text = """Introduction
Some intro text.

References
[1] Smith, J. Deep models for science. Nature 2019.
[2] Lee, K. Follow-up models. Science 2020.

Appendix
More text."""
    refs = extract_references_section_from_text(text)
    assert len(refs) == 2
    assert refs[0].startswith("Smith, J.")


def test_split_bibtex_entries() -> None:
    text = """@article{alpha2020,
  title={Alpha},
  author={Alpha, A},
  year={2020}
}
@article{beta2021,
  title={Beta},
  author={Beta, B},
  year={2021}
}
@article{gamma2022,
  title={Gamma},
  author={Gamma, G},
  year={2022}
}"""
    refs = split_pasted_references(text)
    assert len(refs) == 3
    assert refs[0].startswith("@article")


def test_merge_truncated_entries_joins_dangling_and() -> None:
    entries = [
        "Duan, M., Suri, A., Mireshghallah, N., Min, S., Shi, W., and",
        "Zettlemoyer, L., Tsvetkov, Y., Choi, Y., Evans, D., and Hajishirzi, H. "
        "Do membership inference attacks work on large language models?, 2024.",
    ]
    merged = _merge_truncated_entries(entries)
    assert len(merged) == 1
    assert "Hajishirzi" in merged[0]


def test_extract_references_filters_noise_lines() -> None:
    text = """References
[1] Smith, J. Deep models for science. Nature 2019.
14 S Params. Memorized Expected Error
[2] Lee, K. Follow-up models. Science 2020."""
    refs = extract_references_section_from_text(text)
    assert len(refs) == 2
    assert all(not is_reference_noise(ref) for ref in refs)


def test_extract_references_stops_at_figure_debris() -> None:
    text = """References
Smith, J. Deep models for science. Nature, 2019.
Lee, K. Follow-up models. Science, 2020.
103 104 105 106 107 Training set size (number of datapoints)
× 104 TF-IDF Figure 16 Unintended memorization vs. TF-IDF."""
    refs = extract_references_section_from_text(text)
    assert len(refs) == 2
    assert all("Figure" not in ref for ref in refs)
    assert all("Training set size" not in ref for ref in refs)


def test_extract_bracket_numbered_references() -> None:
    text = """References
[1] Anthropic. Claude 3.7 sonnet and claude code, 2025. URLhttps://www.anthropic.com/news/claude-3-7-sonnet.
[2] Anthropic. Claude opus 4.5 system card. PDF, Nov. 2025. URLhttps://assets.anthropic.com/card.pdf.
[3] I.Arcuschin, J.Janiak, R.Krzyzanowski, S.Rajamanoharan, N.Nanda, and A.Conmy. Chain-of-thought reasoning in the wild is not always faithful, 2025. URLhttps://arxiv.org/abs/2503.08679.
[4] B. Arnav, P. Bernabeu-Pérez, N. Helm-Burger, T. Kostolansky, H. Whittingham, and M. Phuong. Cot red-handed: Stress testing chain-of-thought monitoring. 2025. URLhttps://arxiv.org/abs/2505.23575.
[5] B. Baker, J. Huizinga, L. Gao, Z. Dou, M. Y. Guan, A. Madry, W. Zaremba, J. Pachocki, and D. Farhi. Monitoring reasoning models for misbehavior and the risks of promoting obfuscation. arXiv preprint arXiv:2503.11926, 2025.
[6] S. R. Bowman, J. Hyun, E. Perez, E. Chen, C. Pettit, S. Heiner, and J. Kaplan. Measuring progress on scalable oversight for large language models, 2022. URLhttps://arxiv.org/abs/2211.03540.
Figure 14: Effect of pooling negatives across arms."""
    refs = extract_references_section_from_text(text)
    assert len(refs) == 6
    assert all(not is_reference_noise(ref) for ref in refs)
    assert refs[0].startswith("Anthropic")
    assert "Bowman" in refs[5]
    assert all("Figure 14" not in ref for ref in refs)


def test_extract_references_stops_at_body_text_after_bibliography() -> None:
    text = """References
Zhang, C., Bengio, S., Hardt, M., Recht, B., and Vinyals, O. Understanding deep learning requires rethinking generalization. 2017.
Prior work has indicated that a large amount of this memorization can be due to duplicated training examples."""
    refs = extract_references_section_from_text(text)
    assert len(refs) == 1
    assert "Prior work" not in refs[0]


def test_extract_nature_numbered_references_with_tabs() -> None:
    text = """References
1.\tPal, T., Sk, M.S. & Maiti, D. Ligand design for C-H activation. Chem. Rev. 120, 1234-1256 (2020).
2.\tGhosh, A. et al. Palladium catalysis. Nature 500, 123-126 (2013).
3.\tKar, S. Radiation chemistry. J. Org. Chem. 85, 1000-1010 (2020)."""
    refs = extract_references_section_from_text(text)
    assert len(refs) == 3
    assert refs[0].startswith("Pal, T.")
    assert "Ghosh" in refs[1]


def test_extract_references_and_notes_heading() -> None:
    text = """References and notes
1. Pal, T. et al. First paper. Nature 500, 123 (2013).
2. Ghosh, A. Second paper. Science 400, 456 (2012).
3. Kar, S. Third paper. J. Am. Chem. Soc. 85, 1000 (2020)."""
    refs = extract_references_section_from_text(text)
    assert len(refs) == 3


def test_extract_inline_references_heading() -> None:
    text = """Article body ends here.
References 1. Pal, T. et al. First paper. Nature 500, 123 (2013).
2. Ghosh, A. Second paper. Science 400, 456 (2012).
3. Kar, S. Third paper. J. Am. Chem. Soc. 85, 1000 (2020)."""
    refs = extract_references_section_from_text(text)
    assert len(refs) == 3
