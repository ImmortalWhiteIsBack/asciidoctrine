"""Deterministic Earley chart ceiling tests and pytest-benchmark regression suites."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
BIN_DIR = REPO_ROOT / "bin"
if str(BIN_DIR) not in sys.path:
    sys.path.insert(0, str(BIN_DIR))

from bench import (  # noqa: E402
    build_inline_corpus,
    build_repo_corpus,
    build_scaling_corpus,
    probe_earley_chart,
)

from asciidoctrine.lark_parser import (  # noqa: E402
    AsciiDocTransformer,
    get_document_parser,
    get_inline_parser,
    parse_inlines,
    parse_to_ast,
)
from asciidoctrine.preprocessor import Preprocessor  # noqa: E402


def _measure_earley_items(source: str) -> tuple[int, int, int]:
    norm = source.replace("\r\n", "\n").replace("\r", "\n")
    if norm and not norm.endswith("\n"):
        norm += "\n"
    processed = Preprocessor(None, strict=True).process(norm)
    parser = get_document_parser()
    with probe_earley_chart(parser) as stats:
        parser.parse(processed)
    return stats.active_columns, stats.cumulative_items, stats.max_sppf_cached_nodes


class TestEarleyChartBounds:
    """
    Deterministic, hardware-independent structural guards on Earley chart size.
    Tighten these upper bounds as grammar ambiguities and parser optimizations land.
    """

    def test_contiguous_paragraph_chart_bounds(self) -> None:
        scaling = build_scaling_corpus()
        _, _, doc_80 = scaling["single_paragraph_80L"]
        cols, items, sppf = _measure_earley_items(doc_80)
        assert cols > 0
        # Baseline guard: prevent regressions worse than current behavior;
        # tighten dramatically once paragraph/block* O(L^2) ambiguity is fixed.
        assert items <= 250_000
        assert sppf <= 120_000

    def test_description_list_chart_bounds(self) -> None:
        scaling = build_scaling_corpus()
        _, _, doc_50 = scaling["long_dlist_50K"]
        _, items, sppf = _measure_earley_items(doc_50)
        assert items <= 200_000
        assert sppf <= 100_000

    def test_dense_inline_prose_chart_bounds(self) -> None:
        scaling = build_scaling_corpus()
        _, _, doc_80 = scaling["prose_inline_dense_80B"]
        _, items, sppf = _measure_earley_items(doc_80)
        assert items <= 350_000
        assert sppf <= 150_000


@pytest.mark.benchmark
class TestParserBenchmarks:
    """Wall-clock regression suite (run via `pytest --benchmark-enable`)."""

    @pytest.fixture(autouse=True)
    def _require_pytest_benchmark(self) -> None:
        pytest.importorskip("pytest_benchmark")

    @pytest.mark.parametrize(
        "case_name",
        [
            "repo_readme",
            "repo_docs_arch",
            "repo_docs_matrix",
            "repo_changelog",
            "repo_bundle_3x",
        ],
    )
    def test_end_to_end_repo_docs(self, benchmark, case_name: str) -> None:
        corpus = build_repo_corpus()
        if case_name not in corpus:
            pytest.skip(f"Fixture {case_name} not present")
        source = corpus[case_name]
        get_document_parser()  # warm cache outside timed loop
        doc = benchmark(parse_to_ast, source)
        assert doc is not None

    @pytest.mark.parametrize(
        "case_name",
        [
            "single_paragraph_80L",
            "many_paragraphs_200B",
            "long_ulist_100K",
            "long_dlist_100K",
            "prose_plain_160B",
            "prose_inline_dense_160B",
            "large_table_100R",
        ],
    )
    def test_synthetic_scaling_cases(self, benchmark, case_name: str) -> None:
        _, _, source = build_scaling_corpus()[case_name]
        get_document_parser()
        doc = benchmark(parse_to_ast, source)
        assert doc is not None

    def test_isolated_lark_parse_stage(self, benchmark) -> None:
        corpus = build_repo_corpus()
        source = (
            corpus.get("repo_changelog")
            or build_scaling_corpus()["many_paragraphs_200B"][2]
        )
        processed = Preprocessor(None, strict=True).process(source)
        parser = get_document_parser()
        tree = benchmark(parser.parse, processed)
        assert tree is not None

    def test_isolated_transformer_stage(self, benchmark) -> None:
        corpus = build_repo_corpus()
        source = (
            corpus.get("repo_changelog")
            or build_scaling_corpus()["many_paragraphs_200B"][2]
        )
        processed = Preprocessor(None, strict=True).process(source)
        tree = get_document_parser().parse(processed)
        doc = benchmark(lambda: AsciiDocTransformer(strict=True).transform(tree))
        assert doc is not None

    @pytest.mark.parametrize(
        "inline_case",
        list(build_inline_corpus().keys()),
    )
    def test_parse_inlines(self, benchmark, inline_case: str) -> None:
        text = build_inline_corpus()[inline_case]
        get_inline_parser()
        nodes = benchmark(parse_inlines, text)
        assert isinstance(nodes, list)
