"""Tripwire and safeguard tests for _optimize_earley_parser."""

from __future__ import annotations

import warnings

import pytest

from asciidoctrine.lark_parser import (
    _optimize_earley_parser,
    _regex_first_chars,
    clear_parser_cache,
    get_document_parser,
    get_inline_parser,
    parse_to_ast,
)


def test_earley_optimization_tripwire_active_and_no_fallback_warnings() -> None:
    """Tripwire: fail CI if Lark/Python changes silently disable Earley optimization or FIRST1."""
    clear_parser_cache()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        doc_parser = get_document_parser()
        inline_parser = get_inline_parser()

    runtime_warnings = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert not runtime_warnings, (
        f"Unexpected Earley fallback warning(s): {[str(w.message) for w in runtime_warnings]}"
    )

    doc_impl = doc_parser.parser.parser
    inline_impl = inline_parser.parser.parser

    assert getattr(doc_impl, "_asciidoctrine_optimized", False) is True
    assert getattr(inline_impl, "_asciidoctrine_optimized", False) is True

    ast = parse_to_ast("= Title\n\nA paragraph with *bold* and `code`.\n")
    assert ast is not None
    assert getattr(doc_impl, "_asciidoctrine_lookahead_hits", 0) > 0
    assert getattr(inline_impl, "_asciidoctrine_lookahead_hits", 0) > 0


def test_regex_first_chars_tripwire() -> None:
    """Tripwire: ensure CPython regex parser still resolves static FIRST1 sets."""
    assert _regex_first_chars(r"https?://") == {"h"}
    assert _regex_first_chars(r"[*_`]") == {"*", "_", "`"}
    assert _regex_first_chars(r"foo|bar") == {"f", "b"}


def test_earley_optimization_env_kill_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    """ASCIIDOCTRINE_NO_EARLEY_OPT=1 disables optimization cleanly while preserving AST parity."""
    sample = "= Title\n\nHello *world* and `code`.\n"

    clear_parser_cache()
    ast_opt = parse_to_ast(sample)

    monkeypatch.setenv("ASCIIDOCTRINE_NO_EARLEY_OPT", "1")
    clear_parser_cache()
    try:
        doc_parser = get_document_parser()
        inline_parser = get_inline_parser()
        assert (
            getattr(doc_parser.parser.parser, "_asciidoctrine_optimized", False)
            is False
        )
        assert (
            getattr(inline_parser.parser.parser, "_asciidoctrine_optimized", False)
            is False
        )

        ast_stock = parse_to_ast(sample)
        assert ast_stock.to_dict() == ast_opt.to_dict()
    finally:
        monkeypatch.delenv("ASCIIDOCTRINE_NO_EARLEY_OPT", raising=False)
        clear_parser_cache()


def test_earley_capability_mismatch_warns_and_falls_back() -> None:
    """Incompatible predict_and_complete signature emits RuntimeWarning and skips patching."""

    class _FakeSymbolNode:
        def add_family(self, *args, **kwargs):
            pass

        def add_path(self, *args, **kwargs):
            pass

    class _FakeParserImpl:
        predictions = {}
        TERMINALS = {}
        NON_TERMINALS = {}
        SymbolNode = _FakeSymbolNode

        def _parse(self, *args, **kwargs):
            return None

        # Wrong arity (2 instead of 5)
        def predict_and_complete(self, i, to_scan):
            return None

    class _FakeFrontend:
        parser = _FakeParserImpl()

    class _FakeLark:
        parser = _FakeFrontend()

    fake = _FakeLark()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _optimize_earley_parser(fake)  # type: ignore[arg-type]

    assert getattr(fake.parser.parser, "_asciidoctrine_optimized", False) is False
    assert any(
        issubclass(w.category, RuntimeWarning)
        and "Lark incompatibility" in str(w.message)
        for w in caught
    )
