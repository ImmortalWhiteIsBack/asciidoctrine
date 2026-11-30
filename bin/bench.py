#!/usr/bin/env python3
"""Stage-split benchmark, Earley chart profiler, and apples-to-apples comparator for AsciiDoctrine."""

from __future__ import annotations

import argparse
import gc
import json
import math
import statistics
import sys
import time
import tracemalloc
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from asciidoctrine.lark_parser import (  # noqa: E402
    AsciiDocTransformer,
    ASTSyntaxAuditor,
    clear_parser_cache,
    get_document_parser,
    get_inline_parser,
    parse_inlines,
    resolve_list_continuations,
)
from asciidoctrine.preprocessor import Preprocessor  # noqa: E402

QUICK_CASES = {
    "repo_sample",
    "repo_readme",
    "single_paragraph_40L",
    "many_paragraphs_100B",
    "long_ulist_50K",
    "long_dlist_25K",
    "prose_plain_80B",
    "prose_inline_dense_80B",
    "large_table_50R",
}

STANDARD_SCALING_CASES = {
    "single_paragraph_20L",
    "single_paragraph_80L",
    "many_paragraphs_50B",
    "many_paragraphs_200B",
    "long_ulist_25K",
    "long_ulist_100K",
    "long_dlist_25K",
    "long_dlist_50K",
    "prose_plain_40B",
    "prose_plain_160B",
    "prose_inline_dense_40B",
    "prose_inline_dense_160B",
    "large_table_25R",
    "large_table_100R",
}

# Known to trigger MemoryError on unoptimized grammar.lark; enabled via --heavy
HEAVY_SCALING_CASES = {
    "long_dlist_200K",
}


@dataclass
class EarleyProbeStats:
    active_columns: int = 0
    max_column_items: int = 0
    cumulative_items: int = 0
    cumulative_to_scan: int = 0
    leo_transitives: int = 0
    max_sppf_cached_nodes: int = 0


@contextmanager
def probe_earley_chart(lark_instance: Any):
    """Instruments Lark's Earley/XEarley engine without modifying upstream Lark."""
    engine = lark_instance.parser.parser
    orig_pac = engine.predict_and_complete
    stats = EarleyProbeStats()

    def wrapped_pac(
        i: int,
        to_scan: Any,
        columns: Any,
        transitives: Any,
        *rest: Any,
        **kwargs: Any,
    ) -> Any:
        res = orig_pac(i, to_scan, columns, transitives, *rest, **kwargs)
        col_items = len(columns[i])
        scan_set = res if res is not None else to_scan
        if col_items > 0:
            stats.active_columns += 1
        stats.cumulative_items += col_items
        if col_items > stats.max_column_items:
            stats.max_column_items = col_items
        if hasattr(scan_set, "__len__"):
            stats.cumulative_to_scan += len(scan_set)
        if isinstance(transitives, dict):
            if i in transitives:
                stats.leo_transitives += len(transitives[i])
        elif i < len(transitives):
            stats.leo_transitives += len(transitives[i])
        node_cache = (
            rest[1]
            if len(rest) > 1 and isinstance(rest[1], dict)
            else (rest[0] if rest and isinstance(rest[0], dict) else None)
        )
        if node_cache is not None:
            cache_len = len(node_cache)
            if cache_len > stats.max_sppf_cached_nodes:
                stats.max_sppf_cached_nodes = cache_len
        return res

    engine.predict_and_complete = wrapped_pac
    try:
        yield stats
    finally:
        engine.predict_and_complete = orig_pac


def build_repo_corpus(
    root: Path = REPO_ROOT, *, include_heavy: bool = False
) -> dict[str, str]:
    """Loads real repository .adoc fixtures and optional multi-doc concatenations."""
    candidates = {
        "repo_sample": root / "examples" / "sample_doc.adoc",
        "repo_complex_lists": root / "examples" / "complex_lists.adoc",
        "repo_readme": root / "README.adoc",
        "repo_docs_index": root / "docs" / "index.adoc",
        "repo_docs_arch": root / "docs" / "architecture.adoc",
        "repo_docs_matrix": root / "docs" / "feature-matrix.adoc",
        "repo_changelog": root / "CHANGELOG.adoc",
    }
    corpus: dict[str, str] = {}
    for name, path in candidates.items():
        if path.exists():
            corpus[name] = path.read_text(encoding="utf-8")

    large_parts = [
        corpus[k]
        for k in (
            "repo_changelog",
            "repo_docs_matrix",
            "repo_docs_arch",
            "repo_docs_index",
        )
        if k in corpus
    ]
    if large_parts and include_heavy:
        base_bundle = "\n\n".join(large_parts)
        corpus["repo_bundle_1x"] = base_bundle
        corpus["repo_bundle_2x"] = "\n\n== Bundle Part\n\n".join([base_bundle] * 2)
        corpus["repo_bundle_6x"] = "\n\n== Bundle Part\n\n".join([base_bundle] * 6)

    return corpus


def build_scaling_corpus(
    *, include_heavy: bool = False
) -> dict[str, tuple[str, int, str]]:
    """
    Returns {case_name: (family, scale_n, adoc_source)} across 1x/2x/4x/8x sizes
    with consistent case IDs for exact apples-to-apples comparisons.
    """
    cases: dict[str, tuple[str, int, str]] = {}

    for lines in (20, 40, 80, 160):
        body = "\n".join(
            f"Line {i} contains plain ASCII prose words for paragraph continuation testing."
            for i in range(lines)
        )
        cases[f"single_paragraph_{lines}L"] = (
            "single_paragraph",
            lines,
            f"= Title\n\n{body}\n",
        )

    for blocks in (50, 100, 200, 400):
        para = (
            "First sentence of a standard documentation paragraph with plain words.\n"
            "Second sentence continuing the same block without inline formatting.\n"
            "Third sentence closing the paragraph cleanly."
        )
        body = "\n\n".join([para] * blocks)
        cases[f"many_paragraphs_{blocks}B"] = (
            "many_paragraphs",
            blocks,
            f"= Title\n\n{body}\n",
        )

    for items in (25, 50, 100, 200):
        body = "\n".join(
            f"* List item number {i} describing a configuration setting or parser rule."
            for i in range(items)
        )
        cases[f"long_ulist_{items}K"] = ("long_ulist", items, f"= Title\n\n{body}\n")

    for items in (25, 50, 100, 200):
        name = f"long_dlist_{items}K"
        if name in HEAVY_SCALING_CASES and not include_heavy:
            continue
        body = "\n".join(
            f"Term {i}:: Description text explaining the semantics of term {i} in detail."
            for i in range(items)
        )
        cases[name] = ("long_dlist", items, f"= Title\n\n{body}\n")

    for lines in (40, 80, 160, 320):
        plain = "\n\n".join(
            [
                f"Paragraph {i} exercises plain alphabetic tokenization across multiple words."
                for i in range(lines)
            ]
        )
        dense = "\n\n".join(
            [
                f"Paragraph {i} has *bold*, _italic_, `mono`, `a * b` stray stars, "
                f"https://example.org/doc/{i}[link], and a note.footnote:[fn {i}]."
                for i in range(lines)
            ]
        )
        cases[f"prose_plain_{lines}B"] = ("prose_plain", lines, f"= Title\n\n{plain}\n")
        cases[f"prose_inline_dense_{lines}B"] = (
            "prose_inline_dense",
            lines,
            f"= Title\n\n{dense}\n",
        )

    for rows in (25, 50, 100, 200):
        row_text = "\n".join(
            f"| Cell {r}-1 | Cell {r}-2 with prose | 2+| Spanned cell {r}-3"
            for r in range(rows)
        )
        cases[f"large_table_{rows}R"] = (
            "large_table",
            rows,
            f'= Title\n\n[cols="1,1,1,1"]\n|===\n{row_text}\n|===\n',
        )

    return cases


def build_inline_corpus() -> dict[str, str]:
    """Isolated inline strings for benchmarking parse_inlines (start='text_content')."""
    return {
        "inline_plain_short": "Plain sentence without any inline markup delimiters at all.",
        "inline_plain_long": " ".join(
            ["Plain prose word sequence for baseline scanning."] * 25
        ),
        "inline_formatted": (
            "Text with *constrained bold*, **unconstrained**bold, _italic_, "
            "`monospace {attr}`, #marked#, ^sup^, and ~sub~ spans."
        ),
        "inline_unmatched_delims": (
            "Expression 2 * 3 * 4 with snake_case_ident and a_b_c plus `single backtick "
            "and #hash without closing markers across a long line."
        ),
        "inline_macros_and_uris": (
            "See https://asciidoc.org/docs[AsciiDoc Docs], mailto:dev@example.org[email], "
            "image:icons/note.png[Note], xref:arch.adoc#earley[Earley], and "
            "statement.footnote:[Nested *bold* footnote text]."
        ),
    }


def _normalize_source(source: str) -> str:
    norm = source.replace("\r\n", "\n").replace("\r", "\n")
    if norm and not norm.endswith("\n"):
        norm += "\n"
    return norm


def benchmark_cold_compile() -> dict[str, float]:
    """Measures cold Lark Earley grammar compilation for document and inline parsers."""
    clear_parser_cache()
    t0 = time.perf_counter()
    get_document_parser()
    t1 = time.perf_counter()
    get_inline_parser()
    t2 = time.perf_counter()
    return {
        "doc_grammar_compile_ms": round((t1 - t0) * 1000, 2),
        "inline_grammar_compile_ms": round((t2 - t1) * 1000, 2),
    }


def measure_document_case(
    name: str,
    source: str,
    *,
    warmup: int = 0,
    rounds: int = 1,
    check_gc: bool = False,
    measure_heap: bool = False,
    family: str | None = None,
    scale_n: int | None = None,
) -> dict[str, Any]:
    """Runs timed stage splits, optional GC/heap checks, and deterministic Earley chart counters."""
    norm = _normalize_source(source)
    parser = get_document_parser()

    for _ in range(warmup):
        pre = Preprocessor(None, strict=True)
        processed = pre.process(norm)
        tree = parser.parse(processed)
        doc = AsciiDocTransformer(strict=True).transform(tree)
        doc.blocks = resolve_list_continuations(doc.blocks)
        ASTSyntaxAuditor(processed.splitlines(), line_map=pre.line_map).visit(doc)

    t_pre: list[float] = []
    t_parse: list[float] = []
    t_parse_nogc: list[float] = []
    t_transform: list[float] = []
    t_post: list[float] = []
    gen2_runs = 0

    for _ in range(rounds):
        gc.collect()
        g2_start = gc.get_stats()[2]["collections"]

        s0 = time.perf_counter()
        pre = Preprocessor(None, strict=True)
        processed = pre.process(norm)
        s1 = time.perf_counter()

        tree = parser.parse(processed)
        s2 = time.perf_counter()

        doc = AsciiDocTransformer(strict=True).transform(tree)
        s3 = time.perf_counter()

        doc.blocks = resolve_list_continuations(doc.blocks)
        ASTSyntaxAuditor(processed.splitlines(), line_map=pre.line_map).visit(doc)
        s4 = time.perf_counter()

        g2_end = gc.get_stats()[2]["collections"]
        gen2_runs = max(gen2_runs, g2_end - g2_start)

        t_pre.append((s1 - s0) * 1000)
        t_parse.append((s2 - s1) * 1000)
        t_transform.append((s3 - s2) * 1000)
        t_post.append((s4 - s3) * 1000)

        del tree, doc
        if check_gc:
            gc.collect()
            was_gc = gc.isenabled()
            if was_gc:
                gc.disable()
            try:
                ng0 = time.perf_counter()
                tree_ng = parser.parse(processed)
                ng1 = time.perf_counter()
            finally:
                if was_gc:
                    gc.enable()
            del tree_ng
            t_parse_nogc.append((ng1 - ng0) * 1000)

    pre_probe = Preprocessor(None, strict=True)
    processed_probe = pre_probe.process(norm)
    with probe_earley_chart(parser) as chart_stats:
        tree_probe = parser.parse(processed_probe)
    del tree_probe

    peak_heap_mb: float | None = None
    if measure_heap:
        gc.collect()
        tracemalloc.start()
        tree_mem = parser.parse(processed_probe)
        doc_mem = AsciiDocTransformer(strict=True).transform(tree_mem)
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        del tree_mem, doc_mem
        peak_heap_mb = round(peak_bytes / (1024 * 1024), 2)

    med_pre = statistics.median(t_pre)
    med_parse = statistics.median(t_parse)
    med_parse_nogc = statistics.median(t_parse_nogc) if t_parse_nogc else med_parse
    med_transform = statistics.median(t_transform)
    med_post = statistics.median(t_post)
    med_total = med_pre + med_parse + med_transform + med_post
    size_kb = len(norm.encode("utf-8")) / 1024.0
    throughput_kbps = (size_kb / (med_total / 1000.0)) if med_total > 0 else 0.0

    return {
        "name": name,
        "family": family,
        "scale_n": scale_n,
        "bytes": len(norm.encode("utf-8")),
        "lines": norm.count("\n"),
        "preprocess_ms": round(med_pre, 2),
        "lark_parse_ms": round(med_parse, 2),
        "lark_parse_nogc_ms": round(med_parse_nogc, 2),
        "gc_overhead_pct": round(
            max(0.0, (med_parse - med_parse_nogc) / med_parse * 100.0)
            if (check_gc and med_parse > 0)
            else 0.0,
            1,
        ),
        "transform_ms": round(med_transform, 2),
        "post_audit_ms": round(med_post, 2),
        "total_ms": round(med_total, 2),
        "throughput_kbps": round(throughput_kbps, 1),
        "gen2_gc_runs": gen2_runs,
        "peak_heap_mb": peak_heap_mb,
        "earley": asdict(chart_stats),
    }


def measure_inline_case(
    name: str, text: str, *, warmup: int = 2, rounds: int = 10
) -> dict[str, Any]:
    parser = get_inline_parser()
    for _ in range(warmup):
        parse_inlines(text)

    samples_us: list[float] = []
    for _ in range(rounds):
        t0 = time.perf_counter()
        parse_inlines(text)
        t1 = time.perf_counter()
        samples_us.append((t1 - t0) * 1_000_000)

    with probe_earley_chart(parser) as chart_stats:
        parser.parse(text)

    return {
        "name": name,
        "chars": len(text),
        "median_us": round(statistics.median(samples_us), 1),
        "earley": asdict(chart_stats),
    }


def compute_scaling_exponents(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_family: dict[str, list[dict[str, Any]]] = {}
    for r in results:
        if r.get("family") and r.get("scale_n"):
            by_family.setdefault(r["family"], []).append(r)

    summaries: list[dict[str, Any]] = []
    for family, items in by_family.items():
        items.sort(key=lambda x: x["scale_n"])
        if len(items) < 2:
            continue
        first, last = items[0], items[-1]
        n1, n2 = first["scale_n"], last["scale_n"]
        t1, t2 = max(first["lark_parse_ms"], 1e-6), max(last["lark_parse_ms"], 1e-6)
        c1 = max(first["earley"]["cumulative_items"], 1)
        c2 = max(last["earley"]["cumulative_items"], 1)
        time_alpha = math.log(t2 / t1) / math.log(n2 / n1)
        items_alpha = math.log(c2 / c1) / math.log(n2 / n1)
        summaries.append(
            {
                "family": family,
                "n_range": f"{n1} -> {n2}",
                "parse_ms_range": f"{first['lark_parse_ms']:.1f} -> {last['lark_parse_ms']:.1f}",
                "time_alpha": round(time_alpha, 2),
                "items_alpha": round(items_alpha, 2),
                "superlinear": time_alpha > 1.35 or items_alpha > 1.25,
            }
        )
    return summaries


def print_report(
    compile_stats: dict[str, float] | None,
    doc_results: list[dict[str, Any]],
    scaling_summary: list[dict[str, Any]],
    inline_results: list[dict[str, Any]],
) -> None:
    if compile_stats:
        print("\n=== Cold Grammar Compilation ===")
        print(
            f"Document grammar: {compile_stats['doc_grammar_compile_ms']:.2f} ms | "
            f"Inline grammar: {compile_stats['inline_grammar_compile_ms']:.2f} ms"
        )

    if doc_results:
        print("\n=== Document Stage Breakdown & Earley Chart Metrics ===")
        header = (
            f"{'Case':<26} {'KB':>6} {'Pre':>6} {'Parse':>8} {'NoGC':>8} {'GC%':>5} "
            f"{'Xform':>7} {'Post':>6} {'Total':>8} {'KB/s':>7} {'Cols':>7} {'Items':>9} {'SPPF':>8}"
        )
        print(header)
        print("-" * len(header))
        for r in doc_results:
            e = r["earley"]
            print(
                f"{r['name']:<26} {r['bytes'] / 1024:>6.1f} "
                f"{r['preprocess_ms']:>6.1f} {r['lark_parse_ms']:>8.1f} "
                f"{r['lark_parse_nogc_ms']:>8.1f} {r['gc_overhead_pct']:>4.0f}% "
                f"{r['transform_ms']:>7.1f} {r['post_audit_ms']:>6.1f} "
                f"{r['total_ms']:>8.1f} {r['throughput_kbps']:>7.1f} "
                f"{e['active_columns']:>7d} {e['cumulative_items']:>9d} "
                f"{e['max_sppf_cached_nodes']:>8d}"
            )

    if scaling_summary:
        print("\n=== Empirical Asymptotic Scaling Exponents (T(N) ~ N^alpha) ===")
        s_hdr = f"{'Family':<22} {'N Range':<12} {'Parse ms':<20} {'Time alpha':>10} {'Items alpha':>11} {'Status':<12}"
        print(s_hdr)
        print("-" * len(s_hdr))
        for s in scaling_summary:
            flag = "QUADRATIC!" if s["superlinear"] else "linear"
            print(
                f"{s['family']:<22} {s['n_range']:<12} {s['parse_ms_range']:<20} "
                f"{s['time_alpha']:>10.2f} {s['items_alpha']:>11.2f} {flag:<12}"
            )

    if inline_results:
        print("\n=== Standalone parse_inlines() Benchmarks ===")
        i_hdr = f"{'Case':<26} {'Chars':>6} {'Median us':>10} {'Cols':>6} {'Items':>8} {'SPPF':>7}"
        print(i_hdr)
        print("-" * len(i_hdr))
        for r in inline_results:
            e = r["earley"]
            print(
                f"{r['name']:<26} {r['chars']:>6d} {r['median_us']:>10.1f} "
                f"{e['active_columns']:>6d} {e['cumulative_items']:>8d} "
                f"{e['max_sppf_cached_nodes']:>7d}"
            )


def _fmt_speedup(base_val: float, curr_val: float) -> str:
    if curr_val <= 0:
        return "inf"
    ratio = base_val / curr_val
    return f"{ratio:.2f}x"


def _fmt_pct_delta(base_val: float, curr_val: float) -> str:
    if base_val <= 0:
        return "n/a"
    pct = (curr_val - base_val) / base_val * 100.0
    return f"{pct:+.1f}%"


def print_comparison(
    base_payload: dict[str, Any], curr_payload: dict[str, Any]
) -> None:
    """Prints an apples-to-apples diff between a saved baseline JSON and a candidate run."""
    base_docs = {d["name"]: d for d in base_payload.get("documents", [])}
    curr_docs = curr_payload.get("documents", [])
    matched_docs = [
        (base_docs[c["name"]], c) for c in curr_docs if c["name"] in base_docs
    ]

    if matched_docs:
        print("\n=== Apples-to-Apples Document Comparison (Baseline vs Current) ===")
        hdr = (
            f"{'Case':<26} {'BaseParse':>9} {'CurrParse':>9} {'ParseSpd':>8} "
            f"{'BaseTot':>9} {'CurrTot':>9} {'TotSpd':>7} {'BaseKB/s':>8} {'CurrKB/s':>8} {'ItemsDelta':>10}"
        )
        print(hdr)
        print("-" * len(hdr))
        parse_speedups: list[float] = []
        total_speedups: list[float] = []
        for b, c in matched_docs:
            bp, cp = b["lark_parse_ms"], c["lark_parse_ms"]
            bt, ct = b["total_ms"], c["total_ms"]
            bi = b["earley"]["cumulative_items"]
            ci = c["earley"]["cumulative_items"]
            if cp > 0:
                parse_speedups.append(bp / cp)
            if ct > 0:
                total_speedups.append(bt / ct)
            print(
                f"{c['name']:<26} {bp:>9.1f} {cp:>9.1f} {_fmt_speedup(bp, cp):>8} "
                f"{bt:>9.1f} {ct:>9.1f} {_fmt_speedup(bt, ct):>7} "
                f"{b['throughput_kbps']:>8.1f} {c['throughput_kbps']:>8.1f} "
                f"{_fmt_pct_delta(bi, ci):>10}"
            )
        if parse_speedups and total_speedups:
            geo_parse = math.exp(
                sum(math.log(max(x, 1e-6)) for x in parse_speedups)
                / len(parse_speedups)
            )
            geo_total = math.exp(
                sum(math.log(max(x, 1e-6)) for x in total_speedups)
                / len(total_speedups)
            )
            print("-" * len(hdr))
            print(
                f"Geometric mean across {len(matched_docs)} matched docs: "
                f"Parse speedup = {geo_parse:.2f}x | End-to-end speedup = {geo_total:.2f}x"
            )

    base_scale = {s["family"]: s for s in base_payload.get("scaling", [])}
    curr_scale = curr_payload.get("scaling", [])
    matched_scale = [
        (base_scale[s["family"]], s) for s in curr_scale if s["family"] in base_scale
    ]
    if matched_scale:
        print(
            "\n=== Scaling Exponent Comparison (alpha: ~2.0 quadratic -> ~1.0 linear) ==="
        )
        s_hdr = f"{'Family':<22} {'Base Time alpha':>15} {'Curr Time alpha':>15} {'Base Items alpha':>16} {'Curr Items alpha':>16}"
        print(s_hdr)
        print("-" * len(s_hdr))
        for b, c in matched_scale:
            print(
                f"{c['family']:<22} {b['time_alpha']:>15.2f} {c['time_alpha']:>15.2f} "
                f"{b['items_alpha']:>16.2f} {c['items_alpha']:>16.2f}"
            )

    base_inl = {i["name"]: i for i in base_payload.get("inlines", [])}
    curr_inl = curr_payload.get("inlines", [])
    matched_inl = [(base_inl[i["name"]], i) for i in curr_inl if i["name"] in base_inl]
    if matched_inl:
        print("\n=== Inline Parser Comparison (Baseline vs Current) ===")
        i_hdr = f"{'Case':<26} {'Base us':>9} {'Curr us':>9} {'Speedup':>8} {'ItemsDelta':>10}"
        print(i_hdr)
        print("-" * len(i_hdr))
        for b, c in matched_inl:
            bu, cu = b["median_us"], c["median_us"]
            bi, ci = b["earley"]["cumulative_items"], c["earley"]["cumulative_items"]
            print(
                f"{c['name']:<26} {bu:>9.1f} {cu:>9.1f} {_fmt_speedup(bu, cu):>8} "
                f"{_fmt_pct_delta(bi, ci):>10}"
            )


def _write_json_checkpoint(
    path: Path | None,
    compile_stats: dict[str, float] | None,
    doc_results: list[dict[str, Any]],
    inline_results: list[dict[str, Any]],
) -> dict[str, Any]:
    payload = {
        "compile": compile_stats,
        "documents": doc_results,
        "scaling": compute_scaling_exponents(doc_results),
        "inlines": inline_results,
    }
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _include_case(
    name: str, is_scaling: bool, tier: str, case_filter: str | None
) -> bool:
    if case_filter and case_filter not in name:
        return False
    if tier == "quick":
        return name in QUICK_CASES
    if tier == "standard":
        return (not is_scaling) or (name in STANDARD_SCALING_CASES)
    return True


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Benchmark & profile AsciiDoctrine Earley parsing."
    )
    ap.add_argument(
        "--suite", choices=("all", "repo", "scaling", "inlines"), default="all"
    )
    ap.add_argument(
        "--tier",
        choices=("quick", "standard", "full"),
        default="full",
        help="Subset preset using identical case IDs for fast apples-to-apples checks.",
    )
    ap.add_argument(
        "--case", type=str, default=None, help="Substring filter for case names."
    )
    ap.add_argument("--warmup", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument(
        "--heavy",
        action="store_true",
        help="Include long_dlist_200K and ~95-570 KB multi-doc bundles.",
    )
    ap.add_argument(
        "--check-gc",
        action="store_true",
        help="Run extra GC-disabled pass to measure Gen-2 GC share.",
    )
    ap.add_argument(
        "--cold-compile", action="store_true", help="Measure cold Lark grammar build."
    )
    ap.add_argument(
        "--tracemalloc", action="store_true", help="Measure peak Python heap MB."
    )
    ap.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Write JSON report (checkpointed per case).",
    )
    ap.add_argument(
        "--resume", action="store_true", help="Skip cases already saved in --json-out."
    )
    ap.add_argument(
        "--compare",
        type=Path,
        default=None,
        help="Compare run results against a baseline JSON.",
    )
    ap.add_argument(
        "--diff-only",
        nargs=2,
        type=Path,
        metavar=("BASELINE_JSON", "CANDIDATE_JSON"),
        help="Compare two existing benchmark JSON files without running benchmarks.",
    )
    args = ap.parse_args()

    if args.diff_only:
        base_payload = json.loads(args.diff_only[0].read_text(encoding="utf-8"))
        curr_payload = json.loads(args.diff_only[1].read_text(encoding="utf-8"))
        print_comparison(base_payload, curr_payload)
        return

    existing_docs: dict[str, dict[str, Any]] = {}
    existing_inlines: dict[str, dict[str, Any]] = {}
    if args.resume and args.json_out and args.json_out.exists():
        saved = json.loads(args.json_out.read_text(encoding="utf-8"))
        existing_docs = {d["name"]: d for d in saved.get("documents", [])}
        existing_inlines = {i["name"]: i for i in saved.get("inlines", [])}

    compile_stats = None
    if args.cold_compile:
        print(
            "[compile] Measuring cold Lark grammar compilation...",
            file=sys.stderr,
            flush=True,
        )
        compile_stats = benchmark_cold_compile()

    doc_cases: list[tuple[str, str, str | None, int | None]] = []
    if args.suite in ("all", "repo"):
        for name, text in build_repo_corpus(include_heavy=args.heavy).items():
            if _include_case(name, False, args.tier, args.case):
                doc_cases.append((name, text, None, None))

    if args.suite in ("all", "scaling"):
        for name, (family, scale_n, text) in build_scaling_corpus(
            include_heavy=args.heavy
        ).items():
            if _include_case(name, True, args.tier, args.case):
                doc_cases.append((name, text, family, scale_n))

    doc_results: list[dict[str, Any]] = []
    inline_results: list[dict[str, Any]] = []

    for idx, (name, text, family, scale_n) in enumerate(doc_cases, start=1):
        if name in existing_docs:
            res = existing_docs[name]
            doc_results.append(res)
            print(
                f"[{idx}/{len(doc_cases)}] {name} (resumed)",
                file=sys.stderr,
                flush=True,
            )
            continue

        kb = len(text.encode("utf-8")) / 1024.0
        print(
            f"[{idx}/{len(doc_cases)}] {name} ({kb:.1f} KB)...",
            end=" ",
            file=sys.stderr,
            flush=True,
        )
        t_case = time.perf_counter()
        res = measure_document_case(
            name,
            text,
            warmup=args.warmup,
            rounds=args.rounds,
            check_gc=args.check_gc,
            measure_heap=args.tracemalloc,
            family=family,
            scale_n=scale_n,
        )
        doc_results.append(res)
        _write_json_checkpoint(
            args.json_out, compile_stats, doc_results, inline_results
        )
        print(
            f"done in {time.perf_counter() - t_case:.2f}s | "
            f"parse={res['lark_parse_ms']:.1f}ms | "
            f"{res['throughput_kbps']:.1f} KB/s | "
            f"items={res['earley']['cumulative_items']:,}",
            file=sys.stderr,
            flush=True,
        )

    if args.suite in ("all", "inlines"):
        for name, text in build_inline_corpus().items():
            if args.case and args.case not in name:
                continue
            if name in existing_inlines:
                inline_results.append(existing_inlines[name])
            else:
                inline_results.append(measure_inline_case(name, text))
        _write_json_checkpoint(
            args.json_out, compile_stats, doc_results, inline_results
        )

    curr_payload = _write_json_checkpoint(
        args.json_out, compile_stats, doc_results, inline_results
    )
    print_report(compile_stats, doc_results, curr_payload["scaling"], inline_results)

    if args.compare:
        base_payload = json.loads(args.compare.read_text(encoding="utf-8"))
        print_comparison(base_payload, curr_payload)

    if args.json_out:
        print(f"\nSaved report JSON to {args.json_out}")


if __name__ == "__main__":
    main()
