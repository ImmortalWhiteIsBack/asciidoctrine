import copy
import functools
import inspect
import os
import re
import tempfile
import warnings
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, cast

import platformdirs
from lark import Discard, Lark, Token, Transformer, v_args
from lark.exceptions import UnexpectedInput, VisitError
from lark.parsers.earley_common import Item

from .attributes import resolve_node_to_string
from .loader import FileProvider
from .nodes import (
    Admonition,
    AttributeEntry,
    Audio,
    Author,
    BlockNode,
    Collapsible,
    DescriptionList,
    DescriptionListItem,
    DiscreteHeading,
    Document,
    Example,
    Header,
    Image,
    Include,
    List,
    ListItem,
    Node,
    NodeVisitor,
    Open,
    PageBreak,
    Paragraph,
    Passthrough,
    Quote,
    Revision,
    Section,
    Stem,
    Table,
    TableCell,
    TableRow,
    Text,
    ThematicBreak,
    Title,
    Toc,
    Verse,
    Video,
)
from .preprocessor import Preprocessor
from .transformers.base_transformer import LocationDict
from .transformers.block_transformer import BlockTransformer
from .transformers.inline_transformer import InlineTransformer

_INLINE_FAST_PATH_STOP_CHARS = frozenset("*_`#[]{}<>:+~^\\\"'()@\n\r")
_INLINE_TRIGGER_RE = re.compile(
    r"[*_`#\[\]{}<>~^\\\n\r]"
    r'|"`|`"' + r"|\'`|`\'"
    r"|\(\(|\)\)| \+$|\+\+\+"
    r"|[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,5}"
    r"|(?:footnote|footnoteref|indexterm|image|icon|link|anchor|xref|menu|kbd|btn|stem|asciimath|latexmath|pass|mailto|data|tel|sms):"
    r"|(?:https?|ftps?|file|ircs?|wss?|git|ssh)://"
)

_BLOCK_DROP_INLINE_TERMINALS = frozenset(
    {
        "WORD_WITH_UNDERSCORE",
        "OPEN_UNDERSCORE",
        "CLOSE_UNDERSCORE",
        "OPEN_BACKTICK",
        "CLOSE_BACKTICK",
        "LBRACE",
        "RBRACE",
        "EQUALS",
        "BACKTICK",
        "ASTERISK",
        "UNDERSCORE",
        "CIRCUMFLEX",
        "TILDE",
        "HASH",
        "LT",
        "GT",
        "PLUS",
        "INLINE_BREAK",
        "LPAR",
        "RPAR",
        "PASS_MACRO_CONTENT",
        "PASS_TRIPLE_CONTENT",
        "FN_ID",
    }
)


def _build_block_grammar(full_grammar: str) -> str:
    """Derives the Pass-1 block-only Earley grammar from grammar.lark."""
    block_part, rest = full_grammar.split("// --- Inline Elements ---", 1)
    _, terminals_part = rest.split("// --- Terminals ---", 1)
    kept_term_lines = [
        line
        for line in terminals_part.splitlines()
        if not (
            (m := re.match(r"^([A-Z_][A-Z0-9_]*)(?:\.-?\d+)?:", line))
            and m.group(1) in _BLOCK_DROP_INLINE_TERMINALS
        )
    ]
    block_part = re.sub(
        r"(dlist_term_(\d+)\.12:\s+)text_content(\s+DLIST_MARKER_\2)",
        r"\1dlist_text_\2\3",
        block_part,
    )
    return (
        block_part
        + r"""
block_macro.50: WORD "::" MACRO_TARGET [LSQB] [ATTR_LIST_CONTENT] [RSQB] _NEWLINE
              | WORD "::" LSQB [ATTR_LIST_CONTENT] RSQB _NEWLINE
MACRO_TARGET: /[^:\[\n ][^\[\n ]*/
text_content: RAW_LINE
dlist_text_2: DLIST_TERM_TEXT_2 -> text_content
dlist_text_3: DLIST_TERM_TEXT_3 -> text_content
dlist_text_4: DLIST_TERM_TEXT_4 -> text_content
dlist_text_5: DLIST_TERM_TEXT_5 -> text_content
RAW_LINE.-10: /[^\n]+/
DLIST_TERM_TEXT_2.-5: /[^\n]+?(?=[ \t]*::(?!:)(?:[ \t\n]|$))/
DLIST_TERM_TEXT_3.-5: /[^\n]+?(?=[ \t]*:::(?!:)(?:[ \t\n]|$))/
DLIST_TERM_TEXT_4.-5: /[^\n]+?(?=[ \t]*::::(?!:)(?:[ \t\n]|$))/
DLIST_TERM_TEXT_5.-5: /[^\n]+?(?=[ \t]*:::::(?!:)(?:[ \t\n]|$))/
"""
        + "\n".join(kept_term_lines)
    )


def _build_inline_grammar(full_grammar: str) -> str:
    """Derives the Pass-2 inline-only Earley grammar from grammar.lark."""
    block_part, rest = full_grammar.split("// --- Inline Elements ---", 1)
    inline_part, terminals_part = rest.split("// --- Terminals ---", 1)
    extra_block = [
        line
        for line in block_part.splitlines()
        if re.match(r"^(?:inline_attribute_list|ATTR_LIST_CONTENT)\b", line)
    ]
    inline_clean = "\n".join(
        line
        for line in inline_part.splitlines()
        if not line.startswith("block_macro")
        and not line.lstrip().startswith('| WORD "::"')
    )
    return (
        "\n".join(extra_block)
        + "\n"
        + inline_clean
        + "\n// --- Terminals ---\n"
        + terminals_part
    )


def _shift_node_locations(node: Node, line_off: int, col_off: int) -> None:
    """Shifts inline AST node locations from 1-based line-local coords to document coords."""
    loc = getattr(node, "location", None)
    if loc and len(loc) == 2:
        if "line" in loc[0]:
            loc[0]["line"] += line_off
            if loc[0]["line"] == line_off + 1 and "col" in loc[0]:
                loc[0]["col"] += col_off
        if "line" in loc[1]:
            loc[1]["line"] += line_off
            if loc[1]["line"] == line_off + 1 and "col" in loc[1]:
                loc[1]["col"] += col_off
    for attr in ("inlines", "blocks", "items", "terms", "principal"):
        val = getattr(node, attr, None)
        if isinstance(val, list):
            for child in val:
                if isinstance(child, Node):
                    _shift_node_locations(child, line_off, col_off)


def _check_unclosed_inline_footnote(
    processed_source: str,
    line_map: dict[int, tuple[str, int]],
    orig_exc: Exception,
) -> None:
    """Raises a descriptive AsciiDocSyntaxError if an unclosed inline footnote exists."""
    for raw_ln_idx, raw_line in enumerate(processed_source.splitlines(), start=1):
        line_strip = raw_line.strip()
        for fn_type in ("footnote:[", "footnoteref:["):
            if fn_type in line_strip:
                start_i = line_strip.find(fn_type)
                sub = line_strip[start_i:]
                open_cnt, closed = 0, False
                for ch in sub:
                    if ch == "[":
                        open_cnt += 1
                    elif ch == "]":
                        open_cnt -= 1
                        if open_cnt == 0:
                            closed = True
                            break
                if not closed:
                    fn_origin_file, fn_origin_line = line_map.get(
                        raw_ln_idx, (None, raw_ln_idx)
                    )
                    raise AsciiDocSyntaxError(
                        f"Syntax error: Unclosed inline footnote at line {fn_origin_line}.",
                        line=fn_origin_line,
                        column=raw_line.find(fn_type) + 1,
                        filepath=fn_origin_file,
                    ) from orig_exc


class AsciiDocSyntaxError(ValueError):
    """Raised when AsciiDoc source parsing encounters a syntax error."""

    def __init__(
        self,
        message: str,
        line: int | None = None,
        column: int | None = None,
        context: str | None = None,
        filepath: str | None = None,
    ):
        super().__init__(message)
        self.message = message
        self.line = line
        self.column = column
        self.context = context
        self.filepath = filepath

    def __str__(self) -> str:
        if self.context:
            header = (
                f"Syntax error in '{os.path.basename(self.filepath)}'"
                if self.filepath and self.filepath != "<root>"
                else "Syntax error"
            )
            location = (
                f" at line {self.line}, column {self.column}"
                if self.line is not None and self.column is not None
                else ""
            )
            return f"{header}{location}.\n{self.context}"
        else:
            return self.message


_TERMINAL_NAMES: dict[str, str] = {
    "_NEWLINE": "newline",
    "NEWLINE": "newline",
    "WHITESPACE": "whitespace",
    "_WS": "whitespace",
    "WS": "whitespace",
    "DOC_TITLE_LEAD": "document title marker (=)",
    "SECTION_TITLE_LEAD": "section title marker (=)",
    "BLOCK_TITLE_PREFIX": "block title prefix (.)",
    "ULIST_MARKER": "unordered list marker (* or -)",
    "OLIST_MARKER": "ordered list marker (1. or .)",
    "CHECKBOX": "task list checkbox",
    "DLIST_MARKER_2": ":: (description list marker)",
    "DLIST_MARKER_3": "::: (description list marker)",
    "DLIST_MARKER_4": ":::: (description list marker)",
    "DLIST_MARKER_5": "::::: (description list marker)",
    "LISTING_DELIM": "listing block delimiter (----)",
    "LITERAL_DELIM": "literal block delimiter (....)",
    "PASSTHROUGH_BLOCK_DELIM": "passthrough block delimiter (++++)",
    "TABLE_DELIM": "table delimiter (|===)",
    "TABLE_CELL": "table cell",
    "THEMATIC_BREAK_MARKER": "thematic break (' ' ' or * * * or - - -)",
    "PAGE_BREAK_MARKER": "page break (<<<)",
    "OPEN_BLOCK_DELIM": "open block delimiter (--)",
    "OPEN_BLOCK_DELIM_4": "open block delimiter (~~~~)",
    "OPEN_BLOCK_DELIM_5": "open block delimiter (~~~~~)",
    "OPEN_BLOCK_DELIM_6": "open block delimiter (~~~~~~)",
    "OPEN_BLOCK_DELIM_LONG": "open block delimiter (~~~~~~~+)",
    "QUOTE_DELIM_4": "quote delimiter (____)",
    "QUOTE_DELIM_5": "quote delimiter (_____)",
    "QUOTE_DELIM_6": "quote delimiter (______)",
    "QUOTE_DELIM_LONG": "quote delimiter (_______+)",
    "SIDEBAR_DELIM_4": "sidebar delimiter (****)",
    "SIDEBAR_DELIM_5": "sidebar delimiter (*****)",
    "SIDEBAR_DELIM_6": "sidebar delimiter (******)",
    "SIDEBAR_DELIM_LONG": "sidebar delimiter (*******+)",
    "ADMONITION_START": "admonition marker ([NOTE], [TIP], etc.)",
    "ADMONITION_TYPE": "admonition type (NOTE, TIP, etc.)",
    "ADMONITION_DELIM_4": "admonition delimiter (====)",
    "ADMONITION_DELIM_5": "admonition delimiter (=====)",
    "ADMONITION_DELIM_6": "admonition delimiter (======)",
    "ADMONITION_DELIM_LONG": "admonition delimiter (=======+)",
    "INDENTED_LITERAL_LEAD": "indented literal lead",
    "COMMENT_CONTENT": "comment content",
    "LISTING_CONTENT": "listing block content",
    "LITERAL_CONTENT": "literal block content",
    "PASSTHROUGH_CONTENT": "passthrough block content",
    "ATTR_LIST_CONTENT": "attribute list content",
    "ATTR_NAME": "attribute name",
    "FN_ID": "footnote identifier",
    "MACRO_TARGET": "macro target",
    "TARGET": "target",
    "URI": "URI",
    "EMAIL": "email address",
    "AUTHOR_SPECIAL_CHARS": "author special characters",
    "STYLE_SPEC": "style specifier",
    "HORIZ_ALIGN": "horizontal alignment",
    "VERT_ALIGN": "vertical alignment",
    "EQUALS": "=",
    "ASTERISK": "*",
    "UNDERSCORE": "_",
    "OPEN_UNDERSCORE": "_ (italic start)",
    "CLOSE_UNDERSCORE": "_ (italic end)",
    "BACKTICK": "`",
    "OPEN_BACKTICK": "` (monospace start)",
    "CLOSE_BACKTICK": "` (monospace end)",
    "CIRCUMFLEX": "^ (superscript)",
    "TILDE": "~ (subscript)",
    "HASH": "# (mark)",
    "COLON": ":",
    "LT": "<",
    "GT": ">",
    "PLUS": "+",
    "INLINE_BREAK": "inline break ( +)",
    "LSQB": "[",
    "RSQB": "]",
    "LBRACE": "{",
    "RBRACE": "}",
    "LPAR": "(",
    "RPAR": ")",
    "BANG": "!",
    "NUMBER": "number",
    "WORD": "word",
    "WORD_WITH_UNDERSCORE": "word",
    "MONOSPACE_TEXT": "monospace text",
    "UNCONSTRAINED_MONOSPACE_TEXT": "monospace text",
    "PASS_MACRO_CONTENT": "passthrough macro content",
    "PASS_TRIPLE_CONTENT": "triple-plus passthrough content",
    "IMAGE_PREFIX": "image: (inline image prefix)",
    "ICON_PREFIX": "icon: (inline icon prefix)",
    "ANCHOR_PREFIX": "anchor: (inline anchor prefix)",
    "XREF_PREFIX": "xref: (inline xref prefix)",
    "LINK_PREFIX": "link: (inline link prefix)",
    "OUTER_LISTING_START": "outer listing block start",
    "OUTER_LISTING_END": "outer listing block end",
    "OUTER_LISTING_CONTENT": "outer listing block content",
    "OUTER_LITERAL_START": "outer literal block start",
    "OUTER_LITERAL_END": "outer literal block end",
    "OUTER_LITERAL_CONTENT": "outer literal block content",
    "OUTER_PASSTHROUGH_START": "outer passthrough block start",
    "OUTER_PASSTHROUGH_END": "outer passthrough block end",
    "OUTER_PASSTHROUGH_CONTENT": "outer passthrough block content",
    "OUTER_COMMENT_START": "outer comment block start",
    "OUTER_COMMENT_END": "outer comment block end",
    "OUTER_COMMENT_CONTENT": "outer comment block content",
}


def _format_expected_terminals(e: UnexpectedInput) -> str:
    """Formats expected tokens from Lark's UnexpectedInput into human-readable descriptions."""
    raw_expected = (
        getattr(e, "expected", None)
        or getattr(e, "accepts", None)
        or getattr(e, "allowed", None)
    )
    if not raw_expected:
        return ""
    translated: list[str] = []
    for tok in raw_expected:
        tok_str = str(tok)
        if tok_str in _TERMINAL_NAMES:
            translated.append(_TERMINAL_NAMES[tok_str])
        elif not tok_str.startswith("__ANON_"):
            translated.append(tok_str)
    if not translated:
        return ""
    unique_sorted = sorted(set(translated))
    return f"Expected one of: {', '.join(unique_sorted)}"


Children = list[Any]
Transformed = Node | Any | dict[str, Any] | list[Any] | str


class AsciiDocTransformer(
    BlockTransformer, InlineTransformer, Transformer[Token, Transformed]
):
    """
    Transforms the Lark parse tree (CST) into a structured AST.
    Inherits from BlockTransformer and InlineTransformer for modularity.
    """

    # Regex to match author lines (e.g., "John Doe <john.doe@example.com>")
    AUTHOR_REGEX = re.compile(r"[\w\s]+(<.*>)?")
    # Regex to match revision lines (e.g., "v1.0, 2023-01-01")
    REVISION_REGEX = re.compile(r"(v\d+\.\d+.*)|(\d{4}-\d{2}-\d{2})")

    def __init__(
        self,
        strict: bool = True,
        grammar_file: str | None = None,
        extra_authority_schemes: tuple[str, ...] = (),
        extra_opaque_schemes: tuple[str, ...] = (),
        *args: Any,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.strict = strict
        self._grammar_file = grammar_file or DEFAULT_GRAMMAR
        self._extra_authority_schemes = extra_authority_schemes
        self._extra_opaque_schemes = extra_opaque_schemes
        self.attributes: dict[str, list[Node]] = {}

    def _parse_raw_inline_token(self, tok: Token) -> list[Node]:
        raw = str(tok.value)
        if not raw:
            return []
        has_custom = bool(self._extra_authority_schemes or self._extra_opaque_schemes)
        has_loc = (
            tok.line is not None
            and tok.column is not None
            and tok.end_line is not None
            and tok.end_column is not None
        )

        first_match = _INLINE_TRIGGER_RE.search(raw)
        if first_match is None and not (has_custom and ":" in raw):
            node = Text(raw)
            if has_loc:
                node.location = [
                    {"line": cast(int, tok.line), "col": cast(int, tok.column)},
                    {
                        "line": cast(int, tok.end_line),
                        "col": cast(int, tok.end_column) - 1,
                    },
                ]
            return [node]

        prefix = ""
        suffix = ""
        p_end = 0
        s_start = len(raw)

        if (
            first_match is not None
            and not (has_custom and ":" in raw)
            and len(raw) >= 32
        ):
            cut_p = raw.rfind(" ", 0, first_match.start())
            if cut_p >= 15:
                p_end = cut_p + 1
                prefix = raw[:p_end]

            last_end = first_match.end()
            for m in _INLINE_TRIGGER_RE.finditer(raw, last_end):
                last_end = m.end()
            cut_s = raw.find(" ", last_end)
            if cut_s != -1 and (len(raw) - cut_s) >= 16:
                s_start = cut_s
                suffix = raw[s_start:]

        middle = raw[p_end:s_start]
        parser = get_inline_parser(
            grammar_file=self._grammar_file,
            extra_authority_schemes=self._extra_authority_schemes,
            extra_opaque_schemes=self._extra_opaque_schemes,
        )
        try:
            inline_tree = parser.parse(middle)
        except UnexpectedInput as e:
            context = e.get_context(middle)
            expected_str = _format_expected_terminals(e)
            context_display = f"{context}\n{expected_str}" if expected_str else context
            err_line = (tok.line or 1) + (e.line - 1 if e.line and e.line > 0 else 0)
            err_col = (
                (tok.column or 1)
                + p_end
                + (e.column - 1 if e.column and e.column > 0 else 0)
            )
            message = (
                f"Syntax error at line {err_line}, column {err_col}.\n{context_display}"
            )
            raise AsciiDocSyntaxError(
                message, line=err_line, column=err_col, context=context_display
            ) from e

        result = self.transform(inline_tree)
        if isinstance(result, list):
            nodes = result
        elif isinstance(result, Node):
            nodes = [result]
        else:
            nodes = []

        if tok.line is not None and tok.column is not None:
            line_off = tok.line - 1
            col_off = (tok.column - 1) + p_end
            if line_off or col_off:
                for n in nodes:
                    _shift_node_locations(n, line_off, col_off)

        if prefix:
            if nodes and isinstance(nodes[0], Text):
                t_attr = "value" if hasattr(nodes[0], "value") else "text"
                setattr(nodes[0], t_attr, prefix + getattr(nodes[0], t_attr))
                if has_loc and nodes[0].location:
                    nodes[0].location[0] = {
                        "line": cast(int, tok.line),
                        "col": cast(int, tok.column),
                    }
            else:
                p_node = Text(prefix)
                if has_loc:
                    p_node.location = [
                        {"line": cast(int, tok.line), "col": cast(int, tok.column)},
                        {
                            "line": cast(int, tok.line),
                            "col": cast(int, tok.column) + p_end - 1,
                        },
                    ]
                nodes.insert(0, p_node)

        if suffix:
            if nodes and isinstance(nodes[-1], Text):
                t_attr = "value" if hasattr(nodes[-1], "value") else "text"
                setattr(nodes[-1], t_attr, getattr(nodes[-1], t_attr) + suffix)
                if has_loc and nodes[-1].location:
                    nodes[-1].location[1] = {
                        "line": cast(int, tok.end_line),
                        "col": cast(int, tok.end_column) - 1,
                    }
            else:
                s_node = Text(suffix)
                if has_loc:
                    s_node.location = [
                        {
                            "line": cast(int, tok.end_line),
                            "col": cast(int, tok.column) + s_start,
                        },
                        {
                            "line": cast(int, tok.end_line),
                            "col": cast(int, tok.end_column) - 1,
                        },
                    ]
                nodes.append(s_node)

        return nodes

    def _set_location_from_meta(self, node: Node, meta: Any) -> Node:
        """Sets the location of a node from Lark meta."""
        node.location = [
            {"line": meta.line, "col": meta.column},
            {"line": meta.end_line, "col": meta.end_column - 1},
        ]
        return node

    @v_args(meta=True)
    def document(self, meta: Any, children: Children) -> Document:
        doc = cast(Document, children[0])
        # Propagate all collected attributes (both header and body) to the Document node
        for k, v in self.attributes.items():
            if k not in doc.attributes:
                doc.attributes[k] = v
        return cast(Document, self._set_location_from_children(doc, children))

    @v_args(meta=True)
    def document_header_with_body(self, meta: Any, children: Children) -> Document:
        header = None
        blocks = []

        for i, child in enumerate(children):
            if isinstance(child, Header):
                header = child
                blocks = [c for c in children[i + 1 :] if isinstance(c, BlockNode)]
                break

        final_blocks = self._finalize_document_blocks(blocks)
        doc = Document(final_blocks)
        if header:
            doc.header = header
            doc.attributes.update(header.attributes)
            self.attributes.update(header.attributes)
        return cast(Document, self._set_location_from_children(doc, children))

    @v_args(meta=True)
    def body_only(self, meta: Any, children: Children) -> Document:
        final_blocks = self._finalize_document_blocks(children)
        doc = Document(final_blocks)
        return cast(Document, self._set_location_from_children(doc, children))

    def _finalize_document_blocks(self, blocks: list[Any]) -> list[Node]:
        block_nodes = [b for b in blocks if isinstance(b, BlockNode)]
        # 1. Merge consecutive lists of same type
        merged = self._merge_consecutive_lists(block_nodes)
        # 2. Nest sections correctly
        return self._nest_sections(merged)

    def _nest_sections(self, blocks: list[Node]) -> list[Node]:
        root: list[Node] = []
        stack: list[Section] = []
        for block in blocks:
            if isinstance(block, Section):
                while stack and stack[-1].level >= block.level:
                    stack.pop()
                if stack:
                    stack[-1].blocks.append(block)
                else:
                    root.append(block)
                stack.append(block)
            else:
                if stack:
                    stack[-1].blocks.append(block)
                else:
                    root.append(block)
        return root

    @v_args(meta=True)
    def document_header(self, meta: Any, children: Children) -> Header:
        title = children[0]
        authors = []
        revision = None

        text_lines = [c for c in children[1:] if isinstance(c, list)]

        if len(text_lines) > 0:
            line1_nodes = text_lines[0]
            author_groups = []
            current_group = []
            for node in line1_nodes:
                if isinstance(node, Text) and not node.attributes and ";" in node.value:
                    parts = node.value.split(";")
                    for i, part in enumerate(parts):
                        if part:
                            current_group.append(Text(part))
                        if i < len(parts) - 1:
                            if current_group:
                                author_groups.append(current_group)
                            current_group = []
                else:
                    current_group.append(node)
            if current_group:
                author_groups.append(current_group)

            valid_authors = []
            for group in author_groups:
                txt = "".join(
                    [getattr(n, "value", "") for n in group if hasattr(n, "value")]
                ).strip()
                if self.AUTHOR_REGEX.fullmatch(txt):
                    valid_authors.append(Author(group))

            if valid_authors:
                authors = valid_authors

        if len(text_lines) > 1:
            line2_text = "".join(
                [node.value for node in text_lines[1] if hasattr(node, "value")]
            )
            if self.REVISION_REGEX.fullmatch(line2_text.strip()):
                revision = Revision(text_lines[1])

        attributes: dict[str, Any] = {}
        for child in children:
            if isinstance(child, AttributeEntry):
                attributes[child.attribute_name] = self.attributes.get(
                    child.attribute_name, []
                )

        header = Header(
            title=title, authors=authors, revision=revision, attributes=attributes
        )
        return cast(Header, self._set_location_from_children(header, children))

    @v_args(meta=True)
    def author_rev_line(self, meta: Any, children: Children) -> list[Node]:
        return self.text_content(meta, children)  # type: ignore

    def AUTHOR_SPECIAL_CHARS(self, token: Token) -> Token:
        return Token("WORD", token.value)

    @v_args(meta=True)
    def document_title(self, meta: Any, children: Children) -> Title:
        all_nodes = []
        for c in children:
            if isinstance(c, list):
                all_nodes.extend(c)
        title = Title(all_nodes)
        return cast(Title, self._set_location_from_children(title, children))

    @v_args(meta=True)
    def block(self, meta: Any, children: Children) -> Transformed:
        return children[0] if children else Discard

    @v_args(meta=True)
    def blank_line(self, meta: Any, children: Children) -> Any:
        return Discard

    @v_args(meta=True)
    def comment(self, meta: Any, children: Children) -> Any:
        return Discard

    @v_args(meta=True)
    def attributed_block(self, meta: Any, children: Children) -> BlockNode:
        metadata = [c for c in children[:-1] if c is not Discard]
        block = cast(BlockNode, children[-1])

        if isinstance(block, List):
            self._apply_list_attributes(block, metadata)

        for item in metadata:
            if isinstance(item, Title):
                block.title = item
            elif isinstance(item, dict):
                for k, v in item.items():
                    if k == "role":
                        existing = block.attributes.get("role")
                        if existing:
                            block.attributes["role"] = f"{existing} {v}"
                        else:
                            block.attributes["role"] = v
                    elif k == "style":
                        variant = v.lower()
                        if variant in [
                            "note",
                            "tip",
                            "important",
                            "warning",
                            "caution",
                        ]:
                            if isinstance(block, Example):
                                block = Admonition(variant=variant, blocks=block.blocks)
                            else:
                                block.attributes["style"] = v
                        elif variant == "source":
                            block.attributes["style"] = v
                        elif variant == "verse":
                            if isinstance(block, (Paragraph, Quote, Example, Open)):
                                blocks = (
                                    block.blocks
                                    if hasattr(block, "blocks")
                                    else [block]
                                )
                                delimiter = getattr(block, "delimiter", None)
                                block = Verse(blocks=blocks, delimiter=delimiter)
                            else:
                                block.attributes["style"] = v
                        elif variant == "quote":
                            if isinstance(block, (Paragraph, Example, Open)):
                                blocks = (
                                    block.blocks
                                    if hasattr(block, "blocks")
                                    else [block]
                                )
                                delimiter = getattr(block, "delimiter", None)
                                block = Quote(blocks=blocks, delimiter=delimiter)  # type: ignore
                            else:
                                block.attributes["style"] = v
                        elif variant in ["discrete", "float"]:
                            if isinstance(block, Section) and block.title:
                                old_attrs = dict(block.attributes)
                                old_loc = block.location
                                old_abs = getattr(block, "absolute_level", None)
                                block = DiscreteHeading(
                                    level=block.level,
                                    title=block.title,
                                    absolute_level=old_abs,
                                    strict=self.strict,
                                )
                                block.attributes.update(old_attrs)
                                block.location = old_loc
                            else:
                                block.attributes["style"] = v

                        elif variant == "stem":
                            # Determine variant (asciimath or latexmath)
                            stem_variant = self.attributes.get(
                                "stem", [Text("asciimath")]
                            )
                            if isinstance(stem_variant, list) and stem_variant:
                                variant_str = getattr(
                                    stem_variant[0], "value", "asciimath"
                                )
                            else:
                                variant_str = "asciimath"

                            if isinstance(block, (Passthrough, Paragraph)):
                                block = Stem(
                                    variant=variant_str,
                                    inlines=block.inlines,
                                    delimiter=getattr(block, "delimiter", None),
                                )
                            else:
                                block.attributes["style"] = v
                        elif isinstance(block, List) and (
                            variant
                            in (
                                "loweralpha",
                                "upperalpha",
                                "lowerroman",
                                "upperroman",
                                "arabic",
                            )
                            or variant == "reversed"
                        ):
                            continue
                        else:
                            block.attributes["style"] = v
                    elif isinstance(block, List) and k in ("start", "reversed"):
                        continue
                    elif isinstance(block, List) and k == "options":
                        opts = [
                            opt.strip()
                            for opt in str(v).split(",")
                            if opt.strip() and opt.strip() != "reversed"
                        ]
                        if opts:
                            block.attributes["options"] = ",".join(opts)
                    elif isinstance(block, List) and (
                        (isinstance(k, str) and k.isdigit()) or k == "positional"
                    ):
                        continue
                    elif k in ("absolute-level", "absolute_level"):
                        if isinstance(block, (Section, DiscreteHeading)):
                            try:
                                abs_val = int(str(v).strip())
                            except ValueError as e:
                                if self.strict:
                                    raise AsciiDocSyntaxError(
                                        f"Invalid absolute-level attribute: {v}"
                                    ) from e
                                abs_val = 1
                            block.set_absolute_level(abs_val, strict=self.strict)
                        else:
                            block.attributes[k] = v
                    else:
                        block.attributes[k] = v

        if isinstance(block, Table) and "cols" in block.attributes:
            try:
                cols_val = block.attributes["cols"]
                if isinstance(cols_val, list):
                    cols_str = "".join(n.value for n in cols_val if hasattr(n, "value"))
                elif hasattr(cols_val, "value"):
                    cols_str = cols_val.value
                else:
                    cols_str = str(cols_val)

                cols_str = cols_str.strip()
                num_cols = 0
                if cols_str.endswith("*"):
                    try:
                        num_cols = int(cols_str[:-1])
                    except ValueError:
                        pass
                elif "," in cols_str:
                    num_cols = len(cols_str.split(","))
                else:
                    try:
                        num_cols = int(cols_str)
                    except ValueError:
                        pass

                if num_cols > 0:
                    flat_cells = []
                    for row in block.rows:
                        for cell in row.cells:
                            if isinstance(cell, TableCell):
                                flat_cells.append(cell)

                    grid: list[list[Any]] = []
                    cell_idx = 0
                    while cell_idx < len(flat_cells):
                        r = 0
                        c = 0
                        found = False
                        while not found:
                            if r >= len(grid):
                                grid.append([None] * num_cols)
                            for col in range(num_cols):
                                if grid[r][col] is None:
                                    c = col
                                    found = True
                                    break
                            if not found:
                                r += 1

                        cell = flat_cells[cell_idx]
                        cell_idx += 1

                        colspan = getattr(cell, "colspan", 1) or 1
                        rowspan = getattr(cell, "rowspan", 1) or 1

                        for dr in range(rowspan):
                            for dc in range(colspan):
                                nr = r + dr
                                nc = c + dc
                                if nc < num_cols:
                                    while nr >= len(grid):
                                        grid.append([None] * num_cols)
                                    if dr == 0 and dc == 0:
                                        grid[nr][nc] = cell
                                    else:
                                        grid[nr][nc] = "spanned"

                    new_rows = []
                    for r in range(len(grid)):
                        row_cells: list[TableCell] = [
                            cell for cell in grid[r] if isinstance(cell, TableCell)
                        ]
                        if row_cells:
                            new_rows.append(TableRow(cells=row_cells))
                    block.rows = new_rows
            except Exception:
                pass

        # Check if the block is collapsible
        options = block.attributes.get("options", "")
        is_collapsible = False
        if isinstance(options, str):
            is_collapsible = "collapsible" in [
                opt.strip() for opt in options.split(",")
            ]
        elif isinstance(options, list):
            opt_strings = []
            for opt in options:
                if hasattr(opt, "value"):
                    opt_strings.append(opt.value)
                else:
                    opt_strings.append(str(opt))
            is_collapsible = "collapsible" in opt_strings

        style = block.attributes.get("style", "")
        if isinstance(style, str) and style.lower() == "collapsible":
            is_collapsible = True

        if is_collapsible and isinstance(block, (Example, Open)):
            blocks = block.blocks if hasattr(block, "blocks") else [block]
            collapsible_block = Collapsible(
                title=block.title,
                blocks=blocks,
                attributes=block.attributes,
            )
            collapsible_block.location = block.location
            block = collapsible_block

        if isinstance(block, (Quote, Verse)):
            # Extract attribution and citetitle
            attrs = block.attributes
            attribution = (
                attrs.get("attribution")
                or attrs.get("quote_author")
                or attrs.get("author")
            )
            citetitle = (
                attrs.get("citetitle") or attrs.get("quote_title") or attrs.get("title")
            )
            # Check positional attributes if not explicitly named
            pos = attrs.get("positional", [])
            # If style is quote or verse (first positional), then 2nd positional is attribution and 3rd is citetitle
            if not attribution and len(pos) > 1:
                attribution = pos[1]
            if not citetitle and len(pos) > 2:
                citetitle = pos[2]

            if attribution:
                block.attribution = attribution
            if citetitle:
                block.citetitle = citetitle

        return cast(BlockNode, self._set_location_from_children(block, children))

    @v_args(meta=True)
    def block_metadata(self, meta: Any, children: Children) -> Any:
        return children[0]

    @v_args(meta=True)
    def block_title(self, meta: Any, children: Children) -> Title:
        prefix_token = children[0]
        first_char = (
            str(prefix_token.value)[1:]
            if isinstance(prefix_token, Token)
            else str(prefix_token)[1:]
        )

        inlines: list[Node] = []
        if len(children) > 1 and children[1] is not None:
            if isinstance(children[1], list):
                inlines = list(children[1])
            elif isinstance(children[1], Node):
                inlines = [children[1]]

        if inlines and isinstance(inlines[0], Text):
            inlines[0].value = first_char + inlines[0].value
            if (
                inlines[0].location
                and isinstance(prefix_token, Token)
                and prefix_token.line is not None
                and prefix_token.column is not None
            ):
                inlines[0].location[0]["col"] = prefix_token.column + 1
        else:
            first_node = Text(first_char)
            if (
                isinstance(prefix_token, Token)
                and prefix_token.line is not None
                and prefix_token.column is not None
            ):
                first_node.location = [
                    {"line": prefix_token.line, "col": prefix_token.column + 1},
                    {
                        "line": prefix_token.end_line or prefix_token.line,
                        "col": (
                            prefix_token.end_column - 1
                            if prefix_token.end_column is not None
                            else prefix_token.column + 1
                        ),
                    },
                ]
            inlines.insert(0, first_node)

        title = Title(inlines)
        return cast(Title, self._set_location_from_children(title, children))

    @v_args(meta=True)
    def attributed_simple_block(self, meta: Any, children: Children) -> BlockNode:
        return self.attributed_block(meta, children)  # type: ignore

    @v_args(meta=True)
    def section_title(self, meta: Any, children: Children) -> tuple[int, Title]:
        level = 1
        lead = [
            c
            for c in children
            if isinstance(c, Token) and c.type == "SECTION_TITLE_LEAD"
        ]
        if lead:
            level = max(0, lead[0].value.strip().count("=") - 1)

        all_nodes = []
        for c in children:
            if isinstance(c, list):
                all_nodes.extend(c)
        title = Title(all_nodes)
        self._set_location_from_children(title, children)
        return level, title

    @v_args(meta=True)
    def attribute_content(self, meta: Any, children: Children) -> str:
        return cast(str, children[0].value)

    @v_args(meta=True)
    def attribute_list(self, meta: Any, children: Children) -> dict[str, str]:
        attrs = LocationDict()
        if meta:
            attrs.location = [
                {"line": meta.line, "col": meta.column},
                {"line": meta.end_line, "col": meta.end_column - 1},
            ]

        attr_str = ""
        for c in children:
            if isinstance(c, Token) and c.type == "attribute_content":
                attr_str = c.value
                break
            elif isinstance(c, str) and c not in ("[", "]", "\n", "\r", "\r\n"):
                attr_str = c
                break

        attrs.raw = attr_str
        if not attr_str:
            return attrs

        # Split parts by comma, respecting quoted strings
        parts = []
        current = []
        in_double = False
        in_single = False
        for char in attr_str:
            if char == '"' and not in_single:
                in_double = not in_double
                current.append(char)
            elif char == "'" and not in_double:
                in_single = not in_single
                current.append(char)
            elif char == "," and not in_double and not in_single:
                parts.append("".join(current))
                current = []
            else:
                current.append(char)
        parts.append("".join(current))
        parts = [p.strip() for p in parts]

        for part in parts:
            if not part:
                continue
            if "=" in part:
                k, v = part.split("=", 1)
                attrs[k.strip()] = v.strip().strip('"').strip("'")
            elif part.startswith("#") or part.startswith("."):
                # Parse shorthands (supporting multiple, e.g. #id.role)
                curr = part
                while curr:
                    if curr.startswith("#"):
                        match = re.search(r"^#([^.# \[\]]+)", curr)
                        if match:
                            attrs["id"] = match.group(1)
                            curr = curr[match.end() :]
                        else:
                            break
                    elif curr.startswith("."):
                        match = re.search(r"^\.([^.# \[\]]+)", curr)
                        if match:
                            role = match.group(1)
                            if "role" in attrs:
                                attrs["role"] += f" {role}"
                            else:
                                attrs["role"] = role
                            curr = curr[match.end() :]
                        else:
                            break
                    else:
                        break
            elif part.startswith("%"):
                option = part[1:]
                if "options" in attrs:
                    attrs["options"] += f",{option}"
                else:
                    attrs["options"] = option

        # Map positional attributes (non-named, non-shorthand, non-option for style/language)
        positional_parts = [
            p for p in parts if p and "=" not in p and not p.startswith(("#", ".", "%"))
        ]
        if positional_parts:
            attrs["style"] = positional_parts[0]
            if attrs["style"].lower() == "source" and len(positional_parts) > 1:
                attrs["language"] = positional_parts[1]

        # Store 1-based string keys and the full positional list
        positional_list = []
        for idx, part in enumerate(parts, 1):
            if not part:
                continue
            if "=" in part:
                continue
            # Shorthands (id, role, options) are included as positional attributes in their raw format
            val = part.strip('"').strip("'")
            attrs[str(idx)] = val
            positional_list.append(val)

        if positional_list:
            attrs["positional"] = positional_list

        return attrs

    def ATTR_LIST_CONTENT(self, token: Token) -> Token:
        return Token("attribute_content", token.value)

    @v_args(meta=True)
    def attribute_entry(self, meta: Any, children: Children) -> AttributeEntry:
        name = ""
        value_nodes: list[Node] = []
        negated = False

        for c in children:
            if isinstance(c, Token):
                if c.type == "ATTR_NAME":
                    name = c.value
                elif c.type == "BANG":
                    negated = True
            elif isinstance(c, list):
                value_nodes = c

        node: AttributeEntry
        if negated:
            if name in self.attributes:
                del self.attributes[name]
            node = AttributeEntry(name, "!")  # Using "!" as a marker for negation
        else:
            self.attributes[name] = value_nodes
            # Use centralized logic to resolve rich nodes to a string value
            value_str = "".join(
                [resolve_node_to_string(n) for n in value_nodes]
            ).strip()
            node = AttributeEntry(name, value_str)

        return cast(AttributeEntry, self._set_location_from_children(node, children))

    @v_args(meta=True)
    def block_macro(self, meta: Any, children: Children) -> BlockNode:
        name = str(children[0].value).lower()
        target = ""
        target_token = next(
            (c for c in children if isinstance(c, Token) and c.type == "MACRO_TARGET"),
            None,
        )
        if target_token is not None:
            target = str(target_token.value)
        attrs = {}
        attr_token = next(
            (
                c
                for c in children
                if isinstance(c, Token) and c.type == "attribute_content"
            ),
            None,
        )
        if attr_token is not None:
            attrs = self.attribute_list(meta, [attr_token])

        block: BlockNode
        if name == "image":
            alt = attrs.get("style", "")
            block = Image(target=target, alt=alt, type="block")
            block.attributes.update(attrs)
            if "style" in block.attributes:
                block.attributes["alt"] = block.attributes.pop("style")
        elif name == "toc":
            block = Toc(target=target, attributes=attrs)
        elif name == "include":
            block = Include(filename=target)
            block.attributes.update(attrs)
        elif name == "audio":
            block = Audio(target=target, attributes=attrs)
        elif name == "video":
            block = Video(target=target, attributes=attrs)
        else:
            # Generic block macro
            block = BlockNode()
            block.name = name
            node = block
            node.attributes.update(attrs)
            if target:
                node.attributes["target"] = target

        block.is_macro = True  # type: ignore[attr-defined]
        return cast(BlockNode, self._set_location_from_children(block, children))

    @v_args(meta=True)
    def thematic_break(self, meta: Any, children: Children) -> ThematicBreak:
        return cast(
            ThematicBreak, self._set_location_from_children(ThematicBreak(), children)
        )

    @v_args(meta=True)
    def page_break(self, meta: Any, children: Children) -> PageBreak:
        return cast(PageBreak, self._set_location_from_children(PageBreak(), children))

    @v_args(meta=True)
    def anchor(self, meta: Any, children: Children) -> dict[str, str]:
        return {"id": str(children[0].value)}

    @v_args(meta=True)
    def inline_attribute_list(self, meta: Any, children: Children) -> dict[str, str]:
        return self.attribute_list(meta, children)  # type: ignore

    # --- Terminals ---

    def WHITESPACE(self, token: Token) -> Any:
        return token

    def _WS(self, token: Token) -> Any:
        return Discard

    def SECTION_TITLE_LEAD(self, token: Token) -> Any:
        return token

    def _NEWLINE(self, token: Token) -> Any:
        return Discard


DEFAULT_GRAMMAR = os.path.join(os.path.dirname(__file__), "grammar.lark")


class ASTSyntaxAuditor(NodeVisitor):
    """
    Traverses the parsed AST to enforce strict syntax validation on elements
    that Lark's permissive Earley parser falls back on (e.g. malformed paragraphs or blocks).
    """

    def __init__(
        self,
        source_lines: list[str],
        line_map: dict[int, tuple[str, int]] | None = None,
    ) -> None:
        super().__init__()
        self.source_lines = source_lines
        self.line_map = line_map or {}

    def _get_origin(self, line_idx: int) -> tuple[str | None, int]:
        return self.line_map.get(line_idx, (None, line_idx))

    def visit_descriptionlist(self, node: Node) -> None:
        """Reject list-marker text accidentally consumed as a dlist term.

        Earley parsing can treat bulleted description list items as
        description lists. The leading list marker is then retained literally
        in the term. Inspect the original source because the transformed inline
        nodes no longer preserve this intent clearly.
        """
        if node.location:
            line_idx = node.location[0].get("line", 1)
            if 1 <= line_idx <= len(self.source_lines):
                line = self.source_lines[line_idx - 1]
                if re.match(r"^\s*\*\s+.+::(?:\s|$)", line):
                    origin_file, origin_line = self._get_origin(line_idx)
                    raise AsciiDocSyntaxError(
                        "Syntax error: Malformed description list term "
                        f"(bullet marker before term) at line {origin_line}. "
                        "Remove the leading bullet or nest the description "
                        "list using a list continuation (+).",
                        line=origin_line,
                        column=len(line) - len(line.lstrip()) + 1,
                        filepath=origin_file,
                    )
        self.generic_visit(node)

    def visit_paragraph(self, node: Node) -> None:
        if node.location:
            line_idx = node.location[0].get("line", 1)
        else:
            line_idx = 1

        # Reconstruct raw paragraph text from its inline children recursively using walk
        text_content = ""
        for child in getattr(node, "inlines", []):
            text_content += "".join(
                getattr(sub, "value", "")
                for sub in child.walk()
                if getattr(sub, "name", "") == "text"
            )

        lines = text_content.splitlines()
        for offset, line in enumerate(lines):
            idx = line_idx + offset
            line_strip = line.strip()
            if not line_strip:
                continue

            # 1. Malformed block attribute lists (unclosed or unbalanced brackets)
            if line_strip.startswith("[") and not line_strip.startswith("[["):
                open_brackets = line_strip.count("[")
                close_brackets = line_strip.count("]")
                if open_brackets != close_brackets:
                    origin_file, origin_line = self._get_origin(idx)
                    raise AsciiDocSyntaxError(
                        f"Syntax error: Malformed block attribute list (unbalanced brackets) at line {origin_line}.",
                        line=origin_line,
                        column=1,
                        filepath=origin_file,
                    )

            # 2. Malformed block macros (e.g. image::logo.png with missing brackets)
            # Handled on actual block macro nodes (Image, Include, etc.) under generic_visit,
            # but if it was parsed as a Paragraph instead:
            if "::" in line_strip and "[" not in line_strip and "]" not in line_strip:
                if not any(
                    line_strip.startswith(prefix)
                    for prefix in ["http://", "https://", "ftp://", "file://"]
                ):
                    macro_match = re.match(
                        r"^\s*([a-zA-Z0-9_-]+)::([^\s\[:]+)$", line_strip
                    )
                    if macro_match:
                        origin_file, origin_line = self._get_origin(idx)
                        raise AsciiDocSyntaxError(
                            f"Syntax error: Malformed block macro '{macro_match.group(1)}::' (missing brackets) at line {origin_line}.",
                            line=origin_line,
                            column=len(line) - len(line.lstrip()) + 1,
                            filepath=origin_file,
                        )

            # 3. Malformed description lists (e.g. marker on its own with no term)
            if re.match(r"^\s*(::+|;;)\s+", line_strip) or line_strip in (
                "::",
                ":::",
                "::::",
                ";;",
            ):
                origin_file, origin_line = self._get_origin(idx)
                raise AsciiDocSyntaxError(
                    f"Syntax error: Malformed description list marker (missing term) at line {origin_line}.",
                    line=origin_line,
                    column=1,
                    filepath=origin_file,
                )

            # 4. Malformed inline anchors (unclosed [[)
            if "[[" in line_strip and "]]" not in line_strip:
                origin_file, origin_line = self._get_origin(idx)
                raise AsciiDocSyntaxError(
                    f"Syntax error: Unclosed inline anchor at line {origin_line}.",
                    line=origin_line,
                    column=line.find("[[") + 1,
                    filepath=origin_file,
                )

            # 5. Unclosed inline footnotes
            for fn_type in ("footnote:[", "footnoteref:["):
                if fn_type in line_strip:
                    start_idx = line_strip.find(fn_type)
                    sub = line_strip[start_idx:]
                    open_cnt = 0
                    closed = False
                    for char in sub:
                        if char == "[":
                            open_cnt += 1
                        elif char == "]":
                            open_cnt -= 1
                            if open_cnt == 0:
                                closed = True
                                break
                    if not closed:
                        origin_file, origin_line = self._get_origin(idx)
                        raise AsciiDocSyntaxError(
                            f"Syntax error: Unclosed inline footnote at line {origin_line}.",
                            line=origin_line,
                            column=line.find(fn_type) + 1,
                            filepath=origin_file,
                        )

        self.generic_visit(node)

    def visit_cell(self, node: Node) -> None:
        if node.location:
            line_idx = node.location[0].get("line")
            col_idx = node.location[0].get("col", 1)
            if line_idx and 1 <= line_idx <= len(self.source_lines):
                line = self.source_lines[line_idx - 1]
                # Extract text starting at this cell's column
                cell_text = line[col_idx - 1 :]
                if cell_text.startswith("|") and cell_text != "|===":
                    spec_match = re.match(
                        r"^\|([0-9.+\*]*[<>\^.]*[adehlms]?)\s", cell_text
                    )
                    if spec_match:
                        spec_content = spec_match.group(1)
                        if spec_content:
                            is_valid = True
                            if ".." in spec_content:
                                is_valid = False
                            elif spec_content.endswith("."):
                                is_valid = False
                            elif any(c in spec_content for c in "0123456789.+*"):
                                has_plus = "+" in spec_content
                                has_star = "*" in spec_content
                                if not (has_plus or has_star):
                                    is_valid = False
                            if not is_valid:
                                origin_file, origin_line = self._get_origin(line_idx)
                                raise AsciiDocSyntaxError(
                                    f"Syntax error: Malformed table cell specifier '{spec_content}' at line {origin_line}.",
                                    line=origin_line,
                                    column=col_idx + 1,
                                    filepath=origin_file,
                                )
        self.generic_visit(node)

    def generic_visit(self, node: Node, **kwargs: Any) -> Any:
        if getattr(node, "is_macro", False) and node.location:
            line_idx = node.location[0].get("line")
            if line_idx and 1 <= line_idx <= len(self.source_lines):
                line = self.source_lines[line_idx - 1]
                line_strip = line.strip()
                if "[" not in line_strip or "]" not in line_strip:
                    origin_file, origin_line = self._get_origin(line_idx)
                    raise AsciiDocSyntaxError(
                        f"Syntax error: Malformed block macro '{node.name}::' (missing brackets) at line {origin_line}.",
                        line=origin_line,
                        column=len(line) - len(line.lstrip()) + 1,
                        filepath=origin_file,
                    )
        return super().generic_visit(node, **kwargs)


class PermissiveSyntaxWarningAuditor(NodeVisitor):
    """Emit diagnostics for recoverable syntax that strict mode rejects."""

    def __init__(
        self,
        source_lines: list[str],
        line_map: dict[int, tuple[str, int]] | None = None,
    ) -> None:
        super().__init__()
        self.source_lines = source_lines
        self.line_map = line_map or {}

    def visit_descriptionlist(self, node: Node) -> None:
        if node.location:
            line_idx = node.location[0].get("line", 1)
            if 1 <= line_idx <= len(self.source_lines):
                line = self.source_lines[line_idx - 1]
                if re.match(r"^\s*\*\s+.+::(?:\s|$)", line):
                    _, origin_line = self.line_map.get(line_idx, (None, line_idx))
                    warnings.warn(
                        "Malformed description list term (bullet marker before term) "
                        f"at line {origin_line}; parsed permissively. Remove the "
                        "leading bullet or nest the description list using a list "
                        "continuation (+).",
                        SyntaxWarning,
                        stacklevel=3,
                    )
        self.generic_visit(node)


def is_continuation_paragraph(node: Node) -> bool:
    if isinstance(node, Paragraph):
        if len(node.inlines) == 1 and isinstance(node.inlines[0], Text):
            return node.inlines[0].value.strip() == "+"
    return False


def find_deepest_active_list_item(
    node: Node,
) -> ListItem | DescriptionListItem | None:
    if isinstance(node, ListItem):
        if node.blocks:
            nested = find_deepest_active_list_item(node.blocks[-1])
            if nested is not None:
                return nested
        return node
    elif isinstance(node, DescriptionListItem):
        if node.blocks:
            nested = find_deepest_active_list_item(node.blocks[-1])
            if nested is not None:
                return nested
        return node
    elif isinstance(node, List):
        if node.items:
            return find_deepest_active_list_item(node.items[-1])
    elif isinstance(node, DescriptionList):
        if node.items:
            return find_deepest_active_list_item(node.items[-1])
    return None


def resolve_block_internals(block: Node) -> Node:
    if isinstance(block, List):
        for item in block.items:
            item.blocks = resolve_list_continuations(item.blocks)
    elif isinstance(block, DescriptionList):
        for d_item in block.items:
            d_item.blocks = resolve_list_continuations(d_item.blocks)
    elif isinstance(block, (ListItem, DescriptionListItem)):
        block.blocks = resolve_list_continuations(block.blocks)
    else:
        collections = block.get_child_collections()
        if "blocks" in collections:
            block.blocks = resolve_list_continuations(collections["blocks"])  # type: ignore[attr-defined]
    return block


def split_continuation_paragraphs(
    blocks: list[Node],
) -> list[Node]:
    expanded: list[Node] = []
    for block in blocks:
        if (
            isinstance(block, Paragraph)
            and len(block.inlines) == 1
            and isinstance(block.inlines[0], Text)
        ):
            text_val = block.inlines[0].value
            # Check if paragraph contains \n+\n or starts with +\n or ends with \n+
            if "\n+\n" in text_val or text_val.startswith("+\n") or text_val == "+":
                parts = re.split(r"(?:^|\n)\+(?:\n|$)", text_val)
                # Build reconstructed blocks alternating with continuation paragraphs
                for idx, part in enumerate(parts):
                    if idx > 0:
                        cp = Paragraph(inlines=[Text("+")])
                        cp.location = block.location
                        expanded.append(cp)
                    if part:
                        p = Paragraph(inlines=[Text(part)])
                        p.location = block.location
                        expanded.append(p)
                continue
        expanded.append(block)
    return expanded


def expand_joint_paragraphs(blocks: list[Node]) -> list[Node]:
    return split_continuation_paragraphs(blocks)


def resolve_list_continuations(blocks: list[Node]) -> list[Node]:
    blocks = expand_joint_paragraphs(blocks)
    resolved: list[Node] = []
    last_active_item: ListItem | DescriptionListItem | None = None

    i = 0
    while i < len(blocks):
        block = blocks[i]

        if is_continuation_paragraph(block):
            if last_active_item is not None and i + 1 < len(blocks):
                continued_block = blocks[i + 1]
                continued_block = resolve_block_internals(continued_block)
                last_active_item.blocks.append(continued_block)
                i += 2
                continue
            elif resolved and i + 1 < len(blocks):
                # If last_active_item is None, find deepest active item in resolved[-1]
                deepest = find_deepest_active_list_item(resolved[-1])
                if deepest is not None:
                    last_active_item = deepest
                    continued_block = blocks[i + 1]
                    continued_block = resolve_block_internals(continued_block)
                    last_active_item.blocks.append(continued_block)
                    i += 2
                    continue

        block = resolve_block_internals(block)

        block_has_metadata = (
            block.has_metadata
            if isinstance(block, BlockNode)
            else bool(getattr(block, "attributes", {}))
            or getattr(block, "title", None) is not None
        )

        if (
            not block_has_metadata
            and isinstance(block, List)
            and resolved
            and isinstance(resolved[-1], List)
        ):
            if (
                resolved[-1].variant == block.variant
                and resolved[-1].marker == block.marker
            ):
                resolved[-1].items.extend(block.items)
                deepest = find_deepest_active_list_item(resolved[-1])
                if deepest is not None:
                    last_active_item = deepest
                i += 1
                continue
        elif (
            not block_has_metadata
            and isinstance(block, DescriptionList)
            and resolved
            and isinstance(resolved[-1], DescriptionList)
        ):
            resolved[-1].items.extend(block.items)
            deepest = find_deepest_active_list_item(resolved[-1])
            if deepest is not None:
                last_active_item = deepest
            i += 1
            continue

        if isinstance(block, (List, DescriptionList)):
            deepest = find_deepest_active_list_item(block)
            if deepest is not None:
                last_active_item = deepest
        elif isinstance(block, (ListItem, DescriptionListItem)):
            last_active_item = find_deepest_active_list_item(block)

        resolved.append(block)
        i += 1

    return resolved


DEFAULT_AUTHORITY_SCHEMES = ("https?", "ftps?", "file", "ircs?", "wss?", "git", "ssh")
DEFAULT_OPAQUE_SCHEMES = ("mailto", "data", "tel", "sms")

RESERVED_SCHEMES_BLACKLIST = {
    # Built-in schemes
    "http",
    "https",
    "ftp",
    "ftps",
    "file",
    "mailto",
    "tel",
    "sms",
    "data",
    "git",
    "ssh",
    "ws",
    "wss",
    "irc",
    "ircs",
    # Macro & Inline prefixes
    "link",
    "image",
    "icon",
    "xref",
    "anchor",
    "pass",
    "stem",
    "latexmath",
    "asciimath",
    "btn",
    "kbd",
    "menu",
    # Admonitions & Block labels
    "note",
    "tip",
    "important",
    "warning",
    "caution",
    "todo",
    "fixme",
    "see",
    "example",
    "sidebar",
    "quote",
    "verse",
    "literal",
    "listing",
    "source",
    "passthrough",
    "comment",
    # Headers, Attributes, & Common Colon-followed Terms
    "author",
    "version",
    "revision",
    "title",
    "header",
    "footer",
    "toc",
    "index",
    "style",
    "class",
    "role",
    "id",
    "ref",
    "tag",
    "tags",
    "include",
    "to",
    "cc",
    "bcc",
    "date",
    "time",
    "ssn",
}


def validate_custom_scheme(scheme: str) -> str:
    """Validates and normalizes a custom URI scheme string."""
    scheme_clean = scheme.strip().lower()
    if not (2 <= len(scheme_clean) <= 10):
        raise ValueError(
            f"Custom scheme '{scheme}' must be between 2 and 10 characters in length."
        )
    if not re.match(r"^[a-z0-9\-]+$", scheme_clean):
        raise ValueError(
            f"Custom scheme '{scheme}' contains invalid characters. Must contain only lowercase ASCII letters, digits, or hyphens."
        )
    if scheme_clean in RESERVED_SCHEMES_BLACKLIST:
        raise ValueError(
            f"Custom scheme '{scheme}' is reserved or blacklisted and cannot be registered as a custom URI scheme."
        )
    return scheme_clean


def build_uri_terminal(
    extra_authority_schemes: list[str] | None = None,
    extra_opaque_schemes: list[str] | None = None,
) -> str:
    """Builds the URI.3 Lark grammar terminal rule string with optional custom schemes."""
    auth = list(DEFAULT_AUTHORITY_SCHEMES)
    if extra_authority_schemes:
        for s in extra_authority_schemes:
            auth.append(validate_custom_scheme(s))

    opaque = list(DEFAULT_OPAQUE_SCHEMES)
    if extra_opaque_schemes:
        for s in extra_opaque_schemes:
            opaque.append(validate_custom_scheme(s))

    auth_pattern = "|".join(auth)
    opaque_pattern = "|".join(opaque)
    return (
        f"URI.3: /({auth_pattern}):\\/\\/[^\\s\\[\\]]+(?<![*_\\`.,;:!?\\)\\}}>])/ "
        f"| /({opaque_pattern}):[^\\s\\[\\]]+(?<![*_\\`.,;:!?\\)\\}}>])/"
    )


def _parse_to_ast_impl(
    source: str,
    grammar_file: str = DEFAULT_GRAMMAR,
    base_dir: str | None = None,
    safe_mode: int = 0,
    preprocess_directives: bool = True,
    strict: bool = True,
    extra_authority_schemes: list[str] | None = None,
    extra_opaque_schemes: list[str] | None = None,
    loader: FileProvider | None = None,
) -> Document:
    """
    Parses raw AsciiDoc source text into a structured, spec-aligned AST `Document`.

    *Parameters:*

    `source`::
      The complete raw AsciiDoc input string to parse.
    `grammar_file`::
      File path to the Lark EBNF grammar authority. Defaults to package internal `grammar.lark`.
    `base_dir`::
      Base directory for resolving relative `include::` paths. Defaults to current working directory.
    `safe_mode`::
      Security confinement mode integer (0 = unsafe, 1 = safe, 2 = server). When enabled, confines file reads to `base_dir`.
    `preprocess_directives`::
      If True, expands AsciiDoc preprocessing directives (`include::`, `ifdef`, `ifndef`, `ifeval`).
    `strict`::
      If True, raises `AsciiDocSyntaxError` upon syntax or structural anomalies; if False, degrades gracefully.
    `extra_authority_schemes`::
      Additional URI scheme prefixes with authority syntax (e.g. `["custom://"]`).
    `extra_opaque_schemes`::
      Additional URI scheme prefixes with opaque syntax (e.g. `["urn:"]`).
    `loader`::
      Optional `FileProvider` instance (`FsLoader` or `MemoryLoader`) for resolving and loading included resources.

    *Returns:*

    A root `Document` AST node instance.

    *Example:*

    [source,python]
    ----
    from asciidoctrine import parse_to_ast

    doc = parse_to_ast("= Hello\\n\\nThis is a *bold* paragraph.")
    assert len(doc.blocks) == 1
    ----
    """
    # Detect if the original document preferred Windows CRLF or standard Unix LF
    # by checking if the very first newline sequence in the file is \r\n
    first_lf = source.find("\n")
    if first_lf != -1 and first_lf > 0 and source[first_lf - 1] == "\r":
        line_ending = "\r\n"
    else:
        line_ending = "\n"

    had_trailing_newline = (
        source.endswith("\n") or source.endswith("\r") if source else True
    )

    # Standardize all line endings to LF for internal parsing robust performance
    source = source.replace("\r\n", "\n").replace("\r", "\n")

    if source and not source.endswith("\n"):
        source += "\n"

    preprocessor = Preprocessor(
        base_dir,
        safe_mode=safe_mode,
        preprocess_directives=preprocess_directives,
        strict=strict,
        loader=loader,
    )
    processed_source = preprocessor.process(source)

    if strict:
        # Check for unclosed verbatim blocks
        if getattr(preprocessor, "root_in_verbatim", None) is not None:
            raise AsciiDocSyntaxError(
                f"Syntax error: Unclosed verbatim block '{preprocessor.root_in_verbatim}'."
            )
        # Check for unclosed block delimiters
        if getattr(preprocessor, "root_delimiter_stack", None):
            raise AsciiDocSyntaxError(
                f"Syntax error: Unclosed block delimiter '{preprocessor.root_delimiter_stack[-1]}'."
            )

    parser = get_document_parser(
        grammar_file=grammar_file,
        extra_authority_schemes=tuple(extra_authority_schemes or ()),
        extra_opaque_schemes=tuple(extra_opaque_schemes or ()),
    )
    try:
        tree = parser.parse(processed_source)
    except UnexpectedInput as e:
        context = e.get_context(processed_source)
        origin_file, origin_line = preprocessor.line_map.get(e.line, (None, e.line))
        expected_str = _format_expected_terminals(e)
        context_display = f"{context}\n{expected_str}" if expected_str else context
        message = (
            f"Syntax error at line {origin_line}, column {e.column}.\n{context_display}"
        )
        if origin_file and origin_file != "<root>":
            message = f"Syntax error in {os.path.basename(origin_file)} at line {origin_line}, column {e.column}.\n{context_display}"
        # Before raising a generic syntax error, check whether the parse failure
        # was caused by a well-known pattern that has a friendlier message.
        # Unclosed inline footnote: now that `footnote:` is properly tokenised
        # as a literal, an unclosed `footnote:[...` raises UnexpectedInput at
        # the grammar level rather than producing a Paragraph node.
        _check_unclosed_inline_footnote(processed_source, preprocessor.line_map, e)
        raise AsciiDocSyntaxError(
            message,
            line=origin_line,
            column=e.column,
            context=context_display,
            filepath=origin_file,
        ) from e
    try:
        ast_root = AsciiDocTransformer(
            strict=strict,
            grammar_file=grammar_file,
            extra_authority_schemes=tuple(extra_authority_schemes or ()),
            extra_opaque_schemes=tuple(extra_opaque_schemes or ()),
        ).transform(tree)
    except VisitError as e:
        if isinstance(e.orig_exc, AsciiDocSyntaxError):
            _check_unclosed_inline_footnote(
                processed_source, preprocessor.line_map, e.orig_exc
            )
            raise e.orig_exc from e
        raise
    if not isinstance(ast_root, Document):
        raise TypeError("Parsing did not return a Document node.")

    def fix_synthetic_end_locations(node: Node) -> None:
        if (
            node.location
            and node.location[1]["line"] in preprocessor.synthetic_end_lines
            and node.location[1]["col"] is not None
        ):
            origin_file, origin_line = preprocessor.line_map.get(
                node.location[1]["line"], (None, node.location[1]["line"])
            )
            root_source_lines = source.splitlines()
            if origin_file == "<root>" and 1 <= origin_line <= len(root_source_lines):
                delimiter = root_source_lines[origin_line - 1].rstrip("\n")
                delimiter = delimiter.rstrip("\r")
                node.location[1]["col"] = len(delimiter)

        for collection in node.get_child_collections().values():
            for child in collection:
                fix_synthetic_end_locations(child)

    fix_synthetic_end_locations(ast_root)
    ast_root.blocks = resolve_list_continuations(ast_root.blocks)
    ast_root.had_trailing_newline = had_trailing_newline
    ast_root.line_ending = line_ending
    ast_root.is_preprocessed = preprocessor.is_preprocessed
    ast_root.included_files = sorted(list(preprocessor.included_files_set))
    ast_root.base_dir = base_dir
    ast_root.safe_mode = safe_mode
    ast_root.loader = loader

    source_lines = processed_source.splitlines()
    if strict:
        ASTSyntaxAuditor(source_lines, line_map=preprocessor.line_map).visit(ast_root)
    else:
        PermissiveSyntaxWarningAuditor(
            source_lines, line_map=preprocessor.line_map
        ).visit(ast_root)

    return ast_root


@functools.lru_cache(maxsize=256)
def _cached_parse_to_ast(
    source: str,
    authority_schemes: tuple[str, ...],
    opaque_schemes: tuple[str, ...],
) -> Document:
    return _parse_to_ast_impl(
        source=source,
        grammar_file=DEFAULT_GRAMMAR,
        base_dir=None,
        safe_mode=0,
        preprocess_directives=True,
        strict=True,
        extra_authority_schemes=list(authority_schemes) if authority_schemes else None,
        extra_opaque_schemes=list(opaque_schemes) if opaque_schemes else None,
        loader=None,
    )


def clear_ast_cache() -> None:
    """
    Clears the in-process LRU cache for snippet ASTs.

    Resets the internal `@functools.lru_cache` populated by calls to
    `parse_to_ast(..., use_cache=True)`.

    *Returns:*

    `None`
    """
    _cached_parse_to_ast.cache_clear()


def parse_to_ast(
    source: str,
    grammar_file: str = DEFAULT_GRAMMAR,
    base_dir: str | None = None,
    safe_mode: int = 0,
    preprocess_directives: bool = True,
    strict: bool = True,
    extra_authority_schemes: list[str] | None = None,
    extra_opaque_schemes: list[str] | None = None,
    loader: FileProvider | None = None,
    use_cache: bool = False,
) -> Document:
    """
    Parses raw AsciiDoc source text into a structured, spec-aligned AST `Document`.

    *Parameters:*

    `source`::
      The complete raw AsciiDoc input string to parse.
    `grammar_file`::
      File path to the Lark EBNF grammar authority. Defaults to package internal `grammar.lark`.
    `base_dir`::
      Base directory for resolving relative `include::` paths. Defaults to current working directory.
    `safe_mode`::
      Security confinement mode integer (0 = unsafe, 1 = safe, 2 = server). When enabled, confines file reads to `base_dir`.
    `preprocess_directives`::
      If True, expands AsciiDoc preprocessing directives (`include::`, `ifdef`, `ifndef`, `ifeval`).
    `strict`::
      If True, raises `AsciiDocSyntaxError` upon syntax or structural anomalies; if False, degrades gracefully.
    `extra_authority_schemes`::
      Additional URI scheme prefixes with authority syntax (e.g. `["custom://"]`).
    `extra_opaque_schemes`::
      Additional URI scheme prefixes with opaque syntax (e.g. `["urn:"]`).
    `loader`::
      Optional `FileProvider` instance (`FsLoader` or `MemoryLoader`) for resolving and loading included resources.
    `use_cache`::
      If True and `len(source) < 4096`, uses an in-process LRU cache keyed by source and URI schemes. Returns a deep copy of the cached AST.

    *Returns:*

    A root `Document` AST node instance.

    *Example:*

    [source,python]
    ----
    from asciidoctrine import parse_to_ast

    doc = parse_to_ast("= Hello\\n\\nThis is a *bold* paragraph.")
    assert len(doc.blocks) == 1
    ----
    """
    if (
        use_cache
        and len(source) < 4096
        and grammar_file == DEFAULT_GRAMMAR
        and base_dir is None
        and safe_mode == 0
        and preprocess_directives is True
        and strict is True
        and loader is None
    ):
        authority_schemes = tuple(extra_authority_schemes or ())
        opaque_schemes = tuple(extra_opaque_schemes or ())
        cached_doc = _cached_parse_to_ast(
            source=source,
            authority_schemes=authority_schemes,
            opaque_schemes=opaque_schemes,
        )
        return copy.deepcopy(cached_doc)

    return _parse_to_ast_impl(
        source=source,
        grammar_file=grammar_file,
        base_dir=base_dir,
        safe_mode=safe_mode,
        preprocess_directives=preprocess_directives,
        strict=strict,
        extra_authority_schemes=extra_authority_schemes,
        extra_opaque_schemes=extra_opaque_schemes,
        loader=loader,
    )


def _get_cache_dir() -> Path:
    """
    Resolves the cache directory for asciidoctrine grammar and artifacts.

    Attempts to use `platformdirs.user_cache_dir("asciidoctrine")`. If that directory
    cannot be created or is not writable, falls back to `tempfile.gettempdir()`.

    *Returns:*

    `Path` instance representing a writable cache directory.
    """
    try:
        cache_dir = Path(platformdirs.user_cache_dir("asciidoctrine"))
        cache_dir.mkdir(parents=True, exist_ok=True)
        probe = cache_dir / ".asciidoctrine_cache_probe"
        try:
            probe.touch()
            probe.unlink()
        except OSError:
            return Path(tempfile.gettempdir())
        return cache_dir
    except (OSError, ValueError):
        return Path(tempfile.gettempdir())


_DOCUMENT_PARSERS: dict[tuple[str, float, tuple[str, ...], tuple[str, ...]], Lark] = {}
_INLINE_PARSERS: dict[tuple[str, float, tuple[str, ...], tuple[str, ...]], Lark] = {}


def clear_parser_cache() -> None:
    """Clears all cached compiled Lark parser instances."""
    _DOCUMENT_PARSERS.clear()
    _INLINE_PARSERS.clear()


class _EarleyState:
    """Precomputed static metadata for an Earley (rule, ptr) state."""

    __slots__ = (
        "sid_shifted",
        "rule",
        "ptr",
        "is_complete",
        "s",
        "s_sid",
        "expect",
        "expect_sid",
        "origin",
        "origin_sid",
        "previous",
        "is_term",
        "is_nonterm",
        "is_nt",
        "next_state",
    )

    def __init__(
        self,
        sid: int,
        rule: Any,
        ptr: int,
        terminals: Any,
        non_terminals: Any,
        sym_to_id: dict[Any, int],
        next_sym_id: list[int],
    ) -> None:
        exp_len = len(rule.expansion)
        self.sid_shifted = sid << 30
        self.rule = rule
        self.ptr = ptr
        self.is_complete = exp_len == ptr
        if self.is_complete:
            self.s = rule.origin
            self.expect = None
            self.expect_sid = -1
        else:
            self.s = (rule, ptr)
            exp = rule.expansion[ptr]
            self.expect = exp
            exp_id = sym_to_id.get(exp)
            if exp_id is None:
                exp_id = next_sym_id[0]
                next_sym_id[0] += 1
                sym_to_id[exp] = exp_id
            self.expect_sid = exp_id

        s_id = sym_to_id.get(self.s)
        if s_id is None:
            s_id = next_sym_id[0]
            next_sym_id[0] += 1
            sym_to_id[self.s] = s_id
        self.s_sid = s_id

        orig = rule.origin
        self.origin = orig
        orig_id = sym_to_id.get(orig)
        if orig_id is None:
            orig_id = next_sym_id[0]
            next_sym_id[0] += 1
            sym_to_id[orig] = orig_id
        self.origin_sid = orig_id

        self.previous = rule.expansion[ptr - 1] if ptr > 0 and exp_len else None
        self.is_term = self.expect in terminals
        is_nt = self.expect in non_terminals
        self.is_nonterm = is_nt
        self.is_nt = is_nt
        self.next_state: _EarleyState | None = None


class _FastItem(Item):
    """Lightweight Earley Item using precomputed state and an integer identity key."""

    __slots__ = ("_state", "_key")

    _state: "_EarleyState"
    _key: int

    def advance(self) -> "_FastItem":
        ns = cast(_EarleyState, self._state.next_state)
        start = self.start
        it = object.__new__(_FastItem)
        it._state = ns
        it.rule = ns.rule
        it.ptr = ns.ptr
        it.start = start
        it.is_complete = ns.is_complete
        it.s = ns.s
        it.expect = ns.expect
        it.previous = ns.previous
        it.node = None
        k = ns.sid_shifted | start
        it._key = k
        it._hash = k
        return it

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if type(other) is _FastItem:
            return self._key == other._key
        if isinstance(other, Item):
            return bool(
                self.s == other.s
                and self.start == other.start
                and self.rule == other.rule
            )
        return False

    def __hash__(self) -> int:
        return self._hash


def _regex_first_chars(pattern: str, flags: int = 0) -> frozenset[str] | None:
    """Conservative FIRST1 character set for a regex. None means any/unknown."""
    try:
        import re._parser as sre_parse
    except ImportError:
        try:
            import sre_parse
        except ImportError:
            return None

    try:
        parsed = sre_parse.parse(pattern, flags)
    except Exception:
        return None

    ignorecase = bool(flags & re.IGNORECASE)

    def _expand_char(code: int) -> set[str]:
        ch = chr(code)
        if ignorecase:
            return {ch.lower(), ch.upper()}
        return {ch}

    def _from_seq(seq: Any) -> tuple[set[str] | None, bool]:
        acc: set[str] | None = set()
        for op, av in seq:
            if op is sre_parse.LITERAL:
                if acc is not None:
                    acc.update(_expand_char(av))
                return acc, False
            elif op is sre_parse.IN:
                if av and av[0][0] is sre_parse.NEGATE:
                    return None, False
                chars: set[str] = set()
                for sub_op, sub_av in av:
                    if sub_op is sre_parse.LITERAL:
                        chars.update(_expand_char(sub_av))
                    elif sub_op is sre_parse.RANGE:
                        lo, hi = sub_av
                        if hi - lo > 128:
                            return None, False
                        for c in range(lo, hi + 1):
                            chars.update(_expand_char(c))
                    elif sub_op is sre_parse.CATEGORY:
                        if sub_av is sre_parse.CATEGORY_DIGIT:
                            chars.update("0123456789")
                        elif sub_av is sre_parse.CATEGORY_SPACE:
                            chars.update(" \t\n\r\f\v")
                        else:
                            return None, False
                    else:
                        return None, False
                if acc is not None:
                    acc.update(chars)
                return acc, False
            elif op is sre_parse.BRANCH:
                branch_chars: set[str] | None = set()
                any_empty = False
                for branch in av[1]:
                    b_chars, b_empty = _from_seq(branch)
                    if b_chars is None:
                        branch_chars = None
                    elif branch_chars is not None:
                        branch_chars.update(b_chars)
                    if b_empty:
                        any_empty = True
                if branch_chars is None:
                    acc = None
                elif acc is not None:
                    acc.update(branch_chars)
                if not any_empty:
                    return acc, False
            elif op is sre_parse.SUBPATTERN:
                sub_chars, sub_empty = _from_seq(av[3])
                if sub_chars is None:
                    acc = None
                elif acc is not None:
                    acc.update(sub_chars)
                if not sub_empty:
                    return acc, False
            elif op in (sre_parse.MAX_REPEAT, sre_parse.MIN_REPEAT):
                min_r, _max_r, sub = av
                sub_chars, sub_empty = _from_seq(sub)
                if sub_chars is None:
                    acc = None
                elif acc is not None:
                    acc.update(sub_chars)
                if min_r > 0 and not sub_empty:
                    return acc, False
            elif op in (sre_parse.AT, sre_parse.ASSERT, sre_parse.ASSERT_NOT):
                continue
            else:
                return None, False
        return acc, True

    chars, can_empty = _from_seq(parsed)
    if can_empty or chars is None:
        return None
    return frozenset(chars)


def _check_earley_capabilities(parser_impl: Any) -> str | None:
    """Verify private Lark Earley internals match expected contracts."""
    for attr in (
        "predict_and_complete",
        "_parse",
        "predictions",
        "TERMINALS",
        "NON_TERMINALS",
        "SymbolNode",
    ):
        if not hasattr(parser_impl, attr):
            return f"missing {attr!r} on Earley parser"
    try:
        params = list(
            inspect.signature(parser_impl.predict_and_complete).parameters.values()
        )
    except (TypeError, ValueError) as exc:
        return f"cannot inspect predict_and_complete signature: {exc}"
    if len(params) != 5:
        return f"expected 5 parameters on predict_and_complete, found {len(params)}"
    sym_node = parser_impl.SymbolNode
    if not hasattr(sym_node, "add_family") or not hasattr(sym_node, "add_path"):
        return "SymbolNode missing add_family or add_path"
    return None


def _optimize_earley_parser(lark_parser: Lark) -> None:
    """Apply lossless prediction memoization, originator indexing, and precomputed states."""
    if os.environ.get("ASCIIDOCTRINE_NO_EARLEY_OPT", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    ):
        return
    parser_impl = getattr(getattr(lark_parser, "parser", None), "parser", None)
    if parser_impl is None:
        return
    if getattr(parser_impl, "_asciidoctrine_optimized", False):
        return
    incompat = _check_earley_capabilities(parser_impl)
    if incompat is not None:
        warnings.warn(
            f"Disabling AsciiDoctrine Earley optimization due to Lark incompatibility: {incompat}",
            RuntimeWarning,
            stacklevel=2,
        )
        return

    terminals = parser_impl.TERMINALS
    non_terminals = parser_impl.NON_TERMINALS
    predictions = parser_impl.predictions
    symbol_node = parser_impl.SymbolNode

    state_map: dict[tuple[int, int], _EarleyState] = {}
    sym_to_id: dict[Any, int] = {}
    next_sid = [1]
    next_sym_id = [0]

    def get_sym_id(sym: Any) -> int:
        sid_val = sym_to_id.get(sym)
        if sid_val is None:
            sid_val = next_sym_id[0]
            next_sym_id[0] += 1
            sym_to_id[sym] = sid_val
        return sid_val

    def get_state(rule: Any, ptr: int) -> _EarleyState:
        k = (id(rule), ptr)
        st = state_map.get(k)
        if st is not None:
            return st
        exp_len = len(rule.expansion)
        prev_st: _EarleyState | None = None
        for p_idx in range(exp_len, -1, -1):
            pk = (id(rule), p_idx)
            cur = state_map.get(pk)
            if cur is None:
                cur = _EarleyState(
                    next_sid[0],
                    rule,
                    p_idx,
                    terminals,
                    non_terminals,
                    sym_to_id,
                    next_sym_id,
                )
                next_sid[0] += 1
                cur.next_state = prev_st
                state_map[pk] = cur
            prev_st = cur
        return state_map[k]

    # Precompute conservative static FIRST1 sets for terminals and non-terminals
    term_first: dict[str, frozenset[str] | None] = {}
    for tdef in getattr(lark_parser, "terminals", ()):
        pat = tdef.pattern.to_regexp()
        fl = 0
        for f in tdef.pattern.flags:
            fl |= getattr(re, f.upper(), 0)
        term_first[tdef.name] = _regex_first_chars(pat, fl)

    nullable: dict[Any, bool] = {nt: False for nt in predictions}
    changed = True
    while changed:
        changed = False
        for nt, rules in predictions.items():
            if nullable[nt]:
                continue
            for r in rules:
                if all((s in nullable and nullable[s]) for s in r.expansion):
                    nullable[nt] = True
                    changed = True
                    break

    nt_first: dict[Any, frozenset[str] | None] = {nt: frozenset() for nt in predictions}
    changed = True
    while changed:
        changed = False
        for nt, rules in predictions.items():
            if nt_first[nt] is None:
                continue
            cur = set(nt_first[nt])  # type: ignore[arg-type]
            became_any = False
            for r in rules:
                if not r.expansion:
                    became_any = True
                    break
                all_null = True
                for s in r.expansion:
                    if s in predictions:
                        sf = nt_first[s]
                        if sf is None:
                            became_any = True
                            break
                        cur.update(sf)
                        if not nullable[s]:
                            all_null = False
                            break
                    else:
                        tf = term_first.get(s.name, None)
                        if tf is None:
                            became_any = True
                            break
                        cur.update(tf)
                        all_null = False
                        break
                if became_any or all_null:
                    became_any = True
                    break
            if became_any:
                nt_first[nt] = None
                changed = True
            else:
                new_fs = frozenset(cur)
                if new_fs != nt_first[nt]:
                    nt_first[nt] = new_fs
                    changed = True

    def _rule_first(rule: Any) -> frozenset[str] | None:
        if not rule.expansion:
            return None
        acc: set[str] = set()
        for s in rule.expansion:
            if s in predictions:
                sf = nt_first[s]
                if sf is None:
                    return None
                acc.update(sf)
                if not nullable[s]:
                    return frozenset(acc)
            else:
                tf = term_first.get(s.name, None)
                if tf is None:
                    return None
                acc.update(tf)
                return frozenset(acc)
        return None

    # pred_cache[sid] = (t_all, nt_all, e_states, t_always, t_by_char, nt_always, nt_by_char)
    pred_cache: dict[
        int,
        tuple[
            tuple[_EarleyState, ...],
            tuple[_EarleyState, ...],
            tuple[_EarleyState, ...],
            tuple[_EarleyState, ...],
            dict[str, tuple[_EarleyState, ...]],
            tuple[_EarleyState, ...],
            dict[str, tuple[_EarleyState, ...]],
        ],
    ] = {}
    for nt, rules in predictions.items():
        t_list: list[_EarleyState] = []
        nt_list: list[_EarleyState] = []
        e_list: list[_EarleyState] = []
        t_always_list: list[_EarleyState] = []
        t_char_map: dict[str, list[_EarleyState]] = defaultdict(list)
        nt_always_list: list[_EarleyState] = []
        nt_char_map: dict[str, list[_EarleyState]] = defaultdict(list)
        for r in rules:
            st = get_state(r, 0)
            rf = _rule_first(r)
            if st.is_term:
                t_list.append(st)
                if rf is None:
                    t_always_list.append(st)
                else:
                    for ch in rf:
                        t_char_map[ch].append(st)
            elif st.is_complete:
                e_list.append(st)
            else:
                nt_list.append(st)
                if rf is None:
                    nt_always_list.append(st)
                else:
                    for ch in rf:
                        nt_char_map[ch].append(st)
        pred_cache[get_sym_id(nt)] = (
            tuple(t_list),
            tuple(nt_list),
            tuple(e_list),
            tuple(t_always_list),
            {ch: tuple(sts) for ch, sts in t_char_map.items()},
            tuple(nt_always_list),
            {ch: tuple(sts) for ch, sts in nt_char_map.items()},
        )

    new_fast_item = object.__new__

    def make_item(
        st: _EarleyState, start: int, key: int, node: Any = None
    ) -> _FastItem:
        it = new_fast_item(_FastItem)
        it._state = st
        it.rule = st.rule
        it.ptr = st.ptr
        it.start = start
        it.is_complete = st.is_complete
        it.s = st.s
        it.expect = st.expect
        it.previous = st.previous
        it.node = node
        it._key = key
        it._hash = key
        return it

    waiting_cache: dict[int, dict[int, list[Any]]] = {}
    last_columns_id: list[int] = [0]
    current_text: list[str | None] = [None]

    def fast_predict_and_complete(
        i: int,
        to_scan: Any,
        columns: list[Any],
        transitives: list[Any],
        node_cache: dict[Any, Any],
    ) -> None:
        cols_id = id(columns)
        if i == 0 or cols_id != last_columns_id[0]:
            waiting_cache.clear()
            last_columns_id[0] = cols_id

        column = columns[i]
        if not column:
            return

        txt = current_text[0]
        if txt is not None:
            lookahead: str | None = txt[i] if i < len(txt) else ""
        else:
            lookahead = None

        held_completions: dict[int, Any] = {}
        predicted: set[int] = set()
        col_waiting: dict[int, list[Any]] = defaultdict(list)
        col_seen: set[int] = set()
        scan_seen: set[int] = set()

        for it in to_scan:
            if type(it) is _FastItem:
                scan_seen.add(it._key)
            else:
                scan_seen.add(get_state(it.rule, it.ptr).sid_shifted | it.start)

        for it in column:
            if type(it) is _FastItem:
                st = it._state
                col_seen.add(it._key)
            else:
                st = get_state(it.rule, it.ptr)
                col_seen.add(st.sid_shifted | it.start)
            if st.expect_sid >= 0:
                col_waiting[st.expect_sid].append(it)
        waiting_cache[i] = col_waiting

        col_add = column.add
        scan_add = to_scan.add
        items = deque(column)
        items_pop = items.pop
        items_append = items.append

        while items:
            item = items_pop()

            if item.is_complete:
                item_node = item.node
                if item_node is None:
                    label = (item.s, item.start, i)
                    item_node = node_cache.get(label)
                    if item_node is None:
                        item_node = symbol_node(*label)
                        node_cache[label] = item_node
                    item.node = item_node
                    item_node.add_family(item.s, item.rule, item.start, None, None)

                start_tr = transitives[item.start]
                if item.rule.origin in start_tr:
                    transitive = start_tr[item.s]
                    tr_col = transitives[transitive.column]
                    root_transitive = (
                        tr_col[transitive.previous]
                        if transitive.previous in tr_col
                        else transitive
                    )

                    st = get_state(transitive.rule, transitive.ptr)
                    tr_start = transitive.start
                    label = (root_transitive.s, root_transitive.start, i)
                    node = node_cache.get(label)
                    if node is None:
                        node = symbol_node(*label)
                        node_cache[label] = node
                    node.add_path(root_transitive, item_node)
                    key = st.sid_shifted | tr_start
                    if st.is_term:
                        if key not in scan_seen:
                            scan_seen.add(key)
                            scan_add(make_item(st, tr_start, key, node))
                    elif key not in col_seen:
                        col_seen.add(key)
                        ni = make_item(st, tr_start, key, node)
                        col_add(ni)
                        if st.expect_sid >= 0:
                            col_waiting[st.expect_sid].append(ni)
                        items_append(ni)
                else:
                    is_empty_item = item.start == i
                    if is_empty_item:
                        orig_sid = (
                            item._state.origin_sid
                            if type(item) is _FastItem
                            else get_sym_id(item.rule.origin)
                        )
                        held_completions[orig_sid] = item_node

                    start_waiting = waiting_cache.get(item.start)
                    if start_waiting is not None:
                        s_sid = (
                            item._state.s_sid
                            if type(item) is _FastItem
                            else get_sym_id(item.s)
                        )
                        originators = start_waiting.get(s_sid)
                        if originators:
                            if is_empty_item:
                                originators = list(originators)
                            for originator in originators:
                                if type(originator) is _FastItem:
                                    st = cast(
                                        _EarleyState, originator._state.next_state
                                    )
                                else:
                                    st = get_state(originator.rule, originator.ptr + 1)
                                orig_start = originator.start
                                label = (st.s, orig_start, i)
                                node = node_cache.get(label)
                                if node is None:
                                    node = symbol_node(*label)
                                    node_cache[label] = node
                                node.add_family(
                                    st.s, st.rule, i, originator.node, item_node
                                )
                                key = st.sid_shifted | orig_start
                                if st.is_term:
                                    if key not in scan_seen:
                                        scan_seen.add(key)
                                        scan_add(make_item(st, orig_start, key, node))
                                elif key not in col_seen:
                                    col_seen.add(key)
                                    ni = make_item(st, orig_start, key, node)
                                    col_add(ni)
                                    if st.expect_sid >= 0:
                                        col_waiting[st.expect_sid].append(ni)
                                    items_append(ni)

            elif (
                item._state.is_nt
                if type(item) is _FastItem
                else item.expect in non_terminals
            ):
                exp_sid = (
                    item._state.expect_sid
                    if type(item) is _FastItem
                    else get_sym_id(item.expect)
                )
                if exp_sid not in predicted:
                    predicted.add(exp_sid)
                    cached_pred = pred_cache.get(exp_sid)
                    if cached_pred is not None:
                        (
                            t_all,
                            nt_all,
                            e_states,
                            t_always,
                            t_by_char,
                            nt_always,
                            nt_by_char,
                        ) = cached_pred
                        if lookahead is not None:
                            for st in t_always:
                                key = st.sid_shifted | i
                                if key not in scan_seen:
                                    scan_seen.add(key)
                                    scan_add(make_item(st, i, key))
                            t_extra = t_by_char.get(lookahead)
                            if t_extra is not None:
                                for st in t_extra:
                                    key = st.sid_shifted | i
                                    if key not in scan_seen:
                                        scan_seen.add(key)
                                        scan_add(make_item(st, i, key))
                            for st in nt_always:
                                key = st.sid_shifted | i
                                if key not in col_seen:
                                    col_seen.add(key)
                                    ni = make_item(st, i, key)
                                    col_add(ni)
                                    if st.expect_sid >= 0:
                                        col_waiting[st.expect_sid].append(ni)
                                    items_append(ni)
                            nt_extra = nt_by_char.get(lookahead)
                            if nt_extra is not None:
                                for st in nt_extra:
                                    key = st.sid_shifted | i
                                    if key not in col_seen:
                                        col_seen.add(key)
                                        ni = make_item(st, i, key)
                                        col_add(ni)
                                        if st.expect_sid >= 0:
                                            col_waiting[st.expect_sid].append(ni)
                                        items_append(ni)
                        else:
                            for st in t_all:
                                key = st.sid_shifted | i
                                if key not in scan_seen:
                                    scan_seen.add(key)
                                    scan_add(make_item(st, i, key))
                            for st in nt_all:
                                key = st.sid_shifted | i
                                if key not in col_seen:
                                    col_seen.add(key)
                                    ni = make_item(st, i, key)
                                    col_add(ni)
                                    if st.expect_sid >= 0:
                                        col_waiting[st.expect_sid].append(ni)
                                    items_append(ni)
                        for st in e_states:
                            key = st.sid_shifted | i
                            if key not in col_seen:
                                col_seen.add(key)
                                ni = make_item(st, i, key)
                                col_add(ni)
                                items_append(ni)

                if exp_sid in held_completions:
                    if type(item) is _FastItem:
                        st = cast(_EarleyState, item._state.next_state)
                    else:
                        st = get_state(item.rule, item.ptr + 1)
                    it_start = item.start
                    label = (st.s, it_start, i)
                    node = node_cache.get(label)
                    if node is None:
                        node = symbol_node(*label)
                        node_cache[label] = node
                    node.add_family(
                        st.s, st.rule, it_start, item.node, held_completions[exp_sid]
                    )
                    key = st.sid_shifted | it_start
                    if st.is_term:
                        if key not in scan_seen:
                            scan_seen.add(key)
                            scan_add(make_item(st, it_start, key, node))
                    elif key not in col_seen:
                        col_seen.add(key)
                        ni = make_item(st, it_start, key, node)
                        col_add(ni)
                        if st.expect_sid >= 0:
                            col_waiting[st.expect_sid].append(ni)
                        items_append(ni)

    orig_parse = getattr(parser_impl, "_parse", None)
    if orig_parse is not None:

        def _parse_with_lookahead(lexer: Any, *args: Any, **kwargs: Any) -> Any:
            prev_txt = current_text[0]
            if isinstance(lexer, str):
                current_text[0] = lexer
                parser_impl._asciidoctrine_lookahead_hits = (
                    getattr(parser_impl, "_asciidoctrine_lookahead_hits", 0) + 1
                )
            else:
                st_obj = getattr(lexer, "state", None)
                t_val = (
                    getattr(st_obj, "text", None)
                    if st_obj is not None
                    else getattr(lexer, "text", None)
                )
                if isinstance(t_val, str):
                    current_text[0] = t_val
                    parser_impl._asciidoctrine_lookahead_hits = (
                        getattr(parser_impl, "_asciidoctrine_lookahead_hits", 0) + 1
                    )
                else:
                    current_text[0] = None
            try:
                return orig_parse(lexer, *args, **kwargs)
            finally:
                current_text[0] = prev_txt

        parser_impl._parse = _parse_with_lookahead

    parser_impl.predict_and_complete = fast_predict_and_complete
    parser_impl._asciidoctrine_optimized = True
    parser_impl._asciidoctrine_lookahead_hits = 0


# NOTE: Lark's built-in `cache=` option is implemented only for the LALR(1) parser
# (raises ConfigurationError when parser="earley"). AsciiDoctrine grammar requires
# the Earley parser due to language ambiguity, so grammar disk caching via Lark's
# `cache=` is deferred until Lark supports Earley parser serialization.
# In-memory parser caching across calls within the process is handled by _DOCUMENT_PARSERS.
def get_document_parser(
    grammar_file: str = DEFAULT_GRAMMAR,
    extra_authority_schemes: tuple[str, ...] | None = None,
    extra_opaque_schemes: tuple[str, ...] | None = None,
) -> Lark:
    """
    Returns a cached compiled Lark Earley parser for document parsing.
    Recompiles only when grammar path, file modification timestamp, or custom URI schemes change.
    """
    authority_schemes = tuple(extra_authority_schemes or ())
    opaque_schemes = tuple(extra_opaque_schemes or ())
    mtime = os.path.getmtime(grammar_file) if os.path.exists(grammar_file) else 0.0
    cache_key = (grammar_file, mtime, authority_schemes, opaque_schemes)

    if cache_key in _DOCUMENT_PARSERS:
        return _DOCUMENT_PARSERS[cache_key]

    with open(grammar_file, encoding="utf-8") as f:
        grammar = f.read()

    if authority_schemes or opaque_schemes:
        # Validate custom scheme syntax eagerly even though URI lexing runs in Pass 2
        build_uri_terminal(list(authority_schemes), list(opaque_schemes))

    block_grammar = _build_block_grammar(grammar)
    parser = Lark(
        block_grammar,
        start="document",
        parser="earley",
        ambiguity="resolve",
        propagate_positions=True,
    )
    _DOCUMENT_PARSERS[cache_key] = parser
    _optimize_earley_parser(parser)
    return parser


# NOTE: Lark's built-in `cache=` option is implemented only for the LALR(1) parser
# (raises ConfigurationError when parser="earley"). AsciiDoctrine grammar requires
# the Earley parser due to language ambiguity, so grammar disk caching via Lark's
# `cache=` is deferred until Lark supports Earley parser serialization.
# In-memory parser caching across calls within the process is handled by _INLINE_PARSERS.
def get_inline_parser(
    grammar_file: str = DEFAULT_GRAMMAR,
    extra_authority_schemes: tuple[str, ...] | None = None,
    extra_opaque_schemes: tuple[str, ...] | None = None,
) -> Lark:
    """
    Returns a cached compiled Lark Earley parser for inline formatting parsing.
    Recompiles only when grammar path, file modification timestamp, or custom URI schemes change.
    """
    authority_schemes = tuple(extra_authority_schemes or ())
    opaque_schemes = tuple(extra_opaque_schemes or ())
    mtime = os.path.getmtime(grammar_file) if os.path.exists(grammar_file) else 0.0
    cache_key = (grammar_file, mtime, authority_schemes, opaque_schemes)

    if cache_key in _INLINE_PARSERS:
        return _INLINE_PARSERS[cache_key]

    with open(grammar_file, encoding="utf-8") as f:
        grammar = f.read()

    if authority_schemes or opaque_schemes:
        custom_uri_rule = build_uri_terminal(
            list(authority_schemes), list(opaque_schemes)
        )
        grammar = re.sub(
            r"^URI\.3:.*$", lambda m: custom_uri_rule, grammar, flags=re.MULTILINE
        )

    inline_grammar = _build_inline_grammar(grammar)
    parser = Lark(
        inline_grammar,
        start="text_content",
        parser="earley",
        ambiguity="resolve",
        propagate_positions=True,
    )
    _INLINE_PARSERS[cache_key] = parser
    _optimize_earley_parser(parser)
    return parser


def parse_inlines(
    source: str,
    grammar_file: str = DEFAULT_GRAMMAR,
) -> list[Node]:
    """
    Parses a string containing only inline formatting directly into a list of AST inline nodes.

    *Parameters:*

    `source`::
      AsciiDoc inline formatting string (e.g. `"*bold* and _italic_"`).
    `grammar_file`::
      File path to the Lark EBNF grammar authority.

    *Returns:*

    List of `Node` AST inline instances.
    """
    if not source:
        return []

    if not _INLINE_TRIGGER_RE.search(source):
        return [Text(source)]

    parser = get_inline_parser(grammar_file=grammar_file)
    try:
        tree = parser.parse(source)
    except UnexpectedInput as e:
        context = e.get_context(source)
        expected_str = _format_expected_terminals(e)
        context_display = f"{context}\n{expected_str}" if expected_str else context
        message = (
            f"Syntax error at line {e.line}, column {e.column}.\n{context_display}"
        )
        raise AsciiDocSyntaxError(
            message, line=e.line, column=e.column, context=context_display
        ) from e
    try:
        result = AsciiDocTransformer().transform(tree)
    except VisitError as e:
        if isinstance(e.orig_exc, AsciiDocSyntaxError):
            raise e.orig_exc from e
        raise
    if isinstance(result, list):
        return result
    elif isinstance(result, Node):
        return [result]
    else:
        return []
