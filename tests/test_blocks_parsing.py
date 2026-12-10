"""
Tests for block-level parsing in AsciiDoc.
"""

import os
import tempfile
import unittest

import pytest

from asciidoctrine.lark_parser import parse_to_ast

pytestmark = pytest.mark.integration


class TestBlocks(unittest.TestCase):
    def setUp(self):
        self._temp_dir_obj = tempfile.TemporaryDirectory()
        self.base_dir = self._temp_dir_obj.name
        with open(os.path.join(self.base_dir, "included.adoc"), "w") as f:
            f.write("This is an *included* file.\n\n* With a list item.\n")

    def tearDown(self):
        self._temp_dir_obj.cleanup()

    def _strip_locations(self, node):
        """Recursively strip 'location' from ASG dict."""
        if isinstance(node, dict):
            node.pop("location", None)
            for value in node.values():
                self._strip_locations(value)
        elif isinstance(node, list):
            for item in node:
                self._strip_locations(item)
        return node

    def test_paragraph(self):
        source = "Hello, world.\n"
        ast = self._strip_locations(parse_to_ast(source).to_dict())
        expected_ast = {
            "name": "document",
            "type": "block",
            "blocks": [
                {
                    "name": "paragraph",
                    "type": "block",
                    "inlines": [
                        {"name": "text", "type": "string", "value": "Hello, world."}
                    ],
                }
            ],
        }
        self.assertEqual(ast, expected_ast)

    def test_listing_delimiters_parameterized(self):
        cases = [
            ("----", "This is a literal block.\n"),
            ("-----", "listing\n"),
            ("------", "Another listing.\n"),
        ]
        for delimiter, content in cases:
            with self.subTest(delimiter=delimiter):
                source = f"{delimiter}\n{content}{delimiter}\n"
                ast = self._strip_locations(parse_to_ast(source).to_dict())
                listing = ast["blocks"][0]
                self.assertEqual(listing["name"], "listing")
                self.assertEqual(listing["form"], "delimited")
                self.assertEqual(listing["delimiter"], delimiter)
                self.assertEqual(listing["inlines"][0]["value"], content.strip())

    def test_outer_listing_location_uses_original_closing_delimiter(self):
        for indent, trailing, newline, expected_col in [
            ("", "", "\n", 4),
            ("  ", "", "\n", 6),
            ("  ", " \t", "\r\n", 6),
        ]:
            with self.subTest(indent=indent, trailing=trailing, newline=newline):
                source = newline.join(
                    (
                        "[source, python]",
                        f"{indent}----",
                        'print("hello")',
                        f"{indent}----{trailing}",
                        "",
                    )
                )
                ast = parse_to_ast(source)

                self.assertEqual(
                    ast.blocks[0].location[1], {"line": 4, "col": expected_col}
                )
                self.assertEqual(ast.location[1], {"line": 4, "col": expected_col})

    def test_ulist(self):
        source = "* one\n* two\n* three\n"
        ast = parse_to_ast(source).to_dict()
        self.assertEqual(ast["blocks"][0]["name"], "list")
        self.assertEqual(ast["blocks"][0]["variant"], "unordered")
        self.assertEqual(len(ast["blocks"][0]["items"]), 3)

    def test_olist(self):
        source = "1. one\n2. two\n3. three\n"
        ast = parse_to_ast(source).to_dict()
        self.assertEqual(ast["blocks"][0]["name"], "list")
        self.assertEqual(ast["blocks"][0]["variant"], "ordered")
        self.assertEqual(len(ast["blocks"][0]["items"]), 3)

    def test_list_continuation_parsing(self):
        source = (
            "* List item 1\n"
            "+\n"
            "This paragraph is continued under list item 1\n"
            "+\n"
            "This second paragraph is also continued!\n"
            "* List item 2\n"
            "** Nested list item 2a\n"
            "+\n"
            "This paragraph continues under 2a\n"
        )
        doc = parse_to_ast(source)
        ast = doc.to_dict()

        blocks = ast["blocks"]
        self.assertEqual(len(blocks), 1)
        self.assertEqual(blocks[0]["name"], "list")

        items = blocks[0]["items"]
        self.assertEqual(len(items), 2)

        item1 = items[0]
        self.assertEqual(len(item1["blocks"]), 2)
        self.assertEqual(item1["blocks"][0]["name"], "paragraph")
        self.assertEqual(
            item1["blocks"][0]["inlines"][0]["value"],
            "This paragraph is continued under list item 1",
        )
        self.assertEqual(item1["blocks"][1]["name"], "paragraph")
        self.assertEqual(
            item1["blocks"][1]["inlines"][0]["value"],
            "This second paragraph is also continued!",
        )

        item2 = items[1]
        self.assertEqual(len(item2["blocks"]), 1)
        nested_list = item2["blocks"][0]
        self.assertEqual(nested_list["name"], "list")
        nested_item = nested_list["items"][0]
        self.assertEqual(nested_item["marker"], "**")

        self.assertEqual(len(nested_item["blocks"]), 1)
        self.assertEqual(nested_item["blocks"][0]["name"], "paragraph")
        self.assertEqual(
            nested_item["blocks"][0]["inlines"][0]["value"],
            "This paragraph continues under 2a",
        )

    def test_source_block_attributes(self):
        source = "[source,python]\n----\ndef foo(): pass\n----\n"
        ast = parse_to_ast(source).to_dict()
        literal = ast["blocks"][0]
        self.assertEqual(literal["name"], "listing")
        self.assertEqual(
            literal["attributes"],
            {
                "style": "source",
                "language": "python",
                "1": "source",
                "2": "python",
                "positional": ["source", "python"],
            },
        )

    def test_listing_metadata_properties(self):
        # 1. Inline title and attributes
        source = '[#my-id,source,python,title="My Title",doctest=True]\n----\ndef foo(): pass\n----\n'
        ast = parse_to_ast(source)
        node = ast.blocks[0]

        # Verify block type
        from asciidoctrine.nodes import Listing

        self.assertTrue(isinstance(node, Listing))

        # Verify programmatic properties
        self.assertEqual(node.id, "my-id")
        self.assertEqual(node.language, "python")
        self.assertEqual(node.style, "source")
        self.assertEqual(node.listing_title, "My Title")
        self.assertEqual(node.attributes.get("doctest"), "True")

        # 2. Block-level title line style
        source_with_title_line = (
            ".Line Title\n[#my-id,source,python]\n----\ndef foo(): pass\n----\n"
        )
        ast_with_title_line = parse_to_ast(source_with_title_line)
        node_with_title_line = ast_with_title_line.blocks[0]
        self.assertEqual(node_with_title_line.listing_title, "Line Title")

        # 3. Mutability of properties
        node.id = "new-id"
        node.language = "ruby"
        node.style = "listing"
        self.assertEqual(node.attributes.get("id"), "new-id")
        self.assertEqual(node.attributes.get("language"), "ruby")
        self.assertEqual(node.attributes.get("style"), "listing")

    def test_section_parsing(self):
        source = "== Section 1\n\nThis is the first section.\n"
        ast = parse_to_ast(source).to_dict()
        section = ast["blocks"][0]
        self.assertEqual(section["name"], "section")
        self.assertEqual(section["title"][0]["value"], "Section 1")

    def test_nested_lists(self):
        source = "* level 1\n** level 2\n* back to 1\n"
        ast = parse_to_ast(source).to_dict()
        self.assertEqual(ast["blocks"][0]["name"], "list")

    def test_admonitions_parameterized(self):
        cases = [
            ("NOTE", "note", "This is a note."),
            ("TIP", "tip", "Here's a helpful tip."),
            ("IMPORTANT", "important", "Pay attention to this."),
            ("WARNING", "warning", "Be careful here."),
            ("CAUTION", "caution", "Proceed with caution."),
            ("  NOTE  ", "note", "Content with whitespace in label."),
        ]
        for label, variant, content in cases:
            with self.subTest(variant=variant):
                source = f"[{label}]\n====\n{content}\n====\n"
                ast = parse_to_ast(source).to_dict()
                self.assertEqual(ast["blocks"][0]["name"], "admonition")
                self.assertEqual(ast["blocks"][0]["variant"], variant)

    def test_admonition_with_list(self):
        source = (
            "[NOTE]\n====\nConsider these points:\n\n"
            "- First point\n- Second point\n====\n"
        )
        ast = parse_to_ast(source).to_dict()
        admonition = ast["blocks"][0]
        child_names = [c["name"] for c in admonition["blocks"]]
        self.assertIn("paragraph", child_names)
        self.assertIn("list", child_names)

    def test_admonition_empty(self):
        source = "[NOTE]\n====\n====\n"
        ast = parse_to_ast(source).to_dict()
        self.assertEqual(ast["blocks"][0]["name"], "admonition")

    def test_admonition_nesting_parameterized(self):
        cases = [
            (
                "paragraphs",
                "[NOTE]\n====\nFirst paragraph.\n\nSecond paragraph.\n====\n",
                lambda self, ast: self.assertGreaterEqual(
                    len(
                        [
                            c
                            for c in ast["blocks"][0]["blocks"]
                            if c["name"] == "paragraph"
                        ]
                    ),
                    2,
                ),
            ),
            (
                "multiple",
                "[NOTE]\n====\nFirst note.\n====\n\n[WARNING]\n====\nA warning.\n====\n",
                lambda self, ast: self.assertEqual(
                    len([c for c in ast["blocks"] if c["name"] == "admonition"]), 2
                ),
            ),
            (
                "nested_admonition",
                "****\n[NOTE]\n====\nNote inside sidebar\n====\n****\n",
                lambda self, ast: self.assertEqual(
                    ast["blocks"][0]["blocks"][0]["name"], "admonition"
                ),
            ),
            (
                "nested_sidebar",
                "[TIP]\n====\n****\nSidebar inside tip\n****\n====\n",
                lambda self, ast: self.assertEqual(
                    ast["blocks"][0]["blocks"][0]["name"], "sidebar"
                ),
            ),
        ]
        for name, source, validator in cases:
            with self.subTest(case=name):
                ast = parse_to_ast(source).to_dict()
                validator(self, ast)

    def test_admonition_with_literal_block(self):
        source = (
            "[TIP]\n====\nHere's some code:\n\n----\ndef hello():\n"
            '    print("world")\n----\n====\n'
        )
        ast = parse_to_ast(source).to_dict()
        admonition = ast["blocks"][0]
        child_names = [c["name"] for c in admonition["blocks"]]
        self.assertIn("paragraph", child_names)
        self.assertIn("listing", child_names)

    def test_admonition_in_section(self):
        source = "== Section Title\n\n[NOTE]\n====\nNote in a section.\n====\n"
        ast = parse_to_ast(source).to_dict()
        section = ast["blocks"][0]
        admonitions = [c for c in section["blocks"] if c["name"] == "admonition"]
        self.assertGreaterEqual(len(admonitions), 1)

    def test_sidebar_basic(self):
        source = "****\nThis is a sidebar.\n****\n"
        ast = parse_to_ast(source).to_dict()
        sidebar = ast["blocks"][0]
        self.assertEqual(sidebar["name"], "sidebar")
        self.assertEqual(
            sidebar["blocks"][0]["inlines"][0]["value"], "This is a sidebar."
        )

    def test_sidebar_nested_content(self):
        source = "****\nSidebar paragraph.\n\n- List item\n\n----\ncode\n----\n****\n"
        ast = parse_to_ast(source).to_dict()
        sidebar = ast["blocks"][0]
        self.assertEqual(sidebar["name"], "sidebar")
        child_names = [c["name"] for c in sidebar["blocks"]]
        self.assertIn("paragraph", child_names)
        self.assertIn("list", child_names)
        self.assertIn("listing", child_names)

    def test_sidebar_empty(self):
        source = "****\n****\n"
        ast = parse_to_ast(source).to_dict()
        self.assertEqual(ast["blocks"][0]["name"], "sidebar")

    def test_sidebar_multiple(self):
        source = "****\nContent 1\n****\n\n****\nContent 2\n****\n"
        ast = parse_to_ast(source).to_dict()
        sidebars = [c for c in ast["blocks"] if c["name"] == "sidebar"]
        self.assertEqual(len(sidebars), 2)

    def test_example_block_basic(self):
        source = "====\nThis is an example block.\n====\n"
        ast = parse_to_ast(source).to_dict()
        self.assertEqual(ast["blocks"][0]["name"], "example")

    def test_example_block_nesting(self):
        source = "====\n****\nSidebar in example\n****\n====\n"
        ast = parse_to_ast(source).to_dict()
        example = ast["blocks"][0]
        self.assertEqual(example["blocks"][0]["name"], "sidebar")

    def test_nested_examples_variable_length(self):
        source = "=====\n====\nnested\n====\n=====\n"
        ast = parse_to_ast(source).to_dict()
        self.assertEqual(ast["blocks"][0]["name"], "example")
        self.assertEqual(ast["blocks"][0]["blocks"][0]["name"], "example")

    def test_admonition_vs_example(self):
        source_adm = "[NOTE]\n====\nNote content\n====\n"
        ast_adm = parse_to_ast(source_adm).to_dict()
        self.assertEqual(ast_adm["blocks"][0]["name"], "admonition")

        source_ex = "====\nExample content\n====\n"
        ast_ex = parse_to_ast(source_ex).to_dict()
        self.assertEqual(ast_ex["blocks"][0]["name"], "example")

    def test_attribute_entry(self):
        source = ":author: Michael Bernstein\n\n"
        ast = parse_to_ast(source).to_dict()
        attr = ast["blocks"][0]
        self.assertEqual(attr["name"], "attribute_entry")
        self.assertEqual(attr["attribute_name"], "author")
        self.assertEqual(attr["value"], "Michael Bernstein")

    def test_attribute_entry_empty(self):
        source = ":myattr:\n\n"
        ast = parse_to_ast(source).to_dict()
        attr = ast["blocks"][0]
        self.assertEqual(attr["name"], "attribute_entry")
        self.assertEqual(attr["attribute_name"], "myattr")
        self.assertEqual(attr["value"], "")

    def test_nested_description_list(self):
        source = "Operating Systems::\n  Linux:::\n    Fedora::\n      Desktop\n"
        ast = self._strip_locations(parse_to_ast(source).to_dict())
        expected = {
            "name": "document",
            "type": "block",
            "blocks": [
                {
                    "name": "descriptionList",
                    "type": "block",
                    "items": [
                        {
                            "name": "descriptionListItem",
                            "type": "block",
                            "terms": [
                                {
                                    "name": "descriptionListTerm",
                                    "type": "inline",
                                    "inlines": [
                                        {
                                            "name": "text",
                                            "type": "string",
                                            "value": "Operating Systems",
                                        }
                                    ],
                                }
                            ],
                            "blocks": [
                                {
                                    "name": "descriptionList",
                                    "type": "block",
                                    "items": [
                                        {
                                            "name": "descriptionListItem",
                                            "type": "block",
                                            "terms": [
                                                {
                                                    "name": "descriptionListTerm",
                                                    "type": "inline",
                                                    "inlines": [
                                                        {
                                                            "name": "text",
                                                            "type": "string",
                                                            "value": "Linux",
                                                        }
                                                    ],
                                                }
                                            ],
                                            "blocks": [
                                                {
                                                    "name": "descriptionList",
                                                    "type": "block",
                                                    "items": [
                                                        {
                                                            "name": "descriptionListItem",
                                                            "type": "block",
                                                            "terms": [
                                                                {
                                                                    "name": "descriptionListTerm",
                                                                    "type": "inline",
                                                                    "inlines": [
                                                                        {
                                                                            "name": "text",
                                                                            "type": "string",
                                                                            "value": "Fedora",
                                                                        }
                                                                    ],
                                                                }
                                                            ],
                                                            "blocks": [
                                                                {
                                                                    "name": "paragraph",
                                                                    "type": "block",
                                                                    "inlines": [
                                                                        {
                                                                            "name": "text",
                                                                            "type": "string",
                                                                            "value": "Desktop",
                                                                        }
                                                                    ],
                                                                }
                                                            ],
                                                        }
                                                    ],
                                                }
                                            ],
                                        }
                                    ],
                                }
                            ],
                        }
                    ],
                }
            ],
        }
        self.assertEqual(ast, expected)

    def test_advanced_table_cells(self):
        source = """
[cols="1,1"]
|===
| cell 1 | cell 2
2+^s| merged bold
|===
"""
        ast = self._strip_locations(parse_to_ast(source).to_dict())
        table = ast["blocks"][0]
        self.assertEqual(table["name"], "table")

        # Row 1
        row1 = table["rows"][0]
        self.assertEqual(len(row1["cells"]), 2)
        cell1 = row1["cells"][0]
        self.assertEqual(cell1.get("colspan", 1), 1)
        self.assertEqual(cell1.get("rowspan", 1), 1)

        # Row 2
        row2 = table["rows"][1]
        self.assertEqual(len(row2["cells"]), 1)
        merged_cell = row2["cells"][0]
        self.assertEqual(merged_cell["colspan"], 2)
        self.assertEqual(merged_cell.get("rowspan", 1), 1)
        self.assertEqual(merged_cell["align"], "center")
        self.assertEqual(merged_cell["align"], "center")
        self.assertEqual(merged_cell["style"], "s")

    def test_block_positional_attributes(self):
        source = """
[source,python,my-custom-test]
----
print("hello")
----
"""
        ast = self._strip_locations(parse_to_ast(source).to_dict())
        block = ast["blocks"][0]
        self.assertEqual(block["name"], "listing")
        # Legacy mappings
        self.assertEqual(block["attributes"]["style"], "source")
        self.assertEqual(block["attributes"]["language"], "python")
        # 1-based string keys
        self.assertEqual(block["attributes"]["1"], "source")
        self.assertEqual(block["attributes"]["2"], "python")
        self.assertEqual(block["attributes"]["3"], "my-custom-test")
        # Positional list key
        self.assertEqual(
            block["attributes"]["positional"], ["source", "python", "my-custom-test"]
        )

    def test_block_positional_attributes_with_empty_slots(self):
        source = """
[, ,third-val]
====
Empty slots test
====
"""
        ast = self._strip_locations(parse_to_ast(source).to_dict())
        block = ast["blocks"][0]
        self.assertEqual(block["attributes"]["3"], "third-val")
        self.assertNotIn("1", block["attributes"])
        self.assertNotIn("2", block["attributes"])
        self.assertEqual(block["attributes"]["positional"], ["third-val"])

    def test_block_positional_attributes_mixed(self):
        source = """
[source,foo=bar,python]
----
print("mixed")
----
"""
        ast = self._strip_locations(parse_to_ast(source).to_dict())
        block = ast["blocks"][0]
        self.assertEqual(block["attributes"]["1"], "source")
        self.assertEqual(block["attributes"]["foo"], "bar")
        self.assertEqual(block["attributes"]["3"], "python")
        self.assertNotIn("2", block["attributes"])
        self.assertEqual(block["attributes"]["positional"], ["source", "python"])

    def test_consecutive_block_attributes_merging(self):
        source = """
[.role-one]
[source,python]
----
print("test")
----
"""
        ast = self._strip_locations(parse_to_ast(source).to_dict())
        block = ast["blocks"][0]
        self.assertEqual(block["name"], "listing")
        self.assertEqual(block["attributes"]["role"], "role-one")
        self.assertEqual(block["attributes"]["style"], "source")
        self.assertEqual(block["attributes"]["language"], "python")

    def test_consecutive_block_attributes_merging_three_lines(self):
        source = """
[#my-id]
[.role-one]
[source,python]
----
print("test")
----
"""
        ast = self._strip_locations(parse_to_ast(source).to_dict())
        block = ast["blocks"][0]
        self.assertEqual(block["name"], "listing")
        self.assertEqual(block["attributes"]["id"], "my-id")
        self.assertEqual(block["attributes"]["role"], "role-one")
        self.assertEqual(block["attributes"]["style"], "source")
        self.assertEqual(block["attributes"]["language"], "python")

    def test_missing_trailing_newline(self):
        # Paragraph lacking trailing newline
        source1 = "= Document\n\nParagraph content"
        ast1 = self._strip_locations(parse_to_ast(source1).to_dict())
        self.assertEqual(ast1["blocks"][0]["name"], "paragraph")
        self.assertEqual(ast1["blocks"][0]["inlines"][0]["value"], "Paragraph content")

        # Listing block lacking trailing newline
        source2 = "= Document\n\n[source,python]\n----\nx = 1\n----"
        ast2 = self._strip_locations(parse_to_ast(source2).to_dict())
        self.assertEqual(ast2["blocks"][0]["name"], "listing")

    def test_invalid_syntax_raises_asciidoc_syntax_error(self):
        from unittest.mock import patch

        from lark.exceptions import UnexpectedInput

        from asciidoctrine import AsciiDocSyntaxError, parse_to_ast

        # Create a mock UnexpectedInput exception
        class MockUnexpectedInput(UnexpectedInput):
            def __init__(self):
                self.line = 5
                self.column = 10

            def get_context(self, text, span=40):
                return "mock_context_info"

        with patch("lark.Lark.parse", side_effect=MockUnexpectedInput()):
            with self.assertRaises(AsciiDocSyntaxError) as context:
                parse_to_ast("dummy source")

        err = context.exception
        self.assertEqual(err.line, 5)
        self.assertEqual(err.column, 10)
        self.assertEqual(err.context, "mock_context_info")
        self.assertIn("Syntax error at line 5, column 10", str(err))

    def test_inline_colons_not_dlist(self):
        source = "A node representing an `include::` directive.\n"
        ast = self._strip_locations(parse_to_ast(source).to_dict())
        expected_ast = {
            "name": "document",
            "type": "block",
            "blocks": [
                {
                    "name": "paragraph",
                    "type": "block",
                    "inlines": [
                        {
                            "name": "text",
                            "type": "string",
                            "value": "A node representing an ",
                        },
                        {
                            "name": "span",
                            "type": "inline",
                            "variant": "code",
                            "form": "constrained",
                            "inlines": [
                                {"name": "text", "type": "string", "value": "include::"}
                            ],
                        },
                        {"name": "text", "type": "string", "value": " directive."},
                    ],
                }
            ],
        }
        self.assertEqual(ast, expected_ast)

    def test_open_blocks_parsing(self):
        import warnings

        # 1. Legacy open block
        legacy_source = "--\nLegacy open block content.\n--\n"
        with self.assertWarns(DeprecationWarning):
            legacy_ast = parse_to_ast(legacy_source).to_dict()
        self.assertEqual(legacy_ast["blocks"][0]["name"], "open")
        self.assertEqual(legacy_ast["blocks"][0]["delimiter"], "--")
        self.assertEqual(legacy_ast["blocks"][0]["blocks"][0]["name"], "paragraph")

        # 2. Standard SDR-1 open block (4 tildes)
        standard_source = "~~~~\nStandard open block content.\n~~~~\n"
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            standard_ast = parse_to_ast(standard_source).to_dict()
            deprecation_warnings = [
                warn
                for warning in w
                if (warn := getattr(warning, "message", warning))
                and issubclass(warning.category, DeprecationWarning)
            ]
            self.assertEqual(len(deprecation_warnings), 0)
        self.assertEqual(standard_ast["blocks"][0]["name"], "open")
        self.assertEqual(standard_ast["blocks"][0]["delimiter"], "~~~~")

        # 3. Long SDR-1 open block (7 tildes)
        long_source = "~~~~~~~\nLong open block.\n~~~~~~~\n"
        long_ast = parse_to_ast(long_source).to_dict()
        self.assertEqual(long_ast["blocks"][0]["name"], "open")
        self.assertEqual(long_ast["blocks"][0]["delimiter"], "~~~~~~~")

        # 4. Nested open blocks of varying length
        nested_source = "~~~~~~\n~~~~\nNested content\n~~~~\n~~~~~~\n"
        nested_ast = parse_to_ast(nested_source).to_dict()
        self.assertEqual(nested_ast["blocks"][0]["name"], "open")
        self.assertEqual(nested_ast["blocks"][0]["delimiter"], "~~~~~~")
        inner_open = nested_ast["blocks"][0]["blocks"][0]
        self.assertEqual(inner_open["name"], "open")
        self.assertEqual(inner_open["delimiter"], "~~~~")
        self.assertEqual(inner_open["blocks"][0]["name"], "paragraph")

        # 5. Nesting legacy inside standard and vice-versa
        mixed_nest_source = "~~~~\n--\nMixed nesting\n--\n~~~~\n"
        with self.assertWarns(DeprecationWarning):
            mixed_nest_ast = parse_to_ast(mixed_nest_source).to_dict()
        self.assertEqual(mixed_nest_ast["blocks"][0]["name"], "open")
        self.assertEqual(mixed_nest_ast["blocks"][0]["delimiter"], "~~~~")
        self.assertEqual(mixed_nest_ast["blocks"][0]["blocks"][0]["name"], "open")
        self.assertEqual(mixed_nest_ast["blocks"][0]["blocks"][0]["delimiter"], "--")

    def test_complex_code_listing_block(self):
        """
        Verify that a listing block containing complex python code with backticks,
        underscores, and asterisks is parsed as a single listing block,
        and is NOT split into normal paragraph/literal blocks.
        """
        source = """[source,python]
----
import sys
from typing import Dict, List, Any
from asciidoctrine import parse_to_ast
from asciidoctrine.resolver import ASGResolver

class MarkdownRenderer:
    \"\"\"
    A custom visitor class that traverses an AsciiDoctrine ASG dictionary
    and compiles it into standard Markdown.
    \"\"\"

    def render(self, node: Dict[str, Any]) -> str:
        if not node:
            return ""

        node_name = node.get("name", "")
        # Dynamically dispatch to render_<node_name> if it exists
        method_name = f"render_{node_name}"
        visitor = getattr(self, method_name, self.generic_render)
        return visitor(node)

    def generic_render(self, node: Dict[str, Any]) -> str:
        # Fallback for unhandled nodes: render child blocks if present
        result = []
        for block in node.get("blocks", []):
            result.append(self.render(block))
        return "\\n\\n".join(result)

    def render_document(self, node: Dict[str, Any]) -> str:
        # Render all children blocks in the document
        blocks = [self.render(b) for b in node.get("blocks", [])]
        return "\\n\\n".join(b for b in blocks if b)

    def render_section(self, node: Dict[str, Any]) -> str:
        # ASG sections have a "level" integer and a "title" list of inline nodes
        level = node.get("level", 1)
        # Markdown headings use '#' prefixes matching the level
        header_prefix = "#" * level

        # Render the section title inlines
        title_inlines = node.get("title", [])
        title_text = "".join(self.render(inline) for inline in title_inlines)

        # Render child blocks of this section
        child_blocks = [self.render(b) for b in node.get("blocks", [])]
        rendered_children = "\\n\\n".join(b for b in child_blocks if b)

        return f"{header_prefix} {title_text}\\n\\n{rendered_children}".strip()

    def render_paragraph(self, node: Dict[str, Any]) -> str:
        # Render all inline children inside the paragraph
        inlines = [self.render(i) for i in node.get("inlines", [])]
        return "".join(inlines)

    def render_text(self, node: Dict[str, Any]) -> str:
        # Simple leaf text node
        return node.get("value", "")

    def render_span(self, node: Dict[str, Any]) -> str:
        # Spans represent formatting wraps like bold, italic, or monospace
        variant = node.get("variant", "text")
        inlines = [self.render(i) for i in node.get("inlines", [])]
        content = "".join(inlines)

        if variant == "strong":
            return f"**{content}**"
        elif variant == "emphasis":
            return f"*{content}*"
        elif variant == "code":
            return f"`{content}`"
        return content

    def render_listing(self, node: Dict[str, Any]) -> str:
        # Listing/source block representation
        lang = node.get("attributes", {}).get("language", "")
        # Listing contents are list of inline text nodes
        inlines = [self.render(i) for i in node.get("inlines", [])]
        code_content = "".join(inlines).strip()
        return f"```{lang}\\n{code_content}\\n```"

    def render_list(self, node: Dict[str, Any]) -> str:
        # Unordered or ordered list container
        variant = node.get("variant", "unordered")
        items = [self.render_list_item(item, variant, i) for i, item in enumerate(node.get("items", []))]
        return "\\n".join(items)

    def render_list_item(self, item: Dict[str, Any], variant: str, index: int) -> str:
        # Render principal text content of list item
        principal_nodes = item.get("principal", [])
        principal_text = "".join(self.render(p) for principal_nodes in principal_nodes for p in (principal_nodes if isinstance(principal_nodes, list) else [principal_nodes]))
        
        # Render any nested sub-blocks inside list item
        sub_blocks = [self.render(b) for b in item.get("blocks", [])]
        rendered_sub = "\\n  ".join(b for b in sub_blocks if b)
        
        prefix = "1." if variant == "ordered" else "*"
        item_text = f"{prefix} {principal_text}"
        if rendered_sub:
            item_text += f"\\n  {rendered_sub}"
        return item_text
----
"""
        ast = parse_to_ast(source).to_dict()
        self.assertEqual(len(ast["blocks"]), 1)
        block = ast["blocks"][0]
        self.assertEqual(block["name"], "listing")
        self.assertEqual(block["form"], "delimited")
        self.assertEqual(block["attributes"]["language"], "python")

    def test_nested_listing_different_lengths(self) -> None:
        source = """[source,asciidoc]
-----
[source,python]
----
print("inner")
----
-----"""
        ast = parse_to_ast(source).to_dict()
        self.assertEqual(len(ast["blocks"]), 1)
        block = ast["blocks"][0]
        self.assertEqual(block["name"], "listing")
        self.assertEqual(block["attributes"]["style"], "source")
        self.assertEqual(block["attributes"]["language"], "asciidoc")
        self.assertEqual(block["delimiter"], "-----")
        self.assertIn(
            '[source,python]\n----\nprint("inner")\n----', block["inlines"][0]["value"]
        )

    def test_nested_literal_different_lengths(self) -> None:
        source = """[style=literal]
.....
[style=another]
....
inner literal
....
....."""
        ast = parse_to_ast(source).to_dict()
        self.assertEqual(len(ast["blocks"]), 1)
        block = ast["blocks"][0]
        self.assertEqual(block["name"], "literal")
        self.assertEqual(block["delimiter"], ".....")
        self.assertIn(
            "[style=another]\n....\ninner literal\n....", block["inlines"][0]["value"]
        )

    def test_nested_passthrough_different_lengths(self) -> None:
        source = """+++++
++++
inner passthrough
++++
+++++"""
        ast = parse_to_ast(source).to_dict()
        self.assertEqual(len(ast["blocks"]), 1)
        block = ast["blocks"][0]
        self.assertEqual(block["name"], "passthrough")
        self.assertEqual(block["delimiter"], "+++++")
        self.assertIn("++++\ninner passthrough\n++++", block["inlines"][0]["value"])

    def test_delimited_comments(self) -> None:
        # 1. Basic parsing
        source = """////
This is a comment.
It should be parsed.
////"""
        doc = parse_to_ast(source)
        ast = doc.to_dict()
        self.assertEqual(len(ast["blocks"]), 1)
        comment_block = ast["blocks"][0]
        self.assertEqual(comment_block["name"], "comment")
        self.assertEqual(comment_block["type"], "block")
        self.assertEqual(
            comment_block["value"], "This is a comment.\nIt should be parsed."
        )

        # 2. ASG resolution (comments should be filtered out)
        from asciidoctrine.resolver import ASGResolver

        resolved_ast = ASGResolver(doc).resolve(doc)
        self.assertEqual(len(resolved_ast["blocks"]), 0)

    def test_collapsible_block(self) -> None:
        source = """.Summary Title
[%collapsible]
====
This content is collapsible.
====
"""
        ast = parse_to_ast(source).to_dict()
        self.assertEqual(len(ast["blocks"]), 1)
        block = ast["blocks"][0]
        self.assertEqual(block["name"], "collapsible")
        self.assertEqual(block["type"], "block")
        self.assertIsInstance(block["title"], list)
        self.assertEqual(block["title"][0]["value"], "Summary Title")
        self.assertEqual(block["blocks"][0]["name"], "paragraph")
        self.assertEqual(
            block["blocks"][0]["inlines"][0]["value"], "This content is collapsible."
        )

        # Test alternative syntax: style="collapsible"
        source2 = """[collapsible]
====
Alternative collapsible.
====
"""
        ast2 = parse_to_ast(source2).to_dict()
        self.assertEqual(ast2["blocks"][0]["name"], "collapsible")

    def test_extended_delimiters_parsing(self):
        source = """*****
Sidebar with 5 asterisks
*****

______
Quote with 6 underscores
______

~~~~~
Open block with 5 tildes
~~~~~
"""
        ast = parse_to_ast(source).to_dict()
        self.assertEqual(len(ast["blocks"]), 3)

        sb = ast["blocks"][0]
        self.assertEqual(sb["name"], "sidebar")
        self.assertEqual(sb["delimiter"], "*****")

        q = ast["blocks"][1]
        self.assertEqual(q["name"], "quote")
        self.assertEqual(q["delimiter"], "______")

        op = ast["blocks"][2]
        self.assertEqual(op["name"], "open")
        self.assertEqual(op["delimiter"], "~~~~~")

    def test_page_break(self):
        source = """First paragraph.

<<<

Second paragraph.
"""
        doc = parse_to_ast(source)
        ast = self._strip_locations(doc.to_dict())
        self.assertEqual(len(ast["blocks"]), 3)
        self.assertEqual(ast["blocks"][0]["name"], "paragraph")
        self.assertEqual(ast["blocks"][1]["name"], "page_break")
        self.assertEqual(ast["blocks"][1]["type"], "block")
        self.assertEqual(ast["blocks"][2]["name"], "paragraph")

        # Standalone page break
        source_standalone = "<<<\n"
        doc_standalone = parse_to_ast(source_standalone)
        ast_standalone = self._strip_locations(doc_standalone.to_dict())
        self.assertEqual(len(ast_standalone["blocks"]), 1)
        self.assertEqual(ast_standalone["blocks"][0]["name"], "page_break")
        self.assertEqual(ast_standalone["blocks"][0]["type"], "block")

        # Page break with longer delimiter (e.g. <<<<)
        source_long = "Para 1\n\n<<<<\n\nPara 2\n"
        doc_long = parse_to_ast(source_long)
        ast_long = self._strip_locations(doc_long.to_dict())
        self.assertEqual(len(ast_long["blocks"]), 3)
        self.assertEqual(ast_long["blocks"][1]["name"], "page_break")

        # Page break location tracking
        pb_node = doc.blocks[1]
        self.assertIsNotNone(pb_node.location)
        self.assertEqual(pb_node.location[0]["line"], 3)

        # ASG Resolver preserves page break
        from asciidoctrine.resolver import ASGResolver

        resolved = ASGResolver(doc).resolve(doc)
        self.assertEqual(len(resolved["blocks"]), 3)
        self.assertEqual(resolved["blocks"][1]["name"], "page_break")

    def test_quote_and_verse_attribution_and_citetitle(self):
        from asciidoctrine.resolver import ASGResolver

        # 1. Delimited quote with positional attributes [quote, author, title]
        source_quote_pos = (
            '[quote, Antoine de Saint-Exupéry, "Airman\'s Odyssey"]\n'
            "____\n"
            "It is in the compelling zest of high adventure...\n"
            "____\n"
        )
        doc = parse_to_ast(source_quote_pos)
        ast = self._strip_locations(doc.to_dict())
        quote_node = ast["blocks"][0]
        self.assertEqual(quote_node["name"], "quote")
        self.assertEqual(quote_node["attribution"], "Antoine de Saint-Exupéry")
        self.assertEqual(quote_node["citetitle"], "Airman's Odyssey")

        asg = ASGResolver(doc).resolve(doc)
        asg_quote = asg["blocks"][0]
        self.assertEqual(asg_quote["name"], "quote")
        self.assertEqual(asg_quote["attribution"], "Antoine de Saint-Exupéry")
        self.assertEqual(asg_quote["citetitle"], "Airman's Odyssey")

        # 2. Delimited quote with named attributes [attribution="...", citetitle="..."]
        source_quote_named = (
            '[attribution="Albert Einstein", citetitle="Relativity"]\n'
            "____\n"
            "Imagination is more important than knowledge.\n"
            "____\n"
        )
        doc_named = parse_to_ast(source_quote_named)
        asg_named = ASGResolver(doc_named).resolve(doc_named)
        quote_named = asg_named["blocks"][0]
        self.assertEqual(quote_named["name"], "quote")
        self.assertEqual(quote_named["attribution"], "Albert Einstein")
        self.assertEqual(quote_named["citetitle"], "Relativity")

        # 3. Delimited verse with positional attributes [verse, author, title]
        source_verse_pos = (
            '[verse, Carl Sandburg, "Fog"]\n'
            "____\n"
            "The fog comes\n"
            "on little cat feet.\n"
            "____\n"
        )
        doc_verse = parse_to_ast(source_verse_pos)
        asg_verse = ASGResolver(doc_verse).resolve(doc_verse)
        verse_node = asg_verse["blocks"][0]
        self.assertEqual(verse_node["name"], "verse")
        self.assertEqual(verse_node["attribution"], "Carl Sandburg")
        self.assertEqual(verse_node["citetitle"], "Fog")

        # 4. Paragraph quote with positional attributes
        source_para_quote = (
            "[quote, Douglas Adams, The Hitchhiker's Guide to the Galaxy]\n"
            "Don't Panic.\n"
        )
        doc_pq = parse_to_ast(source_para_quote)
        asg_pq = ASGResolver(doc_pq).resolve(doc_pq)
        pq_node = asg_pq["blocks"][0]
        self.assertEqual(pq_node["name"], "quote")
        self.assertEqual(pq_node["attribution"], "Douglas Adams")
        self.assertEqual(pq_node["citetitle"], "The Hitchhiker's Guide to the Galaxy")

    def test_dlist_continuation_multiple_blocks(self):
        source = (
            "AST (Abstract Syntax Tree)::\n"
            "Raw hierarchical parse tree generated directly by Lark grammar rules.\n"
            "+\n"
            "It preserves concrete syntax tokens and source offsets before resolution.\n"
        )
        doc = parse_to_ast(source)
        ast = doc.to_dict()
        self.assertEqual(ast["blocks"][0]["name"], "descriptionList")
        item = ast["blocks"][0]["items"][0]
        self.assertEqual(len(item["blocks"]), 2)
        self.assertEqual(item["blocks"][0]["name"], "paragraph")
        self.assertEqual(
            item["blocks"][0]["inlines"][0]["value"],
            "Raw hierarchical parse tree generated directly by Lark grammar rules.",
        )
        self.assertEqual(item["blocks"][1]["name"], "paragraph")
        self.assertEqual(
            item["blocks"][1]["inlines"][0]["value"],
            "It preserves concrete syntax tokens and source offsets before resolution.",
        )

    def test_listing_block_inline_callouts_explicit(self):
        source = "[source,python]\n----\nimport os # <1>\nsys.exit(0) # <2> <3>\n----\n"
        doc = parse_to_ast(source)
        ast = self._strip_locations(doc.to_dict())
        listing = ast["blocks"][0]
        self.assertEqual(listing["name"], "listing")
        expected_inlines = [
            {"name": "text", "type": "string", "value": "import os"},
            {"name": "callout", "type": "inline", "value": 1},
            {"name": "text", "type": "string", "value": "\nsys.exit(0)"},
            {"name": "callout", "type": "inline", "value": 2},
            {"name": "callout", "type": "inline", "value": 3},
        ]
        self.assertEqual(listing["inlines"], expected_inlines)

    def test_listing_block_inline_callouts_auto_and_comments(self):
        source = (
            "----\n"
            "line 1 // <.>\n"
            "line 2 /* <5> */\n"
            "line 3 <!-- <.> -->\n"
            "line 4 <!--7-->\n"
            "----\n"
        )
        doc = parse_to_ast(source)
        ast = self._strip_locations(doc.to_dict())
        listing = ast["blocks"][0]
        self.assertEqual(listing["name"], "listing")
        expected_inlines = [
            {"name": "text", "type": "string", "value": "line 1"},
            {"name": "callout", "type": "inline", "value": 1},
            {"name": "text", "type": "string", "value": "\nline 2"},
            {"name": "callout", "type": "inline", "value": 5},
            {"name": "text", "type": "string", "value": "\nline 3"},
            {"name": "callout", "type": "inline", "value": 6},
            {"name": "text", "type": "string", "value": "\nline 4"},
            {"name": "callout", "type": "inline", "value": 7},
        ]
        self.assertEqual(listing["inlines"], expected_inlines)

    def test_table_with_asciidoc_cells_containing_listing_blocks(self):
        source = """[cols="1,1"]
|===
| Problematic | Correct

a|
[source,python]
----
def foo():
    pass
----

a|
[source,python]
----
def bar():
    pass
----
|===
"""
        doc = parse_to_ast(source)
        ast = self._strip_locations(doc.to_dict())
        self.assertEqual(len(ast["blocks"]), 1)
        table = ast["blocks"][0]
        self.assertEqual(table["name"], "table")
        self.assertEqual(len(table["rows"]), 2)
        # Row 1 has 2 header/text cells
        row1 = table["rows"][0]
        self.assertEqual(len(row1["cells"]), 2)
        # Row 2 has 2 AsciiDoc cells containing listing blocks
        row2 = table["rows"][1]
        self.assertEqual(len(row2["cells"]), 2)
        cell1 = row2["cells"][0]
        self.assertEqual(cell1["style"], "a")
        self.assertEqual(len(cell1["blocks"]), 1)
        self.assertEqual(cell1["blocks"][0]["name"], "listing")
        cell2 = row2["cells"][1]
        self.assertEqual(cell2["style"], "a")
        self.assertEqual(len(cell2["blocks"]), 1)
        self.assertEqual(cell2["blocks"][0]["name"], "listing")


if __name__ == "__main__":
    unittest.main()


def test_parsed_listing_block_callouts():
    """Integration: callout markers inside a real parsed listing block are correctly split."""
    source = (
        "[source,ruby]\n"
        "----\n"
        "require 'json' # <1>\n"
        "puts JSON.generate({ok: true}) # <2>\n"
        "----\n"
    )
    doc = parse_to_ast(source)
    listing = doc.blocks[0]
    assert len(listing.inlines) == 4
    assert listing.inlines[0].value == "require 'json'"
    assert listing.inlines[1].value == 1
    assert listing.inlines[2].value == "\nputs JSON.generate({ok: true})"
    assert listing.inlines[3].value == 2
    assert listing.callouts == {1: [1], 2: [2]}
    assert listing.stripped_code == "require 'json'\nputs JSON.generate({ok: true})"


def test_table_inside_listing_block_remains_literal():
    from asciidoctrine.nodes import Listing

    content = """[source,asciidoc]
----
[cols="1,2"]
|===
| A | B
| 1 | 2
|===
----"""
    doc = parse_to_ast(content)
    assert len(doc.blocks) == 1
    assert isinstance(doc.blocks[0], Listing)
    assert "|===" in doc.blocks[0].code
    assert "ASCIIDOCTRINE_OUTER" not in doc.blocks[0].code


def test_table_inside_literal_block_remains_literal():
    from asciidoctrine.nodes import Literal

    content = """....
|===
| A | B
|===
...."""
    doc = parse_to_ast(content)
    assert len(doc.blocks) == 1
    assert isinstance(doc.blocks[0], Literal)
    assert "|===" in doc.blocks[0].code
    assert "ASCIIDOCTRINE_OUTER" not in doc.blocks[0].code


def test_table_inside_passthrough_block_remains_literal():
    from asciidoctrine.nodes import Passthrough

    content = """++++
|===
| A | B
|===
++++"""
    doc = parse_to_ast(content)
    assert len(doc.blocks) == 1
    assert isinstance(doc.blocks[0], Passthrough)
    assert "|===" in doc.blocks[0].inlines[0].value
    assert "ASCIIDOCTRINE_OUTER" not in doc.blocks[0].inlines[0].value


def test_ordered_list_with_leading_dots_not_eaten_as_titles():
    text = ". Item 1\n. Item 2\n. Item 3\n. Item 4\n"
    ast = parse_to_ast(text)
    assert len(ast.blocks) == 1
    assert ast.blocks[0].name == "list"
    assert ast.blocks[0].variant == "ordered"
    assert len(ast.blocks[0].items) == 4
    assert ast.blocks[0].title is None
    for item in ast.blocks[0].items:
        assert item.title is None


def test_indented_continuation_merged_into_unordered_list_item_principal():
    """Contiguous indented line directly following a ulist marker is folded
    into the list item's principal text (AsciiDoc spec: Multiline principal text)."""
    text = "* Item 1\n  continuation of item 1\n* Item 2\n"
    ast = parse_to_ast(text)
    # List is intact — not broken into multiple top-level lists
    assert len(ast.blocks) == 1
    assert ast.blocks[0].name == "list"
    assert len(ast.blocks[0].items) == 2
    item1 = ast.blocks[0].items[0]
    # Continuation line is in principal, NOT in blocks
    assert item1.blocks == []
    principal_text = "".join(n.value for n in item1.principal if hasattr(n, "value"))
    assert "Item 1" in principal_text
    assert "continuation of item 1" in principal_text


def test_indented_continuation_merged_into_ordered_list_item_principal():
    """Contiguous indented line directly following an olist marker is folded
    into the list item's principal text."""
    text = ". Item 1\n  continuation of item 1\n. Item 2\n"
    ast = parse_to_ast(text)
    assert len(ast.blocks) == 1
    assert ast.blocks[0].name == "list"
    assert ast.blocks[0].variant == "ordered"
    assert len(ast.blocks[0].items) == 2
    item1 = ast.blocks[0].items[0]
    assert item1.blocks == []
    principal_text = "".join(n.value for n in item1.principal if hasattr(n, "value"))
    assert "Item 1" in principal_text
    assert "continuation of item 1" in principal_text


def test_multiple_indented_continuations_merged_into_list_item_principal():
    """Multiple consecutive indented continuation lines are all folded into
    principal, joined by newline characters."""
    text = "* Item 1\n  line 1\n  line 2\n* Item 2\n"
    ast = parse_to_ast(text)
    assert len(ast.blocks) == 1
    assert ast.blocks[0].name == "list"
    assert len(ast.blocks[0].items) == 2
    item1 = ast.blocks[0].items[0]
    assert item1.blocks == []
    principal_text = "".join(n.value for n in item1.principal if hasattr(n, "value"))
    assert "Item 1" in principal_text
    assert "line 1" in principal_text
    assert "line 2" in principal_text


def test_checkbox_list_item_with_indented_continuation_in_principal():
    """Indented continuation line after a checkbox list item is folded into
    the item's principal text, not placed in blocks."""
    text = "* [*] Item 1\n  continuation\n* [ ] Item 2\n"
    ast = parse_to_ast(text)
    assert len(ast.blocks) == 1
    assert ast.blocks[0].name == "list"
    assert len(ast.blocks[0].items) == 2
    item1 = ast.blocks[0].items[0]
    assert item1.checked is True
    assert item1.blocks == []
    principal_text = "".join(n.value for n in item1.principal if hasattr(n, "value"))
    assert "Item 1" in principal_text
    assert "continuation" in principal_text


def test_callout_list_item_with_indented_continuation_in_principal():
    """Indented continuation line after a callout list item is folded into
    the item's principal text, not placed in blocks."""
    text = "<1> Item 1\n  continuation\n<2> Item 2\n"
    ast = parse_to_ast(text)
    assert len(ast.blocks) == 1
    assert ast.blocks[0].name == "calloutList"
    assert len(ast.blocks[0].items) == 2
    item1 = ast.blocks[0].items[0]
    assert item1.value == 1
    assert item1.blocks == []
    principal_text = "".join(n.value for n in item1.principal if hasattr(n, "value"))
    assert "Item 1" in principal_text
    assert "continuation" in principal_text


def test_indented_literal_with_blank_line_not_attached_to_list_item():
    """An indented literal separated by a blank line is not attached to the list item;
    the list closes and the literal is a top-level block."""
    text = "* Item 1\n\n  indented literal\n* Item 2\n"
    ast = parse_to_ast(text)
    # List is broken by the blank line + indented literal
    assert len(ast.blocks) == 3
    assert ast.blocks[0].name == "list"
    assert len(ast.blocks[0].items) == 1
    assert ast.blocks[1].name == "literal"
    assert ast.blocks[2].name == "list"
    assert len(ast.blocks[2].items) == 1


def test_discrete_heading_parsing():
    """Verify that a [discrete] heading produces a DiscreteHeading node with correct attributes and to_dict serialization."""
    from asciidoctrine.nodes import DiscreteHeading, Text, Title

    source = "[discrete]\n== Discrete Heading\n"
    doc = parse_to_ast(source)
    assert len(doc.blocks) == 1
    heading = doc.blocks[0]
    assert isinstance(heading, DiscreteHeading)
    assert heading.name == "heading"
    assert heading.level == 1

    d = heading.to_dict()
    assert d["name"] == "heading"
    assert d["type"] == "block"
    assert d["level"] == 1
    assert "inlines" not in d
    assert d["title"][0]["value"] == "Discrete Heading"

    # Also verify isolated to_dict() matches ASG schema exactly
    standalone = DiscreteHeading(level=2, title=Title([Text("Standalone")]))
    assert standalone.to_dict() == {
        "name": "heading",
        "type": "block",
        "level": 2,
        "title": [{"name": "text", "type": "string", "value": "Standalone"}],
    }


def test_discrete_heading_inside_section():
    """A [discrete] heading inside a section must not split the section or steal content."""
    src = (
        "== My Section\n\n[discrete]\n=== A Floating Heading\n\nFollowing paragraph.\n"
    )
    doc = parse_to_ast(src)

    # Document should contain exactly one Section at level 1
    sections = [b for b in doc.blocks if b.name == "section"]
    assert len(sections) == 1, f"Expected 1 section, got {len(sections)}"

    section = sections[0]
    assert section.level == 1

    # DiscreteHeading (name="heading") should be inside the section
    headings = [b for b in section.blocks if b.name == "heading"]
    assert len(headings) == 1, (
        f"Expected 1 discrete heading in section, got {len(headings)}"
    )
    assert headings[0].level == 2

    # Following paragraph should also be inside the section (not stolen)
    paragraphs = [b for b in section.blocks if b.name == "paragraph"]
    assert len(paragraphs) == 1, (
        f"Expected following paragraph to remain in section, got {len(paragraphs)} paragraphs"
    )


def test_image_block_macro_parsing_and_asg():
    """Verify image:: block macro emits form='macro' and preserves target/attributes in ASG."""
    from asciidoctrine.nodes import Image
    from asciidoctrine.resolver import ASGResolver

    src = "image::sunset.jpg[Sunset, width=400, height=300]\n"
    doc = parse_to_ast(src)
    assert len(doc.blocks) == 1
    node = doc.blocks[0]
    assert isinstance(node, Image)
    assert node.name == "image"
    assert node.type == "block"
    assert node.form == "macro"
    assert node.target == "sunset.jpg"
    assert Image.form == "macro"

    # Direct to_dict() check on raw AST
    d = node.to_dict()
    assert d["name"] == "image"
    assert d["type"] == "block"
    assert d["form"] == "macro"
    assert d["target"] == "sunset.jpg"
    assert d["attributes"]["alt"] == "Sunset"
    assert d["attributes"]["width"] == "400"
    assert d["attributes"]["height"] == "300"

    # Resolver round-trip check
    resolver = ASGResolver(doc)
    asg = resolver.resolve(doc)
    asg_block = asg["blocks"][0]
    assert asg_block["name"] == "image"
    assert asg_block["type"] == "block"
    assert asg_block["form"] == "macro"
    assert asg_block["target"] == "sunset.jpg"
    assert asg_block["attributes"] == {"alt": "Sunset", "width": "400", "height": "300"}


def test_audio_block_macro_parsing_and_asg():
    """Verify audio:: block macro emits form='macro' and preserves target/attributes in ASG."""
    from asciidoctrine.nodes import Audio
    from asciidoctrine.resolver import ASGResolver

    src = 'audio::podcast.mp3[autoplay=true, title="Episode 1"]\n'
    doc = parse_to_ast(src)
    assert len(doc.blocks) == 1
    node = doc.blocks[0]
    assert isinstance(node, Audio)
    assert node.name == "audio"
    assert node.type == "block"
    assert node.form == "macro"
    assert node.target == "podcast.mp3"
    assert Audio.form == "macro"

    # Direct to_dict() check
    d = node.to_dict()
    assert d["name"] == "audio"
    assert d["type"] == "block"
    assert d["form"] == "macro"
    assert d["target"] == "podcast.mp3"
    assert d["attributes"] == {"autoplay": "true", "title": "Episode 1"}

    # Resolver round-trip check
    resolver = ASGResolver(doc)
    asg = resolver.resolve(doc)
    asg_block = asg["blocks"][0]
    assert asg_block["name"] == "audio"
    assert asg_block["type"] == "block"
    assert asg_block["form"] == "macro"
    assert asg_block["target"] == "podcast.mp3"
    assert asg_block["attributes"] == {"autoplay": "true", "title": "Episode 1"}


def test_video_block_macro_parsing_and_asg():
    """Verify video:: block macro emits form='macro' and preserves target/attributes in ASG."""
    from asciidoctrine.nodes import Video
    from asciidoctrine.resolver import ASGResolver

    src = "video::screencast.mp4[width=640, height=360, controls=true]\n"
    doc = parse_to_ast(src)
    assert len(doc.blocks) == 1
    node = doc.blocks[0]
    assert isinstance(node, Video)
    assert node.name == "video"
    assert node.type == "block"
    assert node.form == "macro"
    assert node.target == "screencast.mp4"
    assert Video.form == "macro"

    # Direct to_dict() check
    d = node.to_dict()
    assert d["name"] == "video"
    assert d["type"] == "block"
    assert d["form"] == "macro"
    assert d["target"] == "screencast.mp4"
    assert d["attributes"] == {"width": "640", "height": "360", "controls": "true"}

    # Resolver round-trip check
    resolver = ASGResolver(doc)
    asg = resolver.resolve(doc)
    asg_block = asg["blocks"][0]
    assert asg_block["name"] == "video"
    assert asg_block["type"] == "block"
    assert asg_block["form"] == "macro"
    assert asg_block["target"] == "screencast.mp4"
    assert asg_block["attributes"] == {
        "width": "640",
        "height": "360",
        "controls": "true",
    }


def test_toc_block_macro_parsing_and_asg():
    """Verify toc:: block macro emits form='macro' and preserves target/attributes in ASG."""
    from asciidoctrine.nodes import Toc
    from asciidoctrine.resolver import ASGResolver

    src = 'toc::[levels=3, title="Table of Contents"]\n'
    doc = parse_to_ast(src)
    assert len(doc.blocks) == 1
    node = doc.blocks[0]
    assert isinstance(node, Toc)
    assert node.name == "toc"
    assert node.type == "block"
    assert node.form == "macro"
    assert node.target == ""
    assert Toc.form == "macro"

    # Direct to_dict() check
    d = node.to_dict()
    assert d["name"] == "toc"
    assert d["type"] == "block"
    assert d["form"] == "macro"
    assert d["target"] == ""
    assert d["attributes"] == {"levels": "3", "title": "Table of Contents"}

    # Resolver round-trip check
    resolver = ASGResolver(doc)
    asg = resolver.resolve(doc)
    asg_block = asg["blocks"][0]
    assert asg_block["name"] == "toc"
    assert asg_block["type"] == "block"
    assert asg_block["form"] == "macro"
    assert asg_block["target"] == ""
    assert asg_block["attributes"] == {"levels": "3", "title": "Table of Contents"}


def test_block_macros_class_attributes_and_isolated_to_dict():
    """Verify Image, Audio, Video, Toc class attributes and isolated to_dict conform to blockMacro schema."""
    from asciidoctrine.nodes import Audio, Image, Toc, Video

    assert Image.form == "macro"
    assert Audio.form == "macro"
    assert Video.form == "macro"
    assert Toc.form == "macro"

    img = Image(target="sun.png", alt="Sun", attributes={"width": "200"})
    assert img.to_dict() == {
        "name": "image",
        "type": "block",
        "form": "macro",
        "target": "sun.png",
        "attributes": {"alt": "Sun", "width": "200"},
    }

    audio = Audio(target="song.ogg", attributes={"autoplay": "true"})
    assert audio.to_dict() == {
        "name": "audio",
        "type": "block",
        "form": "macro",
        "target": "song.ogg",
        "attributes": {"autoplay": "true"},
    }

    video = Video(target="movie.webm", attributes={"controls": "true"})
    assert video.to_dict() == {
        "name": "video",
        "type": "block",
        "form": "macro",
        "target": "movie.webm",
        "attributes": {"controls": "true"},
    }

    toc = Toc(target="", attributes={"levels": "2"})
    assert toc.to_dict() == {
        "name": "toc",
        "type": "block",
        "form": "macro",
        "target": "",
        "attributes": {"levels": "2"},
    }


def test_block_macros_form_invariance():
    """Verify Image, Audio, Video, and Toc instances reject form in constructor and emit form='macro'."""
    import pytest

    from asciidoctrine.nodes import Audio, Image, Toc, Video

    # Constructor rejection of mutable form parameter
    with pytest.raises(TypeError):
        Image(target="img.png", form="inline")  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        Audio(target="audio.mp3", form="inline")  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        Video(target="video.mp4", form="inline")  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        Toc(target="", form="inline")  # type: ignore[call-arg]

    # Verification of class and instance invariant form="macro"
    for cls, inst in [
        (Image, Image(target="img.png")),
        (Audio, Audio(target="audio.mp3")),
        (Video, Video(target="video.mp4")),
        (Toc, Toc()),
    ]:
        assert cls.form == "macro"
        assert inst.form == "macro"
        assert inst.to_dict()["form"] == "macro"


def test_macro_target_attribute_substitution():
    """Verify target attribute substitution in generic_visit when resolving block macros via ASGResolver."""
    from asciidoctrine.nodes import Audio, Image, Video
    from asciidoctrine.resolver import ASGResolver

    src = (
        ":imagesdir: photos\n"
        ":audiodir: sounds\n"
        ":videodir: movies\n"
        "\n"
        "image::{imagesdir}/photo.jpg[Alt text]\n"
        "\n"
        "audio::{audiodir}/song.mp3[]\n"
        "\n"
        "video::{videodir}/movie.mp4[]\n"
    )
    doc = parse_to_ast(src)

    # Pre-resolution checks: raw AST retains attribute reference syntax
    macro_blocks = [b for b in doc.blocks if isinstance(b, (Image, Audio, Video))]
    assert len(macro_blocks) == 3
    img_node, audio_node, video_node = macro_blocks
    assert img_node.target == "{imagesdir}/photo.jpg"
    assert audio_node.target == "{audiodir}/song.mp3"
    assert video_node.target == "{videodir}/movie.mp4"

    # Resolve via ASGResolver
    resolver = ASGResolver(doc)
    asg = resolver.resolve(doc)

    resolved_macros = [
        b for b in asg["blocks"] if b.get("name") in ("image", "audio", "video")
    ]
    assert len(resolved_macros) == 3
    assert resolved_macros[0]["name"] == "image"
    assert resolved_macros[0]["target"] == "photos/photo.jpg"
    assert resolved_macros[0]["form"] == "macro"
    assert resolved_macros[1]["name"] == "audio"
    assert resolved_macros[1]["target"] == "sounds/song.mp3"
    assert resolved_macros[1]["form"] == "macro"
    assert resolved_macros[2]["name"] == "video"
    assert resolved_macros[2]["target"] == "movies/movie.mp4"
    assert resolved_macros[2]["form"] == "macro"


def test_ordered_list_numeration_styles():
    """Verify ordered lists parse [loweralpha], [upperalpha], [lowerroman], [upperroman], and [arabic]."""
    for style in ("loweralpha", "upperalpha", "lowerroman", "upperroman", "arabic"):
        src = f"[{style}]\n. First\n. Second\n"
        doc = parse_to_ast(src)
        olist = doc.blocks[0]
        assert getattr(olist, "name", "") == "list"
        assert getattr(olist, "variant", "") == "ordered"
        assert getattr(olist, "numeration", None) == style
        d = olist.to_dict()
        assert d["numeration"] == style


def test_ordered_list_start_offset():
    """Verify ordered lists parse start=N attribute and set List.start."""
    src = "[start=5]\n. First\n. Second\n"
    doc = parse_to_ast(src)
    olist = doc.blocks[0]
    assert getattr(olist, "start", None) == 5
    d = olist.to_dict()
    assert d["start"] == 5


def test_ordered_list_reversed_option():
    """Verify ordered lists parse %reversed option and set List.reversed."""
    for header in ("[%reversed]", "[reversed]", "[options=reversed]"):
        src = f"{header}\n. First\n. Second\n"
        doc = parse_to_ast(src)
        olist = doc.blocks[0]
        assert getattr(olist, "reversed", False) is True
        d = olist.to_dict()
        assert d.get("reversed") is True


def test_ordered_list_combined_attributes():
    """Verify combined style, start offset, and %reversed on an ordered list."""
    src = "[loweralpha, start=3, %reversed]\n. Gamma\n. Beta\n. Alpha\n"
    doc = parse_to_ast(src)
    olist = doc.blocks[0]
    assert getattr(olist, "numeration", None) == "loweralpha"
    assert getattr(olist, "start", None) == 3
    assert getattr(olist, "reversed", False) is True
    d = olist.to_dict()
    assert d["numeration"] == "loweralpha"
    assert d["start"] == 3
    assert d.get("reversed") is True


def test_checklist_item_checked_attribute_in_asg():
    """Verify checklist items carry checked boolean in ASG to_dict()."""
    src = "* [ ] Unchecked\n* [x] Checked x\n* [*] Checked star\n* [X] Checked upper X\n* Plain item\n"
    doc = parse_to_ast(src)
    ulist = doc.blocks[0]
    items = ulist.items
    assert len(items) == 5

    assert items[0].checked is False
    assert items[0].to_dict()["checked"] is False

    assert items[1].checked is True
    assert items[1].to_dict()["checked"] is True

    assert items[2].checked is True
    assert items[2].to_dict()["checked"] is True

    assert items[3].checked is True
    assert items[3].to_dict()["checked"] is True

    assert items[4].checked is None
    assert "checked" not in items[4].to_dict()


def test_ordered_list_with_checklist():
    """Verify checklist syntax works on ordered list items as well."""
    src = ". [ ] Step 1\n. [x] Step 2\n"
    doc = parse_to_ast(src)
    olist = doc.blocks[0]
    assert len(olist.items) == 2
    assert olist.items[0].checked is False
    assert olist.items[0].to_dict()["checked"] is False
    assert olist.items[1].checked is True
    assert olist.items[1].to_dict()["checked"] is True


def test_list_and_listitem_nodes_isolated_to_dict():
    """Verify List and ListItem class attributes and isolated to_dict conform to specs."""
    from asciidoctrine.nodes import List, ListItem, Text

    item1 = ListItem(marker=".", principal=[Text("Item 1")], checked=False)
    item2 = ListItem(marker=".", principal=[Text("Item 2")], checked=True)
    item3 = ListItem(marker=".", principal=[Text("Plain item")])

    assert item1.to_dict()["checked"] is False
    assert item2.to_dict()["checked"] is True
    assert "checked" not in item3.to_dict()

    olist = List(
        variant="ordered",
        marker=".",
        items=[item1, item2],
        numeration="lowerroman",
        start=4,
        reversed=True,
    )
    assert olist.numeration == "lowerroman"
    assert olist.start == 4
    assert olist.reversed is True

    d = olist.to_dict()
    assert d["name"] == "list"
    assert d["type"] == "block"
    assert d["variant"] == "ordered"
    assert d["marker"] == "."
    assert d["numeration"] == "lowerroman"
    assert d["start"] == 4
    assert d["reversed"] is True


def test_section_and_discrete_heading_absolute_level_attribute():
    """Verify Section and DiscreteHeading accept absolute_level and serialize it to 'absolute-level' in ASG."""
    from asciidoctrine.nodes import DiscreteHeading, Section, Text, Title

    # Section with absolute_level
    sec = Section(level=1, title=Title([Text("Section Title")]), absolute_level=3)
    assert sec.absolute_level == 3
    d_sec = sec.to_dict()
    assert d_sec["absolute-level"] == 3
    assert d_sec["level"] == 1

    # DiscreteHeading with absolute_level
    heading = DiscreteHeading(
        level=2, title=Title([Text("Floating Title")]), absolute_level=5
    )
    assert heading.absolute_level == 5
    d_heading = heading.to_dict()
    assert d_heading["absolute-level"] == 5
    assert d_heading["level"] == 2

    # Absence of absolute_level preserves existing behaviour
    sec_plain = Section(level=1, title=Title([Text("Plain Section")]))
    assert sec_plain.absolute_level is None
    assert "absolute-level" not in sec_plain.to_dict()

    heading_plain = DiscreteHeading(level=2, title=Title([Text("Plain Heading")]))
    assert heading_plain.absolute_level is None
    assert "absolute-level" not in heading_plain.to_dict()


def test_absolute_level_parsing_and_depth_contexts():
    """Verify absolute-level parsing in depth-1, depth-3, and depth-5 contexts."""
    from asciidoctrine.nodes import DiscreteHeading, Section

    # Depth-1 context
    src1 = "[absolute-level=4]\n== Depth 1 Section\n"
    doc1 = parse_to_ast(src1)
    sec1 = doc1.blocks[0]
    assert isinstance(sec1, Section)
    assert sec1.level == 1
    assert sec1.absolute_level == 4
    assert sec1.to_dict()["absolute-level"] == 4

    # Depth-3 context (Section at level 3, absolute-level=2)
    src3 = (
        "== Level 1\n\n"
        "=== Level 2\n\n"
        "[absolute-level=2]\n"
        "==== Depth 3 Section\n\n"
        "Content here.\n"
    )
    doc3 = parse_to_ast(src3)
    sec_lvl1 = doc3.blocks[0]
    assert isinstance(sec_lvl1, Section)
    sec_lvl2 = sec_lvl1.blocks[0]
    assert isinstance(sec_lvl2, Section)
    sec_lvl3 = sec_lvl2.blocks[0]
    assert isinstance(sec_lvl3, Section)
    assert sec_lvl3.level == 3
    assert sec_lvl3.absolute_level == 2
    assert sec_lvl3.to_dict()["absolute-level"] == 2

    # Depth-5 context (Section at level 5, absolute-level=1)
    src5 = (
        "== Level 1\n\n"
        "=== Level 2\n\n"
        "==== Level 3\n\n"
        "===== Level 4\n\n"
        "[absolute-level=1]\n"
        "====== Depth 5 Section\n"
    )
    doc5 = parse_to_ast(src5)
    s1 = doc5.blocks[0]
    s2 = s1.blocks[0]
    s3 = s2.blocks[0]
    s4 = s3.blocks[0]
    s5 = s4.blocks[0]
    assert isinstance(s5, Section)
    assert s5.level == 5
    assert s5.absolute_level == 1
    assert s5.to_dict()["absolute-level"] == 1

    # Discrete heading with absolute-level
    src_dh = "[discrete, absolute-level=3]\n=== Floating Heading\n"
    doc_dh = parse_to_ast(src_dh)
    dh = doc_dh.blocks[0]
    assert isinstance(dh, DiscreteHeading)
    assert dh.level == 2
    assert dh.absolute_level == 3
    assert dh.to_dict()["absolute-level"] == 3


def test_absolute_level_validation_strict_mode():
    """Verify out-of-range values raise AsciiDocSyntaxError in strict mode."""
    import pytest

    from asciidoctrine.lark_parser import AsciiDocSyntaxError
    from asciidoctrine.nodes import DiscreteHeading, Section

    # Parser in strict mode (strict=True)
    with pytest.raises(AsciiDocSyntaxError):
        parse_to_ast("[absolute-level=0]\n== Section\n", strict=True)

    with pytest.raises(AsciiDocSyntaxError):
        parse_to_ast("[absolute-level=7]\n== Section\n", strict=True)

    with pytest.raises(AsciiDocSyntaxError):
        parse_to_ast("[discrete, absolute-level=0]\n== Heading\n", strict=True)

    with pytest.raises(AsciiDocSyntaxError):
        parse_to_ast("[discrete, absolute-level=8]\n== Heading\n", strict=True)

    # Node constructors in strict mode
    with pytest.raises(AsciiDocSyntaxError):
        Section(level=1, absolute_level=0, strict=True)

    with pytest.raises(AsciiDocSyntaxError):
        Section(level=1, absolute_level=7, strict=True)

    with pytest.raises(AsciiDocSyntaxError):
        DiscreteHeading(level=1, absolute_level=0, strict=True)

    with pytest.raises(AsciiDocSyntaxError):
        DiscreteHeading(level=1, absolute_level=9, strict=True)

    # Setter in strict mode
    sec = Section(level=1)
    with pytest.raises(AsciiDocSyntaxError):
        sec.set_absolute_level(7, strict=True)


def test_absolute_level_validation_default_mode():
    """Verify out-of-range values clamp to [1, 6] and emit UserWarning in default mode."""
    import warnings

    from asciidoctrine.nodes import DiscreteHeading, Section

    # Parse in default/permissive mode (strict=False)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        doc_low = parse_to_ast("[absolute-level=0]\n== Low Section\n", strict=False)
        user_warnings = [item for item in w if issubclass(item.category, UserWarning)]
        assert len(user_warnings) >= 1
        assert doc_low.blocks[0].absolute_level == 1

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        doc_high = parse_to_ast(
            "[discrete, absolute-level=10]\n== High Heading\n", strict=False
        )
        user_warnings = [item for item in w if issubclass(item.category, UserWarning)]
        assert len(user_warnings) >= 1
        assert doc_high.blocks[0].absolute_level == 6

    # Node constructors in default mode
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        sec_low = Section(level=1, absolute_level=0)
        assert sec_low.absolute_level == 1
        user_warnings = [item for item in w if issubclass(item.category, UserWarning)]
        assert len(user_warnings) == 1
        assert user_warnings[0].filename.endswith("test_blocks_parsing.py")

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        heading_high = DiscreteHeading(level=2, absolute_level=9)
        assert heading_high.absolute_level == 6
        user_warnings = [item for item in w if issubclass(item.category, UserWarning)]
        assert len(user_warnings) == 1
        assert user_warnings[0].filename.endswith("test_blocks_parsing.py")

    # Property assignment in default mode
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        sec = Section(level=1)
        sec.absolute_level = 8
        assert sec.absolute_level == 6
        user_warnings = [item for item in w if issubclass(item.category, UserWarning)]
        assert len(user_warnings) == 1
        assert user_warnings[0].filename.endswith("test_blocks_parsing.py")

    # Method call in default mode
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        sec_method = Section(level=1)
        sec_method.set_absolute_level(8)
        assert sec_method.absolute_level == 6
        user_warnings = [item for item in w if issubclass(item.category, UserWarning)]
        assert len(user_warnings) == 1
        assert user_warnings[0].filename.endswith("test_blocks_parsing.py")

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        dh_method = DiscreteHeading(level=2)
        dh_method.set_absolute_level(0)
        assert dh_method.absolute_level == 1
        user_warnings = [item for item in w if issubclass(item.category, UserWarning)]
        assert len(user_warnings) == 1
        assert user_warnings[0].filename.endswith("test_blocks_parsing.py")

    # Direct call to validate_absolute_level with custom stacklevel
    from asciidoctrine.nodes import validate_absolute_level

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        clamped = validate_absolute_level(7, strict=False, stacklevel=2)
        assert clamped == 6
        user_warnings = [item for item in w if issubclass(item.category, UserWarning)]
        assert len(user_warnings) == 1
        assert user_warnings[0].filename.endswith("test_blocks_parsing.py")


def test_resolver_preserves_absolute_level():
    """Verify ASGResolver preserves absolute-level through resolution passes without dropping it."""
    from asciidoctrine.nodes import DiscreteHeading, Document, Section, Text, Title
    from asciidoctrine.resolver import ASGResolver, resolve_to_ast

    sec = Section(level=1, title=Title([Text("Section 1")]), absolute_level=3)
    dh = DiscreteHeading(level=2, title=Title([Text("Discrete 1")]), absolute_level=5)
    doc = Document(blocks=[sec, dh])

    # 1. resolve() to ASG dict
    asg = ASGResolver().resolve(doc)
    assert asg["blocks"][0]["absolute-level"] == 3
    assert asg["blocks"][1]["absolute-level"] == 5

    # 2. resolve_to_ast() on AST
    resolved_doc = resolve_to_ast(doc)
    assert resolved_doc.blocks[0].absolute_level == 3
    assert resolved_doc.blocks[1].absolute_level == 5
