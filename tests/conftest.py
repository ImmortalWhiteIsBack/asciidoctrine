import glob
import os
import re

try:
    from pytest_pyodide.runner import _BrowserBaseRunner

    _ORIGINAL_LOAD_PACKAGE = _BrowserBaseRunner.load_package

    # Browser-runtime package loading retries: transient ``Failed to fetch``
    # network errors have been observed when Pyodide's package loader resolves
    # packages through its CDN inside the browser runtime. Retry a bounded
    # number of times with a short backoff before surfacing the failure.
    _PACKAGE_LOAD_ATTEMPTS = 3
    _PACKAGE_LOAD_RETRY_DELAY_MS = 3000

    def _retry_load_package(self, packages):
        last_error = None
        for attempt in range(1, _PACKAGE_LOAD_ATTEMPTS + 1):
            try:
                return _ORIGINAL_LOAD_PACKAGE(self, packages)
            except Exception as error:
                last_error = error
                if attempt < _PACKAGE_LOAD_ATTEMPTS:
                    self.run_js(
                        f"await new Promise((resolve) => setTimeout(resolve, {_PACKAGE_LOAD_RETRY_DELAY_MS}));"
                    )
        raise last_error

    _BrowserBaseRunner.load_package = _retry_load_package
except Exception:
    pass


def get_all_doctest_examples() -> list[tuple[str, str]]:
    """
    Discovers and parses all doctest examples from vendor/asciidoctor-doctest.
    Returns a list of (example_id, content) tuples.
    """
    examples_dir = os.path.join(
        "vendor", "asciidoctor-doctest", "data", "examples", "asciidoc"
    )
    if not os.path.exists(examples_dir):
        return []

    examples = []
    for adoc_file in sorted(glob.glob(os.path.join(examples_dir, "*.adoc"))):
        group_name = os.path.splitext(os.path.basename(adoc_file))[0]
        # Always decode the corpus as UTF-8. Without an explicit encoding this
        # uses the platform locale (cp1252 on Windows), which silently mangles
        # non-ASCII source text instead of failing.
        with open(adoc_file, encoding="utf-8") as f:
            content = f.read()

        # Split by // .id
        # We use a regex that matches the marker line at the beginning of a line
        parts = re.split(r"^// \.(.+)$", content, flags=re.MULTILINE)

        # parts[0] is everything before the first // .
        # Then parts[1] is name, parts[2] is content, parts[3] is name,
        # parts[4] is content, etc.
        for i in range(1, len(parts), 2):
            example_name = parts[i].strip()
            example_content = parts[i + 1]
            # Strip trailing empty lines but preserve leading ones if part of the
            # example actually we should probably lstrip one newline that was
            # after the // .name
            if example_content.startswith("\n"):
                example_content = example_content[1:]
            elif example_content.startswith("\r\n"):
                example_content = example_content[2:]

            example_id = f"{group_name}:{example_name}"
            examples.append((example_id, example_content))

    return examples


def pytest_configure(config):
    """Clean up stale TCK cache and lock files at the start of a session on the controller process."""
    is_worker = hasattr(config, "workerinput")
    if not is_worker:
        for path in ["tests/.tck_cache.json", "tests/.tck_cache.lock"]:
            if os.path.exists(path):
                try:
                    os.remove(path)
                except Exception:
                    pass
