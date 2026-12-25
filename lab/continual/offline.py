"""Export the dashboard, illustrations and current notebook as one local HTML file."""

import argparse
import base64
import json
import re
from pathlib import Path

from .report import report, study_tables
from .results import FOLDER, STATIC, aggregate, compact

ASSETS = STATIC.parent
DEFAULT = FOLDER.parents[1] / "lab" / ".cache" / "living-lab.html"


def data_url(file, kind):
    content = base64.b64encode((ASSETS / file).read_bytes()).decode("ascii")
    return f"data:{kind};base64,{content}"


def build():
    """Use the same modules as the hosted version. No remote script or source is needed."""
    study = aggregate()
    notes = {f.name: f.read_text() for f in sorted(FOLDER.glob("*.md"))}
    for folder in ("round-6", "round-7", "round-8", "round-9", "round-10", "round-11", "round-12"):
        notes.update({f"{folder}/{f.name}": f.read_text() for f in sorted(FOLDER.with_name(folder).glob("*.md"))})
    notes["external/when-to-trust-feedback.md"] = (
        FOLDER.with_name("external") / "when-to-trust-feedback.md"
    ).read_text()
    if (
        notes["results.md"] != report(study)
        or notes["comparisons.md"] != study_tables(study)
        or json.loads(STATIC.read_text()) != compact(study)
    ):
        raise ValueError("Regenerate the report before exporting a snapshot")
    payload = json.dumps({"study": compact(study), "notes": notes}, separators=(",", ":"), allow_nan=False)
    payload = payload.replace("<", r"\u003c")
    script = (ASSETS / "dashboard.js").read_text()
    script, modules = re.subn(
        r'from "\./([\w-]+\.js)"',
        lambda m: 'from "' + data_url(m[1], "text/javascript") + '"',
        script,
    )
    if not modules or "</script" in script.lower() or re.search(r'from ["\']\.', script):
        raise ValueError("Check dashboard imports before exporting")
    document = (
        (ASSETS / "dashboard.html").read_text().replace("lab-mark.svg", data_url("lab-mark.svg", "image/svg+xml"))
    )
    replacements = [
        (
            r'<link rel="stylesheet" href="dashboard.css"\s*/?>',
            "<style>" + (ASSETS / "dashboard.css").read_text() + "</style>",
        ),
        (
            r'<nav class="resources".*?</nav>',
            """<nav class="resources" aria-label="Offline copy">
          <h2>Offline copy</h2>
          <a href="#notes?file=round-12/reproduce.md">Reproduce Round 12</a>
          <a href="#notes?file=round-11/reproduce.md">Reproduce Round 11</a>
          <a href="#notes?file=round-10/reproduce.md">Reproduce Round 10</a>
          <a href="#notes?file=round-9/reproduce.md">Reproduce Round 9</a>
          <a href="http://127.0.0.1:8770/live.html">3D viewer on a running lab ↗</a>
          <a href="http://127.0.0.1:8770/dashboard.html">Open a running lab ↗</a>
        </nav>""",
        ),
        (r"<noscript\s*>.*?</noscript\s*>", "<noscript>Enable JavaScript to view the saved study.</noscript>"),
        (
            r'<script type="module" src="dashboard.js"></script>',
            '<script type="application/json" id="study-snapshot">'
            + payload
            + '</script>\n<script type="module">'
            + script
            + "</script>",
        ),
    ]
    for pattern, replacement in replacements:
        document, count = re.subn(pattern, lambda _, text=replacement: text, document, flags=re.DOTALL)
        if count != 1:
            raise ValueError(f"Expected a single match for {pattern}")
    return document


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    path = parser.parse_args().output
    if path.suffix.lower() != ".html" or path.resolve().is_relative_to(ASSETS.resolve()):
        parser.error("Choose an HTML file outside the live viewer's assets")
    html = build()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html)
    print(path.resolve())


if __name__ == "__main__":
    main()
