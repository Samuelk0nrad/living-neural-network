"""An offline study must contain its scripts, tables, notes and style, without live controls."""

import base64
import json
import re
import unittest
from html.parser import HTMLParser

from lab.continual import offline
from lab.continual.results import FOLDER, STATIC


class Contents(HTMLParser):
    def __init__(self, html):
        super().__init__()
        self.in_payload = False
        self.payload = ""
        self.assets = []
        self.links = []
        self.feed(html)
        self.close()

    def handle_starttag(self, tag, attrs):
        fields = dict(attrs)
        if tag in {"img", "script", "link"} and ("src" in fields or "href" in fields):
            self.assets.append(fields.get("src", fields.get("href")))
        if tag == "a":
            self.links.append(fields["href"])
        if tag == "script" and fields.get("id") == "study-snapshot":
            self.in_payload = True

    def handle_endtag(self, tag):
        if tag == "script":
            self.in_payload = False

    def handle_data(self, data):
        if self.in_payload:
            self.payload += data


class OfflineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.html = offline.build()
        cls.page = Contents(cls.html)

    def test_inlines_assets_and_preserves_every_module(self):
        self.assertIn("#notes?file=round-12/reproduce.md", self.page.links)
        self.assertIn("#notes?file=round-11/reproduce.md", self.page.links)
        self.assertIn("#notes?file=round-10/reproduce.md", self.page.links)
        self.assertIn("#notes?file=round-9/reproduce.md", self.page.links)
        self.assertTrue(self.page.assets)
        self.assertTrue(all(url.startswith("data:") for url in self.page.assets))
        self.assertIn((STATIC.parent / "dashboard.css").read_text(), self.html)
        modules = re.findall(r'from "data:text/javascript;base64,([^"]+)"', self.html)
        self.assertCountEqual(
            [base64.b64decode(m, validate=True) for m in modules],
            [
                (STATIC.parent / f).read_bytes()
                for f in ("study-figure.js", "study-ui.js", "study-rover.js", "markdown.js", "live-core.js", "study-loop.js")
            ],
        )
        self.assertNotIn('src="dashboard.js"', self.html)
        self.assertFalse(any(h.startswith(("/", "results.html")) for h in self.page.links))

    def test_snapshot_is_exact_and_cannot_terminate_its_script(self):
        self.assertNotIn("<", self.page.payload)
        payload = json.loads(self.page.payload)
        self.assertEqual(payload["study"], json.loads(STATIC.read_text()))
        expected = {p.name: p.read_text() for p in FOLDER.glob("*.md")}
        for folder in ("round-6", "round-7", "round-8", "round-9", "round-10", "round-11", "round-12"):
            expected.update({f"{folder}/{p.name}": p.read_text() for p in FOLDER.with_name(folder).glob("*.md")})
        expected["external/when-to-trust-feedback.md"] = (
            FOLDER.with_name("external") / "when-to-trust-feedback.md"
        ).read_text()
        self.assertEqual(payload["notes"], expected)

    def test_standalone_build_is_deterministic(self):
        self.assertEqual(offline.build(), self.html)
