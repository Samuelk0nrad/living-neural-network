"""Entry points for the research dashboard, live viewer and benchmark."""

import unittest
from html.parser import HTMLParser
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from lab.watch import __main__ as watch


class Links(HTMLParser):
    def __init__(self, filename):
        super().__init__()
        self.anchors = []
        self.feed((Path(watch.__file__).parent / "static" / filename).read_text())

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            self.anchors.append(dict(attrs))


class DashboardNavigationTests(unittest.TestCase):
    def launch(self, *options):
        with (
            patch("sys.argv", ["lab.watch", "--host", "localhost", "--port", "8871", *options]),
            patch("sys.stdout", new_callable=StringIO) as output,
            patch("lab.watch.storage.LiveSession") as session,
            patch("lab.watch.server.make_app") as make_app,
            patch.object(watch.uvicorn, "run") as serve,
            patch.object(watch.threading, "Timer") as timer,
        ):
            watch.main()
            make_app.assert_called_once_with(session.return_value)
            serve.assert_called_once_with(make_app.return_value, host="localhost", port=8871, log_level="warning")
            return timer, output.getvalue()

    def test_initial_page_is_selected_without_changing_the_live_session(self):
        for options, suffix in (
            ([], ""),
            (["--results"], "/dashboard.html"),
            (["--dashboard"], "/dashboard.html"),
            (["--live-3d"], "/live.html"),
            (["--bench-results"], "/results.html"),
        ):
            with self.subTest(options=options):
                timer, _ = self.launch(*options)
                timer.assert_called_once_with(1.0, watch.webbrowser.open, ["http://localhost:8871" + suffix])
                timer.return_value.start.assert_called_once_with()

    def test_no_browser_still_reports_both_addresses(self):
        timer, output = self.launch("--no-browser", "--dashboard")
        timer.assert_not_called()
        self.assertIn("http://localhost:8871/dashboard.html", output)
        self.assertIn("http://localhost:8871/results.html", output)
        self.assertIn("http://localhost:8871/live.html", output)

    def test_conflicting_pages_are_rejected(self):
        with patch("sys.stderr", new_callable=StringIO), self.assertRaises(SystemExit) as error:
            self.launch("--results", "--bench-results")
        self.assertEqual(error.exception.code, 2)

    def test_research_links_and_replay_back_target(self):
        for page, destination in (
            ("index.html", "results.html"),
            ("results.html", "/"),
            ("replay.html", "results.html"),
        ):
            with self.subTest(page=page):
                links = Links(page).anchors
                self.assertIn("dashboard.html", [link["href"] for link in links])
                self.assertIn(destination, [link["href"] for link in links])
                self.assertTrue(any(link["href"].startswith("live.html") for link in links))
                if page == "replay.html":
                    # The replay script adds the originating result hash to this link.
                    self.assertEqual([link["href"] for link in links if link.get("id") == "back"], [destination])
