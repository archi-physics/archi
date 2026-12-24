"""Offline checks for public documentation discovery."""

import json

import pytest
import requests

from archi.downloaders import static_docs

SITE = "https://docs.example.org"
MAP = SITE + "/sitemap.xml"


@pytest.fixture
def site(tmp_path, monkeypatch):
    calls = []
    pages = {MAP: b"""<urlset>
          <url><loc>https://docs.example.org/docs/a</loc></url>
          <url><loc>https://docs.example.org/docs/a#intro</loc></url>
          <url><loc>https://docs.example.org/docs/b</loc></url>
          <url><loc>https://docs.example.org/news</loc></url>
        </urlset>"""}

    def get(self, url, **kwargs):
        assert kwargs["allow_redirects"] is False
        calls.append(url)
        response = requests.Response()
        response.url = url
        response.status_code = 200
        response.headers["content-type"] = "text/xml" if url == MAP else "text/html"
        response._content = pages.get(url, b"<html><body>Guide text</body></html>")
        return response

    monkeypatch.setattr(requests.Session, "get", get)
    output = tmp_path / "records.json"
    args = ["--skip-gitlab", "--docsite-output", str(output), "--sitemap", MAP]
    return args, output, calls, pages


def test_filters_and_deduplication_precede_page_limit(site):
    args, output, calls, _ = site
    options = ["--include", "/docs/*", "--exclude", "*/b", "--max-pages", "1"]
    assert static_docs.main(args + options) == 0
    assert calls == [MAP, SITE + "/docs/a"]
    assert [r["url"] for r in json.loads(output.read_text())] == [SITE + "/docs/a"]


@pytest.mark.parametrize(
    "options",
    [["--max-pages", "2"], ["--exclude", "*"], ["--include", "/missing/*"]],
)
def test_incomplete_or_empty_selection_preserves_cache(site, options):
    args, output, calls, _ = site
    meta = output.with_name("meta.json")
    output.write_bytes(b'[{"url":"https://docs.example.org/old"}]')
    meta.write_bytes(b'{"record_count":1}')
    before = output.read_bytes(), meta.read_bytes()
    assert static_docs.main(args + options) == 1
    assert calls == [MAP]
    assert (output.read_bytes(), meta.read_bytes()) == before


@pytest.mark.parametrize("xml", [b"<broken", b"<urlset/>", b"<sitemapindex/>"])
def test_invalid_or_unsupported_sitemap_writes_nothing(site, xml):
    args, output, calls, pages = site
    pages[MAP] = xml
    assert static_docs.main(args) == 1
    assert calls == [MAP]
    assert not output.exists()
    assert not output.with_name("meta.json").exists()


def test_zero_limit_refused_before_fetch(site):
    args, _, calls, _ = site
    with pytest.raises(SystemExit) as error:
        static_docs.main(args + ["--max-pages", "0"])
    assert error.value.code == 2
    assert calls == []


@pytest.fixture
def local_docs():
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from threading import Thread

    visits = []
    pages = {
        "/": '<a href="/docs/a">Guide</a><a href="/docs/a#intro">Again</a>'
        '<a href="//example.invalid/">Outside</a><a href="/news">News</a>',
        "/docs/a": '<a href="/">Home</a><a href="b">Next</a>',
        "/docs/b": "<p>Setup</p>",
        "/news": "<p>Updates</p>",
    }

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            visits.append(self.path)
            if self.path not in pages:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(pages[self.path].encode())

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, args=(0.02,), daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/", visits, pages
        finally:
            server.shutdown()
            thread.join()


@pytest.mark.parametrize(
    ("depth", "paths"),
    [
        (0, ["/"]),
        (1, ["/", "/docs/a", "/news"]),
        (2, ["/", "/docs/a", "/news", "/docs/b"]),
    ],
)
def test_crawl_depth_cycles_and_relative_links(local_docs, tmp_path, depth, paths):
    seed, visits, _ = local_docs
    output = tmp_path / "records.json"
    args = ["--crawl", seed, "--docsite-output", str(output), "--max-depth", str(depth)]
    assert static_docs.main(args) == 0
    assert visits == paths
    assert {r["url"] for r in json.loads(output.read_text())} == {
        seed + p[1:] for p in paths
    }


def test_crawl_filtered_seed_can_discover_pages(local_docs, tmp_path):
    seed, visits, _ = local_docs
    output = tmp_path / "records.json"
    args = ["--crawl", seed, "--docsite-output", str(output)]
    assert static_docs.main(args + ["--include", "/docs/*", "--exclude", "*/b"]) == 0
    assert visits == ["/", "/docs/a"]
    assert [r["url"] for r in json.loads(output.read_text())] == [seed + "docs/a"]


@pytest.mark.parametrize("limit", [2, 10])
def test_crawl_refuses_overflow_or_missing_page(local_docs, tmp_path, limit):
    seed, visits, pages = local_docs
    del pages["/docs/b"]
    output = tmp_path / "records.json"
    output.write_bytes(b"[]")
    args = ["--crawl", seed, "--docsite-output", str(output), "--max-pages", str(limit)]
    assert static_docs.main(args) == 1
    assert visits == (["/"] if limit == 2 else ["/", "/docs/a", "/news", "/docs/b"])
    assert output.read_bytes() == b"[]"
    assert not output.with_name("meta.json").exists()


def _cached_urls(output):
    return {record["url"] for record in json.loads(output.read_text())}


def test_complete_refresh_removes_only_missing_discovered_pages(site):
    args, output, _, pages = site
    output.write_text(json.dumps([{"url": SITE + "/news"}, {"url": SITE + "/legacy"}]))
    assert static_docs.main(args) == 0
    assert SITE + "/docs/b" in _cached_urls(output)
    pages[MAP] = (
        b"<urlset><url><loc>https://docs.example.org/docs/a</loc></url></urlset>"
    )
    assert static_docs.main(args) == 0
    assert _cached_urls(output) == {SITE + "/docs/a", SITE + "/news", SITE + "/legacy"}


def test_overlapping_scopes_release_a_page_only_after_both_refresh(site):
    args, output, _, pages = site
    narrow = args + ["--include", "/docs/*"]
    assert static_docs.main(args) == 0
    assert static_docs.main(narrow) == 0
    assert SITE + "/news" in _cached_urls(output)
    pages[MAP] = (
        b"<urlset><url><loc>https://docs.example.org/docs/a</loc></url></urlset>"
    )
    assert static_docs.main(args) == 0
    assert SITE + "/docs/b" in _cached_urls(output)
    assert static_docs.main(narrow) == 0
    assert _cached_urls(output) == {SITE + "/docs/a"}


def test_failed_refresh_keeps_snapshot_and_ownership(site):
    args, output, _, pages = site
    assert static_docs.main(args) == 0
    meta = output.with_name("meta.json")
    before = output.read_bytes(), meta.read_bytes()
    pages[MAP] = b"<broken"
    assert static_docs.main(args) == 1
    assert (output.read_bytes(), meta.read_bytes()) == before


def test_manual_refresh_protects_previously_discovered_url(site):
    args, output, _, pages = site
    assert static_docs.main(args) == 0
    static_docs._merge_records(
        output, [{"url": SITE + "/docs/b"}], source_name="docsite"
    )
    pages[MAP] = (
        b"<urlset><url><loc>https://docs.example.org/docs/a</loc></url></urlset>"
    )
    assert static_docs.main(args) == 0
    assert _cached_urls(output) == {SITE + "/docs/a", SITE + "/docs/b"}


@pytest.mark.parametrize("answer", ["sitemap:" + MAP, "crawl:" + SITE + "/docs/a"])
def test_pack_urls_answer_selects_discovery(site, answer):
    args, output, calls, _ = site
    assert static_docs.main(args[:-2] + ["--urls", answer]) == 0
    assert calls[0] == answer.partition(":")[2]
    assert SITE + "/docs/a" in _cached_urls(output)
    assert json.loads(output.with_name("meta.json").read_text())["discovery_owners"]


def test_source_refresh_preserves_page_identity_and_reports_complete_scope(site):
    from archi.sources.docs import DocumentationSource

    args, output, _, pages = site
    source = DocumentationSource(records_path=output.name, base=str(output.parent))

    def page_ids(run_id):
        run = source.run(run_id, mode="scope_complete")
        result = {
            fact.attrs["url"]: fact.node_id
            for fact in run.facts
            if getattr(fact, "subtype", None) == "documentation_page"
        }
        assert run.completed_scope and run.health.status == "ok"
        return result

    assert static_docs.main(args) == 0
    before = page_ids("first")
    assert SITE + "/docs/b" in before
    pages[MAP] = (
        b"<urlset><url><loc>https://docs.example.org/docs/a</loc></url></urlset>"
    )
    pages[SITE + "/docs/a"] = b"<html><body>Revised guide</body></html>"
    assert static_docs.main(args) == 0
    assert page_ids("second") == {SITE + "/docs/a": before[SITE + "/docs/a"]}


@pytest.mark.parametrize(
    "invalid_entry",
    [
        '<url xmlns="urn:other"><loc>https://docs.example.org/docs/b</loc></url>',
        "<url><loc>https://docs.example.org/docs/b</loc><loc>https://docs.example.org/news</loc></url>",
        "<url><loc>https://elsewhere.example.org/docs/b</loc></url>",
    ],
)
def test_partial_sitemap_cannot_remove_cached_pages(site, invalid_entry):
    args, output, calls, pages = site
    assert static_docs.main(args) == 0
    meta = output.with_name("meta.json")
    before = output.read_bytes(), meta.read_bytes()
    calls.clear()
    pages[MAP] = (
        "<urlset><url><loc>https://docs.example.org/docs/a</loc></url>"
        f"{invalid_entry}</urlset>"
    ).encode()
    assert static_docs.main(args) == 1
    assert calls == [MAP]
    assert (output.read_bytes(), meta.read_bytes()) == before


def test_crawl_refresh_removes_only_unreachable_pages(local_docs, tmp_path):
    seed, _, pages = local_docs
    output = tmp_path / "records.json"
    args = ["--crawl", seed, "--docsite-output", str(output)]
    assert static_docs.main(args) == 0
    before = _cached_urls(output)
    assert seed + "docs/b" in before
    pages["/docs/a"] = "<p>Updated guide without the old link</p>"
    assert static_docs.main(args) == 0
    assert _cached_urls(output) == before - {seed + "docs/b"}
