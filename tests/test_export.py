import pytest

from ui.export import SecretFound, canonical, crawl, fnv1a, key, scrub, snapshot_page


def test_canonical_drops_empty_params_and_sorts():
    assert (
        canonical("/api/traces?run=r1&outcome=&q=&offset=0&limit=50")
        == "/api/traces?limit=50&offset=0&run=r1"
    )
    assert canonical("/api/agent?run=") == "/api/agent"
    assert key("/api/memory?version=3&run=x") == key("/api/memory?run=x&version=3")


def test_fnv1a_matches_reference_values():
    # Published FNV-1a 32-bit test vectors; the page's JS computes the same.
    assert fnv1a("") == "811c9dc5"
    assert fnv1a("a") == "e40c292c"
    assert fnv1a("foobar") == "bf9cf968"


def test_scrub_rewrites_local_paths_and_refuses_keys(tmp_path):
    assert scrub(f'"{tmp_path}/runs/calls.db"', tmp_path) == '"runs/calls.db"'
    with pytest.raises(SecretFound):
        scrub('{"k": "sk-ant-api03-abcdefghijklmnop"}', tmp_path)


def test_snapshot_page_marks_the_page():
    page = snapshot_page("<html><head><title>x</title></head></html>", {"taken": "2026-11-26"})
    assert 'window.APPRENTICE_SNAPSHOT = {"taken": "2026-11-26"}' in page


def test_crawl_follows_selectors():
    responses = {
        "/api/state": {"costs": {"recent": [{"id": 7}]}},
        "/api/findings": {"ticket": {"frozen_trace_id": 11}, "tickets": [{"id": 12}]},
        "/api/results": {"summaries": [{"run_id": "r1"}]},
        "/api/agent": {"runs": [{"run_id": "r1"}]},
        "/api/memory": {"runs": ["r1"], "versions": []},
        "/api/train_sets?variant=full": {"runs": ["r1"], "variants": ["full"], "weeks": []},
        "/api/dataset": {"splits": [{"key": "week1"}], "intents": ["card_arrival"]},
    }

    def get(url):
        c = canonical(url)
        if c.startswith("/api/trace/"):
            return {"call_ids": [9]}
        if c.startswith(("/api/traces", "/api/calls")):
            return {"rows": [{"id": 5}]}
        return responses.get(c) or responses.get(c.split("?")[0]) or {}

    seen = crawl(get)
    for url in (
        "/api/agent?run=r1",
        "/api/trace/5",
        "/api/trace/11",
        "/api/trace/12",
        "/api/call/7",
        "/api/call/5",
        "/api/results?run=r1",
        "/api/tickets?intent=card_arrival&limit=50&offset=0&split=week1",
        "/api/train_sets?run=r1&variant=full",
    ):
        assert url in seen, url
