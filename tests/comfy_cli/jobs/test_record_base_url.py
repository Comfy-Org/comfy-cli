"""A saved local job record answers only for the instance that ran it.

Two ComfyUI instances behind one proxy share host:port and differ only in
path prefix, so host+port alone let one answer the other's job queries.
"""

import pytest

from comfy_cli import jobs_state
from comfy_cli.command import jobs as jobs_mod


def _record(base_url):
    return jobs_state.new(
        "p1", client_id="c", workflow="w.json", where="local", host="proxy.test", port=8443, base_url=base_url
    )


@pytest.fixture
def env_prefix(monkeypatch):
    def _set(value):
        monkeypatch.setenv("COMFY_LOCAL_URL", value)

    monkeypatch.delenv("COMFY_LOCAL_URL", raising=False)
    return _set


def test_record_from_other_prefix_does_not_answer(env_prefix):
    env_prefix("https://proxy.test:8443/b")
    st = _record("https://proxy.test:8443/a")
    assert not jobs_mod._record_answers_for_local_target(st, "p1", host="proxy.test", port=8443)


def test_record_from_same_prefix_answers(env_prefix):
    env_prefix("https://proxy.test:8443/a/")
    st = _record("https://proxy.test:8443/a")
    assert jobs_mod._record_answers_for_local_target(st, "p1", host="proxy.test", port=8443)


def test_record_scheme_mismatch_does_not_answer(env_prefix):
    st = _record("https://proxy.test:8443")
    assert not jobs_mod._record_answers_for_local_target(st, "p1", host="proxy.test", port=8443)


def test_old_record_without_base_url_keeps_host_port_answer(env_prefix):
    env_prefix("https://proxy.test:8443/b")
    st = _record(None)
    assert jobs_mod._record_answers_for_local_target(st, "p1", host="proxy.test", port=8443)


def test_loopback_spellings_still_match_with_base_url(env_prefix):
    st = jobs_state.new(
        "p1",
        client_id="c",
        workflow="w.json",
        where="local",
        host="localhost",
        port=8188,
        base_url="http://localhost:8188",
    )
    assert jobs_mod._record_answers_for_local_target(st, "p1", host="127.0.0.1", port=8188)


@pytest.mark.parametrize("bad", ["https://[", 123, ["x"]])
def test_malformed_saved_base_url_does_not_answer_or_raise(env_prefix, bad):
    st = _record("https://proxy.test:8443/a")
    st.base_url = bad
    assert not jobs_mod._record_answers_for_local_target(st, "p1", host="proxy.test", port=8443)


def test_malformed_saved_base_url_is_skipped_by_state_lookup(env_prefix, monkeypatch):
    st = _record("https://proxy.test:8443/a")
    st.base_url = "https://["
    monkeypatch.setattr(jobs_state, "read", lambda prompt_id: st)
    assert jobs_mod._state_file_for_local_target("p1", host="proxy.test", port=8443) is None


@pytest.mark.parametrize("saved_prefix", ["/a{b}", "/café", "/a%7Bb%7D"])
def test_record_saved_before_prefix_encoding_still_answers(env_prefix, saved_prefix):
    # Records written before COMFY_LOCAL_URL prefixes were percent-encoded hold
    # the raw spelling; the live prefix is now encoded. Both name one server.
    env_prefix("https://proxy.test:8443" + saved_prefix.replace("%7B", "{").replace("%7D", "}"))
    st = _record("https://proxy.test:8443" + saved_prefix)
    assert jobs_mod._record_answers_for_local_target(st, "p1", host="proxy.test", port=8443)


def test_encoded_and_raw_different_prefixes_still_differ(env_prefix):
    env_prefix("https://proxy.test:8443/a{c}")
    st = _record("https://proxy.test:8443/a{b}")
    assert not jobs_mod._record_answers_for_local_target(st, "p1", host="proxy.test", port=8443)


def test_wait_all_skips_unencodable_saved_path(tmp_path, monkeypatch, env_prefix):
    """An unencodable saved URL path sorted first must not hide later matching jobs."""
    from typer.testing import CliRunner

    monkeypatch.setattr(jobs_state, "state_dir", lambda: tmp_path)
    env_prefix("https://proxy.test:8443/a{b}")
    for prompt_id, path in [("bad", "/\ud800"), ("encoded", "/a%7Bb%7D"), ("other", "/b"), ("raw", "/a{b}")]:
        state = _record("https://proxy.test:8443" + path)
        state.prompt_id = prompt_id
        jobs_state.write(state)

    monkeypatch.setattr(jobs_mod, "_server_or_error", lambda *args, **kwargs: True)
    monkeypatch.setattr(
        jobs_mod, "_wait_fetch_snapshot", lambda pid, **kwargs: {"prompt_id": pid, "status": "completed"}
    )
    result = CliRunner().invoke(jobs_mod.app, ["wait", "--all", "--where", "local", "--timeout", "0"])
    assert result.exit_code == 0, result.exception
    assert "encoded" in result.output and "raw" in result.output
    assert "bad" not in result.output and "other" not in result.output
