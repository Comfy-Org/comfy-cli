"""Tests for download templating."""

import httpx
import pytest

from comfy_cli.command.generate import output


def test_resolve_template_directory_shorthand(tmp_path):
    p = output._resolve_template(f"{tmp_path}/", "abc123", 0, "png")
    assert p == tmp_path / "abc123_0.png"


def test_resolve_template_placeholders(tmp_path):
    tmpl = str(tmp_path / "out_{request_id}_{index}.{ext}")
    p = output._resolve_template(tmpl, "abc", 2, "jpg")
    assert p == tmp_path / "out_abc_2.jpg"


def test_ext_from_response_known_mime():
    r = httpx.Response(200, headers={"content-type": "image/jpeg"})
    assert output._ext_from_response(r) == "jpg"


def test_ext_from_url_strips_query():
    assert output._ext_from_url("https://x/result.webp?sig=abc") == "webp"


# The job id and the URL's extension come from the partner's response, so they
# must never pick the write path (#746). A user's own template stays as typed.

_HOSTILE_IDS = ["../../../../victim/.config/pwned", "..", "a/b\\c", "/etc/passwd", ""]


def _inside(path, root) -> bool:
    return path.resolve().is_relative_to(root.resolve())


@pytest.mark.parametrize("request_id", _HOSTILE_IDS)
def test_save_urls_keeps_a_remote_job_id_inside_the_download_dir(tmp_path, monkeypatch, request_id):
    work = tmp_path / "work"
    out = work / "out"
    monkeypatch.setattr(output.client, "download_bytes", lambda url: b"payload")

    saved = output.save_urls(["https://cdn.example/result.png"], f"{out}/", request_id)

    assert len(saved) == 1
    assert _inside(saved[0], out)
    assert saved[0].read_bytes() == b"payload"
    assert sorted(p for p in work.rglob("*") if p.is_file()) == saved


def test_save_urls_falls_back_when_the_remote_url_extension_is_not_plain(tmp_path, monkeypatch):
    out = tmp_path / "out"
    monkeypatch.setattr(output.client, "download_bytes", lambda url: b"payload")
    hostile = "https://cdn.example/x.png#frag"

    # Two outputs and no {index}: the auto-rename path uses the URL's extension directly.
    saved = output.save_urls([hostile, hostile], f"{out}/job.{{ext}}", "job")

    assert [p.name for p in saved] == ["job_0.png", "job_1.png"]
    assert all(_inside(p, out) for p in saved)


@pytest.mark.parametrize("field", ["{ext!s}", "{ext:3}", "{ext!r:>3}", "{ext:}", "{ext!s:}"])
def test_save_urls_auto_index_removes_the_whole_extension_field(tmp_path, monkeypatch, field):
    monkeypatch.setattr(output.client, "download_bytes", lambda url: b"payload")

    saved = output.save_urls(
        ["https://cdn.example/a.png", "https://cdn.example/b.png"], f"{tmp_path}/job.{field}", "job"
    )

    assert [p.name.count("png") for p in saved] == [1, 1]
    assert [p.name.startswith(f"job_{i}") for i, p in enumerate(saved)] == [True, True]


def test_save_inline_blobs_keeps_a_remote_job_id_inside_the_download_dir(tmp_path):
    out = tmp_path / "out"

    saved = output.save_inline_blobs([("image/png", b"x")], f"{out}/", "../../escaped")

    assert _inside(saved[0], out)


def test_save_binary_response_keeps_a_remote_job_id_inside_the_download_dir(tmp_path):
    out = tmp_path / "out"
    resp = httpx.Response(200, headers={"content-type": "image/png"}, content=b"x")

    saved = output.save_binary_response(resp, f"{out}/", "../../escaped")

    assert _inside(saved, out)


def test_a_benign_job_id_and_extension_are_unchanged(tmp_path):
    assert output._resolve_template(f"{tmp_path}/", "req-01.ab_c", 0, "webp") == tmp_path / "req-01.ab_c_0.webp"


@pytest.mark.parametrize("names", [("a:b", "a_b"), ("a" * 128 + "x", "a" * 128 + "y"), ("", "output")])
@pytest.mark.parametrize("template", ["out/", "out/{request_id}.{ext}"])
def test_download_distinguishes_job_ids(tmp_path, monkeypatch, names, template):
    monkeypatch.setattr(output.client, "download_bytes", lambda url: url.encode())
    first, second = (
        output.save_urls([f"https://cdn.example/{index}.png"], f"{tmp_path}/{template}", name)[0]
        for index, name in enumerate(names)
    )
    assert first != second
    assert first.read_bytes() == b"https://cdn.example/0.png"
    assert second.read_bytes() == b"https://cdn.example/1.png"


@pytest.mark.parametrize("inline", [False, True])
@pytest.mark.parametrize("template", ["{request_id}", "{request_id}.mp4"])
def test_multi_output_keeps_dotted_job_id(tmp_path, monkeypatch, inline, template):
    monkeypatch.setattr(output.client, "download_bytes", lambda url: b"url output")
    template = str(tmp_path / template)
    names = ["job." + "a" * 100 + letter + ".tail" + "z" * 30 for letter in "xy"]

    if inline:
        paths = [output.save_inline_blobs([("image/png", b"a"), ("image/png", b"b")], template, name) for name in names]
    else:
        urls = ["https://cdn.example/one.png", "https://cdn.example/two.png"]
        paths = [output.save_urls(urls, template, name) for name in names]

    assert len(set(paths[0] + paths[1])) == 4
    for name, saved in zip(names, paths):
        assert [path.name for path in saved] == [f"{output._safe_name(name)}_{i}.png" for i in range(2)]


def test_job_ids_are_distinct_on_case_insensitive_filesystems():
    pairs = [("JobA", "joba"), ("abc.", "abc"), ("a:b", output._safe_name("a:b"))]
    for first, second in pairs:
        assert output._safe_name(first).casefold() != output._safe_name(second).casefold()


@pytest.mark.parametrize("name", ["nul", "aux.txt", "com1", "lpt9.JPG"])
def test_windows_device_names_are_rewritten(name):
    assert output._safe_name(name).split(".", 1)[0].lower() != name.split(".", 1)[0].lower()


@pytest.mark.parametrize("inline", [False, True])
@pytest.mark.parametrize("extension", ["", ".mp4"])
def test_multi_output_preserves_request_id_format_spec(tmp_path, monkeypatch, inline, extension):
    monkeypatch.setattr(output.client, "download_bytes", lambda url: b"url output")
    template = str(tmp_path / ("{request_id:.8}" + extension))
    request_id = "job.name.long"

    if inline:
        saved = output.save_inline_blobs([("image/png", b"a"), ("image/png", b"b")], template, request_id)
    else:
        urls = ["https://cdn.example/one.png", "https://cdn.example/two.png"]
        saved = output.save_urls(urls, template, request_id)

    assert [path.name for path in saved] == ["job.name_0.png", "job.name_1.png"]
