import pytest

from comfy_cli.command.transfer import _sanitize_remote_filename as sanitize


def test_multibyte_name_capped_in_utf8_bytes():
    # 120 CJK chars is 124 chars but 364 bytes: past NAME_MAX (255 bytes) on Linux.
    out = sanitize("日本語" * 40 + ".png")
    assert out is not None and out.endswith(".png") and len(out.encode("utf-8")) <= 200


def test_overlong_extension_falls_back():
    assert sanitize("a." + "x" * 260) is None


@pytest.mark.parametrize(
    "name",
    ["foo.png:ads", "a<b.png", 'q".png', "x|y.png", "w?.png", "s*.png", "CON.png", "nul", "com1.txt", "out.png."],
)
def test_windows_unsafe_names_fall_back(name):
    assert sanitize(name) is None


def test_ordinary_names_kept():
    assert sanitize("ComfyUI_00001_ [v2] 日本.png") == "ComfyUI_00001_ [v2] 日本.png"
