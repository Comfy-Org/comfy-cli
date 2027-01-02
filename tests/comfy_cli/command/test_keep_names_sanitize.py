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
    [
        "foo.png:ads",
        "a<b.png",
        'q".png',
        "x|y.png",
        "w?.png",
        "s*.png",
        "CON.png",
        "nul",
        "com1.txt",
        "out.png.",
        "COM¹.png",
        "LPT³.mp3",
    ],
)
def test_windows_unsafe_names_fall_back(name):
    assert sanitize(name) is None


def test_ordinary_names_kept():
    assert sanitize("ComfyUI_00001_ [v2] 日本.png") == "ComfyUI_00001_ [v2] 日本.png"


def test_leading_and_inner_spaces_are_kept():
    # The name is user-visible: only a TRAILING space (silently dropped by
    # Windows) falls back, not whitespace the server actually wrote.
    assert sanitize(" a .png") == " a .png"
    assert sanitize("out .png") == "out .png"
    assert sanitize("out.png ") is None


def test_a_lone_surrogate_falls_back():
    # A POSIX name pathlib decoded permissively (b"frame_\xff.png") has no
    # UTF-8 form; refuse instead of raising out of the error contract.
    assert sanitize("frame_\udcff.png") is None


def test_trimming_does_not_surface_a_reserved_stem():
    # The byte cap trims "CON" + 200 spaces + "x.png" to "CON.png".
    assert sanitize("CON" + " " * 200 + "x.png") is None
