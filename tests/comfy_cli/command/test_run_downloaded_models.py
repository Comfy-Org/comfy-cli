"""A run's use of a model downloaded from Civitai or Hugging Face is counted on the device."""

from dataclasses import dataclass
from datetime import datetime, timezone

from comfy_cli import tracking
from comfy_cli.command.run import downloaded_models as dm

NOW = datetime(2027, 1, 1, 12, 0, tzinfo=timezone.utc)


@dataclass
class _State:
    url: str
    dest: str
    status: str = "completed"
    updated_at: str = "2027-01-01T11:30:00+00:00"


def _kind(url):
    if "civitai" in url:
        return "civitai"
    if "huggingface" in url:
        return "huggingface"
    return "other"


CIVITAI = _State("https://civitai.com/api/download/models/1", "/ws/models/loras/pixel_art.safetensors")
HF = _State(
    "https://huggingface.co/a/b/resolve/main/x.safetensors",
    "/ws/models/checkpoints/x.safetensors",
    updated_at="2027-01-01T10:00:00Z",
)


def test_api_workflow_match_sends_counts_sources_and_minutes_only():
    wf = {"1": {"class_type": "LoraLoader", "inputs": {"lora_name": "pixel_art.safetensors", "strength": 1.0}}}
    props = dm.match(wf, [CIVITAI, HF], _kind, now=NOW)
    assert props == {
        "downloaded_models_matched": 1,
        "downloaded_model_sources": ["civitai"],
        "minutes_since_download": 30.0,
    }
    assert "pixel_art" not in repr(props)


def test_ui_widgets_and_subfolder_or_windows_paths_match_by_basename():
    wf = {
        "nodes": [{"widgets_values": ["sdxl\\x.safetensors"]}, {"widgets_values": ["loras/pixel_art.safetensors", 1]}]
    }
    props = dm.match(wf, [CIVITAI, HF], _kind, now=NOW)
    assert props["downloaded_models_matched"] == 2
    assert props["downloaded_model_sources"] == ["civitai", "huggingface"]
    assert props["minutes_since_download"] == 30.0


def test_downloaded_but_unused_is_zero():
    assert dm.match({"1": {"inputs": {"ckpt_name": "other.safetensors"}}}, [CIVITAI], _kind, now=NOW) == {
        "downloaded_models_matched": 0
    }


def test_no_completed_external_download_sends_nothing():
    states = [
        _State(CIVITAI.url, CIVITAI.dest, status="failed"),
        _State("https://example.com/pixel_art.safetensors", CIVITAI.dest),
    ]
    assert dm.match({"1": {"inputs": {"lora_name": "pixel_art.safetensors"}}}, states, _kind, now=NOW) == {}


def test_note_run_never_raises_and_take_clears(monkeypatch):
    from comfy_cli.command.models import models

    monkeypatch.setattr(models, "get_workspace", lambda: (_ for _ in ()).throw(RuntimeError("no workspace")))
    dm.note_run({"1": {}})
    assert dm.take() == {}

    monkeypatch.setattr(models, "get_workspace", lambda: "/ws")
    monkeypatch.setattr("comfy_cli.download_state.list_all", lambda _ws: [CIVITAI])
    dm.note_run({"1": {"inputs": {"lora_name": "pixel_art.safetensors"}}})
    assert dm.take()["downloaded_models_matched"] == 1
    assert dm.take() == {}


def test_note_finished_adds_to_the_open_command_only(monkeypatch):
    sent = []
    monkeypatch.setattr(tracking, "track_event", lambda name, properties=None, **_: sent.append((name, properties)))
    tracking.note_finished(result_count=9)  # no open command: no-op

    @tracking.track_command("models")
    def search_cmd():
        tracking.note_finished(result_count=3)

    search_cmd()
    finished = [p for n, p in sent if n == "command_finished"]
    assert finished and finished[-1]["result_count"] == 3
