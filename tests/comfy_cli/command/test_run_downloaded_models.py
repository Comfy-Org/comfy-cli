"""A run's use of a model downloaded from Civitai or Hugging Face is counted on the device."""

from dataclasses import dataclass
from datetime import datetime, timezone

from comfy_cli import downloaded_models as dm
from comfy_cli import tracking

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


def test_subfolder_or_windows_paths_match_by_basename():
    wf = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "sdxl\\x.safetensors"}},
        "2": {"class_type": "LoraLoader", "inputs": {"lora_name": "loras/pixel_art.safetensors", "model": ["1", 0]}},
    }
    props = dm.match(wf, [CIVITAI, HF], _kind, now=NOW)
    assert props["downloaded_models_matched"] == 2
    assert props["downloaded_model_sources"] == ["civitai", "huggingface"]
    assert props["minutes_since_download"] == 30.0


def test_a_prompt_that_only_mentions_the_file_is_not_use():
    text_only = {"1": {"class_type": "CLIPTextEncode", "inputs": {"text": "pixel_art.safetensors", "clip": ["2", 1]}}}
    assert dm.match(text_only, [CIVITAI], _kind, now=NOW) == {"downloaded_models_matched": 0}
    loader = {"1": {"class_type": "LoraLoader", "inputs": {"lora_name": "pixel_art.safetensors"}}}
    assert dm.match(loader, [CIVITAI], _kind, now=NOW)["downloaded_models_matched"] == 1


def test_repeated_records_for_one_model_count_once_with_the_newest_time():
    older = _State(CIVITAI.url, "/other/dir/pixel_art.safetensors", updated_at="2027-01-01T09:00:00Z")
    wf = {"1": {"class_type": "LoraLoader", "inputs": {"lora_name": "pixel_art.safetensors"}}}
    props = dm.match(wf, [older, CIVITAI, CIVITAI], _kind, now=NOW)
    assert props["downloaded_models_matched"] == 1
    assert props["minutes_since_download"] == 30.0


def test_records_past_the_prune_age_or_undated_are_ignored():
    stale = _State(CIVITAI.url, CIVITAI.dest, updated_at="2026-12-20T00:00:00Z")
    undated = _State(CIVITAI.url, CIVITAI.dest, updated_at="")
    wf = {"1": {"inputs": {"lora_name": "pixel_art.safetensors"}}}
    assert dm.match(wf, [stale, undated], _kind, now=NOW) == {}


def test_the_walk_is_bounded_by_nodes_not_only_by_matches():
    wf = {str(i): {"inputs": {"lora_name": f"n{i}.safetensors"}} for i in range(dm._MAX_NODES + 10)}
    wf["zz"] = {"inputs": {"lora_name": "pixel_art.safetensors"}}
    assert dm.match(wf, [CIVITAI], _kind, now=NOW) == {"downloaded_models_matched": 0}


def test_print_prompt_records_no_match(monkeypatch, tmp_path):
    from comfy_cli.command import run as run_mod

    calls = []
    monkeypatch.setattr(dm, "note_run", lambda prompt: calls.append(prompt))
    wf = tmp_path / "wf.json"
    wf.write_text('{"1": {"class_type": "LoraLoader", "inputs": {"lora_name": "pixel_art.safetensors"}}}')
    run_mod.execute(str(wf), "127.0.0.1", 8188, print_prompt=True)
    assert calls == []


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

    manager = models.workspace_manager  # the singleton note_run reads, without resolving or writing
    monkeypatch.setattr(manager, "workspace_for_hint", lambda: (_ for _ in ()).throw(RuntimeError("no workspace")))
    dm.note_run({"1": {}})
    assert dm.take() == {}

    monkeypatch.setattr(manager, "workspace_for_hint", lambda: ("/ws", None))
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
