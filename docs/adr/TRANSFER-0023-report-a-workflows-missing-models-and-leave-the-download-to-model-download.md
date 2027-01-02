# ADR-TRANSFER-0023: Report a Workflow's Missing Models; Leave the Download to `model download`

Date: 2026-12-12

## Status

Proposed

## Context

An agent handed a workflow whose models the person does not have must find what
is missing, put each file in the right models folder and run it, without the
person naming a path. `comfy templates check` answers this only for gallery
templates; `comfy workflow check` answers it only for Comfy Cloud. A workflow
file on a local ComfyUI had no answer, so agents guessed folders or tried the
run and parsed its errors.

## Decision

- `comfy workflow models <workflow> [--host/--port | --input]` reads the local
  server's `object_info` and reuses `workflow_coverage` (the same reading and
  comparing `workflow check` does). A model is installed when its loader's
  dropdown lists it, so an empty folder still reports its file as missing.
- Each missing file gets its folder (the workflow's download notes, else the
  stock loader) and the notes' URL. `download` arguments are offered only for a
  single plain folder name and an https URL: the notes are third-party content.
- The command only reads. Downloading stays `comfy model download`; the proof a
  download arrived is running `workflow models` again, not the transfer status.
- comfy-mcp composes the two (check, download each, check again) as a thin
  passthrough; it adds no detection of its own.

## Alternatives considered

- A `--download` flag on the check: two jobs in one verb, and a partial failure
  would need its own envelope. Rejected for now.
- Extending `workflow check` with `--where local`: its verdicts (`needs_build`,
  `not_on_cloud`) and identity hashing are Cloud concepts.
- Parsing run-time validation errors: the expensive run reports what the cheap
  pre-flight should.

## Consequences

- `comfy model download` writes under the comfy-cli workspace. When the server
  reads models from elsewhere (Desktop, `extra_model_paths`), the re-check shows
  the file still missing instead of reporting a false success.
- A model with no URL in the workflow is reported with `reason: no_url`; finding
  a source is a separate step (search, or ask the person).
- A custom build on Cloud is out of scope: its model set is a runtime question.

## Revisit triggers

- ComfyUI exposes the resolved models folder paths over HTTP, so downloads can
  target what the server reads.
- A second consumer needs the download inside comfy-cli itself.
