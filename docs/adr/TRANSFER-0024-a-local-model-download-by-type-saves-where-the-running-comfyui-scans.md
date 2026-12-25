# ADR-TRANSFER-0024: A Local Model Download by Type Saves Where the Running ComfyUI Scans

Date: 2026-12-15

## Status

Proposed

## Context

ADR-TRANSFER-0023 left one gap: `comfy workflow models` offers
`--relative-path models/<folder>`, which writes under the comfy-cli workspace.
Comfy Desktop (and any server started with `--extra-model-paths-config`) reads
models from another library, so the re-check stays false and the person has to
move the file. That ADR's revisit trigger, "ComfyUI exposes the resolved models
folder paths over HTTP", is already true: `GET /internal/folder_paths` lists each
kind's default folder first, and `model download` uses it for typed CivitAI and
Hugging Face downloads since the fix in PR #1094. That fix deliberately keeps an
explicit `--relative-path`, including `models/<kind>`, exact.

## Decision

- Locally, `comfy model download --type <kind>` saves into the folder the running
  ComfyUI reports first for `<kind>`, under the same checks as the typed-download
  lookup (loopback only, absolute, already a directory here, no UNC, a wall-clock
  deadline, an explicit `--workspace` wins). Otherwise it keeps
  `<workspace>/models/<kind>`. `--type` was cloud-only before; locally it was refused.
- `<kind>` is one folder name, never a path. With `--relative-path` it is refused:
  both name the destination.
- `--host/--port` name which local ComfyUI is asked (Desktop serves on its own port).
  They are refused with `--where cloud`.
- `--relative-path` keeps its exact meaning. `workflow models`' `download` object is
  unchanged, so comfy-mcp 0.12.0 keeps working; a caller that wants the scanned
  folder passes the row's `folder` as `--type`.

## Alternatives considered

- Treat `--relative-path models/<kind>` as "the server's folder": reverses the
  PR #1094 rule that a typed path is honoured, and silently moves files for scripts.
- Put an absolute server path in `workflow models`' `download`: comfy-mcp refuses
  absolute paths by design (it would let a server name any writable directory).
- Parse `extra_model_paths.yaml`: Desktop passes its own config path to the server,
  so the workspace's YAML is not the one in force. Asking the server avoids that.

## Consequences

- A Desktop user's missing model lands in the library Desktop reads, and the
  re-check reports it installed.
- A server in Docker/WSL/behind `ssh -L` reports paths absent here, so the download
  falls back to the workspace and the re-check still says missing, as before.

## Revisit triggers

- ComfyUI changes or removes `/internal/folder_paths`.
- A server reports a default folder that is not the one it loads from first.
