# Changelog

All notable changes to `comfy-cli` are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

This file starts at **v1.11.0**, the first release with curated release notes.
Entries below are condensed from the published GitHub releases; each links to
the full notes. For **v1.10.5 and earlier**, the GitHub releases carry only
auto-generated "What's Changed" pull-request lists rather than curated notes, so
they are not transcribed here — see the
[releases page](https://github.com/Comfy-Org/comfy-cli/releases) for that
history.

## [Unreleased]

### Fixed

- `comfy model download --where cloud` stopped with Ctrl-C or SIGTERM while waiting on the import now reports `model_import_interrupted` (exit 130 or 143) with the task id, and says that running the same command again re-attaches to the import. Before, it exited with nothing on stdout, so a `--json` caller lost the task.
- `comfy model downloads`, `download-status` and `download-cancel` refuse an explicit `--where cloud` or `--where deployment:<id>` with `where_unsupported` instead of answering about this machine (`--where cloud model downloads` reported 0 downloads while a cloud import ran). The hint names the way back to a cloud import: run the same `model download --where cloud` again. Their `download_not_found` envelopes now name the leaf in `command`.
- `comfy --json model list` and `comfy --json model remove` now put one `envelope/1` on stdout. `model list` used to print its table there; it now returns `data.models`, each with `name`, `path`, `type` and `size_bytes`. `model remove` used to print plain text and exit 0 even when it deleted nothing; it now returns `data.deleted`, `data.not_found` and `data.invalid`. Where nothing can answer its prompts, it exits 1 with `model_remove_needs_names` (no `--model-names`), `model_remove_needs_confirm` (no `--confirm`, nothing deleted) or `model_remove_not_found` (none of the names is a model file). Without `--json`, both commands behave as before.

## [1.33.0] - 2026-12-22

[Full notes](https://github.com/Comfy-Org/comfy-cli/releases/tag/v1.33.0) · 22 commits since v1.32.0. Breaking changes are marked **Breaking** under Changed.

### Added

- `workflow apply` takes `agent_note: true` on an `add_node` of a `Note` or `MarkdownNote`, stored as `properties.agent_note`; `comfy workflow notes` reports `agent_note` for each note, so an agent can tell its own notes from a person's.
- Full search results now include curated model requirements such as per-variant VRAM and reference limits when space permits. Existing results keep their place under the same response size limit.
- `comfy storage grant offer`, `accept`, `show` and `revoke`: one of Comfy's admins offers a storage location to a workspace or a person with `offer <location id> --scope <scope>`, the person accepts it with `accept <grant id>`, and either side shows or revokes the grant. A revoke reads the grant first and names the location and scope it ends, `--yes` included; without `--yes`, where nothing can answer its prompt, it exits 1 with `storage_grant_revoke_needs_confirm`. Each refusal exits 1 with its own code: `storage_invalid_scope`, `storage_implicit_grant`, `storage_grant_not_found` and `storage_grant_revoked`. The commands sign in and choose their address as `comfy storage daemon-credential` does.
- `comfy storage location ls`, `show` and `test`, for Comfy's admins: list Comfy's storage locations, show one, and test one, which has one of Comfy's storage daemons write, read and delete an object there. A test waits up to 30 seconds for the daemon's result. One that ran and did not succeed exits 1 with code `storage_location_test_failed`, the whole answer in its details; one no daemon answered within 30 seconds exits 1 with `storage_location_unavailable`. The commands sign in and choose their address as `comfy storage daemon-credential` does.
- `comfy storage location register <id> --bucket <bucket>` and `comfy storage location remove <id>`: one of Comfy's admins registers a whole Google Cloud Storage bucket as a storage location, pending, and is shown its principal and the `gcloud` command the bucket's owner runs to add its IAM binding, then removes a location nothing uses. A remove warns that removal is final, then asks; `--yes`, or the global `--skip-prompt` from a person at a terminal, answers yes, as for the other storage commands' prompts; from an agent or a pipe it does not. Without either, where nothing can answer its prompt, it exits 1 with `storage_remove_needs_confirm`. Each refusal exits 1 with its own code: `storage_invalid_location`, `storage_location_id_taken` and `storage_location_in_use`, whose details count what still uses the location. `comfy storage location show` prints the binding.
- `comfy validate` now includes the catalog class of the node identified by `node_id` in `class_type`. For grouped warnings this describes the first node only. Unknown classes are omitted from this field but may appear in diagnostic messages.
- Warn during validation when a literal LTX or Wan video length silently rounds down in the temporal latent. Show aligned frame counts without changing or blocking the workflow.

### Changed

- **Breaking:** `comfy nodes path --exact` (the default) can return routes in a different order for distinct source and target types. The planner now prioritizes direct non-API converters with one required link before applying the result limit. Save nodes, optional entry points and possible passthroughs keep their original relative order. For example, `VIDEO AUDIO` can offer soundtrack extraction ahead of audio generation. Check the operation before applying a route.
- When no node has every word of the query, `comfy nodes search` lists up to 10 nodes that match at least half of the words, or a rare one in the name, best first, with `partial_match: true` and each row's `matched_words`. A misspelt class name returns close-name rows with `close_match: true` instead. A query with no qualifying match can still return no rows.
- **Breaking:** `knowledge pick` and search enrichment now exclude the opposite conversion for explicit directions such as “video to image”. A reversed match can now yield a zero hit or a different capability.

### Fixed

- Workflow conversion no longer feeds a bypassed node's incompatible input to the nodes downstream of it. A bypassed `VAEDecode` used to pass its `LATENT` on to an `IMAGE` input, so a switch node handed a latent to `SaveImage`, which failed with `KeyError: 0` on a graph that runs in the UI. When no input of a bypassed node matches its output type, the link now resolves to nothing, as it does in the frontend ([#1350](https://github.com/Comfy-Org/comfy-cli/issues/1350)).
- `comfy --json model download` without `--background` now ends a successful download with one `ok: true` envelope on stdout (`download_id`, `dest`, `total_bytes`, `status: "completed"`, `elapsed_seconds`), as every other `--json` command does. It used to print only the `Done in …` line to stderr and leave stdout empty.
- Keep both copies usable after editing a node inside a shared subgraph. Workflow print and UI-to-API conversion now expand the CLI's private copy and preserve its promoted inputs and downstream connections.
- `comfy workflow notes` and `comfy workflow print` read a note whose text is saved by widget name; it used to come back empty.
- Video capability search now recognizes paired start and end frames, including in an image-to-video request. The picker and tool suggestions use the same match.
- Workflow conversion no longer shifts a node's saved values when the save predates a trailing optional widget the node gained later and also promotes a dynamic-combo sub-input. TextGenerate in the Qwen Image 2.1 template used to convert with `seed` set to `0.3` and later values each moved one slot; the saved values now land on their own inputs and the new trailing widget takes its default ([#1152](https://github.com/Comfy-Org/comfy-cli/issues/1152)).

## [1.32.0] - 2026-12-15

[Full notes](https://github.com/Comfy-Org/comfy-cli/releases/tag/v1.32.0) · 24 commits since v1.31.0. Breaking changes are marked **Breaking** under Changed.

### Added

- `comfy storage daemon-credential issue`, `ls` and `revoke`, for Comfy's admins: issue, list and revoke the credentials Comfy's own storage daemons poll Asset Manager with, the tools of the 90-day rotation (issue a new one, move the daemons to it, revoke the old). `issue --secret-file <path>` writes the secret to a new file only you can read and never prints it; an existing file is refused before anything is issued. The commands send only your `comfy cloud login` sign-in or `COMFY_CLOUD_AUTH_TOKEN`, never a workspace API key, to `COMFY_ASSET_MANAGER_URL`, else the production platform API.
- `COMFY_DOWNLOAD_STATE_DIR` moves `comfy model download`'s records, logs and duplicate-download guard out of the workspace, so `--background` works where the ComfyUI install is read-only (a system-wide package, say). Set it to an absolute directory you can write; records go in `.comfy-downloads` inside it. A relative or empty value is ignored. Unset, nothing changes. (#1285)
- Changelog entries can be added as one file per change in `changelog.d/`
  (`<slug>.<section>.md`) instead of editing `## [Unreleased]`, so PRs stop
  conflicting with each other on `CHANGELOG.md`.
  `scripts/fold_changelog_fragments.py` folds them in at release time, and CI
  checks fragment names and bodies.
- `comfy model download --type <kind>` now works locally: the file goes into the folder the running ComfyUI scans for that kind (Comfy Desktop's model library, `extra_model_paths`), else `<workspace>/models/<kind>`. `--host/--port` pick which local ComfyUI is asked. Not combined with `--relative-path`.

### Fixed

- On Windows, background workers (the daily templates cache refresh, the `comfy run` job watcher, `comfy model download --background`) no longer flash one or two terminal windows when comfy-cli runs without a console of its own, for example when a desktop app starts it through `uvx`. They now start with a hidden console instead of none, so the venv's `python.exe` launcher no longer opens a visible one ([#1304](https://github.com/Comfy-Org/comfy-cli/issues/1304)).
- `comfy skills install` with no skill names writes only the `comfy` skill into an AGENTS.md (`--target codex` and the default `agents-md` target), with a line telling the agent to read a sibling through `comfy skills show <name>`. Every AGENTS.md loads whole each session, so the full set cost Codex about 54.6k tokens before the first prompt; the file drops from about 219 KB to about 81 KB. Claude Code and Cursor still get every skill, since they load a body only when it matches. Naming skills still writes exactly those.
- Workflow conversion reads a required input that declares the legacy `defaultInput` option the way the frontend does: as a widget that owns its saved value. Impact Pack's `ImpactSchedulerAdapter` saved as `["karras", "AYS SDXL"]` used to convert to `scheduler: "simple"` and `extra_scheduler: "karras"` (not a valid choice); it now converts to the values that were saved.
- Reverts the 1.31.0 change that made a `NUMBER` input without a `widgetType` override a socket. The widget catalog listed those inputs as widgets before, and documents the cloud agent already stores depend on that layout, so the change is held back until the agent can migrate them. Setting a value on one (for example `Number to String.number`) is accepted again, as in 1.30.0.
- `comfy generate --download` no longer lets the partner's answer choose where the file is written. The job id and the URL's file extension come from the partner, so they are now reduced to one plain file name inside the folder you named: a job id such as `../../x` or `/etc/x` is saved as `_.._x_0.png` or `_etc_x_0.png` there. Your own `--download` template, including its folders, is used as typed.
- `comfy workflow models` and `comfy workflow check --where cloud` match a download note to the loader that names the file. Two loaders naming one file name for different folders (a VAE and a checkpoint, say) each get their own folder and link, so `missing[]` offers two downloads instead of sending both to the first folder. When notes disagree and the loader implies no folder, no link is offered rather than a guess.
- `comfy deploy models rm` no longer says a file is deleted from the deployment's disk where the deployment uses its workspace's model storage: there it asks "It is removed from this deployment and stays in your workspace's model storage", as comfy-deploy's `readsWorkspaceModelStore` says. Where comfy-deploy does not send that field, or the read fails, it asks as before.
- `comfy workflow list/get/save/delete --where local` name the address they could not reach, and stop telling you to `comfy launch` (which starts a server on this machine) when `--host` or `COMFY_LOCAL_URL` points at another machine.

## [1.31.0] - 2026-12-12

[Full notes](https://github.com/Comfy-Org/comfy-cli/releases/tag/v1.31.0) · 8 commits since v1.30.0. Breaking changes are marked **Breaking** under Changed.

### Added

- `comfy workflow models <workflow>` lists the model files a workflow needs that the local ComfyUI does not have, with the models folder each belongs in and the download link from the workflow's own notes (`missing[].download` holds the `comfy model download` arguments; offered only for an https link and a plain folder name). An empty model folder still reports its files. `--host`/`--port` pick the server; `--input` compares against a saved `object_info.json`. Run it again after downloading to prove the files arrived.
- `comfy node validate` records how its advisory agent-pack checks ended: one
  `node:validate_advisory` telemetry event with `hygiene`
  (`clean`/`findings`/`incomplete`/`error`/`skipped`) and `catalog`
  (`clean`/`changes`/`incomplete`/`no_agent`/`error`/`skipped`), finding and
  change counts (changes split by `breaking`/`migrates`/`compatible`/`other`),
  `forced` for `--agent-pack`, and on error the exception type. Sent only when a
  check ran, so ordinary registry packs add no event. No path, node class name,
  finding or message text is sent; nothing is sent with telemetry off.

- `comfy workflow list/get/save/delete --where local` take `--host` (`host` or `host:port`) and `--port`, like `comfy run`, so the saved-workflow store on a ComfyUI that is not at `127.0.0.1:8188` or `COMFY_LOCAL_URL` can be read and written. Passing either with the cloud store is refused rather than ignored.
- `COMFY_PARTNER_NODE_TOKEN`: a caller can hand in a renewable partner-node token for runs on a loopback ComfyUI (a local agent on Comfy Desktop, which has no comfy-cli sign-in). It is sent ahead of `COMFY_CLOUD_AUTH_TOKEN` while it has more than a minute left.
- `comfy knowledge playbook <name>` lists a sliced playbook's slices, and `--slice <id>` loads one (same 8 KiB slice bound as `comfy knowledge authoring`). Existing knowledge commands are unchanged.
- `comfy build push` records where a build came from (`uiOrigin`): `comfy-cli` at a terminal, `comfy-cli/<agent>` under an agent, written into the spec's definition so later pushes keep it.

### Fixed

- `comfy workflow check --where cloud` checks a model against its own widget's dropdown: a file one dropdown of a node lists no longer counts as installed for another dropdown of the same node.
- Converting a UI workflow no longer sends a declared default for an unconnected optional socket input (for example `null` for `WanVideoModelLoader.lora`).
- A `NUMBER` input with no `widgetType` override is a connection socket, not a widget, matching the frontend and the workflow converter. Setting a value on one (for example `Number to String.number`) is now refused. A `NUMBER` input that declares a `widgetType` (for example `"FLOAT"`) is still an editable widget.

## [1.30.0] - 2026-12-10

[Full notes](https://github.com/Comfy-Org/comfy-cli/releases/tag/v1.30.0) · 86 commits since v1.29.0. Breaking changes are marked **Breaking** under Changed.

### Added

- A background `comfy model download` now records how its transfer ended:
  one `model:download_finished` telemetry event (`status`
  `completed`/`failed`/`cancelled`, host family `huggingface`/`civitai`/`other`,
  downloader, sizes, seconds, and on failure the exception class name). The
  worker sends completed and failed; `comfy model download-cancel` sends
  cancelled. Before this, `--background` read as `ok` once the worker spawned
  and whether the model arrived was never recorded. No URL, path or error
  message is sent; nothing is sent with telemetry off.

- `comfy workflow apply` adds an optional `placement` receipt (`gap`,
  `overlap_area`, `aspect`, `nearest_fallback`), in both `--ack` shapes, when
  the batch adds nodes beside an existing graph: how far the new nodes landed
  from what they belong next to and whether they cover existing nodes. Absent
  otherwise, so every existing field is unchanged.

- `comfy workflow save --where cloud --folder <name>` writes the workflow into
  one shared Comfy Cloud Workflows-sidebar folder instead of a new folder per
  save, so repeated saves such as the Agent's pre-delete backups collect in
  one folder. A taken file name becomes `<name> (2)`; nothing is replaced.
  `workflow_name_unavailable` reports every candidate name taken, and a save
  that falls back to a workflow record warns `folder_ignored`.

- `comfy model download --url <url> --where cloud --type <folder>` imports a
  Hugging Face or CivitAI model into your Comfy Cloud model library, server
  side, and waits until Comfy Cloud has it. Only `--where cloud` on this command
  routes it there: without it (or with `--where local`) the download stays local
  as before, whatever `COMFY_WHERE` says. Local-only options with `--where
  cloud`, or `--type` without it, are refused with
  `model_download_option_conflict`; Comfy Cloud's refusals are
  `model_import_refused` (a workspace without model imports, which needs an
  active Creator, Pro, Team or Enterprise plan; full model storage; or a url it
  cannot download), and a failed download task is `model_import_failed`.
- `comfy skills install --target codex` writes the skills into
  `$CODEX_HOME/AGENTS.md` (default `~/.codex/AGENTS.md`), Codex's default
  global instructions file (at `--scope project` it is the project
  `AGENTS.md`). A non-empty `AGENTS.override.md` in the same directory takes
  precedence, so Codex skips the installed block while that override is active.
  This target was previously refused because no existing target wrote a file
  Codex loads. It is opt-in: an install with no `--target` neither creates nor
  prunes inside `~/.codex/`. `comfy setup` adds it when the Codex home already
  exists, `comfy skills status` lists it, and `comfy skills uninstall` removes
  its blocks.

- Comfy Cloud project selection. `COMFY_CLOUD_PROJECT_ID`, or else the
  default saved by `comfy cloud project use <id>`, selects the project every
  Comfy Cloud command acts in; with neither, requests act in the workspace's
  default project as before. `--cloud-project <id>` overrides both on
  `comfy run`, `comfy download`, `comfy jobs` (`ls`, `status`, `wait`,
  `watch`, `cancel`), `comfy workflow` (`list`, `get`, `save`, `delete`,
  `check`) and `comfy assets library` (`ls`, `ensure`, `upload`).
  `comfy cloud project clear` forgets the saved default and
  `comfy cloud whoami` reports the project in effect. The project is sent as
  the `X-Comfy-Project-ID` header only to the Comfy Cloud origin, like the
  credential, and a followed redirect keeps it only on that origin; it never
  goes to a local ComfyUI or to `comfy generate`. A project Cloud refuses is reported as the
  new `cloud_project_refused` error code, with the server's reason
  (`not_found`, `permission_denied`, `project_frozen`, `project_id_invalid`
  or `projects_not_available`) in `details.reason`; `comfy workflow check`
  and `comfy run` report it too instead of a load error or another project's
  cached catalog (the catalog cache is per project). After a job was
  submitted, `run --wait` and the background watcher keep the job
  non-terminal and the hint says to check it with the same
  `--cloud-project`; a watcher for a run that named no project stays on the
  default project. A
  malformed environment or saved id is a usage error naming where it came
  from and how to clear it; `comfy cloud status` does not read the project.
- Comfy Cloud project and member management (preview: available to
  workspaces with Projects enabled). `comfy cloud project list` shows the
  workspace's projects and project quota, `comfy cloud project create <name>`
  creates one, `comfy cloud project members <id>` lists who is in a project,
  `set-role` adds a user with a role or changes their role, and
  `remove-member` removes them. Roles are passed through as given. They call
  `/api/projects` on the Cloud base URL with the usual credential (an API key
  or a `comfy cloud login` session). These calls send no project header;
  those that address a project name it in the URL path. A refusal is
  reported as the new `cloud_project_management_refused` error code, with the
  server's code in `details.reason`.
- `comfy node validate` warns when an agent pack (or any pack with
  `--agent-pack`) redefines a node class that is already installed and moves
  its inputs. It loads the pack's classes with the workspace's Python and asks
  the running local agent (`POST /agent/catalog-changes`) for each class's
  verdict (`compatible`, `migrates` or `breaking`), so the rule is the one the
  agent's own edits use. With no agent running it prints a note. It never fails
  validation.
- `comfy workflow save --where cloud --replace <data.filename>` overwrites the
  Workflows-sidebar file an earlier save made instead of making a new folder
  (only an existing file; `workflow_replace_missing` otherwise), and
  `--expected-sha256 <data.sha256>` refuses with `workflow_replace_changed`
  when it was edited on Cloud since. Sidebar saves now return `replaced` and
  `sha256`. A replace links the workflow only when Cloud's link resolver
  (`GET /api/workflows/{id}/sidebar-file`) answers with the replaced file;
  otherwise the link opens the folder (`record_stale`, with a
  `workflow_record_stale` warning).
- `comfy workflow define-subgraph <file> <definition-file> [--id <uuid>]`
  emits one `define_subgraph` op for the cloud merge consumer without touching
  the local workflow file. The id comes from `--id`, the definition's own `id`,
  or a new UUID. The CLI checks envelope shape and JSON-serializability only:
  semantic validation, replay and conflict resolution for a definition belong
  to the server, so `comfy workflow apply` and `comfy workflow foreach` refuse
  to persist the op locally. New frozen op kind, documented as amendment v1.17
  of `docs/op-vocabulary-v1.md`.

- UI-to-API conversion now reports when a node's `widgets_values_named` value
  disagrees with its positional `widgets_values` slot. The diagnostic identifies
  the node, widget, and representation used without printing either value.
  Dynamic selectors and row counts still use their positional values ([#1212](https://github.com/Comfy-Org/comfy-cli/issues/1212)).

### Fixed

- `comfy download` sends the Comfy Cloud credential only to output links on
  the Cloud origin (same scheme, host and port as the base URL). A link on
  another host, such as one in an envelope piped in on stdin, is fetched
  without it. Cloud API calls that follow a redirect keep the credential only
  while the redirect stays on the Cloud origin.
- On Windows, a detached background worker survives a parent that runs inside
  a kill-on-close Job Object. `comfy model download --background`, the
  `comfy run` job watcher and the templates cache refresher now ask to break
  away from the job, so they are no longer killed when the command returns. A
  job that does not allow breakaway gets the previous behaviour.
- `comfy install` into a folder that already exists and is not a usable target
  reports an error envelope under `--json`, where it exited 1 with none:
  `install_target_not_git_repo` for a folder that is not a git repository, and
  `install_target_not_comfyui` when a nightly install finds a git repository
  that is not a ComfyUI checkout. Nothing is cloned or installed into it, and
  `details.cloned_by_this_run` says whether this run made the folder.
- `comfy deploy run` reports `deploy_endpoint_unreachable` when the submission
  never left the machine: a refused connection, a name that does not resolve,
  or a proxy that refuses the tunnel. It said `deploy_job_submit_unknown` and
  warned that a job might exist. No job was created, so submitting again is
  safe. A timeout or a reset stays `deploy_job_submit_unknown`.
- `comfy jobs status` and `comfy jobs wait` can now update a tracked local job
  with its finished state from the server when its background watcher has died.
  The update can replace a `watcher_crashed` entry from `comfy jobs ls` and
  preserves any finished state already recorded from the server. If a watcher
  may still be starting or the update fails, `jobs ls` can continue to show
  the previous state even when the server reports a finished job. For a failed
  job, the update removes the failed node's `current_inputs` field. Exception
  messages and tracebacks can still contain input values.

- A Comfy Cloud request made with an API key on a free-tier account (HTTP 403
  `FREE_TIER_NOT_ALLOWED`) now fails with its own error code,
  `cloud_api_key_not_allowed`, instead of a generic error. The message names
  the credential and says to sign in with `comfy cloud login` (and unset
  `COMFY_CLOUD_API_KEY`) or move to a paid plan. `--json` carries `status` and
  `reason`; see `docs/json-output.md`.

- `comfy models search` against a local server that is not running now hints
  `comfy launch` or `--where cloud` instead of "check connectivity / auth"; no
  auth is involved locally. A refused non-loopback host, a timeout or a non-model
  answer each get their own hint instead of `comfy launch`.
- A local agent run with partner nodes no longer fails with "Unauthorized:
  Please login first to use this node" when the agent's handed-in token
  expires mid-run. On a loopback ComfyUI, the stored sign-in's renewable
  partner-node token now outranks a `COMFY_CLOUD_AUTH_TOKEN` that names the
  same user and workspace. A token for another account is still sent as is.

- `comfy launch` on a machine with no `main.py` in the workspace (not
  installed, or an interrupted install) now fails with
  `not_in_workspace` and a hint to run `comfy install`, instead of crashing with
  `FileNotFoundError` reported as `internal_error` ("a comfy-cli bug"). The
  default workspace path resolves even when nothing is installed there.

- UI-to-API conversion fills a required dynamic-combo sub-widget the workflow
  was saved without, such as `should_texture.texture_resolution` on Meshy
  nodes, with its `widgets_values_named` entry or schema default. The server
  rejects a prompt that omits it.
- UI-to-API conversion no longer drops a dynamic combo's sub-widgets when the
  save marks only some of them and carries an extra trailing value. When the
  catalog order reads more widgets, `widgets_values_named` agrees with each
  value read that way, and only control keywords are left over, the catalog
  order wins and conversion reports that it did.
  The Seedream 5.5 image edit template now keeps `size_preset`, `background`,
  `seed` and `watermark` instead of failing validation with four missing
  inputs (#1152).

- Placement sizes a node with a dynamic combo (most partner nodes, such as
  Seedream, Flux 2 and Claude) from the widgets the fresh node shows, the same
  size `add-node` saves on it. The planner used to count only the combo's
  selector, so it under-measured those nodes by 48-72px and placed the next
  node over their lower rows.

- Auto-layout keeps the rows of unconnected nodes in a wired batch level when
  node heights differ.
- Nodes added with `comfy workflow add-node` or `apply` that are unwired to
  existing nodes land beside the last added piece and wrap below the active
  row. Parked nodes outside that row do not set the wrap origin or width.
  Template and subgraph insertion continue to place whole blocks beside the
  existing graph. `layout_quality.score_placement` measures one addition's
  gap, overlap with existing nodes, and resulting aspect ratio.

- Several unconnected nodes added in one edit sit side by side instead of in a
  column. The next edit anchored on the column's lowest node, so repeated
  edits stepped down and to the right; they now wrap into rows (#1225). In a
  batch that wires some of its nodes, the unconnected ones now sit in their own
  columns right of the wired block instead of under its first column, unless
  the block feeds a node already on the canvas. A batch wired only through
  pinned nodes wraps its other nodes into rows the same way. When the wired
  block is too deep to leave room beside it, they wrap into rows below it.


- UI-to-API conversion now sends a `PrimitiveNode`'s value to a widget it is
  directly linked to. It previously sent the target node's own saved copy, so a save where
  the two differed ran with the stale value.
- An INT widget set to a digit string is written as the number instead of
  being refused. `comfy workflow set-widget`, `apply` and slot overrides
  refused `"424242"` for a seed with `expected INT, got str`. A string of
  ASCII digits, with an optional leading `-` and surrounding whitespace, is now
  stored as a JSON number, exact above 2**53, and the edit reports a
  `normalized_value` warning. Any other string (`"1.5"`, `"+5"`, `"0x10"`,
  `""`) is refused as before, and so is a boolean. Recorded as op-vocabulary
  amendment v1.18.
- On Comfy Cloud, a model in the Cloud asset library is no longer reported as
  missing because the node catalog does not list it. `/api/object_info` lists
  only Cloud's curated model library, while a job loads any `models` asset,
  owned by the caller or public, whose name matches exactly. After a catalog
  miss on a model loader's file value, `validate`, `set-widget` and run
  preflight ask `/api/assets` for that exact name, and a match is not a
  finding. `templates fetch` keeps an asset-backed model instead of swapping in
  another precision. Local targets are unchanged. A failed lookup keeps the
  finding. `COMFY_CLI_NO_MODEL_ASSET_LOOKUP=1` turns the lookup off.

- `comfy outdated` no longer flags a no-tag core checkout as outdated when its
  abbreviated SHA happens to parse as a version (`0a12345` read as a
  pre-release older than any tag).
- `comfy deploy cancel` cancels again. It sent `DELETE
  /v1/deployments/{id}/pending-update`, a route comfy-deploy never served, so
  every cancel answered `deploy_updates_unavailable`. It now stops the copy the
  deployment's `pendingUpdate` names, as the platform site does, and reads the
  deployment until that update ends; rollbacks and GPU/region moves cancel
  the same way. A deployment with nothing waiting exits 0 with `changed:
  false`, as does a stop the service refuses with 409 `CURRENT_RELEASE`
  because the update already landed or ended. A cancel racing another cancel
  can still report `changed: true`: comfy-deploy accepts a stop of a copy that
  is already stopped. Cancel waits up to ten minutes for the
  waiting update to end, not for its copy to finish stopping: a cancelled
  GPU/region move whose `pendingUpdate` reads `failed` has ended. An update
  still waiting after that exits 75 with `deploy_watch_lost`.

- Workflow conversion can restore an ordinary, non-structural widget from
  `widgets_values_named` when the positional `widgets_values` array ends after
  at least one corroborating slot. A complete `inputs[]` widget inventory
  remains authoritative about which widgets the save actually carried.

- `comfy model download --background` no longer drops the Hugging Face token
  when the URL names the host in its fully-qualified, trailing-dot form
  (`https://huggingface.co./org/repo/resolve/main/model.safetensors`). The
  foreground resolved the file, decided the token was required and recorded
  that; the background worker then re-checked the URL against a second,
  separately written list of HF hosts that did not strip the trailing dot, sent
  no `Authorization` header, and failed unauthorized against a repo the token
  could read — while the same URL downloaded fine without `--background`. The
  recognizer's host set and the token gate's are now derived from one tuple, so
  adding a host to one and not the other fails a test instead of a download.

- Telemetry no longer loses the last event of a run when `posthog` resolves to
  7.38.1 or newer. The CLI drops PostHog's own exit hook so its own 5-second,
  bounded flush is the only shutdown drain, but PostHog renamed that hook from
  `join` to `_atexit` in 7.38.1, inside the allowed version range, and removing
  a hook by the old name silently removes nothing. PostHog's hook then ran first, closed
  the delivery consumers against its own 1-second budget, and the queued
  `command_finished` event went with them.

- A cloud `comfy run --output-node-ids` (and `comfy jobs watch` / `jobs status`
  on such a job) no longer warns `partial_execution_targets_ignored` when the
  only output outside the targets is a cached preview from an intermediate
  node such as Crop Image or Painter, which ComfyUI can replay at the end of a
  run. Only output nodes outside the targets count. The submitted graph's
  output nodes are kept on the job record, since `jobs watch` has no node
  catalog; older records and runs without the catalog keep the old check.

### Changed

- `comfy knowledge resolve` resolves an exact canonical model id before any
  case-folded alias. Two ids that differ only by letter case each resolve to
  themselves by exact spelling, and any other casing of them resolves to
  neither, where one of the two used to win. This replaces the 1.27.0 rule
  that never suggested such an id: it now resolves to itself, so
  `candidate_ids` may list it. The ambiguous folded spelling has no single
  owner, so it is absent from alias-based `close_matches` and from the alias
  count in `comfy knowledge status`. Suggestions also skip a name or alias
  holding a non-ASCII letter, number, combining mark or control character,
  and an id with surrounding whitespace is never suggested. Unicode
  punctuation, symbols and separators still separate words.
- The `comfy-build` skill now tells an agent not to write node code into a
  build for node classes nothing installable provides (`unresolvedClasses`). It
  stops before changing the spec, lists the classes, and asks the user how to go
  on. `comfy-build-failures` says the same where it lists `unresolvedClasses`.

- **Breaking:** `comfy knowledge pick <phrase>` that matches no capability no
  longer returns every capability's description. The payload keeps the full
  id-sorted `capabilities` list but drops `description` from its items on a
  miss, and adds a bounded `candidates` array carrying the best-scoring
  capabilities, most likely first, with their descriptions. A bare `comfy
  knowledge pick` with no argument is unchanged and still carries every
  description. On the shipped bundle the miss payload goes from 50,437 to
  6,085 bytes, and for a phrase that scores against several rows the caller
  now gets the ranked shortlist the resolver computed instead of a catalog it
  has to search by hand.

- The `comfy-run-on-cloud` skill prepares everything it can without asking,
  then asks every question in one stop (as question cards where the client has
  them) and runs to the link without stopping again. It offers changing the
  workflow or keeping it and making a custom build as one choice, the build
  from the whole install or from the workflow alone, with the GPU and a cost
  table; remembers a test-job yes for retries of the same workflow; shows the
  steps left as a checklist; looks for a missing model's public source and
  offers same-name variants only as a choice; ends a blocked report with ways
  to unblock it; and replaces its earlier save with `workflow save --replace`.
- `comfy build push` refuses a local custom node over 2 GiB before it uploads
  anything, and names the node, its size and the limit. It packages the custom
  nodes before it hashes any model, so the refusal comes before a long model
  hash. `--dry-run` refuses it the same way. The builder cannot use a node that
  large, so a push used to upload it and the release's build then failed.
  `build pull`, `build init`, `build update` and `build status` still read such
  a node, so a pull can drop it from the spec.
- `comfy skills install --target` takes the names people type: `claude` for
  `claude-code` and `AGENTS.md` for `agents-md`. Matching ignores case and
  surrounding spaces, and passing two spellings of one target writes it once.
  `--scope` is matched the same way. A refused value now says which mistake it
  looks like — a flag the option swallowed, a path that is one of our own
  destinations (pointed back at that target's name), a path meant for `--skill`,
  or a name with no target — and both `--target` options' help names the three
  choices, which it never did. `codex`, `aider` and the bare `agents` are
  refused on purpose, each naming the reason: Codex reads `~/.codex/AGENTS.md`
  rather than the `~/AGENTS.md` that `agents-md` writes at the default scope,
  Aider loads a conventions file only when one is passed to it, and `agents` is
  ambiguous with a `.agents/` directory. The follow-up notice an `agents-md`
  install prints now matches the scope it wrote at: it said to run Codex "from
  inside this directory", which is the answer at `--scope project` and no answer
  at the default `--scope user`, where the file is `~/AGENTS.md` and Codex reads
  it from nowhere — so it now points a user-scope install at `--scope project`
  instead. Two paths that are not destinations no longer get pointed at one:
  an `AGENTS.md` inside a tool's own dot-directory (`~/.codex/AGENTS.md`) is a
  file this command does not write at any scope and now says so, and a skill
  DIRECTORY under a destination (`~/.claude/skills/my-skill`) goes to `--skill`
  like its `SKILL.md` already did.

### Removed

- `comfy generate` drops three model aliases whose cloud routes are retired, so
  every submit was already refused: `kling-extend` (Kling retired the V1.x
  models the video-extend route accepts), and `luma` and `luma-i2v` (Luma
  retired its Ray video models and shut Photon down). Submitting one now
  returns the usual unknown-model error with suggestions rather than failing at
  the proxy. `comfy generate resume <alias> <job_id>` still accepts all three,
  since the proxy still serves the routes a job is fetched from, so a job
  submitted before the retirement can still be collected.

### Fixed

- `comfy run --where cloud` and `comfy workflow set-widget --where cloud` no
  longer refuse a model the workspace uploaded to its Comfy Cloud model library
  (`comfy model upload`). Cloud's node list only offers Cloud's own models, so
  the pre-submit check failed every upload with `unknown_enum_value` (`run`:
  `workflow_unknown_nodes`), although Cloud runs it. Before refusing a model
  file value of an input that picks a model file, both commands now look it up
  in the library, by the same lookup and matching rule as `comfy workflow
  check`, and accept a value found there.
  A model nobody holds is still refused, and the hint now says what the library
  said: no such model, the upload's name when it sits under another folder, or
  that the library could not be read. A workflow that names only Cloud's own
  models makes no extra request. The library lookup, `comfy workflow check`'s
  included, refuses a redirect instead of following it with the Cloud
  credentials attached.
- A `comfy workflow set-widget` edit keeps the frontend's name-keyed
  `widgets_values_named` register coherent, not just on DynamicGroup nodes.
  Editing any ordinary node published the new value positionally and left the
  pre-edit value in that register, so a consumer restoring values by name
  reverted the write — the frontend writes the register on every save and
  prefers it when restoring. This implements Amendment A23 of the multiplayer
  schema, which already specified the behaviour: update only a register that is
  already a name-keyed object and already carries the name, and only when the
  addressed widget is that name's final occurrence. A duplicated name is left
  alone, because one name-keyed slot belongs to the final occurrence and writing
  an earlier one's value there would be a corrupt read rather than a stale one.
- `comfy workflow add-node` now names the successor for a deprecated family
  split by a format qualifier. Core's audio writers retire as `Save Audio
  (FLAC|MP3|Opus) (DEPRECATED)` with `Save Audio (Advanced)` as the live
  successor, so stripping only `(DEPRECATED)` left `save audio (flac)`, matched
  nothing, and all three reported `"replacement": null` — the caller was told
  the class was retired but not what to use. The lookup falls back to the name
  before the qualifier, and only when exactly one live class answers to it in
  the same pack, category and billing kind, the retirement marker was actually
  removed from the retired name, and the candidate does not announce its own
  retirement by name; anything else still reports no replacement rather than
  guessing, because the caller substitutes this class id directly.
- `comfy generate seedance` with a Seedance 2.x model (`--model
  dreamina-seedance-2-*`) now polls the job on
  `/proxy/byteplus-seedance2/...`, the route that serves those tasks. It polled
  `/proxy/byteplus/...`, which answers 404 `ResourceNotFound` for them, so the
  run failed after the job was submitted and billed. `--async` prints the
  resume command with `--model <id>` for every Seedance job, and `comfy generate
  resume seedance <job_id> --model <id>` polls the matching route (without `--model`,
  resume uses the model a submit without `--model` would send). Seedance 1.x
  jobs still poll `/proxy/byteplus/...`. A Seedance poll that answers `expired`
  now ends as a failure, for 1.x and 2.x jobs alike, instead of polling on until
  the timeout.
- Writing a declared promoted widget before a legacy `proxyWidgets` slot no
  longer shifts the host's other values. Pending proxy migration now runs before
  the first host write, including when edits are saved in separate calls.

- The two dynamic-combo mismatch reports in UI→API conversion are logged at
  ERROR, so the CLI's default `LOG_LEVEL` no longer drops them. A saved
  `COMFY_DYNAMICCOMBO_V3` selector that names no option in the current schema
  (a partner model renamed or removed server-side) leaves its sub-input slots
  unconsumed and shifts every later widget — on a Seedance text-to-video graph
  the prompt string lands in `seed` and a resolution string in `watermark`.
  The converter cannot recover that alignment and reported it so the corruption
  would not be silent, but the report was a WARNING and `setup_logging`
  defaults the level to ERROR, so nothing was printed. The same applied to a
  nesting chain past the expansion depth limit. Both tests asserted the record
  was created under a forced `caplog` floor rather than that it survived the
  level the CLI runs at; a third test now pins that.

- `comfy download` with no `--out-dir` now resolves the output directory the
  way it has always documented: the governing `project/1` root's `outputs/`,
  else the `default_project_dir` config key's `outputs/`, else `./outputs`.
  The option's default was the literal `./outputs`, which is truthy, so that
  resolution was unreachable from the command and a download run from a
  subdirectory of a project wrote to `<cwd>/outputs` instead of the project
  root's. Passing `--out-dir`/`-o` is unchanged.

- `comfy model download --url` now refuses a Hugging Face *page* URL instead of
  downloading the page. A bare repo link
  (`https://huggingface.co/<org>/<repo>`), a `/tree/<branch>` browser, or a
  dataset or space landing page is not a model file, but Hugging Face answers
  all of them `200 text/html`. The URL was not recognised as Hugging Face (only
  `/resolve/` and `/blob/` links are), so it fell through to the "source is
  unknown, treat it as a direct file URL" path and the transfer **succeeded**:
  with `--filename flux1-dev.safetensors` the command printed `Done` after
  writing 276 KB of model-card HTML into `models/checkpoints/`, and
  `comfy models search` listed it as installed because it reads filenames and
  never content. The failure then surfaced much later as an opaque parse error
  inside ComfyUI. It is now a `hf_not_a_file` `envelope/1` error whose hint
  names the form that works, raised before anything is fetched or written.
  A page is identified by its own shape, not as "whatever the Hugging Face hub
  parser rejects", so the file forms that parser cannot read still download
  through the direct-URL path as they did before: dataset and space files
  (`/datasets/<org>/<repo>/resolve/<branch>/<file>`), unnamespaced legacy repos
  (`/gpt2/resolve/main/<file>`) and `/raw/<branch>/<file>`. The refusal covers
  Hugging Face's own hosts rather than two literal spellings, so `hf.co`,
  a `www.` prefix, a capitalised host and an explicit `:443` are refused too
  instead of falling through and saving the page. A `/blob/` link — Hugging
  Face's HTML file viewer, and the second form the hint names — now downloads
  its `/resolve/` sibling, so following the hint cannot land the viewer page
  where the model belongs. That holds for every Hugging Face URL shape,
  including a dataset's, a space's and a legacy repo's, so the hint is true
  wherever it is shown. Plain file URLs on every other host are unchanged.

## [1.29.0] - 2026-11-24

[Full notes](https://github.com/Comfy-Org/comfy-cli/releases/tag/v1.29.0) · 16 commits since v1.28.0. Breaking changes are marked **Breaking** under Changed.

### Added

- `comfy deploy models add <deployment> <file> --type <folder>`, `comfy deploy
  models ls <deployment>` and `comfy deploy models rm <deployment> <name>` add a
  model file straight to a deployment with no new release, list those files, and
  remove one. `add` uploads in pieces, 8 at a time, adds the file before its
  bytes land, and waits until it is ready (`--no-wait` returns once sent), for
  up to 30 minutes: past that, or after a minute of reads the deploy API does
  not answer, it exits 75 with `deploy_model_wait_timeout`, and a file whose
  removal starts while it is being added exits 1 with `deploy_model_removed`
  (add it again once `ls` no longer lists it); a send that fails after the file
  was added takes it off the deployment again only where the upload definitely
  failed (a piece not sent, the builder refusing the join), or its hint names
  the `rm` to run where that fails; Ctrl-C removes nothing, so it stops at once,
  and prints the `comfy deploy models rm <deployment> <id>` to run; where the
  builder's join went unanswered (a timeout, a dropped connection, a 5xx) the
  builder may have stored the file, so the entry stays and the hint says it may
  still be adding and to check it with `ls`: remove it by id only if `ls` shows
  it failed, or to cancel it, since copying can run well past 30 minutes;
  where adding models is not on it exits 1 with `deploy_models_unavailable`
  before sending the pieces. A builder that cannot take pieces gets one PUT, and
  the file is added once it ends, so there the whole file is sent before that
  refusal. The builder refusing the upload is `build_builder_error` with its own
  sentence. `comfy deploy run` reports a job naming a file still being added as
  `deploy_model_not_ready` and one naming a failed file as
  `deploy_model_failed`, without retrying. `comfy assets library upload` and
  `comfy model upload` now say first how to add a model to a deployment (`comfy
  deploy models add <deployment> <file> --type <folder>`).
- `comfy extension list`, `comfy extension disable <folder>` and
  `comfy extension enable <folder>` turn a custom node pack's frontend code off
  or on through the running local ComfyUI's `Comfy.Extension.DisabledPacks`
  setting, which needs ComfyUI_frontend 1.59 or later (the frontend checks it
  before importing a folder's scripts; the command warns when ComfyUI pins an
  older frontend). No restart: the change applies on the next page reload. Other
  switched-off folders are kept (the setting is re-read just before the
  write), an unknown folder is refused, and a malformed setting is reported
  instead of overwritten. `--user` picks the user under `--multi-user`.
- `comfy node show agent-created` (and `simple-show agent-created`) lists the
  custom node packs the local Comfy agent says it created, read from the
  `.comfy-agent-install` record in each pack: enabled, switched off with a
  `.disabled` suffix, or moved to `custom_nodes/.disabled` by ComfyUI-Manager.
  The record's signature cannot be checked by comfy-cli, so the output (and
  `data.verified` in `--json`) says the packs are unverified.
- `comfy node validate` runs an advisory hygiene check on packs the local
  Comfy agent writes (an install record or an `agent.` extension name), or on
  any pack with `--agent-pack`. It reports what Settings > Extensions cannot
  turn off: code at module top level and CSS aimed at the whole page, plus an
  extension name with no `agent.` prefix or provenance. Findings never fail
  validation.

### Changed

- **Breaking:** `comfy generate --emit-workflow` / `--emit-ops` with two or
  more `--image` files no longer builds a chain of the deprecated `ImageBatch`
  node. The images now go into one `BatchImagesNode` (one slot per image, in
  `--image` order), so the emitted graph has no node marked deprecated in
  ComfyUI. N images now give one batch node instead of N-1, so the emitted node
  classes and ids differ, and the graph loads only on a ComfyUI that has
  `BatchImagesNode`. More than 50 files for one image flag, the node's limit,
  now fails with an emit error; the old chain took any number.
- **Breaking:** stream-dialect conformance: `comfy jobs watch` now emits one
  `execution_cached` event **per cached node** (`{"node": "<id>", …}`), the same
  shape `comfy run` has always emitted, instead of the single list-shaped
  `{"nodes": [...]}` event that shipped in 1.16.0. `docs/json-output.md`
  promises the run stream and the watch stream speak one dialect, so a consumer
  written against the documented run dialect was undercounting every cached node
  beyond the first on a watch stream. Consumers written to the documented shape
  are unaffected or fixed by this; the `nodes` array remains accepted by the
  published event schema so a stream captured from 1.16.0 still validates.
- The Run on Cloud skill asks before submitting one paid test job, including
  validation and preflight runs. Declining still saves the prepared workflow
  and returns its Cloud link with execution marked unverified. Upload, build,
  and deployment approvals remain separate from job consent.

### Fixed

- `comfy templates ls --model` (and `templates get --where model=`) find a template asked for by base model plus variant. The gallery lists the base model in `models` ("Seedream 5.0", "Krea 2") and names the variant only in the title, tags or template name, so `--model "Seedream 5.0 Lite"`, `--model "krea 2 turbo"` and `--model "Qwen Image ControlNet"` found nothing. A template now also matches when the first word is a word of one of its model names and every other word is a whole word of that model name, the title, the tags or the template name; a number outside the model name counts only in the title. A query that matched before matches the same templates.
- Outputs from `comfy run` on a UI-format workflow (the canvas `nodes` +
  `links` shape, which is how the Comfy agent runs a canvas) now drag back onto
  the ComfyUI canvas as a workflow. The run sends the canvas graph as
  `extra_data.extra_pnginfo.workflow`, the same as the editor's Queue button,
  so save nodes (SaveImage, VHS Video Combine and others) write `workflow`
  next to `prompt`. Before, the files carried only `prompt` and dropped in as a
  plain image or video. Applies to local and `--where cloud` runs; API-format
  inputs are unchanged.
- A long partner-node run on a local ComfyUI, signed in with `comfy cloud
  login`, no longer stops with "Unauthorized: Please login first" after the
  provider task was created, wherever Comfy Cloud issues partner-node tokens
  to comfy-cli. `comfy run` against a loopback ComfyUI now gives it a
  partner-node token in place of the fifteen-minute sign-in token. It lasts
  about 90 minutes, and ComfyUI 0.43.0 or later renews it during the run.
  comfy-cli caches one token per sign-in, renews it before a run when it has
  less than 45 minutes left, and mints a new one only when renewal is refused
  or cannot help. When Comfy Cloud refuses the mint, the run gets the sign-in
  token as before, refreshed when possible, and a run longer than that token
  can still stop. `comfy cloud logout` clears the sign-in, then revokes every
  partner-node session of it; that also ends token renewal for Cloud jobs
  submitted with the sign-in, which matters only when their API node runs more
  than 90 minutes after submit. Its envelope reports
  `partner_node_revocation`: `sign_in` for every session of the sign-in,
  `token` for the cached token's own, `failed`, or `null` for an environment
  without partner-node tokens. A new `comfy cloud login` revokes only the
  cached token's own session, so Cloud jobs keep renewing, and warns when it
  cannot. API keys, `COMFY_CLOUD_AUTH_TOKEN`, `comfy deploy run` and a ComfyUI
  on another host (which gets no partner-node credential, as before) are
  unchanged.
- A local `comfy run` signed in with `comfy cloud login` no longer asks Comfy
  Cloud for a partner-node token on every run once a mint has failed (Comfy
  Cloud refused it, was unreachable or did not answer). comfy-cli remembers
  the failure for that sign-in and environment for 10 minutes. Meanwhile runs
  make no mint request and get the sign-in token, refreshed unless it is under
  a minute old. A hanging mint is tried once per 10 minutes, not on every run;
  only the runs that start while it hangs wait for it. A new
  `comfy cloud login` or `comfy setup` sign-in, `comfy cloud logout`, a
  successful mint, and a successful renewal that the session's end does not
  cut short end the wait. Renewal of a cached partner-node token is
  unchanged.
- Two `comfy model download` runs from different workspaces aimed at the same
  file now refuse each other. Before, each workspace kept its own download
  claims, so both runs wrote the file. This is the default case on Comfy
  Desktop, where every install saves into one shared model library. Claims
  now live in `download-claims/` in comfy-cli's config directory, or inside
  the absolute directory `COMFY_DOWNLOAD_CLAIMS_DIR` names. Finish running
  downloads before upgrading, since an older version keeps its claims per
  workspace ([#1095](https://github.com/Comfy-Org/comfy-cli/issues/1095)).
- `comfy run` and `comfy run --emit-workflow` on a canvas (UI-format)
  workflow now keep a record-valued widget on its own input, for any node
  whose schema is readable and declares a widget input of its own. A node that
  saves a record in `widgets_values` — `ImageCropV2`'s `crop_region`, a
  CurveEditor's `curve` — was read as a Power Lora Loader row as soon as any
  one of the node's widget values was a record, so that record was dropped
  and the input was filled from the node's schema default instead. Nothing
  warned and the job still ran: in the bundled `3d_pixal3d_multi_views`
  template all four crops became the same 512x512 corner of the input image,
  the four views fed to the conditioning node were identical, and the mesh
  came out radially symmetric — while the same workflow queued from the
  ComfyUI canvas was correct. The Lora-row shortcut now applies only to a
  node that declares no widget slots of its own; a record it does not
  understand is reported in a warning rather than discarded in silence; and a
  malformed `type` key no longer raises a `TypeError` that drops the whole
  node, valid Lora rows included. A legacy "no rows yet" Lora save
  (`[{}, ""]`) keeps its markers off real sockets such as `model` and `clip`.
  A node whose type is missing from the server's `object_info` has no schema to
  read, so a self-naming record on such a node still goes down the Lora-row
  path as before
  ([#1011](https://github.com/Comfy-Org/comfy-cli/issues/1011)).

## [1.28.0] - 2026-11-18

[Full notes](https://github.com/Comfy-Org/comfy-cli/releases/tag/v1.28.0) · 2 commits since v1.27.0.

### Added

- `comfy jobs watch --where cloud` and `comfy jobs status --where cloud` check a
  finished `comfy run --output-node-ids` job the way `comfy run --wait` does:
  `data.warnings` reports `partial_execution` for a target that returned
  nothing and `partial_execution_targets_ignored` when the server also ran
  nodes outside the targets. An async targeted run records its targets on the
  job state file, and its `queued` envelope carries a `data.note` naming the
  watch command.

## [1.27.0] - 2026-11-18

[Full notes](https://github.com/Comfy-Org/comfy-cli/releases/tag/v1.27.0) · 24 commits since v1.26.0. Breaking changes are marked **Breaking** under Changed.

### Added

- `comfy templates ls --local-only` drops partner-API templates from the
  index (a name starting with `api_`, or an API tag) with no network
  beyond the index. `--runnable` implies `--local-only`, then checks
  each remaining template against the local install and annotates every
  row with a verdict and `missing_count`. A single template's fetch or
  parse failure becomes `verdict: "unknown"` with a warning and does not
  abort the list. A workflow body with no `nodes` list is `unknown`, not
  `runnable`. A model folder whose listing fails with an HTTP error other
  than 404 is reported missing with a warning. When the local server's
  object_info is unavailable, a run-level warning says verdicts rely on
  the index heuristic alone. The JSON payload adds `local_only_dropped`.
  An oversized folder listing is `model_listing_too_large`.
- `comfy models search`, `list-folders`, `list-folder` and `show` take
  `--host`/`--port` the same way `comfy upload` does, so they can point
  at a specific local ComfyUI without `COMFY_LOCAL_URL`. The flags are
  rejected against an effective cloud target with `host_flag_cloud`, and
  a bad host or port yields `host_port_invalid` instead of a traceback.
  With no flags, behavior is unchanged.
- `comfy workflow slots` rows for a subgraph's promoted widgets carry
  `source_address`, the interior node and widget the row stands for
  (`57/28.unet_name`), resolved through nested promotions and renamed inputs.
  The key is optional: a row omits it when its interior widget does not
  resolve, when its value comes from an interior PrimitiveNode, or when the
  input is a plain legacy `proxyWidgets` fallback (a legacy entry that will be
  repaired into a linked input does carry it).
  The row's `address` is unchanged and stays the one to edit.
- `comfy build init`, `update` and `validate` carry `data.warnings[]` as
  `{code, message}` under `--json`. `build_comfy_version_missing` means the
  spec has no `baseComfyVersion`; `build_snapshot_empty` means a
  `--from-snapshot` import carries no custom nodes or models. Its message says
  whether the snapshot lists none (likely older than the install) or counts
  the listed packs left out by cause: disabled, or the importer's own advisory
  line for each cause its report gives, with no cause guessed where the report
  gives none. On stderr those advisory lines appear only inside this warning,
  so each pack is named once (also warned in pretty output); `--json` still
  carries them under `advisories` as well.
- `comfy build release create` refuses a spec with no `baseComfyVersion` with
  `build_comfy_version_missing` when the Build it names has none either, before
  the cut, and the hint names `comfy build update --comfy-version <ref>`. With
  `--id` the spec is not read.
- `comfy build validate --remote` asks a model's own `sourceUri` for its hash
  when the entry also has a `sha256` (Hugging Face's `X-Linked-Etag`, with one
  HEAD that does not follow redirects). Only an https link with no user or
  password before its host, written out or percent-encoded (`TOKEN%40host`),
  is asked, so a credential in the link never goes out without TLS or to a
  proxy. The lookup reads
  `declared_ok` or `declared_mismatch`, with the link's hash in
  `sourceSha256`. Each HEAD, from connect to its last header, may take 5
  seconds and all of them 15 seconds
  together; a link past that budget, or one that states no hash or does not
  answer, gets the filename lookup as before. ADR-BUILD-VALIDATION-0015
  records that `validate --remote` now contacts the model hosts.

### Changed

- **Breaking:** a bad `--where` (or `COMFY_WHERE` / a top-level
  `--where`) on `comfy nodes` and `comfy jobs` now emits the shared
  `where_invalid` envelope and a non-zero exit. Before, `comfy --json
  nodes show --where bogus` printed a traceback with nothing on stdout,
  and `comfy --json jobs ls --where bogus` printed a successful local
  listing for a target the caller never named.
- **Breaking:** a 403 `insufficient_scope` on `comfy run submit` (and the
  following poll) now emits `cloud_unauthorized` instead of
  `cloud_http_error`. The message says the login predates a permission
  change and `comfy cloud login` fixes it, and the envelope carries
  `details.reason` and `details.required_scope`. `comfy cloud login` now
  also requests the `comfy-cloud:secrets:write` and
  `comfy-cloud:agent:write` default OAuth scopes, so a new login can
  call the Cloud secrets and agent APIs. A refresh does not widen an
  existing grant; a session minted before this change needs a re-login
  for those scopes.
- The `comfy-run-on-cloud` skill makes a custom build from the person's whole
  install (Path A of `comfy-build`), not from the workflow alone
  (`--from-workflow`). Its custom build step is short and uploads nothing
  before one yes to the plan.
- `comfy build quota` uses the release and active-deployment counts the builder
  and comfy-deploy send with their limits, when they do: such a count is exact
  (`exact: true` for deployments, no `truncated` for releases), and the note
  saying it can read low is left out. `note` is empty when nothing is left to say.

### Fixed

- A failed `comfy run` or `comfy jobs watch` no longer prints the failing
  node's inputs, which can hold an API key: `comfy run` drops them from its
  error dump and `execution_error` stream event, and `jobs watch` from its
  envelope when ComfyUI's live error event has no traceback.
- `comfy knowledge resolve` no longer suggests, in `candidate_ids`, a model id
  that differs from another id only by letter case. Such an id resolves to the
  other model, so retrying it would pick the wrong one.
- The `comfy-build`, `comfy-build-pins`, `comfy-build-authoring` and
  `comfy-build-failures` skills say an ordinary version pin in
  `pipDependencies` adds no package, where they said any line never does. They
  name the two kinds of line the builder installs on their own: a wheel by its
  `https://` address, and an exact, unmarked `nvidia-vfx` pin.
- A snapshot import's advisories name a pending or disowned Registry pack
  once: the `unresolvedNodes` line leaves out the packs `registryPending` and
  `notInRegistry` already name. A pending pack's line says to import again once
  the Comfy Registry finishes publishing it, where it said the build would wait
  or fail on it; the importer leaves that pack out of the spec.
- `comfy build update --comfy-version <ref>` on a spec with no install beside
  it (imported from a workflow or a snapshot) sets the version without a rescan
  (`source: "spec"`). A rescan that cannot run names that command and
  `update --from-workflow` in its hint, and every `update` envelope, errors
  included, says `command: "build update"`.
- A bare `comfy deploy ls` with no spec in the current folder lists the
  workspace, as `--workspace` does, instead of failing with
  `build_spec_not_found`. A PATH that holds no spec still fails. Under `--json`
  the payload says what was listed: `scope: "build"` with the `buildId`, or
  `scope: "workspace"`.
- A `build_spec_invalid` for a `localPath` that does not resolve keeps its
  advice to fix the named field, then says which folder `localPath` was read
  under and names `--models-dir` and `--custom-nodes-dir`. A spec written apart
  from its install (`init -o`) needs the folder for each kind of entry it lists
  on `validate` and `push`.
- `comfy build status` on a spec that was never pushed reports the local half
  and `remote.state: "not_pushed"` instead of asking for `--id` or offering a
  Build picker. It needs no sign-in then, since it reads nothing from the
  builder. `remote.state` is `"pushed"` otherwise. `build.id` is left out
  when no Build is named, so it stays a string wherever it appears.
- A `nodes` or `validate` command that cannot read `object_info` now names the
  reason it actually hit instead of telling you to start a server that is
  already running. Over the 64 MiB fetch cap, the hint says so and points at
  the route that works — save the catalog and pass `--input` (the file loader
  has no cap). The command it gives you is one you can paste: loud on failure
  (`-f`, so a 401 body is never saved as a catalog), size-capped by
  `--max-filesize` where the server states the size up front, and on a Comfy
  Cloud target it carries the API key the fetch needs, since an anonymous one
  cannot work there. For a non-loopback host in local
  mode it names both real routes, `--where cloud` for Comfy Cloud and a saved
  catalog for a self-hosted remote. The generic "pass `--input <path>`, or
  start the server" hint is unchanged for every other load failure, and so is
  that failure's `error.details`
  ([comfy-mcp#252](https://github.com/Comfy-Org/comfy-mcp/issues/252)).

## [1.26.0] - 2026-11-11

[Full notes](https://github.com/Comfy-Org/comfy-cli/releases/tag/v1.26.0) · 29 commits since v1.25.0.

### Added

- `comfy build quota` shows the releases and active deployments the workspace
  holds against its limits. A limit that cannot be read, or whose body lacks
  the service's shape, is `null` with `limitKnown: false`, and the counts still
  print. The release count covers only the Builds the caller can see, and past
  100 Builds only the first 100 (`truncated`, said beside the count). The
  active-deployment count comes from the deploy list, which can miss a slot
  held by a stopped deployment's queued replacement, so it is marked
  `exact: false` and printed as "at least". Deployments are read the way the
  deploy commands read them; when `--builder-url` or `COMFY_BUILDER_URL`
  points the builder elsewhere, or `COMFY_BUILDER_TOKEN` signs the builder
  reads with another credential, `note` says so.

- A release cut refused at the release limit (`build_release_limit`) lists, under
  `--json`, each visible Build in `details.builds`: its release count, its
  newest release, and how many deployments use it (`deployments` and `inUse`).
  No page request of those reads starts after 10 seconds, and
  `details.buildsTruncated` marks a list cut short. The Builds are read before
  the deployments. The Build list stays, and only each Build's `deployments`
  and `inUse` are left out, in three cases: the deployment read fails or is
  still running at 10 seconds; `COMFY_BUILDER_TOKEN` signs the builder reads
  with another credential than the deploy commands'; or the builder URL
  (`--builder-url` or `COMFY_BUILDER_URL`) is on another host than the deploy
  URL. A `comfy deploy up`
  create, restart or move refused at the active-deployment limit
  (`deploy_quota_exceeded`) lists the deployments holding a slot in
  `details.activeDeployments`, whenever the refusal names that limit, and says
  `comfy deploy stop` frees one; a refusal over the per-deployment worker limit
  lists none. When the extra reads fail, both envelopes are as before.

- The `comfy-run-on-cloud` agent skill, installed with the other bundled
  skills and read with `comfy skills show comfy-run-on-cloud`. It takes one
  workflow from a running local ComfyUI (read through the server's
  `/api/userdata`, so no folder path is needed) to Comfy Cloud: it checks the
  workflow with `comfy workflow check --where cloud --models-dir` (the
  install's model folders, so a local model that differs from Cloud's copy
  blocks), then runs it on Comfy Cloud as is, on an existing build in the workspace, with a lossless node swap
  made on a copy, with a lossy swap the person agreed to, or on a custom build.
  A model the check cannot prove the same runs on Cloud's copy and is named in
  the report. Every local file upload is asked by name, models go through
  `comfy model upload` after a dry run, a deployment run holds its automatic
  uploads with `--no-upload` and then uploads only the approved files with
  `--allow-upload`, and the agent runs
  one real job before it saves with `comfy workflow save --where cloud` and
  hands back the save's link (or says there is none for a record-only save).
  `comfy_cli/skills/comfy-run-on-cloud/PROMPT-TEMPLATE.md` is the prompt local
  ComfyUI's Copy prompt button gives the agent. `comfy-build` points a
  single-workflow request at the new skill, `comfy-build-failures` says a
  missing import needs a way to install it before another cut, and
  `comfy-deploy` and `comfy-deploy-failures` read a deployment with
  `deploy show` outside a Build folder, since `deploy status` needs one.
  Builds on #1008.

- `comfy deploy run --allow-upload <hash>` (repeatable) uploads a local file
  the deployment lacks only if its hash is listed; any other file fails with
  `deploy_asset_missing` and is not sent. A file Cloud already holds is reused
  by hash with no copy. A file it must upload is copied once to a private
  temporary file, checked against the approved hash and sent from that copy,
  so a file rewritten in between cannot send bytes nobody approved. A temp
  folder without room for the whole file is refused before any byte is
  copied, with `deploy_asset_upload_failed`. That file is not uploaded;
  approved files before it may already be, and a retry reuses them. The
  `--allow-upload` refusal, and the one from
  `--no-upload`, now lists every such file in `details.missing[]` (absolute
  `local_path`, `bytes`, `hash`) rather than stopping at the first, so a person
  can approve the exact files the scanner picked. When two asset folders hold
  files of the same name, this shows which one it picked.

- `comfy workflow check <file> --where cloud` says whether Comfy Cloud runs a
  workflow with no custom build. Signed in, it reads Cloud's node list and your
  uploaded models, and answers `covered`, `covered_with_remaps` (a model sits in
  another folder on Cloud), `covered_needs_check` (a model is not proven the
  same file) or `needs_build`, with each blocking node type or model, its models
  folder and any local copy. `--models-dir` hashes local copies against Cloud's;
  `--apply-remaps --out <file>` writes a remapped copy and leaves the original
  alone.

- `comfy workflow save` on Comfy Cloud, when the workspace's
  `cli_cloud_save_enabled` flag is on, writes an editor-format workflow into a
  new folder in the Cloud Workflows sidebar (`<name>`, then `<name> (2)` and so
  on; it never replaces a file or adds to an existing workflow) and prints a
  link that opens the folder, on Comfy Cloud itself or on the build
  `--deployment <id>` names. The output keeps `workflow_id` and
  `latest_version`. An API-format workflow keeps the record-only save.
  `comfy workflow delete` still deletes only the record; with the flag on it
  warns (`sidebar_file_kept`) when the workflow's sidebar file stays, naming
  the file to remove in Comfy Cloud. A file counts as the workflow's only when
  no other live workflow has its name and it matches the workflow's latest
  version, so a same-named file of another workflow is never named. With the
  flag off, or when Cloud's
  features cannot be read, save and delete are unchanged.

- `comfy knowledge pick` includes authored discovery-only routes in a separate
  `discovery` list, marks every route `ranking: "unranked"`, and carries the
  capability's `failure_policy` without promoting or reordering ranked picks.
  `--check-local` reports `discovery_not_checked` when ranked-pick checks pass
  but discovery routes are present.

- `comfy model upload <file> --type <folder> --where cloud` uploads one local
  model file into your Comfy Cloud model library, so a workflow run on Comfy
  Cloud can load it, e.g. `comfy model upload my_style.safetensors --type loras
  --where cloud`. Run it with `--dry-run` first: it checks the file, the folder
  and the library, uploads nothing, and prints the file's sha256. Check that
  sha256 with `shasum -a 256` before you approve. The real upload asks before it
  starts. An agent (or any `--json` caller the CLI takes for one) must pass
  `--yes`, or it gets `model_upload_needs_confirm` and nothing is sent.
  `--expected-sha256 <sha>` uploads nothing unless the file still has the bytes
  the dry run reported. `--workspace <id>` uploads nothing unless this sign-in
  uploads into that workspace (`asset_upload_wrong_workspace`). The `--json`
  output (the `model_upload` schema) carries `loader_path`, the value a
  workflow's loader node takes to load the file on Comfy Cloud. It is Comfy
  Cloud's own value from its record of the model, and null when Comfy Cloud
  gives none or when a dry run would upload. Builds on #1008.

- `comfy model upload` and `comfy assets library upload` upload only the file
  named, and succeed only once Comfy Cloud's hash of the stored file equals the
  local file's. Before anything is sent they look the name up in that folder of
  the workspace's model library: every member's models, the ones a run on Comfy
  Cloud loads, and no public ones.
  The same bytes under that name are reported as `already_present` and not sent
  again (for `comfy assets library upload`, only when they are the only model of
  that name). `comfy model upload` refuses other bytes under that name
  (`asset_upload_invalid`, `details.reason` `name_in_use`), because a second
  file would change what that name loads for every workflow in the workspace.
  `comfy assets library upload` still uploads them, as a new version of the
  name, so a script that replaces a model that way keeps working. The upload sends only bytes
  that were hashed: each 1 MiB block is checked against its hash before any of
  it is sent. A file that changed after it was hashed stops the upload before
  the changed bytes are sent, and is never completed (`asset_upload_failed`,
  `file_changed`). A stored
  hash that differs, or that Comfy Cloud does not report, ends as
  `asset_upload_unverified`. `comfy assets library upload` gains `--dry-run`,
  and its `--json` output gains `loader_path`, `sha256`, `workspace_id`,
  `uploaded`, `already_present` and `dry_run`.

### Changed

- `comfy workflow save --where cloud` prints a link that opens only the saved
  workflow (`?workflowId=<workflow id>`) when Cloud's `/api/features` has
  `private_saved_file_links_enabled` on. The workflow id is the one record
  Cloud made from the saved file. With the setting off, or when that record
  is missing, not unique, or the search for it fails, the link opens the
  folder as before. The receipt adds `url_opens` (`workflow` or `folder`) and
  `folder_link_reason`.

- Release watches poll through `stopping` and report `build_stopped` (exit 1) when a release stops. Log following reads the final lines after `stopped` and exits successfully.

- `comfy deploy status` explains beside its sampled counts that they may lag after workers scale down. The deploy-failure guidance also clarifies that sampled counts cannot establish whether a worker or job is running now.

- Both `comfy assets library upload` and `comfy model upload` request resumable
  model uploads up to 25 GB. Dropped connections retry from storage's held
  bytes. Running the command again continues a saved upload for the same file,
  account, workspace and folder while its session remains valid. Sessions expire
  no later than seven days after creation; the server can expire them earlier.
  A paused upload reports whether its session was saved for a later run. Older
  servers keep the single-PUT upload. A server with resumable uploads turned off
  refuses the resumable start (403 `FEATURE_DISABLED`); the upload then starts
  once more as a single PUT, as the editor does, and a refusal of that start
  (such as `FILE_TOO_LARGE` over 2 GiB) is shown as before.
  File approval, block checks and the final stored-hash
  check still apply. The final storage check no longer stops after fifteen
  minutes. The retired `asset_upload_timeout` error code stays discoverable
  for compatibility with older versions. The task id is reported before the
  storage wait. Refused resumable sessions are discarded and restarted once;
  certificate verification and invalid CA-bundle failures stop immediately
  without transport exception text.
  HTTP timeouts and transient TLS interruptions query the held bytes and retry.
  A closed progress pipe or stream does not stop task polling or the final
  stored-hash check, including when Rich converts the pipe failure to an exit.
  Legacy single-PUT storage addresses
  retain HTTP compatibility. Certificate verification and invalid CA-bundle
  errors on that path also stop immediately with fixed TLS guidance.
  Both paths recognize certificate failures wrapped by an HTTPS proxy while
  retaining retries for temporary proxy failures.

- `comfy assets library upload` and `comfy model upload` tell Comfy Cloud
  which client sent an upload and whether its transfer resumed from bytes
  storage already held. When a transfer stops for good (it gives up, pauses or
  is canceled), the command sends Comfy Cloud one report with a fixed reason,
  the size and the folder, if the server asks for such reports. Any stopped
  upload (one that gives up, pauses, restarts as a fresh upload or gets Ctrl+C)
  can take up to 3 seconds longer to exit while that report goes out to a slow
  Comfy Cloud. A second Ctrl+C ends that wait within a tenth of a second.
  `DO_NOT_TRACK` or `COMFY_NO_TELEMETRY` turns all of it off.

- `comfy build push` shares the upload progress reporter. A broken pipe or
  closed progress stream now mutes its progress instead of ending the push.

- Commands that load a node catalog but read only a few classes (`workflow
  print`, `workflow validate`, `workflow slots`, `nodes show`) no longer parse
  every class in it: a class is parsed when first looked up, and the type
  indexes that discovery commands (`nodes upstream`, `downstream`, `path`,
  `types`, `ls`) read are built on first use. Output is unchanged.

### Fixed

- Search matches names however their separators are written. `comfy models search --text` on Cloud now finds `minimax_h3_ref2va_….safetensors` for `MiniMax H3` and `wan2.2_t2v_….safetensors` for `wan 2.2`: every word must appear, with `- _ . space` ignored, the rule local search already used. Before, Cloud sent the whole query as one substring and a multi-word name found nothing. `comfy templates ls` (and `templates get --where`) match `--model`, `--name` and `--provider` the same way, so `--model "Wan 2.2"` finds the gallery's `Wan2.2`, and `comfy nodes search` finds `LTX 2.5` nodes for `LTX-2.5`. On Cloud a word the filename splits (`sdxl` for `sd_xl_base_1.0.safetensors`) is found too: when the server's narrowed answer has no match, search scans without the server filter. A scan stops after 10,000 assets, and `total_is_lower_bound` is then true.

- `comfy build push --dry-run` now runs the push's registry-pin check, so a pin the builder cannot place fails the dry run with the push's own `build_registry_pin_missing` error instead of passing it. A version the registry has Flagged was the common case: the dry run passed, and the push was refused only after the plan had been disclosed. The check asks the builder's snapshot importer to place each public pack, a read that writes nothing, and the dry run still uploads and saves nothing. The `--json` payload of a push and a dry run carries `public_pins_checked`, the number of public pins the builder placed (0 when the spec has none and the builder was not asked), so a script can tell a checked pin set from a spec with nothing to check. A spec that pins a public pack now needs sign-in for its dry run (`build_not_signed_in` otherwise); a spec whose packs are all local still sends no request. Push and dry run also refuse when the registry did not answer for a pack (the importer's `unverifiedPins`), instead of treating the unchecked pin as resolved; refuse with `build_spec_invalid`, before sending anything, a `repository` that is not a public GitHub address (`https://github.com/<org>/<repo>`, `git@github.com:<org>/<repo>.git` or `ssh://git@github.com/<org>/<repo>`), so one that carries a user name or token, does not parse, or names another host never leaves the machine; and report a builder response that times out or drops mid-body as `build_builder_error` instead of an internal error.

- Parallel build and deploy requests rejected on an old access token now adopt a peer's refreshed token under the shared refresh lock instead of rotating it again. Each rejected request retries at most once. If session recovery still fails while a refreshable sign-in remains stored, the watch reports that the remote work may continue instead of telling you to sign in again. `comfy build release create --watch`, `comfy deploy up`, `promote`, `rollback` and `comfy deploy status --watch` now end with the new code `watch_auth_lost` and exit code 75, as `deploy_watch_lost` does. Its hint names the command that reads the release or deployment again. A 401 before anything was accepted, on a workspace API key, or when no refreshable sign-in remains still reports `build_not_signed_in` or `deploy_not_signed_in`.

- `comfy update` no longer dies with a `FileNotFoundError` traceback when the
  configured workspace directory does not exist (never installed, or deleted).
  It now fails with a `not_in_workspace` error that points at `comfy install`,
  including when `--recent` cannot resolve a workspace, keeping the resolver's
  exit status.

- `comfy update cli` works for a `uv tool install` of comfy-cli. Those envs ship
  without pip, so the old `python -m pip install -U` always failed; it now runs
  `uv tool upgrade comfy-cli`, and any installer failure is reported as an
  `update_cli_failed` error rather than a traceback. The upgrade targets the
  running installation's tool directory even when `UV_TOOL_DIR` is absent or
  selects a different directory in the current shell; when `uv` is not on PATH,
  the hint names that directory too. The installer still runs without a time
  limit, since stopping it partway can leave comfy-cli half-replaced. An exact uv version pin
  is preserved and reported with manual reinstall guidance. Installer diagnostics
  stay on stderr in JSON/NDJSON modes, which end with one success or error envelope.

- Desktop discovery reads both modern and legacy registries and keeps each registry's shared model roots with its own installs. The selected Desktop install is a registry-derived candidate (the only usable install, or the most recently launched); it is not matched to a running server.

- `comfy which` and `comfy env` report Desktop's split code, data and model roots without changing launch/install selection. On Linux, shared model roots are read from `settings.json` under `XDG_CONFIG_HOME`, where Desktop keeps it. A nonexistent selected workspace still exits 0 but reports `exists: false` and a `workspace_not_found` warning; discovery reports malformed or unreadable Desktop configuration, and Desktop paths that cannot be checked (permission denied, a symlink loop, no home directory), as `desktop_config_unreadable` warnings and marks inferred data roots as unverified. Both codes appear only in `data.warnings[]`; they are not error codes and `comfy discover` does not list them under `data.error_codes`.

- `comfy node deps` reports malformed installed package versions as `unknown`
  consistently across supported `packaging` versions. One metadata probe
  preserves raw installed versions with or without pip. Every `===` clause
  compares raw strings case-insensitively, including in mixed constraints;
  ordinary clauses still require valid versions and use semantic comparison.

- UI→API conversion expands a `COMFY_DYNAMICCOMBO_V3` selector's sub-inputs in
  the order the workflow was SAVED with, when the saved graph records one,
  instead of the option's current order. An option that has since gained a
  sub-input shifted every later slot by one, and once the alignment was off the
  `control_after_generate` marker was consumed as a real value too — a
  Seedance 2.0 graph converted with `model.auto_upscale` holding the seed and
  `seed` holding `"randomize"`. `validate` catches the seed type but not the
  boolean, so fixing only the seed still submitted the wrong graph. A sub-input
  the save never carried now takes no slot, and a save that names one the
  option no longer declares falls back to the current expansion untouched.

- UI→API conversion no longer synthesizes an input for an optional widget the
  saved node never carried. `graphToPrompt()` serializes the widgets a node
  actually has, so padding one from its schema default attached inputs the
  frontend does not send: `CreateVideo` saved with a single `fps` widget came
  out carrying `bit_depth`, `color_space` and `codec`, and
  `ModelSamplingAuraFlow`, `CFGNorm` and `SimpleMath+` behaved the same way.
  The evidence is the node's own `inputs[]` widget-marker list rather than the
  length of `widgets_values`, so a truncated save whose later widgets ran past
  the end still gets their defaults. Required inputs, socketless widgets, and
  optional non-widget sockets are never dropped, and neither is anything on a
  node whose markers omit a widget the save itself filled — the shape a legacy
  frontend wrote when it marked only the widgets converted to a socket. A dict
  widget declared as one input but marked per leaf (`regions.face_oval`) counts
  as marked, so its default survives too.

## [1.25.0] - 2026-11-03

[Full notes](https://github.com/Comfy-Org/comfy-cli/releases/tag/v1.25.0) · 17 commits since v1.24.0.

### Added

- `comfy assets library upload <file> --type <folder>` puts a `.safetensors`
  model file of up to 2 GB into your Comfy Cloud workspace's model library,
  e.g. `comfy assets library upload my_style.safetensors --type loras`. The
  file name, size, that the file can be read, and `--type` are checked before
  anything is sent (`--type` against the folders the workspace takes); a file
  that cannot be read mid-transfer ends as `asset_upload_failed` with
  `details.reason` `file_unreadable`, and a TLS setting that stops the transfer
  (e.g. `REQUESTS_CA_BUNDLE` naming a missing file) with `details.reason`
  `tls_setup` and its message; neither is retried. The bytes stream straight to
  storage with the same progress line and events as `comfy build push`, and
  the command waits for Comfy Cloud to store the file, then prints the asset
  id, name, folder and hash (`--json`: the `assets_library` schema). A
  refusal from Comfy Cloud, such as uploads being off for the workspace or the
  model storage cap being reached, is shown with the server's message as
  `asset_upload_refused`; new codes `asset_upload_invalid`,
  `asset_upload_failed` and `asset_upload_timeout` cover the other ways it
  can end.

- `comfy knowledge resolve` suggests canonical model ids for an incomplete
  family/version name such as `Qwen 2.1`. The command still fails with
  `knowledge_unknown_model` and exit 1, but `error.details.candidate_ids` lists
  up to five sorted, distinct ids whose id or alias has the same family word
  and the same numeric components in order, and the hint names them and asks
  which model is intended before retrying `comfy knowledge resolve <exact-id>`.
  A single candidate is still only a suggestion: nothing is auto-resolved,
  downloaded or run. Substituted family words, different versions and names
  with non-ASCII letters or digits get no candidates. Exact id and alias
  resolution, `close_matches` and the hint for a name with no candidates are
  unchanged.

### Changed

- A `connect` into a widget input of an agent-built node is now type-checked.
  `comfy workflow add-node` gives every widget input a socket entry (see Fixed
  below), so a link into one is an ordinary connect to an existing slot rather
  than a `grow` that minted a new slot and took the source's type unchecked. A
  mismatched scalar — `INT` into a `FLOAT` widget such as `force_rate`, or
  `IMAGE` into a `COMBO` — now fails the existing type check instead of being
  accepted silently. A `COMBO` widget socket still accepts `COMBO`, `STRING`,
  `INT` and `FLOAT`, because that is how a computed file name or a numeric
  option reaches a combo; every other source type is refused.

### Fixed

- `comfy assets library ls` reports a 401 or 403 as `cloud_unauthorized` even
  when the server drops the connection partway through its error body, instead
  of crashing with `IncompleteRead`.

- A typed `comfy model download` with no `--relative-path` now saves into the
  folder the running local ComfyUI scans for that model type, and says where.
  On Comfy Desktop that is the shared library, not the install's `models/`.
  "The running ComfyUI" is whichever local server the CLI is already pointed at
  (`COMFY_LOCAL_URL`, a `comfy launch --background` server, else
  `127.0.0.1:8188`), and the folder is used only when it already exists on this
  machine — so a server in Docker, WSL, or behind `ssh -L` reporting paths from
  its own filesystem changes nothing. An explicit `--workspace` always wins. In
  every other case the workspace path is kept, as before. `comfy model list` and
  `comfy model remove` still read `<workspace>/models`, so a model saved into a
  shared library is not listed by them.

- `comfy validate` no longer lets a dotted key left over from another
  dynamic-combo selection close a false dependency cycle or pull a pruned node
  back into the run. Checks stay on when the selection can't be resolved.

- `_schema_widget_pairs` takes `node_type` and `node` keyword-only, so a caller
  that passes a node where `node_type` is expected now raises rather than
  converting the wrong thing. `node_type` was added as the third positional
  parameter ahead of `node`, which meant a three-argument call bound its node to
  `node_type` and left `node` as `None`. With no node there are no
  `inputs[].widget` markers to read, so a saved layout was ignored and the walk
  fell back to the current catalog order — the shape that emits a dynamic
  combo's trailing sub-input value into the following widget. No shipped call
  site was affected (the one internal caller passes both), but the mis-bind was
  silent: the call still returned pairs, so a test could keep passing while no
  longer exercising the behaviour it named. `_filter_control_values` takes the
  same two values adjacently and is now keyword-only for the same reason, before
  anything is inserted into it.

- `comfy workflow add-node` writes a socket entry for every widget input of the
  new node — `INT`, `FLOAT`, `STRING`, `BOOLEAN` and `COMBO` — in the same
  `{"name", "type", "widget": {"name"}, "link": null}` shape the frontend
  serializes, placed after the link inputs so existing link indices do not move.
  Before this, an agent-built node carried no `inputs[]` entry for its widgets,
  so a link a human drew into a widget socket on the canvas named a slot the
  shared document did not have and was dropped. Sockets are written all or none
  per node: a node with a widget that cannot have an entry of its own — a
  dynamic combo, a union type such as `FLOAT,INT`, a socketless widget — keeps
  the previous convert-on-connect behaviour unchanged. Nodes already present in
  existing documents are not migrated.

- The save-to-API converter no longer drops a `COMBO` value that happens to read
  like a control marker. When a node's widget sockets account for every saved
  widget value there is no room for a trailing `control_after_generate` marker,
  so the positional marker filter is skipped and a value of `"fixed"` stays a
  value. Saves with a real marker have one more value than sockets and still go
  through the filter.

## [1.24.0] - 2026-10-29

[Full notes](https://github.com/Comfy-Org/comfy-cli/releases/tag/v1.24.0) · 25 commits since v1.23.0.

### Added

- `comfy run --output-node-ids 9,12` (repeatable) runs only the named output
  nodes and the nodes they depend on, locally and with `--where cloud` (sent to
  `/prompt` as `partial_execution_targets`). Ids that are not in the workflow,
  or (when the node catalog is available) are not output nodes, fail with
  `invalid_output_node_ids` before submit, `--print-prompt` included. Preflight
  validation and the local partner-credential check cover only the nodes that
  run, except that a missing or unknown `class_type` anywhere in the workflow
  fails preflight, as ComfyUI rejects it before applying the targets. The `--allow-spend` gate still covers the whole submitted workflow,
  because a server that ignores the targets runs every branch.
  The cloud `partial_execution` warning counts only the targeted nodes, and
  `partial_execution_targets_ignored` warns when the server ran untargeted
  nodes anyway. Without the flag the request is unchanged.

- `comfy deploy up --no-editor` makes or keeps a deployment without the CPU
  server comfy-deploy runs beside it for the editor, for one only called
  through the API; `--editor` turns it back on, and with neither nothing is
  sent. A value comfy-deploy does not confirm, a failed read to confirm it
  included, exits 1 with `deploy_editor_unchanged`, the rest of the result
  kept. `comfy deploy ls`
  shows each deployment's `editor` where comfy-deploy answers it, blank where
  it does not.

- `comfy workflow delete-node` and `delete-nodes` accept the interior paths
  `workflow print` shows (`delete-node 70/2012`). They delete the node from its
  subgraph definition with its interior links, and emit a `delete_node` op
  carrying the instance `path`. A definition shared by several instances, or a
  node that backs a promoted widget, is refused without writing. Replaying the
  op needs a doc host on comfy-multi-player 0.3.12 or later: older appliers
  ignore `path` and delete the top-level node with the same id.

- `comfy run --client-id <id>` submits as an already-connected WebSocket client
  instead of a freshly minted one, so ComfyUI addresses the run's execution
  events — node highlights, progress, outputs — to that client. This is what
  lets a tool run a workflow on a user's behalf and still have the user's open
  canvas light up. Local only, and refused with `client_id_rejected` alongside
  `--wait` or an effective `cloud` target (the flag, `COMFY_WHERE`, a project
  `comfy.yaml` default, a saved default, or auto-detection from configured
  cloud credentials): ComfyUI evicts whatever socket already holds an
  incoming clientId, so this invocation must not attach as the borrowed one.
  Such a run is marked both in its job state file and in the submitted
  `extra_data`, so `comfy jobs watch` declines to re-attach to it — from any
  machine, including one that cannot see the submitter's state file — and
  polls status instead. An override is honoured only once one of those two
  sources has positively vouched for the run: with no readable state file and
  no readable server record for the prompt, `--client-id` is refused with
  `reason: "indeterminate"` rather than risking the eviction, and the watch
  polls. The refusal is keyed on the id too, so naming an id another queued run
  borrowed is refused even when the prompt being watched is ordinary — and
  refused as `indeterminate` when the `/queue` read that would show those ids
  did not come back whole, rather than read as nobody borrowing. A blank
  `--client-id` is refused (`reason: "empty"`) as it is on `comfy run`. The
  watch envelope carries `poll_reason` (`borrowed`, `indeterminate` or null) so
  a `--json` consumer can tell why no socket was opened.

### Fixed

- `Create Bounding Boxes` box edits, `Build JSON Prompt (Ideogram)` colour
  palettes and old-style `COLOR` inputs (LayerStyle's `LayerMask: MaskByColor`,
  `LayerUtility: ColorPicker`, `LayerUtility: ExtendCanvas`) keep their widget
  slot. A `BOUNDING_BOXES`, `COLORS` or `COLOR` input that keeps its socket was
  read as a link, so it was missing from the widget order and the widget
  catalog. The Agent's doc host then refused every edit of the box editor
  (`unknown_widget`); a saved `[width, height, editor_state, last_incoming]`
  converted with the boxes in `last_incoming`; and a saved MaskByColor put its
  colour into `color_in_HEX` and shifted every later value. On Comfy Cloud's
  node catalog this changes exactly those five classes. `forceInput` still makes
  any of these types a plain link. A connect to one of these inputs is still
  checked against its declared socket type, and a fresh node starts an
  undeclared `BOUNDING_BOXES` or `COLORS` value at `[]`, as the frontend does.

- UI→API conversion expands a `COMFY_DYNAMICCOMBO_V3` selector's sub-inputs in
  the order the workflow was SAVED with, when the saved graph records one,
  instead of the option's current order. An option that has since gained a
  sub-input shifted every later slot by one, and once the alignment was off the
  `control_after_generate` marker was consumed as a real value too — a
  Seedance 2.0 graph converted with `model.auto_upscale` holding the seed and
  `seed` holding `"randomize"`. `validate` catches the seed type but not the
  boolean, so fixing only the seed still submitted the wrong graph. A sub-input
  the save never carried now takes no slot, and a save that names one the
  option no longer declares falls back to the current expansion untouched.

- Editing a `Load3DAdvanced` node saved with the old LOAD_3D button values
  (`upload3dmodel`, `uploadExtraResources`, `clear`) now drops them, so the
  written `widgets_values` is the frontend's four-widget shape
  (`model_file`, `viewport_state`, `width`, `height`). Before, the canvas
  restored those values by position into viewport state, width and height.

- `comfy jobs watch` no longer dies with a traceback when the ComfyUI server
  accepts a connection and hangs up before answering (a restarting server, a
  reset connection). That surfaced as a raw `http.client.RemoteDisconnected`,
  which `urllib` does not wrap, past the `RuntimeError` net every caller in
  `jobs` catches.

- A failed `comfy jobs watch` carries the node's failure under
  `error.details.execution_error` on both of its exits — instead of
  `error.details.details.error` on the live path, and instead of
  `error.details.error` on the one that short-circuits because the prompt had
  already finished. Neither old key is published any more. The second exit was
  also skipping the trimming and redaction that key drives, so it emitted the
  full traceback and a `current_inputs` that can hold an api_key.

## [1.23.0] - 2026-10-20

[Full notes](https://github.com/Comfy-Org/comfy-cli/releases/tag/v1.23.0) · 59 commits since v1.22.0.

### Added

- DynamicGroup workflow conversion, row editing and validation, including row
  templates in node discovery and the widget catalog. Refuse incompatible saved
  widget layouts and ambiguous names instead of editing a different widget.

- `comfy deploy cancel [PATH] [--deployment <name|id>]` ends the update a
  deployment waits on and keeps it serving the release it served; `--json`
  names the update it ended in `cancelledUpdate`, and nothing waiting exits 0
  with `changed: false`. A watching `up`, `promote` or `rollback` whose update
  a newer one replaced exits 1 with `deploy_update_replaced`, naming the newer
  release, rather than reading as failed.

- `comfy deploy up --create --name staging` names the deployment it creates,
  and `comfy deploy rename [PATH] <name>` renames one, keeping its id and URL.
  A name outside comfy-deploy's rule is refused before any call
  (`deploy_invalid_name`), and one another deployment holds is named
  (`deploy_name_taken`). `up`, `rollback` and `rename` refusing two or more
  deployments list each one's name, release and status in
  `details.candidates`, and `up --json` carries the deployment's `name`.

- Every command that takes `--deployment`, and both arguments of `comfy deploy
  promote`, take a deployment's name as well as its id: `--deployment staging`
  in a Build's folder, or `--deployment flux-pipeline/staging`, the Build given
  by its name or id, which needs no folder except for `status`, and `up`
  without `--release`. A name no live deployment holds is refused with the
  names held (`deploy_name_not_found`).

- `comfy deploy ls` leads each row with the deployment's name, and `comfy
  deploy status` reports `Deployment production (dep-…): ready`. `ls` prints
  `-` for a deployment with no name and `status` its id alone, and `--json`
  carries `name`, null where there is none.

- `comfy deploy rollback [--to vN]` moves a deployment back to an earlier
  release, keeping its id and URL, and follows the move as `up` does; `comfy
  deploy history` lists the releases a deployment ran, newest first, with what
  moved it and who. Both need deployment updates on.

- `comfy deploy run` prints the version of the release that ran the job,
  `Deployment job job-1 (release v7) is succeeded`, and `--json` carries it as
  `job.releaseVersion`, once the platform gateway names it. Against a gateway
  that does not, the output is as before.

- `comfy deploy promote --json` and `comfy deploy rollback --json` say
  `waiting: true` while the move waits for its release's copy, so a
  `--no-watch` caller can tell a waiting move from one that landed.

- `comfy deploy promote SOURCE TARGET` moves TARGET onto the release SOURCE
  serves, keeping TARGET's id and URL, and follows the move as `up` does. It
  needs deployment updates on (`deploy_updates_unavailable` otherwise).

- `comfy deploy up` moves the Build's existing deployment onto the new release
  in a workspace with deployment updates on, keeping its id and URL, and follows
  the move until it lands (`deploy_update_failed` when it does not). It refuses
  to pick between two or more deployments (`deploy_ambiguous_deployment`), and
  `--create` adds a separate deployment instead. Outside that rollout `up`
  behaves as before.

- `comfy deploy status` shows the update a deployment waits on (`update`: the
  release, its copy's status, since, and kind) and, where the workspace has
  deployment updates, says `comfy deploy up` moves the deployment keeping its
  URL. `comfy deploy events --release v5` keeps one release's events, and
  `comfy deploy ls` gives each row of a Build its `releaseVersion`.

- `--select` takes gjson row queries: `items.#(<cond>)#` keeps the elements
  that match and `items.#(<cond>)` is the first one, with `==` `!=` `<` `<=`
  `>` `>=` `%` (glob) `!%` against a quoted string, number, `true`, `false` or
  `null` (e.g. `slots.#(node_type=="CLIPTextEncode")#.address`,
  `inputs.#(name=="lora_name").choices.#(%"*detail*")#`). The corpus in
  `tests/data/selector_conformance.json` pins the grammar for other
  implementations.

- `comfy workflow connect` wires two nodes inside the same subgraph
  (`connect 70/2005.0 70/2011.text`) and emits a `connect` op carrying the
  instance `path`. A link that crosses the subgraph boundary is still refused,
  and so is a link inside a definition shared by several instances.

- `comfy workflow disconnect <file> <node>.<input>` removes an input link and
  emits a replayable `disconnect` op. Concrete, promoted, widget-converted,
  autogrow, and eligible interior-subgraph inputs retain stable last-write-wins
  identity across replay order; boundary-crossing and shared-definition links
  remain refused.

- `comfy workflow validate` reports broken link rows of a canvas workflow as
  `link_slot_out_of_range` / `link_source_missing` errors, each with the
  `connect` that repairs it. The UI→API lowering used to drop such a row and
  validate said the graph was valid.

- `comfy workflow validate --full-options` and `comfy nodes show --all-choices`
  (also on `nodes search --expand-top`) list a long option list in full.

### Changed

- A structured-edit batch is bounded at 1,024 ops, the limit the shared
  `comfy-multi-player` applier already enforces, and each op in it is bounded by
  the per-op payload limits that applier applies. `comfy workflow apply` refuses
  a longer batch and writes nothing — counting the ops the specs actually mint,
  since one `set_dynamic_group_rows` spec expands into a write per row field.
  `templates fetch --emit-ops` and `generate --emit-workflow --emit-ops` report
  `ops_skipped` beside the workflow file they still write, rather than emitting
  a batch that would be rejected whole on arrival.

  Where the bound can be reached: the measurement behind it covered the
  workflows being written — over the whole template gallery the longest batch
  that path produces is 50 ops — and a replacement also emits a `delete_node`
  per node already in the file being replaced, which is not bounded by anything
  this measurement saw. So a fetch or an emit into a path that already holds a
  workflow of about a thousand nodes can exceed the bound while the incoming
  template is small. That case now skips the batch and keeps the file, where an
  emit previously failed and wrote nothing.

- An integer past 2^53 in an op payload is digested as the double it becomes,
  the way ECMAScript spells it, rather than as its exact Python digits. JSON
  carries no integer type, so a relay through the shared applier rounds such a
  value — a seed at `0xffffffffffffffff` comes back as `18446744073709552000` —
  and digesting the exact digits made an identical op echoed back look like a
  changed payload reusing its `op_id`. Integers inside that range, which is
  every id, stamp and ordinary widget value, are unaffected.

- Once every model byte is in, the progress line of `comfy deploy up`,
  `comfy deploy status` (with or without `--watch`) and a watching
  `comfy deploy promote` or `rollback` adds "finishing: putting the models in
  place" while the deploy service sends `placingModels: true`, on every
  provider, so a line at "7.0 GB of 7.0 GB" no longer reads as
  stuck until the endpoint step starts. `placingModels` is documented in the
  `progress` object of the `deploy status`, `deploy up` and `deploy_progress`
  schemas. An older service's line is unchanged.

- **Breaking:** a watching `comfy deploy up`, `promote` or `rollback` that
  another change overtook, onto a third release, now exits 1 with `deploy_update_replaced`
  and `details.replacing_release_id`, where it exited `deploy_update_failed`
  with `details.serving_release_id`.

- Inside the rollout of deployment updates, `comfy deploy up` refuses a Build
  with two or more running deployments until `--deployment` names one, and
  refuses `--min`/`--max` with `--no-watch` on a move, since bounds apply only
  once the move lands.

- **Breaking:** `comfy build push` in a workspace at its build limit now fails
  with its own `build_limit` code instead of `build_builder_error`, carrying the
  builder's message and a hint to delete a build or ask a teammate to. The limit
  counts every member's builds, which `comfy build ls` does not list outside the
  enterprise plan, and its help now says so.

- An `unknown_enum_value` finding (validate, set-widget, edit batches) names the
  closest options in `suggestions` (at most 5) with `option_count`, and carries
  `valid_options` only when the list has 12 options or fewer. It used to carry
  the whole folder listing twice, which made findings on large model folders
  very large.

- `comfy nodes show` and `nodes search --expand-top` cut a combo input's
  `choices` longer than 20 to the first 20, with `choices_total`,
  `choices_truncated` and a `choices_note` naming the `--select` that filters
  the full list. `--select` still projects the full schema.

- `comfy workflow print` renders a graph with broken links instead of refusing
  it: the input prints `None`, the line is marked `BROKEN`, and a warning names
  the `connect` that repairs it. A stale row whose value already reaches the
  node through another link is reported as a leftover. Recoverable stale
  target slots and duplicate link rows now follow the same live-holder and
  last-row-wins rules as workflow conversion, with warnings instead of losing
  the graph; malformed and ambiguous promotion boundaries remain bounded and
  fail closed.

### Fixed

- `comfy workflow validate` (and `comfy run`'s pre-submit check) accepts a
  literal the server converts before checking it: an integer string on an INT
  input (`"1536"`), a numeric string on a FLOAT input, a number on a STRING
  input. ComfyUI runs these (it calls `int()`/`float()`/`str()` before
  checking), but validate refused them as `shape_mismatch`. Each is now a
  `coercible_type` warning carrying `value`, the converted `coerced_value`, and
  a `set-widget` hint for non-link inputs when no catalog error or fatal finding
  refuses the converted value; range checks judge the
  converted value, so `"4096"` above a max of 2048 is still `above_max`. Nothing
  else is relaxed: a BOOLEAN string (`bool("false")` is true), `"1536.0"` or
  `1536.9` on an INT, a bool, and a non-finite string such as `"nan"` keep their
  existing verdict.

- `comfy run` no longer reports a failure to write its own job-state file as a
  lost connection to the ComfyUI server. The state file is a convenience
  record, written after the server has already accepted the prompt, so a
  config directory the CLI cannot write — an unreachable or read-only home, a
  sandboxed process, a full disk — used to surface as `ws_disconnected` with a
  "check the server is still running; re-run the command" hint. Re-running on
  that advice submits the same workflow a second time, and an automated caller
  obeying the hint could queue several GPU jobs for one request. A submit the
  server accepted now reports `queued` as usual, with `state_file: null` to say
  no record was kept; follow the job by its `prompt_id` instead, and run with
  `LOG_LEVEL=DEBUG` to see what the write failed on. Real transport failures
  are reported exactly as before.

- `comfy deploy run --wait` no longer loses a finished job's outputs to a 401
  when the sign-in token it started with expires mid-run. The token lasts
  fifteen minutes, and the run sent the one it started with for every request
  to the deployment, so whichever run was in flight at each expiry failed
  (more often with several runs in parallel). Each request now reads the
  sign-in afresh, refreshing it near expiry, and a refused job read refreshes
  once and reads again. A workspace API key, or a token injected through
  `COMFY_CLOUD_AUTH_TOKEN`, is sent unchanged. `comfy download` running on the
  stored sign-in likewise re-reads it before each output of a many-file download.

- `comfy build release show .` (and `release logs .`, `release manifest .`)
  reads `.` as the build path, the way `release create .` does, and shows that
  Build's newest release. It used to send `.` to the builder as a release id
  and fail with an opaque `builder call failed (302)`. RELEASE is read as a
  path only when it looks like one: `.` or `..`, a name with a `/`, a
  `.yaml`/`.json` spec file, or a folder holding `comfy-build.yaml`; any other
  name stays a release id even when a file of that name sits in the current
  folder. A path-shaped RELEASE with no spec behind it fails as
  `build_spec_not_found`, and a blank, dot-only or path-shaped release id given
  before a PATH as `build_missing_input`, both before any request. A release id
  the file system cannot look up (longer than a file name, naming a folder you
  cannot read, or `~name` for no such user) still reaches the builder as the id.

- The knowledge capability matcher preserves repeated words in keys, so
  `video-edit`'s alias "Video to Video" no longer collapses to the single word
  "video" and full-matches every query that mentions a video. Repeated query
  nouns do not satisfy that alias unless its wording is literally present. The
  capability a phrase names still resolves ("video edit", "video to video",
  "extend this video"); a phrase that names nothing now resolves to nothing and
  gets the `no curated knowledge for …` nudge, as `_resolve_tokens` already
  documented for "4K video generation".

- `templates fetch` checks the template's model files when an offline catalog
  is set (`--input` or `COMFY_OBJECT_INFO_FILE`). A file the server lacks is
  replaced by the one installed file that is the same model in another
  precision (`*_int8_convrot` → `*_fp16`) and reported under
  `data.model_substitutions`; a file with no such variant is left as is and
  reported under `data.unavailable_models` with its closest options.

- `validate` names that same-model variant on an `unknown_enum_value` model
  finding. A `CustomCombo` choice (options the frontend defines) is no longer
  `no_options_available`, and a BOOLEAN saved as the string `"True"` (which
  the server reads as true) is no longer a shape error.

- `connect`, `delete-node` and `set-node-field` accept a template node id
  (`24`) on a canvas whose ids were remapped by `insert_workflow`
  (`insert:…:root:node:24`), as `set-widget` already did.

- `comfy workflow slots` and `validate` speak the template node id on a canvas
  `get_template` built (`insert:…:root:node:94`), as the edit commands do.
  Such a node's own slot rows (not its subgraph interior's) carry
  `template_node_id: "94"`, so `--select 'slots.#(template_node_id=="94")#'`
  finds it (no bare-id query could, since every row id is the remapped one).
  `slots --node 94` lists one node's slots, its subgraph interior included.
  Read-side resolution gives a literal node `94` precedence; without one, two
  inserts of the same template are refused with both ids. A validate issue on
  such a node carries `template_node_id` only while that id is unambiguous.
  A declared input of a subgraph nested inside another subgraph is now listed
  at its full path (`10/5.prompt_text`, `instance_id: "10/5"`). It used to be
  listed at the bare interior id (`5.prompt_text`), which named a different
  top-level node or no node.

- `connect` reaches a dynamic combo's link sub-input (`speech.audio` once
  `speech` is `audio`); with another option selected it names the value to set.

- A number or JSON value written to a STRING widget is written as its text,
  with a `normalized_value` warning. A value written to a link-only input
  (`forceInput`) says to connect a source and names a primitive node for it.

- A cloud request the account's plan does not allow (free generations used up,
  subscription required, a partner node or model that needs a paid plan) is now
  `cloud_payment_required`, carrying the server's message in `message` and its
  refusal type in `details.reason`. An HTTP 402 was `cloud_http_error`, whose
  hint said to check the workflow; the same refusal sent as a typed HTTP 429
  (how the cloud sends it today) was `cloud_rate_limited`, whose "wait, then
  retry" hint could never succeed. A full queue (`QUEUE_LIMIT`) and a
  temporarily unavailable free tier stay `cloud_rate_limited`.

- `comfy skills install --skill <path>` and `comfy skills validate` refuse a
  skill whose frontmatter `name:` is one the CLI ships (`skill_invalid`),
  whether the path is a `SKILL.md` file or a folder carrying that name. Such a
  path used to overwrite the shipped skill, `comfy` included, in Claude Code,
  Cursor and `AGENTS.md`; a capitalised `Comfy` did the same on macOS and
  Windows. An unedited copy of this release's shipped text still installs by
  path, and `comfy skills uninstall --skill <path>` is unchanged. Where a path
  install already replaced a shipped skill, a plain `comfy skills install`
  writes the shipped Claude Code and Cursor files back; a `Comfy` block such
  an install added to `AGENTS.md` stays until removed by hand.
- A workspace that is the official Windows portable build now runs with the
  portable's own `python_embeded\python.exe` rather than the system Python
  comfy-cli itself is installed in. Interpreter resolution probes
  `python_embeded` inside the workspace and beside it — where the portable
  archive puts it, next to `ComfyUI` — so `comfy launch` and `comfy node` stop
  failing on imports the system Python lacks, and `comfy install` no longer
  creates a venv beside the portable tree. When `python_embeded` is absent the
  previous resolution order is unchanged.

- `workflow print`, `slots`, `validate` and the edit commands no longer hang on
  a subgraph whose definition is named after the node class it wraps (gallery
  templates `video_wanmove_480p`, `video_wanmove_480p_hallucination` and
  `templates_rob_wan_ati_motion_control` wrap `WanMoveTrackToVideo` in a
  subgraph of that name). The definition-name fallback resolved the interior
  node to its own definition, and the nested-promotion walk recursed into it,
  fanning out to its depth cap; it now treats that node as the class it is, and
  the walk stops at any definition already on its stack.

- `validate` and `set-widget` accept a number for a float COMBO option it
  equals: `1` for `scale_factor`'s `1.0`. A frontend-saved workflow writes
  `1.0` as `1`, and the server compares numerically, so this was refused as
  `unknown_enum_value` although it runs.

- `set-widget` (and `apply` set_widget ops) write an aspect-ratio option whose
  `W:H` ratio the value names when exactly one option has it: `'16:9 (Landscape)'`
  or `'16:9'` becomes `'16:9 (Widescreen)'`, with a `normalized_value` warning.
  The ratio is the value and the parenthetical a label; any other value keeps
  the `unknown_enum_value` refusal and its `best_match` hint.

## [1.22.0] - 2026-09-30

[Full notes](https://github.com/Comfy-Org/comfy-cli/releases/tag/v1.22.0) · 15 commits since v1.21.0. Breaking changes are marked **Breaking** under Changed.

### Added

- `comfy build` and `comfy deploy` run with only a workspace API key, so a CI
  job needs no sign-in: set `COMFY_CLOUD_API_KEY` and each command sends the key
  in `X-API-Key`, and `comfy deploy run` sends it to the deployment and, unless
  `COMFY_API_KEY` names a partner key, to its partner nodes. A key saved with
  `comfy cloud set-key` is used only when nobody is signed in.
- `comfy workflow set-node-field FILE NODE_ID FIELD VALUE` (or `--clear`) writes
  or clears one durable node field — `title`, `mode`, `flags.collapsed` or
  `flags.pinned` — emitting a `set_node_field` op with one LWW register per
  `(node, field)`, so it never clobbers a concurrent widget write on the same
  node the way an `add_node` upsert would. **Proposed, pending ratification**:
  `set_node_field` is a candidate addition to `docs/op-vocabulary-v1.md` (§1.8 /
  amendment v1.6), mirroring comfy-multi-player#235's merged CRDT op of the
  same name (superseding this project's earlier, title-only `set_title`
  proposal, which never shipped in a release).

### Changed

- **Breaking:** `comfy build` and `comfy deploy` send `COMFY_CLOUD_API_KEY`, when it is set, in
  place of a stored sign-in, so a signed-in shell that exports it builds and
  deploys in the key's workspace. `comfy cloud` commands still prefer the sign-in,
  and a Cloud JWT in `COMFY_BUILDER_TOKEN` still comes first for `comfy build`.
- **Breaking:** a definition the builder refuses now arrives as `build_definition_invalid`, its
  reasons one per line and in `details.invalid` when the builder lists them (else
  its message), instead of `build_builder_error`
  with the code as the message, the reasons in `details.body` and a hint to
  re-run the cut. A file the definition names that never reached the builder
  (`blob:<id>`, a model's file or a node's zip) gets a hint to delete that
  `blobId` and push again, pointing an entry that had only the `blobId` at the
  file (`source: local`, `localPath`) or another source it can take (a model's
  `sourceUri`, a node's `registryVersion` or `repository`) first. A `--target`
  the cut refuses (`targets[<n>]`, a repeated or unbuildable os/gpu pair) says the
  builder refused the release, not the definition, and points at the `--target`
  values and `comfy build refs build-targets`; a refusal of several kinds names
  each fix. Under `push --release` a refused `models[<n>]` also names its model,
  in the message and as `model` in `details.invalid`. A list too long for the
  message stops on a whole line and ends `... and N more`, pointing at `--json`
  (or `details.invalid`, which holds every one).
- **Breaking:** a 429 from Cloud to `comfy run`, `comfy jobs`, `comfy workflow` or
  `comfy assets library` now arrives as `cloud_rate_limited` instead of
  `cloud_http_error`, and the CLI no longer retries a request that is not a read,
  such as a job submit, on a 429, so it fails at once.
- **Breaking:** a deploy watch that loses the deploy API ends with
  `deploy_watch_lost` and exit code 75 instead of `deploy_server_error` and exit
  1, since the deployment may still be coming up; the hint names the command
  that re-attaches.
- `comfy deploy status` prints a deployment's workers as ready, busy and
  starting, the same words on every GPU provider, in place of RunPod's own six
  states. An idle scale-to-zero deployment no longer reads as throttled. The
  `--json` output adds `serving.capacity`; `serving.workers` stays while the
  deploy service still sends it and is deprecated.
- `comfy build validate` and `comfy build push` refuse model entries the builder's
  release would refuse: a `type` that is not a model folder, an unsafe `filename`,
  a link with no file extension and no `filename`, a malformed `sha256`. Every
  such entry is named at once, with the model it is about, under
  `build_spec_invalid` (`details.invalid` in JSON), and `push` refuses before
  uploading anything. A case variant of a folder (`Loras` for `loras`) needs the
  builder's list, so `push` and `validate --remote` read it and offline `validate`
  and a `--dry-run` push do not. When a spec with models was not checked for a
  folder's case (offline `validate`, a `--dry-run` push, a list that could not be
  read or named no folder), the command prints a line saying so, and its `--json`
  payload carries `folder_case_checked: false` (`true` when the case was checked;
  absent for a spec with no models).
- The local model rules trim a value as the builder does (Go's
  `strings.TrimSpace`, which keeps `\x1c`-`\x1f`), so a `sha256` or `filename`
  holding one is refused locally as the builder would refuse it. A refused entry
  named by its link is named without the link's query, fragment and userinfo,
  where a signed link or a Civitai `?token=` carries its credential.
- `comfy build push` checks the link a local model keeps (its file still matches
  its `sha256`, so it is not uploaded) by the same rules as any other link,
  before anything uploads. The link is checked after its file is hashed, so a bad
  kept link is reported once the spec's other problems are fixed, not with them.

### Fixed

- `comfy deploy up` and `comfy deploy status --watch` no longer end the watch on
  one 503 or dropped connection from the deploy API, as happened each time it
  rolled out a new version, for a deployment that went on to ready. The watch
  retries a 5xx or a failed connection for about a minute, saying once that it is
  retrying; a 4xx still ends it at once.
- `comfy deploy run` refuses a workflow bigger than the 10 MB a deployment
  accepts before sending the job request, with `deploy_workflow_too_large`,
  whose message names the request's size and the limit
  (`details.request_bytes`, `details.limit_bytes`). Files the workflow names
  are uploaded as assets before the size is measured, so they may already be
  uploaded; no job is created. It used to start sending, lose the connection when the
  deployment refused, and report `deploy_job_submit_unknown` ("the job may
  exist, do not resubmit") for a request that created nothing. A 413 from the
  deployment now maps to the same code instead of `deploy_bad_request`.
- `deploy_job_submit_unknown` no longer says the API has no job list. It says
  the CLI cannot look the job up, and `details.idempotency_key` carries the key
  the submission used.
- `comfy assets library ensure` accepts a hash written as a file name,
  `<hex>.<ext>`, by sending it as `blake3:<hex>`, and a mangled hash it cannot
  find names up to three stored hashes it may be a copy of.
- `comfy generate` names the model to retry with when it refuses a workflow's
  model (`emit_workflow_unsupported_model`).
- `comfy workflow add-node Note` and a widget edit on a Note point at
  `comfy workflow insert-workflow` instead of ending with no next step.
- Converting a workflow to an API prompt reserves a seed's companion slot only
  where the ComfyUI frontend adds one, so widget values line up with the
  frontend's.

## [1.21.0] - 2026-09-24

[Full notes](https://github.com/Comfy-Org/comfy-cli/releases/tag/v1.21.0) · 50 commits since v1.20.0. Breaking changes are marked **Breaking** under Changed.

### Added

- `comfy build push` says how far along an upload is. It prints the plan before
  the first byte ("3 files, 53.0 GB to upload, 2 already held"), then bytes sent,
  rate and time left while each file moves. Under `--json-stream` the same numbers
  are `upload_plan` / `upload_progress` / `upload_complete` events on stdout; under
  `--json` they go to stderr so stdout stays the single envelope. The rate is
  measured over the last ten seconds on a timer, so a stalled upload reports a
  falling rate instead of going quiet. Schema: `build_push_event.json`.
- `comfy deploy up --watch` and `comfy deploy status` show where a deployment that
  is coming up has got to: the step, and while models are copied onto its storage
  the model, bytes done of the total, rate and time left ("Staging models: model 1
  of 2 sd_xl_base_1.0.safetensors, 3.5 GB of 7.3 GB, 44.2 MB/s, 1m 25s left"). The
  numbers are the deploy service's own `progress` object, which `status --json`
  and `up --json` now carry while the status is `provisioning` or `starting` and
  omit otherwise. Under `--watch`, `--json-stream` emits a `deploy_progress` event
  per new sample on stdout and `--json` puts the same lines on stderr. Ctrl-C
  during `--watch` stops the watching and nothing else, and prints the command
  that re-attaches. A service that sends no `progress` prints what it printed
  before. Schema: `deploy_progress_event.json`.
- `comfy deploy up` says roughly how long a new deployment will take to come up
  before it waits: a range until ready and how many GB of models it has to
  download, from the deploy service's estimate. Under `--json` it is `estimate`
  in the output. A service that gives no estimate, or has it switched off,
  changes nothing and prints nothing.
- `comfy build release delete RELEASE` deletes the named release, freeing the slot
  it held against the workspace's release limit. It confirms first (`--yes` skips
  the prompt, `build_release_delete_needs_confirm` refuses a caller that cannot
  answer one), and repeating the same id is safe: the builder answers success
  again for a release already deleted.
- `comfy knowledge pick CAPABILITY --check-local` checks each `oss` pick's
  template against the local ComfyUI's model folders, the same check
  `comfy templates check` runs. A pick whose model files are missing gets
  `available_locally: false`, an `unavailable_reason` and a `missing_models`
  count, and a template absent from a fresh gallery index is flagged too. A pick
  that could not be checked carries its own `local_check` naming why. The
  payload's `local_check` is `ok` when the check ran. When the server is down, a
  model folder listing is over the size cap, or the gallery cannot load, it
  carries that error code and no pick is marked. The flag is off by default
  because it fetches uncached template workflows and calls the local server.

### Changed

- **Breaking:** `comfy deploy up` now follows the deployment until it settles, instead of
  returning as soon as the deploy service accepts it. A script that relied on
  `up` returning at once passes `--no-watch`.
- **Breaking:** a watch (`up`, or `status --watch`) now stops at `unhealthy` instead of
  waiting for `ready`: the status only ever follows `ready`, so the wait could
  last as long as the endpoint stayed degraded, with nothing printed. `up` reports
  an unhealthy deployment as not ok (`deploy_status_terminal`, exit 1), with
  or without the watch, since it is billing without serving; `status` still
  reports it as recoverable.
- **Breaking:** `comfy build push --release` cuts no release while a save warning
  says a deployment could not download a model link: the build is saved, and the
  push exits 1 with `build_release_held` where it used to cut regardless.
  `--release-despite-warnings` cuts anyway. Every warning a save returns is now
  printed.
- **Breaking:** three builder refusals an agent can act on now arrive under their
  own error codes instead of the one `build_builder_error` envelope:
  `build_release_limit` (the workspace holds as many releases as its limit
  allows), `build_release_in_use` and `build_in_use` (a deployment still
  references the release, or one of the build's releases). A script that matched
  `build_builder_error` for these now gets the new codes. The builder's message
  is carried whole up to 8 KiB, so the blocking deployment ids it names are no
  longer lost to the 1000-byte cap on the raw body.
- **Breaking:** `comfy deploy refs compute` and the `comfy deploy up` pickers now
  list every location the deploy service sells in, not only its datacenters, so
  B200, H100 and H200, which are sold only under `us`, can be picked. The table
  gains `level` and `parent` columns, the region picker names each location's
  level, and `refs compute --json` now carries the wider rows too, so a script
  reading its first row gets `anywhere` rather than a datacenter. The region
  picker lists the broadest location first, so accepting its first choice now
  creates at `anywhere`.
- **Breaking:** a wait on a build or a deployment (`comfy build release create
  --watch`, `comfy build release logs --follow`, `comfy deploy up --watch`,
  `comfy deploy status --watch`) no longer fails once the sign-in token it
  started with expires. The builder and deploy clients now refresh the stored
  sign-in after a 401 and retry the request once; a token passed through
  `COMFY_BUILDER_TOKEN` is never swapped. A build command the builder still
  refuses now reports `build_not_signed_in` with the `comfy cloud login` hint
  rather than a bare `build_builder_error`, so a script that matched
  `build_builder_error` for it now gets `build_not_signed_in`.

### Fixed

- `comfy build push --dry-run` prints what it would upload, and how much the
  spec already records as uploaded, followed by a line saying nothing was sent,
  instead of exiting with no output at all. `--json` output is unchanged.
- `comfy deploy up` now warns about each deployment of an older release of the
  Build that is still running and billing, with the
  `comfy deploy stop --deployment <id>` to run. `up` on a new release creates a
  new deployment and leaves the old one running; the JSON `supersedes` array
  already listed it, but the terminal said nothing. Under `--json` the warning
  goes to stderr.
- `comfy cloud status` shows the workspace balance at its real size. The balance
  endpoint sends cents in fields named `*_micros`, and the CLI divided them by
  1,000,000, so every balance and credit figure was 10,000 times too small.
- `insert_workflow` (`comfy workflow insert-workflow`) now rebases the inserted
  template beside the target graph's existing nodes instead of leaving its
  original absolute `pos` values untouched, which could land it thousands of
  pixels away as a disconnected cluster on canvas. The whole block moves by a
  single delta, so the template's own internal relative layout is preserved.
- `comfy templates check` returns an error envelope instead of a traceback when
  the gallery or workflow fetch gets a non-200 status or an over-cap body, or
  when a model folder listing is over the size cap. It also percent-encodes the
  model folder name it asks the local server for, accepts a folder name with
  `..` inside it, and refreshes a stale gallery index before looking up the name.
- A failed blob upload during `comfy build push` no longer writes the presigned
  PUT URL's query string to stdout, into the JSON envelope, or into a CI log.
  Both a rejected upload and a dropped connection quote the URL they were talking
  to, and for a presigned GCS PUT that query string is a live credential
  (`X-Goog-Credential`, `X-Goog-Signature`). The host and path are kept, so the
  failure still says what it failed to reach.
- `comfy … | head` exits 0 again, and `--json` keeps stderr clean, on typer
  >= 0.26. typer now runs on a vendored copy of click, so the broken-pipe guard
  no longer recognized the stdout wrapper click installs on EPIPE and reported a
  genuine failure instead. The wrapper is now matched by class name and owning
  package, which also stops the deprecated `click.utils.PacifyFlushWrapper`
  import from printing a warning onto stderr.
- `comfy --help-json` lists `choices` for enum options again, for the same
  reason: the vendored param types are not instances of the installed click's
  `Choice`, so the choice list was silently dropped.
- `comfy deploy status` shows why a deployment failed and how many workers it
  has. It read the deployment list, whose rows leave out `error` and `serving`,
  so both were always empty; it now reads the chosen deployment in full, prints
  the failure reason in the terminal rather than only under `--json`, and says
  how old the worker-count sample is beside the counts. `comfy deploy logs` on a
  deployment with no log yet says so, says the log arrives when the health check
  finishes, and points at `comfy deploy events`.

## [1.20.0] - 2026-09-01

[Full notes](https://github.com/Comfy-Org/comfy-cli/releases/tag/v1.20.0) · 42 commits since v1.19.0. Breaking changes are marked **Breaking** under Changed.

### Added

- `comfy build init --from-workflow <workflow.json>` and `comfy build update
  --from-workflow <workflow.json>` read a ComfyUI workflow, in the editing
  format or the API export, into the local spec.
- `comfy build init --base-image <id>` and `comfy build update --base-image
  <id>` choose the curated base image a build is built on — the CUDA, Python
  and torch runtime — instead of leaving it to the catalog default.
  `comfy build refs base-images` lists the ids.
- `comfy build pull` names what it would change before changing it: the same
  definition diff `comfy build update` prints, echoed in the confirmation and
  carried in the `--json` payload as `summary` and `diff`. A fetched Build that
  omits `models` or `customNodes` drops the local entries, and the diff is where
  that is now visible. `comfy build pull --dry-run` prints the diff and writes
  nothing — with `--yes` the payload only arrives after the write, so this is
  how a non-interactive caller reads the diff before deciding.
- `comfy deploy` — run a Build release as a serverless endpoint: `up`, `status`,
  `ls`, `show`, `logs`, `events`, `scale`, `stop`, `start`, `delete`, `run`, and
  `refs compute`.

### Changed

- **Breaking:** `comfy build --json` payloads say `buildId`, `releaseId`,
  `builds` and `releases`, and nothing else: the retired `distributionId`,
  `versionId`, `distributions` and `versions` keys are gone from every payload,
  every error `details`, and every shipped schema rather than being carried
  alongside. Read the builder's own spelling.
- **Breaking:** `import comfy_cli.distribution_api` no longer works. The
  deprecation shim is removed together with the surface it shimmed; import
  `comfy_cli.builder_api`.
- **Breaking:** the `comfy_cli.builder_api` methods that still said version now
  say release, with no aliases left behind: `cut_version` → `create_release`,
  `get_version` → `get_release`, `get_version_logs` → `get_release_logs`, and
  `get_version_manifest` → `get_release_manifest`.
- **Breaking:** `comfy build` is restructured around a local `comfy-build.yaml`
  spec — `init`, `push`, `pull`, `status`, `ls`, `show`, `validate`, `update`,
  `delete`, plus `release`, `refs`, and `blob` subgroups. The `comfy distribution`
  alias and the `scan` / `create` / `version` / `artifact download` /
  `from-snapshot` / `from-workflow` commands it fronted are removed.
  `from-workflow` returns as the `comfy build init --from-workflow` and
  `comfy build update --from-workflow` options described under Added.
- **Breaking:** the read verbs are renamed, with no aliases left behind:
  `comfy build list` → `comfy build ls`, `comfy build get` → `comfy build show`,
  and `comfy build blob list` → `comfy build blob ls`. The reference lookups
  (`resolve`, `base-images`, `build-targets`, `model-dirs`) move under
  `comfy build refs`, and `comfy build blob upload` is removed — `comfy build push`
  uploads local models and nodes from the spec.
- **Breaking:** the `build_upload_unavailable` error code is retired. It was only
  ever raised by the removed `create` path, so nothing emits it and it no longer
  appears in `comfy discover`. This is the one exception to the append-only rule
  in `comfy_cli/schemas/error_codes.md`: the code is retired, never reused.
- **Breaking:** a `--json` run of `comfy build` or `comfy deploy` is never
  prompted, even from a terminal. A confirmation or missing required option now
  returns the matching refusal envelope — `*_needs_confirm`, `*_missing_input`,
  or `build_id_unknown` where a Build id could not be resolved — and exits 1,
  where it previously opened a TUI prompt on the same stream the envelope is
  written to. Pass `--yes` or the option itself to proceed non-interactively.
  Other command families still prompt under `--json`; they do not route through
  `comfy_cli.interaction`, and `--skip-prompt` remains the way to suppress them.
- **Breaking:** the global `--skip-prompt` now applies to `comfy build delete`,
  which previously ignored it. Combined with a non-agentic caller it accepts the
  delete confirmation, matching `build pull` and `build update`.
- **Breaking:** `comfy generate <model>`, `comfy generate resume` and sync-mode
  creates now emit the `envelope/1` contract in `--output json` / `ndjson` modes
  instead of a bare partner blob: the partner payload is wrapped as
  `data.result` (verbatim) with `data.saved` listing `--download` artifacts, so
  a script that read the payload at the top level reads `data.result`. The
  payload schema is registered as `comfy generate` → `generate_result.json` so
  `comfy discover` advertises it. Pretty mode with a tail `--json` keeps the
  legacy raw blob.
- **Breaking:** packaging a local custom node is all-or-nothing. Anything under
  `custom_nodes/<node>/` that cannot be read now fails `init` / `update` /
  `status` / `push` / `pull` with one `build_spec_invalid` envelope naming the
  node directory. Previously the two failure modes diverged and neither was
  usable: an unreadable **directory** was silently dropped from the archive
  whose digest becomes the node's committed `localDigest`, while an unreadable
  **file** escaped as an uncaught `PermissionError` — a traceback with no
  envelope at all, even under `--json`.
- Symlinks inside a custom node are still excluded from its archive, but are no
  longer excluded in silence: `init`, `update`, `push` and `pull` name them on
  stderr and carry them in a `skipped_symlinks` payload key, including on a
  `--dry-run` that writes nothing. `status` rescans but publishes no definition
  to point into, so for it the stderr warning is the whole report.

### Fixed

- `comfy install --fast-deps --nvidia` no longer installs a torch that its
  torchvision was not built against, which made ComfyUI fail to import with
  `RuntimeError: operator torchvision::nms does not exist`. The GPU override
  named `torch` outright, and a uv `--override` replaces every requirement for
  the package it names, so torchvision's `torch==<x.y.z>` pin was discarded and
  a same-day torch release resolved ahead of its matching torchvision.
- Promoted subgraph widgets are edited where the frontend reads them. The
  frontend (ADR-SUBGRAPH-PROMOTION-0009) keeps a promoted widget's value on the HOST instance
  (`widgets_values` positional over the widget-backed subgraph inputs) and
  runs that value over the interior default; `set-widget 57.width` used to
  follow the legacy `proxyWidgets` route into the interior node, so the edit
  neither ran nor showed on the canvas. `set-widget`, `set-slot` and `vary`
  now write the host value for `<instance>.<input>`, redirect an interior
  address that backs a promotion (`57/13.width`) to the same host value
  (`redirected_from` on the op), follow an outside link feeding the promoted
  input to its primitive (`PrimitiveInt`/`PrimitiveString*`/legacy
  `PrimitiveNode`, through `Reroute`s) and refuse — naming the driver — when
  a non-primitive node computes the value. Unpromoted interior widgets still
  write the definition. The op carries `promoted.value_index` and the
  materialized `host_widgets_values`.
- `comfy workflow connect` wires an outside node to a promoted widget
  (`PrimitiveInt.INT → 57.width`): the definition declares the input, so it
  is materialized on the instance (with the frontend's `widget` marker) and
  linked, type-checked against the declared input type.
- `comfy workflow slots` advertises promoted widgets at the instance address
  with the value the frontend runs (host value, else interior default), flags
  widgets fed by a link (`linked_from`), keeps unpromoted interior widgets
  reachable at `<instance>/<inner>.<widget>` (nested instances included), and
  no longer advertises the interior address behind a promotion.
- `convert_ui_to_api` (`comfy run`, `validate`) applies host-owned promoted
  values onto the expanded interior nodes — a post-migration template whose
  host prompt differs from the interior default (`audio_minimax_music_3`:
  interior caption `''`) was submitted with the interior value. Precedence
  matches the frontend: outside link, then host value, then interior.
- `comfy workflow connect` can wire a Load Image / Load Video / Load Audio
  into an auto-grow group nested under a dynamic combo (`GeminiNanoBanana2V2`
  `model.images`, `MinimaxHailuo03ReferenceNode` / `ByteDance2ReferenceNodeV2`
  `model.reference_images` / `reference_videos` / `reference_audios`, and the
  other 27 partner nodes shaped that way). Slots are resolved from the node's
  schema for its current selection — not from a pre-existing input — so an
  agent-built node grows `model.images.image_1`, `image_2`, … by name or by
  addressing the group base, a UI-built node reuses its free pre-created slot
  and then keeps growing, a UI-built top-level group (`BatchImagesNode`) can
  be base-addressed and grown past its free slot, a wrong element type is
  refused (`type mismatch`), and a group never grows past the schema's
  `names` length / `max`. `comfy nodes show` now lists every dynamic-combo
  option's sub-inputs and names each auto-grow group's element type, slot
  vocabulary and first keys to wire.
- The widget order no longer counts a dynamic combo's link-only sub-inputs
  (auto-grow groups, `GEMINI_INPUT_FILES`, …) as `widgets_values` slots.
  `add-node` wrote them as phantom `null` values and the published widget
  catalog named them, so every widget after the groups was one or more slots
  off: an agent-built Nano Banana 2 converted with `seed` in
  `response_modalities`, and through the CRDT doc host a UI-built MiniMax H3
  node's `seed` position mapped onto `model.reference_images`. `add-node`,
  the catalog and `set-widget` now share one walk, so a fresh node's layout
  is exactly what `set-widget` indexes and what the frontend serializes (41
  classes in the cloud catalog change width).
- The widget order (`comfy nodes widget-catalog`, `set-widget` indexing, the
  UI→API converter) now names every slot the frontend serializes: the
  `upload` button frontend extensions inject on media loaders (`LoadImage`,
  `LoadImageMask`, `LoadVideo`, `LoadAudio`, ...), the `audioUI` player on
  the audio family, the `PREVIEW_3D` `image` on `SaveGLB`/`Preview3D`, DOM
  widgets declared under an uppercase custom type (`Load3D.image`), and
  inputs whose `widgetType` overrides a link-shaped socket type
  (`LTXVEmptyLatentAudio.frame_rate`, the "Basic data handling" math nodes).
  Before, a workflow with any of these nodes carried more `widgets_values`
  than the catalog could name, so the cloud doc host refused to mint it
  (`createNodeMap(LoadImage): widgets_values has 2 entries but widget_order
  names only 1`) and `set-widget`/conversion read the values after such a
  slot one position off.
- `comfy build ls` and `comfy build release ls` show every row. The builder
  pages both reads, and the client took only the first page, so a workspace or
  a build past one page lost its tail — silently, with no error and nothing in
  the output to say rows were missing.
- The `--from-snapshot` path is no longer sent to analytics. It is a local
  filesystem path naming the user's home directory and their install layout,
  and it was shipped verbatim: the URL scrubber only strips credentials out of
  URLs and returns a bare path untouched, so the key has to be named in the
  redaction set, and the rename from `--from` had left it out.
- A misconfigured `COMFY_DEPLOY_URL` is reported as a `deploy_insecure_url`
  error instead of a traceback. The https guard signalled refusal with a bare
  `ValueError`, which no deploy command listed in its `except` tuple, so the
  failure escaped the command layer and `--json` printed no envelope at all.
  The message now names the setting actually in play rather than
  `COMFY_CLOUD_BASE_URL`.
- `comfy deploy ls` cannot hang on a defective pagination cursor. The loop
  walked whatever `nextCursor` came back until it was falsy, so a repeated
  cursor spun forever on an ever-growing list. A repeated cursor and a run past
  the page ceiling are both reported as `deploy_server_error` now.
- `comfy deploy run` validates a job output's `node_id`, `type` and `id` before
  it downloads the file rather than after. A malformed response used to leave
  files in `outputs/` that the result envelope then never accounted for,
  followed by exit 1 and no manifest.
- `comfy deploy show`, `status` and `stop` refuse a blank release id instead of
  matching on it. A lax local copy of the shared field validator accepted the
  empty string, so a release with a blank `id` adopted every deployment whose
  `releaseId` was also blank as belonging to that Build — which could point a
  lifecycle mutation at the wrong deployment.
- An asset upload's `Content-Length` always describes the bytes that follow it.
  The length came from a `stat()` at request-build time while the body was
  opened and read later, when urllib got round to consuming it; both now come
  from a single open handle, and the body is bounded to exactly the declared
  size.

## [1.19.0] - 2026-08-29

[Full notes](https://github.com/Comfy-Org/comfy-cli/releases/tag/v1.19.0) · 22 commits since v1.18.0. No breaking changes.

### Added

- `comfy workflow add-node` and an `add_node` op in `comfy workflow apply`
  refuse a class the catalog marks deprecated (`node_deprecated`), naming the
  live class with the same display name when there is one. Pass
  `--allow-deprecated` (or `"allow_deprecated": true` on the op) to add it
  anyway.
- `comfy nodes search` and `comfy nodes ls` hide deprecated classes by
  default; `--include-deprecated` shows them.
- `comfy knowledge pick` attaches each pick's model `fits` block (VRAM per
  variant, credit rate, max refs) when the bundle carries one, so a size or
  price constraint can be checked against a number rather than the caveat text.
- `comfy-build`, the skill for building a custom ComfyUI environment on the
  developer platform, is now bundled with the CLI. `comfy skills show
  comfy-build` works, and an argument-free `comfy skills install` writes it on a
  machine with no network.
- `comfy build from-workflow --from <workflow.json> --name <name>` creates a
  build from a ComfyUI workflow, in the editing format or the API export.
- A workflow import prints its full report: the node classes nothing provides,
  the closest pack the registry named for each one, every model the graph loads
  (a workflow import carries none of them), the classes served by a partner API,
  and whether a ComfyUI version still has to be pinned.

### Changed

- `comfy skills install` no longer fetches any skill over the network.
  `comfy-build` was the only one it fetched, and it now ships in the wheel and
  is versioned with the CLI release, so the skill and the commands it describes
  can no longer drift apart.
- The builder client module is now `comfy_cli.builder_api` (was
  `comfy_cli.distribution_api`), and its methods say build and release
  (`create_build`, `list_releases`, ...), matching the builder's public API.
  The `distribution-definition/0` schema id is unchanged.
- `comfy build --json` payloads carry the builder's vocabulary: `buildId`,
  `releaseId`, and `builds` and `releases` arrays. The retired `distributionId`,
  `versionId`, `distributions` and `versions` keys are emitted alongside them
  with identical values, so a pinned script keeps parsing. The shipped schema
  filenames are unchanged.

### Deprecated

- `import comfy_cli.distribution_api` still works for one release and warns;
  import `comfy_cli.builder_api` instead.
- The `distributionId`, `versionId`, `distributions` and `versions` keys in
  `comfy build` `--json` output will be removed after one release; read
  `buildId`, `releaseId`, `builds` and `releases` instead. The six schemas that
  declare them mark each retired key deprecated in its description.

### Fixed

- The shipped `build_from_snapshot.json` schema now requires the `build` key
  the builder actually serves; it still required the pre-rename `distribution`
  key, so a valid `comfy build from-snapshot --json` payload failed validation.

## [1.18.0] - 2026-08-24

[Full notes](https://github.com/Comfy-Org/comfy-cli/releases/tag/v1.18.0) · 11 commits since v1.17.0. No breaking changes.

This file recorded no entries for this release; the full notes list its
pull requests.

## [1.17.0] - 2026-08-22

[Full notes](https://github.com/Comfy-Org/comfy-cli/releases/tag/v1.17.0) · 33 commits since v1.16.0. No breaking changes.

### Added

- `CONTRIBUTING.md` (renamed from `DEV_README.md`) and this changelog.

## [1.16.0] - 2026-08-10

[Full notes](https://github.com/Comfy-Org/comfy-cli/releases/tag/v1.16.0) · 16 commits since v1.15.0. No breaking changes.

### Fixed

- Failed cloud jobs report their cause again: `jobs status` / `jobs watch` were
  reading field names `/api/jobs/<id>` does not serve, so every failure surfaced
  as an empty error. (#683)
- `jobs watch` streams live progress — it now attaches as the submitting client
  and understands the per-step `progress_state` message. (#693)
- Local `models search --text` matches token-wise and separator-insensitively,
  so `--text "sdxl base"` finds `sd_xl_base_1.0.safetensors`. (#684)
- `nodes path` constrains hops by source type and no longer claims exactness
  unconditionally. (#695)
- `comfy outdated` prefers the highest stable semver tag known to the local
  checkout over a mis-set GitHub `releases/latest` flag. (#694)
- `nvidia-smi` is resolved by absolute path in the CUDA probe, blocking Windows
  CWD planting. (#641)
- Registry failures are typed and carry a machine-readable error code. (#528)

## [1.15.0] - 2026-08-05

[Full notes](https://github.com/Comfy-Org/comfy-cli/releases/tag/v1.15.0) · 12 commits since v1.14.0. No breaking changes.

### Added

- `comfy stop --port <p>` — verified stop of a local ComfyUI this CLI did not
  launch. (#675)
- `comfy update --exit-on-fail` — a failed pack update exits non-zero. (#676)
- `error_code` on `jobs ls` rows. (#677)
- `text_outputs` in local `jobs status`. (#550)
- `partner_nodes_detected` telemetry, and `caller_kind` stamped on every event.
  (#647)

### Fixed

- Empty COMBO enums no longer skip validation — a loader with an empty option
  list (`UNETLoader`, `CLIPLoader` on an install with no models) was treated as
  unconstrained, so its missing model was never reported. (#680)
- An explicit `--port 0` is no longer swallowed by a `--host host:port` value.
  (#679)
- `validate` enforces promoted hard checks only on output-reachable nodes. (#565)
- Apple Silicon is detected under Rosetta 2 in the GPU probe. (#568)

## [1.14.0] - 2026-08-05

[Full notes](https://github.com/Comfy-Org/comfy-cli/releases/tag/v1.14.0) · 89 commits since v1.13.0. No breaking changes.

### Added

- `comfy system-stats` / `comfy free` — ComfyUI `/system_stats` and `/free`
  passthrough. (#626)
- `comfy workflow notes <path>` — read `Note` / `MarkdownNote` text out of a
  workflow, offline. (#611)
- `comfy node deps` — per-pack Python dependency report; `--registry <node-id>`
  pre-checks a not-yet-installed pack. (#610, #625)
- `comfy model download --background`, plus `download-status`, `downloads`, and
  `download-cancel`. (#607)
- `comfy update comfy --version <X>` — headless ComfyUI version switch/rollback
  with tag validation. (#606)
- `comfy templates check` — per-template runnable / missing / api-required
  verdict. (#557)
- `comfy upload --host/--port` — local target routing for uploads. (#648)
- `envelope/1` from `comfy launch` / `comfy stop` (#588) and `generate list` /
  `generate schema` (#621); envelope errors on every `model download` and
  `generate` failure path (#581, #601).
- `comfy run --allow-spend` gate on paid partner nodes; `validate` reports
  `partner_nodes` / `spends_credits`. (#591, #590)

### Fixed

- A dead local server is attributable to the job that killed it: `jobs status`
  falls back to the on-disk state file when the server is down (#602),
  `run --wait` names the `prompt_id` on disconnect (#605), the watcher records a
  terminal `server_died` (#604), and `jobs status` consults that record even
  when the server is back up (#674).
- `models search --text` walks every model folder, not just `checkpoints`. (#603)
- `comfy env` detects legacy ComfyUI-Manager clones and reconciles a stale
  `manager_gui_mode`. (#609)
- `comfy logs` resolves the right file, with a `user/comfyui.log` fallback and
  staleness metadata. (#608)
- Model downloads are atomic — streamed to a `.part` sibling and renamed on
  completion. (#666)
- `validate` / `nodes` read the same server `run` submits to instead of always
  consulting `127.0.0.1:8188`. (#667)
- `nodes search` is tokenized and order-independent. (#646)
- `jobs ls` state-file rows are scoped to the resolved `--where` target, with
  `--all` to opt out (#582); `jobs cancel` emits `prompt_not_found` for an
  unknown local id (#580).

### Security

- Server-supplied text is stripped of ANSI/control sequences and escaped before
  reaching Rich markup sinks. (#614, #627, #655)
- Absolute-path resolution for probe binaries blocks Windows CWD planting (#567);
  shared read cap on unbounded HTTP body reads (#654); authed urllib routed
  through a no-redirect opener (#530).

## [1.13.0] - 2026-07-28

[Full notes](https://github.com/Comfy-Org/comfy-cli/releases/tag/v1.13.0) · 41 commits since v1.12.0.

### Added

- `comfy cloud login` is agent-drivable — `--json` mode emits a machine-readable
  `login_url` event as soon as the authorize URL exists.
- `comfy run-template` — fetch a template, fill its params, spend-gate, and run
  to completion in one verb.
- `comfy outdated` — read-only version check for ComfyUI core and installed node
  packs.
- `comfy run --prompt` / `--set` — local text2img from the bundled default
  workflow.
- `comfy generate` spend gate: explicit consent before spending credits.
- `COMFY_LOCAL_URL` is honored for the local ComfyUI address; the `:8188`
  hardcode is gone.

### Changed

- `comfy generate` derives partner model enums from the active OpenAPI spec
  rather than a pinned list.
- `comfy validate` auto-converts UI-format workflows, matching `comfy run`.
- `get_job_status` migrated off the deprecated `/api/job/<id>/status` endpoint.
- Telemetry providers are built lazily so `comfy install` can upgrade
  `pydantic_core`; `mixpanel<5` pinned so `comfy install` cannot wedge
  `pydantic-core` on Windows.

### Fixed

- Downloads verify `Content-Length` and land atomically via `.part` rename; the
  extension taken from an untrusted `?filename=` param is sanitized.
- `_http_request` detects oversize responses instead of silently truncating.
- Widget-aware dynamic-combo expansion and name-aligned control-marker filtering
  in `workflow_to_api`.
- `validate` presence-checks required inputs, adds a no-outputs check, and
  hard-errors range violations.
- The OAuth session is refreshed during local partner-credential injection; the
  run WebSocket is closed on every exit path of local `--wait`.
- Telemetry network I/O is bounded so it cannot outlive the run envelope.
- Square brackets are escaped in Typer help strings so choice lists render.

## [1.12.0] - 2026-07-07

[Full notes](https://github.com/Comfy-Org/comfy-cli/releases/tag/v1.12.0)

### Added

- `comfy logs` — background ComfyUI logs are persisted to
  `<workspace>/user/comfyui_<port>.log` and readable via `comfy logs --tail N`.
  (#491)
- Local saved-workflow support: the saved-workflow verbs work with
  `--where local` via ComfyUI's `/userdata`. (#486)
- ROCm 7.2 support, set as the default. (#476)

### Changed

- `comfy download` copies on-disk local outputs instead of refusing them. (#485)
- Shared IPv6-aware `host:port` resolver for `comfy run` (#488); redirect-refusal
  and SSRF loopback guards consolidated into `comfy_cli/http.py` (#487, #482);
  the `where` default config read centralized via `where.resolve_default()`
  (#477).

### Fixed

- `comfy launch --background` no longer crashes on Python 3.14's removed
  implicit event loop. (#481)

## [1.11.1] - 2026-06-22

[Full notes](https://github.com/Comfy-Org/comfy-cli/releases/tag/v1.11.1)

The first PyPI-published cut of the agent-first line. `v1.11.0` was tagged but
did not publish to PyPI due to a release-trigger mismatch; `v1.11.1` is
identical code.

## [1.11.0] - 2026-06-22

[Full notes](https://github.com/Comfy-Org/comfy-cli/releases/tag/v1.11.0)

The agent-first release: an agent or a human can build, validate, run, and
review image/video/audio workflows on a local server or Comfy Cloud entirely
from the terminal. Additive and backward-compatible for interactive use.

### Added

- One machine contract — every command emits the same versioned JSON envelope,
  and every error carries a registered code plus an actionable hint (`--json`,
  automatic on non-TTY).
- A compile model for workflows: typed fragments wired by YAML blueprints via
  `comfy workflow compose`, with `comfy workflow decompose` as the inverse.
- Pre-flight validation (CQL): `comfy validate` checks a graph against the live
  server's `object_info` before you spend.
- Async-by-default execution with `comfy jobs`, including `comfy jobs wait
<id…>` to block on a whole batch.
- Projects — a `project/1` layout with content-addressed `assets push`, a run
  journal, and `--where` routing.
- `comfy preview` — image to thumbnail, video to contact sheet, audio to
  waveform.
- Bundled skills (`comfy skills`) that teach agents to operate, build, debug,
  and present the CLI.
- `comfy setup` — a guided onboarding wizard, surfaced from the welcome screen
  and a first-run nudge.

### Changed

- **Behavior change:** when output is piped or redirected (non-TTY), commands
  with structured output default to JSON instead of text. Pass `--no-json` or
  set `COMFY_OUTPUT=pretty` for the old piped text. Interactive terminal use is
  unchanged.
- `comfy install` / `comfy update` no longer assume the workspace interpreter
  ships pip; a pip-less uv-managed venv is bootstrapped automatically.

## Earlier releases

`v1.10.5` and earlier are published on the
[releases page](https://github.com/Comfy-Org/comfy-cli/releases) with
auto-generated pull-request lists.

[Unreleased]: https://github.com/Comfy-Org/comfy-cli/compare/v1.33.0...HEAD
[1.33.0]: https://github.com/Comfy-Org/comfy-cli/compare/v1.32.0...v1.33.0
[1.32.0]: https://github.com/Comfy-Org/comfy-cli/compare/v1.31.0...v1.32.0
[1.31.0]: https://github.com/Comfy-Org/comfy-cli/compare/v1.30.0...v1.31.0
[1.30.0]: https://github.com/Comfy-Org/comfy-cli/compare/v1.29.0...v1.30.0
[1.29.0]: https://github.com/Comfy-Org/comfy-cli/compare/v1.28.0...v1.29.0
[1.28.0]: https://github.com/Comfy-Org/comfy-cli/compare/v1.27.0...v1.28.0
[1.27.0]: https://github.com/Comfy-Org/comfy-cli/compare/v1.26.0...v1.27.0
[1.26.0]: https://github.com/Comfy-Org/comfy-cli/compare/v1.25.0...v1.26.0
[1.25.0]: https://github.com/Comfy-Org/comfy-cli/compare/v1.24.0...v1.25.0
[1.24.0]: https://github.com/Comfy-Org/comfy-cli/compare/v1.23.0...v1.24.0
[1.23.0]: https://github.com/Comfy-Org/comfy-cli/compare/v1.22.0...v1.23.0
[1.22.0]: https://github.com/Comfy-Org/comfy-cli/compare/v1.21.0...v1.22.0
[1.21.0]: https://github.com/Comfy-Org/comfy-cli/compare/v1.20.0...v1.21.0
[1.20.0]: https://github.com/Comfy-Org/comfy-cli/compare/v1.19.0...v1.20.0
[1.19.0]: https://github.com/Comfy-Org/comfy-cli/compare/v1.18.0...v1.19.0
[1.18.0]: https://github.com/Comfy-Org/comfy-cli/compare/v1.17.0...v1.18.0
[1.17.0]: https://github.com/Comfy-Org/comfy-cli/compare/v1.16.0...v1.17.0
[1.16.0]: https://github.com/Comfy-Org/comfy-cli/compare/v1.15.0...v1.16.0
[1.15.0]: https://github.com/Comfy-Org/comfy-cli/compare/v1.14.0...v1.15.0
[1.14.0]: https://github.com/Comfy-Org/comfy-cli/compare/v1.13.0...v1.14.0
[1.13.0]: https://github.com/Comfy-Org/comfy-cli/compare/v1.12.0...v1.13.0
[1.12.0]: https://github.com/Comfy-Org/comfy-cli/compare/v1.11.1...v1.12.0
[1.11.1]: https://github.com/Comfy-Org/comfy-cli/compare/v1.11.0...v1.11.1
[1.11.0]: https://github.com/Comfy-Org/comfy-cli/compare/v1.10.5...v1.11.0
