# ADR-SIDEBAR-0009: Save Into a New Sidebar Folder and Delete Only the Record

Date: 2026-11-05

## Status

Accepted

Relation: Builds on ADR-AUTOMATION-0003. Save and delete keep the `envelope/1`
output and add only fields and registered warning codes.

## Context

A person saves a workflow from a terminal with `comfy workflow save flux.json
--name flux --where cloud`. Before this decision the CLI posted a workflow
record to `POST /api/workflows`. The Comfy Cloud Workflows sidebar lists
`/userdata` files, not records, so the saved workflow never showed there.

Writing a userdata file puts it in the sidebar. The CLI then depends on three
things Cloud does but does not publish as a contract:

- Cloud copies `workflows/<name>.json` into a workflow record named `<name>`.
- A file write whose `<name>` matches a live record adds a version to that
  record, even a record the person made some other way.
- Cloud deletes a copied record together with its file only when that record is
  the one live record of its name and its latest version equals the file.

Cloud's userdata `DELETE` takes no condition, so the CLI cannot delete a file
only if it still holds what the CLI last read.

## Decision

- The server flag `cli_cloud_save_enabled` from `GET /api/features` decides the
  path. Only a JSON `true` turns on the folder save. Anything else, including a
  failed read, keeps the record save. Turning the flag off moves every
  installed CLI back to the record save without a release.
- With the flag on, an editor-format workflow (one with `nodes[]`) is written as
  `workflows/<folder>/<name>.json` with `POST /api/userdata/...?overwrite=false`.
  A plain save never replaces an existing file (`--replace`, below, is the one
  explicit exception). An API-format workflow keeps the record
  save, since the sidebar opens a file as an editor graph.
- A folder is used only when it holds no file at any depth and no live record
  is named `<folder>/<name>`. Otherwise the CLI moves on to `<name> (2)`, up to
  20 folders. A record search with no clear answer counts the folder as taken.
- `comfy workflow delete` deletes only the record, with the flag on or off.
  The CLI never deletes a sidebar file. With the flag on it adds the
  `sidebar_file_kept` warning only under Cloud's own rule above: this record is
  the one live record of the file's name and the file's JSON equals the
  record's latest version. Any other case, or any failed read, gives the plain
  delete.

### Replace an earlier save (`--replace`)

Amended 2026-11-23, so an agent that saved a workflow can update it instead of
making a new folder per save. The amendment is accepted on merge of the pull
request that makes it (comfy-cli#1197), after its review; until then the
Decision above stands as written.

- Replace is explicit, never automatic. Only `--replace <filename>` writes over
  a file, and only the one it names: the `data.filename` an earlier sidebar
  save returned (`workflows/<folder>/<name>.json`, the `workflows/` prefix
  optional). A plain save still never replaces anything.
- The CLI first reads that file. A 404 ends the save
  (`workflow_replace_missing`), so `--replace` never makes a new file. Only
  then does it write with `overwrite=true` to the same key. Cloud adds a
  version to the record of that name, so `workflow_id` normally stays the
  same.
- Every sidebar save returns `data.sha256`, the hash of the bytes it wrote,
  and `data.replaced`. `--expected-sha256 <hex>` makes the write conditional
  on the file still hashing to that value: an edit made in the browser since
  the caller's save fails with `workflow_replace_changed` and nothing is
  written.
- `--replace` needs the sidebar save and an editor-format workflow. With the
  flag off, or an API-format workflow, it fails with
  `workflow_replace_unsupported` instead of falling back to a record save.
- Cloud's file POST takes no condition, so the read-then-write leaves a small
  race: an edit that lands between the read and the write is lost. The window
  is one round trip.
- Cloud answers the write 200 even when its copy into the record fails, so a
  replace links the record only when Cloud's link resolver answers it with the
  replaced file (ADR-SIDEBAR-0013, "A replaced file").

### Save into one shared folder (`--folder`)

Amended 2026-12-08. The Agent saves a recovery copy before a
large delete, and a new folder per save left the sidebar full of one-file
folders. The amendment is accepted on merge of the pull request that makes it,
after its review; until then the Decision above stands as written.

- `--folder <name>` writes `workflows/<folder>/<name>.json` into that one
  folder, which may already exist and hold other files. The folder is never
  checked for emptiness; the folder name is made one safe segment as `--name`
  is.
- Nothing is replaced. The write is `overwrite=false`, and a file name is used
  only when no live record is named `<folder>/<name>`. A taken name, or a 409,
  moves on to `<name> (2).json`, up to 20. If all are taken the save fails with
  `workflow_name_unavailable` and writes nothing. When Cloud's record search
  gives no answer for a name, that name is skipped too, and the error then
  carries `details.inconclusive_lookups` and says to retry rather than rename.
- The folder name is never clipped or invented: a `--folder` that is empty once
  made one safe segment, or longer than 100 characters, is refused. A file name
  longer than 100 characters is clipped from the middle, so the timestamp at
  the end of a recovery copy's name survives.
- Known limit: the record check and the write are two requests, and
  `overwrite=false` guards only the file. A record named `<folder>/<name>` made
  by another client between them would gain this file as a new version. The
  window is one round trip; closing it needs a server-side guard on the record
  name. A shared folder with many writers makes it easier to hit than a new
  folder per save.
- `--folder` is redacted from telemetry: unlike the model-folder IDs other
  commands take, it is free text that can name a customer or project.
- `--folder` is refused with `--replace` and on a local save. When the save
  falls back to a record (flag off, or an API-format workflow) it adds the
  `folder_ignored` warning.

Rejected: making the shared folder the default for every save. A person saving
from a terminal still gets a new folder named after the workflow, which is what
this ADR decided; only a caller that asks for a folder shares one.

## Alternatives considered

- Keep the record-only save. Rejected because the saved workflow never shows in
  the sidebar and the CLI has no link to give.
- Overwrite a file of the same name. Rejected because it replaces an edit the
  person made in the browser.
- Delete the sidebar file on `workflow delete`. Rejected because an
  unconditional file delete can remove an edit made in the browser after the
  CLI read the file.

## What we reject

- Any CLI call that deletes a userdata file under `workflows/`, or overwrites
  one other than the existing file `--replace` names.
- A new file write whose `<folder>/<name>` matches a live record. A
  `--replace` write is the exception: it adds a version to the record its
  own earlier save made, which is what it is for.
- Naming a file in `sidebar_file_kept` on a name match alone.

## Consequences

### Positive

- A workflow saved from a terminal shows in the sidebar, and the CLI prints a
  link that opens its folder.
- Without `--replace`, neither save nor delete can change or remove an
  existing workflow; with it, only the named file changes.

### Negative

- After `workflow delete`, the sidebar file stays until the person removes it
  in Comfy Cloud.
- The folder save rests on Cloud behavior that only this record and code
  comments describe.

## Validation

`tests/comfy_cli/command/test_workflow_saved.py` pins each rule:
`TestSaveFlagOffKeepsTheRecordSave` the flag-off and failed-read paths,
`TestSaveToSidebarFolder` the `overwrite=false` write and the free-folder rule,
`TestSaveIntoASharedFolder` the shared-folder write and its name rule,
`TestSaveReplace` the read-before-write, the sha256 guard and the refusals of
`--replace`, and `TestDeleteKeepsTheSidebarFile` the record-only delete and the
warning rule.
The fake Cloud in `TestDeleteKeepsTheSidebarFile` fails any userdata `DELETE`.

## Revisit triggers

- Cloud publishes how a file becomes a record, or changes it. The flag goes off
  until the CLI matches.
- Cloud's userdata `DELETE` gains a condition on the file's content or version.
  Then `workflow delete` can remove the file safely.
- Cloud's userdata `POST` gains such a condition. Then `--replace` can send
  `--expected-sha256` with the write and close its race window.
- Cloud adds a way to write a file without adding a version to an existing
  record. Then the record search before each write can go.
