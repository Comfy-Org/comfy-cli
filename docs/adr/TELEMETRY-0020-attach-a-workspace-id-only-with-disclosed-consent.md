# ADR-TELEMETRY-0020: Attach a Workspace Id Only with Disclosed Consent

Date: 2026-12-02

## Status

Proposed

Relation: Builds on
[ADR-AUTHENTICATION-0007](AUTHENTICATION-0007-recover-a-rejected-sign-in-once-and-keep-watches-alive.md).
The single stored sign-in, the secrets lock, and refresh-once rules stay as
they are. This record only reads a credential under that lock, non-blocking,
and never refreshes it.
[ADR-RUN-CONSENT-0017](RUN-CONSENT-0017-paid-test-jobs-need-explicit-approval.md)
stays a separate contract: approval to spend credit on a test job is not
consent to analytics.

## Context

`cli:build:*` and `cli:deploy:*` events could not be joined to a platform
workspace. The identifier that would join them is the same `workspace_id` the
platform already logs, and `track_command` already redacts a user-typed
`workspace_id` because it can identify a customer. Existing installs opted into
"anonymous usage analytics". Sending a workspace id under that older flag would
change what the consent covered without asking.

## Decision

- `workspace_id` is a plain event property on the build or deploy start event
  and the matching `cli:command_finished`. No `$groups`. No token and no other
  claim is sent.
- It is attached only when persisted tracking is on and
  `tracking_consent_version` is an integer greater than or equal to 2.
  Absent means the older anonymous opt-in: do not send a workspace id, and ask
  once on the next interactive run. `0` means the disclosure was shown and
  declined: keep anonymous tracking, do not ask again, and do not send a
  workspace id.   `2` is the disclosure that build and deploy events may include
  the workspace id of the credential the command uses. The first-run prompt
  and `comfy setup` record `2` only when that question is answered yes.
  `comfy tracking enable` records `2` only when this invocation has not
  already refused the disclosure; a No to the root prompt in the same
  invocation stays a refusal. Turning tracking on does not itself accept
  the disclosure. `DO_NOT_TRACK` and `COMFY_NO_TELEMETRY` still send nothing.
- The value comes from the credential that command sends, in that command's
  order. Build checks `COMFY_BUILDER_TOKEN`, then `COMFY_CLOUD_AUTH_TOKEN`,
  then `COMFY_CLOUD_API_KEY`, then the stored sign-in. Deploy skips the builder
  token. A saved API key is used only when no sign-in is stored. If that
  credential's workspace cannot be read locally, the property is omitted. A
  later credential is not a fallback.
- A user-typed `workspace_id` stays redacted. Only the credential-derived value
  bypasses that redaction.
- The read does not refresh, prompt, or call the network. The secrets lock is
  taken with timeout 0; contention skips the property. Saving a disclosure
  reloads `config.ini` under a lock, changes only the keys that answer set,
  and replaces the file atomically. An `OSError` leaves the previous file
  and the in-memory config unchanged and does not count as a saved answer.
  A disclosure prompted during another command does not stop that command.
  `comfy tracking enable` and `comfy tracking disable` report the unsaved
  choice instead of printing success.

## Alternatives considered

- Send the cached sign-in workspace whenever anonymous tracking is already on.
  Rejected: it changes the consent of existing installs and attributes a
  command that used a different credential.
- PostHog group analytics. Rejected: this project has no group analytics; the
  platform already carries `workspace_id` as an event property.
- Look up an opaque API key's workspace over the network. Rejected: telemetry
  must not add a request or a refresh.

## What we reject

- Attaching `workspace_id` when the consent version is absent, `0`, or otherwise
  below 2, or when an env opt-out is set.
- Guessing a workspace from a credential the command did not use.
- Sending a token, a refresh, or any claim other than the workspace id.
- Letting a failed disclosure write abort the command the user ran.
- Reporting that tracking was enabled or disabled when `config.ini` was not updated.
- Treating `init_tracking(True)` or `comfy tracking enable` as workspace
  acceptance when this invocation already refused the disclosure.
- Replacing `config.ini` from a stale in-memory snapshot.

## Consequences

Existing anonymous opt-ins stay anonymous until the person accepts the new
disclosure. Attribution fills in only as CLI versions that implement this
record are what people run. Agent-copied prompts are not a separate source tag.

## Validation

`tests/comfy_cli/test_tracking.py` covers legacy consent, version 2, a declined
disclosure, each credential source, an unreadable credential, redaction of a
typed `workspace_id`, env opt-out, a read-only `config.ini` that must not
block another command or send a workspace id, and a failed `comfy tracking
disable` that must not report success while build and deploy can still send
the workspace.

## Revisit triggers

- `_SENSITIVE_EXACT` stops treating a user-typed `workspace_id` as identifying.
- Build or deploy credential precedence changes.
- The PostHog project enables group analytics and events should carry `$groups`
  instead of, or as well as, the property.
