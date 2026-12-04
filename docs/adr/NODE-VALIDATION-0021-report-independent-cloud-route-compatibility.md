# ADR-NODE-VALIDATION-0021: Report independent Cloud route compatibility

Date: 2026-12-04

## Status

Proposed

## Context

The Local Agent stages custom nodes before installation. Registry package
validation and Cloud's custom-node preflight answer separate questions.
[CLI #1238](https://github.com/Comfy-Org/comfy-cli/issues/1238) calls for an
advisory result for the authoring funnel.

## Decision

From the staged package directory, run:

```shell
comfy node check-compatibility --routeguard /absolute/path/to/routeguard
```

The command writes one JSON object to stdout and exits 0 when it emits a result.
A caller must read the fields independently. Each verdict is one of `passed`,
`failed`, or `unknown`.

```json
{"schema_version":1,"local_validation":"passed","cloud_compatibility":"failed","cloud_check":"routeguard"}
```

- `local_validation` uses the publishing validator's metadata and Ruff checks.
  A publishing validation rejection is `failed`. An unavailable or incomplete
  Ruff check is `unknown`. The existing `comfy node validate` and Local install
  retain their current behavior.
- `cloud_compatibility` covers RouteGuard's scan of the staged bytes. A violation
  is `failed`. A complete scan with no warnings or violations is `passed`.
  Warnings alone leave authentication unresolved and return `unknown`.
  An omitted tool, scanner failure, timeout, or unusable report is `unknown`.
  Treat the result as advisory for Local installation.

Provision the host-specific RouteGuard executable from a trusted Cloud source
revision outside the staged directory. The caller owns provisioning and pin
verification. The CLI performs no download or publication.

Cloud review runs the same deterministic routing gate and applies any Cloud
overlay before scanning. The local check evaluates the exact bytes supplied.
Cloud admission, overlay application, Python security review, dependency
resolution, import and runtime execution require separate evidence. Treat those
outcomes as unknown for a staged pack.

The optional report contains no source, paths, package identifiers, or raw
diagnostics. Consumers should record only the derived status, check and schema
version from stdout. Diagnostics on stderr are for people inspecting the CLI.

## Validation

```shell
TEST_CLOUD_ROUTEGUARD=/absolute/path/to/routeguard pytest tests/comfy_cli/command/nodes/test_compatibility.py
```

The cases exercise a locally valid pack with an unprefixed core route, the same
pack using the Cloud-compatible helper, and an unresolved authentication warning.
