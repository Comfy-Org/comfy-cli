# ADR-MODEL-SEARCH-0027: Search Public Model Sites Without a Token

Date: 2026-12-29

## Status

Proposed

Relation: Builds on
[ADR-BUILD-VALIDATION-0015](BUILD-VALIDATION-0015-let-validate-remote-ask-model-hosts-for-a-hash.md),
which already lets the CLI contact public model hosts with no credential; this
record adds a second reason to contact them (search) and keeps 0015's rules as
they are. Relates to
[ADR-ROUTING-0025](ROUTING-0025-target-deployments-through-where.md): external
search has no target, so it refuses a target named on the command instead of
ignoring it. Routing precedence in 0025 is unchanged.

## Context

`comfy models search` only searched models a target already has. An agent asked
for "a pixel-art LoRA for SDXL" had no CLI path to find one it could then
install with `comfy model download --url`. Civitai and Hugging Face both expose
public search APIs that need no token.

Measured on 2026-12-29 (25 Civitai LoRA hits across five style queries):
Civitai has no public v2 search, so v1 is the only API; 11 of 25 Civitai
downloads answer 401 without a Civitai token and nothing in the search response
predicts which; the two sites spell base models differently (`SDXL 1.0` vs
`stabilityai/stable-diffusion-xl-base-1.0`).

## Decision

- `comfy models search --source civitai|hf|external` reads the public search
  APIs of `civitai.com` and `huggingface.co` with no credential. `installed`
  stays the default, so no existing call changes.
- Each site sits behind one `ExternalSearchProvider` (a `search()` that returns
  `ExternalModelHit` rows). A new site is a new provider class, not a new row
  shape.
- `ExternalModelHit` is the row contract. `download_url` is what
  `comfy model download --url` accepts. `base_family` is a normalized name, and
  `--base` filters on it, not on the site's own spelling.
- `needs_token` is tri-state: `true` the probe got 401/403, `false` it got a
  2xx or 3xx (redirects are not followed), `null` not checked or any other
  outcome (404, 429, 5xx, timeout). Only `--check-access`
  sets it, by one unauthenticated HEAD request per row, and only to hosts in
  `_PROBE_HOSTS` (`civitai.com`, `huggingface.co`, and their subdomains) over
  HTTPS. Any other host in
  a site's response is left `null` rather than probed.
- One site failing returns the other's rows with `source_errors`; all requested
  sites failing is `external_search_failed`.
- External search has no target. `--where` named on this command with an
  external `--source` is refused as `invalid_argument` before any request. A
  target inherited from `comfy --where`, `COMFY_WHERE` or config is a default,
  not a request, and is ignored. `--host` / `--port` only address a local
  ComfyUI and are ignored: comfy-mcp appends them to every target-aware
  subcommand when a remote ComfyUI is configured, so refusing them would break
  external search for those users.
- Typed search text is not sent to telemetry: `text` is in the tracking
  redaction list, so `command_*` events carry `<redacted>`.

## Alternatives considered

- **Search through Comfy's own backend.** Would hide the sites behind one
  endpoint and could hold a token, but no such endpoint exists and the CLI would
  wait on a backend release to ship search. Rejected for now; see revisit
  triggers.
- **Send a Civitai token on search and probes.** Would turn most `null` and
  `true` rows into installable ones, but puts a credential on a read that needs
  none and on HEAD requests the user never asked to authenticate. Rejected: the
  download step already takes a token where one is needed.
- **Probe every row by default.** Rejected: one request per row on every search
  is slow and contacts the sites more than a search needs. `--check-access` is
  opt-in.
- **Ignore `--where` silently.** Rejected: an agent that passed `--where cloud`
  would read local-machine-to-internet results as a cloud answer.
- **Refuse `--host` / `--port` too.** Rejected: they name a local address, not
  a target choice, and comfy-mcp forwards them on every target-aware call.

## What we reject

- Probing or fetching any host outside `_PROBE_HOSTS` from search.
- Attaching any credential to search requests or access probes.
- Shipping search text in tracking properties; search terms reach analytics
  only through `knowledge.log_query`, if at all.
- A per-site row shape in machine output.

## Consequences

### Positive

- Agents can find a model they do not have and install it in two commands.
- Rows from both sites compare directly, including base family.

### Negative

- The CLI now depends on two third-party APIs whose shape can change; a changed
  page shape shows up as a `source_errors` entry, not as zero results.
- Without `--check-access`, a row may need a token the agent does not hold.

### Known limits

- `needs_token: false` means the HEAD probe was not refused, not that the
  download will succeed; a site can gate the GET differently.
- Hugging Face results are repos, so the picked file is a heuristic (root,
  unsharded, not a companion such as a VAE or text encoder).
- `total` is a lower bound; neither site gives a reliable total for the query.

## Validation

`tests/comfy_cli/command/models/test_external_search.py` covers: both providers
merge and drop NSFW; one provider down keeps the other; `--base` filters on the
normalized family; probes go only to allowed HTTPS hosts and stop at a
deadline; `needs_token` is set only on a clear status; a named `--where` is
refused with no request made, while forwarded `--host` / `--port` still search; `external_search_failed`
is registered. `tests/comfy_cli/test_tracking.py` covers `text` redaction.

## Revisit triggers

- Comfy ships a backend search or model-index endpoint: move providers behind it.
- A third site is requested: add a provider and confirm the row contract holds.
- More than half of `needs_token: true` rows across a week of use: reconsider an
  opt-in token for probes.
- Either site's search API returns a changed shape in two releases running.

## Notes

Pull request: https://github.com/Comfy-Org/comfy-cli/pull/1404
