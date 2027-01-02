"""``comfy setup`` — one-time wizard that gets you from zero to running.

Orchestrates existing commands with a polished UX:

1. Welcome banner (branded gradient wordmark)
2. Choose routing: local or cloud
3. Authenticate: browser OAuth or paste an API key
4. Detect coding agent and install skills
5. Verify connectivity
6. Done — show next steps

Supports both interactive (human at TTY) and non-interactive (CI, devcontainers,
scripted installs) modes::

    # Interactive (human)
    comfy setup

    # Non-interactive (CI / scripted)
    comfy setup --non-interactive --where cloud --api-key sk-...
    comfy setup -y --where local --skip-verify

After setup, agents never need ``comfy discover`` (26K tokens). The skills
teach them everything; routing and auth are already configured.
"""

from __future__ import annotations

from pathlib import Path

import typer

from comfy_cli.output import get_renderer
from comfy_cli.output import rprint as pprint


def execute(
    *,
    where: str | None = None,
    api_key: str | None = None,
    project_dir: str | None = None,
    non_interactive: bool = False,
    skip_skills: bool = False,
    skip_verify: bool = False,
) -> None:
    """Run the setup wizard — interactive or non-interactive."""
    renderer = get_renderer()
    console = renderer.console()

    from comfy_cli import where as where_module

    global_flag = where_module.get_global_flag()
    if api_key and not where and not global_flag:
        where = "cloud"

    # Validate explicit --where / global --where early (ignoring ambient COMFY_WHERE / saved config)
    if where is not None or global_flag is not None:
        try:
            decision = where_module.resolve(
                flag=where,
                global_flag=global_flag,
                env={},
                project_value=None,
            )
        except where_module.WhereUnsupportedError as e:
            raise where_module.where_error_exit(e, command="setup", supported=("local", "cloud")) from e
        except ValueError as e:
            hint = (
                None
                if isinstance(e, where_module.WhereError) and "targets" in e.details
                else "use --where local, --where cloud, or --where deployment:<id>"
            )
            raise where_module.where_error_exit(
                e,
                command="setup",
                supported=("local", "cloud"),
                hint=hint,
            ) from e
        where = decision.raw
    elif non_interactive:
        renderer.error(
            code="setup_missing_where",
            message="--non-interactive requires --where (local, cloud or deployment:<id>)",
            hint="comfy setup --non-interactive --where cloud --api-key sk-...",
        )
        raise typer.Exit(code=1)

    # ------------------------------------------------------------------
    # 1. Welcome
    # ------------------------------------------------------------------
    _print_welcome(console)

    # ------------------------------------------------------------------
    # 2. Routing — where will you run workflows?
    # ------------------------------------------------------------------
    if where is None:
        console.print()
        where = _ask_where()
        if where is None:
            raise typer.Exit(code=130)
    else:
        pprint(f"\n  [dim]Routing:[/dim] [bold cyan]{where}[/bold cyan]")

    # ------------------------------------------------------------------
    # 3. Authenticate for Cloud and deployments
    # ------------------------------------------------------------------
    if where == "cloud" or where.startswith("deployment:"):
        console.print()
        if api_key:
            ok = _auth_api_key_direct(api_key)
        elif non_interactive:
            # Non-interactive cloud without api_key — check if already authed
            ok = _check_existing_auth()
            if not ok:
                renderer.error(
                    code="setup_no_auth",
                    message="Cloud requires authentication in non-interactive mode",
                    hint="pass --api-key sk-... or run `comfy cloud login` first",
                )
                raise typer.Exit(code=1)
        else:
            ok = _do_cloud_auth(console)
        if not ok:
            raise typer.Exit(code=1)

    # Persist the routing default
    from comfy_cli import where as where_module
    from comfy_cli.config_manager import ConfigManager

    ConfigManager().set(where_module.CONFIG_KEY_WHERE_DEFAULT, where)
    pprint(f"\n  [bold green]✓[/bold green] Default routing → [bold cyan]{where}[/bold cyan]")

    # ------------------------------------------------------------------
    # 3. Project directory
    # ------------------------------------------------------------------
    console.print()
    _do_project_dir(console, project_dir=project_dir, non_interactive=non_interactive)

    # ------------------------------------------------------------------
    # 4. Enable image/video previews
    # ------------------------------------------------------------------
    console.print()
    _do_preview(console, non_interactive=non_interactive)

    # ------------------------------------------------------------------
    # 4b. Telemetry consent — the single explicit place the user decides.
    # ------------------------------------------------------------------
    console.print()
    _do_consent(console, non_interactive=non_interactive)

    # ------------------------------------------------------------------
    # 5. Detect agent + install skills
    # ------------------------------------------------------------------
    if not skip_skills:
        console.print()
        _do_skills(console)

    # ------------------------------------------------------------------
    # 6. Verify connectivity
    # ------------------------------------------------------------------
    verified = False
    if not skip_verify:
        console.print()
        # Probe the key the user just passed, not whichever credential
        # precedence happens to pick: an env credential or a live session
        # outranks a stored key, so a mistyped --api-key went untested.
        verified = _do_verify(console, where, api_key=api_key.strip() if api_key else None)

    # ------------------------------------------------------------------
    # Done
    # ------------------------------------------------------------------
    _print_done(console, where, check_failed=not skip_verify and not verified)

    # JSON envelope for agents
    renderer.emit(
        {
            "where": where,
            "skills_installed": not skip_skills,
            # True only when the check itself passed: a refused credential or
            # an unreachable target used to read as verified, because this
            # reported "the step ran", not its outcome.
            "verified": verified,
        },
        command="setup",
    )


# ======================================================================
# Step implementations
# ======================================================================


def _print_welcome(console) -> None:
    from rich.align import Align
    from rich.console import Group
    from rich.panel import Panel
    from rich.rule import Rule
    from rich.text import Text

    from comfy_cli.config_manager import ConfigManager
    from comfy_cli.output.branding import (
        _WORDMARK_ROWS,
        BRAND_ACCENT,
        BRAND_END,
        BRAND_START,
        gradient_block,
    )

    version = ConfigManager().get_cli_version()
    wordmark = gradient_block(_WORDMARK_ROWS)
    tagline = Text("setup", style=f"dim {BRAND_END}", justify="center")

    steps = Text.assemble(
        ("  1 ", f"bold {BRAND_ACCENT}"),
        ("Choose where to run\n", "white"),
        ("  2 ", f"bold {BRAND_ACCENT}"),
        ("Sign in\n", "white"),
        ("  3 ", f"bold {BRAND_ACCENT}"),
        ("Set project directory\n", "white"),
        ("  4 ", f"bold {BRAND_ACCENT}"),
        ("Enable image previews\n", "white"),
        ("  🔒 ", f"bold {BRAND_ACCENT}"),
        ("Privacy & telemetry\n", "white"),
        ("  5 ", f"bold {BRAND_ACCENT}"),
        ("Install agent skills\n", "white"),
        ("  6 ", f"bold {BRAND_ACCENT}"),
        ("Verify connection", "white"),
    )

    body = Group(
        Align.center(wordmark),
        Align.center(tagline),
        Text(""),
        Rule(style=BRAND_END),
        Text(""),
        steps,
    )

    console.print(
        Panel(
            body,
            subtitle=Text(f"comfy CLI v{version}", style="dim"),
            subtitle_align="right",
            border_style=BRAND_START,
            padding=(1, 3),
        )
    )


def _ask_where() -> str | None:
    """Ask the user: local or cloud? (interactive only)"""
    import questionary

    from comfy_cli.output.branding import BRAND_ACCENT

    pprint(f"  [bold {BRAND_ACCENT}]① Where will you run workflows?[/bold {BRAND_ACCENT}]")
    pprint()

    return questionary.select(
        "",
        choices=[
            questionary.Choice("☁  Comfy Cloud", value="cloud"),
            questionary.Choice("💻 Local ComfyUI (127.0.0.1:8188)", value="local"),
        ],
        instruction="(↑↓ to select, enter to confirm)",
    ).ask()


def _do_cloud_auth(console) -> bool:
    """Interactive: choose between browser OAuth or pasting an API key."""
    import questionary

    from comfy_cli.output.branding import BRAND_ACCENT

    pprint(f"  [bold {BRAND_ACCENT}]② Sign in to Comfy Cloud[/bold {BRAND_ACCENT}]")
    pprint()

    method = questionary.select(
        "",
        choices=[
            questionary.Choice("🌐 Sign in with browser (OAuth)", value="browser"),
            questionary.Choice("🔑 Paste an API key", value="key"),
        ],
        instruction="(↑↓ to select, enter to confirm)",
    ).ask()

    if method is None:
        return False

    if method == "key":
        import questionary

        key = questionary.password("  API key:").ask()
        if not key or not key.strip():
            pprint("  [bold red]✗[/bold red] No key provided")
            return False
        return _auth_api_key_direct(key.strip())
    else:
        return _auth_browser(console)


def _auth_api_key_direct(key: str) -> bool:
    """Store an API key directly (works for both interactive and non-interactive)."""
    from comfy_cli.auth import store
    from comfy_cli.target import CLOUD_API_KEY_PROVIDER

    if not key.strip():
        pprint("  [bold red]✗[/bold red] Empty API key")
        return False
    if any(ord(c) < 0x20 or ord(c) == 0x7F for c in key.strip()):
        # It would be stored, then fail header validation on every request.
        pprint("  [bold red]✗[/bold red] API key contains control characters (a pasted newline?) — not saved")
        return False

    try:
        store.set(CLOUD_API_KEY_PROVIDER, key.strip())
    except ValueError as e:
        pprint(f"  [bold red]✗[/bold red] {e}")
        return False

    pprint("  [bold green]✓[/bold green] API key saved")
    return True


def _check_existing_auth() -> bool:
    """Check if cloud auth is already configured (for non-interactive without api_key)."""
    from comfy_cli import where as where_module

    err = where_module.cloud_preflight()
    if err is None:
        pprint("  [bold green]✓[/bold green] Cloud auth already configured")
        return True
    return False


def _auth_browser(console) -> bool:
    """Run the OAuth browser flow (same as ``comfy cloud login``)."""
    from comfy_cli.auth import store
    from comfy_cli.cloud import CLIENT_ID, CLIENT_NAME, get_base_url, get_resource_url, get_scopes
    from comfy_cli.cloud.oauth import OAuthError, run_login

    base_url = get_base_url()
    pprint(f"  Opening browser for [bold cyan]{base_url}[/bold cyan]…")

    def _on_url(url: str) -> None:
        pprint("  [dim]If the browser doesn't open, visit:[/dim]")
        pprint(f"  [cyan]{url}[/cyan]")

    try:
        result = run_login(
            base_url=base_url,
            resource=get_resource_url(),
            scopes=get_scopes(),
            client_id=CLIENT_ID,
            client_name=CLIENT_NAME,
            open_browser=True,
            timeout_s=300.0,
            on_url_ready=_on_url,
        )
    except OAuthError as e:
        pprint(f"  [bold red]✗[/bold red] {e}")
        if e.hint:
            pprint(f"  [dim]{e.hint}[/dim]")
        return False
    except OSError:
        # A broken output stream (run_login re-raises OSError from the URL
        # callback rather than blocking the full timeout on a dead terminal).
        # In this interactive wizard the session is already unusable — degrade
        # to a failed sign-in instead of an unhandled traceback.
        return False

    from comfy_cli import locking
    from comfy_cli.cloud import partner_token

    with locking.file_lock(store.lock_path()):
        replaced_record = store.get_partner_node_token()
        store.save_cloud_session(
            base_url=result.base_url,
            resource=result.resource,
            client_id=result.client_id,
            scope=result.scope,
            access_token=result.tokens.access_token,
            refresh_token=result.tokens.refresh_token,
            token_type=result.tokens.token_type,
            expires_at=result.tokens.expires_at,
        )

    partner_token.warn_if_replaced_token_kept(get_renderer(), partner_token.revoke_replaced(replaced_record))
    pprint("  [bold green]✓[/bold green] Signed in to Comfy Cloud")
    return True


def _do_project_dir(console, *, project_dir: str | None = None, non_interactive: bool = False) -> None:
    """Ask the user for a project directory and create the folder structure."""
    from comfy_cli.config_manager import ConfigManager
    from comfy_cli.constants import CONFIG_KEY_DEFAULT_PROJECT_DIR
    from comfy_cli.output.branding import BRAND_ACCENT

    pprint(f"  [bold {BRAND_ACCENT}]③ Project directory[/bold {BRAND_ACCENT}]")
    pprint()

    # Check if already configured
    existing = ConfigManager().get(CONFIG_KEY_DEFAULT_PROJECT_DIR)
    if existing and Path(existing).is_dir() and project_dir is None:
        pprint(f"  [bold green]✓[/bold green] Project directory: [bold cyan]{existing}[/bold cyan]")
        return

    default_dir = str(Path.home() / "comfy-projects")

    if project_dir:
        chosen = project_dir
    elif non_interactive:
        chosen = default_dir
    else:
        import questionary

        pprint("  [dim]This is where workflows, inputs, and outputs are stored.[/dim]")
        pprint()
        chosen = questionary.text(
            "  Project directory:",
            default=default_dir,
        ).ask()
        if chosen is None:
            chosen = default_dir

    chosen = str(Path(chosen).expanduser().resolve())
    project = Path(chosen)

    # Create folder structure
    for subdir in ("workflows", "inputs", "outputs"):
        (project / subdir).mkdir(parents=True, exist_ok=True)

    ConfigManager().set(CONFIG_KEY_DEFAULT_PROJECT_DIR, chosen)
    pprint(f"  [bold green]✓[/bold green] Project directory: [bold cyan]{chosen}[/bold cyan]")
    pprint("  [dim]  Created: workflows/ · inputs/ · outputs/[/dim]")


def _do_preview(console, *, non_interactive: bool = False) -> None:
    """Install term-image for inline image/video previews in the terminal."""
    from comfy_cli.output.branding import BRAND_ACCENT

    pprint(f"  [bold {BRAND_ACCENT}]🖼  Terminal image previews[/bold {BRAND_ACCENT}]")
    pprint()

    # Check if already installed (presence check only — don't import the module)
    import importlib.util

    if importlib.util.find_spec("term_image") is not None:
        pprint("  [bold green]✓[/bold green] term-image already installed — previews enabled")
        return

    # Ask user (or auto-install in non-interactive mode)
    if non_interactive:
        want = True
    else:
        import questionary

        want = questionary.confirm(
            "  Install term-image for inline image/video previews?",
            default=True,
        ).ask()

    if not want:
        pprint("  [dim]Skipped — you can install later with: pip install term-image[/dim]")
        return

    # Install via pip
    import subprocess
    import sys

    pprint("  Installing term-image…")
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-m", "pip", "install", "term-image>=0.7,<0.8"],
        capture_output=True,
        text=True,
    )
    if result.returncode == 0:
        pprint("  [bold green]✓[/bold green] Installed — image previews enabled")
        pprint("  [dim]  Images will render inline after downloads (Kitty/iTerm2/half-blocks)[/dim]")
    else:
        pprint("  [dim yellow]⚠[/dim yellow] Install failed — previews will be skipped")
        pprint(f"  [dim]{result.stderr.strip()[:200]}[/dim]")


def _do_consent(console, *, non_interactive: bool = False) -> None:
    """Ask for (or report) telemetry consent — the one explicit decision point.

    Precedence: a hard env opt-out wins and is never overridden; an already
    recorded choice is reported, not re-asked; non-interactive runs leave the
    flag UNSET so a later interactive session still gets the chance to decide.
    """
    from comfy_cli import constants, tracking
    from comfy_cli.config_manager import ConfigManager
    from comfy_cli.output.branding import BRAND_ACCENT

    pprint(f"  [bold {BRAND_ACCENT}]🔒 Privacy & telemetry[/bold {BRAND_ACCENT}]")
    pprint()

    if tracking._telemetry_disabled_by_env():
        pprint("  [bold green]✓[/bold green] Telemetry disabled via environment (DO_NOT_TRACK)")
        return

    config = ConfigManager()
    existing = config.get_bool(constants.CONFIG_KEY_ENABLE_TRACKING)
    if existing is not None:
        if existing and tracking.workspace_disclosure_pending(config):
            pprint("  [bold green]✓[/bold green] Telemetry already enabled")
            pprint(f"  [dim]  {tracking.WORKSPACE_ANALYTICS_CLAUSE}[/dim]")
            if non_interactive:
                pprint("  [dim]  Workspace id stays off until you accept that: comfy tracking enable[/dim]")
                return
            import questionary

            agree = bool(questionary.confirm(f"  {tracking.WORKSPACE_DISCLOSURE_PROMPT}", default=False).ask())
            tracking.record_workspace_disclosure(agree, config)
            if agree:
                pprint("  [bold green]✓[/bold green] Workspace id will be included on build and deploy events")
            else:
                pprint("  [dim]Workspace id stays off. Include it later: comfy tracking enable[/dim]")
            return
        state = "enabled" if existing else "disabled"
        pprint(f"  [bold green]✓[/bold green] Telemetry already {state}")
        pprint("  [dim]  Change anytime: comfy tracking enable | disable[/dim]")
        return

    pprint(f"  [dim]Usage data helps improve Comfy CLI. {tracking.WORKSPACE_ANALYTICS_CLAUSE}[/dim]")
    pprint()

    if non_interactive:
        # No human to ask — leave the flag unset (don't silently opt in or out);
        # a later interactive run will prompt via the global consent path.
        pprint("  [dim]Skipped (non-interactive). Opt in anytime: comfy tracking enable[/dim]")
        return

    import questionary

    agree = bool(
        questionary.confirm(
            f"  Share usage data to help improve Comfy CLI? {tracking.WORKSPACE_ANALYTICS_CLAUSE}",
            default=True,
        ).ask()
    )
    # The question includes the workspace clause, so the answer is both choices.
    # A later handler in this invocation must see the refusal rather than infer
    # it from tracking being turned on.
    tracking.apply_consent(tracking.ConsentResult(tracking=agree, workspace=agree), config)
    if agree:
        pprint("  [bold green]✓[/bold green] Thanks! Enabled — disable anytime: comfy tracking disable")
    else:
        pprint("  [dim]No problem — telemetry stays off. Enable later: comfy tracking enable[/dim]")


def _do_skills(console) -> None:
    """Detect agent hosts and install skills."""
    from comfy_cli.output.branding import BRAND_ACCENT
    from comfy_cli.skills import TargetKind, install

    pprint(f"  [bold {BRAND_ACCENT}]⑤ Install agent skills[/bold {BRAND_ACCENT}]")
    pprint()

    # Detect which agent targets exist
    home = Path.home()
    detected: list[TargetKind] = []
    labels: list[str] = []

    if (home / ".claude").is_dir():
        detected.append("claude-code")
        labels.append("Claude Code")
    if (home / ".cursor").is_dir():
        detected.append("cursor")
        labels.append("Cursor")
    from comfy_cli.skills import codex_home

    if codex_home().is_dir():
        # Codex reads its global instructions from $CODEX_HOME/AGENTS.md
        # (default ~/.codex/AGENTS.md).
        detected.append("codex")
        labels.append("Codex")

    # AGENTS.md is always an option
    detected.append("agents-md")
    labels.append("AGENTS.md")

    if labels:
        pprint(f"  Detected: [bold cyan]{' · '.join(labels)}[/bold cyan]")
    pprint()

    # Install all skills to all detected targets
    results = install(scope="user", targets=detected if detected else None)

    wrote = [r for r in results if r.action == "wrote"]
    skipped = [r for r in results if r.action == "skipped"]

    # Show installed skills (deduplicated by skill name)
    installed_skills = sorted(set(r.skill for r in wrote))
    for skill_name in installed_skills:
        pprint(f"  [bold green]✓[/bold green] [cyan]{skill_name}[/cyan]")

    skill_count = len(installed_skills)
    target_names = sorted(set(r.kind for r in wrote))
    target_str = " + ".join(_pretty_target(t) for t in target_names)

    pprint()
    pprint(f"  [dim]{skill_count} skills → {target_str}[/dim]")

    if skipped:
        for r in skipped[:3]:
            pprint(f"  [dim yellow]⚠ skipped {r.skill}/{r.kind}: {r.reason}[/dim yellow]")


def _pretty_target(kind: str) -> str:
    if kind == "codex":
        from comfy_cli.skills import codex_home

        dest = codex_home() / "AGENTS.md"
        return "~/.codex/AGENTS.md" if dest == Path.home() / ".codex" / "AGENTS.md" else str(dest)
    return {
        "claude-code": ".claude/skills/",
        "cursor": ".cursor/rules/",
        "agents-md": "AGENTS.md",
        "codex": "~/.codex/AGENTS.md",
    }.get(kind, kind)


def _do_verify(console, where: str, *, api_key: str | None = None) -> bool:
    """Quick connectivity check. Returns True only if the check passed."""
    from comfy_cli.output.branding import BRAND_ACCENT

    pprint(f"  [bold {BRAND_ACCENT}]⑥ Verify connection[/bold {BRAND_ACCENT}]")
    pprint()

    if where.startswith("deployment:"):
        from comfy_cli.cql.loader import load_deployment_catalog
        from comfy_cli.deploy_api_errors import DeployAPIError

        try:
            catalog = load_deployment_catalog(where.partition(":")[2])
        except DeployAPIError as exc:
            pprint(f"  [bold red]✗[/bold red] Deployment verification failed ({exc.code})")
            return False
        pprint(f"  [bold green]✓[/bold green] Deployment reachable, Release catalogue {catalog.coverage}")
        return True
    if where == "cloud":
        return _verify_cloud(console, api_key=api_key)
    return _verify_local(console)


def _verify_cloud(console, *, api_key: str | None = None) -> bool:
    """Check cloud auth + count available nodes. True only if Cloud accepted the credential.

    With ``api_key`` the probe sends that key, and setup says so when another
    credential (env var or signed-in session) will be used ahead of it.
    """
    import dataclasses

    from comfy_cli.comfy_client import Client, CloudProjectRefused, HTTPError, Unauthenticated
    from comfy_cli.command._cloud_errors import insufficient_scope_error
    from comfy_cli.output.sanitize import sanitize_markup
    from comfy_cli.target import resolve_target

    try:
        target = resolve_target(where="cloud")
        if api_key:
            if target.api_key != api_key:
                _warn_outranked_key(target)
            target = dataclasses.replace(target, api_key=api_key, auth_token=None)
        client = Client(target)
        # A made-up job id: an accepted credential gets "missing", which
        # get_job_status returns rather than raises.
        client.get_job_status("00000000-0000-0000-0000-000000000000")
        pprint("  [bold green]✓[/bold green] Cloud reachable")
    except Unauthenticated:
        pprint("  [bold red]✗[/bold red] Not authenticated — run [cyan]comfy cloud login[/cyan]")
        return False
    except CloudProjectRefused as exc:
        # Before HTTPError, which it subclasses: a 404/400 on the selected
        # project is a refusal, not "reachable", and a 403 on it is about the
        # project, not the credential.
        from comfy_cli.command._cloud_errors import cloud_project_refused_error

        err = cloud_project_refused_error(exc.project_id, exc.reason, exc.server_message, {"status": exc.status})
        pprint(f"  [bold red]✗[/bold red] {sanitize_markup(err['message'])} — {sanitize_markup(err['hint'])}")
        return False
    except HTTPError as exc:
        if exc.status == 401:
            # A stored-but-refused key used to print "Cloud reachable" here,
            # so a mistyped or revoked key passed setup silently.
            pprint(
                "  [bold red]✗[/bold red] Comfy Cloud refused the credential (401) — "
                "check the API key, or run [cyan]comfy cloud login[/cyan]"
            )
            return False
        if exc.status == 403:
            # A 403 is not a bad key: a missing OAuth scope, a plan or a
            # workspace limit answer the same status. Say what Cloud said.
            scope = insufficient_scope_error(403, exc.body, {"WWW-Authenticate": list(exc.www_authenticate)})
            if scope is not None:
                pprint(f"  [bold red]✗[/bold red] {scope['message']} — {scope['hint']}")
            else:
                reason = sanitize_markup(_refusal_reason(exc)[:200]) or "no reason given"
                pprint(f"  [bold red]✗[/bold red] Comfy Cloud refused access (403): {reason}")
            return False
        # Nothing else shows the credential was accepted: 429 and 5xx after
        # retries, a refused redirect, 402, 407. Do not report "reachable".
        pprint(
            f"  [bold red]✗[/bold red] Cloud verification failed (HTTP {exc.status}) — try [cyan]comfy setup[/cyan] again"
        )
        return False
    except Exception as exc:  # noqa: BLE001
        pprint(f"  [bold red]✗[/bold red] Could not verify Comfy Cloud ({_failure_detail(exc)})")
        return False

    # Count nodes
    try:
        import json
        import subprocess
        import sys

        env = None
        if api_key:
            import os

            # Count with the key just checked: an env API key outranks the
            # session and the stored key, and the bearer var outranks it.
            env = {k: v for k, v in os.environ.items() if k != "COMFY_CLOUD_AUTH_TOKEN"}
            env["COMFY_CLOUD_API_KEY"] = api_key
        result = subprocess.run(
            [sys.executable, "-m", "comfy_cli", "--where", "cloud", "--json", "nodes", "ls", "--limit", "1"],
            capture_output=True,
            text=True,
            timeout=15,
            env=env,
        )
        if result.returncode == 0:
            data = json.loads(result.stdout)
            total = data.get("data", {}).get("total", "?")
            pprint(f"  [bold green]✓[/bold green] {total} nodes available")
    except Exception:
        pass
    return True


def _refusal_reason(exc) -> str:
    """Cloud's reason for a refusal: the JSON body's message, else the status text."""
    import json

    try:
        body = json.loads(exc.body) if exc.body else None
    except (ValueError, RecursionError):
        body = None
    if isinstance(body, dict):
        err = body.get("error")
        for candidate in (err.get("message") if isinstance(err, dict) else err, body.get("message")):
            if isinstance(candidate, str) and candidate.strip():
                return candidate.strip()
    return exc.message or ""


def _failure_detail(exc: Exception) -> str:
    """What to print for a non-HTTP verify failure, never the raw exception text.

    A local config error (a malformed project id, an unsafe COMFY_CLOUD_URL) is
    a ``click`` exception whose message is the fix, so it is kept. Anything
    else may quote a request header: an API key with a control character fails
    header validation with a ``ValueError`` that repeats the key.
    """
    import click
    import typer

    from comfy_cli.comfy_client import _redact
    from comfy_cli.output.sanitize import sanitize_markup

    # typer vendors its own click, so its BadParameter is not a click.ClickException.
    if isinstance(exc, (click.ClickException, typer.BadParameter)):
        detail = sanitize_markup(_redact(exc.format_message())[:200])
        return f"{type(exc).__name__}: {detail}" if detail else type(exc).__name__
    if isinstance(exc, ValueError) and "header" in str(exc).lower():
        return "the API key or a request header contains invalid characters"
    return type(exc).__name__


def _warn_outranked_key(target) -> None:
    """Say which credential later commands will use instead of the key just saved."""
    from comfy_cli.credentials import resolve_cloud_credential

    try:
        cred = resolve_cloud_credential(purpose="cloud", base_url=target.base_url, refresh=False, allow_clear=False)
    except Exception:  # noqa: BLE001 — a warning must never fail setup
        cred = None
    source = cred.source if cred is not None else ""
    if source.startswith("env:"):
        who, fix = f"the {source[4:]} env var", f"unset {source[4:]}"
    elif source == "session":
        who, fix = "your signed-in session", "run [cyan]comfy cloud logout[/cyan]"
    else:
        who, fix = "another credential", "run [cyan]comfy cloud whoami[/cyan] to see which"
    pprint(f"  [yellow]⚠[/yellow] Checking the key you passed, but commands will use {who} ahead of it — {fix}")


def _verify_local(console) -> bool:
    """Check if local ComfyUI server is running."""
    from comfy_cli.config_manager import ConfigManager
    from comfy_cli.env_checker import _bracket_host, check_comfy_server_running
    from comfy_cli.local_address import resolve_local_host_port

    host, port = resolve_local_host_port(None, None, background=ConfigManager().background)
    if check_comfy_server_running(port, host):
        pprint(f"  [bold green]✓[/bold green] Local server running on [cyan]{_bracket_host(host)}:{port}[/cyan]")
        return True
    pprint("  [dim yellow]⚠[/dim yellow] Local server not running")
    pprint("  [dim]  Start it with: [cyan]comfy launch[/cyan][/dim]")
    return False


def _print_done(console, where: str, *, check_failed: bool = False) -> None:
    """Final screen with next steps; says so when the connection check failed."""
    from rich.console import Group
    from rich.panel import Panel
    from rich.rule import Rule
    from rich.text import Text

    from comfy_cli.output.branding import (
        BRAND_ACCENT,
        BRAND_END,
        BRAND_START,
        gradient_text,
    )

    console.print()

    if check_failed:
        header = Text("Setup saved, but the connection check failed (see above)", style="bold yellow")
    else:
        header = gradient_text("You're all set!", bold=True)

    if where == "cloud" or where.startswith("deployment:"):
        next_steps = Text.assemble(
            ("  comfy run --workflow my.json", "bold white"),
            (f"     submit to {where}\n", "dim"),
            ("  comfy nodes show KSampler", "bold white"),
            ("      inspect any node\n", "dim"),
            ("  comfy jobs ls", "bold white"),
            ("                    track your jobs\n", "dim"),
            ("  comfy upload photo.png", "bold white"),
            ("           upload assets\n", "dim"),
        )
    else:
        next_steps = Text.assemble(
            ("  comfy launch", "bold white"),
            ("                    start the server\n", "dim"),
            ("  comfy run --workflow my.json", "bold white"),
            ("     submit a workflow\n", "dim"),
            ("  comfy nodes show KSampler", "bold white"),
            ("      inspect any node\n", "dim"),
        )

    body = Group(
        header,
        Text(""),
        Rule(style=BRAND_END),
        Text(""),
        Text("Next steps", style=f"bold {BRAND_ACCENT}"),
        next_steps,
    )

    console.print(
        Panel(
            body,
            border_style=BRAND_START,
            padding=(1, 3),
        )
    )
