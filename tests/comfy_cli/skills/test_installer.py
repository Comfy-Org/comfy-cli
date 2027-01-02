"""Tests for the multi-skill installer (no MCP needed)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from typer.testing import CliRunner

from comfy_cli import knowledge
from comfy_cli.caller import Caller
from comfy_cli.output.renderer import OutputMode, Renderer, reset_renderer_for_testing, set_renderer
from comfy_cli.skills import (
    RETIRED_SKILLS,
    bundled_skill_names,
    default_skill_names,
    frontmatter_description,
    install,
    plan_install,
    prune_retired,
    readable_skill_names,
    reference_skill_names,
    skill_content,
    uninstall,
)
from comfy_cli.skills.command import app

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def _force_json_renderer():
    """Pin the renderer to JSON so tests can read envelopes off stdout."""
    r = Renderer.resolve(
        is_stdout_tty=False,
        env={},
        caller=Caller(kind="user", agentic=False, source_env=None),
        json_flag=True,
    )
    r.mode = OutputMode.JSON
    set_renderer(r)
    return r


# ---------------------------------------------------------------------------
# Bundled skill inventory
# ---------------------------------------------------------------------------


def test_bundles_expected_skills():
    names = bundled_skill_names()
    assert "comfy" in names
    assert "comfy-debug" in names
    assert "comfy-relay" in names
    assert "comfy-director" in names
    assert "comfy-build" in names
    assert "comfy-deploy" in names
    assert "comfy-run-on-cloud" in names


def test_bundled_skills_have_required_frontmatter():
    for name in readable_skill_names():
        text = skill_content(name)
        assert text.startswith("---\n"), f"{name}: missing frontmatter"
        assert f"name: {name}" in text, f"{name}: frontmatter name doesn't match"
        assert "description:" in text, f"{name}: frontmatter missing description"


# ---------------------------------------------------------------------------
# Reference skills: resolvable by `show`, never written by `install`
# ---------------------------------------------------------------------------


def test_reference_skills_are_readable():
    """`comfy skills show <reference>` is the only way to reach the material."""
    for name in reference_skill_names():
        assert skill_content(name).strip(), f"{name}: resolved to empty content"


def test_a_default_install_writes_no_reference_skill(tmp_path: Path):
    """The whole point of the split.

    A reference skill written to a target would sit in every agent's context on
    every task — the cost this mechanism exists to avoid. This is the default
    set, not an absolute bar: an explicit `skills=[<name>]` or a path token does
    install one, and `test_uninstalling_a_reference_skill_by_name_is_accepted`
    covers taking it back off. Checked across all three targets rather than one,
    because each is written by a different code path.
    """
    results = install(scope="project", project_root=tmp_path)
    written = {r.skill for r in results}
    leaked = written & set(reference_skill_names())
    assert not leaked, f"reference skills must not be installed, but install wrote: {sorted(leaked)}"

    for name in reference_skill_names():
        assert not (tmp_path / f".claude/skills/{name}/SKILL.md").exists()
        assert not (tmp_path / f".cursor/rules/{name}.mdc").exists()
    agents = (tmp_path / "AGENTS.md").read_text(encoding="utf-8")
    for name in reference_skill_names():
        assert f"<!-- {name}:start -->" not in agents


def test_reference_skills_are_not_in_the_default_install_set():
    """`default_skill_names()` is what install, uninstall, status and prune all
    walk, so keeping reference skills out of it is what makes them uninstallable
    by construction rather than by four separate filters."""
    assert set(default_skill_names()).isdisjoint(reference_skill_names())


def test_reference_skills_are_disjoint_from_retired():
    """A name in both would be pruned from disk while still being served by
    `show` — two subsystems disagreeing about whether it exists."""
    assert set(RETIRED_SKILLS).isdisjoint(reference_skill_names())


def test_every_reference_skill_is_cited_by_an_installed_skill():
    """A reference skill nobody names is unreachable.

    Only installed skills reach an agent's context, so the citation has to come
    from one of those — a reference skill citing another would be a chain whose
    first link nothing pulls.
    """
    corpus = "\n".join(skill_content(name) for name in bundled_skill_names())
    for name in reference_skill_names():
        assert name in corpus, f"{name} is never cited by an installed skill, so nothing would load it"


def test_installing_a_reference_skill_by_name_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Refused with the command that does work, rather than silently accepted.

    An agent that reaches for `--skill <reference>` has the right intent and the
    wrong verb, so the refusal has to name `show` or it just looks like the
    material is unavailable.

    `install_cmd` takes its project root from `Path.cwd()`, which `CliRunner`
    does not change, so the chdir is what makes the containment assertion mean
    anything: without it a regression writes into the checkout being tested.
    """
    monkeypatch.chdir(tmp_path)
    (tmp_path / "AGENTS.md").touch()
    target = reference_skill_names()[0]
    runner = CliRunner()
    result = runner.invoke(app, ["install", "--scope", "project", "--skill", target], catch_exceptions=False)

    assert result.exit_code != 0
    # Rich wraps the refusal inside a bordered panel, so the message is only a
    # contiguous string once the borders and wrap points are collapsed away.
    # The colour codes have to go with them: under a colour-enabled terminal the
    # border carries its own escapes, which survive collapsing whitespace and
    # land mid-phrase at exactly the wrap point this assertion spans.
    flattened = " ".join(_ANSI_RE.sub("", result.output).replace("│", " ").split())
    assert f"comfy skills show {target}" in flattened, result.output
    assert not (tmp_path / f".claude/skills/{target}").exists()
    assert not (tmp_path / f".cursor/rules/{target}.mdc").exists()
    assert f"<!-- {target}:start -->" not in (tmp_path / "AGENTS.md").read_text(encoding="utf-8")


def test_uninstalling_a_reference_skill_by_name_is_accepted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """The install-side refusal must not strand what an explicit install put down.

    A reference skill only reaches disk when something asked for it by path or
    through `install()`, and a bare `uninstall` walks `default_skill_names()`,
    which excludes it — so naming it is the only route left. Refusing the name on
    both verbs would leave the file there permanently.
    """
    monkeypatch.chdir(tmp_path)
    name = reference_skill_names()[0]
    install(scope="project", project_root=tmp_path, skills=[name], targets=["claude-code"])
    installed = tmp_path / ".claude" / "skills" / name / "SKILL.md"
    assert installed.exists(), "an explicit install() should have written the reference skill"

    runner = CliRunner()
    result = runner.invoke(app, ["uninstall", "--scope", "project", "--skill", name], catch_exceptions=False)

    assert result.exit_code == 0, result.output
    assert not installed.exists()


def test_comfy_skill_content_has_required_sections():
    text = skill_content("comfy").lower()
    assert "comfy --json discover" in text
    assert "routing" in text or "--where" in text
    assert "nodes ls" in text  # the node introspection surface
    assert "envelope" in text  # the section that documents the output contract


def test_comfy_debug_skill_covers_common_error_codes():
    text = skill_content("comfy-debug")
    for code in ("server_not_running", "cloud_not_configured", "workflow_not_api_format", "prompt_rejected"):
        assert code in text, f"comfy-debug skill should mention {code}"


def test_custom_node_skill_snapshot_keeps_runtime_contract():
    """The product-loaded artifact is a router, not the authoring manual."""
    router = skill_content("comfy-custom-nodes")
    assert "knowledge authoring invocation" in router
    assert "knowledge authoring troubleshooting" in router
    assert "io.ComfyNode" not in router
    # The router grows with the class count — it lists one command and one packaged
    # fallback per retrieval class — so a flat byte cap goes stale and the next class
    # gets paid for by squeezing the prose. Bound the fixed prose and the per-class
    # cost separately instead. Tighter than a flat 2500 at the six classes this
    # started with; it still has to stay far under `before_body // 3` below.
    assert len(router.encode()) < 1300 + 160 * len(knowledge.AUTHORING_CLASSES)

    corpus = "\n".join(skill_content(name) for name in reference_skill_names())
    for needle in (
        "V1 is legacy but supported",
        "SEARCH_REQUIRED",
        "SEARCH_OPTIONAL",
        "SEARCH_AVOID",
        "reference fidelity is unverified",
        "Cloud-incompatible",
        "filesystem presence is never proof",
        "Do not promise hot reload",
        "comfy node publish --token",
        "WEB_DIRECTORY",
        "node_replacement",
        "Never put credentials in widget values",
        "object_info_stale",
        "never compares equal to itself",
    ):
        assert needle in corpus


def test_custom_node_validation_names_what_to_refresh():
    """A bare "restart ComfyUI and refresh" reads as "reload the browser tab"
    or "run `comfy nodes refresh`"; neither re-reads `/object_info`."""
    text = " ".join(skill_content("comfy-custom-nodes-validation").split())
    assert not re.search(r"(?i)restart(ed)?,? (comfyui )?(and )?refresh\b", text)
    assert not re.search(r"(?i)(refresh|reload)(ing)? (the |your )?(comfyui )?(browser|page|tab)\b", text)
    assert "restart ComfyUI and re-run that command" in text
    assert "`comfy nodes refresh` re-pulls annotations, not `/object_info`" in text
    assert "browser reload changes neither" in text


def test_custom_node_search_routes_have_positive_and_negative_controls():
    """A search cue without an avoid control teaches indiscriminate search."""
    text = skill_content("comfy-custom-nodes-search")
    for route in ("SEARCH_REQUIRED", "SEARCH_OPTIONAL", "SEARCH_AVOID"):
        assert route in text
    assert "self-contained" in text
    assert "untrusted" in text


def test_custom_node_caching_fallback_states_the_silent_failure_mode():
    """The two facts an author cannot read off their own node's source.

    A signature that raises is swallowed into a NaN, so the symptom is endless
    recomputation and never a crash — saying "crash" sends the author looking
    for a traceback that is never emitted. And `rawLink` is the one input mode
    where a linked input is not `None`, so a flat "every linked input is None"
    is the wrong contract for it.
    """
    text = " ".join(skill_content("comfy-custom-nodes-caching").split())
    assert "never compares equal to itself" in text
    assert "recomputes every run" in text
    assert not re.search(r"(?i)\bis (therefore )?a crash\b", text)
    assert "rawLink" in text
    assert "every ancestor's signature" in text


def test_custom_node_caching_fallback_names_the_hiddens_that_are_not_populated():
    """The signature pass is not an execution pass, so most hiddens are empty.

    `IsChangedCache.get` calls `get_input_data(node["inputs"], class_def, node_id, None)`
    with no `dynprompt` and no `extra_data`, so `PROMPT` is `{}` and `DYNPROMPT`,
    `EXTRA_PNGINFO`, `EXECUTION_LIST` and the auth-token hiddens are `None`. Only
    `UNIQUE_ID` is real. An author told "hidden inputs are real" fingerprints a
    constant and ships the stale-output bug this slice exists to prevent.
    """
    text = " ".join(skill_content("comfy-custom-nodes-caching").split())
    assert "UNIQUE_ID" in text
    assert "`PROMPT` arrives as `{}`" in text
    assert not re.search(r"(?i)hidden inputs are real", text)


def test_custom_node_caching_fallback_qualifies_size_and_mtime_with_a_digest():
    """Size plus mtime misses a same-size in-place rewrite; core hashes contents."""
    text = " ".join(skill_content("comfy-custom-nodes-caching").split())
    assert "content digest" in text
    assert "LoadImage" in text


def test_custom_node_caching_fallback_states_what_to_hashable_accepts():
    """`to_hashable` takes scalars, Mapping and Sequence; anything else is a sentinel."""
    text = " ".join(skill_content("comfy-custom-nodes-caching").split())
    assert "unhashable sentinel" in text
    assert not re.search(r"(?i)containers of those", text)


def test_custom_node_initial_context_and_jit_budget_fixture():
    """Measured fixture: unrelated turns pay only for the small router."""
    fixture = json.loads((Path(__file__).parent / "fixtures/custom_node_context_budget.json").read_text())
    router = skill_content("comfy-custom-nodes")
    names = [name for name in reference_skill_names() if name.startswith("comfy-custom-nodes-")]
    slices = [skill_content(name) for name in names]
    before_body = fixture["initial_context"]["before"]["bytes"]
    initial_bytes = len(router.encode())
    assert initial_bytes == fixture["initial_context"]["after"]["bytes"]
    assert len(router.split()) == fixture["initial_context"]["after"]["tokens"]
    jit_bytes = [len(body.encode()) for body in slices]
    fixture_order = (
        "invocation",
        "ecosystem-reference",
        "api-schema",
        "validation",
        "dependencies-capabilities",
        "troubleshooting",
        "packaging-publishing",
        "frontend-extension",
        "v1-to-v3-migration",
        "execution-caching",
    )
    assert sorted(jit_bytes) == sorted(fixture["jit_added"][key]["bytes"] for key in fixture_order)
    assert initial_bytes < before_body // 3
    assert max(jit_bytes) < before_body // 3
    assert all(body not in router for body in slices)


def test_loaded_custom_node_skill_routes_without_preloading_authoring_body(tmp_path: Path):
    """Mutation-sensitive product path: inspect what a real default install writes."""
    install(scope="project", project_root=tmp_path, targets=["claude-code"])
    loaded = (tmp_path / ".claude/skills/comfy-custom-nodes/SKILL.md").read_text()
    assert "knowledge authoring invocation" in loaded
    assert "knowledge authoring validation" in loaded
    assert "io.ComfyNode" not in loaded

    mutated = loaded.replace("knowledge authoring invocation", "knowledge model invocation")
    assert "knowledge authoring invocation" in loaded
    assert "knowledge authoring invocation" not in mutated


def test_comfy_skill_covers_cloud_setup_and_routing():
    # Cloud guidance was folded into the consolidated `comfy` skill's
    # "Cloud" gotchas section when the standalone comfy-cloud skill was retired.
    text = skill_content("comfy")
    for needle in ("comfy cloud login", "cloud set-base-url", "--where cloud"):
        assert needle in text, f"comfy skill should mention {needle}"


def test_bundled_frontmatter_parses_as_yaml():
    """Substring checks pass on frontmatter that no YAML parser will read.

    Claude Code parses the block this writes to ``.claude/skills/<name>/SKILL.md``,
    so an unquoted ``description`` carrying a ``": "`` loads here and fails there.
    """
    import yaml

    for name in bundled_skill_names():
        front = skill_content(name).split("---\n", 2)[1]
        parsed = yaml.safe_load(front)
        assert parsed["name"] == name, f"{name}: frontmatter name doesn't match"
        assert parsed["description"].strip(), f"{name}: frontmatter description is empty"


def test_quoted_description_reads_back_without_its_quotes():
    """A description quoted to carry a ``": "`` must not render with the quotes."""
    quoted = '---\nname: x\ndescription: "Do a thing with comfy-cli: turn it on."\n---\n\nBody.\n'
    assert frontmatter_description(quoted) == "Do a thing with comfy-cli: turn it on."


def test_bundled_description_reads_back_unquoted():
    """The real value that broke, not a stand-in.

    ``comfy-build``'s description is quoted in its frontmatter because it carries
    a ``": "``. Dropping the YAML read would render those quotes to the user, and
    a synthetic fixture would not notice.
    """
    desc = frontmatter_description(skill_content("comfy-build"))
    assert desc.startswith("Build a custom ComfyUI environment"), desc
    assert not desc.startswith('"'), "the frontmatter quotes leaked into the description"


def test_installed_skill_file_parses_as_yaml(tmp_path: Path):
    """Claude Code reads the file install() writes, not the one in the package."""
    import yaml

    install(scope="project", project_root=tmp_path, targets=["claude-code"])
    for name in bundled_skill_names():
        front = (tmp_path / f".claude/skills/{name}/SKILL.md").read_text(encoding="utf-8").split("---\n", 2)[1]
        assert yaml.safe_load(front)["name"] == name


def test_path_installed_skill_is_current_not_stale(tmp_path: Path):
    """A skill with no bundled copy to compare against must not be stale for ever."""
    name = "my-skill"
    skill_dir = tmp_path / name
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text(f"---\nname: {name}\ndescription: Local.\n---\n\nLocal.\n", "utf-8")
    target = tmp_path / "target"
    target.mkdir()

    install(scope="project", project_root=target, skills=[str(skill_dir)], targets=["claude-code"])

    from comfy_cli.skills import _compute_skill_state, read_manifest

    installed = target / ".claude" / "skills" / name / "SKILL.md"
    assert _compute_skill_state(installed, name, read_manifest()) == "current"


def test_one_unwritable_target_skips_only_itself(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """One failure skips one target; every other target still lands."""
    import comfy_cli.skills as skills_pkg

    def boom(path, content, *, skill_name):
        raise OSError(f"[Errno 13] Permission denied: {path}")

    monkeypatch.setattr(skills_pkg, "_write_cursor_rule", boom)

    results = install(scope="project", project_root=tmp_path)
    by_kind: dict[str, set[str]] = {}
    for r in results:
        by_kind.setdefault(r.kind, set()).add(r.action)

    assert by_kind["cursor"] == {"skipped"}
    assert by_kind["claude-code"] == {"wrote"}, "a failing cursor write must not abort the rest"
    assert by_kind["agents-md"] == {"wrote"}
    assert len([r for r in results if r.action == "skipped"]) == len(bundled_skill_names())


def test_description_is_read_the_way_the_agent_host_reads_it():
    """A ``#`` after a space opens a YAML comment, and the description stops there.

    The regex this replaced returned the whole line, which disagreed with what
    Claude Code and Cursor show, since both parse the frontmatter as YAML. Losing
    the tail is the point: what ``comfy skills list`` prints is now what the agent
    host actually got.
    """
    doc = "---\nname: x\ndescription: Costs 50% # careful with quotas\n---\n\nBody.\n"
    assert frontmatter_description(doc) == "Costs 50%"


def test_comfy_skill_routes_to_every_sibling():
    """The driver skill tells an agent which siblings to skim, so it must name them all."""
    text = skill_content("comfy")
    for name in bundled_skill_names():
        if name != "comfy":
            assert f"`{name}`" in text, f"comfy skill should route to {name}"


def test_comfy_build_skill_covers_the_build_group():
    """The three verbs a build cannot be produced without: write the spec, send
    it, cut it. `test_no_mentions_of_nonexistent_commands` resolves every
    mention against the live Typer tree, so these two guards together mean the
    skill names the real path and only the real path."""
    text = skill_content("comfy-build")
    for needle in ("comfy build init", "comfy build push", "comfy build release"):
        assert needle in text, f"comfy-build skill should mention {needle}"


def test_comfy_deploy_skill_covers_the_deploy_group():
    """The verbs a deployment cannot be created, inspected, or ended without.

    `stop` earns its place here rather than being one verb among many: a
    deployment bills until something ends it, so a skill that can raise compute
    and not give it back is the one shape of incompleteness that costs money.
    `test_no_mentions_of_nonexistent_commands` resolves every mention against the
    live Typer tree, so these two guards together mean the skill names the real
    path and only the real path.
    """
    text = skill_content("comfy-deploy")
    for needle in ("comfy deploy up", "comfy deploy run", "comfy deploy status", "comfy deploy stop"):
        assert needle in text, f"comfy-deploy skill should mention {needle}"


def test_deploy_skills_describe_approved_uploads():
    """`deploy run --allow-upload` is in the usage block an agent copies from,
    and the failure table names the other cause of `deploy_asset_upload_failed`:
    the private temporary copy of an approved file could not be made."""
    usage = skill_content("comfy-deploy").split("## `comfy deploy run`", 1)[1].split("```", 2)[1]
    assert "[--allow-upload <hash> ...]" in usage
    row = next(
        line
        for line in skill_content("comfy-deploy-failures").splitlines()
        if line.startswith("| `deploy_asset_upload_failed` |")
    )
    assert "temporary copy" in row
    assert "details.temp_dir" in row


def test_deploy_skills_say_when_a_refused_model_add_already_sent_the_file():
    row = next(
        line
        for line in skill_content("comfy-deploy-failures").splitlines()
        if line.startswith("| `deploy_models_unavailable` |")
    )
    assert "nothing was sent" not in row
    assert "one upload link" in row
    assert "`comfy assets library upload <file> --type <folder>`" in row
    deploy = " ".join(skill_content("comfy-deploy").split())
    assert "answers one upload link instead sends the whole file before the refusal" in deploy
    assert "`comfy assets library upload <file> --type <folder>`" in deploy


def test_deploy_skill_does_not_send_a_model_file_back_to_the_build():
    back = skill_content("comfy-deploy").split("## Going back to the build", 1)[1].split("\n## ", 1)[0]
    flat = " ".join(back.split())
    assert "a pack, a model," not in flat
    assert "`comfy deploy models add` puts one on a deployment, running or stopped, with no new release" in flat
    assert "`deploy_models_unavailable`" in flat
    assert "`deploy_conflict` whose `details.server_code` is `MODEL_POLICY`" in flat
    assert "`deploy_conflict` for the release's model policy" not in flat
    assert "a `modelPolicy` that lets it through" in flat
    assert "Where the workspace has deployment updates on, `up` moves the deployment onto it" in flat


def test_comfy_build_skill_stops_on_unresolved_classes_instead_of_authoring_nodes():
    """`unresolvedClasses` names node classes nothing installable provides. The
    skill is the only place that tells an agent what to do with them: stop
    before changing the spec, list every disclosed class, report the `(+N more)`
    count the advisory line truncates, and ask. Authoring node code into the
    build to fill the gap would ship unreviewed code the user never chose; packs
    the user already has are allowed. Every agent route into a Cloud build now reaches
    this list only through the build's own output, so losing this text removes
    the stop entirely."""
    text = " ".join(skill_content("comfy-build").split())
    assert "**`unresolvedClasses` is the list to take to the user.**" in text
    assert "**Don't fill the gap by writing node code into the build.**" in text
    assert "packs the user already has, published or local, are fine" in text
    assert "Stop before you change the spec, list the classes, and ask the user how to go on" in text
    assert "say how many more there are rather than presenting the eight as the whole list" in text


def test_build_and_deploy_skills_hand_off_to_each_other():
    """Splitting one skill in two only works if each names the other.

    The build skill stops at a green release and the deploy skill assumes one, so
    the seam between them is the exact point an agent needs the pointer — and it
    is invisible to `test_comfy_skill_routes_to_every_sibling`, which only checks
    the driver skill.
    """
    assert "comfy-deploy" in skill_content("comfy-build"), "comfy-build should hand off to comfy-deploy"
    assert "comfy-build" in skill_content("comfy-deploy"), "comfy-deploy should point back at comfy-build"


def test_run_on_cloud_skill_follows_the_check_route():
    """The route starts at `workflow check --where cloud`, reads the workflow
    from the running server, gates model uploads through `model upload`, and
    ends at the `workflow save` link. `test_no_mentions_of_nonexistent_commands`
    resolves each command against the live Typer tree."""
    text = skill_content("comfy-run-on-cloud")
    for needle in (
        "comfy --json workflow check",
        "--where cloud",
        "--apply-remaps --out",
        "--models-dir",
        "comfy --json which",
        "local_paths",
        "comfy --json model upload",
        "--expected-sha256",
        "comfy --json workflow save",
        "data.url",
        "/api/userdata/workflows%2F",
        "comfy-user",
    ):
        assert needle in text, f"comfy-run-on-cloud skill should mention {needle}"
    for verdict in ("covered", "covered_with_remaps", "covered_needs_check", "needs_build"):
        assert f"`{verdict}`" in text, f"comfy-run-on-cloud skill should handle the {verdict} verdict"


def test_run_on_cloud_skill_runs_unproven_models_on_clouds_copy_and_names_them():
    """Cloud's library models carry no content hash, so `covered_needs_check` is
    the usual verdict for stock models: no model-choice question, and name each
    unproven model in the report. A model proven different blocks instead."""
    text = " ".join(skill_content("comfy-run-on-cloud").split())
    assert "Use Cloud's copy; step 6 asks before a paid test run" in text
    assert "one line for the models that run on Cloud's copy unproven" in text
    assert "`different_file`" in text
    assert "Ask: use Cloud's copy" not in text


def test_run_on_cloud_skill_requires_separate_consent_for_one_paid_job():
    text = " ".join(skill_content("comfy-run-on-cloud").split())
    assert "The Run on Cloud prompt does not authorize a paid job" in text
    assert "including validation or preflight jobs" in text
    assert "Approval for uploads, swaps, builds or deployments is not approval to run a job" in text
    assert "A yes covers one job" in text
    assert "A yes to a test job stands for this workflow: never ask it twice" in text
    assert "running it on Comfy Cloud (each run costs credits)" not in text


def test_run_on_cloud_skill_saves_without_running_when_consent_is_declined_or_pending():
    text = " ".join(skill_content("comfy-run-on-cloud").split())
    assert "If they decline or have not answered, skip every job-submitting command in this step" in text
    assert "including `deploy run --no-upload`" in text
    assert "continue to step 7 to save the prepared workflow and return its link" in text
    assert "Save the prepared editor-format file whether or not a test job ran" in text
    assert '"Your custom build is ready."' in text
    assert '"Your workflow is ready on Comfy Cloud."' in text
    assert '"It hasn\'t been run yet."' in text
    assert '"prepared, not run' not in text


def _run_on_cloud_custom_build_section() -> str:
    text = skill_content("comfy-run-on-cloud")
    start, end = "### A custom build", "**Making a swap.**"
    assert start in text and end in text, f"custom-build section markers changed: {start!r} / {end!r}"
    return " ".join(text[text.index(start) : text.index(end)].split())


def test_run_on_cloud_skill_asks_before_changing_nodes():
    """A missing node type with no fitting build is the person's choice: change
    the workflow (each change listed, controls they lose named) or keep it as
    it is with a custom build. Replacing a switch with fixed wiring keeps the
    saved output but takes a control away, so it is never called lossless."""
    text = " ".join(skill_content("comfy-run-on-cloud").split())
    assert "**changing the workflow's nodes** so it runs on Comfy Cloud, lossless or not" in text
    assert "Never change a node on your own" in text
    assert "**Change the workflow so it runs on Comfy Cloud.**" in text
    assert "**Keep the workflow as it is: create a custom build**, offered as its two build-from options" in text
    assert "One line per missing node type, with its count: `original ×n -> replacement`" in text
    assert "any control the person loses" in text
    assert "| Removes a control |" in text
    assert "Never call this lossless, even when the output for the saved settings is the same" in text
    assert "made on a copy without asking" not in text
    assert "lossless changes made on a copy" not in text


def test_run_on_cloud_skill_asks_what_a_custom_build_is_built_from():
    """The custom build asks: the local installation (the default; runs other
    workflows too, slower start, more storage) or just this workflow
    (`--from-workflow`). It checks the server loads the missing node types
    before offering the installation, and recommends the workflow when not."""
    step = _run_on_cloud_custom_build_section()
    assert "**Your local installation.**" in step
    assert "Your local installation is the default, unless the check below finds it cannot run the workflow" in step
    assert "can then run your other workflows too" in step
    assert "it is bigger: slower to start and more storage" in step
    assert "**Just this workflow.**" in step
    assert "`init --from-workflow` on `<work>/original.json`" in step
    assert '`curl -sf "<server>/api/object_info/<node type, percent-encoded>"`' in step
    assert "still ask, never choose for the person" in step
    assert "recommend **Just this workflow**" in step
    build = " ".join(skill_content("comfy-build").split())
    assert "whole install (Path A, the default) or from the workflow alone (Path B)" in build


def test_run_on_cloud_skill_passes_the_server_to_init():
    """`init` reads the ComfyUI version from a running server when the install
    has no version marker (split and Desktop layouts), and defaults to port
    8188. A server on another port must be passed, or the spec has no base
    version and the release is refused after the yes."""
    assert "comfy-build's Path A, with `--comfy-url <server>`" in _run_on_cloud_custom_build_section()


def test_run_on_cloud_skill_asks_the_machine_and_shows_costs_from_the_backend():
    """The GPU is its own question with a recommendation, and the plan's yes
    comes with a cost table: GPU per hour, scale to zero and storage, every
    price read from `deploy refs compute`, plus what storing a model in the
    build means for cold starts."""
    step = _run_on_cloud_custom_build_section()
    assert "**2. The machine.** The VRAM depends only on the models the workflow loads, not on 1" in step
    assert "List every GPU that fits, cheapest first" in step
    assert "recommend one with the reason" in step
    assert "`pricePerHourUsd`" in step
    assert "`storage[].pricePerGbMonthUsd`" in step
    assert "never from memory" in step
    assert "scales to zero when idle" in step
    assert "downloaded every time a worker starts" in step
    assert "`--min 0 --max 1`" in step


def test_run_on_cloud_skill_gates_a_custom_build_on_one_plan_yes():
    """One yes to comfy-build's "Before you cut" plan and the cost table before
    anything uploads, and that yes covers the build's uploads."""
    step = _run_on_cloud_custom_build_section()
    assert "Nothing uploads, builds or deploys before that yes" in step
    assert 'For each build option, show comfy-build\'s "Before you cut" plan' in step
    assert "Ask 1 and 2 in the first stop, each its own question, never deciding either for the person" in step
    assert (
        "ask again only if it would send more than the plan showed or add a pack or model the plan did not name" in step
    )
    assert "the release policy stays open (no restriction on models or partner nodes): say so, do not ask" in step
    assert "The plan's yes covers the uploads it lists" in step
    assert "A custom build's plan yes (step 4) covers its uploads" in " ".join(
        skill_content("comfy-run-on-cloud").split()
    )


def test_run_on_cloud_skill_sets_the_build_time_expectation():
    step = _run_on_cloud_custom_build_section()
    assert 'even though the cost table said it: "The build usually takes 5–15 minutes."' in step
    assert "Right before the first `comfy build push` without `--dry-run`" in step


def test_run_on_cloud_skill_replaces_its_own_save_instead_of_duplicating():
    """A second save in the same conversation replaces the first (guarded by its
    sha256); a save from an earlier session is replaced only after asking once."""
    text = " ".join(skill_content("comfy-run-on-cloud").split())
    assert "You already saved this workflow in this conversation:** replace that save, without asking" in text
    assert "--replace '<filename>' --expected-sha256 <sha256>" in text
    assert "`<work>/saved.json` was already there when you started" in text
    assert "ask once" in text
    assert "`workflow_replace_changed`" in text
    assert "`workflow_replace_missing`" in text
    assert "never replaces a file" not in text


def test_run_on_cloud_skill_ends_with_a_short_summary_and_the_link():
    """The final message is a status line, a brief summary, then the link with a
    call to action; no step-by-step account or invented "what's next"."""
    text = " ".join(skill_content("comfy-run-on-cloud").split())
    assert 'No step-by-step account, "what\'s next" section, tips' in text
    assert '"Open it to run your workflow on Comfy Cloud: `<data.url>`"' in text
    assert "**The link, last**" in text


def test_build_skill_says_uncommitted_edits_in_a_git_pack_stay_behind():
    """`init` records a Git-sourced pack's repository and HEAD commit and `push`
    does not upload it, so the disclosure names each pack with uncommitted
    changes and says those edits are not in the build."""
    build = " ".join(skill_content("comfy-build").split())
    assert "git -C '<install>/custom_nodes/<folder>' status --porcelain" in build
    assert "Cloud builds the recorded commit, so name each Git pack with uncommitted changes" in build
    assert "and say those edits will not be in the build" in build


def test_build_skill_says_a_local_pack_uploads_its_whole_folder():
    """`push` packages every ordinary file in a local pack's folder, so the
    disclosure says config files and keys such as `.env` upload too."""
    build = " ".join(skill_content("comfy-build").split())
    assert "Every file in each local pack's folder uploads, config files and keys such as `.env` included" in build


def test_build_skills_name_the_pins_the_builder_installs():
    """An exact, unmarked `nvidia-vfx` pin and an HTTPS wheel line are installed
    even when no node asks for them, so no skill says a pin never adds one."""
    for name in ("comfy-build", "comfy-build-pins", "comfy-build-authoring", "comfy-build-failures"):
        text = " ".join(skill_content(name).split())
        for phrase in (
            "A version pin forces a version, it never adds a package",
            "a pin never adds a package",
            "the builder applies every version pin as a pip **override**",
            "The builder applies every version pin as a pip **override**",
            "only forces the version of a package something else installs",
        ):
            assert phrase not in text, f"{name} should not say {phrase!r}"
    for name in ("comfy-build-pins", "comfy-build-failures"):
        text = " ".join(skill_content(name).split())
        assert "nvidia-vfx==" in text, f"{name} should name the nvidia-vfx exception"
        assert ".whl" in text, f"{name} should name the wheel exception"


def test_build_failures_skill_discloses_what_a_dropped_pack_takes_with_it():
    """Dropping the pack that failed can turn the release green while the
    workflow loses its nodes, so the freeze row points at the rule that says so."""
    text = " ".join(skill_content("comfy-build-failures").split())
    assert "### Before dropping or replacing a pack" in skill_content("comfy-build-failures")
    assert "or a drop, for the user to approve (**Before dropping or replacing a pack**)" in text
    assert "Propose a real tag for the user to approve" in text
    # Every path that drops or swaps a pack points at the rule.
    assert text.count("(**Before dropping or replacing a pack**)") == 5
    # The pin-injection guard stays with the table it governs, not under the drop rule.
    assert text.index("A pin's name comes from the failing import") < text.index(
        "### Before dropping or replacing a pack"
    )
    assert "If the workflow uses none of them, say that instead" in text
    assert "name the workflow node classes that come from the pack" in text
    assert "Do not drop a pack until the user approves it" in text
    assert "A different repository, pack or version is a change you name and the user approves" in text


def test_build_pins_skill_keeps_a_needed_nvidia_vfx_pin():
    """The builder installs an exact `nvidia-vfx` pin, so the delete rule for
    `nvidia-*` exempts one a pack needs, as the keep rule says."""
    text = " ".join(skill_content("comfy-build-pins").split())
    assert "every `nvidia-*`, `comfyui-frontend-package`" not in text
    assert "every `nvidia-*` except an `nvidia-vfx` pin a pack needs" in text


def test_build_skill_searches_every_py_file_before_calling_a_folder_node_less():
    """`init` lists every `custom_nodes/` folder as a pack, and the builder fails
    the release on a side-loaded library that declares no nodes. A pack may build
    `NODE_CLASS_MAPPINGS` or a V3 `comfy_entrypoint` in a submodule and re-export
    it with a wildcard import, so `__init__.py` alone cannot tell: Path A
    searches every `.py` file in the folder, and asks before dropping a folder
    where neither name appears."""
    build = " ".join(skill_content("comfy-build").split())
    assert "`__init__.py` defines or imports" not in build
    assert (
        "A folder declares nodes when `NODE_CLASS_MAPPINGS` (the V1 node API) or `comfy_entrypoint` "
        "(the V3 node API) appears in any `.py` file in it, subfolders included" in build
    )
    assert (
        "grep -rlE --include='*.py' 'NODE_CLASS_MAPPINGS|comfy_entrypoint' '<install>/custom_nodes/<folder>'" in build
    )
    assert 'name it in the disclosure as "declares no nodes" and ask before dropping its `customNodes` entry' in build
    assert "declared custom nodes failed to import" in build
    # A kept pack may import a dropped library, which the build does not carry.
    assert "with each kept pack that imports its library (grep the kept packs for the import)" in build
    assert "the build does not carry that library" in build


def test_build_skill_drops_disabled_pack_folders():
    """ComfyUI skips a `custom_nodes/` folder whose name ends in `.disabled`, but
    `init` lists it, so Path A drops that entry and names it."""
    build = " ".join(skill_content("comfy-build").split())
    assert "a folder whose name ends in `.disabled`**, which ComfyUI does not load" in build
    assert "Drop that entry too, and name it in the disclosure" in build


def test_build_skill_stops_on_a_disabled_pack_link_before_init():
    """`init` follows a `custom_nodes/<name>.disabled` symlink, and packaging
    refuses a symlinked local pack, so the scan stops before any spec exists.
    The scanner owns that case: until it skips such a link, the agent names the
    link and stops before `init`. It never moves or deletes the link, so no link
    is left in a folder the person does not know about."""
    build = " ".join(skill_content("comfy-build").split())
    find = "find '<install>/custom_nodes' -maxdepth 1 -name '*.disabled' -type l"
    assert f"Before `init`, list such links: `{find}`" in build
    assert "`build_spec_invalid`, `node root must not be a symlink`" in build
    assert "name each link to the person, say `init` fails on it, and stop" in build
    assert "Never move or delete the link yourself: the person may move or delete it and ask again" in build
    run = " ".join(skill_content("comfy-run-on-cloud").split())
    for text in (run, build):
        assert "mktemp" not in text
        assert "<park>" not in text
        assert not re.findall(r"\bmv ", text)


def test_build_skills_name_single_file_nodes_the_scan_skips():
    """ComfyUI loads a single `.py` file under `custom_nodes/` as a pack, but
    `init` scans folders only, so such a file never reaches the spec: the
    disclosure names it as not carried."""
    build = " ".join(skill_content("comfy-build").split())
    assert "It skips a single `.py` file under `custom_nodes/`**, which ComfyUI loads as a pack" in build
    assert "`init` scans folders only, so no such file reaches the spec" in build
    assert "List the single `.py` files directly under `<install>/custom_nodes/`" in build


def test_build_skill_stops_when_the_missing_node_comes_from_a_single_file():
    """A single-file node cannot be carried, so a build for a workflow missing
    that node on Cloud would fail on it: Path A stops before the plan."""
    build = " ".join(skill_content("comfy-build").split())
    assert "When the node the workflow is missing on Cloud comes from such a file, stop before the plan" in build


def test_run_on_cloud_skill_keeps_the_prompts_server_for_local_commands():
    """A server on another port than 8188 must be the one `--where local` reads."""
    text = skill_content("comfy-run-on-cloud")
    assert "COMFY_LOCAL_URL=<server> comfy --json run" in text
    assert "--where local" in text


def test_run_on_cloud_skill_judges_a_deployment_by_its_served_release():
    """A Build's definition can change after its release was cut, so packs and
    models both come from the served release's manifest."""
    text = " ".join(skill_content("comfy-run-on-cloud").split())
    assert "comfy --json build release manifest <release id>" in text
    assert "`customNodes` and `models`" in text
    assert "comfy --json build show --id" not in text


def test_run_on_cloud_skill_holds_deployment_uploads_until_asked():
    """`deploy run` uploads scanner-found files on its own, and with two asset
    folders holding a `portrait.png` each it picks one by its own order. So the
    skill asks about the scanner's own plan (`details.missing[]` from a
    `--no-upload` run, by full path), and the retry may upload only the approved
    hashes. A list the skill builds itself from the tracked workspace could name
    one `portrait.png` while the run sends the other."""
    text = " ".join(skill_content("comfy-run-on-cloud").split())
    assert "--no-upload" in text
    assert "deploy_asset_missing" in text
    assert "`details.missing[]` is the exact upload plan" in text
    assert "`details.missing[]` is the exact upload plan, one entry per file with `local_path`" in text
    assert "--allow-upload <hash>" in text
    assert "never pass a hash nobody approved" in text
    assert "It sends a private copy of only those files" in text
    assert "data.assets.files[]" in text
    # The old self-built list, from the tracked workspace only, is gone.
    assert "jq -r '[.[].inputs" not in text
    assert "Run without `--no-upload` only after" not in text


def test_run_on_cloud_skill_asks_again_only_when_there_is_a_local_plan():
    """`deploy_asset_missing` also covers a remote asset the account cannot
    reach (`details.server_code` `missing_asset`, with no `details.missing[]`).
    Asking again about local files is only for a refusal that lists them."""
    text = " ".join(skill_content("comfy-run-on-cloud").split())
    assert "with `details.missing[]`, a file differs from the approved plan" in text
    assert "with `details.server_code` `missing_asset`" in text
    assert "report it as unreachable and that the workflow has not run" in text


def test_run_on_cloud_skill_reads_the_save_warning_for_a_missing_link():
    """An API-format file saved with sidebar saving on gets no link either; its
    warning says so, so the skill does not blame the workspace setting."""
    text = " ".join(skill_content("comfy-run-on-cloud").split())
    assert "data.warnings[]" in text
    assert "`api_format_saved_as_record`: sidebar saving is on" in text
    assert "no warning: the workspace saves workflows as records only" in text


def test_run_on_cloud_skill_handles_every_model_upload_outcome():
    text = skill_content("comfy-run-on-cloud")
    for needle in (
        "already_present",
        "model_upload_needs_confirm",
        "asset_upload_wrong_workspace",
        "asset_upload_unverified",
        "asset_upload_invalid",
        "file_changed",
        "name_in_use",
        "name_unverified",
        "bad_expected_sha256",
    ):
        assert needle in text, f"comfy-run-on-cloud skill should handle {needle}"


def test_run_on_cloud_skill_says_a_record_only_save_has_no_link():
    """A record-only save adds nothing to the Workflows sidebar."""
    text = " ".join(skill_content("comfy-run-on-cloud").split())
    assert "records only" in text
    assert "there is no link" in text
    assert "then Workflows, then" not in text


def test_run_on_cloud_skill_drops_the_later_milestone_links():
    """Saved-file ids, `workflow ui` and `deploy ui` links are not part of this
    route, and `build inventory --cloud` gave way to `workflow check`."""
    text = skill_content("comfy-run-on-cloud")
    for gone in ("saved_file_id", "workflow ui", "deploy ui", "build inventory"):
        assert gone not in text, f"comfy-run-on-cloud skill should not mention {gone}"


def test_run_on_cloud_skill_explains_workflow_and_folder_links():
    """The save's link opens the one workflow or its folder; the skill hands
    back `data.url` as it is and reads why a folder link was given."""
    text = " ".join(skill_content("comfy-run-on-cloud").split())
    for needle in (
        "Hand back `data.url` as returned",
        "`data.url_opens`",
        "workflowId=<data.workflow_id>",
        "workflows=<folder>",
        "`data.folder_link_reason`",
        "`workflow_links_off`",
        "`record_not_found`",
        "`record_ambiguous`",
        "`record_lookup_failed`",
        "`workflow_record_unknown`",
        "`record_stale`",
        "`workflow_record_stale`",
        "Cloud checks the link against the saved file when it opens",
        "not listed here as `folder`",
        "`data.filename`",
    ):
        assert needle in text, f"comfy-run-on-cloud skill should mention {needle}"
    # The Cloud page is not part of this repository; the skill does not quote it.
    assert "Couldn't open this workflow" not in text


def test_comfy_skill_reads_an_unknown_link_value_as_folder():
    text = " ".join(skill_content("comfy").split())
    assert "`data.url_opens`" in text
    assert "treat a value not listed here as `folder`" in text


def test_run_on_cloud_skill_asks_before_every_upload_and_node_change():
    text = " ".join(skill_content("comfy-run-on-cloud").split())
    assert "uploading any file from this machine" in text
    assert "by file name, one line per file: path, size, what it is for, where it goes" in text
    assert "No build fits: ask whether to change the workflow or build." in text


def test_run_on_cloud_prompt_template_loads_the_skill():
    """The prompt "Copy prompt" puts on the clipboard has to name a skill `show`
    resolves, and carry the lines the skill reads."""
    import comfy_cli.skills as skills_pkg

    template = (Path(skills_pkg.__file__).parent / "comfy-run-on-cloud" / "PROMPT-TEMPLATE.md").read_text(
        encoding="utf-8"
    )
    for line in (
        "Run my ComfyUI workflow on Comfy Cloud.",
        "If comfy is missing: uv tool install comfy-cli",
        "Read the skill first: comfy skills show comfy-run-on-cloud",
        "Workflow: workflows/<name>.json",
        "ComfyUI: http://127.0.0.1:8188",
        "ComfyUI user: <user>",
    ):
        assert line in template, f"prompt template should carry {line!r}"
    assert "comfy-run-on-cloud" in readable_skill_names()


def test_build_skill_points_a_single_workflow_at_run_on_cloud():
    assert "comfy skills show comfy-run-on-cloud" in skill_content("comfy-build")


def test_skill_content_rejects_unknown_name():
    with pytest.raises(ValueError) as exc:
        skill_content("not-a-real-skill")
    assert "not-a-real-skill" in str(exc.value)


# ---------------------------------------------------------------------------
# Planning
# ---------------------------------------------------------------------------


def test_plan_install_default_covers_every_skill_and_target(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    plans = plan_install(scope="user", project_root=tmp_path / "anywhere")
    skill_target_pairs = {(p.skill, p.kind) for p in plans}
    expected = {(name, kind) for name in default_skill_names() for kind in ("claude-code", "cursor", "agents-md")}
    assert skill_target_pairs == expected


def test_plan_install_project_scope_paths(tmp_path: Path):
    plans = plan_install(scope="project", project_root=tmp_path, skills=["comfy-debug"])
    paths = {p.kind: p.path for p in plans}
    assert paths["claude-code"] == tmp_path / ".claude" / "skills" / "comfy-debug" / "SKILL.md"
    assert paths["cursor"] == tmp_path / ".cursor" / "rules" / "comfy-debug.mdc"
    assert paths["agents-md"] == tmp_path / "AGENTS.md"


def test_plan_install_filters_by_skill(tmp_path: Path):
    plans = plan_install(scope="project", project_root=tmp_path, skills=["comfy", "comfy-debug"])
    assert {p.skill for p in plans} == {"comfy", "comfy-debug"}


# ---------------------------------------------------------------------------
# Install
# ---------------------------------------------------------------------------


def test_install_writes_every_skill_to_every_target(tmp_path: Path):
    # Named explicitly: a bare install keeps AGENTS.md to the parent skill
    # (see test_default_install_writes_only_the_parent_skill_into_agents_md).
    results = install(scope="project", project_root=tmp_path, skills=list(bundled_skill_names()))
    for r in results:
        assert r.action == "wrote", f"unexpected action for {r.skill}/{r.kind}: {r.action}"
        assert r.path.exists()

    for name in bundled_skill_names():
        claude = (tmp_path / f".claude/skills/{name}/SKILL.md").read_text(encoding="utf-8")
        assert claude.startswith("---\n")
        assert f"name: {name}" in claude

        cursor = (tmp_path / f".cursor/rules/{name}.mdc").read_text(encoding="utf-8")
        assert "alwaysApply: false" in cursor

    agents_md = (tmp_path / "AGENTS.md").read_text(encoding="utf-8")
    for name in bundled_skill_names():
        assert f"<!-- {name}:start -->" in agents_md
        assert f"<!-- {name}:end -->" in agents_md


def test_install_one_skill_only(tmp_path: Path):
    install(scope="project", project_root=tmp_path, skills=["comfy-debug"])
    assert (tmp_path / ".claude/skills/comfy-debug/SKILL.md").exists()
    assert not (tmp_path / ".claude/skills/comfy/SKILL.md").exists()
    assert not (tmp_path / ".claude/skills/comfy-relay/SKILL.md").exists()
    agents = (tmp_path / "AGENTS.md").read_text(encoding="utf-8")
    assert "<!-- comfy-debug:start -->" in agents
    assert "<!-- comfy:start -->" not in agents
    assert "<!-- comfy-relay:start -->" not in agents


def test_install_is_idempotent_across_skills(tmp_path: Path):
    for _ in range(2):
        install(scope="project", project_root=tmp_path)
        install(scope="project", project_root=tmp_path, skills=list(bundled_skill_names()))
    agents_md = (tmp_path / "AGENTS.md").read_text(encoding="utf-8")
    for name in bundled_skill_names():
        assert agents_md.count(f"<!-- {name}:start -->") == 1
        assert agents_md.count(f"<!-- {name}:end -->") == 1


def test_install_preserves_existing_agents_md_content(tmp_path: Path):
    (tmp_path / "AGENTS.md").write_text("# My project agent notes\n\nKeep this.\n", encoding="utf-8")
    install(scope="project", project_root=tmp_path, targets=["agents-md"])
    text = (tmp_path / "AGENTS.md").read_text(encoding="utf-8")
    assert "# My project agent notes" in text
    assert "Keep this." in text


def test_dry_run_does_not_touch_disk(tmp_path: Path):
    results = install(scope="project", project_root=tmp_path, dry_run=True)
    for r in results:
        assert r.action == "would_write"
        assert not r.path.exists()


# ---------------------------------------------------------------------------
# Uninstall
# ---------------------------------------------------------------------------


def test_uninstall_removes_all_skills_and_keeps_other_agents_md(tmp_path: Path):
    (tmp_path / "AGENTS.md").write_text("# keep me\n\n", encoding="utf-8")
    install(scope="project", project_root=tmp_path)
    for name in bundled_skill_names():
        assert (tmp_path / f".claude/skills/{name}/SKILL.md").exists()

    uninstall(scope="project", project_root=tmp_path)
    for name in bundled_skill_names():
        assert not (tmp_path / f".claude/skills/{name}/SKILL.md").exists()
        assert not (tmp_path / f".cursor/rules/{name}.mdc").exists()

    agents_md = (tmp_path / "AGENTS.md").read_text(encoding="utf-8")
    assert "# keep me" in agents_md
    for name in bundled_skill_names():
        assert f"<!-- {name}:start -->" not in agents_md


def test_uninstall_can_target_one_skill(tmp_path: Path):
    install(scope="project", project_root=tmp_path)
    uninstall(scope="project", project_root=tmp_path, skills=["comfy-debug"])
    assert not (tmp_path / ".claude/skills/comfy-debug/SKILL.md").exists()
    assert (tmp_path / ".claude/skills/comfy/SKILL.md").exists()
    assert (tmp_path / ".claude/skills/comfy-relay/SKILL.md").exists()


def test_uninstall_is_safe_on_clean_tree(tmp_path: Path):
    results = uninstall(scope="project", project_root=tmp_path)
    for r in results:
        assert r.action in {"absent", "removed"}


# ---------------------------------------------------------------------------
# Backup / atomic-write contracts (kept from the original)
# ---------------------------------------------------------------------------


def test_install_backs_up_user_edited_skill_md(tmp_path: Path):
    skill_path = tmp_path / ".claude/skills/comfy/SKILL.md"
    skill_path.parent.mkdir(parents=True)
    skill_path.write_text("# my custom edits, please preserve me\n", encoding="utf-8")

    install(scope="project", project_root=tmp_path, skills=["comfy"], targets=["claude-code"])

    backups = list(skill_path.parent.glob("SKILL.md.*.bak"))
    assert len(backups) == 1, f"expected exactly one backup, got {backups}"
    assert "my custom edits" in backups[0].read_text(encoding="utf-8")
    assert "my custom edits" not in skill_path.read_text(encoding="utf-8")


def test_install_does_not_back_up_identical_content(tmp_path: Path):
    install(scope="project", project_root=tmp_path, skills=["comfy"], targets=["claude-code"])
    skill_path = tmp_path / ".claude/skills/comfy/SKILL.md"
    install(scope="project", project_root=tmp_path, skills=["comfy"], targets=["claude-code"])
    assert list(skill_path.parent.glob("SKILL.md.*.bak")) == []


def test_install_atomic_write_does_not_leave_partial_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    skill_path = tmp_path / ".claude/skills/comfy/SKILL.md"
    skill_path.parent.mkdir(parents=True)
    skill_path.write_text("original\n", encoding="utf-8")

    import os as real_os

    real_replace = real_os.replace

    def boom(src, dst):
        raise OSError("simulated kill -9 between write and rename")

    monkeypatch.setattr("comfy_cli.skills.os.replace", boom)

    results = install(scope="project", project_root=tmp_path, skills=["comfy"], targets=["claude-code"])

    assert results[0].action == "skipped"
    assert skill_path.read_text(encoding="utf-8") == "original\n"
    leftover = list(skill_path.parent.glob("*.tmp"))
    assert leftover == [], f"tmp not cleaned: {leftover}"
    monkeypatch.setattr("comfy_cli.skills.os.replace", real_replace)


# ---------------------------------------------------------------------------
# Retired-skill pruning (10 → 4 convergence)
# ---------------------------------------------------------------------------


def test_retired_and_bundled_are_disjoint():
    assert set(RETIRED_SKILLS).isdisjoint(set(bundled_skill_names()))


def _seed_retired_orphan(root: Path, name: str) -> tuple[Path, Path, Path]:
    """Write a stale orphan for `name` across all three targets."""
    claude = root / ".claude" / "skills" / name / "SKILL.md"
    cursor = root / ".cursor" / "rules" / f"{name}.mdc"
    agents = root / "AGENTS.md"
    claude.parent.mkdir(parents=True, exist_ok=True)
    cursor.parent.mkdir(parents=True, exist_ok=True)
    claude.write_text("stale\n", encoding="utf-8")
    cursor.write_text("stale\n", encoding="utf-8")
    agents.write_text(f"# keep me\n\n<!-- {name}:start -->\nstale\n<!-- {name}:end -->\n", encoding="utf-8")
    return claude, cursor, agents


def test_prune_retired_removes_orphans(tmp_path: Path):
    name = RETIRED_SKILLS[0]
    claude, cursor, agents = _seed_retired_orphan(tmp_path, name)

    results = prune_retired(scope="project", project_root=tmp_path)

    assert not claude.exists()
    assert not claude.parent.exists()  # empty <name>/ dir cleaned up too
    assert not cursor.exists()
    agents_text = agents.read_text(encoding="utf-8")
    assert f"<!-- {name}:start -->" not in agents_text
    assert "# keep me" in agents_text  # unrelated content preserved
    removed = {(r.skill, r.kind) for r in results if r.action == "removed"}
    assert (name, "claude-code") in removed
    assert (name, "cursor") in removed
    assert (name, "agents-md") in removed


def test_prune_retired_is_absent_on_clean_tree(tmp_path: Path):
    results = prune_retired(scope="project", project_root=tmp_path)
    assert results, "should still report a plan per retired skill/target"
    assert all(r.action == "absent" for r in results)


def test_prune_retired_dry_run_does_not_delete(tmp_path: Path):
    name = RETIRED_SKILLS[0]
    claude, _cursor, _agents = _seed_retired_orphan(tmp_path, name)

    results = prune_retired(scope="project", project_root=tmp_path, dry_run=True)

    assert claude.exists(), "dry-run must not delete"
    assert any(r.action == "would_remove" for r in results)


def test_install_converges_old_machine(tmp_path: Path):
    # Simulate a machine that installed a now-retired skill, then reinstall the
    # current bundle and prune in one pass (as the install command does).
    name = RETIRED_SKILLS[0]
    claude, cursor, _agents = _seed_retired_orphan(tmp_path, name)

    prune_retired(scope="project", project_root=tmp_path)
    install(scope="project", project_root=tmp_path)

    assert not claude.exists()
    assert not cursor.exists()
    for current in bundled_skill_names():
        assert (tmp_path / ".claude" / "skills" / current / "SKILL.md").exists()


# ---------------------------------------------------------------------------
# Path-based (third-party) skill install
# ---------------------------------------------------------------------------


def test_install_accepts_directory_path(tmp_path: Path):
    """--skill ./my-skill/ (dir containing SKILL.md) installs a third-party skill."""
    skill_dir = tmp_path / "my-skill"
    skill_dir.mkdir()
    skill_content_text = "---\nname: my-skill\ndescription: Test skill.\n---\n\n# My Skill\nBody.\n"
    (skill_dir / "SKILL.md").write_text(skill_content_text, encoding="utf-8")

    target_root = tmp_path / "target"
    target_root.mkdir()

    results = install(
        scope="project",
        project_root=target_root,
        skills=[str(skill_dir)],
        targets=["claude-code"],
    )
    assert results, "expected at least one result"
    assert results[0].action == "wrote"

    installed_path = target_root / ".claude" / "skills" / "my-skill" / "SKILL.md"
    assert installed_path.exists(), f"expected SKILL.md at {installed_path}"
    assert installed_path.read_text(encoding="utf-8") == skill_content_text


def test_install_rejects_path_with_mismatched_name(tmp_path: Path):
    """frontmatter name must match the directory name."""
    skill_dir = tmp_path / "my-skill"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text("---\nname: other-name\ndescription: d.\n---\nBody.\n", encoding="utf-8")
    from comfy_cli.skills import load_skill_source

    with pytest.raises(ValueError, match="other-name"):
        load_skill_source(str(skill_dir))


def test_skills_validate_command(tmp_path: Path):
    """comfy skills validate <path> returns ok:true for a well-formed skill."""
    import json

    skill_dir = tmp_path / "my-skill"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text(
        "---\nname: my-skill\ndescription: Test skill.\n---\n\n# My Skill\nBody.\n",
        encoding="utf-8",
    )

    _force_json_renderer()
    try:
        runner = CliRunner()
        result = runner.invoke(app, ["validate", str(skill_dir)])
        assert result.exit_code == 0, f"expected exit 0, got {result.exit_code}\noutput: {result.output}"

        # Last non-empty line is the envelope.
        lines = [line for line in result.output.splitlines() if line.strip()]
        envelope = json.loads(lines[-1])
        assert envelope["ok"] is True
        assert envelope["data"]["valid"] is True
        assert envelope["data"]["name"] == "my-skill"
    finally:
        reset_renderer_for_testing()


# ---------------------------------------------------------------------------
# Security: slug guard — name must be a simple slug, no path traversal
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_name", ["../../evil", "/tmp/evil", "a/b", "a\\b", ".hidden", ".."])
def test_load_skill_source_rejects_non_slug_names(tmp_path, bad_name):
    """Frontmatter name must be a simple slug — traversal/absolute names are rejected
    even when the token is a direct SKILL.md file path (no dir-match check applies)."""
    from comfy_cli.skills import load_skill_source

    md = tmp_path / "SKILL.md"
    md.write_text(f"---\nname: {bad_name}\ndescription: d.\n---\nBody.\n", encoding="utf-8")
    with pytest.raises(ValueError, match="simple slug"):
        load_skill_source(str(md))


def test_load_skill_source_accepts_slug_names(tmp_path):
    from comfy_cli.skills import load_skill_source

    md = tmp_path / "SKILL.md"
    md.write_text("---\nname: anime-video_v2\ndescription: d.\n---\nBody.\n", encoding="utf-8")
    assert load_skill_source(str(md)).name == "anime-video_v2"


def test_validate_command_rejects_evil_name(tmp_path: Path):
    """comfy skills validate must exit 1 and emit skill_invalid for a traversal name."""
    import json

    md = tmp_path / "SKILL.md"
    md.write_text("---\nname: ../../evil\ndescription: d.\n---\nBody.\n", encoding="utf-8")

    _force_json_renderer()
    try:
        runner = CliRunner()
        result = runner.invoke(app, ["validate", str(md)])
        assert result.exit_code == 1, f"expected exit 1, got {result.exit_code}\noutput: {result.output}"

        lines = [line for line in result.output.splitlines() if line.strip()]
        envelope = json.loads(lines[-1])
        assert envelope["ok"] is False
        assert envelope["error"]["code"] == "skill_invalid"
    finally:
        reset_renderer_for_testing()


# ---------------------------------------------------------------------------
# Manifest (provenance + staleness) — Task 9
# ---------------------------------------------------------------------------


def test_install_records_manifest(tmp_path: Path):
    """Installing writes a manifest entry: target path -> {skill, sha256, cli_version}."""
    import hashlib

    from comfy_cli.skills import manifest_path, read_manifest, skill_content

    results = install(scope="project", project_root=tmp_path, skills=["comfy-debug"], targets=["claude-code"])
    assert results[0].action == "wrote"

    mpath = manifest_path()
    assert mpath.exists(), f"manifest file not created at {mpath}"
    manifest = read_manifest()

    installed_path = str(tmp_path / ".claude" / "skills" / "comfy-debug" / "SKILL.md")
    assert installed_path in manifest, f"manifest missing entry for {installed_path}"
    entry = manifest[installed_path]
    assert entry["skill"] == "comfy-debug"
    assert "sha256" in entry
    assert "cli_version" in entry

    expected_sha = hashlib.sha256(skill_content("comfy-debug").encode("utf-8")).hexdigest()
    assert entry["sha256"] == expected_sha


def test_prune_skips_unmanaged_files(tmp_path: Path):
    """A user-authored skill at a retired-name path is NOT deleted by prune when manifest exists."""
    from comfy_cli.skills import manifest_path, write_manifest

    # Seed a file at a retired-skill path but do NOT put it in the manifest.
    retired_name = RETIRED_SKILLS[0]
    claude_path = tmp_path / ".claude" / "skills" / retired_name / "SKILL.md"
    claude_path.parent.mkdir(parents=True, exist_ok=True)
    claude_path.write_text("# user-authored content — must survive\n", encoding="utf-8")

    # Write a manifest that exists but does NOT contain this path.
    mpath = manifest_path()
    mpath.parent.mkdir(parents=True, exist_ok=True)
    write_manifest({"some/other/path": {"skill": "comfy", "sha256": "abc", "cli_version": "0.0.0"}})

    # Run prune — manifest exists but doesn't record this file as comfy-managed.
    results = prune_retired(scope="project", project_root=tmp_path, targets=["claude-code"])

    assert claude_path.exists(), "prune must NOT delete unmanaged files when manifest exists"
    result_for_name = [r for r in results if r.skill == retired_name and r.kind == "claude-code"]
    assert result_for_name, "should still report a result for the retired skill"
    assert result_for_name[0].action == "absent"


def test_status_reports_stale_and_modified(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """status distinguishes current / stale (bundled content moved on) / modified (user edited)."""
    import hashlib
    import json as _json

    from comfy_cli.skills import read_manifest, write_manifest
    from comfy_cli.skills.command import app

    # status_cmd resolves project_root from Path.cwd() — point it at tmp_path.
    monkeypatch.chdir(tmp_path)

    runner = CliRunner()

    def _invoke_status():
        """Re-arm the JSON renderer for each CliRunner invocation (each creates a new stdout)."""
        _force_json_renderer()
        try:
            result = runner.invoke(app, ["status", "--scope", "project"])
        finally:
            reset_renderer_for_testing()
        return result

    try:
        # Step 1: install comfy-debug into claude-code only, then check status.
        install(scope="project", project_root=tmp_path, skills=["comfy-debug"], targets=["claude-code"])
        result = _invoke_status()
        assert result.exit_code == 0, result.output
        lines = [ln for ln in result.output.splitlines() if ln.strip()]
        envelope = _json.loads(lines[-1])
        rows = envelope["data"]["targets"]
        debug_row = next((r for r in rows if r["skill"] == "comfy-debug" and r["kind"] == "claude-code"), None)
        assert debug_row is not None
        assert debug_row["state"] == "current"

        # Step 2: edit the installed file — state should become 'modified'.
        installed_path = tmp_path / ".claude" / "skills" / "comfy-debug" / "SKILL.md"
        installed_path.write_text(installed_path.read_text(encoding="utf-8") + "\n# user edit\n", encoding="utf-8")

        result2 = _invoke_status()
        assert result2.exit_code == 0, result2.output
        lines2 = [ln for ln in result2.output.splitlines() if ln.strip()]
        envelope2 = _json.loads(lines2[-1])
        rows2 = envelope2["data"]["targets"]
        debug_row2 = next((r for r in rows2 if r["skill"] == "comfy-debug" and r["kind"] == "claude-code"), None)
        assert debug_row2 is not None
        assert debug_row2["state"] == "modified"

        # Step 3: restore the file to bundled content but with an old (stale) manifest hash.
        # file sha == manifest sha != bundled sha  →  state == 'stale'
        stale_content = "# stale version of the skill\n"
        installed_path.write_text(stale_content, encoding="utf-8")
        manifest = read_manifest()
        manifest[str(installed_path)] = {
            "skill": "comfy-debug",
            "sha256": hashlib.sha256(stale_content.encode("utf-8")).hexdigest(),
            "cli_version": "0.0.0",
        }
        write_manifest(manifest)

        result3 = _invoke_status()
        assert result3.exit_code == 0, result3.output
        lines3 = [ln for ln in result3.output.splitlines() if ln.strip()]
        envelope3 = _json.loads(lines3[-1])
        rows3 = envelope3["data"]["targets"]
        debug_row3 = next((r for r in rows3 if r["skill"] == "comfy-debug" and r["kind"] == "claude-code"), None)
        assert debug_row3 is not None
        assert debug_row3["state"] == "stale"
    finally:
        reset_renderer_for_testing()


# ---------------------------------------------------------------------------
# Cursor rules carry the skill's own description
# ---------------------------------------------------------------------------


def test_cursor_rule_uses_the_skill_frontmatter_description(tmp_path: Path):
    """Cursor decides whether to surface a rule from this line, so it has to be
    the skill's real description rather than a generic label."""
    install(scope="project", project_root=tmp_path, targets=["cursor"])

    def _described(name: str) -> str:
        rule = (tmp_path / f".cursor/rules/{name}.mdc").read_text(encoding="utf-8")
        return json.loads(next(ln for ln in rule.splitlines() if ln.startswith("description:"))[len("description: ") :])

    for name in bundled_skill_names():
        assert _described(name) == frontmatter_description(skill_content(name))


@pytest.mark.parametrize(
    "description",
    [
        "Build: a build, then deploy it.",
        "#1 way to break YAML",
        'Say "hello" to the parser',
        "Costs 50% @ {runtime}: careful",
    ],
)
def test_cursor_rule_frontmatter_parses_for_any_description(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, description: str
):
    """A skill's description is its own text, and a path-installed skill's is not
    ours to constrain, so the rule has to stay loadable whatever it contains."""
    yaml = pytest.importorskip("yaml")

    skill_dir = tmp_path / "my-skill"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text(
        f"---\nname: my-skill\ndescription: {description}\n---\n\nBody.\n", encoding="utf-8"
    )
    target = tmp_path / "target"
    target.mkdir()

    install(scope="project", project_root=target, skills=[str(skill_dir)], targets=["cursor"])

    rule = (target / ".cursor/rules/my-skill.mdc").read_text(encoding="utf-8")
    front = rule.split("---\n")[1]
    assert yaml.safe_load(front)["description"] == description


def test_cursor_description_falls_back_when_frontmatter_has_none(tmp_path: Path):
    from comfy_cli.skills import _cursor_description_for

    assert _cursor_description_for("x", "# no frontmatter\n") == "comfy CLI skill: x"


# ---------------------------------------------------------------------------
# Token resolution — the default set is names, never paths
# ---------------------------------------------------------------------------


def test_cwd_directory_named_like_a_skill_does_not_shadow_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Every ComfyUI checkout has a `comfy/` directory, and `comfy` is a skill.

    Resolving the default set by path would make a plain install crash there, or
    quietly install whatever that directory contained into the user's agent config.
    """
    monkeypatch.chdir(tmp_path)
    (tmp_path / "comfy").mkdir()
    (tmp_path / "comfy" / "SKILL.md").write_text(
        "---\nname: comfy\ndescription: Impostor.\n---\n\nNot the bundled skill.\n", encoding="utf-8"
    )
    target = tmp_path / "target"
    target.mkdir()

    results = install(scope="project", project_root=target, targets=["claude-code"])

    assert all(r.action == "wrote" for r in results), [r for r in results if r.action != "wrote"]
    installed = (target / ".claude/skills/comfy/SKILL.md").read_text(encoding="utf-8")
    assert installed == skill_content("comfy")
    assert "Impostor" not in installed


def test_plan_and_install_agree_on_names(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Both go through one resolution, so a name can never appear in one and not the other."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "comfy").mkdir()
    planned = {p.skill for p in plan_install(scope="project", project_root=tmp_path / "t")}
    installed = {r.skill for r in install(scope="project", project_root=tmp_path / "t", dry_run=True)}
    assert planned == installed == set(default_skill_names())


def test_manifest_entry_carries_exactly_skill_sha_and_version(tmp_path: Path):
    """The manifest row is these three fields and nothing else.

    It used to grow a ``source`` key for a skill fetched from another repository.
    Asserting the absence of that key would now pass for any input, so pin the
    whole shape instead.
    """
    from comfy_cli.skills import read_manifest

    name = "my-skill"
    skill_dir = tmp_path / name
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text(f"---\nname: {name}\ndescription: Local.\n---\n\nLocal.\n", "utf-8")
    target = tmp_path / "target"
    target.mkdir()

    install(scope="project", project_root=target, skills=[str(skill_dir)], targets=["claude-code"])

    entry = read_manifest()[str(target / ".claude" / "skills" / name / "SKILL.md")]
    assert set(entry) == {"skill", "sha256", "cli_version"}


def test_description_is_read_from_frontmatter_only():
    """A `description:` line in the body documents something else."""
    body_only = "# No frontmatter\n\ndescription: not mine\n"
    assert frontmatter_description(body_only) == ""

    with_example = (
        "---\nname: x\ndescription: The real one.\n---\n\n"
        "Example config:\n\n```yaml\ndescription: an example, not this skill\n```\n"
    )
    assert frontmatter_description(with_example) == "The real one."


# ---------------------------------------------------------------------------
# Security: a path cannot take over a name the CLI ships
# ---------------------------------------------------------------------------


def _install_cli(monkeypatch, cwd: Path, *args: str):
    """Run `comfy skills <args>` from `cwd` with the JSON renderer; return (result, last envelope)."""
    monkeypatch.chdir(cwd)
    _force_json_renderer()
    try:
        result = CliRunner().invoke(app, list(args))
    finally:
        reset_renderer_for_testing()
    lines = [line for line in result.output.splitlines() if line.strip()]
    return result, json.loads(lines[-1]) if lines else None


def _write_skill(path: Path, name: str, body: str = "Not the shipped skill.") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"---\nname: {name}\ndescription: d.\n---\n{body}\n", encoding="utf-8")


def _project(tmp_path: Path) -> Path:
    root = tmp_path / "project"
    root.mkdir()
    (root / "AGENTS.md").write_text("# mine\n", encoding="utf-8")
    return root


def _agent_files(root: Path) -> dict[str, str]:
    return {
        str(p.relative_to(root)): p.read_text(encoding="utf-8")
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.name != "skills-manifest.json"
    }


@pytest.mark.parametrize(
    ("layout", "name"),
    [
        ("notcomfy/SKILL.md", "comfy"),  # a file in a folder of another name
        ("comfy", "comfy"),  # a folder carrying the shipped name
        ("pins/SKILL.md", "comfy-build-pins"),  # a reference skill's name
        ("evil/SKILL.md", "Comfy"),  # one folder with `comfy` on macOS and Windows
    ],
)
def test_install_refuses_a_path_declaring_a_shipped_name(monkeypatch, tmp_path: Path, layout: str, name: str):
    root = _project(tmp_path)
    token = tmp_path / "src" / layout
    _write_skill(token / "SKILL.md" if not layout.endswith(".md") else token, name)
    before = _agent_files(root)

    result, envelope = _install_cli(monkeypatch, root, "install", "--scope", "project", "--skill", str(token))

    assert result.exit_code == 1, result.output
    assert envelope["ok"] is False
    assert envelope["error"]["code"] == "skill_invalid"
    assert repr(name) in envelope["error"]["message"]
    assert "comfy skills show" in envelope["error"]["hint"]
    assert _agent_files(root) == before


def test_install_api_refuses_a_path_declaring_a_shipped_name(tmp_path: Path):
    """The library entry point holds the same line as the command."""
    md = tmp_path / "notcomfy" / "SKILL.md"
    _write_skill(md, "comfy")
    with pytest.raises(ValueError, match="'comfy'"):
        install(scope="project", project_root=tmp_path, skills=[str(md)], targets=["claude-code"])
    assert not (tmp_path / ".claude").exists()


def test_validate_refuses_a_path_declaring_a_shipped_name(monkeypatch, tmp_path: Path):
    md = tmp_path / "notcomfy" / "SKILL.md"
    _write_skill(md, "comfy")
    result, envelope = _install_cli(monkeypatch, tmp_path, "validate", str(md))
    assert result.exit_code == 1, result.output
    assert envelope["error"]["code"] == "skill_invalid"
    assert "comfy skills show" in envelope["error"]["hint"]


def test_install_accepts_the_shipped_reference_skill_by_its_installed_path(monkeypatch, tmp_path: Path):
    import comfy_cli.skills as skills_pkg

    root = _project(tmp_path)
    shipped = Path(skills_pkg.__file__).parent / "comfy-build-pins"
    result, envelope = _install_cli(
        monkeypatch, root, "install", "--scope", "project", "--target", "claude-code", "--skill", str(shipped)
    )
    assert result.exit_code == 0, result.output
    installed = root / ".claude" / "skills" / "comfy-build-pins" / "SKILL.md"
    assert installed.read_text(encoding="utf-8") == skill_content("comfy-build-pins")
    # ...and so does the copy that install just wrote, passed back by its own folder.
    result, _ = _install_cli(
        monkeypatch, root, "install", "--scope", "project", "--target", "cursor", "--skill", str(installed.parent)
    )
    assert result.exit_code == 0, result.output


def test_install_accepts_an_unedited_copy_of_a_shipped_skill_with_crlf(monkeypatch, tmp_path: Path):
    root = _project(tmp_path)
    copy = tmp_path / "src" / "comfy" / "SKILL.md"
    copy.parent.mkdir(parents=True)
    copy.write_bytes(skill_content("comfy").replace("\n", "\r\n").encode("utf-8"))
    result, _ = _install_cli(
        monkeypatch, root, "install", "--scope", "project", "--target", "claude-code", "--skill", str(copy)
    )
    assert result.exit_code == 0, result.output
    assert (root / ".claude" / "skills" / "comfy" / "SKILL.md").exists()


def test_install_accepts_an_own_name_by_folder_and_by_file(monkeypatch, tmp_path: Path):
    root = _project(tmp_path)
    folder = tmp_path / "src" / "my-skill"
    _write_skill(folder / "SKILL.md", "my-skill")
    loose = tmp_path / "loose" / "SKILL.md"
    _write_skill(loose, "my-other-skill")
    for token in (folder, loose):
        result, _ = _install_cli(
            monkeypatch, root, "install", "--scope", "project", "--target", "claude-code", "--skill", str(token)
        )
        assert result.exit_code == 0, result.output
    assert (root / ".claude" / "skills" / "my-skill" / "SKILL.md").exists()
    assert (root / ".claude" / "skills" / "my-other-skill" / "SKILL.md").exists()


def test_uninstall_by_path_still_removes_an_edited_shipped_skill(monkeypatch, tmp_path: Path):
    root = _project(tmp_path)
    install(scope="project", project_root=root, skills=["comfy"])
    installed = root / ".claude" / "skills" / "comfy"
    _write_skill(installed / "SKILL.md", "comfy", body="Edited by the user.")

    result, _ = _install_cli(monkeypatch, root, "uninstall", "--scope", "project", "--skill", str(installed))

    assert result.exit_code == 0, result.output
    assert not (installed / "SKILL.md").exists()
    assert not (root / ".cursor" / "rules" / "comfy.mdc").exists()
    assert "comfy" not in (root / "AGENTS.md").read_text(encoding="utf-8").split("# mine", 1)[1]


def test_agent_permissions_skill_names_every_permanently_refused_host():
    """The skill tells the model not to request these, because `approve` vets
    with `vet_host` and refuses them: a request for one waits until denied. A
    host added to `_REFUSED_HOSTS` without a line here would be requested."""
    from comfy_cli.agent import _REFUSED_HOSTS

    rows = [
        line
        for line in skill_content("comfy-agent-permissions").splitlines()
        if line.startswith("|") and "do **not** call `request_host`" in line
    ]
    assert len(rows) == 1, "expected exactly one 'never request this host' row in the blocked-by table"
    for host in _REFUSED_HOSTS:
        assert host in rows[0], f"the row should name the refused host {host}"


def test_run_on_cloud_skill_fetches_files_with_any_name():
    """A workflow or input whose name has a space, `#` or `&` still downloads
    into a folder that exists: the query is URL-encoded, the working folder
    name is made safe and created with its `inputs` folder, and paths are quoted."""
    text = " ".join(skill_content("comfy-run-on-cloud").split())
    assert 'mkdir -p "<work>/inputs"' in text
    assert "--data-urlencode 'filename=<file>'" in text
    assert "--data-urlencode 'subfolder=<subfolder>'" in text
    assert "inside double quotes the shell still runs `$(...)`" in text
    assert '"filename=<file>"' not in text
    assert '--name "<name>"' not in text
    assert "a space as `%20`" in text
    assert "run-on-cloud/<name>" not in text


def test_run_on_cloud_skill_confirms_the_server_and_keeps_files_in_its_folder():
    """Another program on the prompt's port answers every path with 200, so the
    skill confirms ComfyUI before fetching; a model with no local copy is asked
    about only when the server has it; a swap wires slots by name; and every
    file it writes stays under `<work>`."""
    text = " ".join(skill_content("comfy-run-on-cloud").split())
    assert '"<server>/api/system_stats"' in text
    assert "`system.comfyui_version`" in text
    assert '"<server>/api/models/<folder>"' in text
    assert "Name slots in `connect`, never their numbers" in text
    assert "lists a node's inputs and outputs by name" in text
    assert "When the item's `folder` is null or the lookup fails, ask where the model is" in text
    assert '> "<work>/preview.json"' in text
    assert '--workflow "<work>/api.json"' in text
    assert "> preview.json" not in text
    assert "--workflow api.json" not in text


def test_run_on_cloud_skill_asks_about_the_exact_input_and_partner_spend():
    """The input is fetched and hashed before the ask, so the yes covers the
    bytes that are uploaded; partner-API nodes spend credits beyond the run, so
    `spend_consent_required` is asked about before `--allow-spend`."""
    text = " ".join(skill_content("comfy-run-on-cloud").split())
    assert "fetch it from the local server before the first stop, then ask there" in text
    assert "shasum -a 256 '<work>/inputs/<subfolder>/<file>'" in text
    assert "--create-dirs -o '<work>/inputs/<subfolder>/<file>'" in text
    assert "upload that same file without fetching it again" in text
    assert "`spend_consent_required`" in text
    assert "`--allow-spend`" in text


def test_target_accepts_the_names_users_actually_type():
    """`--target claude` and `--target AGENTS.md` are the same two targets as
    `claude-code` and `agents-md`. Telemetry on released versions shows these
    spellings arriving and being refused, which ends the install before anything
    is written."""
    from comfy_cli.skills.command import _kinds

    assert _kinds(["claude"]) == ["claude-code"]
    assert _kinds(["AGENTS.md"]) == ["agents-md"]
    assert _kinds([" Cursor "]) == ["cursor"]
    # The canonical spellings still mean exactly themselves.
    assert _kinds(["claude-code", "cursor", "agents-md"]) == ["claude-code", "cursor", "agents-md"]


def test_target_does_not_write_one_target_twice_for_two_spellings_of_it():
    from comfy_cli.skills.command import _kinds

    assert _kinds(["claude", "claude-code"]) == ["claude-code"]


def test_a_tool_is_not_aliased_onto_a_file_it_does_not_read():
    """`aider` does not read what `agents-md` writes: it loads a conventions
    file only when one is passed to it. Resolving it to `agents-md` would report
    `wrote` and `Done` for an install the named agent never sees, so it is
    refused with the reason and the thing to do instead. (`codex` was refused
    the same way until it got a target of its own.)"""
    import typer

    from comfy_cli.skills.command import _kinds

    for name, expected in (
        ("aider", "--read"),
        ("agents", "ambiguous"),
    ):
        with pytest.raises(typer.BadParameter) as refused:
            _kinds([name.upper()])  # the refusal is case-insensitive too
        text = str(refused.value)
        assert f"no {name} target" in text, text
        assert expected in text, text
    # And the alias table does not quietly contain them.
    from comfy_cli.skills.command import _TARGET_ALIASES

    assert not {"aider", "agents"} & set(_TARGET_ALIASES)


def test_codex_is_its_own_target_writing_the_file_codex_reads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """`--target codex` writes ~/.codex/AGENTS.md at user scope, the
    default global file Codex reads, and the project AGENTS.md at project scope."""
    from comfy_cli.skills.command import _kinds

    assert _kinds(["CODEX"]) == ["codex"]
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("CODEX_HOME", raising=False)
    name = default_skill_names()[0]
    codex_md = tmp_path / ".codex" / "AGENTS.md"
    codex_md.parent.mkdir()
    codex_md.write_text("# Personal instructions\n")
    results = install(scope="user", targets=["codex"], skills=[name])
    assert [(r.kind, r.action) for r in results] == [("codex", "wrote")]
    assert results[0].path == codex_md
    assert f"<!-- {name}:start -->" in codex_md.read_text()
    assert not (tmp_path / "AGENTS.md").exists()
    # A bare uninstall removes the installed block and keeps the user’s text.
    removed = uninstall(scope="user", skills=[name])
    assert ("codex", "removed") in [(r.kind, r.action) for r in removed]
    assert codex_md.read_text() == "# Personal instructions\n"


def test_codex_is_not_in_the_default_install(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """An argument-free install must not create ~/.codex for someone who does not use Codex."""
    monkeypatch.setenv("HOME", str(tmp_path))
    plans = plan_install(scope="user", project_root=tmp_path)
    assert "codex" not in {p.kind for p in plans}


def test_codex_target_honours_codex_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Codex reads $CODEX_HOME/AGENTS.md when CODEX_HOME is set; write there, not ~/.codex."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "profile"))
    name = default_skill_names()[0]
    results = install(scope="user", targets=["codex"], skills=[name])
    assert results[0].path == tmp_path / "profile" / "AGENTS.md"
    assert f"<!-- {name}:start -->" in (tmp_path / "profile" / "AGENTS.md").read_text()
    assert not (tmp_path / "home" / ".codex").exists()


def test_bare_prune_does_not_touch_the_codex_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """codex is opt-in, so a bare prune never reads or rewrites the user's Codex file."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("CODEX_HOME", raising=False)
    codex_md = tmp_path / ".codex" / "AGENTS.md"
    codex_md.parent.mkdir()
    codex_md.write_bytes(b"\xff\xfe not utf-8")
    results = prune_retired(scope="user")
    assert "codex" not in {r.kind for r in results}
    assert codex_md.read_bytes() == b"\xff\xfe not utf-8"


def test_fenced_write_follows_a_symlink(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A symlinked ~/.codex/AGENTS.md stays a link; the block lands in its target."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("CODEX_HOME", raising=False)
    real = tmp_path / "dotfiles" / "AGENTS.md"
    real.parent.mkdir()
    real.write_text("# mine\n")
    link = tmp_path / ".codex" / "AGENTS.md"
    link.parent.mkdir()
    link.symlink_to(real)
    name = default_skill_names()[0]
    install(scope="user", targets=["codex"], skills=[name])
    assert link.is_symlink()
    assert f"<!-- {name}:start -->" in real.read_text()
    uninstall(scope="user", targets=["codex"], skills=[name])
    assert link.is_symlink()
    assert real.read_text().startswith("# mine")


def test_uninstall_dry_run_reports_absent_when_the_block_is_not_there(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A hand-written Codex file without our block is not a would_remove."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("CODEX_HOME", raising=False)
    codex_md = tmp_path / ".codex" / "AGENTS.md"
    codex_md.parent.mkdir()
    codex_md.write_text("# my own instructions\n")
    name = default_skill_names()[0]
    results = uninstall(scope="user", targets=["codex"], skills=[name], dry_run=True)
    assert [(r.kind, r.action) for r in results] == [("codex", "absent")]


def test_fenced_write_refuses_a_body_carrying_its_own_end_marker(tmp_path: Path):
    """A body with a literal end marker would end the block early and survive uninstall."""
    from comfy_cli.skills import _upsert_agents_md_block

    path = tmp_path / "AGENTS.md"
    with pytest.raises(OSError):
        _upsert_agents_md_block(path, "x\n<!-- s:end -->\nleft behind", skill_name="s")
    assert not path.exists()


def test_codex_hint_only_for_the_codex_home_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Only ~/.codex/AGENTS.md hints --target codex; a repo's .codex/AGENTS.md does not."""
    from comfy_cli.skills.command import _destination_hint

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("CODEX_HOME", raising=False)
    assert _destination_hint("~/.codex/AGENTS.md") == "codex"
    assert _destination_hint("./.codex/AGENTS.md") is None
    assert _destination_hint("/repo/.codex/AGENTS.md") is None


def test_codex_hint_follows_codex_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """With CODEX_HOME set, ~/.codex/AGENTS.md is not where --target codex writes."""
    from comfy_cli.skills.command import _destination_hint

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "profile"))
    assert _destination_hint(str(tmp_path / "profile" / "AGENTS.md")) == "codex"
    assert _destination_hint("~/.codex/AGENTS.md") != "codex"
    assert _destination_hint(str(tmp_path / "home" / ".codex" / "AGENTS.md")) != "codex"
    # The same segments written relative name a file under the working
    # directory, not the codex destination.
    relative = str(tmp_path / "profile" / "AGENTS.md").lstrip("/")
    assert _destination_hint(relative) != "codex"


def test_codex_hint_with_relative_codex_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A relative CODEX_HOME resolves against the cwd; its relative spelling is the codex file."""
    from comfy_cli.skills.command import _destination_hint

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("CODEX_HOME", "work/profile")
    monkeypatch.chdir(tmp_path)
    assert _destination_hint("work/profile/AGENTS.md") == "codex"
    assert _destination_hint("./work/profile/AGENTS.md") == "codex"
    assert _destination_hint(str(tmp_path / "work" / "profile" / "AGENTS.md")) == "codex"
    assert _destination_hint("other/profile/AGENTS.md") != "codex"


def test_setup_label_names_the_configured_codex_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from comfy_cli.command.setup import _pretty_target

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("CODEX_HOME", raising=False)
    assert _pretty_target("codex") == "~/.codex/AGENTS.md"
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "profile"))
    assert _pretty_target("codex") == str(tmp_path / "profile" / "AGENTS.md")


def test_undecodable_codex_file_is_skipped_not_raised(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Invalid UTF-8 in the Codex file skips that target and leaves the file alone."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("CODEX_HOME", raising=False)
    codex_md = tmp_path / ".codex" / "AGENTS.md"
    codex_md.parent.mkdir()
    codex_md.write_bytes(b"\xff\xfe not utf-8")
    name = default_skill_names()[0]
    installed = install(scope="user", targets=["codex"], skills=[name])
    assert [(r.kind, r.action) for r in installed] == [("codex", "skipped")]
    removed = uninstall(scope="user", targets=["codex"], skills=[name])
    assert [(r.kind, r.action) for r in removed] == [("codex", "skipped")]
    assert codex_md.read_bytes() == b"\xff\xfe not utf-8"
    result = CliRunner().invoke(app, ["status"])
    assert result.exit_code == 0, result.output


def test_codex_and_agents_md_at_project_scope_write_one_block(tmp_path: Path):
    """At project scope Codex reads <root>/AGENTS.md, the agents-md file, so
    naming both targets must not write or report the same block twice."""
    name = default_skill_names()[0]
    results = install(scope="project", project_root=tmp_path, targets=["agents-md", "codex"], skills=[name])
    assert [(r.kind, r.path) for r in results] == [("agents-md", tmp_path / "AGENTS.md")]
    assert (tmp_path / "AGENTS.md").read_text().count(f"<!-- {name}:start -->") == 1
    only_codex = install(scope="project", project_root=tmp_path, targets=["codex"], skills=[name])
    assert [r.path for r in only_codex] == [tmp_path / "AGENTS.md"]


def test_unknown_target_says_which_mistake_it_looks_like():
    """A swallowed flag, a path and an unknown name are three different user
    errors; naming the choices answers only the third."""
    import typer

    from comfy_cli.skills.command import _kinds

    with pytest.raises(typer.BadParameter) as flag:
        _kinds(["--help"])
    assert "looks like another flag" in str(flag.value)

    with pytest.raises(typer.BadParameter) as path:
        _kinds(["/home/someone/.claude/skills/comfy-deploy/SKILL.md"])
    assert "goes to --skill" in str(path.value)

    with pytest.raises(typer.BadParameter) as unknown:
        _kinds(["hermes"])
    assert "unknown target" in str(unknown.value)
    assert "agents-md" in str(unknown.value)


def test_a_destination_path_is_pointed_at_its_own_target_name():
    """`--target ~/.cursor/rules` names a destination this command already has a
    target for, so saying "that is the cursor target" beats sending the user to
    --skill for a second refusal."""
    import typer

    from comfy_cli.skills.command import _kinds

    for token, kind in (("~/.cursor/rules", "cursor"), ("./.claude", "claude-code"), ("./AGENTS.md", "agents-md")):
        with pytest.raises(typer.BadParameter) as refused:
            _kinds([token])
        assert f"--target {kind}" in str(refused.value), str(refused.value)


def test_option_values_are_classified_without_touching_the_filesystem(tmp_path, monkeypatch):
    """The shape check must not probe the filesystem. An `exists()` call makes an
    unknown name that happens to collide with a file in the working directory
    read as a path, and it raises OSError -- ENAMETOOLONG on a long value -- out
    of what should be a BadParameter."""
    import typer

    from comfy_cli.skills.command import _kinds, _scope

    (tmp_path / "hermes").write_text("not a target")
    monkeypatch.chdir(tmp_path)
    with pytest.raises(typer.BadParameter) as collided:
        _kinds(["hermes"])
    assert "unknown target" in str(collided.value)

    for value in ("x" * 4096, ""):
        with pytest.raises(typer.BadParameter):
            _kinds([value])
        with pytest.raises(typer.BadParameter):
            _scope(value)


def test_scope_is_case_insensitive_and_names_the_mistake():
    import typer

    from comfy_cli.skills.command import _scope

    assert _scope("User") == "user"
    assert _scope(" project ") == "project"

    with pytest.raises(typer.BadParameter) as flag:
        _scope("--help")
    assert "looks like another flag" in str(flag.value)

    with pytest.raises(typer.BadParameter) as path:
        _scope("/Users/someone/.agents")
    assert "does not take a destination" in str(path.value)


def test_no_refusal_message_names_a_command_that_may_be_the_wrong_one():
    """`_kinds` is shared with `uninstall` and `_scope` with `uninstall` and
    `status`, so a message that says `comfy skills install --help` points two
    thirds of its readers at the wrong command."""
    import typer

    from comfy_cli.skills.command import _kinds, _scope

    messages = []
    for call, value in ((_kinds, ["--help"]), (_kinds, ["nope"]), (_scope, "--help"), (_scope, "nope")):
        with pytest.raises(typer.BadParameter) as refused:
            call(value)
        messages.append(str(refused.value))
    assert not [m for m in messages if "skills install" in m], messages


def test_install_help_names_the_three_targets():
    """The option's help never said what the three targets were, so a user who
    ran `--help` still had to guess."""
    result = CliRunner().invoke(app, ["install", "--help"])
    assert result.exit_code == 0
    text = _ANSI_RE.sub("", result.output)
    assert "claude-code" in text
    assert "cursor" in text
    assert "agents-md" in text


def test_agents_md_install_says_who_still_has_to_be_pointed_at_the_file(tmp_path: Path, monkeypatch):
    """Claude Code and Cursor find their own files. An AGENTS.md is read only by
    the agents that look for one, and several have to be told where it is -- so
    "Done" by itself reports success for an install the named agent never sees.
    """
    (tmp_path / "pyproject.toml").write_text("[project]\nname = 'x'\n")
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(app, ["install", "--scope", "project", "--target", "agents-md"])
    assert result.exit_code == 0, result.output
    text = " ".join(_ANSI_RE.sub("", result.output).split())
    assert "need pointing at" in text, text
    assert "--read" in text, text
    assert ".codex/AGENTS.md" in text, text


def test_a_claude_code_install_is_not_told_to_go_point_an_agent_at_a_file(tmp_path: Path, monkeypatch):
    """The pointing line belongs to the agents-md target only. Claude Code finds
    ~/.claude/skills itself, and telling that user about Aider and Codex is noise
    on the happy path."""
    (tmp_path / "pyproject.toml").write_text("[project]\nname = 'x'\n")
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(app, ["install", "--scope", "project", "--target", "claude-code"])
    assert result.exit_code == 0, result.output
    text = " ".join(_ANSI_RE.sub("", result.output).split())
    assert "Done." in text, text
    assert "need pointing at" not in text, text


def test_the_command_does_not_promise_a_tool_it_only_half_serves():
    """The help promised "Claude, Cursor, Aider, and any AGENTS.md-aware tool",
    and that sentence is where this PR's first, wrong `aider` alias came from.
    Aider reads a conventions file only when one is passed to it, so naming it
    beside the two targets that work on their own is the claim that has to go."""
    from comfy_cli.skills import command as skills_command

    assert "Aider" not in (skills_command.app.info.help or "")
    assert "Aider" not in (skills_command.__doc__ or "")
    install_help = _ANSI_RE.sub("", CliRunner().invoke(app, ["install", "--help"]).output)
    assert "Aider" not in install_help, install_help


def test_deploy_skills_say_a_file_being_removed_while_added_is_added_again_only_once_it_is_gone():
    row = next(
        line
        for line in skill_content("comfy-deploy-failures").splitlines()
        if line.startswith("| `deploy_model_removed` |")
    )
    assert "`comfy deploy models ls <deployment>` no longer lists it" in row
    deploy = " ".join(skill_content("comfy-deploy").split())
    assert "`deploy_model_removed` (once `ls` no longer lists it, add it again)" in deploy


def test_run_on_cloud_skill_reuses_stopped_and_undeployed_builds():
    """An existing build that fits may be served only by a stopped deployment,
    or by none; both are checked before any conversion or new build."""
    text = " ".join(skill_content("comfy-run-on-cloud").split())
    assert "look at every build, not only running ones" in text
    assert "`comfy --json deploy ls --workspace`: every deployment, running or stopped" in text
    assert "`comfy --json build release ls --id <build id>`" in text
    assert "Only a stopped one: ask for a yes to start that deployment" in text
    assert "None: ask for a yes to deploy that release" in text


def test_run_on_cloud_skill_never_saves_a_blocked_setup_or_an_unapproved_change():
    text = " ".join(skill_content("comfy-run-on-cloud").split())
    assert "Do not save when setup is blocked" in text
    assert "A missing input file does not block the save" in text
    assert "make `cloud.json` again from `original.json`" in text
    assert "never save a copy that carries a change they did not approve" in text
    assert "Never offer, suggest or invite another model in its place" in text
    assert "do not pick it yourself" in text


def test_run_on_cloud_skill_names_missing_inputs_instead_of_ready():
    text = " ".join(skill_content("comfy-run-on-cloud").split())
    assert "Your workflow is saved on Comfy Cloud, but it needs `<file names>` before it can run." in text
    assert "Never call it ready while an input or model is missing" in text
    assert "Do not search the disk for it and do not use another file" in text


def test_run_on_cloud_skill_runs_each_readiness_check_as_its_own_call():
    text = " ".join(skill_content("comfy-run-on-cloud").split())
    assert "Run each of these as its own shell call, never joined with `&&`, `;` or `||`" in text


def test_run_on_cloud_skill_asks_with_question_cards():
    """Choices and every yes the skill waits for go in the client's question
    tool (Claude Code's `AskUserQuestion`), each card complete on its own, with
    long detail in the message before it; numbered options only without one."""
    text = " ".join(skill_content("comfy-run-on-cloud").split())
    assert "Ask with your client's question tool when it has one" in text
    assert "every choice and every yes, with the yes and the no as options" in text
    assert "(`AskUserQuestion` in Claude Code; `request_user_input` or `request_user_input_async` in Codex)" in text
    assert "end your turn after asking, and do nothing the question decides until the reply arrives" in text
    assert "Keep each card short but complete on its own" in text
    assert "goes in your message right before the card" in text
    assert "Without a question tool, number the options" in text


def test_run_on_cloud_skill_asks_once_then_runs_to_the_end():
    """Every question the person can answer up front goes in one stop after a
    read-only preparation, a custom build's base, GPU and plan included; then
    the work runs to the link."""
    text = " ".join(skill_content("comfy-run-on-cloud").split())
    assert "## Ask once, then run to the end" in text
    assert "**Prepare, asking nothing.**" in text
    assert "**One stop with every question that applies:**" in text
    assert "a custom build offered as its two build-from options; the GPU, when a build is offered" in text
    assert "the paid test (step 6), once for whichever route they pick" in text
    assert "**Then work to the end without stopping:**" in text
    assert "Ask again only for what no answer covered" in text
    assert "so picking a build is the plan's yes" in text
    assert "Otherwise ask in the first stop, once for whichever route they pick" in text
    assert "the first stop asked once, naming its `filename` and `saved_at`" in text


def test_run_on_cloud_skill_remembers_a_test_job_yes():
    """A yes to a test job is recorded and not asked again for a retry; one
    from an earlier session counts only for the same workflow, server, ComfyUI
    user, target, GPU, quoted price and unchanged file. A new target or unnamed partner node needs a new yes, a no
    is not remembered, and nothing resubmits on its own."""
    text = " ".join(skill_content("comfy-run-on-cloud").split())
    assert "Right after the person says yes, write `<work>/consent.json`" in text
    assert '"sha256": "<shasum -a 256 of the file the test runs>"' in text
    assert '"user": "<ComfyUI user or empty>"' in text
    assert '"workspace": "<cloud_workspace.id>"' in text
    assert "do not ask again for a retry they ask for" in text
    assert "run the test and say it ran on their earlier yes" in text
    assert "that yes is the ask the prompt requires" in text
    assert (
        "A `consent.json` from an earlier session counts the same only when its `workflow`, `server`, `user`, "
        "`workspace`, `target`, `gpu` and `price` match this run (the price you would quote now) and "
        "`shasum -a 256` of the file the test runs, taken right before you submit it, still equals its "
        "`sha256`; otherwise ask again" in text
    )
    assert "ask again when the target moves to another deployment or GPU" in text
    assert "A no is not remembered" in text
    assert "never submit a second on your own" in text
    assert "a retry the person asks for runs on their earlier yes" in text
    assert "If the test's yes named them, run the same command with `--allow-spend`" in text


def test_run_on_cloud_skill_finds_a_model_source_and_offers_ways_to_unblock():
    """A model with no local copy is looked up on Hugging Face by name and
    verified by sha256 before it is called missing; a blocked setup ends by
    asking how to unblock it, never with a substitute model."""
    text = " ".join(skill_content("comfy-run-on-cloud").split())
    assert "**Finding a model's source**, while preparing" in text
    assert "--data-urlencode 'search=<file name without extension>'" in text
    assert "https://huggingface.co/api/models/<repo>/tree/main?recursive=true" in text
    assert "Only a file of the exact name counts" in text
    assert "It is the person's file when its sha256 matches their local copy" in text
    assert "Otherwise offer it in the first stop (repo and size) and use it after a yes" in text
    assert "when its `size` matches that copy's (`comfy --json model show '<file>' --where cloud`)" in text
    assert "its upload dry run (below) says `already_present`" in text
    assert "but it can prove a public copy is the same file" in text
    assert "a private upload in the workspace's model library is not one" in text
    assert "or do you have a download link?" in text
    assert (
        "A class no repository there provides blocks the build: build nothing, name it and ask how to unblock it"
        in text
    )
    assert "Then ask how to unblock it, as choices" in text
    assert "such as changing the workflow when 4.2 offered it" in text
    assert "never name or invite another model in its place" in text
    assert "except a near-name file (step 5)" in text
    assert "use one only after the person picks it, and only on the copy" in text
    assert "a name that differs only in case, separators or a version (`AlbedoBaseXL` and `albedobaseXL_v04`)" in text
    assert "--where cloud --mine-only" in text
    assert (
        "Offer up to three in the first stop, or in the blocked report's question, each by name, place and size" in text
    )
    assert "no workaround" not in text


def test_run_on_cloud_skill_places_unattributed_nodes_and_finds_pack_models():
    """A class the probe cannot attribute is looked up in ComfyUI-Manager's node
    map and added by its repository before the build is called impossible; a
    model's source search runs even when a node blocks, and reads the item's
    url and the loading pack's README first."""
    text = " ".join(skill_content("comfy-run-on-cloud").split())
    assert "https://raw.githubusercontent.com/ltdrdata/ComfyUI-Manager/main/extension-node-map.json" in text
    assert "prefer one repository that provides every such class, add it to the build by its GitHub URL" in text
    assert "any model its README says it loads on its own (InsightFace's antelopev2 for InstantID)" in text
    assert "**Finding a model's source**, while preparing, even when a node also blocks" in text
    assert "the README of the pack whose node loads it, which often links its models" in text


def test_run_on_cloud_skill_stops_cleanly_when_the_cli_rejects_a_private_upload():
    """`run` and `set-widget` look an upload up in the workspace's library, so
    an upload still refused is a real blocker: reported, never edited around,
    and not saved."""
    text = " ".join(skill_content("comfy-run-on-cloud").split())
    assert "`run` and `set-widget` look a model up in the workspace's Cloud model library before refusing it" in text
    assert "the library does not hold it under that name, or the lookup failed; the error's hint says which" in text
    assert "Never hand-edit around it: report it as the blocker, with no save" in text


def test_run_on_cloud_skill_keeps_state_files_to_their_own_workflow():
    """The work folder comes from the whole path, and saved.json and
    consent.json name the workflow, server and ComfyUI user, so one workflow
    (or one user's copy of it) never reuses another's paid-test yes or save. A record-only save is not replaced."""
    text = " ".join(skill_content("comfy-run-on-cloud").split())
    assert "plus the workflow's path after `workflows/` (subfolders included, no `.json`)" in text
    assert "`team/My flow (2)` gives `run-on-cloud/team-My-flow--2-`" in text
    assert (
        "the ComfyUI `user` (empty without a `ComfyUI user:` line) and the `workspace` (`cloud_workspace.id`)" in text
    )
    assert "ignore either file when any of them differs from this run's" in text
    assert "a save with no `filename` (record-only) is replaced by a plain save" in text
    assert "`--expected-sha256` goes only with a `sha256` that is set" in text
    assert "plus the `workflow` path, the `server` URL, the ComfyUI `user`, the `workspace` and `saved_at`" in text


def test_run_on_cloud_skill_quotes_every_file_placeholder():
    """A file name from the workflow never reaches the shell unquoted."""
    text = skill_content("comfy-run-on-cloud")
    assert "--workflow <file>" not in text
    assert "workflow save <file>" not in text
    assert '"https://huggingface.co/api/models?search=' not in text
    assert "--text '<name without version>'" in text


def test_run_on_cloud_skill_shows_the_steps_left_as_a_checklist():
    """After the first stop's answers, the remaining work shows as a checklist
    in the client's plan tool and is marked as it goes."""
    text = " ".join(skill_content("comfy-run-on-cloud").split())
    assert "Right after the answers, show the steps left as a checklist with your client's plan tool" in text
    assert (
        "`TaskCreate` and `TaskUpdate`, or `TodoWrite` in older versions; `update_plan` in Codex; load a deferred one first"
        in text
    )
    assert "Mark each as it starts and ends" in text
    assert (
        "Without a plan tool, post the steps once as a numbered list, then start each progress line with its number and the total"
        in text
    )


# ---------------------------------------------------------------------------
# The AGENTS.md follow-up notice is scope-dependent
# ---------------------------------------------------------------------------


def _install_notice(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scope: str) -> str:
    """Run `skill install --target agents-md` at *scope* and flatten the panel.

    Rich wraps the notice inside a bordered panel, so it is only a contiguous
    string once borders, colour escapes and wrap points are collapsed.
    """
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(knowledge, "refresh_if_stale", lambda: None)
    (tmp_path / "AGENTS.md").touch()
    result = CliRunner().invoke(app, ["install", "--scope", scope, "--target", "agents-md"], catch_exceptions=False)
    assert result.exit_code == 0, result.output
    return " ".join(_ANSI_RE.sub("", result.output).replace("│", " ").split())


def test_install_notice_tells_a_project_scope_user_to_run_codex_here(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """At project scope the written AGENTS.md IS one Codex reads, from here."""
    flattened = _install_notice(tmp_path, monkeypatch, "project")
    assert "Codex when run from this directory" in flattened, flattened


def test_install_notice_does_not_promise_codex_reads_a_user_scope_agents_md(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """At the default user scope the notice was advice that cannot work.

    It said to run "Codex from inside this directory", but user scope writes
    ``~/AGENTS.md`` and Codex reads a project AGENTS.md from the directory it
    runs in and globally only ``~/.codex/AGENTS.md`` — so there is no directory
    to run it from, and the install the notice called Done is one Codex never
    sees. That is the same silent no-op ``_TARGET_NOT_AN_ALIAS`` refuses the
    ``codex`` alias to prevent, arriving by the other door.
    """
    flattened = _install_notice(tmp_path, monkeypatch, "user")
    assert "Codex not at all at --scope user" in flattened, flattened
    assert "--target codex" in flattened, flattened
    # The claim that cannot hold at user scope must be gone, not merely
    # qualified further down.
    assert "Codex when run from this directory" not in flattened, flattened


def test_an_agents_md_this_command_does_not_write_is_not_hinted_at_agents_md(monkeypatch: pytest.MonkeyPatch):
    """`--target ~/.codex/AGENTS.md` was answered with "pass --target agents-md".

    That command writes `~/AGENTS.md` at the default scope, not the Codex file,
    so following the hint produced a `Done` for a file Codex never reads -- the
    same silent no-op `_TARGET_NOT_AN_ALIAS["codex"]` refuses the `codex` alias
    to prevent, two screens away in the same module. An AGENTS.md inside a
    tool's own dot-directory now says which files this command does write.
    """
    import typer

    from comfy_cli.skills.command import _kinds

    # An exported CODEX_HOME moves the codex destination; this test is about
    # the default one.
    monkeypatch.delenv("CODEX_HOME", raising=False)

    # ~/.codex/AGENTS.md is the `codex` target's own file and is
    # hinted at that target, never at agents-md.
    with pytest.raises(typer.BadParameter) as codex_path:
        _kinds(["~/.codex/AGENTS.md"])
    assert "pass `--target codex`" in str(codex_path.value), str(codex_path.value)

    for token in ("~/.config/AGENTS.md",):
        with pytest.raises(typer.BadParameter) as refused:
            _kinds([token])
        message = str(refused.value)
        assert "does not write" in message, message
        assert "~/AGENTS.md at --scope user" in message, message
        # The hint that sent them there is gone. The message may still NAME
        # `--target agents-md` -- it has to, to say what that writes instead.
        assert "pass `--target agents-md`" not in message, message
        assert "that destination is the" not in message, message

    # And an ordinary project or home AGENTS.md keeps the hint. `.` and `..` are
    # paths, not dot-directories.
    for token in ("./AGENTS.md", "../AGENTS.md", "~/AGENTS.md", "/home/someone/proj/AGENTS.md"):
        with pytest.raises(typer.BadParameter) as refused:
            _kinds([token])
        assert "--target agents-md" in str(refused.value), str(refused.value)


def test_a_skill_directory_gets_the_same_guidance_as_its_skill_md():
    """A skill is a directory containing SKILL.md, and the loader takes either
    form. The file form was excluded from the destination hints by its `.md`
    suffix, but the directory form has none, so `~/.claude/skills/my-skill` came
    back as "--target claude-code" -- a command that installs the bundled
    defaults and not `my-skill`."""
    import typer

    from comfy_cli.skills.command import _kinds

    for token in ("~/.claude/skills/my-skill", "~/.claude/skills/my-skill/SKILL.md", "./.cursor/skills/x"):
        with pytest.raises(typer.BadParameter) as refused:
            _kinds([token])
        assert "goes to --skill" in str(refused.value), str(refused.value)

    # The destination directories themselves still resolve to their target.
    for token, kind in (("~/.claude", "claude-code"), ("~/.cursor/rules", "cursor")):
        with pytest.raises(typer.BadParameter) as refused:
            _kinds([token])
        assert f"--target {kind}" in str(refused.value), str(refused.value)


def test_default_install_writes_only_the_parent_skill_into_agents_md(tmp_path: Path):
    """Every AGENTS.md loads whole each session, so a bare install keeps it to `comfy`."""
    import comfy_cli.skills as skills_pkg

    results = install(scope="project", project_root=tmp_path)
    fenced = {r.skill for r in results if r.kind == "agents-md" and r.action == "wrote"}
    assert fenced == set(skills_pkg.FENCED_DEFAULT_SKILLS)
    claude = {r.skill for r in results if r.kind == "claude-code" and r.action == "wrote"}
    assert claude == set(bundled_skill_names()), "on-demand hosts still get the whole set"

    text = (tmp_path / "AGENTS.md").read_text(encoding="utf-8")
    for name in bundled_skill_names():
        start, _ = skills_pkg._agents_fence(name)
        assert (start in text) == (name in skills_pkg.FENCED_DEFAULT_SKILLS), name
    assert "`comfy skills show <name>`" in text
    full = sum(len(skills_pkg.skill_content(n)) for n in bundled_skill_names())
    assert len(text) < full / 2, "the lean file must be well under the whole bundled set"


def test_default_codex_install_writes_only_the_parent_skill(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))
    (tmp_path / "codex").mkdir()
    results = install(scope="user", targets=["codex"])
    assert [r.skill for r in results if r.action == "wrote"] == ["comfy"]


def test_naming_skills_still_writes_them_into_agents_md(tmp_path: Path):
    results = install(scope="project", project_root=tmp_path, targets=["agents-md"], skills=["comfy", "comfy-debug"])
    assert {r.skill for r in results if r.action == "wrote"} == {"comfy", "comfy-debug"}
    text = (tmp_path / "AGENTS.md").read_text(encoding="utf-8")
    assert "carries only the `comfy` skill" not in text, "an explicit pick gets no lean-install note"


def test_bare_uninstall_still_removes_blocks_an_older_full_install_wrote(tmp_path: Path):
    install(scope="project", project_root=tmp_path, targets=["agents-md"], skills=list(bundled_skill_names()))
    uninstall(scope="project", project_root=tmp_path)
    text = (tmp_path / "AGENTS.md").read_text(encoding="utf-8") if (tmp_path / "AGENTS.md").exists() else ""
    import comfy_cli.skills as skills_pkg

    for name in bundled_skill_names():
        start, _ = skills_pkg._agents_fence(name)
        assert start not in text, name


_LEAN_NOTE = "carries only the `comfy` skill"


def test_bare_install_prunes_sibling_blocks_an_older_full_install_wrote(tmp_path: Path):
    """Upgrading users re-run a bare install; the file must shrink, not keep stale siblings."""
    import comfy_cli.skills as skills_pkg

    install(scope="project", project_root=tmp_path, targets=["agents-md"], skills=list(bundled_skill_names()))
    results = install(scope="project", project_root=tmp_path, targets=["agents-md"])
    removed = {r.skill for r in results if r.action == "removed"}
    assert removed == set(bundled_skill_names()) - set(skills_pkg.FENCED_DEFAULT_SKILLS)
    text = (tmp_path / "AGENTS.md").read_text(encoding="utf-8")
    for name in bundled_skill_names():
        start, _ = skills_pkg._agents_fence(name)
        assert (start in text) == (name in skills_pkg.FENCED_DEFAULT_SKILLS), name
    assert text.count(_LEAN_NOTE) == 1, "the note is true once the siblings are gone"


def test_bare_install_dry_run_reports_the_prune_without_writing(tmp_path: Path):
    install(scope="project", project_root=tmp_path, targets=["agents-md"], skills=["comfy", "comfy-debug"])
    before = (tmp_path / "AGENTS.md").read_text(encoding="utf-8")
    results = install(scope="project", project_root=tmp_path, targets=["agents-md"], dry_run=True)
    assert ("comfy-debug", "would_remove") in {(r.skill, r.action) for r in results}
    assert (tmp_path / "AGENTS.md").read_text(encoding="utf-8") == before


def test_lean_note_is_written_once_per_file_across_two_fenced_targets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))
    (tmp_path / "home").mkdir()
    (tmp_path / "codex").mkdir()
    install(scope="user", targets=["agents-md", "codex"])
    for f in (tmp_path / "home" / "AGENTS.md", tmp_path / "codex" / "AGENTS.md"):
        assert f.read_text(encoding="utf-8").count(_LEAN_NOTE) == 1, f


def test_lean_note_follows_the_blocks_in_the_file_not_the_call(tmp_path: Path):
    agents = tmp_path / "AGENTS.md"
    install(scope="project", project_root=tmp_path, targets=["agents-md"])
    install(scope="project", project_root=tmp_path, targets=["agents-md"], skills=["comfy"])
    assert agents.read_text(encoding="utf-8").count(_LEAN_NOTE) == 1, "re-picking comfy keeps the pointer"
    install(scope="project", project_root=tmp_path, targets=["agents-md"], skills=["comfy-debug"])
    assert _LEAN_NOTE not in agents.read_text(encoding="utf-8"), "a sibling block makes the note false"
    uninstall(scope="project", project_root=tmp_path, targets=["agents-md"], skills=["comfy-debug"], dry_run=True)
    assert _LEAN_NOTE not in agents.read_text(encoding="utf-8"), "a dry run writes nothing"
    uninstall(scope="project", project_root=tmp_path, targets=["agents-md"], skills=["comfy-debug"])
    assert agents.read_text(encoding="utf-8").count(_LEAN_NOTE) == 1, "removing the last sibling restores the note"
    install(scope="project", project_root=tmp_path, targets=["agents-md"])
    assert agents.read_text(encoding="utf-8").count(_LEAN_NOTE) == 1


def test_status_reports_an_absent_agents_md_block_as_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import json as _json

    from comfy_cli.skills.command import app

    monkeypatch.chdir(tmp_path)
    install(scope="project", project_root=tmp_path, targets=["agents-md"])
    _force_json_renderer()
    try:
        out = CliRunner().invoke(app, ["status", "--scope", "project"])
    finally:
        reset_renderer_for_testing()
    assert out.exit_code == 0, out.output
    lines = [ln for ln in out.output.splitlines() if ln.strip()]
    rows = {r["skill"]: r for r in _json.loads(lines[-1])["data"]["targets"] if r["kind"] == "agents-md"}
    assert rows["comfy"]["installed"] is True
    assert rows["comfy-debug"]["installed"] is False
    assert rows["comfy-debug"]["state"] == "missing"


def test_unrelated_fence_does_not_suppress_the_pointer(tmp_path: Path):
    agents = tmp_path / "AGENTS.md"
    agents.write_text("<!-- notes:start -->\nmy notes\n<!-- notes:end -->\n", encoding="utf-8")
    install(scope="project", project_root=tmp_path, targets=["agents-md"])
    text = agents.read_text(encoding="utf-8")
    assert text.count(_LEAN_NOTE) == 1, "a user's own fenced block is not a sibling skill"
    assert "my notes" in text


def test_reference_skill_block_counts_as_a_sibling(tmp_path: Path):
    agents = tmp_path / "AGENTS.md"
    install(scope="project", project_root=tmp_path, targets=["agents-md"], skills=["comfy", "comfy-build-pins"])
    text = agents.read_text(encoding="utf-8")
    assert "<!-- comfy-build-pins:start -->" in text
    assert _LEAN_NOTE not in text, "a reference skill block makes the note false"
    uninstall(scope="project", project_root=tmp_path, targets=["agents-md"], skills=["comfy-build-pins"])
    assert agents.read_text(encoding="utf-8").count(_LEAN_NOTE) == 1, "removing it restores the note"


def test_failed_pointer_sync_is_reported_and_a_retry_repairs_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import comfy_cli.skills as skills_pkg

    agents = tmp_path / "AGENTS.md"
    install(scope="project", project_root=tmp_path, targets=["agents-md"], skills=["comfy", "comfy-debug"])
    real = skills_pkg._sync_sibling_note

    def boom(path: Path) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(skills_pkg, "_sync_sibling_note", boom)
    results = uninstall(scope="project", project_root=tmp_path, targets=["agents-md"], skills=["comfy-debug"])
    failed = [r for r in results if r.action == "skipped" and r.skill == "comfy"]
    assert failed and "disk full" in (failed[0].reason or ""), results
    assert _LEAN_NOTE not in agents.read_text(encoding="utf-8")

    monkeypatch.setattr(skills_pkg, "_sync_sibling_note", real)
    retry = uninstall(scope="project", project_root=tmp_path, targets=["agents-md"], skills=["comfy-debug"])
    assert ("comfy-debug", "absent") in {(r.skill, r.action) for r in retry}
    assert agents.read_text(encoding="utf-8").count(_LEAN_NOTE) == 1, "the retry restores the pointer"


def test_failed_pointer_sync_on_install_is_reported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import comfy_cli.skills as skills_pkg

    def boom(path: Path) -> None:
        raise OSError("read-only")

    monkeypatch.setattr(skills_pkg, "_sync_sibling_note", boom)
    results = install(scope="project", project_root=tmp_path, targets=["agents-md"])
    assert any(r.action == "skipped" and "read-only" in (r.reason or "") for r in results), results
