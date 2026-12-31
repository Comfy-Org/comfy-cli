"""Trusted-origin validation and contained downloads for deployment outputs."""

from __future__ import annotations

import ipaddress
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Final

from comfy_cli.command.build_spec import JsonObject
from comfy_cli.command.transfer import (
    _AUTH_HEADERS_TO_STRIP,
    _MAX_REDIRECTS,
    _collision_safe_path,
    _stream_http_one,
)
from comfy_cli.credentials import DataPlaneToken
from comfy_cli.deploy_api_errors import DeployAPIError
from comfy_cli.http import build_http_only_opener
from comfy_cli.output.renderer import Renderer

_HOST_SUFFIXES_ENV: Final = "COMFY_DEPLOY_HOST_SUFFIXES"
_STORAGE_ORIGINS_ENV: Final = "COMFY_DEPLOY_STORAGE_ORIGINS"
_DEPLOY_URL_ENV: Final = "COMFY_DEPLOY_URL"
_PUBLISHED_CLOUD_AUTHORITIES: Final[dict[str, str]] = {
    "https://cloud.comfy.org": ".run.comfy.app",
    "https://api.comfy.org": ".run.comfy.app",
    "https://stagingcloud.comfy.org": ".stg.run.comfy.app",
    "https://stagingapi.comfy.org": ".stg.run.comfy.app",
}
_PUBLISHED_DEPLOY_AUTHORITIES: Final[dict[str, str]] = {
    "https://platformapi.comfy.org": ".run.comfy.app",
    "https://stagingplatformapi.comfy.org": ".stg.run.comfy.app",
}
_DEFAULT_STORAGE_ORIGINS: Final = "https://storage.googleapis.com"
_LDH_LABEL: Final = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\Z")


class DeployEndpointUnknownError(DeployAPIError):
    code = "deploy_endpoint_unknown"

    def __init__(self, message: str, *, details: JsonObject | None = None) -> None:
        super().__init__(self.code, message, details=details)


def _normalized_dns_name(hostname: str) -> str:
    try:
        labels = tuple(label.encode("idna").decode("ascii").lower() for label in hostname.rstrip(".").split("."))
    except UnicodeError as error:
        raise DeployEndpointUnknownError(
            "the deployment service returned an invalid internationalized hostname"
        ) from error
    if len(labels) < 2 or any(not _LDH_LABEL.fullmatch(label) for label in labels):
        raise DeployEndpointUnknownError("the deployment service returned an invalid DNS hostname")
    normalized = ".".join(labels)
    if len(normalized) > 253:
        raise DeployEndpointUnknownError("the deployment service returned an overlong DNS hostname")
    return normalized


def _normalized_host(hostname: str) -> str:
    try:
        address = ipaddress.ip_address(hostname)
    except ValueError:
        return _normalized_dns_name(hostname)
    return f"[{address.compressed}]" if address.version == 6 else address.compressed


def _parsed_port(parsed: urllib.parse.SplitResult) -> int | None:
    try:
        return parsed.port
    except ValueError as error:
        raise DeployEndpointUnknownError("the server returned a URL with an invalid port") from error


def _canonical_origin(url: str, *, allow_port: bool) -> str:
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme.lower() != "https" or parsed.hostname is None:
        raise DeployEndpointUnknownError("the server returned a non-HTTPS origin")
    if parsed.username is not None or parsed.password is not None:
        raise DeployEndpointUnknownError("the server returned an origin containing userinfo")
    port = _parsed_port(parsed)
    if not allow_port and port not in {None, 443}:
        raise DeployEndpointUnknownError("the deployment endpoint uses an untrusted explicit port")
    host = _normalized_host(parsed.hostname)
    return f"https://{host}" if port in {None, 443} else f"https://{host}:{port}"


def _configured_values(name: str, default: str) -> tuple[str, ...]:
    raw = os.environ.get(name)
    selected = default if raw is None else raw
    values = tuple(item.strip() for item in selected.split(",") if item.strip())
    if not values:
        raise DeployEndpointUnknownError(f"{name} must contain at least one trusted value", details={"variable": name})
    return values


def _explicit_cloud_base_url() -> str | None:
    override = os.environ.get("COMFY_CLOUD_BASE_URL")
    if override and override.strip():
        return override.strip().rstrip("/")
    try:
        from comfy_cli.cloud import CONFIG_KEY_BASE_URL
        from comfy_cli.config_manager import ConfigManager

        stored = ConfigManager().get(CONFIG_KEY_BASE_URL)
        if isinstance(stored, str) and stored.strip():
            return stored.strip().rstrip("/")
    except Exception:  # noqa: BLE001
        pass
    return None


def _sanitized_authority_diagnostic(raw_url: str) -> str:
    """Return ``scheme://host[:port]`` with userinfo, path, query, and fragment stripped."""
    try:
        parsed = urllib.parse.urlsplit(raw_url.strip())
    except ValueError:
        return "<invalid-url>"
    scheme = parsed.scheme.lower()
    hostname = parsed.hostname
    if not scheme or not hostname:
        return "<invalid-url>"
    host_display = f"[{hostname}]" if ":" in hostname else hostname
    try:
        port = parsed.port
    except ValueError:
        return f"{scheme}://{host_display}"
    return f"{scheme}://{host_display}:{port}" if port is not None else f"{scheme}://{host_display}"


def _authority_suffix(
    raw_url: str,
    *,
    allow_path: bool,
    table: dict[str, str],
    label: str,
    detail_key: str,
) -> tuple[str, str]:
    safe_display = _sanitized_authority_diagnostic(raw_url)
    try:
        parsed = urllib.parse.urlsplit(raw_url)
    except ValueError as error:
        raise DeployEndpointUnknownError(
            f"no published deployment host suffix is configured for {label} ({detail_key}={safe_display})",
            details={detail_key: safe_display, "variable": _HOST_SUFFIXES_ENV},
        ) from error
    if (not allow_path and parsed.path not in {"", "/"}) or parsed.query or parsed.fragment:
        raise DeployEndpointUnknownError(
            f"no published deployment host suffix is configured for {label} ({detail_key}={safe_display})",
            details={detail_key: safe_display, "variable": _HOST_SUFFIXES_ENV},
        )
    try:
        origin = _canonical_origin(raw_url, allow_port=False)
    except DeployEndpointUnknownError as error:
        raise DeployEndpointUnknownError(
            f"no published deployment host suffix is configured for {label} ({detail_key}={safe_display})",
            details={detail_key: safe_display, "variable": _HOST_SUFFIXES_ENV},
        ) from error
    suffix = table.get(origin)
    if suffix is None:
        raise DeployEndpointUnknownError(
            f"no published deployment host suffix is configured for {label} {origin}",
            details={detail_key: origin, "variable": _HOST_SUFFIXES_ENV},
        )
    return (origin, suffix)


def _published_deploy_suffix(raw_url: str) -> tuple[str, str] | None:
    """Return ``(origin, suffix)`` when *raw_url* names a published deploy control plane."""
    try:
        parsed = urllib.parse.urlsplit(raw_url)
    except ValueError:
        return None
    if parsed.query or parsed.fragment:
        return None
    try:
        origin = _canonical_origin(raw_url, allow_port=False)
    except DeployEndpointUnknownError:
        return None
    suffix = _PUBLISHED_DEPLOY_AUTHORITIES.get(origin)
    if suffix is None:
        return None
    return (origin, suffix)


def _default_host_suffix(*, sign_in_base_url: str | None = None) -> str:
    from comfy_cli.cloud import get_base_url

    selected: list[tuple[str, str, str]] = []
    if sign_in_base_url and sign_in_base_url.strip():
        clean = sign_in_base_url.strip().rstrip("/")
        origin, suffix = _authority_suffix(
            clean,
            allow_path=False,
            table=_PUBLISHED_CLOUD_AUTHORITIES,
            label="sign-in Cloud authority",
            detail_key="sign_in_base_url",
        )
        selected.append(("sign_in_base_url", origin, suffix))
    deploy_url = os.environ.get(_DEPLOY_URL_ENV)
    if deploy_url and deploy_url.strip():
        published_deploy = _published_deploy_suffix(deploy_url.strip().rstrip("/"))
        if published_deploy is not None:
            selected.append(("deploy_url", published_deploy[0], published_deploy[1]))
    explicit_cloud = _explicit_cloud_base_url()
    if explicit_cloud is not None:
        origin, suffix = _authority_suffix(
            explicit_cloud,
            allow_path=False,
            table=_PUBLISHED_CLOUD_AUTHORITIES,
            label="Cloud authority",
            detail_key="cloud_base_url",
        )
        selected.append(("cloud_base_url", origin, suffix))

    if not selected:
        default_cloud = get_base_url()
        _, suffix = _authority_suffix(
            default_cloud,
            allow_path=False,
            table=_PUBLISHED_CLOUD_AUTHORITIES,
            label="Cloud authority",
            detail_key="cloud_base_url",
        )
        return suffix

    suffixes = {suffix for _, _, suffix in selected}
    if len(suffixes) > 1:
        authorities = {key: url for key, url, _ in selected}
        raise DeployEndpointUnknownError(
            "conflicting Cloud and deploy authorities select different environments; "
            "align COMFY_CLOUD_BASE_URL and COMFY_DEPLOY_URL with the credential environment",
            details={**authorities, "variable": _HOST_SUFFIXES_ENV},
        )
    return selected[0][2]


def _configured_host_suffixes(*, sign_in_base_url: str | None = None) -> tuple[str, ...]:
    raw_override = os.environ.get(_HOST_SUFFIXES_ENV)
    default_suffix = "" if raw_override is not None else _default_host_suffix(sign_in_base_url=sign_in_base_url)
    normalized: list[str] = []
    for raw in _configured_values(_HOST_SUFFIXES_ENV, default_suffix):
        if not raw.startswith("."):
            raise DeployEndpointUnknownError(
                f"{_HOST_SUFFIXES_ENV} contains an invalid DNS suffix",
                details={"variable": _HOST_SUFFIXES_ENV, "suffix": raw},
            )
        normalized.append(f".{_normalized_dns_name(raw[1:])}")
    return tuple(normalized)


def _with_deployment_id(error: DeployEndpointUnknownError, deployment_id: str) -> DeployEndpointUnknownError:
    details: JsonObject = {"deployment_id": deployment_id, **error.details}
    message = str(error)
    if deployment_id not in message:
        message = f"{message} (deployment {deployment_id})"
    return DeployEndpointUnknownError(message, details=details)


def validate_endpoint_origin(
    deployment_id: str,
    endpoint_url: str | None,
    *,
    sign_in_base_url: str | None = None,
) -> str:
    if not endpoint_url:
        raise DeployEndpointUnknownError(
            f"deployment {deployment_id} has no conforming endpointUrl",
            details={"deployment_id": deployment_id},
        )
    try:
        parsed = urllib.parse.urlsplit(endpoint_url)
        origin = _canonical_origin(endpoint_url, allow_port=False)
        if parsed.path not in {"", "/"} or parsed.query or parsed.fragment:
            raise DeployEndpointUnknownError(
                "the deployment endpoint must be an origin without a path, query, or fragment",
                details={"deployment_id": deployment_id},
            )
        try:
            normalized_id = _normalized_dns_name(f"{deployment_id}.invalid").removesuffix(".invalid")
        except DeployEndpointUnknownError as error:
            raise DeployEndpointUnknownError(
                f"deployment {deployment_id} does not have a conforming DNS hostname",
                details={"deployment_id": deployment_id, "endpoint_origin": origin},
            ) from error
        hostname = urllib.parse.urlsplit(origin).hostname
        if hostname is None:
            raise DeployEndpointUnknownError(
                "the deployment endpoint has no hostname",
                details={"deployment_id": deployment_id},
            )
        trusted = False
        for suffix in _configured_host_suffixes(sign_in_base_url=sign_in_base_url):
            if hostname.endswith(suffix):
                prefix = hostname.removesuffix(suffix)
                trusted = prefix == normalized_id and "." not in prefix
                if trusted:
                    break
        if not trusted:
            raise DeployEndpointUnknownError(
                f"the server-returned endpointUrl for deployment {deployment_id} is outside the trusted deployment host suffixes",
                details={"deployment_id": deployment_id, "endpoint_origin": origin, "variable": _HOST_SUFFIXES_ENV},
            )
        return origin
    except DeployEndpointUnknownError as error:
        if error.details.get("deployment_id") == deployment_id and deployment_id in str(error):
            raise
        raise _with_deployment_id(error, deployment_id) from error


def configured_storage_origins() -> frozenset[str]:
    origins: set[str] = set()
    for raw in _configured_values(_STORAGE_ORIGINS_ENV, _DEFAULT_STORAGE_ORIGINS):
        parsed = urllib.parse.urlsplit(raw)
        if parsed.path or parsed.query or parsed.fragment:
            raise DeployEndpointUnknownError(
                f"{_STORAGE_ORIGINS_ENV} accepts exact origins without paths, queries, or fragments",
                details={"variable": _STORAGE_ORIGINS_ENV, "origin": raw},
            )
        origins.add(_canonical_origin(raw, allow_port=True))
    return frozenset(origins)


def validate_output_url(url: str, endpoint_origin: str, storage_origins: frozenset[str]) -> str:
    origin = _canonical_origin(url, allow_port=True)
    if origin != endpoint_origin and origin not in storage_origins:
        raise DeployEndpointUnknownError(
            f"output origin {origin} is not trusted; extend {_STORAGE_ORIGINS_ENV} to allow it",
            details={"origin": origin, "variable": _STORAGE_ORIGINS_ENV},
        )
    return origin


def urls_need_credential(urls: list[str], endpoint_origin: str) -> bool:
    """True when any output URL is on the deployment endpoint, which answers
    only to the caller's bearer token. Storage-origin links open without it.
    A URL whose origin cannot be read counts as needing it: the safe answer
    for a tool deciding whether it can open the link."""
    for url in urls:
        try:
            if _canonical_origin(url, allow_port=True) == endpoint_origin:
                return True
        except DeployEndpointUnknownError:
            return True
    return False


def resolve_endpoint_link(endpoint_origin: str, reference: str) -> str:
    resolved = urllib.parse.urljoin(f"{endpoint_origin}/", reference)
    if _canonical_origin(resolved, allow_port=False) != endpoint_origin:
        raise DeployEndpointUnknownError(
            "a job follow-up link points outside the deployment endpoint origin",
            details={"endpoint_origin": endpoint_origin, "rejected_url": resolved},
        )
    return resolved


class DeploymentRedirectHandler(urllib.request.HTTPRedirectHandler):
    max_redirections = _MAX_REDIRECTS

    def __init__(self, allowed_origins: frozenset[str]) -> None:
        super().__init__()
        self._allowed_origins = allowed_origins

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        try:
            origin = _canonical_origin(newurl, allow_port=True)
            if origin not in self._allowed_origins:
                raise DeployEndpointUnknownError(
                    f"redirect origin {origin} is not trusted; extend {_STORAGE_ORIGINS_ENV} to allow it"
                )
        except DeployEndpointUnknownError as error:
            raise urllib.error.URLError(str(error)) from error
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected is None:
            return None
        for source in (redirected.headers, redirected.unredirected_hdrs):
            for key in tuple(source):
                if key.lower() in _AUTH_HEADERS_TO_STRIP:
                    del source[key]
        return redirected


def safe_output_path(output_dir: Path, original_name: str) -> Path:
    posix_name = PurePosixPath(original_name)
    windows_name = PureWindowsPath(original_name)
    if (
        not original_name
        or posix_name.is_absolute()
        or windows_name.is_absolute()
        or windows_name.drive
        or ".." in posix_name.parts
        or ".." in windows_name.parts
    ):
        raise DeployAPIError(
            "deploy_server_error",
            "the data-plane job returned an unsafe output name",
            details={"name": original_name},
        )
    basename = PureWindowsPath(posix_name.name).name
    if not basename:
        raise DeployAPIError("deploy_server_error", "the data-plane job returned an empty output name")
    root = output_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    candidate = (root / basename).resolve()
    if not candidate.is_relative_to(root):
        raise DeployAPIError(
            "deploy_server_error",
            "the data-plane output path escapes the output directory",
            details={"name": original_name},
        )
    return _collision_safe_path(candidate)


@dataclass(frozen=True, slots=True)
class OutputDownloadRequest:
    outputs: tuple[JsonObject, ...]
    endpoint_origin: str
    # A DataPlaneToken is read afresh for each output, so a long download
    # outlives the sign-in token it started with.
    token: str | DataPlaneToken
    output_dir: Path


def _output_string(output: JsonObject, field: str) -> str:
    value = output.get(field)
    if not isinstance(value, str) or not value:
        raise DeployAPIError(
            "deploy_server_error",
            f"the data-plane job output has no {field}",
            details={"field": field},
        )
    return value


def download_job_outputs(request: OutputDownloadRequest, renderer: Renderer) -> list[JsonObject]:
    storage_origins = configured_storage_origins()
    allowed_origins = frozenset({request.endpoint_origin, *storage_origins})
    opener = build_http_only_opener(DeploymentRedirectHandler(allowed_origins))
    downloaded: list[JsonObject] = []
    for index, output in enumerate(request.outputs):
        url = _output_string(output, "url")
        initial_origin = validate_output_url(url, request.endpoint_origin, storage_origins)
        name = _output_string(output, "name")
        # Every field the manifest row needs is proved present before the first
        # byte lands. Validating afterwards left files in `outputs/` that the
        # envelope then never accounted for, followed by exit 1 and no manifest.
        node_id = _output_string(output, "node_id")
        output_type = _output_string(output, "type")
        output_id = _output_string(output, "id")
        destination = safe_output_path(request.output_dir, name)
        if initial_origin == request.endpoint_origin:
            token = request.token if isinstance(request.token, str) else request.token.current()
            auth_headers = {"Authorization": f"Bearer {token}"}
        else:
            auth_headers = {}
        # transfer._assert_download_url checks only the scheme; the allowlist above
        # and DeploymentRedirectHandler supply the destination guard it lacks.
        _stream_http_one(url, index, destination, auth_headers, renderer, opener=opener)
        downloaded.append(
            {
                "node_id": node_id,
                "name": name,
                "type": output_type,
                "id": output_id,
                "path": str(request.output_dir / destination.name),
            }
        )
    return downloaded
