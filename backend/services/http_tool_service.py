"""SSRF-hardened external HTTP and webhook tool validation and execution engine."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import hmac
import ipaddress
import json
import logging
import re
import socket
import ssl
import time
from typing import Any
from urllib.parse import quote, urlsplit
from uuid import UUID

import certifi
import httpcore
import httpx
from sqlalchemy.orm import Session

from backend.core.config import Settings
from backend.services.credential_service import resolve_credential_headers

logger = logging.getLogger("voice_ai_platform.http_tool")

SUPPORTED_HTTP_METHODS = frozenset({"GET", "POST", "PUT", "PATCH", "DELETE"})
_PATH_PLACEHOLDER_RE = re.compile(r"\{([a-zA-Z0-9_]+)\}")
_FORBIDDEN_PATH_ARG_TOKENS = ("..", "/", "\\", "?", "#", "\r", "\n", "\x00", "%2f", "%2e")
_METADATA_IPS = frozenset({"169.254.169.254", "fd00:ec2::254"})


class HttpToolConfigError(ValueError):
    """Raised when an HTTP or webhook tool configuration fails validation."""


class SSRFSecurityError(ValueError):
    """Raised when an outbound destination violates SSRF, DNS, scheme, or port rules."""


class HttpToolExecutionError(RuntimeError):
    """Raised on sanitized HTTP 4xx/5xx, malformed JSON, content-type, or size violations."""


class HttpToolUnknownOutcomeError(RuntimeError):
    """Raised when a side-effecting HTTP request may have executed remotely without verified status."""


@dataclass(frozen=True)
class PinnedDestination:
    """Validated outbound host, port, and pre-resolved IP pinned against DNS rebinding."""

    scheme: str
    hostname: str
    port: int
    pinned_ip: str
    is_dev_local: bool


class _PinnedIPNetworkBackend(httpcore.SyncBackend):
    """httpcore network backend connecting strictly to pre-validated pinned_ip."""

    def __init__(self, *, expected_host: str, pinned_ip: str) -> None:
        super().__init__()
        self._expected_host = expected_host.lower()
        self._pinned_ip = pinned_ip

    def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options=None,
    ):
        target_host = (
            self._pinned_ip if host.lower() == self._expected_host else host
        )
        return super().connect_tcp(
            target_host,
            port,
            timeout=timeout,
            local_address=local_address,
            socket_options=socket_options,
        )


def _is_forbidden_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    return bool(
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
        or str(ip_obj) in _METADATA_IPS
    )


def _host_matches_allowlist(
    hostname: str,
    port: int,
    entries: list[str],
) -> bool:
    host_l = hostname.lower()
    host_port = f"{host_l}:{port}"
    for raw in entries:
        item = (raw or "").strip().lower()
        if not item:
            continue
        if item == host_l or item == host_port:
            return True
    return False


def validate_and_pin_destination(
    base_url: str,
    settings: Settings,
) -> PinnedDestination:
    """Enforce scheme, userinfo, port, allowlist, IP range checks, and DNS pinning."""
    raw_url = (base_url or "").strip()
    parsed = urlsplit(raw_url)
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("https", "http"):
        raise SSRFSecurityError(f"Unsupported URL scheme '{scheme or 'empty'}'.")

    if parsed.username or parsed.password or "@" in (parsed.netloc or ""):
        raise SSRFSecurityError("URL userinfo credentials are prohibited.")
    if parsed.query or parsed.fragment:
        raise HttpToolConfigError("base_url must not contain query parameters or fragments.")
    if parsed.path not in ("", "/"):
        raise HttpToolConfigError("base_url must not contain a path; configure 'path' separately.")

    hostname = (parsed.hostname or "").strip().lower()
    if not hostname:
        raise HttpToolConfigError("base_url must contain a valid hostname.")

    try:
        port = parsed.port if parsed.port is not None else (443 if scheme == "https" else 80)
    except ValueError as exc:
        raise HttpToolConfigError("base_url contains an invalid port.") from exc

    dev_allow = list(getattr(settings, "HTTP_TOOLS_DEV_ALLOW_LOCAL_HOSTS", []) or [])
    prod_allow = list(getattr(settings, "HTTP_TOOLS_ALLOW_HOSTS", []) or [])

    in_dev_allow = _host_matches_allowlist(hostname, port, dev_allow)
    in_prod_allow = _host_matches_allowlist(hostname, port, prod_allow)

    if not in_prod_allow and not in_dev_allow:
        raise SSRFSecurityError(
            f"Outbound host '{hostname}:{port}' is not on the approved allowlist."
        )

    if settings.HTTP_TOOLS_REQUIRE_HTTPS and scheme != "https" and not in_dev_allow:
        raise SSRFSecurityError("HTTPS is required for outbound external HTTP tools.")

    allowed_ports = {int(p) for p in (settings.HTTP_TOOLS_ALLOWED_PORTS or [443])}
    if not in_dev_allow and port not in allowed_ports:
        raise SSRFSecurityError(f"Destination port {port} is not permitted.")

    # Resolve DNS addresses synchronously cleanly and validate EVERY IP returned.
    resolved_ips: list[str] = []
    try:
        # Check literal IP first so invalid numeric notations fail immediately.
        literal = ipaddress.ip_address(hostname)
        resolved_ips.append(str(literal))
    except ValueError:
        try:
            infos = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
        except OSError as exc:
            raise SSRFSecurityError(
                f"Failed DNS resolution for host '{hostname}'."
            ) from exc
        for info in infos:
            addr = info[4][0]
            if addr and addr not in resolved_ips:
                resolved_ips.append(addr)

    if not resolved_ips:
        raise SSRFSecurityError(f"No IP addresses resolved for '{hostname}'.")

    for ip_str in resolved_ips:
        ip_obj = ipaddress.ip_address(ip_str)
        if str(ip_obj) in _METADATA_IPS:
            raise SSRFSecurityError("Cloud metadata addresses are strictly prohibited.")
        if _is_forbidden_ip(ip_obj) and not in_dev_allow:
            raise SSRFSecurityError(
                f"Destination IP '{ip_str}' belongs to a blocked private/loopback/reserved range."
            )

    return PinnedDestination(
        scheme=scheme,
        hostname=hostname,
        port=port,
        pinned_ip=resolved_ips[0],
        is_dev_local=in_dev_allow,
    )


def validate_http_execution_config(
    execution_config: dict[str, Any],
    *,
    tool_type: str,
    risk_classification: str,
    requires_confirmation: bool | None,
    settings: Settings,
) -> tuple[dict[str, Any], str, bool]:
    """Validate declarative HTTP/webhook configuration without storing code or trusting destination."""
    if not isinstance(execution_config, dict):
        raise HttpToolConfigError("execution_config must be an object.")

    method = str(execution_config.get("method") or ("POST" if tool_type == "webhook" else "GET")).upper()
    if method not in SUPPORTED_HTTP_METHODS:
        raise HttpToolConfigError(f"Unsupported HTTP method '{method}'.")
    if tool_type == "webhook" and method not in ("POST", "PUT"):
        raise HttpToolConfigError("Webhook tools only support POST or PUT methods.")

    base_url = str(execution_config.get("base_url") or "").strip()
    if not base_url:
        raise HttpToolConfigError("execution_config.base_url is required.")
    # Validate host allowlist & syntax immediately at registration time too!
    validate_and_pin_destination(base_url, settings)

    path = str(execution_config.get("path") or "/").strip()
    if not path.startswith("/"):
        raise HttpToolConfigError("execution_config.path must begin with '/'.")
    if ".." in path or "\r" in path or "\n" in path or "\x00" in path:
        raise HttpToolConfigError("execution_config.path contains prohibited characters.")

    max_resp = int(
        execution_config.get("max_response_bytes")
        or settings.HTTP_TOOLS_MAX_RESPONSE_BYTES
    )
    if max_resp < 512 or max_resp > settings.HTTP_TOOLS_MAX_RESPONSE_BYTES:
        raise HttpToolConfigError(
            f"max_response_bytes must be between 512 and {settings.HTTP_TOOLS_MAX_RESPONSE_BYTES}."
        )

    # Risk & confirmation policy enforcement (§18, §24):
    effective_risk = risk_classification
    if method in ("POST", "PUT", "PATCH", "DELETE"):
        if effective_risk != "side_effect":
            # Only webhook tools or POST remain side_effect unless explicitly approved.
            effective_risk = "side_effect"

    eff_confirm = (
        True
        if effective_risk == "side_effect"
        else bool(requires_confirmation if requires_confirmation is not None else False)
    )

    static_headers = execution_config.get("static_headers") or {}
    if not isinstance(static_headers, dict):
        raise HttpToolConfigError("static_headers must be an object.")
    for hk, hv in static_headers.items():
        hk_s, hv_s = str(hk), str(hv)
        if any(c in hk_s for c in ("\r", "\n", "\x00", ":")) or any(
            c in hv_s for c in ("\r", "\n", "\x00")
        ):
            raise HttpToolConfigError("Invalid characters in static_headers.")
        if hk_s.lower() in ("authorization", "host", "content-length"):
            raise HttpToolConfigError(
                f"Header '{hk_s}' cannot be hardcoded in static_headers; use credential_id."
            )

    cleaned = {
        "method": method,
        "base_url": base_url.rstrip("/"),
        "path": path,
        "query_params": list(execution_config.get("query_params") or []),
        "body_mapping": dict(execution_config.get("body_mapping") or {}),
        "static_headers": {str(k): str(v) for k, v in static_headers.items()},
        "expected_content_type": str(
            execution_config.get("expected_content_type") or "application/json"
        ).lower(),
        "response_fields": list(execution_config.get("response_fields") or []),
        "max_response_bytes": max_resp,
        "hmac_sign": bool(execution_config.get("hmac_sign", False)),
    }
    return cleaned, effective_risk, eff_confirm


def _render_safe_path(path_template: str, args: dict[str, Any]) -> tuple[str, set[str]]:
    consumed: set[str] = set()

    def _replace(match: re.Match[str]) -> str:
        key = match.group(1)
        if key not in args:
            raise HttpToolConfigError(f"Missing required path parameter '{key}'.")
        raw_val = str(args[key])
        low = raw_val.lower()
        if any(tok in low for tok in _FORBIDDEN_PATH_ARG_TOKENS):
            raise HttpToolExecutionError(
                f"Prohibited characters detected in path parameter '{key}'."
            )
        consumed.add(key)
        return quote(raw_val, safe="")

    rendered = _PATH_PLACEHOLDER_RE.sub(_replace, path_template)
    return rendered, consumed


def _sanitize_header_val(val: str) -> str:
    if "\r" in val or "\n" in val or "\x00" in val:
        raise HttpToolExecutionError("Header injection characters prohibited.")
    return val


_SENSITIVE_RESPONSE_KEYS = frozenset(
    {
        "authorization",
        "proxy-authorization",
        "api_key",
        "apikey",
        "x-api-key",
        "secret",
        "client_secret",
        "password",
        "passwd",
        "token",
        "access_token",
        "refresh_token",
        "id_token",
        "private_key",
        "credential",
        "cookie",
        "set-cookie",
    }
)
_CTRL_TEXT_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def _sanitize_response_node(
    value: Any,
    *,
    depth: int = 0,
    max_depth: int = 6,
    max_items: int = 50,
    max_str_len: int = 2000,
) -> Any:
    """Recursively redact sensitive keys and bound string lengths, list sizes, and nesting depth."""
    if depth >= max_depth:
        return "[truncated]"
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for idx, (raw_k, raw_v) in enumerate(value.items()):
            if idx >= max_items:
                break
            k_str = str(raw_k)
            if k_str.lower() in _SENSITIVE_RESPONSE_KEYS:
                continue
            cleaned[k_str[:128]] = _sanitize_response_node(
                raw_v,
                depth=depth + 1,
                max_depth=max_depth,
                max_items=max_items,
                max_str_len=max_str_len,
            )
        return cleaned
    if isinstance(value, list):
        return [
            _sanitize_response_node(
                item,
                depth=depth + 1,
                max_depth=max_depth,
                max_items=max_items,
                max_str_len=max_str_len,
            )
            for item in value[:max_items]
        ]
    if isinstance(value, str):
        clean_s = _CTRL_TEXT_RE.sub("", value)
        if len(clean_s) > max_str_len:
            return f"{clean_s[: max_str_len - 12]}[truncated]"
        return clean_s
    return value


def _project_response_fields(parsed: dict[str, Any], fields: list[str]) -> dict[str, Any]:
    """Extract only configured top-level or dot-path response fields cleanly."""
    projected: dict[str, Any] = {}
    for raw_field in fields:
        path = str(raw_field).strip()
        if not path:
            continue
        if "." not in path:
            if path in parsed:
                projected[path] = parsed[path]
            continue
        cursor: Any = parsed
        ok = True
        for part in path.split("."):
            if isinstance(cursor, dict) and part in cursor:
                cursor = cursor[part]
            else:
                ok = False
                break
        if ok:
            projected[path] = cursor
    return projected


def _extract_sanitized_response(
    raw_bytes: bytes,
    *,
    content_type: str,
    expected_content_type: str,
    response_fields: list[str],
) -> dict[str, Any]:
    ct_base = (content_type or "").split(";", 1)[0].strip().lower()
    if expected_content_type and ct_base and ct_base != expected_content_type:
        if not (expected_content_type == "application/json" and ct_base.endswith("+json")):
            raise HttpToolExecutionError(
                f"Unexpected response content-type '{ct_base}'; expected '{expected_content_type}'."
            )

    text = raw_bytes.decode("utf-8", errors="replace")
    if expected_content_type == "application/json":
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise HttpToolExecutionError("External service returned malformed JSON.") from exc

        if response_fields and isinstance(parsed, dict):
            projected = _project_response_fields(parsed, response_fields)
            return {"data": _sanitize_response_node(projected)}
        return {"data": _sanitize_response_node(parsed)}

    return {"text": _CTRL_TEXT_RE.sub("", text)[:2000]}


def execute_http_or_webhook_tool(
    *,
    db: Session,
    owner_id: UUID,
    execution_config: dict[str, Any],
    validated_args: dict[str, Any],
    credential_id: UUID | None,
    risk_classification: str,
    timeout_seconds: float,
    idempotency_key: str | None,
    settings: Settings,
) -> dict[str, Any]:
    """Execute one SSRF-protected, byte-bounded HTTP or webhook call synchronously."""
    method = str(execution_config["method"]).upper()
    base_url = str(execution_config["base_url"]).rstrip("/")
    path_tpl = str(execution_config.get("path") or "/")

    pinned = validate_and_pin_destination(base_url, settings)
    rendered_path, consumed_path_keys = _render_safe_path(path_tpl, validated_args)

    # Construct query parameters cleanly for GET or explicitly mapped keys.
    query_dict: dict[str, str] = {}
    explicit_query_keys = list(execution_config.get("query_params") or [])
    if explicit_query_keys:
        for k in explicit_query_keys:
            if k in validated_args and validated_args[k] is not None:
                query_dict[str(k)] = _sanitize_header_val(str(validated_args[k]))
    elif method == "GET":
        for k, v in validated_args.items():
            if k not in consumed_path_keys and v is not None:
                query_dict[str(k)] = _sanitize_header_val(str(v))

    # Construct JSON body for mutating HTTP / webhook methods cleanly.
    json_body: dict[str, Any] | None = None
    if method in ("POST", "PUT", "PATCH", "DELETE"):
        mapping = execution_config.get("body_mapping") or {}
        if mapping:
            json_body = {
                str(dst_key): validated_args[src_key]
                for dst_key, src_key in mapping.items()
                if src_key in validated_args
            }
        else:
            json_body = {
                k: v
                for k, v in validated_args.items()
                if k not in consumed_path_keys and k not in query_dict
            }

    headers: dict[str, str] = {
        "Accept": str(execution_config.get("expected_content_type") or "application/json"),
        "User-Agent": "OmniPlay-Agent-Platform/0.1",
    }
    for k, v in (execution_config.get("static_headers") or {}).items():
        headers[_sanitize_header_val(str(k))] = _sanitize_header_val(str(v))

    raw_secret: str | None = None
    if credential_id is not None:
        cred_headers, raw_secret = resolve_credential_headers(
            db,
            credential_id=credential_id,
            owner_id=owner_id,
            settings=settings,
        )
        headers.update(cred_headers)

    if idempotency_key and risk_classification == "side_effect":
        headers["Idempotency-Key"] = _sanitize_header_val(idempotency_key)

    body_bytes: bytes | None = None
    if json_body is not None:
        body_bytes = json.dumps(json_body, separators=(",", ":"), sort_keys=True).encode("utf-8")
        headers["Content-Type"] = "application/json"

    if execution_config.get("hmac_sign") and raw_secret and body_bytes is not None:
        ts = str(int(time.time()))
        signed_payload = f"{ts}.".encode("utf-8") + body_bytes
        sig = hmac.new(raw_secret.encode("utf-8"), signed_payload, hashlib.sha256).hexdigest()
        headers["X-OmniPlay-Timestamp"] = ts
        headers["X-OmniPlay-Signature-256"] = f"sha256={sig}"

    max_bytes = min(
        int(execution_config.get("max_response_bytes") or settings.HTTP_TOOLS_MAX_RESPONSE_BYTES),
        settings.HTTP_TOOLS_MAX_RESPONSE_BYTES,
    )
    timeout_cfg = httpx.Timeout(
        timeout=min(float(timeout_seconds), float(settings.TOOLS_MAX_TIMEOUT_SECONDS)),
        connect=min(5.0, float(timeout_seconds)),
    )

    backend = _PinnedIPNetworkBackend(
        expected_host=pinned.hostname,
        pinned_ip=pinned.pinned_ip,
    )
    ssl_context = ssl.create_default_context(cafile=certifi.where())
    pool = httpcore.ConnectionPool(
        ssl_context=ssl_context,
        network_backend=backend,
        max_connections=settings.HTTP_TOOLS_MAX_CONNECTIONS,
        max_keepalive_connections=4,
    )
    transport = httpx.HTTPTransport(verify=True)
    transport._pool = pool  # noqa: SLF001

    full_url = f"{base_url}{rendered_path}"
    max_attempts = 2 if (method == "GET" and risk_classification == "read_only") else 1

    try:
        with httpx.Client(
            transport=transport,
            timeout=timeout_cfg,
            follow_redirects=False,
            trust_env=False,
        ) as client:
            for attempt in range(max_attempts):
                try:
                    with client.stream(
                        method,
                        full_url,
                        params=query_dict or None,
                        headers=headers,
                        content=body_bytes,
                    ) as resp:
                        if 300 <= resp.status_code < 400 and not settings.HTTP_TOOLS_ALLOW_REDIRECTS:
                            raise SSRFSecurityError(
                                "Outbound HTTP redirects are blocked to prevent SSRF bypasses."
                            )

                        chunks: list[bytes] = []
                        received = 0
                        for chunk in resp.iter_bytes(chunk_size=16_384):
                            received += len(chunk)
                            if received > max_bytes:
                                raise HttpToolExecutionError(
                                    f"External API response exceeded {max_bytes} byte limit."
                                )
                            chunks.append(chunk)
                        raw_resp_bytes = b"".join(chunks)

                        if resp.status_code >= 400:
                            raise HttpToolExecutionError(
                                f"External API returned HTTP {resp.status_code}."
                            )

                        parsed = _extract_sanitized_response(
                            raw_resp_bytes,
                            content_type=resp.headers.get("Content-Type", ""),
                            expected_content_type=str(
                                execution_config.get("expected_content_type") or "application/json"
                            ),
                            response_fields=list(execution_config.get("response_fields") or []),
                        )
                        return {
                            "http_status": resp.status_code,
                            **parsed,
                        }
                except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
                    if attempt + 1 < max_attempts:
                        continue
                    raise HttpToolExecutionError(
                        "Failed to connect to external API destination."
                    ) from exc
                except (httpx.ReadTimeout, httpx.WriteTimeout, httpx.RemoteProtocolError) as exc:
                    if risk_classification == "side_effect":
                        raise HttpToolUnknownOutcomeError(
                            "Side-effecting external request timed out after dispatch; outcome is unverified."
                        ) from exc
                    raise HttpToolExecutionError(
                        "External HTTP read request timed out."
                    ) from exc
    finally:
        pool.close()
