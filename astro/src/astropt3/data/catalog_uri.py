"""Catalog URI validation, Hugging Face shorthand detection, and fsspec defaults."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from typing import Any
from urllib.parse import urlsplit

FSSPEC_SCHEMES = frozenset({"hf", "s3", "https", "http", "gs", "gcs", "file"})
_HF_SHORTHAND_RE = re.compile(r"[\w.-]+/[\w.-]+(?:@[\w./-]+)?")
_AWS_CRED_ENV_VARS = (
    "AWS_ACCESS_KEY_ID",
    "AWS_SESSION_TOKEN",
    "AWS_PROFILE",
    "AWS_SHARED_CREDENTIALS_FILE",
    "AWS_WEB_IDENTITY_TOKEN_FILE",
    "AWS_CONTAINER_CREDENTIALS_RELATIVE_URI",
    "AWS_CONTAINER_CREDENTIALS_FULL_URI",
)
_S3_AUTH_OPTIONS = frozenset({
    "key", "secret", "token", "profile", "profile_name", "session",
    "aws_access_key_id", "aws_secret_access_key", "aws_session_token",
})


def hf_repo_path(repo: str) -> str | None:
    """Extract namespace/name[@revision] from HF shorthand or a dataset URI."""
    if not isinstance(repo, str):
        return None
    path = repo.removeprefix("hf://datasets/")
    return path if _HF_SHORTHAND_RE.fullmatch(path) else None


def is_hf_catalog(repo: str) -> bool:
    return hf_repo_path(repo) is not None


def resolve_catalog_uri(repo: str) -> str:
    """Validate and normalize a catalog specifier to an fsspec URI or local path."""
    if path := hf_repo_path(repo):
        return f"hf://datasets/{path}"
    if not isinstance(repo, str) or any(ch.isspace() for ch in repo) or (
        "://" not in repo and not repo.startswith("/")
    ):
        raise ValueError(f"invalid catalog URI {repo!r}, expected HF namespace/name[@rev], URI or absolute path")
    if "://" not in repo:
        if repo == "/":
            raise ValueError("catalog local path cannot be root '/'")
        return repo

    parsed = urlsplit(repo)
    if parsed.scheme not in FSSPEC_SCHEMES:
        raise ValueError(f"unsupported catalog URI scheme {parsed.scheme!r} in {repo!r}")
    if parsed.scheme == "hf":
        raise ValueError(f"Hugging Face catalog URI must be 'hf://datasets/namespace/name[@rev]': {repo!r}")
    if parsed.scheme == "file":
        if not parsed.path or parsed.path == "/":
            raise ValueError(f"catalog file:// URI needs a path: {repo!r}")
    elif not parsed.netloc:
        raise ValueError(f"catalog URI {repo!r} is missing host or bucket")
    return repo


def default_storage_options(
    uri: str, overrides: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Return fsspec storage options, defaulting public ``s3://`` URIs to anonymous access."""
    opts = dict(overrides) if overrides else {}
    if uri.startswith("s3://") and "anon" not in opts:
        # s3fs drops credentials supplied directly or via client_kwargs in anonymous mode.
        has_auth = any(
            isinstance(options, Mapping) and not _S3_AUTH_OPTIONS.isdisjoint(options)
            for options in (opts, opts.get("client_kwargs"))
        )
        if not has_auth and not any(os.environ.get(var) for var in _AWS_CRED_ENV_VARS):
            opts["anon"] = True
    return opts
