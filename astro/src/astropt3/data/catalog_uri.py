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


def is_hf_catalog(repo: str) -> bool:
    """True for ``org/name[@rev]`` HF shorthand or an explicit ``hf://`` URI."""
    return isinstance(repo, str) and (
        repo.startswith("hf://") or bool(_HF_SHORTHAND_RE.fullmatch(repo))
    )


def hf_repo_path(repo: str) -> str | None:
    """Return ``org/name[@rev][/subpath]`` for an HF catalog, or None for non-HF URIs."""
    if not isinstance(repo, str):
        return None
    if repo.startswith("hf://datasets/"):
        path = repo.removeprefix("hf://datasets/")
        return path if _HF_SHORTHAND_RE.fullmatch(path) else None
    if _HF_SHORTHAND_RE.fullmatch(repo):
        return repo
    return None


def resolve_catalog_uri(repo: str) -> str:
    """Validate and normalize a catalog specifier to an fsspec URI or local path."""
    if not isinstance(repo, str) or not repo or any(ch.isspace() for ch in repo):
        raise ValueError(
            f"invalid catalog URI {repo!r}; expected HF namespace/name[@rev], "
            "an fsspec URI (s3://, https://, hf://, file://), or an absolute local path"
        )
    if "://" in repo:
        parsed = urlsplit(repo)
        if parsed.scheme not in FSSPEC_SCHEMES:
            raise ValueError(
                f"unsupported catalog URI scheme {parsed.scheme!r} in {repo!r}; "
                f"supported schemes: {sorted(FSSPEC_SCHEMES)}"
            )
        if parsed.scheme == "file":
            if not parsed.path or parsed.path == "/":
                raise ValueError(f"catalog file:// URI needs a path: {repo!r}")
        elif not parsed.netloc:
            raise ValueError(f"catalog URI {repo!r} is missing host or bucket")
        elif parsed.scheme == "hf" and hf_repo_path(repo) is None:
            raise ValueError(
                f"Hugging Face catalog URI must be 'hf://datasets/namespace/name[@rev]': {repo!r}"
            )
        return repo
    if repo.startswith("/"):
        if repo == "/":
            raise ValueError(f"catalog local path cannot be root '/': {repo!r}")
        return repo
    if _HF_SHORTHAND_RE.fullmatch(repo):
        return f"hf://datasets/{repo}"
    raise ValueError(
        f"invalid catalog URI {repo!r}; expected HF namespace/name[@rev], "
        "an fsspec URI (s3://, https://, hf://, file://), or an absolute local path"
    )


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
