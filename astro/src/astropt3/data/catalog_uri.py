"""Catalog URI validation, Hugging Face shorthand detection, and fsspec defaults."""

from __future__ import annotations

import os
import re
from typing import Any
from urllib.parse import urlsplit

FSSPEC_SCHEMES = frozenset({"hf", "s3", "https", "http", "file"})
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
    scheme = repo.split("://", 1)[0]
    if scheme not in FSSPEC_SCHEMES:
        raise ValueError(f"unsupported catalog URI scheme {scheme!r} in {repo!r}")
    if scheme == "hf":
        raise ValueError(f"Hugging Face catalog URI must be 'hf://datasets/namespace/name[@rev]': {repo!r}")
    if parsed.username is not None or parsed.password is not None or parsed.query or parsed.fragment:
        raise ValueError("catalog URI must not include credentials, query strings, or fragments")
    if scheme == "file":
        if parsed.netloc or not parsed.path or parsed.path == "/":
            raise ValueError(f"catalog file:// URI needs an absolute path (file:///...): {repo!r}")
    elif not parsed.netloc:
        raise ValueError(f"catalog URI {repo!r} is missing host or bucket")
    return repo


def default_storage_options(uri: str) -> dict[str, Any]:
    """Return fsspec storage options, defaulting public ``s3://`` URIs to anonymous access."""
    if uri.startswith("s3://") and not any(os.environ.get(var) for var in _AWS_CRED_ENV_VARS):
        return {"anon": True}
    return {}
