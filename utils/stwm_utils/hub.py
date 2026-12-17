"""Weights from the Hugging Face hub: the local cache first, the network only on a miss.

Left to itself, huggingface_hub sends a request to huggingface.co on every load to ask
whether the cached file is still the latest revision, even when the weights are already
on disk. ``hub_file`` asks the local cache first and returns the file without touching
the network; only a file that is not on disk yet is downloaded (once), with the access
token from the environment.

Settings come from environment variables, which ``load_env`` fills in from a ``.env``
file (a variable already set in the shell wins over the file). Each STWM version keeps
its own ``.env`` next to its pyproject.toml and loads it when its ``stwm`` package is imported:

  HF_TOKEN       Hugging Face access token, https://huggingface.co/settings/tokens. Needed
                 for gated or private repos; on public ones it lifts the anonymous rate limit.
  HF_HUB_CACHE   where downloaded weights are kept (default: ~/.cache/huggingface/hub).

``huggingface_hub`` reads HF_HUB_CACHE once, when it is first imported, so ``load_env``
must run before that: the version's ``stwm/__init__.py`` calls it, and this module imports
huggingface_hub only inside its functions.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

log = logging.getLogger(__name__)

def load_env(path: str | Path) -> bool:
    """Load KEY=value lines from `path` into os.environ without overriding variables already set.

    Returns whether the file existed: a missing .env is fine (anonymous access to public repos).
    """
    from dotenv import load_dotenv

    return load_dotenv(path, override=False)


def hf_token() -> str | None:
    """The access token from HF_TOKEN, or None (huggingface_hub then falls back to `hf auth login`)."""
    return os.environ.get("HF_TOKEN", "").strip() or None


def hub_file(repo_id: str, filenames: list[str] | tuple[str, ...], revision: str | None = None) -> Path:
    """Local path of the first of `filenames` that `repo_id` has: from the cache if any is there, else downloaded.

    `filenames` are tried in order, so ("model.safetensors", "pytorch_model.bin") prefers
    safetensors both on disk and on the hub.
    """
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError, LocalEntryNotFoundError

    for name in filenames:
        try:
            path = hf_hub_download(repo_id, name, revision=revision, local_files_only=True)
            log.info("weights %s/%s: local cache (%s)", repo_id, name, path)
            return Path(path)
        except LocalEntryNotFoundError:
            continue

    token = hf_token()
    # WARNING, not INFO: a download should show even in scripts that never configure logging.
    log.warning("weights %s: not in the local cache, downloading from the Hugging Face hub (%s)", repo_id,
                "with HF_TOKEN" if token else "anonymous: set HF_TOKEN in .env to authenticate")
    for name in filenames:
        try:
            path = Path(hf_hub_download(repo_id, name, revision=revision, token=token))
            log.info("weights %s/%s: downloaded to %s", repo_id, name, path)
            return path
        except EntryNotFoundError:
            continue
    raise FileNotFoundError(f"{repo_id} has none of {list(filenames)}")


def timm_weights(variant: str) -> Path | None:
    """Local path of the weights timm would fetch from the hub for `variant`, or None if they are not on the hub."""
    import timm

    cfg = timm.models.get_pretrained_cfg(variant)
    if cfg is None or not cfg.hf_hub_id:
        return None
    repo_id, _, revision = cfg.hf_hub_id.partition("@")  # timm allows "org/name@revision"
    names = [cfg.hf_hub_filename] if cfg.hf_hub_filename else ["model.safetensors", "pytorch_model.bin"]
    return hub_file(repo_id, names, revision=revision or None)
