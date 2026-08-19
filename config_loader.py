"""Configuration loading, deep merging and profile resolution.

The whole application is driven by ``config/gestures.yaml``. This module is the
only place that knows about YAML/JSON on disk; every other module receives
plain dictionaries or typed dataclasses.
"""

from __future__ import annotations

import copy
import json
import os
from typing import Any, Dict, Mapping, Optional, Type, TypeVar

import yaml

T = TypeVar("T")

DEFAULT_CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "config", "gestures.yaml"
)


def deep_merge(base: Mapping[str, Any], overlay: Mapping[str, Any]) -> Dict[str, Any]:
    """Recursively merge ``overlay`` on top of ``base`` (non-destructive)."""
    result: Dict[str, Any] = copy.deepcopy(dict(base))
    for key, value in (overlay or {}).items():
        if isinstance(value, Mapping) and isinstance(result.get(key), Mapping):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load_raw(path: str) -> Dict[str, Any]:
    """Load a YAML or JSON config file."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with open(path, "r", encoding="utf-8") as handle:
        if path.lower().endswith(".json"):
            data = json.load(handle)
        else:
            data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Configuration root must be a mapping: {path}")
    return data


def load_config(path: Optional[str] = None, profile: Optional[str] = None) -> Dict[str, Any]:
    """Load the config file and fold the requested profile into it.

    The returned dictionary is flat (profiles are already applied) so callers
    never have to think about profile precedence.
    """
    path = path or DEFAULT_CONFIG_PATH
    raw = load_raw(path)
    profiles = raw.get("profiles") or {}
    name = profile or (raw.get("app") or {}).get("active_profile") or "default"

    merged = copy.deepcopy(raw)
    if name and name != "default":
        if name not in profiles:
            raise KeyError(
                f"Unknown profile {name!r}. Available: {sorted(profiles) or ['default']}"
            )
    overlay = profiles.get(name) or {}
    merged = deep_merge(merged, overlay)
    merged.pop("profiles", None)
    merged.setdefault("app", {})["active_profile"] = name
    merged["_config_path"] = os.path.abspath(path)
    return merged


def section(config: Mapping[str, Any], name: str) -> Dict[str, Any]:
    """Return a config sub-section as a dict (never ``None``)."""
    value = config.get(name)
    return dict(value) if isinstance(value, Mapping) else {}


def build(cls: Type[T], data: Optional[Mapping[str, Any]]) -> T:
    """Instantiate a dataclass from a mapping, ignoring unknown keys.

    Keeps the config forward-compatible: an unknown option is a no-op instead
    of a crash, which matters when users hand-edit YAML.
    """
    fields = getattr(cls, "__dataclass_fields__", {})
    kwargs = {k: v for k, v in (data or {}).items() if k in fields}
    return cls(**kwargs)  # type: ignore[arg-type]


def resolve_tristate(value: Any, auto_value: bool) -> bool:
    """Resolve a ``true | false | auto`` config option to a bool."""
    if isinstance(value, bool):
        return value
    if value is None:
        return auto_value
    if isinstance(value, str):
        token = value.strip().lower()
        if token in {"auto", "default", ""}:
            return auto_value
        if token in {"true", "yes", "on", "1"}:
            return True
        if token in {"false", "no", "off", "0"}:
            return False
        return auto_value
    return bool(value)
