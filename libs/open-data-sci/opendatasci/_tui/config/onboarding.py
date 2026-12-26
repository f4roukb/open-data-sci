"""Which provider settings must be collected before boot.

Detection deliberately runs against raw sources (CLI kwargs, ``os.environ``,
the persisted global config) rather than a resolved ``OpenDataSciConfig``
instance, since several fields (e.g. ``aws_region``) carry a hardcoded
pydantic default that would otherwise mask a value the user never actually
provided.
"""

import os
from typing import Iterable

from opendatasci.configs import OpenDataSciConfig
from opendatasci.entities.providers import PROVIDER_SPECS, Provider, RequiredField

# The four OpenDataSciConfig fields the startup wizard may need to prompt
# for — anything not already resolved via a --config YAML file or env/.env.
SELECTION_FIELDS: tuple[str, ...] = ("provider", "model", "secondary_provider", "secondary_model")


def compute_missing_selection_fields(
    yaml_data: dict[str, object], persisted_settings: dict[str, object] | None = None
) -> list[str]:
    """Return which of ``SELECTION_FIELDS`` still need interactive selection.

    A field is considered already resolved when *yaml_data* (the raw
    ``--config`` file contents, or ``{}`` when none was given) sets it, its
    environment variable is set, or *persisted_settings* (the
    ``settings/global.yaml`` contents) already has it from a previous wizard
    run or ``/config`` change.
    """
    persisted_settings = persisted_settings or {}
    missing: list[str] = []
    for field_name in SELECTION_FIELDS:
        if yaml_data.get(field_name) or persisted_settings.get(field_name):
            continue
        if os.environ.get(OpenDataSciConfig.env_name(field_name)):
            continue
        missing.append(field_name)
    return missing


def has_other_auth(rf: RequiredField) -> bool:
    """Whether the environment has another way to authenticate, which makes *rf* needless."""
    return bool(rf.skip_if_env) and all(os.environ.get(var) for var in rf.skip_if_env)


def compute_missing_fields(
    providers: Iterable[Provider],
    kwargs: dict[str, object],
    global_cfg: dict[str, object],
) -> list[RequiredField]:
    """Return the required fields not satisfied by *kwargs*, env, or *global_cfg*.

    *providers* may list the primary and secondary provider together; fields
    are deduplicated by name so a shared field (unlikely, but possible) is
    only asked once.
    """
    seen: set[str] = set()
    missing: list[RequiredField] = []
    for provider in providers:
        unset = [
            rf
            for rf in PROVIDER_SPECS[provider].required_fields
            if rf.field not in seen and not _is_set(rf, kwargs, global_cfg)
        ]
        seen.update(rf.field for rf in PROVIDER_SPECS[provider].required_fields)
        # Optional settings come along with the others, never on their own.
        if any(not rf.optional for rf in unset):
            missing += unset
    return missing


def _is_set(rf: RequiredField, kwargs: dict[str, object], global_cfg: dict[str, object]) -> bool:
    return bool(
        has_other_auth(rf)
        or kwargs.get(rf.field)
        or os.environ.get(OpenDataSciConfig.env_name(rf.field))
        or global_cfg.get(rf.field)
    )
