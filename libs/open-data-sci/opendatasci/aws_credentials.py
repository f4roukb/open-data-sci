"""A tenant's AWS credentials, as a boto3 session (requires the ``aws`` extra).

A service resolves each tenant to the IAM role holding that tenant's
permissions, and builds what touches the tenant's data from
:func:`assume_role_session`: the sandbox (see
:class:`~opendatasci.sandbox.aws.AgentCoreSandboxFactory`), and the
clients of the stores holding the tenant's data. How a tenant maps to a role
(one role per tenant or group, or one shared role with session ``tags`` that
its policies match on) is the service's choice.
"""

from typing import Any

import boto3
import botocore.session
from botocore.credentials import (
    CredentialProvider,
    CredentialResolver,
    DeferredRefreshableCredentials,
)

from opendatasci._utils.aws_utils import aws_client

__all__ = ["assume_role_session"]


def assume_role_session(
    role_arn: str,
    session_name: str,
    *,
    tags: dict[str, str] | None = None,
    region_name: str | None = None,
    sts_client: Any | None = None,
) -> boto3.Session:
    """A boto3 session acting as *role_arn*, with credentials that renew themselves.

    The role is assumed when the credentials are first used, not here, so this
    is cheap to call for every request, and again shortly before they expire.

    Args:
        role_arn: The role to assume, e.g. the tenant's.
        session_name: ``RoleSessionName``, which shows in CloudTrail (2-64
            characters of ``[\\w+=,.@-]``).
        tags: Session tags, for policies that match on ``aws:PrincipalTag``.
            The role's trust policy must then allow ``sts:TagSession``.
        region_name: The region of the clients the session makes.
        sts_client: The STS client assuming the role; defaults to one from the
            service's own credentials.

    Returns:
        The session. Make the tenant's clients from it.
    """
    sts = sts_client if sts_client is not None else aws_client("sts", region_name=region_name)
    request: dict[str, Any] = {"RoleArn": role_arn, "RoleSessionName": session_name}
    if tags:
        request["Tags"] = [{"Key": k, "Value": v} for k, v in tags.items()]

    def assume() -> dict[str, str]:
        credentials = sts.assume_role(**request)["Credentials"]
        return {
            "access_key": credentials["AccessKeyId"],
            "secret_key": credentials["SecretAccessKey"],
            "token": credentials["SessionToken"],
            "expiry_time": credentials["Expiration"].isoformat(),
        }

    class _AssumedRole(CredentialProvider):  # type: ignore[misc]
        METHOD = CANONICAL_NAME = "opendatasci-assume-role"

        def load(self) -> DeferredRefreshableCredentials:
            return DeferredRefreshableCredentials(refresh_using=assume, method=self.METHOD)

    core = botocore.session.get_session()
    core.register_component("credential_provider", CredentialResolver([_AssumedRole()]))
    return boto3.Session(botocore_session=core, region_name=region_name)
