"""Unit tests for opendatasci.aws_credentials."""

from datetime import UTC, datetime, timedelta
from typing import Any

from opendatasci.aws_credentials import assume_role_session


class FakeSTS:
    def __init__(self, lifetime: timedelta = timedelta(hours=1)) -> None:
        self.calls: list[dict[str, Any]] = []
        self._lifetime = lifetime

    def assume_role(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        n = len(self.calls)
        return {
            "Credentials": {
                "AccessKeyId": f"AKIA{n}",
                "SecretAccessKey": f"secret{n}",
                "SessionToken": f"token{n}",
                "Expiration": datetime.now(UTC) + self._lifetime,
            }
        }


ROLE = "arn:aws:iam::123456789012:role/tenant-a"


def test_credentials_are_the_assumed_roles() -> None:
    sts = FakeSTS()
    session = assume_role_session(ROLE, "tenant-a", sts_client=sts)
    creds = session.get_credentials().get_frozen_credentials()
    assert (creds.access_key, creds.secret_key, creds.token) == ("AKIA1", "secret1", "token1")
    assert sts.calls == [{"RoleArn": ROLE, "RoleSessionName": "tenant-a"}]


def test_session_tags_are_passed() -> None:
    sts = FakeSTS()
    session = assume_role_session(ROLE, "u1", tags={"tenant": "a"}, sts_client=sts)
    session.get_credentials().get_frozen_credentials()
    assert sts.calls[0]["Tags"] == [{"Key": "tenant", "Value": "a"}]


def test_role_is_assumed_only_when_first_used() -> None:
    # Building an agent per request must not block on STS.
    sts = FakeSTS()
    assume_role_session(ROLE, "tenant-a", sts_client=sts)
    assert sts.calls == []


def test_expiring_credentials_are_refreshed() -> None:
    sts = FakeSTS(lifetime=timedelta(minutes=1))
    credentials = assume_role_session(ROLE, "tenant-a", sts_client=sts).get_credentials()
    assert credentials.get_frozen_credentials().access_key == "AKIA1"
    assert credentials.get_frozen_credentials().access_key == "AKIA2"


def test_clients_use_the_region() -> None:
    session = assume_role_session(ROLE, "tenant-a", region_name="eu-west-1", sts_client=FakeSTS())
    assert session.region_name == "eu-west-1"
    assert session.client("s3").meta.region_name == "eu-west-1"
