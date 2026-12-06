"""Suite-wide test settings."""

import os
import tempfile

import pytest

# Models built in tests create boto3 clients eagerly (langchain-aws). Without
# credentials, botocore probes the EC2 instance-metadata endpoint, costing
# seconds per test; tests never need real AWS credentials.
os.environ.setdefault("AWS_EC2_METADATA_DISABLED", "true")


@pytest.fixture(autouse=True)
def _isolated_temp_dir(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Give each test its own temp directory, so the temporary data OpenDataSci
    keeps there (agent messaging, sandbox session folders, ...) never touches
    the real one or leaks between tests running in parallel."""
    temp_dir = str(tmp_path_factory.mktemp("tmp"))
    monkeypatch.setattr(tempfile, "tempdir", temp_dir)
    monkeypatch.setenv("TMPDIR", temp_dir)  # for child processes
