"""Unit tests for opendatasci._utils.dynamodb_utils (moto-backed)."""

import boto3
from moto import mock_aws

from opendatasci._utils.dynamodb_utils import create_table


class TestCreateTable:
    def test_creates_an_on_demand_table_keyed_on_pk_and_sk(self) -> None:
        with mock_aws():
            client = boto3.client("dynamodb", region_name="us-east-1")
            create_table(client, "t")
            table = client.describe_table(TableName="t")["Table"]

        assert table["TableStatus"] == "ACTIVE"
        assert table["KeySchema"] == [
            {"AttributeName": "pk", "KeyType": "HASH"},
            {"AttributeName": "sk", "KeyType": "RANGE"},
        ]
        assert table["BillingModeSummary"]["BillingMode"] == "PAY_PER_REQUEST"
