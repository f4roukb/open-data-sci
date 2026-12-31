"""The DynamoDB table schema shared by the AWS backends."""

from typing import Any


def create_table(client: Any, table_name: str) -> None:
    """Create a table for an OpenDataSci store, and wait until it exists.

    Its partition key is ``pk`` and its sort key ``sk``, both strings. It is billed
    on demand.

    Args:
        client: A boto3 DynamoDB client.
        table_name: The table's name.
    """
    client.create_table(
        TableName=table_name,
        KeySchema=[
            {"AttributeName": "pk", "KeyType": "HASH"},
            {"AttributeName": "sk", "KeyType": "RANGE"},
        ],
        AttributeDefinitions=[
            {"AttributeName": "pk", "AttributeType": "S"},
            {"AttributeName": "sk", "AttributeType": "S"},
        ],
        BillingMode="PAY_PER_REQUEST",
    )
    client.get_waiter("table_exists").wait(TableName=table_name)
