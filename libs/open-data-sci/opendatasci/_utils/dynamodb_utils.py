"""The DynamoDB table schema shared by the AWS backends."""

from typing import Any


def create_table(client: Any, table_name: str) -> None:
    """Create a table with the schema every OpenDataSci DynamoDB component expects.

    Partition key ``pk`` (string) and sort key ``sk`` (string), billed on
    demand.  Blocks until the table exists.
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
