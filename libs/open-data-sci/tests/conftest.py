"""Suite-wide test settings."""

import os

# Models built in tests create boto3 clients eagerly (langchain-aws). Without
# credentials, botocore probes the EC2 instance-metadata endpoint, costing
# seconds per test; tests never need real AWS credentials.
os.environ.setdefault("AWS_EC2_METADATA_DISABLED", "true")
