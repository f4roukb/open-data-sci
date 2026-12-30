# Python Environment — Cloud Services (AWS)

Code run with `execute` has **no AWS credentials** (they stay outside the sandbox), so these clients cannot act on the user's AWS account from it. Install them to write and test code that will run where AWS credentials are available (for example a training script submitted to SageMaker, or a notebook for `run_remote_notebook`, when you have that tool), or to parse AWS artefacts already downloaded into the workspace. For data in S3, ask the user to download it into the workspace, or for a public object use `fetch_url` on its HTTPS URL.

### boto3
- When: the AWS SDK for Python — S3 objects, DynamoDB tables, starting SageMaker or Batch jobs, any AWS API call from code that will run with credentials and network
- Package: `boto3` (import `boto3`) — needs approval
- Docs: https://docs.aws.amazon.com/boto3/latest/
- Popular extras: `crt` (AWS Common Runtime: faster multi-part S3 transfers)

### botocore
- When: the low-level layer under boto3 — needed directly only for its exceptions (`botocore.exceptions.ClientError`), retry and timeout `Config`, or request signing; install boto3 instead for ordinary use
- Package: `botocore` (import `botocore`) — needs approval
- Docs: https://docs.aws.amazon.com/botocore/latest/
- Popular extras: `crt` (AWS Common Runtime, as for boto3)

### s3fs
- When: reading and writing `s3://` paths as if they were files, so pandas, polars and pyarrow can open S3 data directly (`pd.read_parquet("s3://bucket/key.parquet")`)
- Package: `s3fs` (import `s3fs`) — needs approval
- Docs: https://s3fs.readthedocs.io/en/latest/
- Popular extras: none in common use (pandas' own `aws` extra pulls s3fs in)

### SageMaker Python SDK
- When: preparing training jobs, processing jobs or endpoints on Amazon SageMaker — e.g. running deep learning on a cloud GPU once a training script works on a sample locally; the job runs in AWS, not here
- Package: `sagemaker` (import `sagemaker`) — needs approval
- Docs: https://sagemaker.readthedocs.io/en/stable/
- Popular extras: `train` (training jobs), `serve` (model hosting), `mlops` (pipelines and model registry), `all`
