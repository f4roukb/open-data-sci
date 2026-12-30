# Remote notebooks

The agent can run a whole notebook in the user's Amazon SageMaker Unified Studio project, on an AWS machine and next to the project's data. It writes the notebook and tries it on a sample in its own sandbox, then, with the user's approval, uploads and starts it. A background task follows the run, and the agent gets the outputs when it ends.

It can also list the project's notebooks, download one into the workspace to work on it, and upload one without running it.

!!! warning "Prototype"
    Tested against AWS's API definitions, not yet on a real project.

## Connecting a project

Install the `aws` extra. On the desktop, set the project in the config file (or `OPENDATASCI_SAGEMAKER_PROJECT`, as JSON):

```yaml
desktop:
  sagemaker_project:
    domain_id: dzd-abc123
    project_id: def456
    region: us-east-1
    profile: my-aws-profile  # omit for the default credentials
```

In a service, give the agent a manager with the tenant's session:

```python
from opendatasci.remote_notebooks.aws import SageMakerNotebookManager

Agent(
    ...,
    remote_notebook_manager=SageMakerNotebookManager(
        domain_id="dzd-abc123", project_id="def456", session=tenant
    ),
)
```

## Good to know

- **Approval:** every upload and every run asks first; a run shows the project, machine and time limit. AWS charges for the machine while it runs.
- **Credentials** stay outside the sandbox. They must belong to a member of the project and allow the `datazone` and `s3` actions listed in `opendatasci.remote_notebooks.aws`. The notebook itself runs with the project's role.
- **Outputs:** the uploaded copy starts with a cell that saves what each cell prints, returns or raises to `opendatasci/` in the project's S3 folder. Charts aren't captured.
- **Files:** a run can't see the workspace, only the project's data.
- **Stopping:** `stop_task` stops the run, and so does closing the app or service normally. If the process is killed, the run goes on until its time limit (60 minutes at least); the agent can look it up or stop it by its run ID.
- **Copies:** an upload or a run adds a new notebook to the project, which stays there. The API can't change a notebook that is already there, so a downloaded one goes back as a copy.

Another service can be supported by implementing `BaseRemoteNotebookManager`.
