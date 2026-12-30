# Added by OpenDataSci: saves what each cell prints, returns or raises to this project's
# S3 folder, where the agent reads it. The notebook works the same without this cell.
def _opendatasci_record(bucket: str, key: str) -> None:
    import json
    import sys
    import traceback
    from typing import Any

    import boto3
    from IPython import get_ipython

    limit = 10_000  # characters kept per cell: its end, where results and errors are
    shell = get_ipython()
    s3 = boto3.client("s3")
    cells: list[dict[str, Any]] = []
    running: dict[str, Any] = {}

    class Tee:
        def __init__(self, stream: Any) -> None:
            self.stream = stream
            self.text = ""

        def write(self, text: str) -> Any:
            self.text = (self.text + text)[-limit:]
            return self.stream.write(text)

        def __getattr__(self, name: str) -> Any:
            return getattr(self.stream, name)

    def save() -> None:
        s3.put_object(Bucket=bucket, Key=key, Body=json.dumps(cells).encode())

    def before(_: Any) -> None:
        running["tee"] = sys.stdout = Tee(sys.stdout)

    def after(result: Any) -> None:
        tee = running.pop("tee", None)
        if tee is None:  # this cell itself
            return
        sys.stdout = tee.stream
        try:
            text, error = tee.text, result.error_before_exec or result.error_in_exec
            value = "" if result.result is None else repr(result.result)
            if not text.rstrip().endswith(value):  # some shells print it too
                text += value
            if error is not None:
                error = "".join(traceback.format_exception(error))[-limit:]
            cells.append({"cell": len(cells) + 1, "text": text[-limit:], "error": error})
            save()
        except Exception as exc:
            print(f"OpenDataSci could not save this cell's output: {exc}")

    save()
    shell.events.register("pre_run_cell", before)
    shell.events.register("post_run_cell", after)
