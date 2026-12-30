"""Profile a dataset file as Markdown for the ``profile_dataset`` tool.

Runs in the sandbox, which gets this file's source (see
:func:`~opendatasci.tools.dataset_info.build_profile_code`). It imports only what
the agent's Python environment has, never the ``opendatasci`` package.
"""

import collections
import csv
import datetime
import io
import json
import pathlib
import re
from collections.abc import Callable, Iterable
from typing import Any

import pandas as pd

# Marks a result saying why there is no profile.
SKIP = "__PROFILE_SKIP__"

_EXCEL = {".xlsx", ".xls", ".xlsm"}
_LOADERS: dict[str, Callable[[pathlib.Path], pd.DataFrame]] = {
    ".parquet": lambda p: pd.read_parquet(p),
    ".pq": lambda p: pd.read_parquet(p),
    ".jsonl": lambda p: pd.read_json(p, lines=True),
    ".ndjson": lambda p: pd.read_json(p, lines=True),
    ".feather": lambda p: pd.read_feather(p),
    ".ftr": lambda p: pd.read_feather(p),
    ".pkl": lambda p: pd.read_pickle(p),
}

_SAMPLE_BYTES = 256 * 1024
# The comma comes last: it may also be the decimal mark in a file separated by another.
_SEPARATORS = (";", "\t", "|", ",")
_DECIMAL_COMMA = re.compile(r"\s*[+-]?\d+,\d+\s*")
_DECIMAL_POINT = re.compile(r"\s*[+-]?\d+\.\d+\s*")


def profile(path: str) -> str:
    """The profile of the dataset at *path*, or ``SKIP`` and why there is none."""
    file = pathlib.Path(path)
    extension = file.suffix.lower()
    try:
        if extension in _EXCEL:
            title, body = _profile_workbook(file)
        elif extension == ".json":
            title, body = _profile_json(file)
        elif extension in _LOADERS:
            title, body = "", _profile_table(_LOADERS[extension](file))
        else:
            options = _text_options(file)
            title = "**Read with:** `pd.read_csv(path, {})`".format(
                ", ".join(f"{name}={value!r}" for name, value in options.items())
            )
            body = _profile_table(pd.read_csv(file, low_memory=False, **options))
    except Exception as exc:  # noqa: BLE001 - whatever the reason, the agent gets it
        return f"{SKIP}Cannot profile {file.name} ({_reason(exc)})"
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    head = [f"# Dataset Profile: {file.name}", "", f"**Profiled:** {now}  ", f"**Path:** `{file}`"]
    if title:
        head[-1] += "  "
        head.append(title)
    return "\n".join([*head, "", *body]) + "\n"


def _reason(exc: Exception) -> str:
    return f"{type(exc).__name__}: {exc}"


# ── Delimited text ───────────────────────────────────────────────────────────


def _text_options(file: pathlib.Path) -> dict[str, Any]:
    """How ``pd.read_csv`` should read *file*: its separator, decimal mark and encoding."""
    encoding = _encoding(file)
    with file.open(encoding=encoding, errors="replace", newline="") as stream:
        text = stream.read(_SAMPLE_BYTES)
        if stream.read(1):  # the sample ends mid-line
            text = text[: text.rfind("\n") + 1] or text
    separator, rows = _split(text)
    options: dict[str, Any] = {"sep": separator}
    cells = [cell for row in rows[1:] for cell in row]
    commas = sum(bool(_DECIMAL_COMMA.fullmatch(cell)) for cell in cells)
    points = sum(bool(_DECIMAL_POINT.fullmatch(cell)) for cell in cells)
    if separator != "," and commas > points:
        options["decimal"] = ","
    if len(rows) > 1 and all(len(row) > len(rows[0]) and not row[-1] for row in rows[1:]):
        options["index_col"] = False  # each line ends with a separator, the header doesn't
    if encoding != "utf-8":
        options["encoding"] = encoding
    return options


def _encoding(file: pathlib.Path) -> str:
    with file.open("rb") as stream:
        start = stream.read(4)
        if start.startswith((b"\xff\xfe\x00\x00", b"\x00\x00\xfe\xff")):
            return "utf-32"
        if start.startswith((b"\xff\xfe", b"\xfe\xff")):
            return "utf-16"
    try:
        with file.open(encoding="utf-8") as text:
            while text.read(1 << 20):
                pass
    except UnicodeDecodeError:
        pass
    else:
        return "utf-8"
    try:
        with file.open(encoding="cp1252") as text:
            while text.read(1 << 20):
                pass
    except UnicodeDecodeError:
        return "latin-1"  # reads anything
    return "cp1252"


def _split(text: str) -> tuple[str, list[list[str]]]:
    """The separator giving *text* the most columns, and the rows it gives.

    Raises:
        ValueError: The first line isn't the header of the table that follows.
    """
    found: dict[str, list[list[str]]] = {}
    headless: list[tuple[int, str, int]] = []
    for separator in _SEPARATORS:
        try:
            rows = [row for row in csv.reader(io.StringIO(text), delimiter=separator) if row]
        except csv.Error:
            continue
        widths = collections.Counter(len(row) for row in rows[1:] or rows)
        usual, count = widths.most_common(1)[0] if widths else (1, 0)
        if usual == 1 or count < len(rows[1:]) / 2:
            continue
        header = len(rows[0])
        # One more than the header: row names, or a separator ending each line.
        if header > 1 and usual in (header, header + 1):
            found[separator] = rows
        else:
            headless.append((usual, separator, header))
    if found:
        best = max(found, key=lambda separator: len(found[separator][0]))
        return best, found[best]
    if headless:
        usual, separator, header = max(headless)
        raise ValueError(
            f"most lines have {usual} columns separated by {separator!r}, but the first "
            f"has {header}: skip the lines above the header"
        )
    # One column: any separator does that isn't in its text.
    unused = [separator for separator in reversed(_SEPARATORS) if separator not in text]
    return (unused or [","])[0], [[line] for line in text.splitlines()]


# ── Files of several tables ──────────────────────────────────────────────────


def _profile_workbook(file: pathlib.Path) -> tuple[str, list[str]]:
    with pd.ExcelFile(file) as workbook:
        names = [str(name) for name in workbook.sheet_names]
        return _profile_tables("Sheet", names, workbook.parse)


def _profile_json(file: pathlib.Path) -> tuple[str, list[str]]:
    """One table, or, in an object such as ``{"meta": ..., "data": [...]}``, each
    of its lists of records."""
    content = json.loads(file.read_text(encoding="utf-8-sig"))
    records = {}
    if isinstance(content, dict):
        records = {
            name: value
            for name, value in content.items()
            if isinstance(value, list) and value and all(isinstance(v, dict) for v in value)
        }
    if not records:
        return "", _profile_table(pd.read_json(file))
    return _profile_tables("Key", list(records), lambda name: pd.DataFrame(records[name]))


def _profile_tables(
    kind: str, names: list[str], load: Callable[[str], pd.DataFrame]
) -> tuple[str, list[str]]:
    """The tables' names, then those that failed and the profile of each other one."""
    profiles: dict[str, list[str]] = {}
    failures: dict[str, str] = {}
    for name in names:
        try:
            profiles[name] = _profile_table(load(name))
        except Exception as exc:  # noqa: BLE001 - the others are still worth it
            failures[name] = _reason(exc)
    if not profiles:
        raise ValueError("; ".join(f"{kind} {name!r}: {why}" for name, why in failures.items()))
    title = f"**{kind}s:** {len(names)} ({', '.join(f'`{name}`' for name in names)})"
    if len(names) == 1:
        return title, profiles[names[0]]
    body: list[str] = []
    if failures:
        body += [f"**{kind}s that couldn't be profiled:**", ""]
        body += [f"- `{name}`: {why}" for name, why in failures.items()]
        body.append("")
    for name, lines in profiles.items():
        nested = [f"#{line}" if line.startswith("#") else line for line in lines]
        body += [f"## {kind}: {name}", "", *nested, ""]
    return title, body[:-1]


# ── One table ────────────────────────────────────────────────────────────────


def _profile_table(frame: pd.DataFrame) -> list[str]:
    rows, columns = frame.shape
    values = _countable(frame)
    unique = {col: int(values[col].nunique(dropna=True)) for col in frame.columns}
    present = {col: int(frame[col].notna().sum()) for col in frame.columns}
    schema = _infer_schema(frame)
    lines = [
        "## Overview",
        "",
        *_table(
            ["Metric", "Value"],
            [
                ["Rows", f"{rows:,}"],
                ["Columns", f"{columns:,}"],
                ["Memory", f"{frame.memory_usage(deep=True).sum() / 1_048_576:.2f} MB"],
                ["Duplicate rows", f"{int(values.duplicated().sum()):,}"],
            ],
        ),
        "",
        "## Columns",
        "",
        *_table(
            ["Column", "Type", "Non-null", "Null %", "Unique", "Unique %"],
            [
                [
                    f"`{col}`",
                    str(frame[col].dtype),
                    f"{present[col]:,}",
                    f"{_percent(rows - present[col], rows):.1f}%",
                    f"{unique[col]:,}",
                    f"{_percent(unique[col], rows):.1f}%",
                ]
                for col in frame.columns
            ],
        ),
    ]
    if flags := _quality_flags(frame, unique, present, schema):
        lines += ["", "## Data Quality Flags", "", *_table(["Column", "Flag", "Detail"], flags)]
    if numeric := _numeric_summary(frame):
        header = ["Column", "Mean", "Std", "Min", "p25", "p50", "p75", "Max"]
        lines += ["", "## Numeric Summary", "", *_table(header, numeric)]
    lines += _top_categoricals(values)
    if schema is not None:
        inferred = [
            [f"`{name}`", str(column.dtype), "yes" if column.nullable else "no"]
            for name, column in schema.columns.items()
        ]
        header = ["Column", "Inferred dtype", "Nullable"]
        lines += ["", "## Inferred Schema (pandera)", "", *_table(header, inferred)]
    return lines


def _countable(frame: pd.DataFrame) -> pd.DataFrame:
    """*frame* with nested values (lists, dicts, arrays), which can't be compared, as text."""
    nested = {}
    for col in frame.columns:
        try:
            frame[col].nunique()
        except TypeError:
            nested[col] = frame[col].map(str, na_action="ignore")
    return frame.assign(**nested) if nested else frame


def _infer_schema(frame: pd.DataFrame) -> Any:
    try:
        import pandera as pa  # type: ignore[import-not-found]  # the agent's environment has it

        return pa.infer_schema(frame)
    except Exception:  # noqa: BLE001 - the profile does without
        return None


def _quality_flags(
    frame: pd.DataFrame, unique: dict[Any, int], present: dict[Any, int], schema: Any
) -> list[list[str]]:
    rows = len(frame)
    flags = []
    for col in frame.columns:
        name, share = f"`{col}`", _percent(unique[col], rows)
        missing = _percent(rows - present[col], rows)
        dtype = frame[col].dtype
        if unique[col] == 1:
            flags.append([name, "Constant", "Only 1 unique value across all rows"])
        if rows and unique[col] == rows and not missing:
            flags.append([name, "Likely ID", "100% unique, no nulls"])
        elif share > 95 and missing < 1 and _is_text(dtype):
            flags.append([name, "High cardinality", f"{share:.1f}% unique values"])
        if missing > 50:
            flags.append([name, "High nulls", f"{missing:.1f}% missing"])
        nullable = schema is not None and col in schema.columns and schema.columns[col].nullable
        if nullable and str(dtype).startswith("float"):
            whole = frame[col].dropna()
            if len(whole) and (whole % 1 == 0).all():
                detail = (
                    f"Stored as {dtype}; all non-null values are integers — "
                    "consider casting to a nullable integer dtype"
                )
                flags.append([name, "Nullable int", detail])
    return flags


def _numeric_summary(frame: pd.DataFrame) -> list[list[str]]:
    numeric = frame.select_dtypes(include="number")
    if numeric.columns.empty:
        return []
    summary = numeric.describe(percentiles=[0.25, 0.5, 0.75])
    statistics = ["mean", "std", "min", "25%", "50%", "75%", "max"]
    return [
        [f"`{col}`", *(_number(summary.loc[statistic, col]) for statistic in statistics)]
        for col in numeric.columns
    ]


def _top_categoricals(frame: pd.DataFrame) -> list[str]:
    lines: list[str] = []
    for col in frame.columns:
        if not _is_text(frame[col].dtype) and frame[col].dtype != "category":
            continue
        counts = frame[col].value_counts().head(5)
        if counts.empty:
            continue
        top = []
        for value, count in counts.items():
            shown = str(value)
            shown = shown[:37] + "..." if len(shown) > 40 else shown
            top.append([repr(shown), f"{count:,}", f"{_percent(count, len(frame)):.1f}%"])
        lines += ["", f"### `{col}`", "", *_table(["Value", "Count", "%"], top)]
    return ["", "## Top Categoricals", *lines] if lines else []


def _is_text(dtype: Any) -> bool:
    return bool(pd.api.types.is_object_dtype(dtype) or pd.api.types.is_string_dtype(dtype))


def _percent(part: int, whole: int) -> float:
    return part / whole * 100 if whole else 0.0


def _number(value: Any) -> str:
    if pd.isna(value):
        return "—"
    return f"{value:,.2f}" if abs(value) < 1_000_000 else f"{value:.3e}"


def _table(header: list[str], rows: Iterable[list[str]]) -> list[str]:
    """A Markdown table; a ``|`` in a cell is escaped, or it would start another."""
    lines = [f"| {' | '.join(header)} |", f"|{'---|' * len(header)}"]
    lines += [f"| {' | '.join(cell.replace('|', chr(92) + '|') for cell in row)} |" for row in rows]
    return lines
