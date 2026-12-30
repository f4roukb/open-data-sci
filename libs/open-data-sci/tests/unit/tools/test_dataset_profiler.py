"""Unit tests for opendatasci.tools._dataset_profiler, run the way the sandbox runs it."""

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from opendatasci.tools.dataset_info import build_profile_code


def _profile(path: Path) -> str:
    namespace: dict[str, Any] = {}
    exec(compile(build_profile_code(str(path)), "<profile>", "exec"), namespace)  # noqa: S102
    result = namespace["result"]
    assert isinstance(result, str)
    return result


def _text(tmp_path: Path, content: str, encoding: str = "utf-8", name: str = "it's a.csv") -> str:
    path = tmp_path / name
    path.write_bytes(content.encode(encoding))
    return _profile(path)


def _has(card: str, rows: int, columns: int, duplicates: int = 0) -> bool:
    wanted = {"Rows": rows, "Columns": columns, "Duplicate rows": duplicates}
    return all(f"| {name} | {value} |" in card for name, value in wanted.items())


# ── Delimited text ───────────────────────────────────────────────────────────


@pytest.mark.parametrize("separator", [",", ";", "\t", "|"])
@pytest.mark.parametrize("name", ["a.csv", "a.txt", "a.tsv", "a.dat"])
def test_finds_the_separator(tmp_path: Path, separator: str, name: str) -> None:
    rows = [["id", "city", "price"], ["1", "Lyon", "1.5"], ["2", "Nice", "2.5"]]
    card = _text(tmp_path, "\n".join(separator.join(row) for row in rows), name=name)
    assert _has(card, rows=2, columns=3)
    assert f"sep={separator!r}" in card
    assert "| `price` | 2.00 |" in card


def test_a_european_export(tmp_path: Path) -> None:
    lines = ["order_id;montant;date", *(f"{i};{i % 3},5;01/02/2024" for i in range(20))]
    card = _text(tmp_path, "\r\n".join(lines))
    assert _has(card, rows=20, columns=3)
    assert "**Read with:** `pd.read_csv(path, sep=';', decimal=',')`" in card
    assert "| `montant` | float64 |" in card


def test_a_separator_inside_quotes_does_not_count(tmp_path: Path) -> None:
    card = _text(tmp_path, 'name,note\n"Doe; J; R","a, b"\n"Roe; K; S","c\nd, e"\n')
    assert _has(card, rows=2, columns=2)
    assert "sep=','" in card


def test_commas_in_the_text_of_a_semicolon_file(tmp_path: Path) -> None:
    card = _text(tmp_path, "last, first;age\nDoe, Jo;31\nRoe, Al;42\n")
    assert _has(card, rows=2, columns=2)
    assert "sep=';'" in card


@pytest.mark.parametrize("content", ["word\nalpha\nbeta\n", "note\nhi; you\nbye\nso, so\n"])
def test_a_single_column_stays_one(tmp_path: Path, content: str) -> None:
    assert "| Columns | 1 |" in _text(tmp_path, content)


def test_lines_above_the_header_are_reported(tmp_path: Path) -> None:
    card = _text(tmp_path, "Account 123\n\ndate;label;amount\n01/02;a;1,5\n02/02;b;2,5\n")
    assert card.startswith("__PROFILE_SKIP__")
    assert "skip the lines above the header" in card


def test_lines_missing_their_last_values(tmp_path: Path) -> None:
    card = _text(tmp_path, "a,b,c\n1,2,3\n4,5,6\n7,8\n")
    assert _has(card, rows=3, columns=3)


@pytest.mark.parametrize("line", ["r{i};{i};x", "r{i};{i};"])
def test_lines_one_longer_than_the_header(tmp_path: Path, line: str) -> None:
    card = _text(tmp_path, "a;b\n" + "\n".join(line.format(i=i) for i in range(4)))
    assert _has(card, rows=4, columns=2)
    # Row names, or a separator ending each line, which moves no value.
    numbers = "a" if line.endswith("x") else "b"
    assert f"| `{numbers}` | int64 |" in card


def test_a_file_longer_than_the_sample(tmp_path: Path) -> None:
    card = _text(tmp_path, "a;b\n" + "".join(f"{i};{i},25\n" for i in range(60_000)))
    assert "| Rows | 60,000 |" in card
    assert "| `b` | float64 |" in card


@pytest.mark.parametrize(
    ("encoding", "read_with"),
    [
        ("utf-8", None),
        ("utf-8-sig", None),
        ("utf-16", "utf-16"),
        ("utf-32", "utf-32"),
        ("cp1252", "cp1252"),
    ],
)
def test_finds_the_encoding(tmp_path: Path, encoding: str, read_with: str | None) -> None:
    card = _text(tmp_path, "saison;prix\nété;1,5\nhiver;2,5\n", encoding)
    assert _has(card, rows=2, columns=2)
    assert "| `saison` |" in card
    assert "'été'" in card
    assert (f"encoding={read_with!r}" in card) if read_with else ("encoding=" not in card)


def test_a_pipe_in_the_data_does_not_break_the_tables(tmp_path: Path) -> None:
    card = _text(tmp_path, "a|b,c,d\nx|y,1,1\nx|y,2,1\n")
    assert "| `a\\|b` |" in card
    assert "| 'x\\|y' | 2 | 100.0% |" in card


def test_an_empty_file_has_no_profile(tmp_path: Path) -> None:
    card = _text(tmp_path, "")
    assert card.startswith("__PROFILE_SKIP__Cannot profile it's a.csv (EmptyDataError")


def test_a_header_alone(tmp_path: Path) -> None:
    assert _has(_text(tmp_path, "a;b\n"), rows=0, columns=2)


# ── Other formats ────────────────────────────────────────────────────────────


def test_nested_json_values(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    records = [{"user": {"name": f"u{i % 2}"}, "tags": ["a"], "v": i} for i in range(4)]
    path.write_text(
        "\n".join(json.dumps(r) for r in [*records, {"user": None, "v": 9}, records[0]])
    )
    card = _profile(path)
    assert _has(card, rows=6, columns=3, duplicates=1)
    assert "| `user` | object | 5 | 16.7% | 2 |" in card
    assert "{'name': 'u0'}" in card


@pytest.mark.parametrize("content", [[{"a": 1}, {"a": 2}], {"a": [1, 2]}, {"a": {"0": 1, "1": 2}}])
def test_json_of_one_table(tmp_path: Path, content: Any) -> None:
    path = tmp_path / "a.json"
    path.write_text(json.dumps(content))
    assert _has(_profile(path), rows=2, columns=1)


def test_json_holding_lists_of_records(tmp_path: Path) -> None:
    path = tmp_path / "a.json"
    content = {"meta": {"v": 1}, "users": [{"id": 1}], "orders": [{"id": 1, "of": {"id": 1}}] * 2}
    path.write_text(json.dumps(content))
    card = _profile(path)
    assert "**Keys:** 2 (`users`, `orders`)" in card
    _, users, orders = card.split("\n## Key: ")
    assert _has(users, rows=1, columns=1)
    assert _has(orders, rows=2, columns=2, duplicates=1)


def test_data_quality_flags(tmp_path: Path) -> None:
    lines = [
        "id,one,gap,n",
        *(f"k{i},x,{'' if i % 3 else 'g'},{'' if i == 5 else i}" for i in range(9)),
    ]
    card = _text(tmp_path, "\n".join(lines))
    assert "| `id` | Likely ID |" in card
    assert "| `one` | Constant |" in card
    assert "| `gap` | High nulls | 66.7% missing |" in card


# ── Excel ────────────────────────────────────────────────────────────────────


@pytest.fixture
def workbook(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Any:
    """Make a workbook of the given sheets; an exception is one that can't be read."""

    def make(sheets: dict[str, pd.DataFrame | Exception]) -> Path:
        class FakeExcelFile:
            sheet_names = list(sheets)

            def __init__(self, path: Path) -> None: ...

            def __enter__(self) -> "FakeExcelFile":
                return self

            def __exit__(self, *_: object) -> None: ...

            def parse(self, name: str) -> pd.DataFrame:
                sheet = sheets[name]
                if isinstance(sheet, Exception):
                    raise sheet
                return sheet

        monkeypatch.setattr(pd, "ExcelFile", FakeExcelFile)
        return tmp_path / "book.xlsx"

    return make


_ONE, _TWO = pd.DataFrame({"a": [1]}), pd.DataFrame({"b": [1, 2], "c": ["x", "y"]})


def test_every_sheet_is_profiled(workbook: Any) -> None:
    card = _profile(workbook({"Q1": _ONE, "Q2 (late)": _TWO, "Empty": pd.DataFrame()}))
    assert "**Sheets:** 3 (`Q1`, `Q2 (late)`, `Empty`)" in card
    before, first, second, empty = card.split("\n## Sheet: ")
    assert _has(first, rows=1, columns=1)
    assert _has(second, rows=2, columns=2)
    assert _has(empty, rows=0, columns=0)
    assert "\n### Overview\n" in first
    assert "couldn't be profiled" not in card


def test_a_sheet_that_fails_is_stated_and_the_others_profiled(workbook: Any) -> None:
    card = _profile(workbook({"Q1": _ONE, "Bad": ValueError("no cells"), "Q2": _TWO}))
    assert "**Sheets that couldn't be profiled:**\n\n- `Bad`: ValueError: no cells\n" in card
    assert "## Sheet: Q1" in card
    assert "## Sheet: Q2" in card
    assert "## Sheet: Bad" not in card


def test_a_single_sheet_needs_no_sections(workbook: Any) -> None:
    card = _profile(workbook({"Q1": _ONE}))
    assert "**Sheets:** 1 (`Q1`)" in card
    assert "\n## Overview\n" in card
    assert "## Sheet" not in card


def test_no_profile_when_every_sheet_fails(workbook: Any) -> None:
    card = _profile(workbook({"A": ValueError("x"), "B": ValueError("y")}))
    assert card.startswith("__PROFILE_SKIP__")
    assert "Sheet 'A': ValueError: x; Sheet 'B': ValueError: y" in card
