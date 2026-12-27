"""Unit tests for opendatasci.tools.tasks."""

import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import UUID, uuid4

import pytest
from langchain_core.language_models import FakeListChatModel
from langchain_core.tools import BaseTool

from opendatasci.configs import OpenDataSciConfig
from opendatasci.sandbox.base import BaseStatelessSandbox, BaseStatelessSandboxFactory
from opendatasci.skills.base import BaseSkillStore
from opendatasci.tasks.base import (
    BackgroundTaskRecord,
    BackgroundTaskStatus,
)
from opendatasci.tasks.desktop import DesktopBackgroundTaskDetailsStore
from opendatasci.tasks.manager import BackgroundTaskManager
from opendatasci.tools.base import ToolOutputQueue
from opendatasci.tools.shared import create_shared_tools
from opendatasci.tools.tasks import (
    CheckTaskTool,
    ListTasksTool,
    MonitorTaskTool,
    StopTaskTool,
    TaskTool,
    create_task_management_tools,
    create_task_tools,
)
from opendatasci.workspace.base import BaseWorkspace

# ---------------------------------------------------------------------------
# Task management: check_task, list_tasks, stop_task
# ---------------------------------------------------------------------------


class TestCreateTaskManagementTools:
    def test_returns_check_list_and_cancel_tools(self) -> None:
        tools = create_task_management_tools(
            BackgroundTaskManager(DesktopBackgroundTaskDetailsStore())
        )
        names = {t.name for t in tools}
        assert names == {
            "check_task",
            "list_tasks",
            "stop_task",
            "monitor_task",
        }

    def test_descriptions_name_every_tool_that_starts_background_runs(self) -> None:
        # execute and execute_notebook_cell schedule background runs too, not only task.
        for tool in create_task_management_tools(
            BackgroundTaskManager(DesktopBackgroundTaskDetailsStore())
        ):
            for starter in ("`execute`", "`execute_notebook_cell`", "`task`"):
                assert starter in tool.description, (tool.name, starter)


class TestCheckTaskTool:
    @pytest.mark.asyncio
    async def test_unknown_task_id(self) -> None:
        tool = CheckTaskTool(
            background_task_manager=BackgroundTaskManager(DesktopBackgroundTaskDetailsStore())
        )
        unknown_id = uuid4()
        result = await tool.ainvoke({"task_id": str(unknown_id)})
        assert str(unknown_id) in result
        assert "no background task found" in result.lower()

    @pytest.mark.asyncio
    async def test_completed_task_reports_result(self) -> None:
        manager = BackgroundTaskManager(DesktopBackgroundTaskDetailsStore())

        async def _work(task_id: object) -> str:
            return "the answer"

        task_id = await manager.submit_task(_work, summary="s")
        await asyncio.sleep(0)

        tool = CheckTaskTool(background_task_manager=manager)
        result = await tool.ainvoke({"task_id": str(task_id)})
        payload = json.loads(result)
        assert payload["status"] == "completed"
        assert payload["result"] == "the answer"

    @pytest.mark.asyncio
    async def test_failed_task_reports_error(self) -> None:
        manager = BackgroundTaskManager(DesktopBackgroundTaskDetailsStore())

        async def _work(task_id: object) -> str:
            raise RuntimeError("boom")

        task_id = await manager.submit_task(_work, summary="s")
        await asyncio.sleep(0)

        tool = CheckTaskTool(background_task_manager=manager)
        result = await tool.ainvoke({"task_id": str(task_id)})
        payload = json.loads(result)
        assert payload["status"] == "failed"
        assert payload["error"] == "boom"

        await manager.cancel_task(task_id)

    @pytest.mark.asyncio
    async def test_includes_activity_log(self) -> None:
        manager = BackgroundTaskManager(DesktopBackgroundTaskDetailsStore())

        async def _work(task_id: object) -> str:
            await asyncio.sleep(10)
            return "never"

        task_id = await manager.submit_task(_work, summary="s")
        await manager.push_activity(task_id, "tool: execute\nresult: 42")

        tool = CheckTaskTool(background_task_manager=manager)
        result = await tool.ainvoke({"task_id": str(task_id)})
        payload = json.loads(result)
        assert payload["activity"] == ["tool: execute\nresult: 42"]

        await manager.cancel_task(task_id)

    @pytest.mark.asyncio
    async def test_includes_monitoring_logs(self) -> None:
        manager = BackgroundTaskManager(DesktopBackgroundTaskDetailsStore())

        async def _work(task_id: object) -> str:
            await asyncio.sleep(10)
            return "never"

        task_id = await manager.submit_task(_work, summary="s")
        (monitor_id,) = await manager.monitor_task(task_id, [r"error: \d+"])

        tool = CheckTaskTool(background_task_manager=manager)
        result = await tool.ainvoke({"task_id": str(task_id)})
        payload = json.loads(result)
        assert payload["monitors"] == (
            f"Monitoring logs:\n- Monitor({monitor_id}) Matches regex: error: \\d+\n"
        )

        await manager.cancel_task(task_id)

    @pytest.mark.asyncio
    async def test_monitoring_logs_present_with_no_active_monitors(self) -> None:
        manager = BackgroundTaskManager(DesktopBackgroundTaskDetailsStore())

        async def _work(task_id: object) -> str:
            return "done"

        task_id = await manager.submit_task(_work, summary="s")
        await asyncio.sleep(0)

        tool = CheckTaskTool(background_task_manager=manager)
        result = await tool.ainvoke({"task_id": str(task_id)})
        payload = json.loads(result)
        assert payload["monitors"] == "Monitoring logs:\n"


class TestListTasksTool:
    @pytest.mark.asyncio
    async def test_defaults_to_running_only(self) -> None:
        manager = BackgroundTaskManager(DesktopBackgroundTaskDetailsStore())

        async def _slow(task_id: object) -> str:
            await asyncio.sleep(10)
            return "never"

        async def _fast(task_id: object) -> str:
            return "done"

        running_id = await manager.submit_task(_slow, summary="running one")
        done_id = await manager.submit_task(_fast, summary="done one")
        await asyncio.sleep(0)

        tool = ListTasksTool(background_task_manager=manager)
        result = await tool.ainvoke({})
        assert str(running_id) in result
        assert str(done_id) not in result

        await manager.cancel_task(running_id)

    @pytest.mark.asyncio
    async def test_status_in_filters_explicitly(self) -> None:
        manager = BackgroundTaskManager(DesktopBackgroundTaskDetailsStore())

        async def _work(task_id: object) -> str:
            return "done"

        task_id = await manager.submit_task(_work, summary="s")
        await asyncio.sleep(0)

        tool = ListTasksTool(background_task_manager=manager)
        result = await tool.ainvoke({"status_in": ["completed"]})
        assert str(task_id) in result

    @pytest.mark.asyncio
    async def test_no_matches_reports_empty(self) -> None:
        tool = ListTasksTool(
            background_task_manager=BackgroundTaskManager(DesktopBackgroundTaskDetailsStore())
        )
        result = await tool.ainvoke({})
        assert "no background tasks" in result.lower()

    @pytest.mark.asyncio
    async def test_show_monitors_false_by_default_omits_monitors(self) -> None:
        manager = BackgroundTaskManager(DesktopBackgroundTaskDetailsStore())
        started = asyncio.Event()

        async def _work(task_id: object) -> str:
            started.set()
            await asyncio.sleep(10)
            return "never"

        task_id = await manager.submit_task(_work, summary="s")
        await asyncio.wait_for(started.wait(), timeout=1)
        await manager.monitor_task(task_id, ["pattern"])

        tool = ListTasksTool(background_task_manager=manager)
        result = await tool.ainvoke({})
        entries = json.loads(result)
        assert "monitors" not in entries[0]

        await manager.cancel_task(task_id)

    @pytest.mark.asyncio
    async def test_show_monitors_true_includes_monitoring_logs(self) -> None:
        manager = BackgroundTaskManager(DesktopBackgroundTaskDetailsStore())
        started = asyncio.Event()

        async def _work(task_id: object) -> str:
            started.set()
            await asyncio.sleep(10)
            return "never"

        task_id = await manager.submit_task(_work, summary="s")
        await asyncio.wait_for(started.wait(), timeout=1)
        (monitor_id,) = await manager.monitor_task(task_id, ["pattern"])

        tool = ListTasksTool(background_task_manager=manager)
        result = await tool.ainvoke({"show_monitors": True})
        entries = json.loads(result)
        assert entries[0]["monitors"] == (
            f"Monitoring logs:\n- Monitor({monitor_id}) Matches regex: pattern\n"
        )

        await manager.cancel_task(task_id)


class TestStopTaskTool:
    @pytest.mark.asyncio
    async def test_unknown_task_id(self) -> None:
        tool = StopTaskTool(
            background_task_manager=BackgroundTaskManager(DesktopBackgroundTaskDetailsStore())
        )
        result = await tool.ainvoke({"task_id": str(uuid4())})
        assert "no background task found" in result.lower()

    @pytest.mark.asyncio
    async def test_stops_running_task(self) -> None:
        manager = BackgroundTaskManager(DesktopBackgroundTaskDetailsStore())
        started = asyncio.Event()

        async def _work(task_id: object) -> str:
            started.set()
            await asyncio.sleep(10)
            return "never"

        task_id = await manager.submit_task(_work, summary="s")
        await asyncio.wait_for(started.wait(), timeout=1)

        tool = StopTaskTool(background_task_manager=manager)
        result = await tool.ainvoke({"task_id": str(task_id)})
        assert "stop requested" in result.lower()
        assert str(task_id) in result


class TestMonitorTaskTool:
    @pytest.mark.asyncio
    async def test_unknown_task_id(self) -> None:
        tool = MonitorTaskTool(
            background_task_manager=BackgroundTaskManager(DesktopBackgroundTaskDetailsStore())
        )
        unknown_id = uuid4()
        result = await tool.ainvoke({"task_id": str(unknown_id), "regex_patterns": ["a"]})
        assert "no background task found" in result.lower()

    @pytest.mark.asyncio
    async def test_registers_monitors_and_reports_their_ids(self) -> None:
        manager = BackgroundTaskManager(DesktopBackgroundTaskDetailsStore())
        started = asyncio.Event()

        async def _work(task_id: object) -> str:
            started.set()
            await asyncio.sleep(10)
            return "never"

        task_id = await manager.submit_task(_work, summary="s")
        await asyncio.wait_for(started.wait(), timeout=1)

        tool = MonitorTaskTool(background_task_manager=manager)
        result = await tool.ainvoke({"task_id": str(task_id), "regex_patterns": ["a", "b"]})
        monitors = await manager.list_task_monitors(task_id)
        assert set(monitors.values()) == {"a", "b"}
        for monitor_id in monitors:
            assert str(monitor_id) in result

        await manager.cancel_task(task_id)

    @pytest.mark.asyncio
    async def test_invalid_pattern_returns_error_string_not_raised(self) -> None:
        manager = BackgroundTaskManager(DesktopBackgroundTaskDetailsStore())
        started = asyncio.Event()

        async def _work(task_id: object) -> str:
            started.set()
            await asyncio.sleep(10)
            return "never"

        task_id = await manager.submit_task(_work, summary="s")
        await asyncio.wait_for(started.wait(), timeout=1)

        tool = MonitorTaskTool(background_task_manager=manager)
        result = await tool.ainvoke({"task_id": str(task_id), "regex_patterns": ["(unclosed"]})
        assert "invalid regex" in result.lower()
        assert await manager.list_task_monitors(task_id) == {}

        await manager.cancel_task(task_id)

    @pytest.mark.asyncio
    async def test_registering_the_same_pattern_twice_does_not_duplicate(self) -> None:
        manager = BackgroundTaskManager(DesktopBackgroundTaskDetailsStore())
        started = asyncio.Event()

        async def _work(task_id: object) -> str:
            started.set()
            await asyncio.sleep(10)
            return "never"

        task_id = await manager.submit_task(_work, summary="s")
        await asyncio.wait_for(started.wait(), timeout=1)

        tool = MonitorTaskTool(background_task_manager=manager)
        await tool.ainvoke({"task_id": str(task_id), "regex_patterns": ["a"]})
        await tool.ainvoke({"task_id": str(task_id), "regex_patterns": ["a"]})

        assert len(await manager.list_task_monitors(task_id)) == 1

        await manager.cancel_task(task_id)


# ---------------------------------------------------------------------------
# Task creation: the `task` tool
# ---------------------------------------------------------------------------


def _make_workspace() -> MagicMock:
    wb = MagicMock(spec=BaseWorkspace)
    # _run_one does Path(workspace.get_reference()), so a real path-like is needed.
    wb.get_reference.return_value = "/tmp/workspace"
    wb.local_directory = None
    return wb


async def _drain_emit_tasks() -> None:
    """Yield control so fire-and-forget emit tasks (scheduled via create_task)
    get a chance to run before assertions."""
    for _ in range(5):
        await asyncio.sleep(0)


def _make_sandbox_factory() -> MagicMock:
    """Return a mock sandbox factory whose context manager yields a mock sandbox."""
    factory = MagicMock(spec=BaseStatelessSandboxFactory)
    sandbox = MagicMock(spec=BaseStatelessSandbox)
    cm = MagicMock()
    cm.__aenter__ = AsyncMock(return_value=sandbox)
    cm.__aexit__ = AsyncMock(return_value=False)
    factory.create.return_value = cm
    return factory


def _make_store() -> MagicMock:
    store = MagicMock(spec=BaseSkillStore)
    store.load = AsyncMock(return_value=None)
    return store


class TestTaskDetails:
    def test_basic_construction(self) -> None:
        task = TaskTool.TaskDetails(subtask="Do something.", summary="Doing thing")
        assert task.subtask == "Do something."
        assert task.summary == "Doing thing"
        assert task.skill is None

    def test_skill_field_set(self) -> None:
        task = TaskTool.TaskDetails(
            subtask="Analyse data.", summary="Analyse", skill="data-science"
        )
        assert task.skill == "data-science"

    def test_skill_defaults_to_none(self) -> None:
        task = TaskTool.TaskDetails(subtask="x", summary="y")
        assert task.skill is None

    def test_missing_subtask_raises(self) -> None:
        with pytest.raises(Exception):
            TaskTool.TaskDetails(summary="only summary")  # type: ignore[call-arg]

    def test_missing_summary_raises(self) -> None:
        with pytest.raises(Exception):
            TaskTool.TaskDetails(subtask="only subtask")  # type: ignore[call-arg]


class TestCreateTaskToolsStructure:
    def test_returns_list_with_one_tool(self) -> None:
        tools = create_task_tools(
            _make_workspace(),
            session_temp_dir=Path("/session"),
            datasci_config=OpenDataSciConfig(),
            llm=FakeListChatModel(responses=[]),
            sandbox_factory=_make_sandbox_factory(),
            background_task_manager=BackgroundTaskManager(DesktopBackgroundTaskDetailsStore()),
            skill_store=_make_store(),
        )
        assert len(tools) == 1

    def test_tool_name_is_task(self) -> None:
        tools = create_task_tools(
            _make_workspace(),
            session_temp_dir=Path("/session"),
            datasci_config=OpenDataSciConfig(),
            llm=FakeListChatModel(responses=[]),
            sandbox_factory=_make_sandbox_factory(),
            background_task_manager=BackgroundTaskManager(DesktopBackgroundTaskDetailsStore()),
            skill_store=_make_store(),
        )
        assert tools[0].name == "task"


_AGENT_PATCH = "opendatasci.tools.tasks.WorkerAgent"


def _make_tool(**overrides) -> TaskTool:
    kwargs = {
        "workspace": _make_workspace(),
        "session_temp_dir": Path("/session"),
        "datasci_config": OpenDataSciConfig(),
        "llm": FakeListChatModel(responses=[]),
        "sandbox_factory": _make_sandbox_factory(),
        "skill_store": _make_store(),
        "background_task_manager": BackgroundTaskManager(DesktopBackgroundTaskDetailsStore()),
        **overrides,
    }
    return TaskTool(**kwargs)


class TestRunOne:
    @pytest.mark.asyncio
    async def test_returns_agent_output(self) -> None:
        tool = _make_tool()
        with patch(_AGENT_PATCH) as mock_agent_cls:
            mock_agent_cls.return_value.ainvoke = AsyncMock(return_value="direct output")
            result = await tool._arun_one(
                0,
                TaskTool.TaskDetails(subtask="Do X.", summary="X"),
                None,
                MagicMock(),
            )
        assert result == "direct output"

    @pytest.mark.asyncio
    async def test_runtime_error_returned_as_string(self) -> None:
        tool = _make_tool()
        with patch(_AGENT_PATCH) as mock_agent_cls:
            mock_agent_cls.return_value.ainvoke = AsyncMock(side_effect=RuntimeError("boom"))
            result = await tool._arun_one(
                0,
                TaskTool.TaskDetails(subtask="Fail.", summary="F"),
                None,
                MagicMock(),
            )
        assert "boom" in result

    @pytest.mark.asyncio
    async def test_skill_resolved_from_store(self) -> None:
        store = _make_store()
        store.load = AsyncMock(return_value="skill_obj")
        tool = _make_tool(skill_store=store)
        with patch(_AGENT_PATCH) as mock_agent_cls:
            mock_agent_cls.return_value.ainvoke = AsyncMock(return_value="ok")
            await tool._arun_one(
                0,
                TaskTool.TaskDetails(subtask="T.", summary="s", skill="data-science"),
                None,
                MagicMock(),
            )
        store.load.assert_awaited_once_with("data-science")

    @pytest.mark.asyncio
    async def test_unknown_skill_logs_warning_without_raising(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        store = _make_store()
        store.load = AsyncMock(return_value=None)
        tool = _make_tool(skill_store=store)
        with patch(_AGENT_PATCH) as mock_agent_cls:
            mock_agent_cls.return_value.ainvoke = AsyncMock(return_value="ok")
            with caplog.at_level("WARNING"):
                result = await tool._arun_one(
                    0,
                    TaskTool.TaskDetails(subtask="T.", summary="s", skill="nonexistent"),
                    None,
                    MagicMock(),
                )
        assert result == "ok"
        assert "nonexistent" in caplog.text

    @pytest.mark.asyncio
    async def test_worker_gets_its_own_file_tools(self) -> None:
        # The worker prompt tells it to change text files with these tools.
        tool = _make_tool()
        with patch(_AGENT_PATCH) as mock_agent_cls:
            mock_agent_cls.return_value.ainvoke = AsyncMock(return_value="ok")
            await tool._arun_one(
                0, TaskTool.TaskDetails(subtask="x", summary="y"), None, MagicMock()
            )
        _, kwargs = mock_agent_cls.call_args
        file_tools = [
            t for t in kwargs["tools"] if t.name in {"read_file", "edit_file", "write_file"}
        ]
        assert len(file_tools) == 3
        assert all(t.workspace is tool.workspace for t in file_tools)  # type: ignore[attr-defined]

    @staticmethod
    async def _worker_tools(tool: TaskTool, task_id: UUID | None = None) -> dict[str, BaseTool]:
        with patch(_AGENT_PATCH) as mock_agent_cls:
            mock_agent_cls.return_value.ainvoke = AsyncMock(return_value="ok")
            await tool._arun_one(
                0, TaskTool.TaskDetails(subtask="x", summary="y"), task_id, MagicMock()
            )
        return {t.name: t for t in mock_agent_cls.call_args.kwargs["tools"]}

    async def test_worker_tools(self) -> None:
        cloud = {
            "execute",
            "list_python_packages",
            "load_skill",
            "list_skills",
            "read_file",
            "edit_file",
            "write_file",
        }
        assert set(await self._worker_tools(_make_tool())) == cloud
        # In the cloud the agent keeps no session folder on this machine.
        assert set(await self._worker_tools(_make_tool(session_temp_dir=None))) == cloud
        desktop = _make_workspace()
        desktop.local_directory = Path("/tmp/workspace")
        tools = await self._worker_tools(_make_tool(workspace=desktop))
        assert set(tools) == cloud | {"grep", "list_workspace_files", "web_search", "fetch_url"}

    async def test_worker_tool_outputs_wait_in_the_sessions_folder(self, tmp_path: Path) -> None:
        from opendatasci.inboxes import MemoryInbox
        from opendatasci.inboxes.desktop import DesktopInbox

        task_id = uuid4()
        tools = await self._worker_tools(_make_tool(session_temp_dir=tmp_path), task_id)
        queue = tools["load_skill"].tool_outputs  # type: ignore[attr-defined]
        assert isinstance(queue._inbox, DesktopInbox)
        assert queue._inbox._folder == tmp_path / "inbox" / "tool_outputs" / task_id.hex[:8]
        cloud = await self._worker_tools(_make_tool(session_temp_dir=None))
        assert isinstance(cloud["load_skill"].tool_outputs._inbox, MemoryInbox)  # type: ignore[attr-defined]

    async def test_worker_fetches_like_the_agent_and_can_read_the_result(self) -> None:
        config = OpenDataSciConfig(fetch_url_credentials={"api.github.com": "Bearer t"})
        desktop = _make_workspace()
        desktop.local_directory = Path("/tmp/workspace")
        tools = await self._worker_tools(_make_tool(workspace=desktop, datasci_config=config))
        fetch, read = tools["fetch_url"], tools["read_file"]
        assert fetch.credentials == {"api.github.com": "Bearer t"}  # type: ignore[attr-defined]
        assert read.readable_dirs == (fetch.results_dir,)  # type: ignore[attr-defined]
        assert fetch.results_dir == Path("/session/tool_results")  # type: ignore[attr-defined]

    async def test_worker_gets_the_current_mcp_tools_for_workers(self) -> None:
        lookup = MagicMock(spec=BaseTool)
        lookup.name = "lookup"
        available: list[BaseTool] = []
        tool = _make_tool(mcp_tools=lambda: available)
        assert "lookup" not in await self._worker_tools(tool)
        available.append(lookup)
        assert "lookup" in await self._worker_tools(tool)

    @pytest.mark.asyncio
    async def test_worker_toolset_same_in_background_and_foreground_mode(self) -> None:
        # report_progress used to be bound only in background mode; now that
        # it's retired (monitoring moved to the scheduling agent's
        # monitor_task tool), a worker's toolset shouldn't depend on task_id.
        tool = _make_tool()
        with patch(_AGENT_PATCH) as mock_agent_cls:
            mock_agent_cls.return_value.ainvoke = AsyncMock(return_value="ok")
            await tool._arun_one(
                0, TaskTool.TaskDetails(subtask="x", summary="y"), uuid4(), MagicMock()
            )
        _, background_kwargs = mock_agent_cls.call_args
        background_tool_names = {t.name for t in background_kwargs["tools"]}

        with patch(_AGENT_PATCH) as mock_agent_cls:
            mock_agent_cls.return_value.ainvoke = AsyncMock(return_value="ok")
            await tool._arun_one(
                0, TaskTool.TaskDetails(subtask="x", summary="y"), None, MagicMock()
            )
        _, foreground_kwargs = mock_agent_cls.call_args
        foreground_tool_names = {t.name for t in foreground_kwargs["tools"]}

        assert background_tool_names == foreground_tool_names


class TestActivityLog:
    @pytest.mark.asyncio
    async def test_background_worker_tool_result_appends_activity(self) -> None:
        manager = BackgroundTaskManager(DesktopBackgroundTaskDetailsStore())
        task_id = uuid4()
        await manager.upsert_record(
            BackgroundTaskRecord(task_id=task_id, summary="s", status=BackgroundTaskStatus.RUNNING)
        )
        tool = _make_tool(background_task_manager=manager)

        async def _fake_ainvoke(task, system_prompt, on_event=None, **kwargs):
            on_event("task_tool_result", "execute", {"success": True, "output": "42"})
            return "done"

        async def _noop_dispatch(*args, **kwargs) -> None:
            return None

        with (
            patch(_AGENT_PATCH) as mock_agent_cls,
            patch("opendatasci.tools.tasks.adispatch_custom_event", _noop_dispatch),
        ):
            mock_agent_cls.return_value.ainvoke = _fake_ainvoke
            await tool._arun_one(
                0, TaskTool.TaskDetails(subtask="x", summary="y"), task_id, MagicMock()
            )
            await _drain_emit_tasks()

        record = await manager.get_task(task_id)
        assert record is not None
        assert record.activity == ["<tool>execute</tool>\n<output>42</output>"]

    @pytest.mark.asyncio
    async def test_foreground_worker_tool_result_does_not_raise(self) -> None:
        manager = BackgroundTaskManager(DesktopBackgroundTaskDetailsStore())
        tool = _make_tool(background_task_manager=manager)

        async def _fake_ainvoke(task, system_prompt, on_event=None, **kwargs):
            on_event("task_tool_result", "execute", {"success": True, "output": "42"})
            return "done"

        async def _noop_dispatch(*args, **kwargs) -> None:
            return None

        with (
            patch(_AGENT_PATCH) as mock_agent_cls,
            patch("opendatasci.tools.tasks.adispatch_custom_event", _noop_dispatch),
        ):
            mock_agent_cls.return_value.ainvoke = _fake_ainvoke
            await tool._arun_one(
                0, TaskTool.TaskDetails(subtask="x", summary="y"), None, MagicMock()
            )
            await _drain_emit_tasks()

        assert await manager.list_tasks() == []


class TestTaskTool:
    def _get_tool(
        self,
        datasci_config: OpenDataSciConfig | None = None,
        store: MagicMock | None = None,
    ):
        tools = create_task_tools(
            _make_workspace(),
            session_temp_dir=Path("/session"),
            datasci_config=datasci_config or OpenDataSciConfig(),
            llm=FakeListChatModel(responses=[]),
            sandbox_factory=_make_sandbox_factory(),
            skill_store=store or _make_store(),
            background_task_manager=BackgroundTaskManager(DesktopBackgroundTaskDetailsStore()),
        )
        return tools[0]

    @pytest.mark.asyncio
    async def test_single_worker_result_returned(self) -> None:
        tool = self._get_tool()
        with patch(_AGENT_PATCH) as mock_agent_cls:
            mock_agent_cls.return_value.ainvoke = AsyncMock(return_value="worker output")
            result = await tool.ainvoke(
                {
                    "subtasks": [TaskTool.TaskDetails(subtask="Do X.", summary="Do X")],
                    "summary": "s",
                    "communication": "spawning",
                }
            )
        assert "Do X." in result
        assert "worker output" in result

    @pytest.mark.asyncio
    async def test_multiple_workers_all_results_included(self) -> None:
        tool = self._get_tool()
        call_count = 0

        async def _run(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            return f"output_{call_count}"

        with patch(_AGENT_PATCH) as mock_agent_cls:
            mock_agent_cls.return_value.ainvoke = _run
            result = await tool.ainvoke(
                {
                    "subtasks": [
                        TaskTool.TaskDetails(subtask="Task A.", summary="A"),
                        TaskTool.TaskDetails(subtask="Task B.", summary="B"),
                    ],
                    "summary": "s",
                    "communication": "spawning",
                }
            )
        assert "Task A." in result
        assert "Task B." in result

    @pytest.mark.asyncio
    async def test_worker_exception_reported_in_output(self) -> None:
        # RuntimeError from agent.ainvoke is caught inside _run_one and returned as
        # its string message; other exceptions propagate and get the "Error: worker
        # failed" prefix from task.  Both paths include the message text.
        tool = self._get_tool()
        with patch(_AGENT_PATCH) as mock_agent_cls:
            mock_agent_cls.return_value.ainvoke = AsyncMock(side_effect=RuntimeError("boom"))
            result = await tool.ainvoke(
                {
                    "subtasks": [TaskTool.TaskDetails(subtask="Fail task.", summary="Fail")],
                    "summary": "s",
                    "communication": "spawning",
                }
            )
        assert "boom" in result

    @pytest.mark.asyncio
    async def test_task_done_event_dispatched_with_success(self) -> None:
        # Worker lifecycle signals are now dispatched into the caller's event
        # stream via adispatch_custom_event("task_event", ...) rather than via
        # side-channel queues. The "task_done" event must carry idx and success.
        recorded: list[dict] = []

        async def _record(name: str, payload: dict, **_: object) -> None:
            recorded.append(payload)

        tool = self._get_tool()
        with (
            patch(_AGENT_PATCH) as mock_agent_cls,
            patch("opendatasci.tools.tasks.adispatch_custom_event", _record),
        ):
            mock_agent_cls.return_value.ainvoke = AsyncMock(return_value="ok")
            await tool.ainvoke(
                {
                    "subtasks": [TaskTool.TaskDetails(subtask="Succeed.", summary="ok")],
                    "summary": "s",
                    "communication": "go",
                }
            )
            await _drain_emit_tasks()

        done = [p for p in recorded if p.get("event_type") == "task_done"]
        assert len(done) == 1
        assert done[0]["task_idx"] == 0
        assert done[0]["success"] is True
        # Completion is told once.
        assert {p["event_type"] for p in recorded} == {"task_started", "task_done"}

    @pytest.mark.asyncio
    async def test_task_started_event_dispatched(self) -> None:
        recorded: list[dict] = []

        async def _record(name: str, payload: dict, **_: object) -> None:
            recorded.append(payload)

        tool = self._get_tool()
        with (
            patch(_AGENT_PATCH) as mock_agent_cls,
            patch("opendatasci.tools.tasks.adispatch_custom_event", _record),
        ):
            mock_agent_cls.return_value.ainvoke = AsyncMock(return_value="done")
            await tool.ainvoke(
                {
                    "subtasks": [TaskTool.TaskDetails(subtask="Task.", summary="my task")],
                    "summary": "s",
                    "communication": "go",
                }
            )
            await _drain_emit_tasks()

        assert "task_started" in [p.get("event_type") for p in recorded]

    @pytest.mark.asyncio
    async def test_preloaded_skill_applied_to_worker_session(self) -> None:
        mock_store = MagicMock(spec=BaseSkillStore)
        mock_store.load = AsyncMock(return_value=None)
        tools = create_task_tools(
            _make_workspace(),
            session_temp_dir=Path("/session"),
            datasci_config=OpenDataSciConfig(),
            llm=FakeListChatModel(responses=[]),
            sandbox_factory=_make_sandbox_factory(),
            skill_store=mock_store,
            background_task_manager=BackgroundTaskManager(DesktopBackgroundTaskDetailsStore()),
        )
        tool = tools[0]
        with patch(_AGENT_PATCH) as mock_agent_cls:
            mock_agent_cls.return_value.ainvoke = AsyncMock(return_value="done")
            await tool.ainvoke(
                {
                    "subtasks": [
                        TaskTool.TaskDetails(subtask="T.", summary="s", skill="data-science")
                    ],
                    "summary": "s",
                    "communication": "go",
                }
            )
        mock_store.load.assert_awaited_once_with("data-science")

    @pytest.mark.asyncio
    async def test_a_slow_worker_keeps_the_results_of_the_others(self) -> None:
        tool = self._get_tool(datasci_config=OpenDataSciConfig(worker_timeout_seconds=0.05))

        async def _run(task: str, *args: object, **kwargs: object) -> str:
            if task == "Slow.":
                await asyncio.sleep(10)
            return "finished in time"

        with patch(_AGENT_PATCH) as mock_agent_cls:
            mock_agent_cls.return_value.ainvoke = _run
            result = await tool.ainvoke(
                {
                    "subtasks": [
                        TaskTool.TaskDetails(subtask="Slow.", summary="slow"),
                        TaskTool.TaskDetails(subtask="Fast.", summary="fast"),
                    ],
                    "summary": "s",
                }
            )

        slow, fast = result.split("\n\n---\n\n")
        assert "Error: worker stopped after 0.05 seconds" in slow
        assert "finished in time" in fast

    async def test_a_worker_past_the_timeout_is_reported_as_failed(self) -> None:
        tool = self._get_tool(datasci_config=OpenDataSciConfig(worker_timeout_seconds=0.01))

        async def _slow(*args: object, **kwargs: object) -> None:
            await asyncio.sleep(10)

        with (
            patch(_AGENT_PATCH) as mock_agent_cls,
            patch("opendatasci.tools.tasks.adispatch_custom_event", AsyncMock()) as dispatch,
        ):
            mock_agent_cls.return_value.ainvoke = _slow
            await tool.ainvoke(
                {"subtasks": [TaskTool.TaskDetails(subtask="S.", summary="s")], "summary": "s"}
            )
            await asyncio.sleep(0)

        done = [
            c.args[1] for c in dispatch.call_args_list if c.args[1]["event_type"] == "task_done"
        ]
        assert [event["success"] for event in done] == [False]


class TestRunMode:
    @pytest.mark.asyncio
    async def test_default_run_mode_returns_result_synchronously(self) -> None:
        tool = _make_tool()
        with patch(_AGENT_PATCH) as mock_agent_cls:
            mock_agent_cls.return_value.ainvoke = AsyncMock(return_value="worker output")
            result = await tool.ainvoke(
                {
                    "subtasks": [TaskTool.TaskDetails(subtask="Do X.", summary="X")],
                    "summary": "s",
                    "communication": "go",
                }
            )
        assert "worker output" in result

    @pytest.mark.asyncio
    async def test_background_mode_returns_immediately_with_task_id(self) -> None:
        tool = _make_tool()

        async def _slow_run(*args, **kwargs):
            await asyncio.sleep(10)
            return "never"

        with patch(_AGENT_PATCH) as mock_agent_cls:
            mock_agent_cls.return_value.ainvoke = _slow_run
            result = await asyncio.wait_for(
                tool.ainvoke(
                    {
                        "subtasks": [TaskTool.TaskDetails(subtask="Slow.", summary="slow")],
                        "summary": "s",
                        "communication": "go",
                        "run_mode": "background",
                    }
                ),
                timeout=1,
            )

        assert "scheduled" in result.lower()
        records = await tool.background_task_manager.list_tasks()
        assert len(records) == 1
        for record in records:
            await tool.background_task_manager.cancel_task(record.task_id)
        await asyncio.gather(
            *(t for t in tool.background_task_manager._tasks.values()), return_exceptions=True
        )

    @pytest.mark.asyncio
    async def test_background_mode_one_task_id_per_subtask(self) -> None:
        tool = _make_tool()

        async def _slow_run(*args, **kwargs):
            await asyncio.sleep(10)
            return "never"

        with patch(_AGENT_PATCH) as mock_agent_cls:
            mock_agent_cls.return_value.ainvoke = _slow_run
            result = await asyncio.wait_for(
                tool.ainvoke(
                    {
                        "subtasks": [
                            TaskTool.TaskDetails(subtask="Slow A.", summary="A"),
                            TaskTool.TaskDetails(subtask="Slow B.", summary="B"),
                        ],
                        "summary": "s",
                        "communication": "go",
                        "run_mode": "background",
                    }
                ),
                timeout=1,
            )

        assert "scheduled 2 background task" in result.lower()
        records = await tool.background_task_manager.list_tasks()
        assert len(records) == 2
        assert {r.summary for r in records} == {"A", "B"}
        assert len({r.task_id for r in records}) == 2

        for record in records:
            await tool.background_task_manager.cancel_task(record.task_id)
        await asyncio.gather(
            *(t for t in tool.background_task_manager._tasks.values()), return_exceptions=True
        )

    @pytest.mark.asyncio
    async def test_background_mode_runs_worker_in_background(self) -> None:
        tool = _make_tool()
        ran = asyncio.Event()

        async def _run(*args, **kwargs):
            ran.set()
            return "done"

        with patch(_AGENT_PATCH) as mock_agent_cls:
            mock_agent_cls.return_value.ainvoke = _run
            await tool.ainvoke(
                {
                    "subtasks": [TaskTool.TaskDetails(subtask="T.", summary="s")],
                    "summary": "s",
                    "communication": "go",
                    "run_mode": "background",
                }
            )
            await asyncio.wait_for(ran.wait(), timeout=1)

    @pytest.mark.asyncio
    async def test_background_mode_task_failure_is_logged_not_raised(self) -> None:
        tool = _make_tool()
        with patch(_AGENT_PATCH) as mock_agent_cls:
            mock_agent_cls.return_value.ainvoke = AsyncMock(side_effect=RuntimeError("boom"))
            result = await tool.ainvoke(
                {
                    "subtasks": [TaskTool.TaskDetails(subtask="Fail.", summary="s")],
                    "summary": "s",
                    "communication": "go",
                    "run_mode": "background",
                }
            )
            assert "scheduled" in result.lower()
            await _drain_emit_tasks()


class TestWorkerMessaging:
    """With a cross-session manager, each worker is an agent others can message."""

    async def test_no_messaging_without_a_manager(self) -> None:
        tool = _make_tool()
        with patch(_AGENT_PATCH) as mock_agent_cls:
            mock_agent_cls.return_value.ainvoke = AsyncMock(return_value="ok")
            await tool._arun_one(
                0, TaskTool.TaskDetails(subtask="x", summary="y"), None, MagicMock()
            )
        _, kwargs = mock_agent_cls.call_args
        assert not {"list_agents", "message_agent"} & {t.name for t in kwargs["tools"]}
        assert kwargs.get("cross_session_manager") is None

    async def test_worker_gets_its_id_and_the_agents_messaging(self, tmp_path: Path) -> None:
        from opendatasci.communication.desktop import DesktopCrossSessionCommunicationManager

        async with DesktopCrossSessionCommunicationManager(tmp_path).for_agent("main") as main:
            tool = _make_tool(cross_session_manager=main)
            task_id = uuid4()
            with patch(_AGENT_PATCH) as mock_agent_cls:
                mock_agent_cls.return_value.agent_id = task_id.hex[:8]
                mock_agent_cls.return_value.ainvoke = AsyncMock(return_value="ok")
                await tool._arun_one(
                    0, TaskTool.TaskDetails(subtask="x", summary="y"), task_id, MagicMock()
                )
            _, kwargs = mock_agent_cls.call_args
            assert kwargs["agent_id"] == task_id.hex[:8]
            assert kwargs["cross_session_manager"] is main
            edit = next(t for t in kwargs["tools"] if t.name == "edit_file")
            assert edit.agent_messaging is True  # type: ignore[attr-defined]

    async def test_background_tasks_report_their_worker_ids(self, tmp_path: Path) -> None:
        from opendatasci.communication.desktop import DesktopCrossSessionCommunicationManager

        async with DesktopCrossSessionCommunicationManager(tmp_path).for_agent("main") as main:
            manager = BackgroundTaskManager(DesktopBackgroundTaskDetailsStore())
            tool = _make_tool(cross_session_manager=main, background_task_manager=manager)
            with patch(_AGENT_PATCH) as mock_agent_cls:
                mock_agent_cls.return_value.ainvoke = AsyncMock(return_value="ok")
                result = await tool._arun(
                    subtasks=[TaskTool.TaskDetails(subtask="x", summary="y")],
                    summary="s",
                    communication="c",
                    run_mode="background",
                )
                (record,) = await manager.list_tasks()
                await asyncio.sleep(0.05)
        assert f"worker agent ID: {record.task_id.hex[:8]}" in result


class TestWorkerTools:
    async def test_a_worker_has_the_agents_shared_tools(self) -> None:
        """A tool added to the shared ones reaches workers too."""
        workspace = _make_workspace()
        workspace.local_directory = Path("/tmp/workspace")
        tool = _make_tool(workspace=workspace)
        with patch(_AGENT_PATCH) as mock_agent_cls:
            mock_agent_cls.return_value.ainvoke = AsyncMock(return_value="ok")
            await tool._arun_one(
                0, TaskTool.TaskDetails(subtask="T.", summary="s"), None, MagicMock()
            )
        names = [t.name for t in mock_agent_cls.call_args.kwargs["tools"]]
        shared = create_shared_tools(
            workspace,
            MagicMock(spec=BaseStatelessSandbox),
            _make_store(),
            ToolOutputQueue(),
            Path("/session"),
            {},
            agent_messaging=False,
            list_packages=True,
        )
        assert names == [t.name for t in shared]
        assert {"execute", "fetch_url", "grep", "load_skill", "read_file"} <= set(names)
