"""Unit tests for opendatasci._tui.app."""

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from opendatasci._tui.adapter import SubmitAction
from opendatasci._tui.app import OpenDataSciApp, main
from opendatasci._tui.chat.widgets import SmartInput
from opendatasci.configs import OpenDataSciConfig

# ---------------------------------------------------------------------------
# main() — argument parsing
# ---------------------------------------------------------------------------


class TestMainArgparse:
    """Verify that main() correctly parses TUI arguments and passes them to OpenDataSciApp."""

    def _run_main(
        self,
        argv: list[str],
        settings: dict[str, object] | None = None,
        secrets: dict[str, object] | None = None,
    ) -> MagicMock:
        """Run main() with the given argv and return the OpenDataSciApp class mock."""
        app_instance = MagicMock()
        app_instance.run = MagicMock()
        app_cls = MagicMock(return_value=app_instance)

        with (
            patch("sys.argv", ["opendatasci"] + argv),
            patch("opendatasci._tui.app.OpenDataSciApp", app_cls),
            patch("dotenv.load_dotenv"),
            patch("opendatasci._tui.app.load_secrets", return_value=secrets or {}),
            patch("opendatasci._tui.app.load_settings", return_value=settings or {}),
        ):
            main()

        return app_cls

    def _agent_config(self, argv: list[str]) -> OpenDataSciConfig:
        """Return the OpenDataSciConfig passed to OpenDataSciApp for the given argv."""
        return self._run_main(argv).call_args[1]["datasci_config"]

    def test_positional_path_passed_to_app(self) -> None:
        app_cls = self._run_main(["data.csv"])
        assert app_cls.call_args[1]["workspace_path"] == "data.csv"

    @pytest.mark.parametrize(
        ("settings", "secrets", "first"),
        [
            ({}, {}, True),
            ({"theme": "dark"}, {}, False),
            ({}, {"openai_api_key": "sk"}, True),
        ],
    )
    def test_it_is_the_first_launch_until_settings_are_saved(
        self, settings: dict[str, object], secrets: dict[str, object], first: bool
    ) -> None:
        app_cls = self._run_main(["data.csv"], settings, secrets)
        assert app_cls.call_args[1]["first_launch"] is first

    def test_default_provider_is_anthropic(self) -> None:
        assert self._agent_config(["data.csv"]).provider == "anthropic"

    def test_default_model_anthropic_is_claude_opus(self) -> None:
        assert self._agent_config(["data.csv"]).model == "claude-opus-5-6"

    def test_region_flag_is_removed(self) -> None:
        """--region is no longer a valid flag; aws_region defaults via OpenDataSciConfig."""
        with pytest.raises(SystemExit):
            self._run_main(["data.csv", "--region", "us-east-2"])

    def test_secondary_provider_defaults_to_anthropic(self) -> None:
        assert self._agent_config(["data.csv"]).secondary_provider == "anthropic"

    def test_missing_selection_includes_all_four_fields_by_default(self) -> None:
        app_cls = self._run_main(["data.csv"])
        missing = app_cls.call_args[1]["missing_selection"]
        assert set(missing) == {
            "provider",
            "model",
            "secondary_provider",
            "secondary_model",
            "theme",
        }

    def test_missing_selection_excludes_fields_set_by_config_yaml(self, tmp_path: Path) -> None:
        yaml_file = tmp_path / "cfg.yaml"
        yaml_file.write_text("provider: openai\nmodel: gpt-6.2-sol\n")
        app_cls = self._run_main(["data.csv", "--config", str(yaml_file)])
        missing = app_cls.call_args[1]["missing_selection"]
        assert "provider" not in missing
        assert "model" not in missing
        assert "secondary_provider" in missing
        assert "secondary_model" in missing

    def test_missing_selection_excludes_fields_set_by_persisted_settings(self) -> None:
        from opendatasci._tui.style import theme as _theme

        app_instance = MagicMock()
        app_instance.run = MagicMock()
        app_cls = MagicMock(return_value=app_instance)
        try:
            with (
                patch("sys.argv", ["opendatasci", "data.csv"]),
                patch("opendatasci._tui.app.OpenDataSciApp", app_cls),
                patch("dotenv.load_dotenv"),
                patch("opendatasci._tui.app.load_secrets", return_value={}),
                patch(
                    "opendatasci._tui.app.load_settings",
                    return_value={"theme": "light", "provider": "openai", "model": "gpt-6.2-sol"},
                ),
            ):
                main()
        finally:
            _theme.set_active("dark (colorblind)")
        missing = app_cls.call_args[1]["missing_selection"]
        assert "theme" not in missing
        assert "provider" not in missing
        assert "model" not in missing
        assert "secondary_provider" in missing
        assert "secondary_model" in missing

    def test_session_id_is_passed_to_app(self) -> None:
        app_cls = self._run_main(["data.csv"])
        assert "session_id" in app_cls.call_args[1]

    def test_session_id_is_full_hex(self) -> None:
        session_id = self._run_main(["data.csv"]).call_args[1]["session_id"]
        # session_id is a full, untruncated uuid4().hex (32 hex chars).
        assert len(session_id) == 32
        assert all(c in "0123456789abcdef" for c in session_id)

    def test_session_id_is_unique_per_run(self) -> None:
        ids = {self._run_main(["data.csv"]).call_args[1]["session_id"] for _ in range(5)}
        assert len(ids) == 5

    def test_config_flag_loads_yaml(self, tmp_path: Path) -> None:
        yaml_file = tmp_path / "cfg.yaml"
        yaml_file.write_text(
            "provider: openai\nmodel: gpt-6.2-sol\nsecondary_provider: anthropic\nsecondary_model: claude-haiku-5-5\n"
        )
        cfg = self._agent_config(["data.csv", "--config", str(yaml_file)])
        assert cfg.provider == "openai"
        assert cfg.model == "gpt-6.2-sol"
        assert cfg.secondary_provider == "anthropic"
        assert cfg.secondary_model == "claude-haiku-5-5"

    def test_config_file_wins_over_saved_settings(self, tmp_path: Path) -> None:
        yaml_file = tmp_path / "cfg.yaml"
        yaml_file.write_text("name: FromFile\ndisabled_tools: []\n")
        app_cls = self._run_main(
            ["data.csv", "--config", str(yaml_file)],
            settings={
                "name": "Saved",
                "disabled_tools": ["web_search"],
                "model": "claude-opus-5-5",
            },
        )
        cfg = app_cls.call_args[1]["datasci_config"]
        assert cfg.name == "FromFile"
        assert cfg.disabled_tools == []
        assert cfg.model == "claude-opus-5-5"  # not in the file: the saved setting applies

    def test_saved_desktop_settings_fill_in_the_section(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("OPENDATASCI_DESKTOP_NOTEBOOK_CELL_TIMEOUT", "9")
        yaml_file = tmp_path / "cfg.yaml"
        yaml_file.write_text("desktop:\n  code_exec_timeout: 5\n")
        saved = {
            "desktop_code_exec_timeout": "60",
            "desktop_notebook_cell_timeout": "60",
            "deep_learning": True,
            "database_connections": {"sales": "postgresql://h/db"},
        }
        app_cls = self._run_main(["data.csv", "--config", str(yaml_file)], settings=saved)
        desktop = app_cls.call_args[1]["datasci_config"].desktop
        assert desktop.code_exec_timeout == 5  # the file wins
        assert desktop.notebook_cell_timeout == 9  # so does the environment
        assert desktop.deep_learning is True
        assert list(desktop.database_connections) == ["sales"]

    def test_a_setting_that_moved_stops_with_where_it_went(self, tmp_path: Path) -> None:
        yaml_file = tmp_path / "cfg.yaml"
        yaml_file.write_text("deep_learning: true\n")
        with pytest.raises(SystemExit, match="deep_learning is desktop.deep_learning"):
            self._run_main(["data.csv", "--config", str(yaml_file)])

    def test_a_missing_config_file_stops_with_one_line(self, tmp_path: Path) -> None:
        missing = tmp_path / "nope.yaml"
        with pytest.raises(SystemExit) as stop:
            self._run_main(["data.csv", "--config", str(missing)])
        assert stop.value.code == (
            f"Can't read the config file {missing}: No such file or directory"
        )

    @pytest.mark.parametrize("content", ["a: [", "- a\n", "provider: nope\n"])
    def test_a_config_file_with_mistakes_stops_with_one_line(
        self, tmp_path: Path, content: str
    ) -> None:
        yaml_file = tmp_path / "cfg.yaml"
        yaml_file.write_text(content)
        with pytest.raises(SystemExit, match="Invalid config file") as stop:
            self._run_main(["data.csv", "--config", str(yaml_file)])
        assert "\n" not in str(stop.value.code)

    def test_an_unknown_name_in_dotenv_is_named_in_full(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / ".env").write_text("OPENDATASCI_FOO=1\n")
        monkeypatch.chdir(tmp_path)
        with patch("opendatasci._tui.app.load_dotenv"), pytest.raises(SystemExit) as stop:
            self._run_main(["data.csv"])
        assert stop.value.code == (
            "Invalid configuration: OPENDATASCI_FOO in .env is not a setting"
        )

    def test_tool_calls_are_hidden_by_default(self) -> None:
        assert self._run_main(["data.csv"]).call_args[1]["show_tool_calls"] is False

    def test_show_tool_calls_comes_from_saved_settings(self) -> None:
        app_cls = self._run_main(["data.csv"], settings={"show_tool_calls": True})
        assert app_cls.call_args[1]["show_tool_calls"] is True

    def test_app_builds_the_desktop_python_env(self) -> None:
        create_python_env = self._run_main(["data.csv"]).call_args[1]["create_python_env"]
        with patch("opendatasci._tui.app.create_desktop_python_env") as create:
            create_python_env(True)
        create.assert_called_once_with(
            deep_learning=True, operating_system=OpenDataSciConfig().operating_system
        )


# ---------------------------------------------------------------------------
# OpenDataSciApp.on_submit — history wiring
# ---------------------------------------------------------------------------


def _make_app() -> tuple[OpenDataSciApp, MagicMock]:
    """Bare OpenDataSciApp with mocked query_one and controller."""
    app = OpenDataSciApp.__new__(OpenDataSciApp)
    mock_input = MagicMock()
    app.query_one = MagicMock(return_value=mock_input)
    app._controller = MagicMock()
    app._controller.accept_completion = MagicMock(return_value=False)
    return app, mock_input


# ---------------------------------------------------------------------------
# OpenDataSciApp.refresh_theme — live /theme <name> switching
# ---------------------------------------------------------------------------


class TestRefreshTheme:
    def test_refresh_theme_calls_refresh_css(self) -> None:
        app, _ = _make_app()
        app.refresh_css = MagicMock()

        app.refresh_theme()

        app.refresh_css.assert_called_once()


class TestOnSubmitHistory:
    async def test_push_history_called_for_non_empty_submission(self) -> None:
        app, mock_input = _make_app()
        app._controller.on_submit = AsyncMock(return_value=(SubmitAction.NONE, ""))
        event = MagicMock()
        event.value = "  analyse the data  "

        await app.on_submit(event)

        mock_input.push_history.assert_called_once_with("analyse the data")

    async def test_push_history_not_called_for_whitespace_only(self) -> None:
        app, mock_input = _make_app()
        app._controller.on_submit = AsyncMock(return_value=(SubmitAction.NONE, ""))
        event = MagicMock()
        event.value = "   "

        await app.on_submit(event)

        mock_input.push_history.assert_not_called()


# ---------------------------------------------------------------------------
# OpenDataSciApp.on_input_key — history wiring
# ---------------------------------------------------------------------------


class TestOnInputVerticalMove:
    def _app(
        self, *, completing: bool = False, moves_row: bool = False, navigates: bool = True
    ) -> tuple[OpenDataSciApp, MagicMock]:
        app, mock_input = _make_app()
        app._controller.has_completion_matches = completing
        mock_input.move_cursor_row.return_value = moves_row
        mock_input.navigate_history.return_value = navigates
        return app, mock_input

    @pytest.mark.parametrize("direction", [-1, 1])
    def test_navigates_history_at_the_edge_of_the_text(self, direction: int) -> None:
        app, mock_input = self._app()

        app.on_input_vertical_move(SmartInput.VerticalMove(direction))

        mock_input.navigate_history.assert_called_once_with(direction)
        app._controller.suppress_next_input_change.assert_called_once()
        app._controller.cancel_input_change_suppression.assert_not_called()

    def test_moving_within_the_text_leaves_history_alone(self) -> None:
        app, mock_input = self._app(moves_row=True)

        app.on_input_vertical_move(SmartInput.VerticalMove(-1))

        mock_input.navigate_history.assert_not_called()
        app._controller.suppress_next_input_change.assert_not_called()

    def test_completion_takes_precedence(self) -> None:
        app, mock_input = self._app(completing=True)

        app.on_input_vertical_move(SmartInput.VerticalMove(-1))

        app._controller.cycle_completion.assert_called_once()
        mock_input.move_cursor_row.assert_not_called()
        mock_input.navigate_history.assert_not_called()

    def test_completing_is_reset_when_navigation_fails(self) -> None:
        app, _ = self._app(navigates=False)

        app.on_input_vertical_move(SmartInput.VerticalMove(-1))

        app._controller.suppress_next_input_change.assert_called_once()
        app._controller.cancel_input_change_suppression.assert_called_once()


# ---------------------------------------------------------------------------
# Ctrl+C / Esc during a running turn (2.1.4)
# ---------------------------------------------------------------------------


class TestCtrlCDuringTurn:
    """Ctrl+C stops the running turn first; quitting stays a double-press while idle."""

    def _quit_ready_app(self, agent_running: bool) -> OpenDataSciApp:
        app, _ = _make_app()
        app._controller.agent_running = agent_running
        app._controller.stop_agent = AsyncMock()
        app._send_queued = MagicMock()
        app._quit_requested = False
        app._quit_timer = None
        app.exit = MagicMock()
        app.notify = MagicMock()
        app.set_timer = MagicMock()
        return app

    async def test_ctrl_c_stops_running_turn_instead_of_arming_quit(self) -> None:
        app = self._quit_ready_app(agent_running=True)

        await app.action_request_quit()

        app._controller.stop_agent.assert_awaited_once()
        app._send_queued.assert_called_once()
        assert app._quit_requested is False
        app.exit.assert_not_called()

    async def test_ctrl_c_while_idle_arms_quit(self) -> None:
        app = self._quit_ready_app(agent_running=False)

        await app.action_request_quit()

        app._controller.stop_agent.assert_not_awaited()
        assert app._quit_requested is True
        app.exit.assert_not_called()
        app.notify.assert_called_once()

    async def test_second_ctrl_c_while_idle_quits(self) -> None:
        app = self._quit_ready_app(agent_running=False)
        app._quit_requested = True

        await app.action_request_quit()

        app.exit.assert_called_once()


class TestEscDuringTurn:
    """A bare Esc during a turn stops the agent; UI dismissals take precedence."""

    def _esc_app(
        self,
        *,
        agent_running: bool = True,
        has_completion: bool = False,
        has_paste: bool = False,
        awaiting_choice: bool = False,
    ) -> OpenDataSciApp:
        app, _ = _make_app()
        controller = app._controller
        controller.agent_running = agent_running
        controller.has_completion_matches = has_completion
        controller.has_paste_attachment = has_paste
        controller.awaiting_choice = awaiting_choice
        controller.stop_agent = AsyncMock()
        app._send_queued = MagicMock()
        app._send_queued = MagicMock()
        app._run_agent = MagicMock()
        app._resume_with_input = MagicMock()
        return app

    async def test_bare_esc_stops_running_turn(self) -> None:
        app = self._esc_app()

        await app.action_focus_input()

        app._controller.stop_agent.assert_awaited_once()

    async def test_esc_does_not_stop_turn_when_idle(self) -> None:
        app = self._esc_app(agent_running=False)

        await app.action_focus_input()

        app._controller.stop_agent.assert_not_awaited()

    async def test_esc_dismisses_completion_without_stopping_turn(self) -> None:
        app = self._esc_app(has_completion=True)

        await app.action_focus_input()

        app._controller.hide_completion.assert_called_once()
        app._controller.stop_agent.assert_not_awaited()

    async def test_esc_discards_paste_without_stopping_turn(self) -> None:
        app = self._esc_app(has_paste=True)

        await app.action_focus_input()

        app._controller.clear_paste_attachment.assert_called_once()
        app._controller.stop_agent.assert_not_awaited()

    async def test_esc_cancels_choice_without_stopping_turn(self) -> None:
        app = self._esc_app(agent_running=False, awaiting_choice=True)
        app._controller.cancel_choice = AsyncMock(return_value="cancel")

        await app.action_focus_input()

        app._resume_with_input.assert_called_once_with("cancel")
        app._controller.stop_agent.assert_not_awaited()
