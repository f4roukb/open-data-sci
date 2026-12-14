"""Unit tests for opendatasci._tui.adapter."""

from opendatasci._tui.adapter import SubmitAction, UIAdapter
from opendatasci._tui.app import OpenDataSciApp


def _protocol_methods(protocol: type) -> set[str]:
    return {name for name in vars(protocol) if not name.startswith("_")}


class TestSubmitAction:
    def test_compares_equal_to_its_string_value(self) -> None:
        assert SubmitAction.RUN == "run"
        assert SubmitAction.NONE == ""


class TestUIAdapter:
    def test_app_implements_every_adapter_method(self) -> None:
        missing = {
            name for name in _protocol_methods(UIAdapter) if not hasattr(OpenDataSciApp, name)
        }
        assert missing == set()

    def test_adapter_sets_the_workspace_root(self) -> None:
        assert "set_workspace_root" in _protocol_methods(UIAdapter)

    def test_adapter_no_longer_renders_images(self) -> None:
        assert "add_image_block" not in _protocol_methods(UIAdapter)
