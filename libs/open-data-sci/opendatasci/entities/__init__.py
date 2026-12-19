"""Plain data types shared across the package: modes, skills, MCP servers, providers.

They sit at the bottom: this package imports nothing of ``opendatasci`` but ``_utils``,
so any module can import it. ``import-linter`` checks it, with the other layers
(``[tool.importlinter]`` in ``pyproject.toml``).
"""
