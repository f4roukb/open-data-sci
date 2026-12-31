"""Shows the Sphinx markup of our docstrings as Markdown on the docs site.

The docstrings refer to code as ``:class:`~package.module.Name```, which the site
would show as is.
"""

import re
from typing import Any

import griffe

_ROLE = re.compile(r":(?:class|meth|func|attr|mod|data|exc):`(~?)([^`]+)`")
_CODE_FOLLOWS = re.compile(r"::$", re.MULTILINE)


def to_markdown(docstring: str) -> str:
    """*docstring* with its references as code, and ``::`` before an example as ``:``."""

    def name(match: re.Match[str]) -> str:
        shortened, target = match.groups()
        return f"`{target.rpartition('.')[2] if shortened else target}`"

    return _CODE_FOLLOWS.sub(":", _ROLE.sub(name, docstring))


class SphinxRoles(griffe.Extension):
    """Converts every docstring as it is loaded."""

    def on_instance(self, *, obj: griffe.Object, **_: Any) -> None:
        if obj.docstring is not None:
            obj.docstring.value = to_markdown(obj.docstring.value)
