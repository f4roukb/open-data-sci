# Show the model an image

A tool's result is text. To let the model look at an image your own tool made, leave it in the agent's `ToolOutputQueue`. The model gets it in a message, right after the tool's step.

```python
import base64
from pathlib import Path

from langchain_core.tools import BaseTool, tool

from opendatasci.memory.messages import ToolOutputMessage
from opendatasci.tools import ToolOutputQueue


def create_show_logo(outputs: ToolOutputQueue, logo: Path) -> BaseTool:
    @tool
    async def show_logo() -> str:
        """Look at the company's logo, to match its colours in charts."""
        image = {
            "type": "image",
            "base64": base64.b64encode(logo.read_bytes()).decode(),
            "mime_type": "image/png",
        }
        await outputs.put(ToolOutputMessage(content=[image]))
        return "You see the logo in the next message."

    return show_logo
```

Give the agent the same queue as the tool: `Agent(tools=[create_show_logo(outputs, logo)], tool_outputs=outputs)`. The model must be one that accepts images.

The built-in tools do the same for `view_image`, for screenshots, and for the skills the agent loads.

## Where outputs wait

They wait only until the step ends. By default, that is in memory. To keep them if the process stops in between, give the queue an [inbox](background-tasks.md#keep-them-somewhere-else) that lasts. This one is in the session's temporary folder:

```python
from pathlib import Path

from opendatasci.tools import ToolOutputQueue, desktop_tool_outputs_inbox


def create_queue(session_temp_dir: Path, agent_id: str) -> ToolOutputQueue:
    inbox = desktop_tool_outputs_inbox(session_temp_dir, agent_id)
    return ToolOutputQueue(inbox)
```

## Reference

::: opendatasci.tools.ToolOutputQueue

::: opendatasci.tools.ToolOutput

::: opendatasci.tools.desktop_tool_outputs_inbox
