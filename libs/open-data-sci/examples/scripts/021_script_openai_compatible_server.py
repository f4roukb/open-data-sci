"""021 — Batch analysis script with an OpenAI-compatible server.

Identical workflow to 020_script_anthropic.py but driven by a local
OpenAI-compatible inference server (e.g. vLLM) instead of the Anthropic API.
No API key is required; the server must be running before this script starts.

Prerequisites:
    pip install open-data-sci
    # and the sandbox's system packages: see docs/get-started/installation.md

Start a vLLM server first (or any other OpenAI-compatible server):

    vllm serve Qwen/Qwen3.5-4B

Then run this script:

    python 021_script_openai_compatible_server.py

The script generates three synthetic monthly sales CSVs, processes each with
OpenDataSci, and writes reports to ./reports/.
"""

import asyncio
import csv
import logging
import random
from datetime import datetime, timedelta
from pathlib import Path

from opendatasci import Invocation, OpenDataSciConfig, create_desktop_agent
from opendatasci.python_env.desktop import create_desktop_python_env

# ── Logging ───────────────────────────────────────────────────────────────────

logging.basicConfig(
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
    level=logging.INFO,
)
log = logging.getLogger(__name__)


# ── Synthetic data ─────────────────────────────────────────────────────────────


def _write_sales_csv(path: Path, month: int, rng: random.Random) -> None:
    """Write a plausible monthly sales CSV to *path*."""
    start = datetime(2025, month, 1)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["date", "product", "region", "revenue", "units", "returned"])
        for hour in range(rng.randint(300, 600)):
            writer.writerow(
                [
                    f"{start + timedelta(hours=hour):%Y-%m-%d}",
                    rng.choice(["Widget A", "Widget B", "Gadget Pro", "Service Plan"]),
                    rng.choices(["EMEA", "APAC", "AMER"], weights=[0.4, 0.35, 0.25])[0],
                    round(rng.uniform(50, 5_000), 2),
                    rng.randint(1, 50),
                    int(rng.random() < 0.1),
                ]
            )


# ── Analysis ───────────────────────────────────────────────────────────────────

_PROMPT = """\
Analyse this monthly sales dataset and write a concise report with:
1. Total revenue and units sold, broken down by product and by region.
2. Return rate and its estimated revenue impact.
3. The top-performing product-region combination.
4. One concrete recommendation for next month, grounded in the data.
Keep the report under 300 words.
"""


async def analyse(csv_path: Path, config: OpenDataSciConfig, output_dir: Path) -> None:
    log.info("→ %s", csv_path.name)

    report_path = output_dir / csv_path.with_suffix(".report.txt").name

    final = ""
    async with create_desktop_agent(str(csv_path), config=config) as agent:
        events = agent.astream(Invocation.from_text(_PROMPT))
        while True:
            async for event in events:
                if event.type == "token":
                    print(event.content, end="", flush=True)
                elif event.type == "response":
                    final = event.content
                    print()
                elif event.type == "error":
                    log.error("Agent error for %s: %s", csv_path.name, event.content)
                    return
            # The agent can pause mid-turn to ask a question or to get an action
            # approved (risky code, deleting a notebook cell). Nobody is watching
            # a batch run, so refuse approvals and tell the agent to carry on
            # alone; otherwise the turn would end here.
            if await agent.is_approval_required():
                log.warning("   denied an action the agent asked to take")
                events = agent.resume_with_approval(False)
            elif await agent.is_user_input_required():
                log.warning("   the agent asked a question; telling it to use its judgment")
                events = agent.resume_with_input("No one is available. Use your best judgment.")
            else:
                break

    if final:
        header = f"# {csv_path.stem}  —  generated {datetime.now():%Y-%m-%d %H:%M}\n\n"
        report_path.write_text(header + final)
        log.info("   report  → %s", report_path)


# ── Entry point ────────────────────────────────────────────────────────────────


async def main() -> None:
    data_dir = Path("data")
    output_dir = Path("reports")
    data_dir.mkdir(exist_ok=True)
    output_dir.mkdir(exist_ok=True)

    rng = random.Random(0)
    for month in (1, 2, 3):
        p = data_dir / f"sales_2025_{month:02}.csv"
        if not p.exists():
            _write_sales_csv(p, month, rng)
            log.info("Created %s", p)

    # An OpenAI-compatible server (e.g. vLLM) must be running before this line executes.
    # Set OPENDATASCI_LLM_SERVER_BASE_URL if your server is not on the default
    # http://localhost:8000/v1 — e.g. OPENDATASCI_LLM_SERVER_BASE_URL=http://gpu-box:8000/v1
    config = OpenDataSciConfig(
        provider="openai_compatible_server",
        model="Qwen/Qwen3.5-4B",
    )

    # The agent's code runs in a Python environment of its own. The first run on a
    # machine builds it, which downloads the data science libraries.
    python_env = create_desktop_python_env(
        deep_learning=config.desktop.deep_learning,
        operating_system=config.operating_system,
    )
    await python_env.ensure(on_output=log.info)

    csv_files = sorted(data_dir.glob("*.csv"))
    log.info("Analysing %d file(s) via OpenAI-compatible server (%s)", len(csv_files), config.model)

    for path in csv_files:
        await analyse(path, config, output_dir)

    log.info("Done. Reports in %s/", output_dir)


if __name__ == "__main__":
    asyncio.run(main())
