# Sandbox limits

On Linux and macOS, the agent's commands and notebook cells run in a sandbox. It limits which files they can change, which sites they can reach, and whether they can read your credentials. Otherwise, the agent works normally, which includes changing and deleting files in your workspace.

!!! warning "On Windows, there is no sandbox"
    None of these limits apply. See [Windows](../get-started/installation.md#windows).

## At a glance

| Sandboxed code | |
|---|---|
| Can change | Your workspace, except `.opendatasci/`. Temporary files, and a cache folder |
| Can read | What your account can, except the [usual places for credentials](#files) |
| Can reach | The [sites you allow](#network) |
| Can use | Your [GPU](#gpu-access), unless you turn it off |

## What the sandbox does not protect

- **Your workspace.** The agent can change or delete your files. Keep a copy, or use version control, for anything you can't afford to lose.
- **Against a command you would have refused.** The agent is told to ask before it runs something that could disrupt your machine or your work. But the model decides when to ask, and nothing checks its decision. [Workers](../api/tasks.md) can't ask at all.
- **Against instructions hidden in what the agent reads.** A web page or a data file can contain text that steers the model. Take care with content you don't trust.
- **Your other files from being read.** This includes secrets kept in ordinary places, such as a `.env` file in your workspace.

## Network

Code reaches only the sites you allow: by default GitHub, Hugging Face, arXiv and Yahoo Finance.

- **When it needs another site,** the agent asks you first. If you agree, code can reach that site for as long as your program runs.
- **To allow a site for good,** add it to [`sandbox_allowed_domains`](settings.md#desktop).
- **Any other request fails,** and the agent sees which site was blocked.

Code can also send data to a site you allow, so allow only what the task needs.

Some tools work outside the sandbox, and don't ask before they reach a site: `web_search`, `fetch_url` and [MCP servers](mcp-servers.md). Packages are installed outside it too, [with their own rules](python-environment.md#other-packages).

## Files

Code can change files only in:

- the workspace, except `.opendatasci/`
- the system's temporary folder, except OpenDataSci's own data there
- `~/.opendatasci/cache`, which keeps downloaded models and other caches between sessions

It can't read:

- the hidden files and folders at the top of your home folder, such as `~/.ssh`, `~/.aws`, `~/.config` and `~/.netrc`
- on macOS, the Keychain and browser cookies
- the temporary data of other sessions, and messages between agents

This rule goes by location, so it doesn't catch every secret. If your Python is installed in one of these hidden folders, the part it needs stays readable.

Git works in the workspace, with your name and email but not your credentials.

## Credentials

The sandbox doesn't get the credentials you give OpenDataSci. When the agent needs to act for you, a tool outside the sandbox does it, and doesn't show the agent the secret:

- `query_database` for your [databases](databases.md)
- `fetch_url` for [private web APIs](tools.md#give-access-to-a-private-api)

## Apps and servers

When the agent starts an app for you, such as a Streamlit dashboard, it gives you its address: `http://127.0.0.1:<port>`. It works while the app runs, from this machine only.

## GPU access

Sandboxed code can use your GPU or NPU. This gives it direct access to the graphics driver, which is part of the system's kernel, so a flaw in the driver could let code escape the sandbox.

To turn it off, set `OPENDATASCI_GPU_ACCESS=false`, or `gpu_access` in the [desktop settings](settings.md#desktop).

- **On Linux,** code gets the compute devices only: `/dev/nvidia*` (not `nvidia-modeset`), `/dev/dri/renderD*`, `/dev/accel/*`, and `/dev/dxg` on WSL2.
- **On macOS,** it gets Metal and the Neural Engine.
