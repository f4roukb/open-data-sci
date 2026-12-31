# Sandbox limits

!!! warning "On Windows"
    There is no sandbox: none of these limits apply. See [Windows](../get-started/installation.md#windows).

The sandbox limits where the agent's code can write, which sites it can reach, and whether it can read common credential locations. It lets the agent work normally otherwise, which includes changing and deleting files in your workspace: see [What the sandbox does not protect](#what-the-sandbox-does-not-protect).

## What the sandbox allows

**Network.** Sandboxed code reaches only the domains you allow: by default GitHub, Hugging Face, arXiv and Yahoo Finance (`desktop.sandbox_allowed_domains` in the [config](settings.md#desktop)). When its code needs another site, the agent has to ask you first, naming the domains; once you agree, every command may reach them for the rest of the session. Allowing a site lets code send data to it too, so allow only what the task needs; to allow a domain for good, add it to `sandbox_allowed_domains`. A request to any other site fails, and the agent sees which host was blocked. Packages don't need the network: the agent installs them with `install_from_pypi`, outside the sandbox. The `web_search` and `fetch_url` tools also run outside it: they aren't limited to these domains and don't ask.

**Configured credentials stay outside.** The credentials you give OpenDataSci aren't passed to the sandbox, and it blocks reading [common credential locations](#files-it-can-reach), but not every file that could hold a secret, such as a `.env` in your workspace. Where the agent needs to act as you, a tool outside the sandbox does it: `query_database` for databases, and `fetch_url` for web APIs, which sends the `Authorization` header you set per host in `fetch_url_credentials` (for example a GitHub token for `api.github.com`) and never shows it to the agent.

**Tools work as usual.** Caches (Hugging Face models, PyTorch, pip, Matplotlib) go to `~/.opendatasci/cache`, kept between sessions, so a model downloads once. Git reads a config holding only your name and email, so the agent can commit in the workspace as you, and never waits for a password. Temporary files go to a private session folder.

**Servers you can open.** When the agent starts an app or server for you (Streamlit, Dash, a web page), it says where to open it: `http://127.0.0.1:<port>`. Only that port is shared with your machine, and only while the server runs.

## What the sandbox does not protect

- **Files in your workspace.** The agent can change or delete them (except in `.opendatasci/`, which its commands can't write to). Keep a copy, or use version control, for anything you can't afford to lose.
- **Against running a command you would have refused.** The agent is told to ask for your approval before a command or notebook cell that could disrupt your machine or work, but the model decides when to ask, and nothing checks its decision. [Workers](../api/tasks.md) can't ask at all.
- **Against instructions hidden in what the agent reads.** A web page or data file can contain text that steers the model, including into changing files without asking. Take care with content you don't trust.
- **Other files on your machine from being read.** Outside the locations [listed below](#files-it-can-reach), code can read what your user account can.

## Files it can reach

Sandboxed code can write only inside the active workspace, its session folder and the cache folder. For reads, the sandbox denies every top-level dotfile/dotdir directly under your home directory (`~/.ssh`, `~/.aws`, `~/.config`, `~/.netrc`, `~/.config/gh`, etc.) by naming convention, plus a few macOS-specific credential stores (Keychain, browser/WebKit cookie jars) — not an exhaustive hand-picked list, so it also catches locations that weren't explicitly enumerated. It's a heuristic, not a guarantee: don't rely on it as the sole protection for anything you can't afford to leak. If your Python toolchain (pyenv/uv/rye) happens to live under one of those directories — or, for `~/.opendatasci`, the sandbox's own cache — only the minimal path down to the interpreter (or the cache) itself is left readable — everything else nearby (e.g. a Linux credential keyring next to a `uv`-managed interpreter) stays denied.

## GPU access

**Sandboxed code can use your GPU, which exposes the host kernel's GPU driver to it.** This is on by default, whatever packages are installed. On Linux the sandbox bind-mounts the machine's compute device nodes (`/dev/nvidia*` except `nvidia-modeset`, `/dev/dri/renderD*`, `/dev/dxg` for WSL2, and `/dev/accel/*` for NPUs). On macOS it allows Metal, that is opening Apple's GPU driver and the service that compiles shaders, and the Neural Engine, that is its driver and service, which may read the sandbox's temporary folder. This is a materially different risk than the sandbox's filesystem/network isolation: it hands sandboxed code direct access to the GPU driver (GPU drivers have a real CVE history), and there's no GPU-equivalent of the CPU/memory resource limits the sandbox otherwise enforces.

Turn it off with `OPENDATASCI_GPU_ACCESS=false`, or `gpu_access: false` under `desktop:` in a config file. On Windows code isn't sandboxed, so this setting has no effect.
