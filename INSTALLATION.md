# Installation and GUI startup

This guide takes you from installing the tools to opening the **TenSyGrid Stability Monitor**, the browser-based GUI included in this repository.

**🟦 Windows (CMD or PowerShell) · 🟩 Linux (Ubuntu or Debian) · 🟪 macOS**

At each step, follow the block marked for your operating system. Unmarked instructions apply to everyone.

## 1. Install Git and Python

You can run the commands in this step from any folder. The guide uses **Python 3.12**. If Git and a suitable Python version are already installed, you can go straight to step 2.

### 🟦 Windows

For a new installation on Windows, choose **Python 3.12 (64-bit)**. These are the versions to consider for the Stability Monitor.

| Python version | Windows (64-bit) |
| --- | --- |
| **3.12** | Recommended for a new installation. The GUI and nine-bus RMS study were tested with 3.12.16. |
| **3.13** | The GUI and nine-bus RMS study were tested with 3.13.18. |
| **3.14** | The GUI and nine-bus RMS study were tested with 3.14.0. Use the current `requirements.txt` to install the Windows-compatible `highspy` version. |
| **3.11 and earlier** | The current version of PuLP required by the project needs Python 3.12 or later. |
| **Other versions** | Untested. |

1. Download and install [Git for Windows](https://git-scm.com/install/windows) if needed. Keep the option that makes Git available from the command line.
2. Install Python 3.12 (64-bit) using the [official Python downloads](https://www.python.org/downloads/). If the installer offers **Add Python to PATH**, enable it.
3. Open **Command Prompt (CMD)** or **PowerShell** from the Start menu and run these two commands, pressing **Enter** after each one.

```text
git --version
py -3.12 --version
```

If you are using Python 3.13 or 3.14, replace `-3.12` with `-3.13` or `-3.14` in the version check above and in the environment creation command in step 3.

The Windows command blocks work in both CMD and PowerShell. Use whichever you prefer. Copy only the commands inside each block.

### 🟩 Linux (Ubuntu or Debian)

Install Git, Python and the virtual environment tools, then check the Python version.

```bash
sudo apt update
sudo apt install git python3 python3-venv python3-pip
git --version
python3 --version
```

Ubuntu 24.04 LTS provides Python 3.12 with the commands above. On other releases, check the version printed by `python3 --version` before continuing. For example, Debian 12 provides Python 3.11, so you need to install Python 3.12 and its `venv` support alongside the system Python before step 3. [Ubuntu Python versions](https://ubuntu.com/developers/docs/reference/availability/python/) · [Debian 12 Python package](https://packages.debian.org/bookworm/python3)

If your distribution already supplies Python 3.13, you can use `python3.13` in step 3. The GUI and nine-bus RMS study were tested on Ubuntu 22.04 under WSL with Python 3.12.16 using the uv option below.

If your distribution only supplies an older Python, you can use **uv** to create the project environment with Python 3.12. Install uv using its [Linux instructions](https://docs.astral.sh/uv/getting-started/installation/). Then follow step 2 and use the uv option in step 3.

### 🟪 macOS

Install Git using the [official Git installation instructions](https://git-scm.com/install/mac) and Python 3.12 from the [official Python downloads](https://www.python.org/downloads/macos/). Open **Terminal** and check:

```bash
git --version
python3.12 --version
```

## 2. Clone the repository

**Start in the folder where you want the project folder to be created**, such as `Documents`. On Windows, open that folder in File Explorer and click the address bar at the top. Type `cmd` for Command Prompt or `powershell` for PowerShell, then press **Enter**. The terminal opens in the folder you were viewing.

Run these two commands in the same terminal. The first creates the `VeraGrid_TenSyGrid` folder and the second enters it.

```text
git clone https://github.com/CITCEA-UPC/VeraGrid_TenSyGrid.git
cd VeraGrid_TenSyGrid
```

If GitHub asks you to sign in, use an account with access to the repository. If you already have the `VeraGrid_TenSyGrid` folder, open your terminal directly in it and skip the clone commands.

**Stay inside `VeraGrid_TenSyGrid` for the rest of the guide.** This is the project folder, also called the repository root. Check where you are using the commands for your terminal.

| Terminal | Show your current folder | List what's inside |
| --- | --- | --- |
| 🟦 Windows (CMD) | `cd` | `dir` |
| 🟦 Windows (PowerShell) | `Get-Location` | `Get-ChildItem` |
| 🟩 Linux or 🟪 macOS | `pwd` | `ls` |

The path should end in `VeraGrid_TenSyGrid`, and the list should include `README.md`, `requirements.txt`, and `src`. If you're in a different folder on Windows, open `VeraGrid_TenSyGrid` in File Explorer and open CMD or PowerShell from its address bar as described above.

## 3. Create the virtual environment

**In `VeraGrid_TenSyGrid`**, create a virtual environment to hold the project's Python packages. Use one environment per checkout and name it **`.venv` or `venv`**. If `.venv` already exists, use it and go to step 4. If your environment is called `venv`, go to step 4 and replace `.venv` with `venv` in the commands that follow. Stay in `VeraGrid_TenSyGrid` while running them.

### 🟦 Windows (CMD or PowerShell)

```text
py -3.12 -m venv .venv
```

### 🟩 Linux and 🟪 macOS

```bash
python3.12 -m venv .venv
```

If you installed uv because Linux provides an older Python, run this command instead from `VeraGrid_TenSyGrid`.

```bash
uv venv --seed --python 3.12 .venv
```

The remaining commands use the virtual environment's Python directly, so you can run them without activating it. In the Windows commands, `.\` means “start from the current folder.” Keep `VeraGrid_TenSyGrid` open in your terminal when you run them.

## 4. Install the dependencies

**Stay in `VeraGrid_TenSyGrid`, the folder that contains `README.md`.** The Stability Monitor requires **both** of these files. Each command below installs both into the same virtual environment.

- [`requirements.txt`](requirements.txt) in the repository root provides the engine and analysis dependencies.
- [`src/TensyGridEngine/gui/requirements.txt`](src/TensyGridEngine/gui/requirements.txt) provides the web GUI dependencies.

### 🟦 Windows (CMD or PowerShell)

```text
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -r src/TensyGridEngine/gui/requirements.txt matplotlib
```

### 🟩 Linux and 🟪 macOS

```bash
./.venv/bin/python -m pip install -r requirements.txt -r src/TensyGridEngine/gui/requirements.txt matplotlib
```

The command also installs Matplotlib, which the stability analysis scripts import. The first installation can take several minutes and needs an internet connection. Wait for it to finish successfully before starting the GUI.

If pip reports **No matching distribution found**, check the named package, your Python version and whether your package index provides the version requested in `requirements.txt`.

## 5. Start the GUI and open it in a browser

**Stay in `VeraGrid_TenSyGrid`.** Run the command for your operating system from that folder.

### 🟦 Windows (CMD or PowerShell)

```text
.\.venv\Scripts\python.exe -m uvicorn TensyGridEngine.gui.dashboard:app --app-dir src --host 127.0.0.1 --port 8550
```

### 🟩 Linux and 🟪 macOS

```bash
./.venv/bin/python -m uvicorn TensyGridEngine.gui.dashboard:app --app-dir src --host 127.0.0.1 --port 8550
```

When the terminal reports that the server has started, open **[http://localhost:8550](http://localhost:8550)** in your browser. The equivalent address is [http://127.0.0.1:8550](http://127.0.0.1:8550).

Keep the terminal open while using the GUI. Press **Ctrl+C** in the terminal to stop the server when you are finished.

### Check that your first study runs

1. In the **Run Analysis** tab, choose `IEEE 9 Bus EMT Multilinear.veragrid` from the first dropdown.
2. Choose **RMS small-signal** from the second dropdown and click **Run Analysis**.
3. Wait for **Completed** to appear. The first run may take longer because the solver compiles parts of the model. The new result appears under **Precomputed Results**.

## 6. If the port is already in use

If you see **address already in use** or **WinError 10048**, stay in `VeraGrid_TenSyGrid` and repeat the command from step 5 with `--port 8551`. Open **[http://localhost:8551](http://localhost:8551)** in your browser.

## 7. Start it again later

- **🟦 Windows**. Open the `VeraGrid_TenSyGrid` folder in File Explorer, type `cmd` or `powershell` in the address bar, and press **Enter**.
- **🟩 Linux and 🟪 macOS**. Return to the `VeraGrid_TenSyGrid` folder in your terminal.

Use the folder check in step 2 if you need it, then repeat the startup command from step 5.

## 8. Fix common startup and study errors

| What you see | What to check |
| --- | --- |
| The terminal cannot find the Python executable in `.venv` or `venv`. | Check that you are in `VeraGrid_TenSyGrid` using step 2, then check the environment folder name in step 3. |
| `No module named uvicorn` or `No module named matplotlib`. | Run the dependency installation command in step 4 with the same environment you use in step 5. |
| 🟦 Windows with Python 3.14 reports `DLL load failed` while importing `highspy`. | In `VeraGrid_TenSyGrid`, update your checkout with `git pull`, then rerun the dependency installation command in step 4. |

For the broader VeraGrid package and development setup, see [BUILD.md](BUILD.md).
