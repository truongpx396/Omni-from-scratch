# Setup on Windows

1. Install git from [git-scm.com](https://git-scm.com/download/win). Keep the default options.
2. Install uv. Open PowerShell and run:

   ```powershell
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```

   Close PowerShell and open it again, so the `uv` command is found.
3. Get the project and install it:

   ```powershell
   git clone https://github.com/truongpx396/Omni-from-scratch.git
   cd Omni-from-scratch
   uv sync --group dev
   ```

4. Check that it works:

   ```powershell
   uv run pytest chapters/ch03_attention
   uv run omni doctor
   ```

**Good to know:** `torch.compile` is turned off on Windows, so some runs are a little slower. If
text looks garbled in the terminal, run `$env:PYTHONUTF8=1` first. Windows Subsystem for Linux
(WSL) also works; then follow the Linux guide.
