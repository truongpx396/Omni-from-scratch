# Setup on macOS

1. Install the command-line developer tools, which include git:

   ```bash
   xcode-select --install
   ```

2. Install uv, the tool that manages Python and packages:

   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

   Or, with Homebrew: `brew install uv`. Open a new terminal afterwards.
3. Get the project and install it:

   ```bash
   git clone https://github.com/truongpx396/Omni-from-scratch.git
   cd Omni-from-scratch
   uv sync --group dev
   ```

4. Check that it works:

   ```bash
   uv run pytest chapters/ch03_attention
   uv run omni doctor
   ```

**Apple Silicon (M1 and newer):** PyTorch can use the built-in GPU through Metal Performance
Shaders (MPS). The doctor reports it as "Accelerator: MPS". Smoke runs use the CPU by default,
which is reliable and fast enough. See `docs/troubleshooting.md` for differences you may notice.
