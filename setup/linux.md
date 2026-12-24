# Setup on Linux

1. Install git, if you do not have it: `sudo apt install git` (Debian and Ubuntu).
2. Install uv, the tool that manages Python and packages:

   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

   Open a new terminal afterwards, so the `uv` command is found.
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

**With an NVIDIA graphics card:** install a recent driver first. The PyTorch package that uv
installs includes everything else it needs. `omni doctor` should then report your GPU.
