# Setup in a free cloud notebook

No computer of your own, or you want a free GPU for a few hours? Cloud notebooks such as Google
Colab and Kaggle run every smoke run, and many full runs on their free GPUs.

1. Open a new notebook and choose a GPU runtime if one is offered.
2. Run this in the first cell:

   ```bash
   !pip install -q uv
   !git clone -q https://github.com/truongpx396/Omni-from-scratch.git
   %cd Omni-from-scratch
   !uv sync -q --group dev
   ```

3. Run commands with `!uv run`, for example:

   ```bash
   !uv run omni doctor
   !uv run python chapters/ch05_pretraining/summary.py --config chapters/ch05_pretraining/configs/smoke.toml
   ```

4. To read a chapter as a notebook, open `chapters/<chapter>/main.ipynb` from the file browser.

**Good to know:** free sessions stop after a few hours and delete their files. Save checkpoints you
want to keep to your own storage before the session ends.
