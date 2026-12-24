# Setup guides

Pick the guide for your system. Each takes about ten minutes.

| You have | Guide |
|---|---|
| Linux | [linux.md](linux.md) |
| A Mac | [macos.md](macos.md) |
| Windows | [windows.md](windows.md) |
| No computer, or you want a free GPU | [cloud-notebooks.md](cloud-notebooks.md) |

Every guide ends the same way:

```bash
uv sync --group dev                     # install Python 3.12, PyTorch and the test tools
uv run pytest chapters/ch03_attention   # the pilot chapter's tests should pass
uv run omni doctor                      # check your machine and get a track
```

Then open [Chapter 00](../chapters/ch00_setup/README.md).
