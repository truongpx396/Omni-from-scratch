# Bundled smoke samples

These tiny samples let every smoke run work offline, in under 10 minutes on a laptop.

- Budget: all files under `data/samples/` together must stay **≤ 20 MB total**.
  `tools/check_chapters.py` enforces this.
- Every sample comes from a dataset with a card in `data/cards/`, which states its license.
- Larger data is downloaded on demand with `omni data <recipe>` or `omni fetch <artifact>`.
