# Bonus 02: compare with datatrove (optional)

The chapter's pipeline is short so that you can read all of it. datatrove, the library behind
FineWeb, does the same steps at the scale of billions of documents. Compare the two:

1. Install it: `uv pip install datatrove`.
2. Run its Gopher quality filter and its MinHash deduplication on the 5 MB sample.
3. Compare the removed documents with this chapter's report. Which rules agree, and which differ?

Things datatrove adds, and why:

- **Many workers:** each step reads and writes shards, so hundreds of machines can share a step.
- **Language identification:** it drops pages that are not in the target language.
- **Disk-based deduplication:** signatures are written to files and sorted, instead of a Python
  dictionary held in memory.

The ideas are the same as in the chapter. Only the engineering for scale differs.
