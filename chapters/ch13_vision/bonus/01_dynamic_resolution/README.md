# Bonus 01: images of any size and shape (optional)

The chapter squeezes every image into one square. Real images are wide, tall, large or tiny, and
squeezing blurs small text and details. Modern models use one of two answers:

1. **Tiling** (LLaVA-NeXT, InternVL, SmolVLM): cut the image into encoder-sized tiles chosen by
   `tile_grid`, encode each tile, and add a thumbnail of the whole image. Exercise ch13.e3 builds
   the cutting. To finish the job, encode each tile with the same encoder, add a learned "tile
   separator" token between tiles, and put all of them in the prompt.
2. **Native resolution** (Qwen2-VL, SigLIP2's NaFlex variant): give the encoder patches from the
   image at its own size, with 2-D positions for each patch. No tiles, no squeezing; the number of
   tokens follows the image size.

Try tiling on the shapes data: make 128 × 64 scenes with four shapes in a row, and compare
question accuracy with squeezing versus two tiles plus a thumbnail. Watch the token count: each
tile adds 16 tokens here, and many more at real sizes.
