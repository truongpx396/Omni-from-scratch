+++
id = "captions-open"
modality = ["image"]
source_url = "https://huggingface.co/datasets/ranjaykrishna/visual_genome"
license = "CC-BY-4.0"
noncommercial = false
gated = false
alternative = ""
size = { items = 108_077, bytes = 0 }
languages = ["en"]
smoke_sample = ""
processing = []
+++

# Open captions and questions (Visual Genome)

Visual Genome (Krishna and others, 2017) has 108,077 images with region descriptions (short
captions) and about 1.7 million question-answer pairs. The curriculum uses the region descriptions
to align an image encoder with a language model, and the questions for visual question answering
(Chapter 13's full run).

- **License:** Creative Commons Attribution 4.0 for the annotations. The images come from Flickr
  (through YFCC100M and MS-COCO) under their original Creative Commons licenses; check them before
  you redistribute images.
- **Bundled sample:** none. The smoke runs use `shapes-synthetic`.
