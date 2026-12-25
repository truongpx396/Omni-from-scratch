+++
id = "humaneval-mini"
modality = ["text"]
source_url = "https://github.com/truongpx396/Omni-from-scratch/blob/main/chapters/ch22_eval"
license = "CC0-1.0"
noncommercial = false
gated = false
alternative = ""
size = { items = 8, bytes = 0 }
languages = ["en"]
smoke_sample = ""
processing = ["written for this course in the format of OpenAI's HumanEval: a signature, a docstring and hidden tests", "stored in omni/eval/tasks/humaneval_mini.py"]
+++

# humaneval-mini

Eight small Python functions to write (add two numbers, count vowels, reverse a string, …), each
with two hidden tests. Chapter 22 runs the model's completion in a separate, isolated process with a
time limit and reports pass@1.

- **License:** CC0 1.0: written for this repository. The format follows HumanEval (MIT), whose
  problems are not copied.
- **Safety:** running generated code is risky; the runner is not a security boundary. Use a
  container for untrusted models.
