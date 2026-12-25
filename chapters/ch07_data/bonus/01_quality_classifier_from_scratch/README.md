# Bonus 01: a quality classifier from scratch (optional)

Rules catch junk, but they cannot tell a great explanation from a dull one. FineWeb-Edu was built
with a classifier instead. A large model scored about 450,000 pages for educational value, from 0
to 5. Then a small, fast model learned to copy those scores, and it scored every page.

Try a tiny version with what you already have:

1. Label 200 documents from the sample by hand: 1 if you would learn from it, 0 if not.
2. Turn each document into features: the average of its word vectors, or simple counts such as
   word length and the share of numbers.
3. Train a logistic regression (one linear layer and a sigmoid) with the training loop from
   Chapter 01.
4. Keep the documents that score above a threshold, and read 20 of the removed ones.

Check yourself: hold out 50 labeled documents, and measure accuracy on them, not on the training
set. Labels from one person are noisy, so 75% agreement is already useful.
