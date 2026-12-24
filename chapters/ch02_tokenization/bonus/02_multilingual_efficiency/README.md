# Bonus 02: multilingual efficiency (optional)

A tokenizer trained only on English gives other languages very few merges. They then need many
more tokens for the same meaning, which makes the model slower and more expensive for them.

Try it:

1. Train a 4,096-token tokenizer on the English sample (see the chapter).
2. Collect a few paragraphs in another language. Wikipedia works well.
3. Train a second tokenizer on a 50/50 mix of English and that language.
4. Compare bytes per token for both languages, with both tokenizers.

You should see the mixed tokenizer lose a little on English and gain a lot on the other language.
The "add your own language" recipe in Chapter 24 builds on this idea.
