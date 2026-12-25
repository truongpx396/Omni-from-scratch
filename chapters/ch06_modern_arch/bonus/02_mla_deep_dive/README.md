# Bonus 02: latent attention without rebuilding keys (optional)

The chapter's latent attention rebuilds keys and values from the cached latents on every step.
DeepSeek avoids that with a little algebra: the query can absorb the key up-projection.

For one head, the score is q · k = q · (W_k c) = (W_kᵀ q) · c. So multiply the query by W_kᵀ once,
and compare it directly with the cached latent c. No keys are ever built. Values work the same way
on the output side: (attention weights · c) is multiplied by W_v and the output layer together.

One catch: rotary positions rotate the keys, so the absorption breaks. DeepSeek therefore splits each
head into two parts. A large part has no rotation and uses the absorbed latent. A small extra part
carries the rotary signal and is cached separately. Try implementing the absorbed version without
rotary positions first, and check it against the chapter's `MultiHeadLatentAttention(rope=False)`.
