# Diagram style

Every diagram uses the same colors, so a color always means the same thing. Diagrams are written
in Mermaid, a text format that GitHub and the docs site draw for you.

## The palette

| Color | Meaning | Class name | Fill | Border |
|---|---|---|---|---|
| green | raw data | `raw` | `#d9f2d9` | `#2e7d32` |
| teal | stored or tokenized data | `stored` | `#d4f1f1` | `#00838f` |
| blue | a processing step | `step` | `#dbe9ff` | `#1565c0` |
| yellow | the model or a training step | `model` | `#fff3bf` | `#f9a825` |
| orange | reinforcement learning or rewards | `reward` | `#ffe0c2` | `#ef6c00` |
| red | a loss | `loss` | `#ffd6d6` | `#c62828` |
| grey | a checkpoint | `ckpt` | `#e6e6e6` | `#616161` |
| purple | output or evaluation | `out` | `#ecdcff` | `#6a1b9a` |

## Copy this snippet

Paste these lines at the end of any flowchart. Then give each box a class.

```text
classDef raw fill:#d9f2d9,stroke:#2e7d32
classDef stored fill:#d4f1f1,stroke:#00838f
classDef step fill:#dbe9ff,stroke:#1565c0
classDef model fill:#fff3bf,stroke:#f9a825
classDef reward fill:#ffe0c2,stroke:#ef6c00
classDef loss fill:#ffd6d6,stroke:#c62828
classDef ckpt fill:#e6e6e6,stroke:#616161
classDef out fill:#ecdcff,stroke:#6a1b9a
```

## Example: pretraining a language model

```mermaid
flowchart LR
    A[Web text] --> B[Tokenizer]
    B --> C[Token shards]
    C --> D[Transformer]
    D --> E[Next-token loss]
    E --> D
    D --> F[Checkpoint]
    F --> G[Sample text]
    classDef raw fill:#d9f2d9,stroke:#2e7d32
    classDef stored fill:#d4f1f1,stroke:#00838f
    classDef step fill:#dbe9ff,stroke:#1565c0
    classDef model fill:#fff3bf,stroke:#f9a825
    classDef loss fill:#ffd6d6,stroke:#c62828
    classDef ckpt fill:#e6e6e6,stroke:#616161
    classDef out fill:#ecdcff,stroke:#6a1b9a
    class A raw
    class B step
    class C stored
    class D model
    class E loss
    class F ckpt
    class G out
```

## Rules of thumb

- Keep a diagram to about eight boxes. Split bigger ideas into two diagrams.
- Use short labels: two or three words.
- Flow left to right for pipelines, and top to bottom for model layers.
