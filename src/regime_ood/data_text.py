"""Built-in text sample for V1 extraction smoke runs (no dataset download).

Varied content/length so per-head metrics aggregate over diverse contexts.
For real V1, swap in a WikiText/Pile subset via datasets (the `models` extra).
"""
SAMPLE_TEXTS = [
    "The cat sat on the mat while the late afternoon sun set slowly behind the hills.",
    "Associative memory retrieves a complete stored pattern from a small partial cue.",
    "Under distribution shift, a model trained on one domain is evaluated on another it never saw.",
    "A metastable state averages over a small cluster of mutually similar items.",
    "Attention assigns weights to tokens according to query and key similarity.",
    "The gradient nearly vanishes when the softmax distribution collapses onto a single token.",
    "In ecology, biodiversity within a community can be summarized by a dominance index.",
    "The committee reviewed the quarterly report and requested several revisions before approval.",
    "Photosynthesis converts sunlight, water, and carbon dioxide into glucose inside chloroplasts.",
    "She tuned the guitar, adjusted the amplifier, and began to play a slow blues progression.",
    "Transformers stack many layers, each refining token representations through self-attention.",
    "Robust generalization means performance holds up even when the test inputs look unfamiliar.",
]
