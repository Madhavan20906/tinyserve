"""A fixed, varied prompt set for parity checks (no network access needed to build it)."""

SUBJECTS = [
    "the water cycle", "binary search", "photosynthesis", "the French Revolution", "black holes",
    "compound interest", "the TCP handshake", "how vaccines work", "plate tectonics", "recursion",
    "the Pythagorean theorem", "supply and demand", "the human heart", "garbage collection in Java",
    "the Silk Road", "neural networks", "how a refrigerator works", "the Raft consensus algorithm",
    "the moon's phases", "public key cryptography", "Shakespeare's Hamlet", "climate change",
    "the immune system", "hash tables",
]
TEMPLATES = [
    "Explain {} to a ten-year-old.",
    "Write three bullet points about {}.",
    "What is the most common misconception about {}?",
    "Give a one-paragraph summary of {}.",
    "Write a short poem about {}.",
]


def parity_prompts(n: int = 120) -> list[str]:
    out = [t.format(s) for s in SUBJECTS for t in TEMPLATES]
    extra = ["def fibonacci(n):", "The capital of India is", "1, 1, 2, 3, 5, 8,", "Translate to French: good morning",
             "Once upon a time,", "SELECT name FROM users WHERE"]
    out = extra + out
    return out[:n]
