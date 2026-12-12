"""Tokenizer wrappers. Real models use the Hugging Face tokenizer; tests use a byte tokenizer."""

from __future__ import annotations


class Tokenizer:
    eos_token_ids: list[int]

    def encode(self, text: str) -> list[int]:
        raise NotImplementedError

    def decode(self, ids: list[int]) -> str:
        raise NotImplementedError

    def apply_chat_template(self, messages: list[dict]) -> list[int]:
        raise NotImplementedError


class HFTokenizer(Tokenizer):
    def __init__(self, path: str) -> None:
        from transformers import AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(path)
        eos = self.tok.eos_token_id
        self.eos_token_ids = [eos] if eos is not None else []

    def encode(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=True)

    def decode(self, ids: list[int]) -> str:
        return self.tok.decode(ids, skip_special_tokens=True)

    def apply_chat_template(self, messages: list[dict]) -> list[int]:
        text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return self.tok.encode(text, add_special_tokens=False)


class ByteTokenizer(Tokenizer):
    """UTF-8 bytes as tokens 0..255, plus BOS=256 and EOS=257. Used with tiny random models."""

    BOS, EOS = 256, 257
    vocab_size = 258

    def __init__(self) -> None:
        self.eos_token_ids = [self.EOS]

    def encode(self, text: str) -> list[int]:
        return [self.BOS] + list(text.encode("utf-8"))

    def decode(self, ids: list[int]) -> str:
        return bytes(i for i in ids if i < 256).decode("utf-8", errors="replace")

    def apply_chat_template(self, messages: list[dict]) -> list[int]:
        text = "".join(f"<{m['role']}>{m['content']}\n" for m in messages) + "<assistant>"
        return self.encode(text)


def incremental_text(tok: Tokenizer, ids: list[int], prev_text: str) -> tuple[str, str]:
    """Decode the full output and return (full_text, new_suffix), holding back an
    incomplete UTF-8 character (shown as U+FFFD) until the next token arrives."""
    text = tok.decode(ids)
    if text.endswith("�"):
        return prev_text, ""
    if text.startswith(prev_text):
        return text, text[len(prev_text):]
    return text, ""
