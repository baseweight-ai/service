"""Embed documents and queries with a sentence-transformers model at a pinned revision.

"""

from collections.abc import Iterator, Sequence

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

BATCH_TOKENS = 2_048
COUNT_TEXTS = 1_024
DOCUMENT_PROMPTS = ("document", "passage", "corpus")


def batches(lengths: Sequence[int], budget: int) -> list[list[int]]:
    """Indices longest first, grouped so each group padded to its first fits in `budget` tokens."""
    order = sorted(range(len(lengths)), key=lambda i: -lengths[i])
    groups, start = [], 0
    while start < len(order):
        size = max(1, budget // lengths[order[start]])
        groups.append(order[start : start + size])
        start += size
    return groups


class Embedder:
    """`model` at `revision` with its weights at `precision`, embedding with the prompts its files
    name."""

    precision = "float32"

    def __init__(self, model: str, revision: str):
        self.model, self.revision = model, revision
        self._st = SentenceTransformer(
            model,
            revision=revision,
            device="cpu",
            model_kwargs={"dtype": getattr(torch, self.precision)},
        )
        prompts = self._st.prompts
        default = prompts.get(self._st.default_prompt_name, "")
        self._prompt = next(
            (prompts[name] for name in DOCUMENT_PROMPTS if name in prompts), default
        )

    def lengths(self, texts: Sequence[str]) -> list[int]:
        """Tokens each text takes as a document, prompt and special tokens included, counted
        COUNT_TEXTS texts at a time."""
        counts = []
        for start in range(0, len(texts), COUNT_TEXTS):
            part = [self._prompt + text for text in texts[start : start + COUNT_TEXTS]]
            counts += map(len, self._st.tokenizer(part)["input_ids"])
        return counts

    def documents(self, texts: Sequence[str]) -> Iterator[tuple[list[int], np.ndarray]]:
        """Unit vectors for `texts` as documents, a batch at a time, with the indices it holds."""
        lengths = self.lengths(texts)
        if (longest := max(lengths, default=0)) > self._st.max_seq_length:
            raise ValueError(
                f"a text of {longest:,} tokens is longer than the {self._st.max_seq_length:,}"
                f" {self.model} reads"
            )
        for batch in batches(lengths, BATCH_TOKENS):
            with torch.inference_mode():
                vectors = self._st.encode_document(
                    [texts[i] for i in batch],
                    prompt=self._prompt,
                    batch_size=len(batch),
                    show_progress_bar=False,
                )
            yield batch, vectors

    def query(self, text: str) -> np.ndarray:
        """The unit vector for `text` as a query."""
        with torch.inference_mode():
            return self._st.encode_query(text, show_progress_bar=False)
