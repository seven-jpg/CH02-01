"""Score query–document pairs with a locally stored cross-encoder."""

import math
from pathlib import Path


class LocalReranker:
    """Return one raw relevance logit per document, in input order."""

    def __init__(
        self,
        model_path: Path,
        device: str = "auto",
        batch_size: int = 8,
        max_length: int = 384,
    ) -> None:
        path = Path(model_path).expanduser().resolve()
        if not path.is_dir():
            raise FileNotFoundError(f"Cross-encoder model directory not found: {path}")
        if batch_size < 1 or max_length < 4:
            raise ValueError("batch_size must be positive and max_length must be at least 4")

        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self._device = torch.device(device)
        self._torch = torch
        self.batch_size = batch_size
        self.max_length = max_length
        self._tokenizer = AutoTokenizer.from_pretrained(
            path, local_files_only=True, trust_remote_code=False
        )
        if max_length > self._tokenizer.model_max_length:
            raise ValueError(f"max_length exceeds the tokenizer limit of {self._tokenizer.model_max_length}")
        model = AutoModelForSequenceClassification.from_pretrained(
            path, local_files_only=True, trust_remote_code=False, use_safetensors=True
        )
        if model.config.num_labels != 1:
            raise ValueError("The cross-encoder must return one relevance logit per pair")
        self._model = model.to(self._device).eval()

    def score(self, query: str, documents: list[str]) -> list[float]:
        if self._model is None:
            raise RuntimeError("The cross-encoder has been closed")
        scores: list[float] = []
        with self._torch.inference_mode():
            for start in range(0, len(documents), self.batch_size):
                batch = documents[start : start + self.batch_size]
                encoded = self._tokenizer(
                    [query] * len(batch),
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                ).to(self._device)
                logits = self._model(**encoded).logits
                if tuple(logits.shape) != (len(batch), 1):
                    raise ValueError(f"Unexpected cross-encoder output shape: {tuple(logits.shape)}")
                values = logits[:, 0].float().cpu().tolist()
                if not all(math.isfinite(value) for value in values):
                    raise ValueError("The cross-encoder returned a non-finite relevance score")
                scores.extend(values)
        return scores

    def close(self) -> None:
        self._model = None
        self._tokenizer = None
        if self._device.type == "cuda":
            self._torch.cuda.empty_cache()
