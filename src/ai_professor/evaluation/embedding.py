"""SPECTER2 embedding encoder for HindSight semantic similarity."""

from __future__ import annotations

import hashlib
import logging
import threading
from collections import OrderedDict
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from ai_professor.config import Settings

logger = logging.getLogger(__name__)

_ENCODER_LOCK = threading.Lock()
_ENCODER_INSTANCE: Specter2Encoder | None = None

DEFAULT_SPECTER2_MODEL = "allenai/specter2_base"
DEFAULT_SPECTER2_ADAPTER = "allenai/specter2_proximity"


class EmbeddingCache:
    def __init__(self, max_size: int) -> None:
        self._max_size = max_size
        self._entries: OrderedDict[str, np.ndarray] = OrderedDict()

    def get(self, key: str) -> np.ndarray | None:
        value = self._entries.get(key)
        if value is None:
            return None
        self._entries.move_to_end(key)
        return value

    def set(self, key: str, value: np.ndarray) -> None:
        self._entries[key] = value
        self._entries.move_to_end(key)
        while len(self._entries) > self._max_size:
            self._entries.popitem(last=False)

    @staticmethod
    def cache_key(text: str, *, paper_id: str | None = None) -> str:
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
        prefix = paper_id or "text"
        return f"{prefix}:{digest}"


def l2_normalize(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm == 0.0:
        return vector
    return vector / norm


class Specter2Encoder:
    def __init__(
        self,
        *,
        model_name: str = DEFAULT_SPECTER2_MODEL,
        adapter_name: str = DEFAULT_SPECTER2_ADAPTER,
        device: str = "cpu",
        cache_size: int = 4096,
        batch_size: int = 32,
    ) -> None:
        self._model_name = model_name
        self._adapter_name = adapter_name
        self._device = device
        self._batch_size = batch_size
        self._cache = EmbeddingCache(cache_size)
        self._model = None
        self._tokenizer = None
        self._torch = None
        self._load_lock = threading.Lock()

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        with self._load_lock:
            if self._model is not None:
                return
            try:
                import torch
                from adapters import AutoAdapterModel
                from transformers import AutoTokenizer
            except ImportError as exc:
                raise ImportError(
                    "SPECTER2 backend requires optional embedding dependencies. "
                    "Install with: pip install 'ai-professor[embedding]'"
                ) from exc

            logger.info("Loading SPECTER2 model %s on %s", self._model_name, self._device)
            self._tokenizer = AutoTokenizer.from_pretrained(self._model_name)
            self._model = AutoAdapterModel.from_pretrained(self._model_name)
            self._model.load_adapter(self._adapter_name, source="hf", set_active=True)
            self._model.eval()
            self._model.to(self._device)
            self._torch = torch

    def encode_texts(self, texts: list[str]) -> list[np.ndarray]:
        if not texts:
            return []

        self._ensure_loaded()
        assert self._model is not None and self._tokenizer is not None

        results: list[np.ndarray | None] = [None] * len(texts)
        pending_indices: list[int] = []
        pending_texts: list[str] = []

        for index, text in enumerate(texts):
            key = EmbeddingCache.cache_key(text)
            cached = self._cache.get(key)
            if cached is not None:
                results[index] = cached
            else:
                pending_indices.append(index)
                pending_texts.append(text)

        for batch_start in range(0, len(pending_texts), self._batch_size):
            batch_indices = pending_indices[batch_start : batch_start + self._batch_size]
            batch_texts = pending_texts[batch_start : batch_start + self._batch_size]
            vectors = self._encode_batch(batch_texts)
            for index, text, vector in zip(batch_indices, batch_texts, vectors, strict=True):
                normalized = l2_normalize(vector)
                self._cache.set(EmbeddingCache.cache_key(text), normalized)
                results[index] = normalized

        if any(vector is None for vector in results):
            raise RuntimeError("Failed to encode all requested texts")
        return results

    def _encode_batch(self, texts: list[str]) -> list[np.ndarray]:
        assert self._tokenizer is not None and self._model is not None and self._torch is not None
        torch = self._torch
        inputs = self._tokenizer(
            texts,
            padding=True,
            truncation=True,
            return_tensors="pt",
            max_length=512,
        )
        inputs = {key: value.to(self._device) for key, value in inputs.items()}
        with torch.no_grad():
            outputs = self._model(**inputs)
            cls_embeddings = outputs.last_hidden_state[:, 0, :].detach().cpu().numpy()
        return [cls_embeddings[index] for index in range(len(texts))]

    @staticmethod
    def cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
        return float(np.dot(left, right))


def get_specter2_encoder(settings: Settings) -> Specter2Encoder:
    global _ENCODER_INSTANCE
    if _ENCODER_INSTANCE is None:
        with _ENCODER_LOCK:
            if _ENCODER_INSTANCE is None:
                _ENCODER_INSTANCE = Specter2Encoder(
                    model_name=settings.hindsight_embedding_model,
                    adapter_name=settings.hindsight_embedding_adapter,
                    device=settings.hindsight_embedding_device,
                    cache_size=settings.hindsight_embedding_cache_size,
                    batch_size=settings.hindsight_embedding_batch_size,
                )
    return _ENCODER_INSTANCE


def reset_specter2_encoder_for_tests() -> None:
    global _ENCODER_INSTANCE
    _ENCODER_INSTANCE = None
