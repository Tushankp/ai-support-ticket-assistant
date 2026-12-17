"""Sentence embeddings from a small local model. Optional: without it, search uses keywords only."""
import hashlib
import json
import logging
import os

from . import config

log = logging.getLogger(__name__)
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "    # recommended for bge models
_model = None


def _load():
    global _model
    if _model is None:
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        from sentence_transformers import SentenceTransformer
        for name in ("sentence_transformers", "transformers", "huggingface_hub", "httpx"):
            logging.getLogger(name).setLevel(logging.ERROR)
        try:    # use the downloaded copy, so that normal runs need no network
            _model = SentenceTransformer(config.EMBEDDING_MODEL, device="cpu", local_files_only=True)
        except Exception:
            print(f"Downloading the search model {config.EMBEDDING_MODEL} (first run only)...")
            _model = SentenceTransformer(config.EMBEDDING_MODEL, device="cpu")
    return _model


def encode_docs(texts: list[str]):
    return _load().encode(texts, normalize_embeddings=True, show_progress_bar=False)


def encode_queries(texts: list[str]):
    return encode_docs([QUERY_PREFIX + t for t in texts])


def _doc_text(d: dict) -> str:
    return " ".join(x for x in (d["problem"], d["root_cause"], d["solution"]) if x)


def _fingerprint(docs: list[dict]) -> str:
    return hashlib.sha256(json.dumps([config.EMBEDDING_MODEL, docs], sort_keys=True).encode()).hexdigest()


def doc_vectors(docs: list[dict]):
    """Vectors for the knowledge base, cached next to the index. None if embeddings are unavailable."""
    if config.search_mode() == "bm25":
        return None
    try:
        import numpy as np
        stamp = _fingerprint(docs)
        if config.VECTORS_PATH.exists():
            with np.load(config.VECTORS_PATH) as saved:
                if str(saved["stamp"]) == stamp:
                    _load()     # load now, so that the first ticket is not slow
                    return saved["vectors"]
        vectors = encode_docs([_doc_text(d) for d in docs])
        config.VECTORS_PATH.parent.mkdir(parents=True, exist_ok=True)
        np.savez(config.VECTORS_PATH, vectors=vectors, stamp=np.array(stamp))
        return vectors
    except Exception as exc:
        log.warning("Embeddings unavailable, using keyword search only: %r", exc)
        return None
