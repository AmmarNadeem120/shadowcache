"""Configuration schema for the ShadowCache serving proxy and controller."""

from __future__ import annotations

from dataclasses import dataclass, field


VALID_POLICIES = (
    "shadowcache",
    "direct_only",
    "lfu",
    "lru",
    "static_concentration",
    "doc_lfu",
    "bypass",
)


@dataclass
class ShadowCacheConfig:
    """Runtime settings for ShadowCacheController and the HTTP proxy."""

    upstream_url: str = "http://127.0.0.1:8000"
    upstream_api_key: str | None = None
    upstream_timeout_sec: float = 300.0

    # Policy & capacity settings
    policy: str = "shadowcache"
    semantic_cap: int = 256
    prefix_cap: int = 8
    window_size: int = 512
    similarity_threshold: float = 0.90

    # Counterfactual optimizer controls
    sample_k: int | None = 16
    eval_interval: int = 5
    margin_p_mult: float = 1.0
    enable_block_swaps: bool = False
    require_recent_nonharm: bool = False
    async_replay: bool = True

    # Online (P, R) physics calibrator
    auto_calibrate_pr: bool = True
    default_p_per_1k: float = 1.0
    default_r: float = 1.0
    ema_min_alpha: float = 0.05

    # Vector store & embeddings
    embedder_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    use_mock_embedder: bool = False
    vector_backend: str = "auto"  # "auto" (FAISS if available else NumPy), "faiss", "numpy"
    entry_ttl_sec: float = 0.0  # 0 = no time expiration
    max_embed_cache: int = 8192

    # Caching guardrails
    min_prefix_chars: int = 256
    max_cacheable_temperature: float = 0.25
    metrics_poll_interval_sec: float = 2.0
    seed: int = 42

    # Static concentration fallback parameter (for baseline comparisons)
    questions_per_doc: int = 4
    corpus_source: str = "enterprise"
    corpus_dir: str | None = None
    corpus_max_docs: int = 16

    extra: dict[str, str] = field(default_factory=dict)

    def validate(self) -> None:
        if self.policy not in VALID_POLICIES:
            raise ValueError(f"Unsupported policy '{self.policy}'. Choose from {VALID_POLICIES}.")
        if self.semantic_cap < 0:
            raise ValueError("semantic_cap must be >= 0.")
        if self.prefix_cap < 0:
            raise ValueError("prefix_cap must be >= 0.")
        if self.window_size < 8:
            raise ValueError("window_size must be >= 8.")
        if not (0.0 < self.similarity_threshold <= 1.0):
            raise ValueError("similarity_threshold must be in (0, 1].")
        if self.eval_interval < 1:
            raise ValueError("eval_interval must be >= 1.")
        if self.vector_backend not in ("auto", "faiss", "numpy"):
            raise ValueError("vector_backend must be 'auto', 'faiss', or 'numpy'.")
