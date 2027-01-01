"""ShadowCache: Coordinated Counterfactual Semantic Caching Proxy for vLLM."""

from .config import ShadowCacheConfig
from .controller import ShadowCacheController
from .proxy import create_app

__all__ = ["ShadowCacheConfig", "ShadowCacheController", "create_app"]
__version__ = "0.1.0"
