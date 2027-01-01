"""Command-line interface for ShadowCache (serve)."""

from __future__ import annotations

import argparse
import sys

import uvicorn

from .config import ShadowCacheConfig, VALID_POLICIES
from .proxy import create_app


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="shadowcache",
        description="ShadowCache: Coordinated Counterfactual Semantic Caching Proxy for vLLM",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    srv = sub.add_parser("serve", help="Run the OpenAI-compatible ShadowCache reverse proxy")
    srv.add_argument("--upstream", default="http://127.0.0.1:8000", help="Upstream vLLM/OpenAI server URL")
    srv.add_argument("--upstream-api-key", default=None, help="Optional upstream Bearer token")
    srv.add_argument("--host", default="0.0.0.0", help="Bind host")
    srv.add_argument("--port", type=int, default=8080, help="Bind port")
    srv.add_argument("--policy", default="shadowcache", choices=VALID_POLICIES, help="Eviction policy")
    srv.add_argument("--semantic-cap", type=int, default=256, help="Max cached semantic answers (B)")
    srv.add_argument("--prefix-cap", type=int, default=8, help="Downstream GPU KV prefix capacity in documents (C_p)")
    srv.add_argument("--window-size", type=int, default=512, help="Sliding counterfactual replay window (W)")
    srv.add_argument("--sim-threshold", type=float, default=0.90, help="Document-scoped cosine similarity threshold")
    srv.add_argument("--sample-k", type=int, default=16, help="Sampled candidate swaps per replay (0 = exhaustive)")
    srv.add_argument("--eval-interval", type=int, default=5, help="Run counterfactual replay every T misses")
    srv.add_argument("--margin-p-mult", type=float, default=1.0, help="Hysteresis multiplier gamma")
    srv.add_argument("--enable-block-swaps", action="store_true", help="Enable planned document-block migration")
    srv.add_argument("--require-recent-nonharm", action="store_true", help="Enable split-window recency guard")
    srv.add_argument("--sync-replay", action="store_true", help="Run replay synchronously instead of background thread")
    srv.add_argument("--no-auto-calibrate-pr", action="store_true", help="Disable damped online (P, R) calibration")
    srv.add_argument("--embedder", default="sentence-transformers/all-MiniLM-L6-v2", help="SentenceTransformer model")
    srv.add_argument("--mock-embedder", action="store_true", help="Use fast offline hash embedder")
    srv.add_argument("--vector-backend", default="auto", choices=("auto", "faiss", "numpy"))
    srv.add_argument("--ttl-sec", type=float, default=0.0, help="Optional entry TTL in seconds (0 = disabled)")
    srv.add_argument("--min-prefix-chars", type=int, default=256, help="Minimum shared prefix length to auto-scope")
    srv.add_argument("--log-level", default="info")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "serve":
        cfg = ShadowCacheConfig(
            upstream_url=args.upstream,
            upstream_api_key=args.upstream_api_key,
            policy=args.policy,
            semantic_cap=args.semantic_cap,
            prefix_cap=args.prefix_cap,
            window_size=args.window_size,
            similarity_threshold=args.sim_threshold,
            sample_k=None if args.sample_k <= 0 else args.sample_k,
            eval_interval=args.eval_interval,
            margin_p_mult=args.margin_p_mult,
            enable_block_swaps=args.enable_block_swaps,
            require_recent_nonharm=args.require_recent_nonharm,
            async_replay=not args.sync_replay,
            auto_calibrate_pr=not args.no_auto_calibrate_pr,
            embedder_model=args.embedder,
            use_mock_embedder=args.mock_embedder,
            vector_backend=args.vector_backend,
            entry_ttl_sec=args.ttl_sec,
            min_prefix_chars=args.min_prefix_chars,
        )
        app = create_app(cfg)
        uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
