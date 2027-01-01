#!/usr/bin/env python3
"""Compute exact vLLM --num-gpu-blocks-override so GPU KV holds ~prefix_cap documents."""

from __future__ import annotations

import argparse
import math


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--doc-tokens", type=int, default=10000, help="Mean tokens per shared document prefix")
    parser.add_argument("--prefix-cap", type=int, default=4, help="Target KV prefix capacity in documents (C_p)")
    parser.add_argument("--block-size", type=int, default=16, help="vLLM PagedAttention block size")
    parser.add_argument("--concurrency", type=int, default=4, help="In-flight requests needing active decode headroom")
    parser.add_argument("--headroom-frac", type=float, default=0.15, help="Extra fraction above C_p documents")
    args = parser.parse_args()

    # C_p full documents + fractional headroom + active suffix/decode blocks
    target_tokens = int(math.ceil(args.doc_tokens * (args.prefix_cap + args.headroom_frac))) + args.concurrency * 128
    blocks = int(math.ceil(target_tokens / float(args.block_size)))
    print(blocks)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
