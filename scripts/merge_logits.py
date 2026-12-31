#!/usr/bin/env python3
"""Losslessly merge single- or multi-chunk llama-perplexity `_logits_` files into one file.

Verifies exact header magic, identical n_ctx and n_vocab, exact byte length of every
input file, and prints the combined FNV-1a token-ID hash for auditability.
"""

from __future__ import annotations

import argparse
import struct
from pathlib import Path


def fnv1a_64_u64(ids: list[int]) -> int:
    h = 14695981039346656037
    prime = 1099511628211
    mask = (1 << 64) - 1
    for v in ids:
        for b in range(8):
            h = ((h ^ ((v >> (b * 8)) & 0xFF)) * prime) & mask
    return h


def main() -> int:
    ap = argparse.ArgumentParser(description="Merge llama-perplexity `_logits_` files")
    ap.add_argument("--out", required=True, help="Output merged `_logits_` file path")
    ap.add_argument("inputs", nargs="+", help="Input `_logits_` files in chunk order")
    args = ap.parse_args()

    n_ctx_ref = None
    n_vocab_ref = None
    total_chunks = 0
    all_tokens: list[int] = []
    data_spans: list[tuple[Path, int, int]] = []

    for inp in args.inputs:
        p = Path(inp)
        fsize = p.stat().st_size
        with p.open("rb") as fh:
            hdr = fh.read(20)
            if len(hdr) != 20 or hdr[:8] != b"_logits_":
                raise SystemExit(f"ERROR: {p} is not a valid '_logits_' file")
            n_ctx, n_vocab, n_chunk = struct.unpack("<III", hdr[8:20])
            if n_ctx_ref is None:
                n_ctx_ref, n_vocab_ref = n_ctx, n_vocab
            elif n_ctx != n_ctx_ref or n_vocab != n_vocab_ref:
                raise SystemExit(
                    f"ERROR: {p} has (n_ctx={n_ctx}, n_vocab={n_vocab}) != ({n_ctx_ref}, {n_vocab_ref})"
                )
            tok_count = n_chunk * n_ctx
            toks = list(struct.unpack(f"<{tok_count}I", fh.read(4 * tok_count)))
            data_off = 20 + 4 * tok_count
            nv = 2 * ((n_vocab + 1) // 2) + 4
            n_scored = n_ctx - 1 - (n_ctx // 2)
            expected_data = n_chunk * n_scored * nv * 2
            if fsize != data_off + expected_data:
                raise SystemExit(
                    f"ERROR: {p} size mismatch: actual={fsize}, expected={data_off + expected_data}"
                )
            all_tokens.extend(toks)
            total_chunks += n_chunk
            data_spans.append((p, data_off, expected_data))

    assert n_ctx_ref is not None and n_vocab_ref is not None
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("wb") as out_fh:
        out_fh.write(b"_logits_")
        out_fh.write(struct.pack("<III", n_ctx_ref, n_vocab_ref, total_chunks))
        out_fh.write(struct.pack(f"<{len(all_tokens)}I", *all_tokens))
        for p, data_off, data_len in data_spans:
            with p.open("rb") as in_fh:
                in_fh.seek(data_off)
                rem = data_len
                while rem > 0:
                    chunk = in_fh.read(min(rem, 4 * 1024 * 1024))
                    if not chunk:
                        raise SystemExit(f"ERROR: unexpected EOF reading {p}")
                    out_fh.write(chunk)
                    rem -= len(chunk)

    thash = fnv1a_64_u64(all_tokens)
    print(
        f"Merged {len(args.inputs)} files -> {out_p} "
        f"(chunks={total_chunks}, n_ctx={n_ctx_ref}, n_vocab={n_vocab_ref}, "
        f"size={out_p.stat().st_size} B, token_hash=0x{thash:016x})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
