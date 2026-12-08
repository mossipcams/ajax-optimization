#!/usr/bin/env python3
import argparse
import json
import sys

import numpy as np

try:
    import gguf
    from gguf.constants import GGML_QUANT_SIZES, GGUFValueType, TokenType
    from gguf.gguf_reader import GGUFReader
except ImportError as e:
    sys.exit(f"error: gguf-py import failed ({e}); run with PYTHONPATH set to a llama.cpp gguf-py dir")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--freq", required=True)
    ap.add_argument("--k", type=int, default=32768)
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--always", default="")
    ap.add_argument("--d2t-dtype", choices=["i32", "i64"], default="i32")
    args = ap.parse_args()

    with open(args.freq) as f:
        freq = json.load(f)
    counts = {int(k): int(v) for k, v in freq["counts"].items()}
    always = {int(x) for x in args.always.split(",") if x.strip()}

    reader = GGUFReader(args.src)
    arch_field = reader.get_field("general.architecture")
    if arch_field is None:
        sys.exit(f"error: {args.src} has no general.architecture")
    arch = arch_field.contents()

    out = next((t for t in reader.tensors if t.name == "output.weight"), None)
    if out is None:
        sys.exit(f"error: output.weight not found in {args.src}")

    specials = set()
    tok_field = reader.get_field("tokenizer.ggml.token_type")
    if tok_field is not None:
        specials = {i for i, t in enumerate(tok_field.contents()) if t != int(TokenType.NORMAL)}

    top = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[: args.k]
    selected = sorted({tid for tid, _ in top} | specials | always)

    total = sum(counts.values())
    covered = sum(counts.get(tid, 0) for tid in selected)
    print(f"selected={len(selected)} top_k={args.k} "
          f"specials={len(specials)} always={len(always)} coverage={covered / total:.6f} ({covered}/{total})")

    writer = gguf.GGUFWriter(args.dst, arch, use_temp_file=False)
    for key, field in reader.fields.items():
        if key == "general.architecture" or key.startswith("GGUF."):
            continue
        val = field.contents()
        if field.types[0] == GGUFValueType.ARRAY:
            writer.add_key_value(key, val, GGUFValueType.ARRAY, sub_type=field.types[-1])
        elif key == "split.tensors.count":
            writer.add_key_value(key, int(val) + 2, field.types[0])
        else:
            writer.add_key_value(key, val, field.types[0])

    for t in reader.tensors:
        buf = np.ascontiguousarray(t.data).view(np.uint8).reshape(-1)
        logical = [int(x) for x in t.shape[::-1]]
        block_size, type_size = GGML_QUANT_SIZES[t.tensor_type]
        row_bytes = logical[-1] // block_size * type_size
        raw_shape = tuple(logical[:-1]) + (row_bytes,)
        if buf.nbytes != int(np.prod(raw_shape)):
            sys.exit(f"error: tensor {t.name} byte size does not match shape and quant type")
        writer.add_tensor(t.name, buf, raw_shape=raw_shape, raw_dtype=t.tensor_type)

    logical = [int(x) for x in out.shape[::-1]]
    block_size, type_size = GGML_QUANT_SIZES[out.tensor_type]
    n_embd = logical[-1]
    row_bytes = n_embd // block_size * type_size
    n_rows_out = int(np.prod(logical[:-1]))
    src_buf = np.ascontiguousarray(out.data).view(np.uint8).reshape(-1)
    if src_buf.nbytes != n_rows_out * row_bytes:
        sys.exit("error: output.weight byte size does not match shape and quant type")
    raw = src_buf.reshape(-1, row_bytes)
    head = np.ascontiguousarray(raw[selected])
    writer.add_tensor(f"blk.{args.layer}.nextn.shared_head_head.weight", head, raw_dtype=out.tensor_type)

    d2t_dtype = np.int32 if args.d2t_dtype == "i32" else np.int64
    writer.add_tensor("d2t", np.array(selected, dtype=d2t_dtype))

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"wrote {args.dst}")


if __name__ == "__main__":
    main()