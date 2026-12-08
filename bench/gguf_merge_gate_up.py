#!/usr/bin/env python3
import argparse
import sys

import numpy as np

try:
    import gguf
    from gguf.constants import GGML_QUANT_SIZES, GGUFValueType
    from gguf.gguf_reader import GGUFReader
except ImportError as e:
    sys.exit(f"error: gguf-py import failed ({e}); run with PYTHONPATH set to a llama.cpp gguf-py dir")


def find_merge_plan(reader):
    tensors = {t.name: t for t in reader.tensors}
    plan = {}
    for t in reader.tensors:
        if not t.name.endswith(".ffn_gate_exps.weight"):
            continue
        stem = t.name[: -len(".ffn_gate_exps.weight")]
        up = tensors.get(stem + ".ffn_up_exps.weight")
        if up is None:
            continue
        if up.tensor_type != t.tensor_type or tuple(up.shape) != tuple(t.shape):
            continue
        plan[t.name] = (stem + ".ffn_gate_up_exps.weight", up, t)
    return plan


def merge_gate_up(gate, up, n_expert, n_ff, row_bytes):
    g = np.ascontiguousarray(gate.data).view(np.uint8).reshape(-1)
    u = np.ascontiguousarray(up.data).view(np.uint8).reshape(-1)
    if g.nbytes != n_expert * n_ff * row_bytes or u.nbytes != n_expert * n_ff * row_bytes:
        sys.exit("error: gate/up tensor byte size does not match shape and quant type")
    return np.concatenate(
        [g.reshape(n_expert, n_ff, row_bytes), u.reshape(n_expert, n_ff, row_bytes)],
        axis=1,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    args = ap.parse_args()

    reader = GGUFReader(args.src)
    arch_field = reader.get_field("general.architecture")
    if arch_field is None:
        sys.exit(f"error: {args.src} has no general.architecture")
    arch = arch_field.contents()

    plan = find_merge_plan(reader)
    dropped = {up.name for _, up, _ in plan.values()}

    writer = gguf.GGUFWriter(args.dst, arch, use_temp_file=False)
    for key, field in reader.fields.items():
        if key == "general.architecture" or key.startswith("GGUF."):
            continue
        val = field.contents()
        if field.types[0] == GGUFValueType.ARRAY:
            writer.add_key_value(key, val, GGUFValueType.ARRAY, sub_type=field.types[-1])
        elif key == "split.tensors.count":
            writer.add_key_value(key, int(val) - len(plan), field.types[0])
        else:
            writer.add_key_value(key, val, field.types[0])

    for t in reader.tensors:
        if t.name in dropped:
            continue
        block_size, type_size = GGML_QUANT_SIZES[t.tensor_type]
        logical = [int(x) for x in t.shape[::-1]]
        row_bytes = logical[-1] // block_size * type_size
        raw_shape = tuple(logical[:-1]) + (row_bytes,)
        buf = np.ascontiguousarray(t.data).view(np.uint8).reshape(-1)
        if buf.nbytes != int(np.prod(raw_shape)):
            sys.exit(f"error: tensor {t.name} byte size does not match shape and quant type")
        entry = plan.get(t.name)
        if entry is not None:
            merged_name, up, _ = entry
            if len(logical) != 3:
                sys.exit(f"error: tensor {t.name} is not a 3-D expert tensor")
            n_expert, n_ff, n_embd = logical
            merged = merge_gate_up(t, up, n_expert, n_ff, row_bytes)
            writer.add_tensor(
                merged_name,
                merged,
                raw_shape=(n_expert, 2 * n_ff, row_bytes),
                raw_dtype=t.tensor_type,
            )
        else:
            writer.add_tensor(t.name, buf, raw_shape=raw_shape, raw_dtype=t.tensor_type)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"merged {len(plan)} layers")
    print(f"wrote {args.dst}")


if __name__ == "__main__":
    main()