#!/usr/bin/env python3
"""Write reference f32 dequantisations of sampled blocks of a real GGUF.

For every distinct ``(type, shape)`` pattern in the file, the first tensor of
that pattern (in file order) is sampled at a few block indices: always block 0
and the last block, plus a name-seeded random selection, up to ``--blocks``
distinct indices in total. Each sampled block is dequantised with gguf-py and
written as little-endian f32, together with a ``samples.tsv`` index that the
Rust oracle test reads back.

The header, the tensor-info table and only the sampled block bytes are read;
the rest of the (multi-gigabyte) tensor data is skipped with ``seek``, and
``gguf.GGUFReader`` is never used.
"""

from __future__ import annotations

import argparse
import random
import struct
import time
import zlib
from pathlib import Path
from typing import BinaryIO, NamedTuple

import gguf
import numpy as np

# ggml type id -> (block_size, type_size) for the types this oracle covers.
SIZES: dict[int, tuple[int, int]] = {
    0: (1, 4),       # F32
    1: (1, 2),       # F16
    3: (32, 20),     # Q4_1
    8: (32, 34),     # Q8_0
    12: (256, 144),  # Q4_K
    13: (256, 176),  # Q5_K
    14: (256, 210),  # Q6_K
    16: (256, 66),   # IQ2_XXS
    17: (256, 74),   # IQ2_XS
    18: (256, 98),   # IQ3_XXS
    20: (32, 18),    # IQ4_NL
    21: (256, 110),  # IQ3_S
    22: (256, 82),   # IQ2_S
    23: (256, 136),  # IQ4_XS
    30: (1, 2),      # BF16
}

# Byte size of each fixed-size GGUF value type, used to skip values cheaply.
_FIXED_SIZE: dict[int, int] = {
    0: 1,   # uint8
    1: 1,   # int8
    2: 2,   # uint16
    3: 2,   # int16
    4: 4,   # uint32
    5: 4,   # int32
    6: 4,   # float32
    7: 1,   # bool
    10: 8,  # uint64
    11: 8,  # int64
    12: 8,  # float64
}


class TensorInfo(NamedTuple):
    """One tensor-info entry, as stored in the file."""

    name: str
    dims: tuple[int, ...]
    type_id: int
    offset: int


def _read_u32(f: BinaryIO) -> int:
    return struct.unpack("<I", f.read(4))[0]


def _read_u64(f: BinaryIO) -> int:
    return struct.unpack("<Q", f.read(8))[0]


def _read_string(f: BinaryIO) -> str:
    n = _read_u64(f)
    return f.read(n).decode("utf-8")


def _skip_value(f: BinaryIO, value_type: int) -> None:
    """Advance ``f`` past one value of ``value_type`` without keeping it."""
    if value_type in _FIXED_SIZE:
        f.seek(_FIXED_SIZE[value_type], 1)
    elif value_type == 8:  # string
        n = _read_u64(f)
        f.seek(n, 1)
    elif value_type == 9:  # array
        elem_type = _read_u32(f)
        count = _read_u64(f)
        if elem_type in _FIXED_SIZE:
            f.seek(count * _FIXED_SIZE[elem_type], 1)
        else:
            for _ in range(count):
                _skip_value(f, elem_type)
    else:
        raise ValueError(f"unknown GGUF value type {value_type}")


def _parse_header(f: BinaryIO) -> tuple[int, int, int]:
    """Read magic, version, counts and ``general.alignment``.

    Returns ``(n_tensors, n_kv, alignment)``; the file position is left at the
    end of the key/value block.
    """
    magic = f.read(4)
    if magic != b"GGUF":
        raise ValueError(f"bad magic {magic!r}, expected b'GGUF'")
    version = _read_u32(f)
    if version not in (2, 3):
        raise ValueError(f"unsupported GGUF version {version} (want 2 or 3)")
    n_tensors = _read_u64(f)
    n_kv = _read_u64(f)
    alignment = 32
    for _ in range(n_kv):
        key = _read_string(f)
        value_type = _read_u32(f)
        if key == "general.alignment" and value_type == 4:
            alignment = _read_u32(f)
        else:
            _skip_value(f, value_type)
    return n_tensors, n_kv, alignment


def _parse_tensor_infos(f: BinaryIO, n_tensors: int) -> list[TensorInfo]:
    """Read ``n_tensors`` tensor-info entries; position is left at the table end."""
    infos: list[TensorInfo] = []
    for _ in range(n_tensors):
        name = _read_string(f)
        n_dims = _read_u32(f)
        dims = struct.unpack(f"<{n_dims}Q", f.read(8 * n_dims))
        type_id = _read_u32(f)
        offset = _read_u64(f)
        infos.append(TensorInfo(name, dims, type_id, offset))
    return infos


def _align_up(value: int, alignment: int) -> int:
    if alignment <= 1:
        return value
    return (value + alignment - 1) // alignment * alignment


def _sample_indices(name: str, n_blocks: int, blocks: int) -> list[int]:
    """Block indices to dump: first, last, and name-seeded random ones."""
    indices = {0, n_blocks - 1}
    extra = max(0, min(blocks, n_blocks) - len(indices))
    rng = random.Random(zlib.crc32(name.encode("utf-8")))
    indices.update(rng.sample(range(n_blocks), extra))
    return sorted(indices)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", required=True, type=Path, help="path to the GGUF file")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("testdata/oracle/dequant"),
        help="output directory (default: testdata/oracle/dequant)",
    )
    parser.add_argument(
        "--blocks", type=int, default=8, help="max blocks per sampled pattern (default: 8)"
    )
    args = parser.parse_args()

    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    for stale in out.glob("*.f32"):
        stale.unlink()
    tsv = out / "samples.tsv"
    if tsv.exists():
        tsv.unlink()

    start = time.time()

    with args.gguf.open("rb", buffering=1 << 20) as f:
        n_tensors, _n_kv, alignment = _parse_header(f)
        infos = _parse_tensor_infos(f, n_tensors)
        header_end = f.tell()

        data_start = _align_up(header_end, alignment)

        # First tensor of each (type, shape) pattern, in file order.
        groups: dict[tuple[int, tuple[int, ...]], TensorInfo] = {}
        for info in infos:
            groups.setdefault((info.type_id, info.dims), info)

        stats: dict[str, list[int]] = {}
        rows: list[tuple[str, str, int, str]] = []
        k = 0

        for (type_id, _dims), info in groups.items():
            if type_id not in SIZES:
                raise SystemExit(
                    f"unsupported tensor type {type_id} for tensor {info.name!r}"
                )
            block_size, type_size = SIZES[type_id]
            n_elements = 1
            for d in info.dims:
                n_elements *= d
            n_blocks = n_elements // block_size

            type_name = gguf.GGMLQuantizationType(type_id).name
            slot = stats.setdefault(type_name, [0, 0])
            slot[0] += 1

            for idx in _sample_indices(info.name, n_blocks, args.blocks):
                abs_offset = data_start + info.offset + idx * type_size
                f.seek(abs_offset)
                raw = f.read(type_size)
                if len(raw) != type_size:
                    raise SystemExit(
                        f"short read for tensor {info.name!r} block {idx}"
                    )
                ref = gguf.quants.dequantize(
                    np.frombuffer(raw, dtype=np.uint8),
                    gguf.GGMLQuantizationType(type_id),
                )
                ref = np.ascontiguousarray(ref, dtype=np.float32).reshape(-1)
                assert ref.size == block_size, (info.name, idx, ref.size, block_size)
                fname = f"{k}.f32"
                (out / fname).write_bytes(ref.tobytes())
                rows.append((info.name, type_name, idx, fname))
                slot[1] += 1
                k += 1

    with tsv.open("w", encoding="utf-8") as fh:
        for name, type_name, idx, fname in rows:
            fh.write(f"{name}\t{type_name}\t{idx}\t{fname}\n")

    for type_name, (n_groups, n_samples) in stats.items():
        print(f"{type_name}: {n_groups} patterns, {n_samples} blocks")
    print(f"total: {k} blocks")
    print(f"elapsed: {time.time() - start:.3f}s")


if __name__ == "__main__":
    main()
