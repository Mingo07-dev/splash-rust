"""Make the GGUF of NemoChonk Nano that splash-rust runs from a published IQ3_XXS one.

usage: .venv-oracle/bin/python -I scripts/convert-nemochonk.py SOURCE.gguf OUT.gguf
       (OUT "-": only say what would change)

.venv-oracle is made by scripts/fetch-oracle-tools.sh. The source is
NemoChonk-Nano-95B-A7B-Preview-LiberShift-IQ3_XXS.gguf of the Hugging Face repository
akumaburn/NemoChonk-Nano-95B-A7B-Preview-LiberShift-MACaQ-GGUF. Its 40 layers stay as they
are, but for the few tensors the kernels want in another type; its MTP block, which nothing
here runs, is left out. The file made takes about 40 GB.
"""

import re
import sys
from pathlib import Path

import numpy as np
from gguf import GGMLQuantizationType as Type
from gguf import GGUFReader, GGUFValueType, GGUFWriter, quants

ARCHITECTURE = "nemochonk"
LAYERS = 40
EXPERTS = re.compile(r"blk\.\d+\.ffn_(up|down)_exps\.weight$")
FLOATS = re.compile(
    r"(_norm\.weight|_norm\.bias|\.hc_\w+\.weight|hc_head_read\.weight|indexer\.proj\.weight"
    r"|exp_probs_b\.bias|ffn_gate_inp\.weight|ssm_(conv1d|a|norm)\.weight|ssm_dt\.bias)$"
)


def wanted(name):
    """The type the kernels want the tensor `name` in."""
    if EXPERTS.search(name):
        return Type.IQ3_XXS
    return Type.F32 if FLOATS.search(name) else Type.Q8_0


def dropped(name):
    """Whether the tensor `name` is of the MTP block."""
    layer = re.match(r"blk\.(\d+)\.", name)
    return bool(layer and int(layer[1]) >= LAYERS)


def metadata(reader):
    """Key, value, type and array type of every field to keep, cut to the layers kept."""
    for field in reader.fields.values():
        name = field.name
        if name.startswith("GGUF.") or name == "general.architecture" or name.endswith(".nextn_predict_layers"):
            continue
        value = field.contents()
        items = field.types[-1] if field.types[0] == GGUFValueType.ARRAY else None
        if name == f"{ARCHITECTURE}.block_count":
            if value != LAYERS + 1:
                sys.exit(f"error: {value} blocks, not the {LAYERS + 1} of the published file")
            value = LAYERS
        elif name.startswith(f"{ARCHITECTURE}.") and items is not None and len(value) == LAYERS + 1:
            value = value[:LAYERS]
        yield name, value, field.types[0], items


def convert(tensor, kind):
    """The data of `tensor` as `kind`."""
    data = tensor.data
    if tensor.tensor_type != Type.F32:
        data = quants.dequantize(data, tensor.tensor_type)
    data = np.asarray(data, dtype=np.float32)
    if not np.isfinite(data).all():
        sys.exit(f"error: {tensor.name} has values that are not finite")
    return data if kind == Type.F32 else quants.quantize(data, kind)


def write(out, fields, tensors):
    """Writes the file `out`, whole or not at all."""
    part = out.with_name(out.name + ".part")
    writer = GGUFWriter(part, ARCHITECTURE)
    for key, value, kind, items in fields:
        writer.add_key_value(key, value, kind, sub_type=items)
    for tensor in tensors:
        kind = wanted(tensor.name)
        shape = [int(n) for n in reversed(tensor.shape)]
        floats = kind == Type.F32
        stored = shape if floats else quants.quant_shape_to_byte_shape(shape, kind)
        size = int(np.prod(stored)) * (4 if floats else 1)
        writer.add_tensor_info(
            tensor.name, stored, np.dtype(np.float32 if floats else np.uint8), size, raw_dtype=kind
        )
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    for tensor in tensors:
        kind = wanted(tensor.name)
        writer.write_tensor_data(tensor.data if tensor.tensor_type == kind else convert(tensor, kind))
    writer.close()
    part.rename(out)


def main(arguments):
    if len(arguments) != 2:
        sys.exit(__doc__)
    source, out = arguments
    if out != "-" and Path(out).exists():
        sys.exit(f"error: {out} exists already")
    reader = GGUFReader(source)
    architecture = reader.fields["general.architecture"].contents()
    if architecture != ARCHITECTURE:
        sys.exit(f"error: the model is a {architecture}, not a {ARCHITECTURE}")
    fields = list(metadata(reader))
    kept = [tensor for tensor in reader.tensors if not dropped(tensor.name)]
    print(f"{len(kept)} tensors kept, {len(reader.tensors) - len(kept)} left out")
    for tensor in kept:
        if tensor.tensor_type != wanted(tensor.name):
            print(f"{tensor.name}: {Type(tensor.tensor_type).name} to {wanted(tensor.name).name}")
    if out != "-":
        write(Path(out), fields, kept)
        print(f"wrote {out}")


main(sys.argv[1:])
