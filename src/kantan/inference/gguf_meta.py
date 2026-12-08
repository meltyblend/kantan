"""Pure-Python read-only GGUF v2/v3 metadata header reader and filename parsers."""

import io
import re
import struct
from pathlib import Path
from typing import BinaryIO

from kantan.inference.models import GGUFMetadata

GGUF_MAGIC = b"GGUF"
SUPPORTED_GGUF_VERSIONS = (2, 3)
MAX_KV_ENTRIES = 4096
MAX_KEY_BYTES = 65536
MAX_VALUE_STRING_BYTES = 65536
MAX_ARRAY_DEPTH = 4

# GGUF metadata value type IDs (gguf_metadata_value_type)
_TYPE_UINT8 = 0
_TYPE_INT8 = 1
_TYPE_UINT16 = 2
_TYPE_INT16 = 3
_TYPE_UINT32 = 4
_TYPE_INT32 = 5
_TYPE_FLOAT32 = 6
_TYPE_BOOL = 7
_TYPE_STRING = 8
_TYPE_ARRAY = 9
_TYPE_UINT64 = 10
_TYPE_INT64 = 11
_TYPE_FLOAT64 = 12

_SCALAR_SPECS: dict[int, tuple[str, int]] = {
    _TYPE_UINT8: ("<B", 1),
    _TYPE_INT8: ("<b", 1),
    _TYPE_UINT16: ("<H", 2),
    _TYPE_INT16: ("<h", 2),
    _TYPE_UINT32: ("<I", 4),
    _TYPE_INT32: ("<i", 4),
    _TYPE_FLOAT32: ("<f", 4),
    _TYPE_BOOL: ("<B", 1),
    _TYPE_UINT64: ("<Q", 8),
    _TYPE_INT64: ("<q", 8),
    _TYPE_FLOAT64: ("<d", 8),
}

_INT_SCALAR_TYPES = {
    _TYPE_UINT8,
    _TYPE_INT8,
    _TYPE_UINT16,
    _TYPE_INT16,
    _TYPE_UINT32,
    _TYPE_INT32,
    _TYPE_UINT64,
    _TYPE_INT64,
}

# Standard llama.cpp LLAMA_FTYPE_* mapping
LLAMA_FILE_TYPE_MAP: dict[int, str] = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    7: "Q8_0",
    8: "Q5_0",
    9: "Q5_1",
    10: "Q2_K",
    11: "Q3_K_S",
    12: "Q3_K_M",
    13: "Q3_K_L",
    14: "Q4_K_S",
    15: "Q4_K_M",
    16: "Q5_K_S",
    17: "Q5_K_M",
    18: "Q6_K",
    19: "IQ2_XXS",
    20: "IQ2_XS",
    21: "Q2_K_S",
    22: "IQ3_XS",
    23: "IQ3_XXS",
    24: "IQ1_S",
    25: "IQ4_NL",
    26: "IQ3_S",
    27: "IQ3_M",
    28: "IQ2_S",
    29: "IQ2_M",
    30: "BF16",
    31: "IQ1_M",
    32: "BF16",
    36: "TQ1_0",
    37: "TQ2_0",
}

_WANTED_STRING_KEYS = frozenset(
    {
        "general.architecture",
        "general.name",
        "general.basename",
        "general.size_label",
    }
)

_QUANT_RE = re.compile(
    r"(?:^|[^A-Za-z0-9])"
    r"("
    r"IQ[1-4][_-](?:XXS|XS|S|M|NL)"
    r"|Q[2-8][_-]K[_-](?:XXS|XS|XL|S|M|L)"
    r"|Q[2-8][_-]K"
    r"|Q[2-8][_-][01]"
    r"|TQ[12][_-]0"
    r"|MXFP4(?:[_-]MOE)?"
    r"|BF16|FP16|F16|FP32|F32"
    r")"
    r"(?=$|[^A-Za-z0-9])",
    re.IGNORECASE,
)

_MOE_PARAMS_RE = re.compile(
    r"(?:^|[^A-Za-z0-9])(\d+)\s*[xX]\s*(\d+(?:\.\d+)?)\s*B(?=$|[^A-Za-z0-9])",
    re.IGNORECASE,
)
_BILLION_PARAMS_RE = re.compile(
    r"(?:^|[^A-Za-z0-9])(\d+(?:\.\d+)?)\s*B(?=$|[^A-Za-z0-9])",
    re.IGNORECASE,
)
_MILLION_PARAMS_RE = re.compile(
    r"(?:^|[^A-Za-z0-9])(\d+(?:\.\d+)?)\s*M(?=$|[^A-Za-z0-9])",
    re.IGNORECASE,
)


class _GGUFParseError(Exception):
    """Raised internally when a GGUF header is corrupt, unsupported, or truncated."""


def parse_quant_from_name(name: str) -> str | None:
    """Extract and normalize a GGUF quantization label (e.g. 'Q4_K_M', 'BF16') from a name."""
    if not name:
        return None
    match = _QUANT_RE.search(name)
    if not match:
        return None
    quant = match.group(1).upper().replace("-", "_")
    if quant == "FP16":
        return "F16"
    if quant == "FP32":
        return "F32"
    return quant


def parse_params_from_name(name: str) -> float | None:
    """Extract total parameter count in billions (e.g. 7.0, 30.0, 0.5) from a model name."""
    if not name:
        return None

    moe_match = _MOE_PARAMS_RE.search(name)
    if moe_match:
        experts = int(moe_match.group(1))
        per_expert = float(moe_match.group(2))
        total = round(experts * per_expert, 3)
        if 0.0 < total <= 2000.0:
            return total

    b_match = _BILLION_PARAMS_RE.search(name)
    if b_match:
        val = float(b_match.group(1))
        if 0.0 < val <= 2000.0:
            return round(val, 3)

    m_match = _MILLION_PARAMS_RE.search(name)
    if m_match:
        val_m = float(m_match.group(1))
        if 10.0 <= val_m <= 999.0:
            return round(val_m / 1000.0, 3)

    return None


def _read_exact(fp: BinaryIO, count: int) -> bytes:
    """Read exactly `count` bytes or raise _GGUFParseError on premature EOF."""
    data = fp.read(count)
    if len(data) != count:
        raise _GGUFParseError("Unexpected EOF while reading GGUF header")
    return data


def _read_u32(fp: BinaryIO) -> int:
    return int(struct.unpack("<I", _read_exact(fp, 4))[0])


def _read_u64(fp: BinaryIO) -> int:
    return int(struct.unpack("<Q", _read_exact(fp, 8))[0])


def _read_string(fp: BinaryIO, file_size: int, max_bytes: int, store: bool = True) -> str | None:
    """Read or skip a GGUF length-prefixed UTF-8 string."""
    length = _read_u64(fp)
    remaining = file_size - fp.tell()
    if length > remaining:
        raise _GGUFParseError("GGUF string length exceeds remaining file size")
    if not store or length > max_bytes:
        fp.seek(length, io.SEEK_CUR)
        return None
    raw = _read_exact(fp, length)
    return raw.decode("utf-8", errors="replace")


_U64_STRUCT = struct.Struct("<Q")
_SKIP_CHUNK_BYTES = 512 * 1024
_HEADER_CACHE: dict[tuple[str, int, int], GGUFMetadata] = {}


def _skip_string_array(fp: BinaryIO, count: int, file_size: int) -> None:
    """Skip a GGUF STRING array using buffered chunk reads instead of per-item seeks."""
    file_pos = fp.tell()
    buf = b""
    pos = 0
    unpack_u64 = _U64_STRUCT.unpack_from

    for _ in range(count):
        if len(buf) - pos < 8:
            leftover = buf[pos:]
            chunk = fp.read(_SKIP_CHUNK_BYTES)
            buf = leftover + chunk
            pos = 0
            if len(buf) < 8:
                raise _GGUFParseError("Unexpected EOF while skipping GGUF string array")

        str_len = int(unpack_u64(buf, pos)[0])
        pos += 8
        file_pos += 8
        if str_len > file_size - file_pos:
            raise _GGUFParseError("GGUF array string exceeds file bounds")

        avail = len(buf) - pos
        if str_len <= avail:
            pos += str_len
            file_pos += str_len
        else:
            fp.seek(str_len - avail, io.SEEK_CUR)
            file_pos += str_len
            buf = b""
            pos = 0

    if pos < len(buf):
        fp.seek(file_pos, io.SEEK_SET)


def _skip_array(fp: BinaryIO, file_size: int, depth: int = 0) -> None:
    """Skip a GGUF ARRAY value in-place without allocating element lists."""
    if depth >= MAX_ARRAY_DEPTH:
        raise _GGUFParseError("GGUF nested array depth exceeded")
    elem_type = _read_u32(fp)
    count = _read_u64(fp)
    remaining = file_size - fp.tell()

    if elem_type in _SCALAR_SPECS:
        _, elem_size = _SCALAR_SPECS[elem_type]
        skip_bytes = elem_size * count
        if skip_bytes > remaining:
            raise _GGUFParseError("GGUF scalar array exceeds file bounds")
        fp.seek(skip_bytes, io.SEEK_CUR)
        return

    if elem_type == _TYPE_STRING:
        if count > remaining // 8:
            raise _GGUFParseError("GGUF string array count exceeds file bounds")
        _skip_string_array(fp, count, file_size)
        return

    if elem_type == _TYPE_ARRAY:
        if count > remaining // 12:
            raise _GGUFParseError("GGUF nested array count exceeds file bounds")
        for _ in range(count):
            _skip_array(fp, file_size, depth=depth + 1)
        return

    raise _GGUFParseError(f"Unknown GGUF array element type: {elem_type}")


def _read_small_int_array_max(fp: BinaryIO, file_size: int) -> int | None:
    """Read a small integer array (e.g. per-layer head_count_kv) or skip large/non-int arrays."""
    start_pos = fp.tell()
    elem_type = _read_u32(fp)
    count = _read_u64(fp)
    remaining = file_size - fp.tell()

    if elem_type in _INT_SCALAR_TYPES and 0 < count <= 512:
        fmt, elem_size = _SCALAR_SPECS[elem_type]
        total_bytes = elem_size * count
        if total_bytes > remaining:
            raise _GGUFParseError("GGUF integer array exceeds file bounds")
        raw = _read_exact(fp, total_bytes)
        values = [int(v[0]) for v in struct.iter_unpack(fmt, raw)]
        max_val = max(values) if values else 0
        return max_val if max_val > 0 else None

    fp.seek(start_pos, io.SEEK_SET)
    _skip_array(fp, file_size)
    return None


def _pick_arch_int(mapping: dict[str, int], arch: str | None) -> int | None:
    """Select an architecture-scoped integer value from collected suffix matches."""
    if arch and arch in mapping:
        return mapping[arch]
    if len(mapping) == 1:
        return next(iter(mapping.values()))
    return None


def read_gguf_metadata(path: Path) -> GGUFMetadata:
    """Read lightweight metadata from a GGUF v2/v3 header without loading tensor weights."""
    file_path = Path(path)
    mtime_ns = 0
    try:
        st = file_path.stat()
        size_bytes = int(st.st_size)
        mtime_ns = int(st.st_mtime_ns)
    except OSError:
        size_bytes = 0

    cache_key = (str(file_path), mtime_ns, size_bytes)
    if size_bytes > 0 and cache_key in _HEADER_CACHE:
        return _HEADER_CACHE[cache_key]

    fallback_quant = parse_quant_from_name(file_path.name)
    fallback_mmproj = "mmproj" in file_path.name.lower()

    def _fallback() -> GGUFMetadata:
        return GGUFMetadata(
            path=str(file_path),
            size_bytes=size_bytes,
            quantization=fallback_quant,
            is_mmproj=fallback_mmproj,
            parsed_from_header=False,
        )

    if size_bytes < 24:
        return _fallback()

    try:
        with file_path.open("rb") as fp:
            magic = _read_exact(fp, 4)
            if magic != GGUF_MAGIC:
                return _fallback()

            version = _read_u32(fp)
            if version not in SUPPORTED_GGUF_VERSIONS:
                return _fallback()

            _tensor_count = _read_u64(fp)
            kv_count = _read_u64(fp)

            str_values: dict[str, str] = {}
            file_type: int | None = None
            context_lengths: dict[str, int] = {}
            block_counts: dict[str, int] = {}
            kv_head_counts: dict[str, int] = {}

            entries_to_read = min(kv_count, MAX_KV_ENTRIES)
            for _ in range(entries_to_read):
                key = _read_string(fp, size_bytes, MAX_KEY_BYTES, store=True)
                if key is None:
                    raise _GGUFParseError("GGUF key exceeds safe maximum length")
                value_type = _read_u32(fp)

                if value_type == _TYPE_STRING:
                    store_val = key in _WANTED_STRING_KEYS
                    val = _read_string(fp, size_bytes, MAX_VALUE_STRING_BYTES, store=store_val)
                    if store_val and val is not None:
                        str_values[key] = val
                    continue

                if value_type == _TYPE_ARRAY:
                    if key.endswith(".attention.head_count_kv"):
                        arch_prefix = key[: -len(".attention.head_count_kv")]
                        max_heads = _read_small_int_array_max(fp, size_bytes)
                        if max_heads is not None and arch_prefix:
                            kv_head_counts[arch_prefix] = max_heads
                    else:
                        _skip_array(fp, size_bytes)
                    continue

                if value_type in _SCALAR_SPECS:
                    fmt, elem_size = _SCALAR_SPECS[value_type]
                    raw_val = struct.unpack(fmt, _read_exact(fp, elem_size))[0]
                    if value_type in _INT_SCALAR_TYPES:
                        int_val = int(raw_val)
                        if key == "general.file_type":
                            file_type = int_val
                        elif key.endswith(".context_length"):
                            prefix = key[: -len(".context_length")]
                            if prefix:
                                context_lengths[prefix] = int_val
                        elif key.endswith(".block_count"):
                            prefix = key[: -len(".block_count")]
                            if prefix:
                                block_counts[prefix] = int_val
                        elif key.endswith(".attention.head_count_kv"):
                            prefix = key[: -len(".attention.head_count_kv")]
                            if prefix:
                                kv_head_counts[prefix] = int_val
                    continue

                raise _GGUFParseError(f"Unsupported GGUF metadata value type: {value_type}")

            arch = str_values.get("general.architecture")
            quant = LLAMA_FILE_TYPE_MAP.get(file_type) if file_type is not None else None
            if quant is None:
                quant = fallback_quant

            is_mmproj = fallback_mmproj or (
                isinstance(arch, str) and arch.lower() in {"clip", "vision"}
            )

            result = GGUFMetadata(
                path=str(file_path),
                size_bytes=size_bytes,
                version=version,
                architecture=arch,
                name=str_values.get("general.name"),
                basename=str_values.get("general.basename"),
                quantization=quant,
                size_label=str_values.get("general.size_label"),
                context_length=_pick_arch_int(context_lengths, arch),
                block_count=_pick_arch_int(block_counts, arch),
                kv_head_count=_pick_arch_int(kv_head_counts, arch),
                is_mmproj=is_mmproj,
                parsed_from_header=True,
            )
            if size_bytes > 0:
                _HEADER_CACHE[cache_key] = result
            return result
    except (OSError, _GGUFParseError, struct.error, ValueError):
        return _fallback()
