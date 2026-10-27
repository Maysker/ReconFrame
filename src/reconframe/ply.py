from __future__ import annotations

import math
import struct
from collections.abc import Iterator
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

from .errors import PlyValidationError
from .util.hashing import sha256_file


PLY_TYPES: dict[str, tuple[str, int, str]] = {
    "char": ("b", 1, "i1"), "int8": ("b", 1, "i1"),
    "uchar": ("B", 1, "u1"), "uint8": ("B", 1, "u1"),
    "short": ("h", 2, "i2"), "int16": ("h", 2, "i2"),
    "ushort": ("H", 2, "u2"), "uint16": ("H", 2, "u2"),
    "int": ("i", 4, "i4"), "int32": ("i", 4, "i4"),
    "uint": ("I", 4, "u4"), "uint32": ("I", 4, "u4"),
    "float": ("f", 4, "f4"), "float32": ("f", 4, "f4"),
    "double": ("d", 8, "f8"), "float64": ("d", 8, "f8"),
}


def _scalar(stream: BinaryIO, data_type: str, endian: str) -> int | float:
    code, size, _numpy_code = PLY_TYPES[data_type]
    value = stream.read(size)
    if len(value) != size:
        raise PlyValidationError("PLY binary payload is truncated")
    return struct.unpack(endian + code, value)[0]


def _read_header(stream: BinaryIO) -> tuple[str, list[dict[str, Any]], int]:
    if stream.readline().strip() != b"ply":
        raise PlyValidationError("Not a PLY file")
    file_format: str | None = None
    elements: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    while stream.tell() <= 1024 * 1024:
        raw = stream.readline()
        if not raw:
            raise PlyValidationError("PLY header ended before end_header")
        try:
            parts = raw.decode("ascii").strip().split()
        except UnicodeDecodeError as error:
            raise PlyValidationError("PLY header is not ASCII") from error
        if not parts or parts[0] in {"comment", "obj_info"}:
            continue
        try:
            if parts[0] == "format":
                if len(parts) != 3 or parts[2] != "1.0" or file_format is not None:
                    raise ValueError
                file_format = parts[1]
            elif parts[0] == "element":
                count = int(parts[2])
                if len(parts) != 3 or count < 0:
                    raise ValueError
                current = {"name": parts[1], "count": count, "properties": []}
                elements.append(current)
            elif parts[0] == "property":
                if current is None:
                    raise PlyValidationError("PLY property appears before any element")
                if parts[1] == "list":
                    if len(parts) != 5 or parts[2] not in PLY_TYPES or parts[3] not in PLY_TYPES:
                        raise ValueError
                    prop = {"name": parts[4], "list": True, "count_type": parts[2], "item_type": parts[3]}
                else:
                    if len(parts) != 3 or parts[1] not in PLY_TYPES:
                        raise ValueError
                    prop = {"name": parts[2], "list": False, "type": parts[1]}
                if any(old["name"] == prop["name"] for old in current["properties"]):
                    raise PlyValidationError(f"Duplicate PLY property {prop['name']!r}")
                current["properties"].append(prop)
            elif parts[0] == "end_header":
                break
        except (IndexError, ValueError) as error:
            raise PlyValidationError(f"Malformed PLY header line: {raw!r}") from error
    else:
        raise PlyValidationError("PLY header exceeds 1 MiB")
    if file_format not in {"ascii", "binary_little_endian", "binary_big_endian"}:
        raise PlyValidationError(f"Unsupported PLY format: {file_format}")
    vertices = [element for element in elements if element["name"] == "vertex"]
    if len(vertices) != 1:
        raise PlyValidationError("PLY must contain exactly one vertex element")
    if vertices[0]["count"] <= 0:
        raise PlyValidationError("PLY vertex count must be greater than zero")
    names = {prop["name"] for prop in vertices[0]["properties"]}
    if not {"x", "y", "z"}.issubset(names):
        raise PlyValidationError("PLY vertex element lacks x/y/z properties")
    return file_format, elements, stream.tell()


def _binary_record(stream: BinaryIO, properties: list[dict[str, Any]], endian: str) -> dict[str, Any]:
    record: dict[str, Any] = {}
    for prop in properties:
        if prop["list"]:
            count = int(_scalar(stream, prop["count_type"], endian))
            if count < 0:
                raise PlyValidationError("PLY list property has a negative count")
            record[prop["name"]] = [_scalar(stream, prop["item_type"], endian) for _ in range(count)]
        else:
            record[prop["name"]] = _scalar(stream, prop["type"], endian)
    return record


def _ascii_record(stream: BinaryIO, properties: list[dict[str, Any]]) -> dict[str, Any]:
    raw = stream.readline()
    if not raw:
        raise PlyValidationError("PLY ASCII payload is truncated")
    try:
        tokens = iter(raw.decode("ascii").split())
        record: dict[str, Any] = {}
        for prop in properties:
            if prop["list"]:
                count = int(next(tokens))
                if count < 0:
                    raise ValueError
                record[prop["name"]] = [float(next(tokens)) for _ in range(count)]
            else:
                code = PLY_TYPES[prop["type"]][0]
                token = next(tokens)
                record[prop["name"]] = float(token) if code in {"f", "d"} else int(token)
        if next(tokens, None) is not None:
            raise ValueError
        return record
    except (UnicodeDecodeError, StopIteration, ValueError) as error:
        raise PlyValidationError("Malformed PLY ASCII record") from error


def validate_ply(path: Path) -> dict[str, Any]:
    if not path.is_file() or path.stat().st_size == 0:
        raise PlyValidationError(f"PLY output is missing or empty: {path}")
    file_size = path.stat().st_size
    bounds_min = np.full(3, np.inf, dtype=np.float64)
    bounds_max = np.full(3, -np.inf, dtype=np.float64)
    expected_size: int | None = None
    with path.open("rb") as stream:
        file_format, elements, data_offset = _read_header(stream)
        vertex = next(element for element in elements if element["name"] == "vertex")
        names = [prop["name"] for prop in vertex["properties"]]
        endian = "<" if file_format == "binary_little_endian" else ">"
        all_scalar = all(not prop["list"] for element in elements for prop in element["properties"])
        if file_format != "ascii" and all_scalar:
            expected_size = data_offset + sum(
                element["count"] * sum(PLY_TYPES[prop["type"]][1] for prop in element["properties"])
                for element in elements
            )
            if file_size != expected_size:
                label = "truncated" if file_size < expected_size else "has unexpected trailing data"
                raise PlyValidationError(f"PLY binary payload {label}: {file_size} bytes, expected {expected_size}")
        for element in elements:
            properties = element["properties"]
            if file_format != "ascii" and element["name"] == "vertex" and all(not prop["list"] for prop in properties):
                dtype = np.dtype([(prop["name"], endian + PLY_TYPES[prop["type"]][2]) for prop in properties])
                remaining = element["count"]
                while remaining:
                    count = min(remaining, 1_000_000)
                    chunk = np.fromfile(stream, dtype=dtype, count=count)
                    if len(chunk) != count:
                        raise PlyValidationError("PLY binary vertex payload is truncated")
                    xyz = np.column_stack((chunk["x"], chunk["y"], chunk["z"])).astype(np.float64, copy=False)
                    if not np.isfinite(xyz).all():
                        raise PlyValidationError("PLY contains non-finite XYZ coordinates")
                    bounds_min = np.minimum(bounds_min, xyz.min(axis=0))
                    bounds_max = np.maximum(bounds_max, xyz.max(axis=0))
                    remaining -= count
                continue
            for _index in range(element["count"]):
                record = _ascii_record(stream, properties) if file_format == "ascii" else _binary_record(stream, properties, endian)
                if element["name"] == "vertex":
                    try:
                        xyz = [float(record[name]) for name in ("x", "y", "z")]
                    except (KeyError, TypeError, ValueError) as error:
                        raise PlyValidationError("PLY vertex element lacks numeric XYZ values") from error
                    if not all(math.isfinite(value) for value in xyz):
                        raise PlyValidationError("PLY contains non-finite XYZ coordinates")
                    bounds_min = np.minimum(bounds_min, xyz)
                    bounds_max = np.maximum(bounds_max, xyz)
        if file_format == "ascii" and stream.read().strip():
            raise PlyValidationError("PLY ASCII payload has unexpected trailing data")
    return {
        "format": file_format,
        "point_count": vertex["count"],
        "file_size_bytes": file_size,
        "sha256": sha256_file(path),
        "bounds": {"min": bounds_min.tolist(), "max": bounds_max.tolist()},
        "vertex_properties": vertex["properties"],
        "rgb_available": all(name in names for name in ("red", "green", "blue")),
        "normals_available": all(name in names for name in ("nx", "ny", "nz")),
        "expected_file_size_bytes": expected_size,
        "payload_size_validated": expected_size is not None,
        "xyz_finite": True,
    }


def iter_ply_vertex_chunks(
    path: Path,
    *,
    chunk_size: int = 65_536,
) -> Iterator[tuple[np.ndarray, np.ndarray | None]]:
    """Stream PLY vertices as bounded XYZ/RGB chunks.

    Validation remains the responsibility of :func:`validate_ply`. This reader
    intentionally shares the same header and record implementation so preview
    generation does not grow a second PLY parser.
    """
    if chunk_size <= 0:
        raise ValueError("PLY chunk size must be positive")
    with path.open("rb") as stream:
        file_format, elements, _data_offset = _read_header(stream)
        endian = "<" if file_format == "binary_little_endian" else ">"
        for element in elements:
            properties = element["properties"]
            is_vertex = element["name"] == "vertex"
            names = {prop["name"] for prop in properties}
            has_rgb = {"red", "green", "blue"}.issubset(names)
            if file_format != "ascii" and all(not prop["list"] for prop in properties):
                dtype = np.dtype([(prop["name"], endian + PLY_TYPES[prop["type"]][2]) for prop in properties])
                remaining = element["count"]
                while remaining:
                    count = min(remaining, chunk_size)
                    chunk = np.fromfile(stream, dtype=dtype, count=count)
                    if len(chunk) != count:
                        raise PlyValidationError("PLY binary payload is truncated")
                    if is_vertex:
                        xyz = np.column_stack((chunk["x"], chunk["y"], chunk["z"])).astype(np.float64, copy=False)
                        rgb = None
                        if has_rgb:
                            rgb = np.clip(
                                np.column_stack((chunk["red"], chunk["green"], chunk["blue"])),
                                0,
                                255,
                            ).astype(np.uint8, copy=False)
                        yield xyz, rgb
                    remaining -= count
                if is_vertex:
                    return
                continue

            xyz_values: list[tuple[float, float, float]] = []
            rgb_values: list[tuple[int, int, int]] | None = [] if is_vertex and has_rgb else None
            for _index in range(element["count"]):
                record = _ascii_record(stream, properties) if file_format == "ascii" else _binary_record(stream, properties, endian)
                if not is_vertex:
                    continue
                xyz_values.append((float(record["x"]), float(record["y"]), float(record["z"])))
                if rgb_values is not None:
                    rgb_values.append(tuple(max(0, min(255, int(record[name]))) for name in ("red", "green", "blue")))
                if len(xyz_values) == chunk_size:
                    yield np.asarray(xyz_values, dtype=np.float64), (
                        np.asarray(rgb_values, dtype=np.uint8) if rgb_values is not None else None
                    )
                    xyz_values = []
                    if rgb_values is not None:
                        rgb_values = []
            if is_vertex:
                if xyz_values:
                    yield np.asarray(xyz_values, dtype=np.float64), (
                        np.asarray(rgb_values, dtype=np.uint8) if rgb_values is not None else None
                    )
                return
