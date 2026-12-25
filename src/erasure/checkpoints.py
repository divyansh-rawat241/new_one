"""Immutable node-shard fragment codec, hashing, and serialization helpers."""

from __future__ import annotations

import hashlib
import struct

import numpy as np

from erasure.types import CODEC_VERSION, NodeState

# Fragment binary format v1:
#   header: <IIII (codec_version, shard_id, node_count, memory_dim) = 16 bytes
#   memories: float32 array of shape (node_count, memory_dim) C-contiguous
#   timestamps: float64 array of shape (node_count,) C-contiguous
_HEADER_STRUCT = struct.Struct("<IIII")


def encode_shard(
    shard_id: int,
    memories: np.ndarray,
    timestamps: np.ndarray,
    *,
    codec_version: int = CODEC_VERSION,
) -> bytes:
    """Serialize a contiguous slice of node memories and timestamps."""
    mem = np.ascontiguousarray(memories, dtype=np.float32)
    ts = np.ascontiguousarray(timestamps, dtype=np.float64)
    if mem.ndim != 2:
        raise ValueError(f"Expected 2D memories array, got shape {mem.shape}")
    if ts.ndim != 1 or ts.shape[0] != mem.shape[0]:
        raise ValueError(f"Timestamps shape {ts.shape} incompatible with memories {mem.shape}")
    header = _HEADER_STRUCT.pack(codec_version, shard_id, mem.shape[0], mem.shape[1])
    return header + mem.tobytes() + ts.tobytes()


def decode_shard(
    blob: bytes,
    *,
    expected_shard_id: int | None = None,
    expected_memory_dim: int | None = None,
    expected_codec_version: int = CODEC_VERSION,
) -> tuple[np.ndarray, np.ndarray]:
    """Deserialize a shard fragment and validate its header."""
    if len(blob) < _HEADER_STRUCT.size:
        raise ValueError("Truncated fragment blob")
    codec_version, shard_id, node_count, memory_dim = _HEADER_STRUCT.unpack_from(blob, 0)
    if codec_version != expected_codec_version:
        raise ValueError(f"Codec version mismatch: {codec_version} != {expected_codec_version}")
    if expected_shard_id is not None and shard_id != expected_shard_id:
        raise ValueError(f"Shard ID mismatch: {shard_id} != {expected_shard_id}")
    if expected_memory_dim is not None and memory_dim != expected_memory_dim:
        raise ValueError(f"Memory dim mismatch: {memory_dim} != {expected_memory_dim}")

    mem_bytes = node_count * memory_dim * 4
    ts_bytes = node_count * 8
    expected_len = _HEADER_STRUCT.size + mem_bytes + ts_bytes
    if len(blob) != expected_len:
        raise ValueError(f"Fragment length mismatch: {len(blob)} != {expected_len}")

    offset = _HEADER_STRUCT.size
    mem = np.frombuffer(blob, dtype=np.float32, count=node_count * memory_dim, offset=offset)
    mem = np.array(mem.reshape(node_count, memory_dim), dtype=np.float32, copy=True)
    offset += mem_bytes
    ts = np.frombuffer(blob, dtype=np.float64, count=node_count, offset=offset)
    ts = np.array(ts, dtype=np.float64, copy=True)
    return mem, ts


def fragment_content_hash(shard_id: int, blob: bytes, codec_version: int = CODEC_VERSION) -> str:
    """Deterministic content hash for copy-on-write shard deduplication."""
    h = hashlib.sha256()
    h.update(struct.pack("<II", codec_version, shard_id))
    h.update(blob)
    return h.hexdigest()


def encode_node_state(state: NodeState) -> bytes:
    """Encode a single NodeState (used by dense rolling journal)."""
    mem = np.ascontiguousarray(state.memory, dtype=np.float32)
    return struct.pack("<d", float(state.last_timestamp)) + mem.tobytes()


def decode_node_state(blob: bytes, memory_dim: int) -> NodeState:
    """Decode a single NodeState from dense rolling journal bytes."""
    expected = 8 + memory_dim * 4
    if len(blob) != expected:
        raise ValueError(f"NodeState blob length mismatch: {len(blob)} != {expected}")
    (ts,) = struct.unpack_from("<d", blob, 0)
    mem = np.frombuffer(blob, dtype=np.float32, count=memory_dim, offset=8)
    return NodeState(memory=np.array(mem, dtype=np.float32, copy=True), last_timestamp=float(ts))


def estimate_full_snapshot_bytes(
    num_nodes: int,
    memory_dim: int,
    shard_size: int,
) -> tuple[int, int, int]:
    """Return (fragment_bytes, manifest_bytes, total_bytes) for one unshared snapshot."""
    num_shards = (num_nodes + shard_size - 1) // shard_size
    frag_bytes = 0
    for sid in range(num_shards):
        start = sid * shard_size
        count = min(num_nodes, start + shard_size) - start
        frag_bytes += _HEADER_STRUCT.size + count * (memory_dim * 4 + 8)
    manifest_bytes = 48 + num_shards * 16
    return frag_bytes, manifest_bytes, frag_bytes + manifest_bytes
