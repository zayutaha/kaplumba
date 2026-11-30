#!/usr/bin/env python3
"""Experimental independently decodable BF16 block codec.

The format is deliberately standalone: little-endian words in, little-endian
words out. K and V are encoded by separate calls. Normal words use one byte
for sign+mantissa and a zlib-coded delta stream for exponents; zero,
subnormal, infinity and NaN words are escaped as original 16-bit literals.
Blocks that do not beat raw storage after directory, header and 16-byte
alignment overhead are stored raw. CRC32 covers each block's stored payload.

This is a research prototype, not a production KV format or runtime hook.
"""
from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass

MAGIC = b"IKV1"
VERSION = 1
ALIGNMENT = 16
_CONTAINER = struct.Struct("<4sHHIQ")  # magic, version, block words, count, directory offset
_DIRECTORY = struct.Struct("<Q")
_HEADER = struct.Struct("<BBHIII")  # mode, reserved, count, payload bytes, crc32, raw bytes
_RAW = 0
_CODED = 1


class CodecError(ValueError):
    pass


def _align(n: int) -> int:
    return (n + ALIGNMENT - 1) & ~(ALIGNMENT - 1)


def _coded(words: list[int]) -> bytes:
    escapes = bytearray((len(words) + 7) // 8)
    mantissas = bytearray()
    exponents = []
    literals = bytearray()
    for i, word in enumerate(words):
        exponent = (word >> 7) & 0xff
        if exponent in (0, 0xff):
            escapes[i >> 3] |= 1 << (i & 7)
            literals += struct.pack("<H", word)
            continue
        mantissas.append((word >> 8) & 0x80 | (word & 0x7f))
        exponents.append(exponent)
    if exponents:
        base = min(exponents)
        width = max(1, (max(exponents) - base).bit_length())
    else:
        base, width = 0, 1
    packed_exponents = bytearray((len(exponents) * width + 7) // 8)
    bit = 0
    for exponent in exponents:
        code = exponent - base
        for j in range(width):
            if code >> j & 1:
                packed_exponents[(bit + j) >> 3] |= 1 << ((bit + j) & 7)
        bit += width
    return (struct.pack("<IBBHI", len(escapes), width, base, len(literals), len(packed_exponents)) +
            escapes + mantissas + packed_exponents + literals)


def _decode_coded(payload: bytes, count: int) -> list[int]:
    if len(payload) < 12:
        raise CodecError("truncated coded block header")
    bitmap_len, width, base, literal_len, exp_len = struct.unpack_from("<IBBHI", payload)
    expected_bitmap = (count + 7) // 8
    if bitmap_len != expected_bitmap or literal_len % 2 or not 1 <= width <= 8:
        raise CodecError("invalid coded block lengths")
    literals_count = literal_len // 2
    mantissa_count = count - literals_count
    if literals_count > count or not 1 <= width <= 8 or base > 254:
        raise CodecError("coded block exponent or literal count is invalid")
    expected_exp_len = (mantissa_count * width + 7) // 8
    if exp_len != expected_exp_len:
        raise CodecError("coded block exponent byte count mismatch")
    end_bitmap = 12 + bitmap_len
    end_mantissa = end_bitmap + mantissa_count
    end_exp = end_mantissa + exp_len
    end_literal = end_exp + literal_len
    if end_literal != len(payload):
        raise CodecError("coded block payload length mismatch")
    bitmap = payload[12:end_bitmap]
    if sum(bin(byte).count("1") for byte in bitmap) != literals_count:
        raise CodecError("escape bitmap and literal count disagree")
    if count % 8 and bitmap and bitmap[-1] >> (count % 8):
        raise CodecError("escape bitmap has nonzero padding bits")
    mantissas = payload[end_bitmap:end_mantissa]
    exp_stream = payload[end_mantissa:end_exp]
    literal_data = payload[end_exp:end_literal]
    words: list[int] = []
    mi = li = normal_index = 0
    for i in range(count):
        if bitmap[i >> 3] >> (i & 7) & 1:
            words.append(struct.unpack_from("<H", literal_data, li)[0])
            li += 2
            continue
        bit = normal_index * width
        code = 0
        for j in range(width):
            code |= ((exp_stream[(bit + j) >> 3] >> ((bit + j) & 7)) & 1) << j
        exponent = base + code
        if not 1 <= exponent <= 254:
            raise CodecError("decoded exponent outside normal BF16 range")
        low = mantissas[mi]
        mi += 1
        words.append(((low & 0x80) << 8) | (exponent << 7) | (low & 0x7f))
        normal_index += 1
    if mi != len(mantissas) or normal_index != mantissa_count or li != len(literal_data):
        raise CodecError("coded block contains unused or missing values")
    return words


@dataclass(frozen=True)
class Stats:
    raw_bytes: int
    encoded_bytes: int
    block_count: int
    raw_blocks: int
    coded_blocks: int
    decoder_scratch_bytes: int


def encode(raw: bytes, block_words: int = 256) -> tuple[bytes, Stats]:
    if len(raw) % 2:
        raise ValueError("BF16 byte stream must have an even length")
    if block_words < 1 or block_words > 65535:
        raise ValueError("block_words must be in 1..65535")
    count = len(raw) // 2
    blocks = [list(struct.unpack_from(f"<{min(block_words, count-i)}H", raw, i * 2))
              for i in range(0, count, block_words)]
    directory_offset = _CONTAINER.size
    payload_start = _align(directory_offset + len(blocks) * _DIRECTORY.size)
    out = bytearray(_CONTAINER.pack(MAGIC, VERSION, block_words, count, directory_offset))
    offsets_at = len(out)
    out.extend(b"\0" * (len(blocks) * _DIRECTORY.size))
    out.extend(b"\0" * (payload_start - len(out)))
    raw_blocks = coded_blocks = max_scratch = 0
    for i, words in enumerate(blocks):
        literal_raw = struct.pack(f"<{len(words)}H", *words)
        candidate = _coded(words)
        candidate_bytes = _HEADER.size + len(candidate)
        raw_bytes = _HEADER.size + len(literal_raw)
        if _align(candidate_bytes) >= _align(raw_bytes):
            mode, payload = _RAW, literal_raw
            raw_blocks += 1
        else:
            mode, payload = _CODED, candidate
            coded_blocks += 1
        pos = len(out)
        out[offsets_at + i * _DIRECTORY.size: offsets_at + (i + 1) * _DIRECTORY.size] = _DIRECTORY.pack(pos)
        out.extend(_HEADER.pack(mode, 0, len(words), len(payload), zlib.crc32(payload), len(literal_raw)))
        out.extend(payload)
        max_scratch = max(max_scratch, len(words) * 2 + len(candidate))
        out.extend(b"\0" * (_align(len(out)) - len(out)))
    stats = Stats(len(raw), len(out), len(blocks), raw_blocks, coded_blocks,
                  max_scratch + len(blocks) * _DIRECTORY.size)
    return bytes(out), stats


def decode(data: bytes) -> bytes:
    if len(data) < _CONTAINER.size:
        raise CodecError("truncated container header")
    magic, version, block_words, count, directory_offset = _CONTAINER.unpack_from(data)
    if magic != MAGIC or version != VERSION or block_words == 0:
        raise CodecError("unsupported container identity or version")
    blocks = (count + block_words - 1) // block_words
    if directory_offset != _CONTAINER.size or directory_offset + blocks * 8 > len(data):
        raise CodecError("invalid block directory")
    payload_floor = _align(directory_offset + blocks * 8)
    out = bytearray()
    for i in range(blocks):
        pos = _DIRECTORY.unpack_from(data, directory_offset + i * 8)[0]
        expected_count = min(block_words, count - i * block_words)
        if pos < payload_floor or pos + _HEADER.size > len(data):
            raise CodecError(f"block {i}: offset outside container")
        mode, reserved, block_count, payload_len, checksum, raw_len = _HEADER.unpack_from(data, pos)
        start = pos + _HEADER.size
        end = start + payload_len
        if reserved or block_count != expected_count or end > len(data) or raw_len != block_count * 2:
            raise CodecError(f"block {i}: malformed header")
        payload = data[start:end]
        if zlib.crc32(payload) != checksum:
            raise CodecError(f"block {i}: checksum mismatch")
        if mode == _RAW:
            if payload_len != raw_len:
                raise CodecError(f"block {i}: raw byte count mismatch")
            out.extend(payload)
        elif mode == _CODED:
            words = _decode_coded(payload, block_count)
            out.extend(struct.pack(f"<{len(words)}H", *words))
        else:
            raise CodecError(f"block {i}: unknown mode {mode}")
    if len(out) != count * 2:
        raise CodecError("decoded size mismatch")
    return bytes(out)


def decode_block(data: bytes, block_index: int) -> bytes:
    """Decode one directory entry. Scratch is bounded by one codec block."""
    if len(data) < _CONTAINER.size:
        raise CodecError("truncated container header")
    magic, version, block_words, count, directory_offset = _CONTAINER.unpack_from(data)
    if magic != MAGIC or version != VERSION or block_words == 0:
        raise CodecError("unsupported container identity or version")
    block_count = (count + block_words - 1) // block_words
    if not 0 <= block_index < block_count:
        raise CodecError("block index outside container")
    if directory_offset != _CONTAINER.size or directory_offset + block_count * 8 > len(data):
        raise CodecError("invalid block directory")
    pos = _DIRECTORY.unpack_from(data, directory_offset + block_index * 8)[0]
    expected_floor = _align(directory_offset + block_count * 8)
    if pos < expected_floor or pos + _HEADER.size > len(data):
        raise CodecError(f"block {block_index}: offset outside container")
    mode, reserved, n, payload_len, checksum, raw_len = _HEADER.unpack_from(data, pos)
    start, end = pos + _HEADER.size, pos + _HEADER.size + payload_len
    expected_count = min(block_words, count - block_index * block_words)
    if reserved or n != expected_count or end > len(data) or raw_len != n * 2:
        raise CodecError(f"block {block_index}: malformed header")
    payload = data[start:end]
    if zlib.crc32(payload) != checksum:
        raise CodecError(f"block {block_index}: checksum mismatch")
    if mode == _RAW:
        if payload_len != raw_len:
            raise CodecError(f"block {block_index}: raw byte count mismatch")
        return payload
    if mode != _CODED:
        raise CodecError(f"block {block_index}: unknown mode {mode}")
    words = _decode_coded(payload, n)
    return struct.pack(f"<{len(words)}H", *words)


def generated_words(count: int, seed: int = 1, pattern: str = "text") -> bytes:
    """Deterministic synthetic BF16 page data; never reads private conversations."""
    import random
    rng = random.Random(seed)
    # Public, generic test text used only as a deterministic seed source.
    public_text = ("The quick brown fox jumps over the lazy dog. "
                   "A small river crosses the green field at noon. ")
    text_seed = zlib.crc32(public_text.encode())
    rng.seed(seed ^ text_seed)
    words = []
    for i in range(count):
        if pattern == "raw":
            word = rng.randrange(65536)
        elif pattern == "specials":
            word = [0x0000, 0x8000, 0x0001, 0x007f, 0x7f80, 0xff80,
                    0x7fc1, 0xffa5][i % 8]
        else:
            # Text-shaped deterministic fixture: bounded normal exponents,
            # signs and mantissas generated from public generic test data.
            exponent = max(96, min(143, int(rng.gauss(119, 9))))
            word = (rng.randrange(2) << 15) | (exponent << 7) | rng.randrange(128)
        words.append(word)
    return struct.pack(f"<{len(words)}H", *words)
