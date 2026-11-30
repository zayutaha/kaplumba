#!/usr/bin/env python3
import random
import struct
import unittest

from codec import CodecError, decode, decode_block, encode, generated_words


class CodecTests(unittest.TestCase):
    def test_byte_exact_random_patterns_and_boundary_sizes(self):
        rng = random.Random(1907)
        for count in (0, 1, 7, 255, 256, 257, 1024):
            words = [rng.randrange(65536) for _ in range(count)]
            raw = struct.pack(f"<{count}H", *words)
            packed, _ = encode(raw, 256)
            self.assertEqual(decode(packed), raw)
            for bi, start in enumerate(range(0, count, 256)):
                self.assertEqual(decode_block(packed, bi), raw[start * 2:min(count, start + 256) * 2])

    def test_sign_subnormal_infinity_and_nan_payload_literals(self):
        words = [0x0000, 0x8000, 0x0001, 0x007f, 0x8001, 0x807f,
                 0x7f80, 0xff80, 0x7fc1, 0x7fff, 0xffa5, 0xffff]
        raw = struct.pack(f"<{len(words)}H", *words)
        packed, stats = encode(raw, 8)
        self.assertEqual(decode(packed), raw)
        self.assertEqual(stats.raw_blocks, 2)  # pathological blocks fall back

    def test_special_literals_round_trip_inside_a_coded_block(self):
        normal = [((i & 1) << 15) | (120 << 7) | (i & 0x7f) for i in range(250)]
        words = normal + [0x0000, 0x8001, 0x007f, 0x7f80, 0x7fc5, 0xffa5]
        raw = struct.pack(f"<{len(words)}H", *words)
        packed, stats = encode(raw, 256)
        self.assertEqual(stats.coded_blocks, 1)
        self.assertEqual(decode(packed), raw)

    def test_coded_and_raw_fallback_are_both_selected(self):
        compressible = generated_words(2048, seed=10)
        packed, stats = encode(compressible, 1024)
        self.assertGreater(stats.coded_blocks, 0)
        self.assertLess(stats.encoded_bytes, stats.raw_bytes)
        raw = generated_words(2048, seed=10, pattern="raw")
        packed_raw, raw_stats = encode(raw, 1024)
        self.assertEqual(raw_stats.raw_blocks, 2)
        self.assertEqual(decode(packed_raw), raw)

    def test_corruption_sabotage_fails_with_diagnostic(self):
        packed, _ = encode(generated_words(1024), 256)
        changed = bytearray(packed)
        # Sabotage the stored CRC; valid payload must be rejected.
        offset = struct.unpack_from("<Q", changed, 20)[0]
        checksum_at = offset + 8
        changed[checksum_at] ^= 0x01
        with self.assertRaisesRegex(CodecError, "checksum mismatch"):
            decode(bytes(changed))

    def test_bad_identity_directory_and_block_index(self):
        packed, _ = encode(generated_words(512), 256)
        with self.assertRaisesRegex(CodecError, "identity"):
            decode(b"bad!" + packed[4:])
        with self.assertRaisesRegex(CodecError, "outside"):
            decode_block(packed, 2)
        changed = bytearray(packed)
        struct.pack_into("<Q", changed, 20, len(changed) + 64)
        with self.assertRaisesRegex(CodecError, "offset outside"):
            decode(bytes(changed))


if __name__ == "__main__":
    unittest.main(verbosity=2)
