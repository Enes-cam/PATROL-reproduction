import random
import unittest

from tournament_uniform_experiment import (
    bit_id,
    pack_bits,
    uniform_crossover,
    unique_population,
    unpack_bits,
    word_count,
    word_id,
)


class PackedRepresentationTests(unittest.TestCase):
    def test_33_bits_use_two_words_and_round_trip(self):
        bits = tuple((index % 3) == 0 for index in range(33))
        packed = pack_bits(bits)
        self.assertEqual(word_count(33), 2)
        self.assertEqual(len(packed), 2)
        self.assertEqual(unpack_bits(packed, 33), tuple(map(int, bits)))

    def test_shift_and_mask_indexing(self):
        self.assertEqual((word_id(0), bit_id(0)), (0, 0))
        self.assertEqual((word_id(31), bit_id(31)), (0, 31))
        self.assertEqual((word_id(32), bit_id(32)), (1, 0))
        self.assertEqual((word_id(45), bit_id(45)), (1, 13))

    def test_unique_population_has_no_duplicates(self):
        population, _rejections = unique_population(12, 100, random.Random(42))
        self.assertEqual(len(population), 100)
        self.assertEqual(len(set(population)), 100)

    def test_uniform_child_uses_only_parent_bits(self):
        left = pack_bits([0, 1] * 17)
        right = pack_bits([1, 0] * 17)
        child, _mask = uniform_crossover(left, right, 34, random.Random(7))
        lbits = unpack_bits(left, 34)
        rbits = unpack_bits(right, 34)
        cbits = unpack_bits(child, 34)
        self.assertTrue(all(c in (a, b) for a, b, c in zip(lbits, rbits, cbits)))


if __name__ == "__main__":
    unittest.main()
