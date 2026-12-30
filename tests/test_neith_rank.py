import sys
import unittest
from array import array
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'server'))
import neith_rank


class RankTest(unittest.TestCase):
    def test_head(self):
        ids = array('i', range(90000))
        result = neith_rank.reorder(ids, {2, 77777, 80000})
        self.assertEqual(result[:32768], ids[:32768])
        self.assertEqual(list(result[32768:32771]), [77777, 80000, 32768])
        self.assertEqual(sorted(result), list(ids))

    def test_modes(self):
        with patch.object(neith_rank, 'ranking', side_effect=ValueError('unknown')):
            self.assertIsNone(neith_rank.prepare('.', 'auto'))
            with self.assertRaises(ValueError):
                neith_rank.prepare('.', 'ru')
        with patch.object(neith_rank, 'ranking', return_value=b'rank') as generate:
            self.assertIsNone(neith_rank.prepare('.', 'stock'))
            generate.assert_not_called()
            with neith_rank.prepare('.', 'auto') as tmp:
                path = Path(tmp) / 'token_rank.bin'
                self.assertEqual(path.read_bytes(), b'rank')
            self.assertFalse(path.exists())


if __name__ == '__main__':
    unittest.main()
