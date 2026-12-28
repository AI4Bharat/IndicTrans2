import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from normalize_regex import (
    EMAIL_PATTERN, NUMERAL_PATTERN, OTHER_PATTERN, URL_PATTERN, normalize,
)
sys.path.pop(0)


PATTERNS = [EMAIL_PATTERN, URL_PATTERN, NUMERAL_PATTERN, OTHER_PATTERN]


class NormalizeRegexTest(unittest.TestCase):
    def test_protected_spans_are_not_tagged_again(self):
        for value in ("a@example.com", "https://example.com/12-34"):
            with self.subTest(value=value):
                src, tgt = normalize(f"देखें {value}", f"See {value}", PATTERNS)
                self.assertEqual(src.strip(), f"देखें <dnt> {value} </dnt>")
                self.assertEqual(tgt.strip(), f"See <dnt> {value} </dnt>")

    def test_shared_handle_does_not_split_longer_handle(self):
        src, tgt = normalize("#राम और #रामायण", "#राम and #राम", PATTERNS)
        self.assertEqual(src.strip(), "<dnt> #राम </dnt> और #रामायण")
        self.assertEqual(tgt.strip(), "<dnt> #राम </dnt> and <dnt> #राम </dnt>")

    def test_standalone_domain_and_email_are_both_protected(self):
        line = "a@example.com example.com"
        expected = "<dnt> a@example.com </dnt> <dnt> example.com </dnt>"
        for result in normalize(line, line, PATTERNS):
            self.assertEqual(result.strip(), expected)
