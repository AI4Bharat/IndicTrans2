import unittest

from inference.indic_num_map import INDIC_NUM_MAP as inference_map
from inference.normalize_regex_inference import normalize_indic_numerals
from scripts.indic_num_map import INDIC_NUM_MAP as training_map


class IndicNumeralTest(unittest.TestCase):
    def test_decimal_digits(self):
        for digits in (
            "0123456789",  # ASCII
            "٠١٢٣٤٥٦٧٨٩",  # Arabic-Indic
            "۰۱۲۳۴۵۶۷۸۹",  # Extended Arabic-Indic
            "०१२३४५६७८९",  # Devanagari
            "০১২৩৪৫৬৭৮৯",  # Bengali
            "੦੧੨੩੪੫੬੭੮੯",  # Gurmukhi
            "૦૧૨૩૪૫૬૭૮૯",  # Gujarati
            "୦୧୨୩୪୫୬୭୮୯",  # Odia
            "௦௧௨௩௪௫௬௭௮௯",  # Tamil
            "౦౧౨౩౪౫౬౭౮౯",  # Telugu
            "೦೧೨೩೪೫೬೭೮೯",  # Kannada
            "൦൧൨൩൪൫൬൭൮൯",  # Malayalam
            "᱐᱑᱒᱓᱔᱕᱖᱗᱘᱙",  # Ol Chiki
            "꯰꯱꯲꯳꯴꯵꯶꯷꯸꯹",  # Meetei Mayek
        ):
            with self.subTest(digits=digits):
                self.assertEqual(normalize_indic_numerals(digits), "0123456789")

    def test_mixed_text_preserves_non_digits(self):
        text = "कुल ₹౨౦౨౬.௫௦ / ൨൦൨൬ / ١٢٣ / ½"
        self.assertEqual(normalize_indic_numerals(text), "कुल ₹2026.50 / 2026 / 123 / ½")

    def test_training_and_inference_agree(self):
        self.assertEqual(training_map, inference_map)


if __name__ == "__main__":
    unittest.main()
