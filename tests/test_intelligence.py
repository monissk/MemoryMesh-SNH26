import unittest
from intelligence import is_explicit_change, SemanticIndex

class IntelligenceTests(unittest.TestCase):
    def test_explicit_change_detection(self):
        self.assertTrue(is_explicit_change('We migrated our backend to Python 3.12'))
        self.assertTrue(is_explicit_change('The service was upgraded'))
        self.assertFalse(is_explicit_change('The backend might use Python 3.12'))

    def test_chroma_graceful_fallback(self):
        index = SemanticIndex('./test_chroma_tmp')
        # Chroma may or may not be installed in a developer environment; search must always return a dict.
        self.assertIsInstance(index.search('backend runtime'), dict)

if __name__ == '__main__':
    unittest.main()
