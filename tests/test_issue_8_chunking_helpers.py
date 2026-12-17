import unittest

from app.rag.chunking import estimate_token_count, summarize_chunk_stats


class TestChunkingHelpers(unittest.TestCase):
    def test_estimate_token_count_valid_and_invalid_inputs(self):
        self.assertEqual(estimate_token_count(""), 0)
        self.assertEqual(estimate_token_count("   \n\t "), 0)
        self.assertEqual(estimate_token_count(None), 0)
        self.assertEqual(estimate_token_count(123), 0)
        self.assertEqual(estimate_token_count("hello"), 1)
        self.assertEqual(estimate_token_count("one two three four"), 5)
        self.assertEqual(estimate_token_count("  one   two\tthree\nfour five "), 6)

    def test_summarize_chunk_stats_strings_dicts_iterators_and_edge_cases(self):
        empty = {"count": 0, "total_chars": 0, "total_tokens": 0, "max_chars": 0}
        self.assertEqual(summarize_chunk_stats([]), empty)
        self.assertEqual(summarize_chunk_stats(None), empty)
        self.assertEqual(summarize_chunk_stats("bare string"), empty)
        self.assertEqual(summarize_chunk_stats({"text": "single dict"}), empty)
        self.assertEqual(summarize_chunk_stats(["   ", None, 42, {"text": ""}]), empty)

        gen = (
            item
            for item in [
                "alpha beta",
                {"text": "one two three four", "metadata": {"id": 1}},
                "",
                None,
                {"other": "ignored"},
            ]
        )
        stats = summarize_chunk_stats(gen)
        self.assertEqual(
            stats,
            {
                "count": 2,
                "total_chars": len("alpha beta") + len("one two three four"),
                "total_tokens": estimate_token_count("alpha beta") + estimate_token_count("one two three four"),
                "max_chars": len("one two three four"),
            },
        )


if __name__ == "__main__":
    unittest.main()
