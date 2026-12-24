import unittest

from app.rag.grounding import calculate_evidence_confidence, verify_answer


class GroundingEdges(unittest.TestCase):
    def test_markers_are_not_claims_even_when_out_of_range(self):
        result = verify_answer(
            "[Evidence 2] [Kanit 1] [Evidence 02] [Evidence 0] [Evidence 3]",
            [{"text": ""}, {"text": ""}],
        )
        self.assertEqual(result["citations"], [1, 2])
        self.assertEqual(result["invalid_citations"], [0, 3])
        self.assertEqual(result["unsupported_numbers"], [])
        self.assertEqual(result["question_only_numbers"], [])

    def test_evidence_takes_precedence_and_warnings_keep_first_seen_order(self):
        result = verify_answer(
            "9 8 9 4,5 4,5 7 12:30",
            [{"text": "7"}],
            question="7 and 4.5?",
        )
        self.assertEqual(result["question_only_numbers"], ["4,5"])
        self.assertEqual(result["unsupported_numbers"], ["9", "8", "12:30"])

    def test_single_comma_is_decimal_but_grouped_commas_are_thousands(self):
        result = verify_answer(
            "1.234 1,234 1,234,567 12:30 1.23.45",
            [{"text": "1234 1234567 1230 12345"}],
        )
        self.assertEqual(result["unsupported_numbers"], ["1,234", "12:30", "1.23.45"])

    def test_empty_evidence_does_not_turn_citation_into_numeric_claim(self):
        result = verify_answer("[Evidence 1] 42", [], question="42?")
        self.assertEqual(result["citations"], [])
        self.assertEqual(result["invalid_citations"], [1])
        self.assertEqual(result["unsupported_numbers"], [])
        self.assertEqual(result["question_only_numbers"], ["42"])
        self.assertEqual(calculate_evidence_confidence([], result)["grade"], "INSUFFICIENT")

    def test_missing_verification_preserves_source_count(self):
        result = calculate_evidence_confidence([{"text": "x"}], {})
        self.assertEqual(result["total_source_count"], 1)
        self.assertEqual(result["cited_source_count"], 0)
        self.assertEqual(result["confidence_score"], 0.0)
        self.assertEqual(result["citation_coverage_ratio"], 0.0)
        self.assertEqual(result["grade"], "INSUFFICIENT")
