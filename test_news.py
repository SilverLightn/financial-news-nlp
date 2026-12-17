import unittest

import pandas as pd

from main import TICKER, leakage_audit, normalize, unique_consistent


def sample(text, labels):
    frame = pd.DataFrame({"text": text, "label": labels})
    frame["normalized"] = frame["text"].map(normalize)
    frame["tickers"] = frame["text"].map(lambda row: frozenset(TICKER.findall(row)))
    return frame


class NewsTests(unittest.TestCase):
    def test_values_do_not_identify_duplicate_headlines(self):
        self.assertEqual(normalize("$ABC up 10.1% https://x.example/a @bot"),
                         normalize("$XYZ up 12.5% https://x.example/b @analyst"))

    def test_inconsistent_labels_are_not_kept(self):
        frame = sample(["Acme beats estimates", "Acme beats estimates", "Costs fall"], [0, 1, 1])
        self.assertEqual(len(unique_consistent(frame)), 1)

    def test_train_overlap_is_excluded_from_evaluation_slice(self):
        train = sample(["$ABC raises earnings guidance for next quarter", "Policy meeting ends"], [1, 2])
        evaluation = sample(["$DEF raises earnings guidance for next quarter",
                             "$XYZ sales stalled throughout the summer"], [1, 0])
        _, slices, diagnostics = leakage_audit(train, evaluation)
        self.assertEqual(diagnostics["exact_overlap"], 1)
        self.assertEqual(slices["deduplicated"].tolist(), [False, True])
        self.assertEqual(slices["unseen_cashtags"].tolist(), [False, True])


if __name__ == "__main__":
    unittest.main()
