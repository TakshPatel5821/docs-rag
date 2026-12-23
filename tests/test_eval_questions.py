"""The eval questions must be answerable, and the unnamed ones must stay unnamed."""

import json
import re

import pytest

from eval.run_eval import QUESTION_SETS, ROOT

FILINGS = {
    path.name: path.read_text(encoding="utf-8").lower()
    for path in (ROOT / "data" / "filings").glob("*.txt")
}
UNNAMED = json.loads(QUESTION_SETS["unnamed"].read_text(encoding="utf-8"))
COMPANY_NAMES = ("apple", "microsoft", "jpmorgan", "chase", "bank of america", "bofa", "merrill")


@pytest.mark.parametrize("name", QUESTION_SETS)
def test_expected_terms_exist_in_the_expected_filing(name):
    for item in json.loads(QUESTION_SETS[name].read_text(encoding="utf-8")):
        text = FILINGS[item["expected_source"]]
        assert any(term.lower() in text for term in item["expected_keywords"]), item["question"]


def test_unnamed_questions_do_not_name_the_company():
    names = re.compile(r"\b(" + "|".join(COMPANY_NAMES) + r")\b", re.IGNORECASE)
    for item in UNNAMED:
        assert not names.search(item["question"]), item["question"]


def test_unnamed_questions_have_exactly_one_right_filing():
    for item in UNNAMED:
        for term in item["expected_keywords"]:
            assert [f for f, text in FILINGS.items() if term.lower() in text] == [item["expected_source"]]
