import json
from pathlib import Path

import pytest

from data import load


def make_trial(trial_id: str, inclusion: str = "Adults") -> dict[str, str]:
    return {"id": trial_id, "title": "", "summary": "", "inclusion": inclusion, "exclusion": ""}


def test_loads_the_three_file_formats(tmp_path: Path) -> None:
    info = {
        "brief_title": "Title",
        "brief_summary": "Summary",
        "inclusion_criteria": "Adults",
        "exclusion_criteria": "Pregnancy",
    }
    (tmp_path / "queries.jsonl").write_text(json.dumps({"_id": "p1", "text": "A story"}) + "\n")
    (tmp_path / "qrels.tsv").write_text("query-id\tcorpus-id\tscore\np1\tNCT1\t2\n")
    (tmp_path / "corpus.jsonl").write_text(json.dumps({"_id": "NCT1", "metadata": info}) + "\n")

    assert load.load_patients(tmp_path) == {"p1": "A story"}
    assert load.load_labels(tmp_path) == {"p1": {"NCT1": 2}}
    assert load.load_trials(tmp_path)["NCT1"]["exclusion"] == "Pregnancy"


def test_split_is_repeatable_and_does_not_overlap() -> None:
    ids = [f"p{n}" for n in range(75)]

    build, check = load.split_patients(ids)

    assert (len(build), len(check)) == (20, 55)
    assert not set(build) & set(check)
    assert load.split_patients(ids[::-1]) == (build, check)


def test_picks_one_trial_per_label_and_skips_unusable_trials() -> None:
    labels = {"p1": {"NCT0": 0, "NCT1": 1, "NCT2": 2, "NO_RULES": 2, "NO_TEXT": 2}}
    trials = {i: make_trial(i) for i in ("NCT0", "NCT1", "NCT2")}
    trials["NO_RULES"] = make_trial("NO_RULES", inclusion=" ")

    pairs = load.choose_pairs(["p1"], labels, trials)

    assert pairs == [("p1", "NCT2", 2), ("p1", "NCT1", 1), ("p1", "NCT0", 0)]


def test_finds_invented_quotes_and_fields_that_are_not_allowed() -> None:
    good = {"id": "f1", "field": "age", "value": "58 years", "quote": "58-year-old"}
    invented = {"id": "f2", "field": "medicine", "value": "insulin", "quote": "takes insulin"}
    private = {"id": "f3", "field": "town", "value": "Leeds", "quote": "Leeds"}

    bad = load.find_bad_facts({"p1": [good, invented, private]}, {"p1": "A 58-year-old in Leeds"})

    assert bad == ["p1 f2", "p1 f3"]


def test_refuses_a_file_that_is_not_the_expected_version(tmp_path: Path) -> None:
    for name in load.FILES:
        (tmp_path / name).write_text("changed")

    with pytest.raises(ValueError, match="not the expected version"):
        load.download(tmp_path)


def test_saved_facts_cover_20_patients_with_allowed_fields() -> None:
    facts = load.load_facts()

    assert len(facts) == 20
    for patient_facts in facts.values():
        fields = [fact["field"] for fact in patient_facts]
        assert set(fields) <= load.FIELDS
        assert fields.count("age") == fields.count("sex") == 1
        assert len({fact["id"] for fact in patient_facts}) == len(patient_facts)
