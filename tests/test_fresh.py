import copy
from typing import Any

from data import fresh

TRIAL: dict[str, Any] = {
    "criteria": "Inclusion Criteria:\n\n* Has asthma\n\nExclusion Criteria:\n\n* Smokers",
    "min_age": "18 Years",
    "max_age": "65 Years",
    "sex": "All",
    "first_posted": "2026-12-01",
}
ENTRY: dict[str, Any] = {
    "id": "new-00",
    "trial_id": "NCT1",
    "facts": [
        {"id": "f1", "field": "age", "value": "40 years"},
        {"id": "f2", "field": "lifestyle", "value": "has never smoked"},
    ],
    "rules": [
        ["Age 18 Years to 65 Years", "met", ["f1"]],
        ["Has asthma", "unknown", []],
        ["Smokers", "met", ["f2"]],
    ],
    "change": {"fact": "f2", "value": "smokes daily", "rule": "Smokers"},
}


def test_makes_two_cases_that_differ_by_one_fact_and_one_answer() -> None:
    fits, changed = fresh.make_cases(ENTRY)

    assert (fits["result"], changed["result"]) == ("discuss", "likely not a match")
    assert fits["facts"][0] == changed["facts"][0]
    assert changed["facts"][1]["value"] == "smokes daily"
    assert [r for r in fits["answers"] if fits["answers"][r] != changed["answers"][r]] == ["Smokers"]


def test_a_correct_entry_has_no_problems() -> None:
    assert fresh.find_problems(ENTRY, TRIAL) == []


def test_finds_mistakes_in_the_answer_sheet() -> None:
    entry = copy.deepcopy(ENTRY)
    entry["rules"].append(["Likes pizza", "met", ["f2"]])

    problems = fresh.find_problems(entry, TRIAL | {"first_posted": "2021-04-27"})

    assert problems == [
        "the model may have seen this trial",
        "rule is not in the trial: Likes pizza",
        "the changed fact must affect exactly one rule, not ['Smokers', 'Likes pizza']",
    ]


def test_finds_a_rule_with_no_answer() -> None:
    criteria = TRIAL["criteria"] + "\n* Gut problems\n\n  * Recent surgery"

    problems = fresh.find_problems(ENTRY, TRIAL | {"criteria": criteria})

    assert problems == ["rule has no answer: * Recent surgery"]


def test_finds_an_age_limit_with_no_answer() -> None:
    entry = copy.deepcopy(ENTRY)
    entry["rules"] = entry["rules"][1:]

    assert fresh.find_problems(entry, TRIAL) == ["official age limit has no answer"]


def test_converts_a_live_trial() -> None:
    study = {
        "protocolSection": {
            "identificationModule": {"nctId": "NCT1", "briefTitle": "Title"},
            "statusModule": {"studyFirstPostDateStruct": {"date": "2026-12-01"}},
            "eligibilityModule": {
                "eligibilityCriteria": "* BMI \\> 30",
                "sex": "ALL",
                "minimumAge": "18 Years",
                "healthyVolunteers": False,
            },
        }
    }

    trial = fresh.convert(study)

    assert (trial["criteria"], trial["sex"], trial["max_age"]) == ("* BMI > 30", "All", "N/A")
