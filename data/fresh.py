"""Our own test cases: trials too new for the model to have seen, with made-up patients.

Each entry in data/fresh/cases.json becomes two cases:
- "fits": no rule fails
- "changed": the same patient with one fact changed, so exactly one rule fails

Run: uv run python -m data.fresh
"""

import copy
import json
import re
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from data.load import FIELDS

FRESH = Path(__file__).parent / "fresh"
API = "https://clinicaltrials.gov/api/v2/studies"
# gpt-6-luna's knowledge ends here, according to OpenAI's model page (checked 27 December 2026).
MODEL_CUTOFF = "2026-05-18"
ANSWERS = {"met", "not met", "unknown"}


def convert(study: dict[str, Any]) -> dict[str, Any]:
    """Turn a ClinicalTrials.gov API record into the same shape as load.read_trial."""
    parts = study["protocolSection"]
    rules = parts.get("eligibilityModule", {})
    volunteers = {True: "Accepts Healthy Volunteers", False: "No", None: ""}
    criteria = rules.get("eligibilityCriteria", "")
    for escaped, plain in (("\\>", ">"), ("\\<", "<"), ("\\&", "&")):
        criteria = criteria.replace(escaped, plain)
    return {
        "id": parts["identificationModule"]["nctId"],
        "title": parts["identificationModule"]["briefTitle"],
        "summary": " ".join(parts.get("descriptionModule", {}).get("briefSummary", "").split()),
        "conditions": parts.get("conditionsModule", {}).get("conditions", []),
        "criteria": criteria.strip(),
        "population": " ".join(rules.get("studyPopulation", "").split()),
        "min_age": rules.get("minimumAge", "N/A"),
        "max_age": rules.get("maximumAge", "N/A"),
        "sex": rules.get("sex", "").title(),
        "healthy_volunteers": volunteers[rules.get("healthyVolunteers")],
        "first_posted": parts["statusModule"]["studyFirstPostDateStruct"]["date"],
    }


def fetch(trial_ids: list[str]) -> list[dict[str, Any]]:
    """Get current trials from ClinicalTrials.gov."""
    query = urllib.parse.urlencode({"filter.ids": ",".join(trial_ids), "pageSize": 100})
    with urllib.request.urlopen(f"{API}?{query}", timeout=30) as reply:
        return [convert(study) for study in json.load(reply)["studies"]]


def age_rule(trial: dict[str, Any]) -> str:
    """The official age limits, written as a rule."""
    return f"Age {trial['min_age']} to {trial['max_age']}"


def sex_rule(trial: dict[str, Any]) -> str:
    """The official sex limit, written as a rule."""
    return f"Sex: {trial['sex']}"


def rule_lines(criteria: str) -> list[str]:
    """Return each bullet or numbered line, except headings with their own list underneath."""
    lines = [line for line in criteria.splitlines() if line.strip()]
    found = []
    for line, below in zip(lines, [*lines[1:], ""], strict=True):
        is_heading = len(below) - len(below.lstrip()) > len(line) - len(line.lstrip())
        if re.match(r"\s*([*•-]|\d+\.)\s", line) and not is_heading:
            found.append(line.strip())
    return found


def make_cases(entry: dict[str, Any]) -> list[dict[str, Any]]:
    """Turn one entry into its "fits" case and its "changed" case."""
    change = entry["change"]
    cases = []
    for kind in ("fits", "changed"):
        facts = copy.deepcopy(entry["facts"])
        answers = {rule: answer for rule, answer, _ in entry["rules"]}
        if kind == "changed":
            next(fact for fact in facts if fact["id"] == change["fact"])["value"] = change["value"]
            answers[change["rule"]] = "not met"
        cases.append(
            {
                "id": f"{entry['id']}-{kind}",
                "trial_id": entry["trial_id"],
                "facts": facts,
                "answers": answers,
                "result": "likely not a match" if "not met" in answers.values() else "discuss",
            }
        )
    return cases


def find_problems(entry: dict[str, Any], trial: dict[str, Any]) -> list[str]:
    """Check one entry against its trial, so a mistake in our answer sheet is caught early."""
    problems = []
    fact_ids = {fact["id"] for fact in entry["facts"]}
    answers = {rule: answer for rule, answer, _ in entry["rules"]}
    if trial["first_posted"] <= MODEL_CUTOFF:
        problems.append("the model may have seen this trial")
    for rule, answer, used in entry["rules"]:
        if rule not in trial["criteria"] and rule not in (age_rule(trial), sex_rule(trial)):
            problems.append(f"rule is not in the trial: {rule}")
        if answer not in ANSWERS or (answer == "unknown") != (not used):
            problems.append(f"only unknown answers may have no fact: {rule}")
        if not set(used) <= fact_ids:
            problems.append(f"fact does not exist: {rule}")
    problems += [
        f"rule has no answer: {line}"
        for line in rule_lines(trial["criteria"])
        if not any(rule in line for rule in answers)
    ]
    judged = {fact for _, _, used in entry["rules"] for fact in used}
    limited = {
        "age": (trial["min_age"], trial["max_age"]) != ("N/A", "N/A"),
        "sex": trial["sex"] != "All",
    }
    problems += [
        f"official {fact['field']} limit has no answer"
        for fact in entry["facts"]
        if limited.get(fact["field"]) and fact["id"] not in judged
    ]
    if len(answers) != len(entry["rules"]):
        problems.append("the same rule is listed twice")
    problems += [f"field not allowed: {f['field']}" for f in entry["facts"] if f["field"] not in FIELDS]
    if "not met" in answers.values():
        problems.append("the first patient must not fail any rule")
    affected = [rule for rule, _, used in entry["rules"] if entry["change"]["fact"] in used]
    if affected != [entry["change"]["rule"]]:
        problems.append(f"the changed fact must affect exactly one rule, not {affected}")
    return problems


def load_entries(folder: Path = FRESH) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = json.loads((folder / "cases.json").read_text(encoding="utf-8"))
    return entries


def load_trials(folder: Path = FRESH) -> dict[str, dict[str, Any]]:
    """Return {trial ID: trial}. We keep our own copy, because live trials can change."""
    trials = json.loads((folder / "trials.json").read_text(encoding="utf-8"))
    return {trial["id"]: trial for trial in trials}


def main() -> None:
    entries = load_entries()
    saved = load_trials() if (FRESH / "trials.json").exists() else {}
    needed = [entry["trial_id"] for entry in entries if entry["trial_id"] not in saved]
    if needed:
        saved |= {trial["id"]: trial for trial in fetch(needed)}
        text = json.dumps(list(saved.values()), ensure_ascii=False, indent=1)
        (FRESH / "trials.json").write_text(text, encoding="utf-8")
    problems = [
        f"{entry['id']}: {problem}"
        for entry in entries
        for problem in find_problems(entry, saved[entry["trial_id"]])
    ]
    if problems:
        raise ValueError("\n".join(problems))
    print(f"{len(entries)} trials, {sum(len(make_cases(entry)) for entry in entries)} cases, all checked")


if __name__ == "__main__":
    main()
