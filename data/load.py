"""Download the TREC 2021 test data and pick the patients and trials we test on.

Run: uv run python -m data.load
"""

import csv
import hashlib
import json
import random
import shutil
import urllib.request
from pathlib import Path

RAW = Path(__file__).parent / "raw"
REPO = (
    "https://raw.githubusercontent.com/ncbi-nlp/TrialGPT/"
    "1b3242cd50c153a9c324661d4a0bd94fc68a4226/dataset/trec_2021"
)

# file name: (where it comes from, sha256 of the exact version we use)
FILES = {
    "queries.jsonl": (
        f"{REPO}/queries.jsonl",
        "292ef5c4bb3393a800320386a7415e5919c3eaa95b9ae1d1b8ac43a65e51e00c",
    ),
    "qrels.tsv": (
        f"{REPO}/qrels/test.tsv",
        "7d22a83550ec02d1fe506a311b3bcb6d8d438cc491be0000d6a9711e1c05b5f4",
    ),
    "corpus.jsonl": (
        "https://ftp.ncbi.nlm.nih.gov/pub/lu/TrialGPT/trec_2021_corpus.jsonl",
        "01692c847b2da798c57a8e0a74273ec262a7e42ad3f02b4ff5a87a6442462f9c",
    ),
}

FACTS = Path(__file__).parent / "patients.json"
# The only kinds of fact the agent may see. Never name, birth date, town or job.
FIELDS = {"age", "sex", "condition", "symptom", "medicine", "procedure", "test", "lifestyle"}

LABELS = {0: "not relevant", 1: "excluded", 2: "eligible"}
BUILD_SIZE = 20
SEED = 2021


def download(raw: Path = RAW) -> None:
    """Get any missing file, and stop if a file is not the version we expect."""
    raw.mkdir(parents=True, exist_ok=True)
    for name, (url, expected) in FILES.items():
        path = raw / name
        if not path.exists():
            print(f"Downloading {name}")
            partial = path.with_suffix(".part")
            with urllib.request.urlopen(url, timeout=60) as reply, partial.open("wb") as out:
                shutil.copyfileobj(reply, out)
            partial.rename(path)
        with path.open("rb") as file:
            actual = hashlib.file_digest(file, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"{path} is not the expected version. Delete it and run again.")


def load_patients(raw: Path = RAW) -> dict[str, str]:
    """Return {patient ID: story}."""
    with (raw / "queries.jsonl").open(encoding="utf-8") as file:
        return {row["_id"]: row["text"] for row in map(json.loads, file)}


def load_labels(raw: Path = RAW) -> dict[str, dict[str, int]]:
    """Return {patient ID: {trial ID: 0, 1 or 2}}."""
    labels: dict[str, dict[str, int]] = {}
    with (raw / "qrels.tsv").open(encoding="utf-8") as file:
        for row in csv.DictReader(file, delimiter="\t"):
            labels.setdefault(row["query-id"], {})[row["corpus-id"]] = int(row["score"])
    return labels


def load_trials(raw: Path = RAW) -> dict[str, dict[str, str]]:
    """Return {trial ID: title, summary, inclusion rules and exclusion rules}."""
    trials = {}
    with (raw / "corpus.jsonl").open(encoding="utf-8") as file:
        for row in map(json.loads, file):
            info = row["metadata"]
            trials[row["_id"]] = {
                "id": row["_id"],
                "title": info["brief_title"],
                "summary": info["brief_summary"],
                "inclusion": info["inclusion_criteria"],
                "exclusion": info["exclusion_criteria"],
            }
    return trials


def load_facts(path: Path = FACTS) -> dict[str, list[dict[str, str]]]:
    """Return {patient ID: facts} for the 20 build patients."""
    facts: dict[str, list[dict[str, str]]] = json.loads(path.read_text(encoding="utf-8"))
    return facts


def find_bad_facts(facts: dict[str, list[dict[str, str]]], stories: dict[str, str]) -> list[str]:
    """List every fact with a field we do not allow or a quote that is not in the story."""
    return [
        f"{patient_id} {fact['id']}"
        for patient_id, patient_facts in facts.items()
        for fact in patient_facts
        if fact["field"] not in FIELDS or fact["quote"] not in stories[patient_id]
    ]


def split_patients(patient_ids: list[str]) -> tuple[list[str], list[str]]:
    """Split into 20 patients to build with and the rest to check with."""
    build = random.Random(SEED).sample(sorted(patient_ids), BUILD_SIZE)
    return sorted(build), sorted(set(patient_ids) - set(build))


def choose_pairs(
    patient_ids: list[str],
    labels: dict[str, dict[str, int]],
    trials: dict[str, dict[str, str]],
) -> list[tuple[str, str, int]]:
    """Pick one trial per label for each patient: (patient ID, trial ID, label)."""
    pairs = []
    for patient_id in patient_ids:
        for label in sorted(LABELS, reverse=True):
            options = sorted(
                trial_id
                for trial_id, value in labels[patient_id].items()
                if value == label and trial_id in trials and trials[trial_id]["inclusion"].strip()
            )
            if options:
                # Seeding per patient and label keeps each choice stable on its own.
                pick = random.Random(f"{SEED}-{patient_id}-{label}").choice(options)
                pairs.append((patient_id, pick, label))
    return pairs


def main() -> None:
    download()
    patients, labels, trials = load_patients(), load_labels(), load_trials()
    build, check = split_patients(list(patients))
    for name, ids in (("build", build), ("check", check)):
        pairs = choose_pairs(ids, labels, trials)
        counts = {text: sum(p[2] == label for p in pairs) for label, text in LABELS.items()}
        print(f"{name}: {len(ids)} patients, {len(pairs)} pairs {counts}")
    print(f"trials to search: {len(trials)}")

    facts = load_facts()
    bad = find_bad_facts(facts, patients)
    if bad or set(facts) != set(build):
        raise ValueError(f"patients.json does not match the stories: {bad}")
    print(f"facts: {sum(map(len, facts.values()))}, and every quote is in its story")


if __name__ == "__main__":
    main()
