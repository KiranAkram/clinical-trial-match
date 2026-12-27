"""Download the TREC 2021 test data and pick the patients and trials we test on.

Run: uv run python -m data.load
"""

import csv
import hashlib
import json
import random
import shutil
import textwrap
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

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
}

# All trials on ClinicalTrials.gov on 27 April 2021: the version the doctors judged (1.8 GB).
ZIP_URL = "https://www.trec-cds.org/2021_data/ClinicalTrials.2021-04-27.{}"
ZIPS = {
    name: (ZIP_URL.format(name), sha256)
    for name, sha256 in {
        "part1.zip": "4caa9579290adaa974efae6f5be170c8964c0fb5d110c1bdb935b331d0bf3ec2",
        "part2.zip": "6f4800b0c9e57af5bcef039c2d0661b2c5e844bb5025f959d7a940c03c2d902d",
        "part3.zip": "1190a5bd629d011dc7011b42b92f94cb7ec0ec21522bafb7701aaee826a42fce",
        "part4.zip": "d10ecad6993dea01e9f581e0104cdff6cd8120d0bc851de87d088cf799a7dd98",
        "part5.zip": "17c773184de8fea9cfcac5cd0cca45c816f4c4ac7568d35d7b0873f63bfc1602",
    }.items()
}

FACTS = Path(__file__).parent / "patients.json"
# The only kinds of fact the agent may see. Never name, birth date, town or job.
FIELDS = {"age", "sex", "condition", "symptom", "medicine", "procedure", "test", "lifestyle"}

LABELS = {0: "not relevant", 1: "excluded", 2: "eligible"}
BUILD_SIZE = 20
SEED = 2021


def download(files: dict[str, tuple[str, str]], folder: Path) -> None:
    """Get any missing file, and stop if a file is not the version we expect."""
    folder.mkdir(parents=True, exist_ok=True)

    def get(name: str) -> None:
        url, expected = files[name]
        path = folder / name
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

    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(get, files))


def read_trial(xml: bytes) -> dict[str, Any]:
    """Turn one official trial record into the parts we need."""
    root = ET.fromstring(xml)

    def block(path: str) -> str:
        # Keep line breaks, bullets and indents: they show where each rule starts.
        text = (root.findtext(path) or "").replace("\r", "").strip("\n")
        return textwrap.dedent(text).strip()

    def line(path: str) -> str:
        return " ".join((root.findtext(path) or "").split())

    return {
        "id": line("id_info/nct_id"),
        "title": line("brief_title"),
        "summary": " ".join(block("brief_summary/textblock").split()),
        "conditions": [item.text or "" for item in root.findall("condition")],
        "criteria": block("eligibility/criteria/textblock"),
        "population": " ".join(block("eligibility/study_pop/textblock").split()),
        "min_age": line("eligibility/minimum_age"),
        "max_age": line("eligibility/maximum_age"),
        "sex": line("eligibility/gender"),
        "healthy_volunteers": line("eligibility/healthy_volunteers"),
    }


def build_trials(zip_paths: list[Path], trial_ids: set[str], out: Path) -> None:
    """Read the trials we need straight from the zip files and save them as one small file."""
    trials = []
    for path in zip_paths:
        with zipfile.ZipFile(path) as archive:
            for name in archive.namelist():
                if name.endswith(".xml") and Path(name).stem in trial_ids:
                    trials.append(read_trial(archive.read(name)))
    missing = trial_ids - {trial["id"] for trial in trials}
    if missing:
        raise ValueError(f"{len(missing)} trials are not in the zip files: {sorted(missing)[:5]}")
    partial = out.with_suffix(".part")
    with partial.open("w", encoding="utf-8") as file:
        for trial in sorted(trials, key=lambda trial: trial["id"]):
            file.write(json.dumps(trial, ensure_ascii=False) + "\n")
    partial.rename(out)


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


def load_trials(raw: Path = RAW) -> dict[str, dict[str, Any]]:
    """Return {trial ID: trial}, using the parts listed in read_trial."""
    with (raw / "trials.jsonl").open(encoding="utf-8") as file:
        return {trial["id"]: trial for trial in map(json.loads, file)}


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
    trials: dict[str, dict[str, Any]],
) -> list[tuple[str, str, int]]:
    """Pick one trial per label for each patient: (patient ID, trial ID, label)."""
    pairs = []
    for patient_id in patient_ids:
        for label in sorted(LABELS, reverse=True):
            options = sorted(
                trial_id
                for trial_id, value in labels[patient_id].items()
                if value == label and trial_id in trials and trials[trial_id]["criteria"]
            )
            if options:
                # Seeding per patient and label keeps each choice stable on its own.
                pick = random.Random(f"{SEED}-{patient_id}-{label}").choice(options)
                pairs.append((patient_id, pick, label))
    return pairs


def main() -> None:
    download(FILES, RAW)
    patients, labels = load_patients(), load_labels()
    if not (RAW / "trials.jsonl").exists():
        download(ZIPS, RAW / "zips")
        judged = {trial_id for trials in labels.values() for trial_id in trials}
        build_trials([RAW / "zips" / name for name in ZIPS], judged, RAW / "trials.jsonl")
    trials = load_trials()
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
