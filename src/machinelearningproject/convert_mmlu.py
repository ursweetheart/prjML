"""Convert the MMLU test set (Hendrycks et al., 2021) into the English benchmark file data/processed/mmlu.jsonl.

Download once (about 166 MB), then run:
    curl -L -o data/raw/mmlu/data.tar https://people.eecs.berkeley.edu/~hendrycks/data.tar
    python -m machinelearningproject.convert_mmlu

The CSV files are read straight from the archive, so nothing needs to be extracted. Records use the same schema as
vnhsge.jsonl, plus `language` ("en") and `category` (the four MMLU groups). Only the standard library is used.
"""

import collections
import csv
import hashlib
import io
import json
import os
import random
import re
import sys
import tarfile
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TAR = ROOT / "data/raw/mmlu/data.tar"
OUT = ROOT / "data/processed/mmlu.jsonl"
DROPPED = ROOT / "data/processed/mmlu_dropped.jsonl"
SOURCE_URL = "https://people.eecs.berkeley.edu/~hendrycks/data.tar"
SEED = 0
CALIBRATION_FRACTION = 0.5
YEAR = "unknown (≤2020)"  # the README: "questions are in reference to human knowledge as of January 1st, 2020"
LETTERS = "ABCD"

# The four groups of the MMLU paper (same as lm-eval's mmlu_stem / humanities / social_sciences / other).
CATEGORIES = {
    "stem": """abstract_algebra anatomy astronomy college_biology college_chemistry college_computer_science
        college_mathematics college_physics computer_security conceptual_physics electrical_engineering
        elementary_mathematics high_school_biology high_school_chemistry high_school_computer_science
        high_school_mathematics high_school_physics high_school_statistics machine_learning""",
    "humanities": """formal_logic high_school_european_history high_school_us_history high_school_world_history
        international_law jurisprudence logical_fallacies moral_disputes moral_scenarios philosophy prehistory
        professional_law world_religions""",
    "social_sciences": """econometrics high_school_geography high_school_government_and_politics
        high_school_macroeconomics high_school_microeconomics high_school_psychology human_sexuality
        professional_psychology public_relations security_studies sociology us_foreign_policy""",
    "other": """business_ethics clinical_knowledge college_medicine global_facts human_aging management marketing
        medical_genetics miscellaneous nutrition professional_accounting professional_medicine virology""",
}
CATEGORY_OF = {s: c for c, names in CATEGORIES.items() for s in names.split()}

# Options that name other options by their letter ("A and B", "Both (a) and (c)", "(A), (B), and (C) are part of the
# theory"). A cyclic option shift (A.1) moves the letters, so after shifting these point at the wrong options: dropped.
_REF = r"\(?[A-D]\)?"
LETTER_REFERENCE = re.compile(
    rf"\b(?:both|only|neither|either)\s+{_REF}\s*(?:,|and|or|nor|&)\s*{_REF}(?![\w'+#])"
    rf"|^\s*{_REF}(?:\s*,?\s*(?:and|or|nor|&|,)\s*{_REF})+(?=\s*(?:only\b|are\s+(?:part|correct|true)\b|\.?\s*$))",
    re.I,
)
# Options about the other options as a whole ("All of the above", "None of these"). Their meaning survives a shift, so
# they are kept, but `refers_to_options` marks them: "of the above" reads oddly once the option is moved to A.
REFERS_TO_OPTIONS = re.compile(
    r"\b(?:all|none|both|neither|any)\s+of\s+(?:the\s+)?(?:above|these|following|options|choices|answers)\b", re.I)


def clean(text):
    """NFC Unicode, every line break as \\n, no spaces at line ends, no leading or trailing blank lines."""
    text = "\n".join(unicodedata.normalize("NFC", text).splitlines())  # \r\n, \r, U+0085, U+2028, ... become \n
    return "\n".join(line.rstrip() for line in text.split("\n")).strip()


def names_letters(options):
    return any(LETTER_REFERENCE.search(o) for o in options)


def refers_to_options(options):
    return any(REFERS_TO_OPTIONS.search(o) for o in options)


def dedup_key(question, options):
    return " ".join(" ".join([question, *options]).casefold().split())


def read_test_rows(tar_path):
    """Yield (subject, row number, csv row) for every data/test/<subject>_test.csv in the archive, in name order."""
    with tarfile.open(tar_path) as tar:
        members = sorted((m for m in tar.getmembers() if re.fullmatch(r"data/test/\w+_test\.csv", m.name)),
                         key=lambda m: m.name)
        for m in members:
            subject = Path(m.name).stem.removesuffix("_test")
            text = io.TextIOWrapper(tar.extractfile(m), encoding="utf-8", newline="")
            for n, row in enumerate(csv.reader(text)):
                yield subject, n, row


def build(rows, retrieved_at):
    candidates, dropped = [], []
    for subject, n, row in rows:
        source_id = f"{subject}_test:{n}"

        def drop(reason):
            dropped.append({"source_id": source_id, "subject": subject, "reason": reason})

        if subject not in CATEGORY_OF:
            sys.exit(f"subject {subject} has no category; update CATEGORIES")
        if len(row) != 6:
            drop("columns"); continue
        question, *options, answer = (clean(x) for x in row)
        if answer not in LETTERS:
            drop("answer"); continue
        if not question or not all(options):
            drop("empty"); continue
        if len({o.casefold() for o in options}) < 4:
            drop("repeated option"); continue
        if names_letters(options):
            drop("letter reference"); continue
        candidates.append({
            "id": f"mmlu:{source_id}", "subject": subject, "category": CATEGORY_OF[subject], "language": "en",
            "refers_to_options": refers_to_options(options),
            "year": YEAR, "exam": "MMLU test", "exam_type": "benchmark", "level": None, "question": question,
            "option_a": options[0], "option_b": options[1], "option_c": options[2], "option_d": options[3],
            "answer": answer, "source_url": f"{SOURCE_URL}#data/test/{subject}_test.csv",
            "retrieved_at": retrieved_at, "split": None, "variant_of": None,
        })

    # the first copy of a question (in subject-name order) is kept, so the result does not depend on the archive order
    seen, records = set(), []
    for rec in candidates:
        key = dedup_key(rec["question"], [rec[f"option_{x}"] for x in "abcd"])
        if key in seen:
            dropped.append({"source_id": rec["id"].removeprefix("mmlu:"), "subject": rec["subject"], "reason": "duplicate"})
            continue
        seen.add(key)
        records.append(rec)

    # calibration/test split stratified by subject, as for VNHSGE (exchangeable halves for conformal prediction)
    records.sort(key=lambda r: r["id"])
    groups = collections.defaultdict(list)
    for r in records:
        groups[r["subject"]].append(r)
    for group in groups.values():
        random.Random(SEED).shuffle(group)
        cut = int(len(group) * CALIBRATION_FRACTION)
        for i, r in enumerate(group):
            r["split"] = "calibration" if i < cut else "test"
    return records, dropped


def validate(records):
    ids = collections.Counter(r["id"] for r in records)
    for r in records:
        problems = [f for f in ("question", "option_a", "option_b", "option_c", "option_d") if not r[f]]
        if r["answer"] not in LETTERS:
            problems.append("answer")
        if ids[r["id"]] > 1:
            problems.append("duplicate id")
        if r["split"] not in ("calibration", "test"):
            problems.append("split")
        if problems:
            sys.exit(f"invalid record {r['id']}: {', '.join(problems)}; nothing written")


def write_jsonl(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:  # same bytes on Windows and Linux
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _self_test():
    assert clean("  Câu\r\nhỏi  \r\n\n") == "Câu\nhỏi"
    assert clean("é") == "é"  # NFC
    assert clean("a\u0085b c\rd") == "a\nb\nc\nd"
    for o in ["A and B", "A and B only", "Both A and C", "(A) and (C)", "Only A or B", "A, B", "B & D", "a or b",
              "A, B, and C", "(A), (B), and (C)", "(A), (B), and (C) are part of the theory", "neither (a) nor (b)",
              "both a and c.", "A and D"]:
        assert names_letters([o, "x", "y", "z"]), o
    for o in ["a deletion of a single nucleotide", "True, True", "A cat and a dog", "Vitamin A and B12",
              "Type A and type B personalities", "Both are correct", "Plan A or plan B", "a,b in H=> a * b in H",
              "C, C++", "C, Ruby", "All of the above", "a and b are odd"]:
        assert not names_letters([o, "x", "y", "z"]), o
    for o in ["All of the above", "none of these", "Moons contribute to all of the above.", "Neither of these",
              "all of above.", "All of the options given are correct"]:
        assert refers_to_options([o, "x", "y", "z"]), o
    assert not refers_to_options(["All of the stated reasons", "x", "y", "z"])
    assert dedup_key("What  is X?", ["a", "B", "c", "d"]) == dedup_key("what is x?", ["A", "b", "c", "d"])

    rows = [("astronomy", 0, ["Q1?", "a", "b", "c", "d", "A"]),
            ("astronomy", 1, ["Q2?", "a", "b", "c", "Both A and B", "D"]),
            ("astronomy", 4, ["Q7?", "a", "b", "c", "None of the above", "D"]),
            ("astronomy", 2, ["Q3?", "a", "b", "c", "d", "E"]),
            ("astronomy", 3, ["Q4?", "a", "a", "c", "d", "B"]),
            ("virology", 0, ["Q1?", "a", "b", "c", "d", "A"]),
            ("virology", 1, ["Q5?", "a", "b", "c", "d", "C"]),
            ("virology", 2, ["Q6?", "a", "b", "c"])]
    records, dropped = build(rows, "2026-01-01")
    assert [r["id"] for r in records] == ["mmlu:astronomy_test:0", "mmlu:astronomy_test:4", "mmlu:virology_test:1"]
    assert [r["refers_to_options"] for r in records] == [False, True, False]
    assert sorted(d["reason"] for d in dropped) == ["answer", "columns", "duplicate", "letter reference",
                                                    "repeated option"]
    assert records[0]["category"] == "stem" and records[2]["category"] == "other" and records[0]["language"] == "en"
    assert records == build(rows, "2026-01-01")[0]  # deterministic
    assert len(CATEGORY_OF) == 57


def main():
    _self_test()
    if not TAR.exists():
        sys.exit(f"{TAR.relative_to(ROOT)} not found; download it with:\n  curl -L -o {TAR.relative_to(ROOT)} {SOURCE_URL}")
    retrieved_at = datetime.fromtimestamp(TAR.stat().st_mtime, timezone.utc).date().isoformat()  # UTC: same on every machine
    records, dropped = build(read_test_rows(TAR), retrieved_at)
    validate(records)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(OUT, records)
    write_jsonl(DROPPED, dropped)

    print(f"source {TAR.relative_to(ROOT)} sha256 {sha256(TAR)} (retrieved {retrieved_at})")
    print(f"kept {len(records)} records -> {OUT.relative_to(ROOT)}")
    for cat, n in sorted(collections.Counter(r["category"] for r in records).items()):
        print(f"  {cat:16} {n:6}")
    print(f"  ({len({r['subject'] for r in records})} subjects; "
          f"{sum(r['refers_to_options'] for r in records)} with an all/none-of-the-above option, kept and flagged)")
    print(f"dropped {len(dropped)} -> {DROPPED.relative_to(ROOT)}")
    for reason, n in collections.Counter(d["reason"] for d in dropped).most_common():
        print(f"  {reason:18} {n:6}")
    splits = collections.Counter(r["split"] for r in records)
    print(f"split: calibration {splits['calibration']}, test {splits['test']}")


if __name__ == "__main__":
    main()
