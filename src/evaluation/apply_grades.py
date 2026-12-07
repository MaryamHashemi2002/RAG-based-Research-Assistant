import json
from pathlib import Path

GRADES = ["wrong", "correct", "wrong", "wrong", "correct", "correct", "wrong", "correct",
          "correct", "wrong", "wrong", "wrong", "wrong", "correct", "wrong", "partial"]

path = Path("eval/e2e_answers.json")
records = json.loads(path.read_text(encoding="utf-8"))
answerable = [r for r in records if r["kind"] == "answerable"]
assert len(answerable) == len(GRADES)
for record, grade in zip(answerable, GRADES):
    record["grade"] = grade
path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
print("Grades written.")