import re

CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


def extract_citations(text, max_n):
    """Return the sorted source numbers the answer cites, ignoring numbers outside 1..max_n."""
    found = set()
    for match in CITATION.finditer(text or ""):
        for part in match.group(1).split(","):
            number = int(part)
            if 1 <= number <= max_n:
                found.add(number)
    return sorted(found)