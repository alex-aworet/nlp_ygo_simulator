"""Split data/rules/RULES.md into chunks for the check_rules tool.

One chunk = one rule section (a "### R-XXX-NN Title" heading and its text).
Each chunk keeps the rule ID, so retrieval results can be checked against the
labelled test set (relevant_chunk_ids) and cited by the agent.

Run from the repository root:
    python -m src.preprocessing.rules_chunking
"""

import re
from pathlib import Path

RULES_PATH = Path("data/rules/RULES.md")

SECTION_RE = re.compile(r"^### (R-[A-Z]+-\d+) (.+)$")
PART_RE = re.compile(r"^## (.+)$")


def chunk_by_section(path=RULES_PATH):
    """Return one chunk per rule section.

    Each chunk is a dict:
        id    -- rule ID, e.g. "R-SUM-02"
        title -- rule title, e.g. "Tribute Summon"
        part  -- the part the rule belongs to, e.g. "5. Summoning and setting monsters"
        text  -- title + rule text (what the retriever indexes)
    """
    lines = Path(path).read_text(encoding="utf-8").splitlines()

    chunks = []
    part = None
    current = None  # the section being read

    for line in lines:
        part_match = PART_RE.match(line)
        section_match = SECTION_RE.match(line)

        if part_match or section_match or line.strip() == "---":
            # A new part, a new section or a separator ends the current section.
            if current is not None:
                chunks.append(_finish(current))
                current = None
            if part_match:
                part = part_match.group(1).strip()
            if section_match:
                current = {
                    "id": section_match.group(1),
                    "title": section_match.group(2).strip(),
                    "part": part,
                    "lines": [],
                }
        elif current is not None:
            current["lines"].append(line)

    if current is not None:
        chunks.append(_finish(current))
    return chunks


def _finish(section):
    body = "\n".join(section["lines"]).strip()
    return {
        "id": section["id"],
        "title": section["title"],
        "part": section["part"],
        "text": f"{section['title']}\n{body}",
    }


if __name__ == "__main__":
    chunks = chunk_by_section()
    word_counts = sorted(len(c["text"].split()) for c in chunks)

    print(f"{len(chunks)} chunks")
    print(f"words per chunk: min {word_counts[0]}, "
          f"median {word_counts[len(word_counts) // 2]}, max {word_counts[-1]}")
    print()
    example = next(c for c in chunks if c["id"] == "R-SUM-02")
    print(f"Example: {example['id']} ({example['part']})")
    print(example["text"]) 