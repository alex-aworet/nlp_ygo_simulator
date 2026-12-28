"""Test-set annotation tools (F12). The rules are in data/annotation/guidelines.md.

    python -m src.eval.annotation pool kaiba               # list the cards to judge in a deck
    python -m src.eval.annotation check                    # validate the card queries and the rules set
    python -m src.eval.annotation blind --n 30 --out shared.jsonl         # card queries without labels
    python -m src.eval.annotation kappa --a original.jsonl --b second.jsonl
    python -m src.eval.annotation split --seed 42          # write the frozen card test set

Card queries are drafted in data/annotation/queries/ and judged against one deck (the
opponent's); `split` freezes them into data/testsets/cards.jsonl. The rules questions were
written and split by Gabrielle directly in data/testsets/rules.jsonl, labelled with the sections
of data/rules/RULES.md; `check` validates that file, nothing rewrites it.
"""
import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

QUERY_DIR = Path("data/annotation/queries")
TESTSET_DIR = Path("data/testsets")
RULES_PATH = Path("data/rules/RULES.md")
RULES_TESTSET = TESTSET_DIR / "rules.jsonl"
DECK_PATHS = {"kaiba": Path("data/decks/kaiba_playable.json"),
              "yugi": Path("data/decks/yugi_playable.json")}

CARD_TYPES = ("name", "descriptive", "attribute", "functional")
CARD_DEV_FRACTION = 1 / 3
OVERLAP_MAX = 0.5

STOP = {"the", "a", "an", "of", "to", "that", "this", "is", "it", "and", "or", "your", "you",
        "1", "when", "on", "in", "for", "by", "with", "be", "can", "are", "its", "i", "my", "s",
        "do", "does", "what", "which", "if", "at", "from", "as", "card", "cards"}


# ------------------------------------------------------------------------ data
def load_jsonl(path) -> list[dict]:
    out = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{n}: invalid JSON ({e})") from e
    return out


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                          encoding="utf-8")


def load_pools() -> dict[str, dict[int, dict]]:
    """pool name -> {card id: card} for the playable decks (copies merged)."""
    pools = {}
    for name, path in DECK_PATHS.items():
        pools[name] = {c["id"]: c for c in json.loads(path.read_text(encoding="utf-8"))}
    return pools


def load_sections(path=RULES_PATH) -> dict[str, str]:
    """RULES.md section id -> section text (one `###` section = one chunk)."""
    sections, current = {}, None
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        m = re.match(r"^### (R-[A-Z]+-\d+)\b", line)
        if m:
            current = m.group(1)
            sections[current] = line
        elif line.startswith("## ") or line.startswith("---"):
            current = None
        elif current:
            sections[current] += "\n" + line
    return sections


def query_files(kind: str, folder=QUERY_DIR) -> list[Path]:
    return sorted(Path(folder).glob(f"{kind}*.jsonl"))


# ---------------------------------------------------------------------- checks
def tokens(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]+", text.lower()) if w not in STOP}


def copy_ratio(query: str, text: str) -> float:
    """Share of the query's words (stop words removed) that also appear in `text`."""
    q = tokens(query)
    return len(q & tokens(text)) / max(1, len(q))


def copied_phrase(query: str, text: str, n: int = 5) -> str | None:
    """First run of n consecutive words of `query` that also appears in `text`, if any.
    Rules sections are long and share the game's vocabulary with any question, so for rules we
    look for copied phrases rather than shared words."""
    q = re.findall(r"[a-z0-9]+", query.lower())
    t = " " + " ".join(re.findall(r"[a-z0-9]+", text.lower())) + " "
    for i in range(len(q) - n + 1):
        phrase = " ".join(q[i:i + n])
        if f" {phrase} " in t:
            return phrase
    return None


def check_cards(rows, pools) -> tuple[list[str], list[str]]:
    errors, warnings = [], []
    required = {"qid", "query", "type", "pool", "relevant_ids", "llm_drafted"}
    for r in rows:
        qid = r.get("qid", "?")
        if missing := required - r.keys():
            errors.append(f"{qid}: missing fields {sorted(missing)}")
            continue
        if not re.fullmatch(r"c-\d{3}", qid):
            errors.append(f"{qid}: qid must look like c-001")
        if r["type"] not in CARD_TYPES:
            errors.append(f"{qid}: type {r['type']!r} not in {CARD_TYPES}")
        if r["pool"] not in pools:
            errors.append(f"{qid}: pool {r['pool']!r} not in {sorted(pools)}")
            continue
        ids = r["relevant_ids"]
        if not ids:
            errors.append(f"{qid}: no relevant card")
        if len(set(ids)) != len(ids):
            errors.append(f"{qid}: repeated card id")
        for cid in ids:
            if cid not in pools[r["pool"]]:
                errors.append(f"{qid}: card id {cid} is not in the {r['pool']} deck")
        if not isinstance(r["llm_drafted"], bool):
            errors.append(f"{qid}: llm_drafted must be true or false")
        if r["type"] == "descriptive":
            for cid in ids:
                card = pools[r["pool"]].get(cid)
                if card and (ratio := copy_ratio(r["query"], card["desc"])) > OVERLAP_MAX:
                    msg = (f"{qid}: {ratio:.0%} of the query's words are in the text of "
                           f"{card['name']} (rewrite it, or explain in notes)")
                    (warnings if r.get("notes") else errors).append(msg)
    return errors, warnings


def check_rules(rows, sections) -> tuple[list[str], list[str]]:
    """The frozen rules set (Gabrielle's format): binary labels, split already set."""
    errors, warnings = [], []
    required = {"qid", "question", "query_type", "relevant_chunk_ids", "reference_answer", "split"}
    for r in rows:
        qid = r.get("qid", "?")
        if missing := required - r.keys():
            errors.append(f"{qid}: missing fields {sorted(missing)}")
            continue
        if not re.fullmatch(r"rq-\d{3}", qid):
            errors.append(f"{qid}: qid must look like rq-001")
        rel = r["relevant_chunk_ids"]
        if not rel:
            errors.append(f"{qid}: no relevant section")
        for sid in rel:
            if sid not in sections:
                errors.append(f"{qid}: section {sid} does not exist in RULES.md")
        if not r["reference_answer"].strip():
            errors.append(f"{qid}: empty reference answer")
        if r["split"] not in ("dev", "test"):
            errors.append(f"{qid}: split must be dev or test, not {r['split']!r}")
        for sid in rel:
            if sid in sections and (phrase := copied_phrase(r["question"], sections[sid])):
                warnings.append(f"{qid}: copies \"{phrase}\" from {sid}")
    return errors, warnings


def _norm(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def check_all(folder=QUERY_DIR, rules_path=RULES_TESTSET) -> tuple[list[str], list[str], dict]:
    """Check the card query files and the rules set; also duplicates. Returns errors, warnings, rows."""
    pools, sections = load_pools(), load_sections()
    errors, warnings, rows = [], [], {"cards": [], "rules": []}
    files = {"cards": query_files("cards", folder), "rules": [Path(rules_path)]}
    for kind, checker, ref in (("cards", check_cards, pools), ("rules", check_rules, sections)):
        for path in files[kind]:
            try:
                data = load_jsonl(path)
            except ValueError as e:
                errors.append(str(e))
                continue
            e, w = checker(data, ref)
            errors += [f"{path.name}: {m}" for m in e]
            warnings += [f"{path.name}: {m}" for m in w]
            rows[kind] += data
        text_key = "query" if kind == "cards" else "question"
        for qid, n in Counter(r.get("qid") for r in rows[kind]).items():
            if n > 1:
                errors.append(f"{kind}: qid {qid} used {n} times")
        seen = {}
        for r in rows[kind]:
            key = (_norm(r.get(text_key, "")), r.get("pool"))
            if key in seen:
                errors.append(f"{kind}: {r.get('qid')} repeats {seen[key]}")
            seen.setdefault(key, r.get("qid"))
    return errors, warnings, rows


def summary(rows) -> str:
    lines = []
    for kind, key in (("cards", "type"), ("rules", "query_type")):
        rs = rows[kind]
        if not rs:
            lines.append(f"{kind}: no queries")
            continue
        by_type = Counter(r.get(key) for r in rs)
        extra = (f"llm_drafted {sum(bool(r.get('llm_drafted')) for r in rs)}" if kind == "cards" else
                 f"split {dict(Counter(r.get('split') for r in rs))}")
        lines.append(f"{kind}: {len(rs)} queries | types {dict(by_type)} | {extra}")
        if kind == "cards":
            lines.append(f"  pools {dict(Counter(r.get('pool') for r in rs))} | relevant cards per "
                         f"query {sum(len(r.get('relevant_ids', [])) for r in rs) / len(rs):.1f}")
    return "\n".join(lines)


# ----------------------------------------------------------------------- kappa
def _pairs(a_rows, b_rows, pools):
    """Labels of both annotators on every (query, card of the pool) pair."""
    b = {r["qid"]: r for r in b_rows}
    la, lb = [], []
    for r in a_rows:
        if r["qid"] not in b:
            raise ValueError(f"{r['qid']} is missing from the second annotation")
        ga, gb = set(r["relevant_ids"]), set(b[r["qid"]]["relevant_ids"])
        for c in sorted(pools[r["pool"]]):
            la.append(int(c in ga))
            lb.append(int(c in gb))
    return la, lb


def kappa_report(a_rows, b_rows, pools=None) -> dict:
    """Cohen's kappa between two annotations of the same card queries."""
    from sklearn.metrics import cohen_kappa_score

    la, lb = _pairs(a_rows, b_rows, pools if pools is not None else load_pools())
    either = [(x, y) for x, y in zip(la, lb) if x or y]
    b = {r["qid"]: r for r in b_rows}
    ta = [r["type"] for r in a_rows]
    tb = [b[r["qid"]].get("type") for r in a_rows]
    return {
        "queries": len(a_rows),
        "pairs": len(la),
        "kappa": round(float(cohen_kappa_score(la, lb)), 3),
        "raw_agreement": round(sum(x == y for x, y in zip(la, lb)) / len(la), 3),
        # agreement on pairs at least one annotator marked relevant (zeros excluded)
        "agreement_on_relevant": round(sum(x == y for x, y in either) / max(1, len(either)), 3),
        # None: the second annotator did not give the types (page of human_review.py)
        "type_kappa": (None if None in tb else
                       round(float(cohen_kappa_score(ta, tb)), 3) if len(set(ta + tb)) > 1 else 1.0),
    }


# ----------------------------------------------------------------- blind, split
def blind(rows, n, seed=42) -> list[dict]:
    """A random subset of card queries without labels, for a second annotator."""
    rows = sorted(rows, key=lambda r: r["qid"])
    pick = random.Random(seed).sample(rows, min(n, len(rows)))
    drop = {"relevant_ids", "type", "notes"}
    return [{**{k: v for k, v in r.items() if k not in drop}, "type": None, "relevant_ids": []}
            for r in sorted(pick, key=lambda r: r["qid"])]


def make_split(rows, dev_fraction, seed=42) -> list[dict]:
    """Stratified by type: in each type, round(dev_fraction * n) queries go to dev."""
    rng = random.Random(seed)
    by_type: dict[str, list[dict]] = {}
    for r in sorted(rows, key=lambda r: r["qid"]):
        by_type.setdefault(r["type"], []).append(r)
    out = []
    for t in sorted(by_type):
        group = by_type[t][:]
        rng.shuffle(group)
        n_dev = round(dev_fraction * len(group))
        out += [{**r, "split": "dev" if i < n_dev else "test"} for i, r in enumerate(group)]
    return sorted(out, key=lambda r: r["qid"])


# ------------------------------------------------------------------------- CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description="Test-set annotation tools (see guidelines.md).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    pl = sub.add_parser("pool", help="list every card of a deck, to judge relevance")
    pl.add_argument("deck", choices=sorted(DECK_PATHS))
    sub.add_parser("check", help="validate every file in data/annotation/queries")
    b = sub.add_parser("blind", help="export card queries without labels for a second annotator")
    b.add_argument("--n", type=int, default=30)
    b.add_argument("--seed", type=int, default=42)
    b.add_argument("--out", required=True)
    k = sub.add_parser("kappa", help="Cohen's kappa between two annotations of the same card queries")
    k.add_argument("--a", required=True, help="original labels (only the shared qids are used)")
    k.add_argument("--b", required=True, help="second annotator's labels")
    s = sub.add_parser("split", help="write the frozen card test set with its dev/test split")
    s.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)

    if a.cmd == "pool":
        cards = sorted(load_pools()[a.deck].values(), key=lambda c: (c["type"], c["name"]))
        for c in cards:
            stats = (f"{c.get('attribute', '')} {c.get('race')} L{c.get('level')} "
                     f"{c.get('atk')}/{c.get('def')}" if "Monster" in c["type"] else c.get("race", ""))
            print(f"{c['id']:>9}  {c['name']}  [{c['type']}: {stats}]\n           {c['desc']}")
        print(f"\n{len(cards)} different cards in the {a.deck} deck")

    if a.cmd == "check":
        errors, warnings, rows = check_all()
        print(summary(rows))
        for w in warnings:
            print("WARNING", w)
        for e in errors:
            print("ERROR  ", e)
        print(f"\n{len(errors)} error(s), {len(warnings)} warning(s)")
        raise SystemExit(1 if errors else 0)

    if a.cmd == "blind":
        rows = [r for path in query_files("cards") for r in load_jsonl(path)]
        write_jsonl(a.out, blind(rows, a.n, a.seed))
        print(f"{min(a.n, len(rows))} card queries without labels written to {a.out}")

    if a.cmd == "kappa":
        second = load_jsonl(a.b)
        shared = {r["qid"] for r in second}
        first = [r for r in load_jsonl(a.a) if r["qid"] in shared]
        for key, value in kappa_report(first, second).items():
            print(f"{key:>22}: {value}")

    if a.cmd == "split":
        errors, _, rows = check_all()
        if errors:
            raise SystemExit("Fix the errors reported by `check` first.")
        out = make_split(rows["cards"], CARD_DEV_FRACTION, a.seed)
        write_jsonl(TESTSET_DIR / "cards.jsonl", out)
        n_dev = sum(r["split"] == "dev" for r in out)
        print(f"cards: {len(out)} queries, {n_dev} dev / {len(out) - n_dev} test "
              f"-> {TESTSET_DIR / 'cards.jsonl'} (the rules set is already split)")


if __name__ == "__main__":
    main()
