import csv
import json
import re
import time
from pathlib import Path

from chain import chain, llm
from rag import retrieve, format_context, store

HERE = Path(__file__).parent
PAUSE = 5  # seconds between questions, to stay within Groq rate limits

JUDGE = """Check the answer against the notes.
Reply PASS if every fact in the answer is stated in the notes. Otherwise reply FAIL.

Notes:
{context}

Answer:
{answer}"""


def normalize(text):
    # Ignore case, spaces, underscores and every kind of dash
    return re.sub(r"[\s_\-\u2010-\u2015]", "", text.lower())


def indexed_files():
    names, offset = set(), 0
    while True:
        batch = store.get(include=["metadatas"], limit=1000, offset=offset)["metadatas"]
        if not batch:
            return names
        names.update(normalize(m["file"]) for m in batch)
        offset += len(batch)


def call(runnable, value):
    # Wait and try again if Groq says we are going too fast
    for attempt in range(4):
        try:
            return runnable.invoke(value).content
        except Exception as error:
            if "429" not in str(error) or attempt == 3:
                raise
            print("  Rate limit, waiting 30 seconds...")
            time.sleep(30)


def run_one(test):
    docs = retrieve(test["question"])
    context = format_context(docs)
    answer = call(chain, {"question": test["question"], "chat_history": [], "context": context})

    result = {"question": test["question"], "answer": answer}
    result["sources"] = "; ".join(f"{d.metadata['file']} p{d.metadata['page']}" for d in docs)

    if test.get("file"):
        wanted = normalize(test["file"])
        page = test.get("page")  # optional
        result["retrieval"] = any(
            normalize(d.metadata["file"]) == wanted
            and (page is None or d.metadata["page"] == page)
            for d in docs
        )

    result["correct"] = normalize(test["keyword"]) in normalize(answer)

    # A refusal has no facts to judge, so don't score it as faithful
    if "couldnotfind" not in normalize(answer):
        verdict = call(llm, JUDGE.format(context=context, answer=answer))
        result["faithful"] = verdict.strip().upper().startswith("PASS")
    return result


def main():
    tests = json.loads((HERE / "tests.json").read_text(encoding="utf-8"))
    available = indexed_files()
    totals, rows, skipped = {}, [], 0

    for number, test in enumerate(tests, start=1):
        print(f"\n[{number}/{len(tests)}] {test['question']}")

        # Don't blame the search for a file that was never indexed
        if test.get("file") and normalize(test["file"]) not in available:
            print(f"  SKIPPED: {test['file']} is not in the index")
            skipped += 1
            continue

        try:
            result = run_one(test)
        except Exception as error:
            print(f"  ERROR: {error}")
            skipped += 1
            continue

        for name in ("retrieval", "correct", "faithful"):
            if name in result:
                print(f"  {name}: {'PASS' if result[name] else 'FAIL'}")
                totals.setdefault(name, []).append(result[name])
        if result.get("retrieval") is False:
            print(f"  got: {result['sources']}")
        rows.append(result)
        time.sleep(PAUSE)

    print("\nSummary")
    for name, values in totals.items():
        print(f"  {name}: {sum(values)}/{len(values)} ({sum(values) / len(values):.0%})")
    print(f"  skipped or errors: {skipped}")

    # Save answers so you can read and compare them later
    out = HERE / "eval_results.csv"
    columns = ["question", "retrieval", "correct", "faithful", "sources", "answer"]
    with out.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved to {out.name}")


if __name__ == "__main__":
    main()