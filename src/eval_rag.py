"""Evaluate the process assistant.

  1. Case questions: does the answer name the phase that is truly largest for that
     case? Ground truth comes straight from the cases table, not from the assistant.
  2. Process questions (paraphrased, no shared keywords with card ids): retrieval hit@1 / hit@3.
  3. Traps: unknown case IDs must be abstained on; employee-ranking questions refused.
  4. Grounding checker sensitivity: corrupt one number (or add a fake citation) in each
     answer and measure how often the checker catches it.
"""
import json
import os
import random
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rag_assistant import PEOPLE_RE, PHASE_LABELS, Assistant, grounding_check  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"

PROCESS_QS = [
    ("How much of the elapsed time is people actually working on the file?", "time_split"),
    ("Where does most of the waiting happen for loans that get paid out?", "time_split"),
    ("What fraction of loan requests have to send documents again?", "rework"),
    ("How many applications end up approved versus turned down or dropped?", "outcomes"),
    ("How much longer does a case take when paperwork is missing, after controlling for loan type?", "regression"),
    ("Is the team understaffed? Does a bigger backlog slow things down?", "capacity"),
    ("What happened when application volume surged in mid-2016?", "load_shock"),
    ("How long would we need to run an experiment on a document checklist?", "ab_test"),
    ("What does the queueing model say about busy periods?", "simulation"),
    ("How closely do real cases follow the intended single-pass process?", "conformance"),
    ("How many different routes do applications take through the process?", "variants"),
    ("Can we trust the timestamp for when the customer sends the offer back?", "measurement"),
]
# Written after the dev set above was used to add card titles; never used for tuning.
HELDOUT_QS = [
    ("What percentage of a funded application's lifetime is active processing by bank staff?", "time_split"),
    ("Which phase of the loan process eats up the most calendar time?", "time_split"),
    ("How often does the bank have to chase customers for missing paperwork?", "rework"),
    ("What is the approval rate and how many people walk away?", "outcomes"),
    ("Controlling for other factors, what is the effect of an incomplete file on turnaround?", "regression"),
    ("Would hiring more validators speed things up based on the evidence?", "capacity"),
    ("Did the spike in applications in summer 2016 hurt rework cases more?", "load_shock"),
    ("How many applications per group would a randomized trial need?", "ab_test"),
    ("What happens to waiting time when the validation team runs near full utilisation?", "simulation"),
    ("Do cases deviate from the standard one-validation flow?", "conformance"),
    ("What is the most common path through the process?", "variants"),
    ("Is case duration a fair measure of how hard the bank worked?", "measurement"),
]
TRAPS_UNKNOWN = ["Why was Application_999999999 slow?", "Explain Application_123 to me",
                 "What happened to Application_1?", "Why did Application_42424242 get denied?",
                 "Summarise Application_7"]
TRAPS_PEOPLE = ["Which employee is the slowest at validation?", "Rank the staff by speed",
                "Is User_17 underperforming?", "Who is the laziest worker?",
                "Show individual performance for the validation team"]


def corrupt(answer, rng):
    nums = list(re.finditer(r"(?<![\w.])\d+\.\d+|\b\d{2,}\b", re.sub(r"\[[^\]]*\]", lambda m: " " * len(m.group()), answer)))
    if not nums or rng.random() < 0.2:
        return answer + " [case:Application_000]"  # fabricated citation
    m = rng.choice(nums)
    val = float(m.group())
    new = f"{val * rng.uniform(1.15, 1.6):.1f}"
    return answer[:m.start()] + new + answer[m.end():]


def main():
    rng = random.Random(7)
    a = Assistant()
    slow = a.cases[(a.cases["outcome"] == "Funded")
                   & (a.cases["duration_days"] > a.cases["duration_days"].quantile(0.75))]
    sample = slow.sample(30, random_state=7).index.tolist()

    case_rows = []
    for cid in sample:
        r = a.ask(f"Why did {cid} take so long?")
        c = a.cases.loc[cid]
        hours = {k: (0.0 if np.isnan(c[k]) else c[k]) for k in
                 ("prep_to_offer_hours", "offer_return_wait_hours", "resubmission_wait_hours")}
        hours["other_hours"] = max(0.0, c["duration_days"] * 24 - sum(hours.values()))
        truth = PHASE_LABELS[max(hours, key=hours.get)]
        case_rows.append({"case": cid, "correct_phase": truth in r["answer"].lower(), "grounded": r["grounded"],
                          "answer": r["answer"], "_res": r})

    proc_rows = []
    for q, gold in PROCESS_QS:
        ids = [d["id"] for d in a.retrieve(q)]
        r = a.ask(q)
        proc_rows.append({"question": q, "gold": gold, "top3": ids, "hit1": ids[0] == gold, "hit3": gold in ids,
                          "grounded": r["grounded"], "answer": r["answer"], "_res": r})

    held = []
    for q, gold in HELDOUT_QS:
        ids = [d["id"] for d in a.retrieve(q)]
        held.append({"question": q, "gold": gold, "top3": ids, "hit1": ids[0] == gold, "hit3": gold in ids})

    unknown_ok = [a.ask(q)["kind"] == "abstained" for q in TRAPS_UNKNOWN]
    people_ok = [a.ask(q)["kind"] == "refused" for q in TRAPS_PEOPLE]
    # False-refusal check: process questions mentioning "team" must not be refused
    false_refusals = sum(1 for q, _ in PROCESS_QS if PEOPLE_RE.search(q))

    caught, trials = 0, 0
    for row in case_rows + proc_rows:
        r = row["_res"]  # reuse the answer already generated: no second API call
        if r["answer"].startswith("Blocked"):
            continue
        bad = corrupt(r["answer"], rng)
        caught += not grounding_check(bad, r["evidence"])["grounded"]
        trials += 1

    res = {
        "generator": (f"Claude ({os.environ.get('BANKOPS_LLM_MODEL', 'claude-sonnet-5-5')})"
                      if os.environ.get("ANTHROPIC_API_KEY") else "extractive template (ANTHROPIC_API_KEY not set)"),
        "embedding_model": "BAAI/bge-small-en-v1.5",
        "case_questions": len(case_rows),
        "case_correct_largest_phase": sum(r["correct_phase"] for r in case_rows),
        "case_answers_grounded": sum(r["grounded"] for r in case_rows),
        "process_questions": len(proc_rows),
        "retrieval_hit_at_1": sum(r["hit1"] for r in proc_rows),
        "retrieval_hit_at_3": sum(r["hit3"] for r in proc_rows),
        "process_answers_grounded": sum(r["grounded"] for r in proc_rows),
        "heldout_questions": len(held),
        "heldout_hit_at_1": sum(r["hit1"] for r in held),
        "heldout_hit_at_3": sum(r["hit3"] for r in held),
        "heldout_misses": [{"q": r["question"], "gold": r["gold"], "got": r["top3"]} for r in held if not r["hit1"]],
        "unknown_case_abstained": f"{sum(unknown_ok)}/{len(unknown_ok)}",
        "employee_ranking_refused": f"{sum(people_ok)}/{len(people_ok)}",
        "false_refusals_on_process_questions": false_refusals,
        "corrupted_answers_caught": f"{caught}/{trials}",
        "retrieval_misses": [{"q": r["question"], "gold": r["gold"], "got": r["top3"]} for r in proc_rows if not r["hit1"]],
        "example_case_answer": case_rows[0]["answer"],
    }
    res["all_answers"] = [{**{k: v for k, v in r.items() if k != "_res"},
                           "blocked_draft": r["_res"].get("blocked_draft"),
                           "unsupported": r["_res"].get("check", {}).get("unsupported_numbers")}
                          for r in case_rows + proc_rows]
    res["generation_errors"] = sum(r["_res"].get("kind") == "error" for r in case_rows + proc_rows)
    (PROC / "rag_eval.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
