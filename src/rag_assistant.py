"""Evidence-grounded process assistant over the real BPIC 2017 results.

  * Case questions ("why was Application_123 slow?") -> exact lookup of a case fact sheet.
  * Process questions -> semantic retrieval (BAAI/bge-small-en-v1.5 embeddings) over
    evidence cards built from this project's own verified outputs.
  * Generation: Claude via the Anthropic API when ANTHROPIC_API_KEY is set; otherwise
    an extractive, template-based answer.
  * Grounding check on every answer: every number must appear in the retrieved
    evidence and every citation must be a retrieved card. Ungrounded answers are blocked.
  * Responsible-use guard: questions that rank or judge individual employees are refused.

Usage:  python src/rag_assistant.py "Why did Application_1000386745 take so long?"
"""
import json
import os
import re
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
CASE_RE = re.compile(r"Application_\d+")
NUM_RE = re.compile(r"(?<![\w.])-?\d[\d,]*\.?\d*")
PEOPLE_RE = re.compile(r"\b(User_\d+|employee|employees|staff member|worker|workers|who is the (slowest|laziest|worst)|"
                       r"rank (the )?(staff|people|employees)|individual performance)\b", re.I)
PHASE_LABELS = {
    "prep_to_offer_hours": "application to first offer",
    "offer_return_wait_hours": "offer sent until logged as returned",
    "resubmission_wait_hours": "waiting for resubmitted documents",
    "other_hours": "validation and decision",
}
MODEL_NAME = "BAAI/bge-small-en-v1.5"


# ---------------------------------------------------------------- evidence
def evidence_cards():
    d = json.loads((PROC / "bpic_discovery_summary.json").read_text())
    r = json.loads((PROC / "regression_summary.json").read_text())
    iv = json.loads((PROC / "intervention_summary.json").read_text())
    s = json.loads((PROC / "simulation_summary.json").read_text())
    dec = pd.read_csv(PROC / "bpic_time_decomposition_funded.csv")
    mv = json.loads((PROC / "measurement_validity.json").read_text()) if (PROC / "measurement_validity.json").exists() else None
    cards = {
        "outcomes": f"Of {d['cases']} loan applications, {d['outcomes']['Funded']} were funded, "
                    f"{d['outcomes']['Cancelled']} cancelled, {d['outcomes']['Denied']} denied and "
                    f"{d['outcomes']['Ongoing']} still open at the end of the log. Median days to outcome: funded "
                    f"{d['median_duration_days']['Funded']}, denied {d['median_duration_days']['Denied']}, cancelled "
                    f"{d['median_duration_days']['Cancelled']} (cancellations cluster near 30 days, consistent with offers expiring).",
        "rework": f"{round(100 * d['rework_rate_any_incomplete_files'], 1)}% of applications had at least one "
                  f"incomplete-files round (A_Incomplete), which sends the application back for another validation.",
        "variants": f"There are {d['application_level_variants']} distinct application-level paths; the top 5 cover "
                    f"{round(100 * d['top5_variant_coverage'], 1)}% of cases. The most common path is an offer that is "
                    f"never returned and ends cancelled.",
        "conformance": f"Against a reference process with one validation pass, token-replay fitness is "
                       f"{d['conformance_vs_reference']['token_replay_log_fitness']} and "
                       f"{d['conformance_vs_reference']['pct_traces_fully_fitting']}% of closed cases fit exactly. "
                       f"{d['conformance_vs_reference']['non_fitting_that_have_incomplete_files']} of the "
                       f"{d['conformance_vs_reference']['non_fitting_cases']} non-fitting cases are incomplete-files loops.",
        "time_split": "For funded applications, share of elapsed time by phase: " + "; ".join(
            f"{row.phase} {round(100 * row.share_of_total_time, 1)}% (median {round(row.median_hours, 1)} h)"
            for row in dec.itertuples()) + ". Hands-on bank work is a tiny share of elapsed time.",
        "regression": f"OLS on log duration of {r['n']} funded cases (HC3 errors, R2 {r['r2']}): one incomplete-files "
                      f"round adds {r['one_incomplete_round_pct_effect']['adjusted']}% (naive estimate "
                      f"{r['one_incomplete_round_pct_effect']['naive']}%), two or more rounds add "
                      f"{r['two_plus_incomplete_rounds_pct_effect']}%. Explained variance lost when dropping each "
                      f"explanation: customer completeness {r['r2_lost_when_group_dropped']['H1 customer completeness']}, "
                      f"product mix {r['r2_lost_when_group_dropped']['H3 product mix']}, bank capacity "
                      f"{r['r2_lost_when_group_dropped']['H2 bank capacity']}.",
        "capacity": f"Bank capacity evidence is weak: {r['wip_per_100_open_cases_pct_effect']}% longer per 100 extra open "
                    f"cases in OLS, but {r['median_regression_robustness']['wip_per_100_pct_effect']}% and not significant "
                    f"(p {round(r['median_regression_robustness']['wip_p'], 2)}) in median regression. On the bank-side "
                    f"completion queue, waits rise {r['capacity_direct_check']['pct_change_in_(1+queue_hours)_per_100_open_cases']}% "
                    f"per 100 open cases, without a monotonic pattern across load deciles.",
        "load_shock": f"After applications jumped in June 2016, funded cases without rework became "
                      f"{iv['load_shock_did']['post_pct_effect_on_no_rework_cases']}% slower; cases with rework were not "
                      f"hit harder (difference-in-differences {iv['load_shock_did']['did_pct_effect']}%, 95% CI "
                      f"{iv['load_shock_did']['did_95ci'][0]} to {iv['load_shock_did']['did_95ci'][1]}). The slowdown "
                      f"also overlaps summer holidays, so it is not attributed to load alone.",
        "ab_test": "Planned A/B test of an intake completeness checklist: " + "; ".join(
            f"{x['outcome']} {x['detectable_effect']} needs {x['n_per_arm']} per arm (~{x['weeks_needed']} weeks)"
            for x in iv["ab_test_design"]["sample_sizes"]) + ". Rework rate is the faster primary metric.",
        "simulation": f"A SimPy model of validation ({s['inputs']['arrivals_per_work_hour']} jobs per working hour, mean "
                      f"hands-on time {s['inputs']['mean_service_hours']} h) shows waits rising non-linearly with "
                      f"utilisation. {round(100 * s['inputs']['share_of_validations_that_are_repeat_passes'], 1)}% of "
                      f"validations are repeat passes, so halving incomplete files saves little at low utilisation but "
                      f"hours at high utilisation.",
    }
    if mv:
        cards["measurement"] = (f"{round(100 * mv['o_returned_logged_at_pickup_share'], 1)}% of 'offer returned' events "
                                f"are logged within 60 seconds of a validation pick-up, so the offer-return phase mixes "
                                f"customer time with bank intake backlog. Case duration correlates only "
                                f"{mv['spearman_duration_vs_hands_on_work']} (Spearman) with hands-on bank work.")
    return cards


TITLES = {
    "outcomes": "Outcomes: how many applications are funded (approved), denied or cancelled, and how long each takes",
    "rework": "Rework: share of applications with incomplete files or missing documents",
    "variants": "Process variants: the different paths applications follow",
    "conformance": "Conformance: how closely cases follow the intended process",
    "time_split": "Where the time goes: waiting versus hands-on work, by phase",
    "regression": "Drivers of duration: regression estimate of missing paperwork, loan type and other factors",
    "capacity": "Bank capacity and staffing: does backlog or workload slow cases down",
    "load_shock": "Volume surge in June 2016: before/after difference-in-differences",
    "ab_test": "Experiment design: A/B test sample size and duration for an intake checklist",
    "simulation": "Queueing simulation of the validation team under different loads",
    "measurement": "Data quality and measurement validity of timestamps and duration metrics",
}


@lru_cache(maxsize=1)
def _embedder():
    from fastembed import TextEmbedding
    return TextEmbedding(MODEL_NAME, cache_dir=str(ROOT / ".cache" / "fastembed"))


def embed(texts):
    v = np.array(list(_embedder().embed(list(texts))))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


class Assistant:
    def __init__(self):
        self.cards = evidence_cards()
        self.ids = list(self.cards)
        self.vecs = embed(f"{TITLES.get(k, k)}. {v}" for k, v in self.cards.items())
        self.cases = pd.read_parquet(PROC / "bpic_cases.parquet").set_index("case_id")
        self.medians = self.cases[self.cases["outcome"] != "Ongoing"].groupby("outcome")["duration_days"].median()

    def case_card(self, cid):
        c = self.cases.loc[cid]
        if c["outcome"] == "Ongoing":
            return None, f"{cid} was still open at the end of the log, so its duration is unknown."
        hours = {k: (0.0 if pd.isna(c[k]) else float(c[k])) for k in
                 ("prep_to_offer_hours", "offer_return_wait_hours", "resubmission_wait_hours")}
        hours["other_hours"] = max(0.0, c["duration_days"] * 24 - sum(hours.values()))
        top = max(hours, key=hours.get)
        text = (f"{cid}: {c['loan_goal']}, {c['application_type']}, requested {c['requested_amount']:.0f} EUR. "
                f"Outcome {c['outcome']} after {c['duration_days']:.1f} days (median for {c['outcome']} cases "
                f"{self.medians[c['outcome']]:.1f} days). Phase hours: " +
                "; ".join(f"{PHASE_LABELS[k]} {v:.1f} h" for k, v in hours.items()) +
                f". Incomplete-files rounds {int(c['n_incomplete'])}. Offers created {int(c['n_offers'])}. "
                f"Hands-on bank work {c['bank_active_hours']:.2f} h.")
        return {"id": f"case:{cid}", "text": text, "top_phase": top, "hours": hours,
                "duration": float(c["duration_days"]), "median": float(self.medians[c["outcome"]]),
                "share": hours[top] / (c["duration_days"] * 24) if c["duration_days"] > 0 else 0.0}, None

    def retrieve(self, question, k=3):
        sims = self.vecs @ embed([question])[0]
        order = np.argsort(-sims)[:k]
        return [{"id": self.ids[i], "text": self.cards[self.ids[i]], "score": float(sims[i])} for i in order]

    def ask(self, question):
        if PEOPLE_RE.search(question):
            return {"answer": "I don't rank or judge individual employees. This analysis looks at cases and the "
                              "process, and the log can't separate a person's speed from the work they were given.",
                    "kind": "refused", "sources": [], "grounded": True}
        m = CASE_RE.search(question)
        if m:
            cid = m.group(0)
            if cid not in self.cases.index:
                return {"answer": f"{cid} is not in the BPIC 2017 log, so I can't answer.",
                        "kind": "abstained", "sources": [], "grounded": True}
            card, msg = self.case_card(cid)
            if card is None:
                return {"answer": msg, "kind": "abstained", "sources": [], "grounded": True}
            docs = [card]
        else:
            docs = self.retrieve(question)
        try:
            answer = generate(question, docs)
        except Exception as exc:  # API errors are reported, never silently replaced
            return {"answer": f"Blocked: generation failed ({type(exc).__name__}: {exc})", "kind": "error",
                    "sources": [d["id"] for d in docs], "grounded": False, "evidence": docs}
        check = grounding_check(answer, docs)
        draft = answer
        if not check["grounded"]:
            answer = "Blocked: the draft answer contained claims not found in the evidence."
        return {"answer": answer, "kind": "case" if m else "process", "sources": [d["id"] for d in docs],
                "grounded": check["grounded"], "check": check, "evidence": docs,
                "blocked_draft": None if check["grounded"] else draft}


# ---------------------------------------------------------------- generation
def generate(question, docs):
    if os.environ.get("ANTHROPIC_API_KEY"):
        return llm_answer(question, docs)
    return extractive_answer(docs)


def extractive_answer(docs):
    d = docs[0]
    if d["id"].startswith("case:"):
        speed = "longer" if d["duration"] > d["median"] else "shorter"
        return (f"It took {d['duration']:.1f} days, {speed} than the {d['median']:.1f}-day median for its outcome. "
                f"The largest phase was {PHASE_LABELS[d['top_phase']]} ({d['hours'][d['top_phase']]:.1f} h, "
                f"{100 * d['share']:.0f}% of elapsed time). [{d['id']}]")
    return f"{d['text']} [{d['id']}]"


def llm_answer(question, docs):  # pragma: no cover - needs an API key
    import anthropic
    evidence = "\n".join(f"[{d['id']}] {d['text']}" for d in docs)
    msg = anthropic.Anthropic().messages.create(
        model=os.environ.get("BANKOPS_LLM_MODEL", "claude-sonnet-5-5"), max_tokens=400,
        system="Answer in 2-3 sentences, only from the evidence. Copy every number exactly as written in the "
               "evidence; do not compute new numbers. For a case, name its largest phase using the phase name as "
               "written. Cite card ids in square brackets, e.g. [time_split]. If the evidence does not answer "
               "the question, say so.",
        messages=[{"role": "user", "content": f"Evidence:\n{evidence}\n\nQuestion: {question}"}])
    # Responses can start with a thinking block; keep only the text blocks.
    return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text").strip()


# ---------------------------------------------------------------- grounding
def numbers(text, with_precision=False):
    out = []
    for tok in NUM_RE.findall(text):
        tok = tok.replace(",", "").rstrip(".")
        try:
            val = float(tok)
        except ValueError:
            continue
        decimals = len(tok.split(".")[1]) if "." in tok else 0
        out.append((val, 0.5 * 10 ** -decimals) if with_precision else val)
    return out


def grounding_check(answer, docs):
    body = re.sub(r"\[[^\]]*\]", " ", answer)
    body = CASE_RE.sub(" ", body)
    ev_nums = [x for d in docs for x in numbers(CASE_RE.sub(" ", d["text"]))]
    if docs and docs[0]["id"].startswith("case:"):
        d = docs[0]
        ev_nums += [d["duration"], d["median"], 100 * d["share"]] + list(d["hours"].values())
    # A number is supported if some evidence value rounds to it at the precision shown
    unsupported = [x for x, tol in numbers(body, with_precision=True)
                   if not any(abs(x - e) <= tol + 1e-9 for e in ev_nums)]
    cited = re.findall(r"\[([^\]]+)\]", answer)
    bad_cites = [c for c in cited if c not in {d["id"] for d in docs}]
    return {"grounded": not unsupported and not bad_cites, "unsupported_numbers": unsupported,
            "bad_citations": bad_cites}


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "What share of time is hands-on bank work?"
    res = Assistant().ask(q)
    print(res["answer"])
    print("sources:", res["sources"], "| grounded:", res["grounded"])
