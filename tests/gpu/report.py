"""Read-only scoring summaries. Never combine independent comparison sources."""
from collections import Counter, defaultdict
import csv
import json
from math import exp
from statistics import fmean


def annotate_shapes(cases, results, reference):
    """Compare query and LM-head row counts, independently of logit agreement."""
    for case, result in zip(cases, results, strict=True):
        for row in result["comparisons"]:
            i, pos = row["request"], row["position"]
            mode = "engine" if row["source"] == "cold" else reference
            if mode == "bulk":
                keep = len(case.outputs[i])
                tokens = len(case.prompts[i]) + keep - 1
            elif mode == "prefix":
                tokens, keep = row["context_tokens"], 1
            elif mode in ("incremental", "engine"):
                tokens, keep = (1 if pos else len(case.prompts[i])), 1
            else:
                # TP and graph controls run the same validated step schedule.
                tokens, keep = row["batch_tokens"], row["head_rows"]
            executed = row["graph_bucket"] or row["batch_tokens"]
            row.update(reference_tokens=tokens, reference_head_rows=keep, executed_tokens=executed,
                       same_row_counts=(tokens, keep) == (executed, row["head_rows"]))


def _metrics(rows):
    return dict(positions=len(rows), review=sum(not r["passed"] for r in rows),
                reasons=dict(Counter(reason for row in rows for reason in row["review_reasons"])),
                top1_matches=sum(r["top1_match"] for r in rows),
                min_cosine=min(r["cosine"] for r in rows),
                max_relative_l2=max(r["relative_l2"] for r in rows),
                max_abs=max(r["max_abs"] for r in rows),
                mean_kl_ref_actual=fmean(r["kl_ref_actual"] for r in rows),
                mean_total_variation=fmean(r["total_variation"] for r in rows),
                max_total_variation=max(r["total_variation"] for r in rows),
                mean_abs_logprob_delta=fmean(abs(r["logprob_delta"]) for r in rows))


def summarize(results, *, text=False):
    """A repeated cold control is its own population, never a second language sample."""
    groups = defaultdict(list)
    for result in results:
        for row in result["comparisons"]:
            groups[row["source"]].append(row)
    summary = {}
    for source, rows in groups.items():
        stats = _metrics(rows)
        if "same_row_counts" in rows[0]:
            stats["different_row_counts"] = sum(not r["same_row_counts"] for r in rows)
        for name, first in (("first", True), ("subsequent", False)):
            subset = [r for r in rows if (r["position"] == 0) == first]
            if subset:
                stats[name] = _metrics(subset)
        if text and source == "reference":
            # Weight by number of held-out tokens, not by number of lines.
            for side in ("reference", "actual"):
                nll = -fmean(r[f"{side}_logprob"] for r in rows)
                stats[f"{side}_mean_nll"] = nll
                try:
                    stats[f"{side}_conditional_ppl"] = exp(nll)
                except OverflowError:
                    stats[f"{side}_conditional_ppl"] = None
        summary[source] = stats
    return summary


def write_comparison(path, results, meta):
    """Emit a compact summary and a lossless per-position table for one new attempt."""
    summary = summarize(results, text=meta["text"])
    if not summary:
        raise ValueError("No logits comparisons to report")
    first = next((dict(case=result["case"], **row) for result in results
                  for row in result["comparisons"] if not row["passed"]), None)
    report = dict(metadata=meta, by_source=summary, review=sum(s["review"] for s in summary.values()),
                  first_difference=first)
    if path is not None:
        with (path / "summary.json").open("x", encoding="utf-8") as stream:
            print(json.dumps(report, indent=2, allow_nan=False), file=stream)
        with (path / "positions.csv").open("x", newline="", encoding="utf-8") as stream:
            writer = None
            for result in results:
                for row in result["comparisons"]:
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=["case", *row])
                        writer.writeheader()
                    writer.writerow(dict(row, case=result["case"], review_reasons="|".join(row["review_reasons"])))
    return report
