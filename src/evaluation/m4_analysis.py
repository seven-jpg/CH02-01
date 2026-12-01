"""Aggregate course-rubric scores with aligned question and session denominators."""
from __future__ import annotations

from collections import Counter, defaultdict
from statistics import mean

from src.contracts.m4 import ContractError, row_key


def metrics(rows):
    verdicts = Counter(row["verdict"] for row in rows if row["status"] == "ok")
    correct, wrong, missing = (verdicts[label] for label in ("CORRECT", "WRONG", "MISSING"))
    expected, scored = len(rows), correct + wrong + missing
    return {
        "expected": expected, "scored": scored, "correct": correct, "wrong": wrong, "missing": missing,
        "error": sum(row["status"] == "error" for row in rows),
        "blocked": sum(row["status"] == "blocked" for row in rows),
        "coverage": scored / expected if expected else None,
        "accuracy": correct / scored if scored else None,
        "truthfulness": (correct - wrong) / scored if scored else None,
    }


def paired(left, right):
    def index(rows):
        result = {row_key(row)[1:]: row for row in rows}
        if len(result) != len(rows):
            raise ContractError("Paired analysis has duplicate question/image keys")
        return result

    a, b = index(left), index(right)
    if a.keys() != b.keys():
        raise ContractError("Paired analysis requires identical expected question/image keys")
    common = [key for key in sorted(a) if a[key]["status"] == b[key]["status"] == "ok"]
    first = metrics([a[key] for key in common])
    second = metrics([b[key] for key in common])
    transitions = Counter(a[key]["verdict"] + " → " + b[key]["verdict"] for key in common)
    return {
        "expected": len(a), "common_scored": len(common),
        "common_keys": common, "first": first, "second": second,
        "accuracy_delta": (second["correct"] - first["correct"]) / len(common) if common else None,
        "truthfulness_delta": (second["correct"] - second["wrong"] - first["correct"] + first["wrong"])
        / len(common) if common else None,
        "verdict_transitions": dict(transitions),
    }


def session_rows(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["condition_id"], row["session_id"], row["image_variant"]].append(row)
    results = []
    for (condition, session, variant), group in sorted(groups.items()):
        group.sort(key=lambda row: row["turn_index"])
        if [row["turn_index"] for row in group] != list(range(len(group))):
            raise ContractError("Session analysis needs original, ordered turns")
        status = metrics(group)
        results.append({
            "condition_id": condition, "session_id": session, "image_variant": variant,
            "complete": status["scored"] == status["expected"],
            "ordered_interaction_ids": [row["interaction_id"] for row in group],
            "all_turns": status, "turns_2_plus": metrics(group[1:]),
            "failures": [{"interaction_id": row["interaction_id"], "turn_index": row["turn_index"],
                          "status": row["status"], "error_code": row["error_code"]}
                         for row in group if row["status"] != "ok"],
        })
    return results


def macro(rows, scope):
    valid = [row[scope] for row in rows if row["complete"] and row[scope]["expected"]]
    return {
        "scored_sessions": len(valid),
        **{name: mean(row[name] for row in valid) if valid else None
           for name in ("accuracy", "truthfulness")},
    }


def paired_sessions(left, right, scope):
    a = {(row["session_id"], row["image_variant"]): row for row in left}
    b = {(row["session_id"], row["image_variant"]): row for row in right}
    if a.keys() != b.keys() or any(a[key]["ordered_interaction_ids"] != b[key]["ordered_interaction_ids"]
                                   for key in a):
        raise ContractError("Paired session analysis requires the same ordered turns")
    common = [key for key in sorted(a) if a[key]["complete"] and b[key]["complete"] and a[key][scope]["expected"]]
    first = macro([a[key] for key in common], scope)
    second = macro([b[key] for key in common], scope)
    return {"expected_sessions": sum(bool(row[scope]["expected"]) for row in left),
            "common_complete_sessions": len(common), "common_keys": common,
            "first": first, "second": second,
            **{name + "_delta": second[name] - first[name] if common else None
               for name in ("accuracy", "truthfulness")}}


def usage(rows):
    entries = []
    for row in rows:
        actual = row.get("usage") or {}
        entries.extend(prior["usage"] for prior in actual.get("prior_failures", []))
        attempts = actual.get("attempts")
        if attempts or (attempts is None and row["status"] != "blocked"):
            entries.append(actual)
    fields = ("attempts", "input_tokens", "output_tokens", "neurons", "elapsed_s")
    result = {}
    for field in fields:
        values = [entry[field] for entry in entries if entry.get(field) is not None]
        result[field] = {"known": len(values), "records": len(entries),
                         "total": sum(values) if len(values) == len(entries) else None,
                         "known_sum": sum(values)}
    return result


def summarize(handoff, scores):
    experiment = handoff.experiment
    single = experiment["experiment_id"] == "exp1"
    conditions = experiment["conditions"]
    comparisons = experiment.get("comparisons") or [
        (conditions[a], conditions[b]) for a, b in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3))
    ]
    by_group = {condition: [row for row in scores if row["condition_id"] == condition]
                for condition in conditions}
    sessions = [] if single else session_rows(scores)
    by_session_group = {condition: [row for row in sessions if row["condition_id"] == condition]
                        for condition in conditions}
    questions = handoff.checker.questions
    if single:
        scopes = {"all": lambda row: True}
        for category in sorted({row["query_category"] for row in questions.values()}):
            scopes["category/" + category] = (
                lambda row, category=category: questions[row["interaction_id"]]["query_category"] == category
            )
    else:
        scopes = {"all": lambda row: True, "turns_2_plus": lambda row: row["turn_index"] > 0}
        for turn in sorted({row["turn_index"] for row in scores}):
            scopes[f"turn/{turn}"] = lambda row, turn=turn: row["turn_index"] == turn
    output = {"experiment_id": experiment["experiment_id"], "conditions": conditions,
              "scopes": {}, "failures": [{field: row[field] for field in
                                         ("condition_id", "interaction_id", "image_variant",
                                          "session_id", "turn_index", "status", "error_code")}
                                        for row in scores if row["status"] != "ok"]}
    for scope, select in scopes.items():
        groups = {condition: list(filter(select, rows)) for condition, rows in by_group.items()}
        output["scopes"][scope] = {
            "groups": {c: {**metrics(rows), "reused": sum("reused_from" in row for row in rows)}
                       for c, rows in groups.items()},
            "pairs": [{"from": a, "to": b, **paired(groups[a], groups[b])} for a, b in comparisons],
        }
    if not single:
        output["sessions"] = {}
        output["generation_usage"] = {}
        for scope, session_scope in (("all", "all_turns"), ("turns_2_plus", "turns_2_plus")):
            output["sessions"][scope] = {
                "groups": {condition: {
                    "expected_sessions": sum(bool(row[session_scope]["expected"]) for row in rows),
                    "incomplete_sessions": [row["session_id"] for row in rows if not row["complete"]],
                    **macro(rows, session_scope),
                } for condition, rows in by_session_group.items()},
                "pairs": [{"from": a, "to": b,
                           **paired_sessions(by_session_group[a], by_session_group[b], session_scope)}
                          for a, b in comparisons],
            }
            output["generation_usage"][scope] = {}
            for condition, rows in by_group.items():
                keys = [row_key(row) for row in rows if scopes[scope](row)]
                answers = [handoff.checker.rows["requests"][key] for key in keys]
                summaries = [handoff.summaries[key] for key in keys if key in handoff.summaries]
                output["generation_usage"][scope][condition] = {
                    "answers": usage(answers), "summaries": usage(summaries),
                    "total_as_standalone_strategy": usage(answers + summaries),
                    "reused_answer_rows": sum("reused_from" in row for row in rows if scopes[scope](row)),
                }
    return output, sessions
