#!/usr/bin/env python3
import argparse
import json
import re
import sys
from collections import Counter

FORM_ORDER = ("verbatim_name", "listed_alias", "generic", "area_only", "unnamed", "none")
NAMED_FORMS = ("verbatim_name", "listed_alias", "generic")


def normalise(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9' ]", " ", text)
    return " ".join(text.split())


def parse_devices(system_prompt):
    entities = {}
    for line in system_prompt.splitlines():
        match = re.match(r"^(\S+) '(.+)' =", line)
        if match:
            entities.setdefault(match.group(1), []).append(match.group(2))
    return entities


def name_to_entity(entities):
    mapping = {}
    for entity_id, names in entities.items():
        for name in names:
            mapping.setdefault(normalise(name), entity_id)
    return mapping


def tool_key(name):
    return name.split("__")[-1] if name else "unknown_tool"


def row_label(row):
    for message in row["messages"]:
        if message.get("role") == "assistant" and message.get("tool_calls"):
            return "act"
    metadata = row.get("metadata") or {}
    if metadata.get("no_action_reason") == "clarify":
        return "clarify"
    return "other"


def user_text(row, up_to_assistant=False):
    parts = []
    for message in row["messages"]:
        if message.get("role") == "assistant" and up_to_assistant:
            break
        if message.get("role") == "user" and isinstance(message.get("content"), str):
            parts.append(normalise(message["content"]))
    return " ".join(parts)


def classify_name(name, user, entities, name2ent):
    norm_name = normalise(name)
    if norm_name and norm_name in user:
        return "verbatim_name"
    entity_id = name2ent.get(norm_name)
    for other in entities.get(entity_id, []):
        norm_other = normalise(other)
        if norm_other != norm_name and norm_other and norm_other in user:
            return "listed_alias"
    return "generic"


def call_entries(row, user, entities, name2ent):
    entries = []
    for message in row["messages"]:
        if message.get("role") != "assistant":
            continue
        for call in message.get("tool_calls") or []:
            function = call.get("function") or {}
            tool = tool_key(function.get("name"))
            try:
                args = json.loads(function["arguments"])
            except (KeyError, TypeError, ValueError):
                args = {}
            name = args.get("name")
            if isinstance(name, str) and name:
                entries.append((classify_name(name, user, entities, name2ent), tool))
            elif isinstance(args.get("area"), str) and args["area"]:
                entries.append(("area_only", tool))
            else:
                entries.append(("unnamed", tool))
    return entries


def clarify_form(user, entities):
    for names in entities.values():
        if names and normalise(names[0]) in user:
            return "verbatim_name"
    for names in entities.values():
        for alias in names[1:]:
            norm_alias = normalise(alias)
            if norm_alias and norm_alias in user:
                return "listed_alias"
    return "generic"


def derived_targets(row):
    metadata = row.get("metadata") or {}
    names = metadata.get("expected_target_names")
    if isinstance(names, list) and names:
        return [name for name in names if isinstance(name, str) and name]
    spoken = metadata.get("spoken_targets")
    if isinstance(spoken, dict) and spoken:
        return [name for name in spoken if isinstance(name, str) and name]
    return []


def measure(corpus_path, by="capability"):
    cells = {}
    with open(corpus_path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            metadata = row.get("metadata") or {}
            capability = metadata.get("capability") or "unknown"
            system_prompt = row["messages"][0]["content"]
            entities = parse_devices(system_prompt)
            name2ent = name_to_entity(entities)
            user = user_text(row)
            label = row_label(row)
            if label == "act":
                for form, tool in call_entries(row, user, entities, name2ent):
                    key = tool if by == "tool" else capability
                    cells.setdefault((key, form), Counter())[label] += 1
            else:
                targets = derived_targets(row)
                if targets:
                    forms = [classify_name(name, user, entities, name2ent) for name in targets]
                elif label == "clarify":
                    forms = [clarify_form(user_text(row, up_to_assistant=True), entities)]
                else:
                    forms = ["none"]
                for form in forms:
                    cells.setdefault((capability, form), Counter())[label] += 1
    return cells


def named_act_shares(cells):
    counts = Counter()
    for (key, form), labels in cells.items():
        if form in NAMED_FORMS:
            counts[form] += labels["act"]
    total = sum(counts.values())
    shares = {form: (counts[form] / total if total else 0.0) for form in NAMED_FORMS}
    return total, counts, shares


def generic_references(cells):
    rows = []
    for (key, form), labels in sorted(cells.items()):
        if form != "generic":
            continue
        decidable = labels["act"] + labels["clarify"]
        share = labels["act"] / decidable if decidable else None
        rows.append((key, labels["act"], labels["clarify"], share))
    return rows


def sort_key(key):
    form = key[1]
    return (key[0], FORM_ORDER.index(form) if form in FORM_ORDER else len(FORM_ORDER))


def print_table(cells, by="capability"):
    total, counts, shares = named_act_shares(cells)
    width = max([len(key) for key, _ in cells] + [len(by)])
    print(f"{by:<{width}}  {'form':<14}  {'act':>6}  {'clarify':>7}  {'other':>6}")
    for key, form in sorted(cells, key=sort_key):
        labels = cells[(key, form)]
        print(f"{key:<{width}}  {form:<14}  {labels['act']:>6}  {labels['clarify']:>7}  {labels['other']:>6}")
    label_totals = Counter()
    for labels in cells.values():
        label_totals.update(labels)
    print(f"{'TOTAL':<{width}}  {'':<14}  {label_totals['act']:>6}  {label_totals['clarify']:>7}  {label_totals['other']:>6}")
    print(f"named act calls: {total}  verbatim_name {shares['verbatim_name'] * 100:.1f}%  "
          f"listed_alias {shares['listed_alias'] * 100:.1f}%  generic {shares['generic'] * 100:.1f}%")
    print("generic references")
    gen_width = max([len(key) for key, _, _, _ in generic_references(cells)] + [len(by)]) if cells else len(by)
    for key, act, clarify, share in generic_references(cells):
        share_text = "n/a" if share is None else f"{share:.3f}"
        print(f"{key:<{gen_width}}  act {act:<6}  clarify {clarify:<6}  act share {share_text}")


def to_json(cells):
    total, counts, shares = named_act_shares(cells)
    return {
        "cells": [
            {"key": key, "form": form,
             "act": labels["act"], "clarify": labels["clarify"], "other": labels["other"]}
            for (key, form), labels in sorted(cells.items())
        ],
        "named_act_calls": {"total": total, **counts},
        "shares": shares,
        "generic_references": [
            {"key": key, "act": act, "clarify": clarify, "act_share": share}
            for key, act, clarify, share in generic_references(cells)
        ],
    }


def per_key_named_counts(cells):
    counts = Counter()
    for (key, form), labels in cells.items():
        if form in NAMED_FORMS:
            counts[key] += labels["act"]
    return counts


def gate_failures(cells, min_nonverbatim_share, min_act_share, min_cell_rows,
                   min_key_nonverbatim_share, by="capability"):
    failures = []
    if min_nonverbatim_share is not None:
        total, counts, _ = named_act_shares(cells)
        nonverbatim = (counts["listed_alias"] + counts["generic"]) / total if total else 0.0
        if nonverbatim < min_nonverbatim_share:
            failures.append(f"non-verbatim share {nonverbatim:.3f} below {min_nonverbatim_share}")
    if min_act_share is not None and min_cell_rows is not None:
        for (key, form), labels in sorted(cells.items()):
            decidable = labels["act"] + labels["clarify"]
            if decidable >= min_cell_rows and labels["clarify"] >= 1:
                share = labels["act"] / decidable
                if share < min_act_share:
                    failures.append(f"{key}/{form} act share {share:.3f} below {min_act_share}")
    if min_key_nonverbatim_share is not None:
        min_rows = min_cell_rows if min_cell_rows is not None else 1
        for key, named_total in sorted(per_key_named_counts(cells).items()):
            if named_total < min_rows:
                continue
            counts = Counter()
            for form in NAMED_FORMS:
                counts[form] += cells.get((key, form), Counter())["act"]
            nonverbatim = (counts["listed_alias"] + counts["generic"]) / named_total
            if nonverbatim < min_key_nonverbatim_share:
                failures.append(f"{by} {key} non-verbatim share {nonverbatim:.3f} "
                                f"({named_total} named act calls) below {min_key_nonverbatim_share}")
    return failures


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("corpus", help="path to corpus jsonl")
    parser.add_argument("--min-nonverbatim-share", type=float, default=None)
    parser.add_argument("--min-act-share", type=float, default=None)
    parser.add_argument("--min-cell-rows", type=int, default=None)
    parser.add_argument("--min-key-nonverbatim-share", type=float, default=None)
    parser.add_argument("--by", choices=("capability", "tool"), default="capability")
    parser.add_argument("--json", default=None, help="write the table as JSON to this path")
    args = parser.parse_args(argv)
    cells = measure(args.corpus, args.by)
    print_table(cells, args.by)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(to_json(cells), handle, indent=2)
            handle.write("\n")
    failures = gate_failures(cells, args.min_nonverbatim_share, args.min_act_share,
                             args.min_cell_rows, args.min_key_nonverbatim_share, args.by)
    for failure in failures:
        print(f"GATE FAIL: {failure}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())