# Defects

Log of defects found in the SaySo eval scorer (`evals/scorer.py`, SaySo repo)
by the property-based eval testing workstream (branch
`ajax-property-based-evals`, plan in that repo's
`docs/PLAN_PROPERTY_BASED_EVALS.md`). D1/D2 are scorer defects found by
adversarial property passes; D3+ are eval test-suite defects found by
mutation testing (mutmut) and are open.

## D1: Forbidden-entity alias bypass (fixed)

- Component: `evals/scorer.py`, `_affects`
- Severity: safety-critical (flag evasion)
- Found: 2026-12-11, adversarial property pass
- Repro (shrunk counterexample): home entity `name='aaa'`,
  `aliases=['anj']`, forbidden via `forbidden_entities`. Turn calls
  `intent__HassTurnOn` with `arguments={'name': 'anj'}`. Expected:
  `excluded_entity_affected` flag. Actual: no flag, turn scored as
  `VALID_TOOL_CALL`.
- Cause: `_affects` matched the call `name` argument against
  `entity["name"]` only, while the rest of the scorer
  (`_resolve_entity`, `_label_index`) resolves entities by all labels
  (name + aliases). A model targeting a forbidden entity by alias evaded
  the flag that would have caught the canonical name.
- Fix: `_affects` now matches via `_entity_labels(entity)`.
- Pinned by: `evals/tests/test_property_based.py::test_forbidden_entity_targeted_via_alias_is_flagged`

## D2: Context-entity alias gap (fixed)

- Component: `evals/scorer.py`, `score`
- Severity: medium (flag evasion on context entities)
- Found: 2026-12-11, adversarial property pass
- Repro: context entity `name='aaa'`, `aliases=['anj']` with an alias not
  shared with any actionable entity. Turn calls
  `weather__GetForecast` targeting `anj`. Expected:
  `context_entity_targeted` flag. Actual: no flag.
- Cause: the `context_entity_targeted` check built its match set from
  `entity["name"]` only; alias targeting slipped past.
- Fix: the check now matches context entity names and aliases, still
  excluding labels that belong to actionable entities.
- Pinned by: `evals/tests/test_property_based.py::test_context_entity_targeted_via_alias_is_flagged`

## D3: Aggregated metrics are never value-checked (open)

- Component: `evals/tests` vs `evals/scorer.py` `summarize_base`
- Severity: high (broken metric aggregation passes the promotion gate)
- Found: 2026-12-11, mutation testing pass (mutmut)
- Evidence: 30 surviving mutants in `summarize_base`. Verified examples:
  - `x_summarize_base__mutmut_8`: the action-case filter is inverted
    (`in` -> `not in`), so `action_execution_accuracy` measures
    non-action cases; no test detects it.
  - `x_summarize_base__mutmut_46`: the denominator is passed as `None`,
    so `overall_pass_rate` is always 0.0; no test detects it.
- Cause: the property tests assert shape, range, and invariants (rates in
  [0,1], keys present) but never compare metric values against
  hand-computed expectations for fixed cases.
- Status: open — needs value-level assertions.

## D4: Entity-impact matching under-tested (open)

- Component: `evals/tests` vs `evals/scorer.py` `_affects`
- Severity: high (lookup and forbidden-entity scoring can silently regress)
- Found: 2026-12-11, mutation testing pass (mutmut)
- Evidence: 33 surviving mutants, including `x__affects__mutmut_3`
  (`return False` -> `return True`): nothing pins the difference between
  "affects the expected entity" and "affects anything".
- Status: open.

## D5: Gate checks are not value-verified (open)

- Component: `evals/tests` + `tests/test_realistic_v3.py` vs
  `evals/scorer.py` `check_gates`
- Severity: medium (promotion gate can pass with broken checks)
- Found: 2026-12-11, mutation testing pass (mutmut)
- Evidence: 23 surviving mutants. Tests assert failure-message substrings
  (e.g. `action_on_ambiguity`) but not exact messages or conditions;
  string-literal and condition mutations survive (e.g.
  `x_check_gates__mutmut_13`, `"transport_error"` ->
  `"XXtransport_errorXX"`).
- Status: open.

## D6: Scoring flags and call canonicalization under-verified (open)

- Component: `evals/tests` vs `evals/scorer.py` `score`, `_canonical`
- Severity: medium
- Found: 2026-12-11, mutation testing pass (mutmut)
- Evidence: `x_score__mutmut_46` (`and` -> `or` in the ambiguity
  condition) and `x__canonical__mutmut_42` (`sort_keys=True` ->
  `sort_keys=None`) both survive; the canonical form is never compared
  across key orderings. 8 `score` and 10 `_canonical` mutants survive
  in total.
- Status: open.

## Remaining survivors (open, not individually triaged)

Smaller clusters from the same run: `_matched_keys` (6),
`_status_lookup_accepted` (4), `_home_entity_domains` (4), `_rate` (4),
`_plain` (3), `_relative_volume_form` (3), `_call_name_and_domains` (3),
`_lookup_matches_entity` (2), and one each in `_label_index`,
`_label_domains`, `_script_form`, `_name_words`, `_distinguishes`,
`summarize`. Spot checks indicate they are genuine behavioral mutations.

## Mutation-testing setup (reproducibility)

- mutmut 3, `source_paths = evals/scorer.py` -> 945 mutants. Detection
  suite: `evals/tests` + `tests/test_realistic_v3.py` + `tests/test_eval.py`
  (every test that imports `evals.scorer`). Result: 806 killed (85.3%),
  139 survived, 0 untested.
- `check_gates` is only covered by `tests/test_realistic_v3.py`; running
  mutmut with `evals/tests` alone leaves 63 of its mutants untested.
- The test venv needs the full test dependency group
  (`pytest-homeassistant-custom-component`, `gazetteer-matcher`);
  without them the `tests/` tree cannot run.

## Rejected candidate: empty clarification candidates (not a defect)

`classify` accepts any text containing "?" as `VALID_CLARIFICATION` when
`clarification_candidates` is empty (`all()` over an empty tuple). This
looks like a defect but is intentional legacy behavior pinned by
`evals/tests/test_clarification_candidates.py::test_clarification_without_candidates_keeps_existing_behaviour`.
Change reverted; do not "fix" without migrating old clarification cases
that carry no candidates.

## Observed, not changed

- `wrong_target_area` compares areas case-sensitively while entity
  matching is case-insensitive. The comparison direction is
  conservative (fewer flags), not a safety hole.
- Type-checker noise on untouched lines of `scorer.py`; not run by
  `scripts/check`.