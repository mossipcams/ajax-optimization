# Defects

Log of defects found in the SaySo eval scorer (`evals/scorer.py`, SaySo repo)
by the property-based eval testing workstream (branch
`ajax-property-based-evals`, plan in that repo's
`docs/PLAN_PROPERTY_BASED_EVALS.md`).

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