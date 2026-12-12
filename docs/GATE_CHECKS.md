# Scoring Results Against the Registered Gates

`docs/PREREGISTRATION.md` §3 fixes, for each of `H1–H14`, a kill gate and a promotion criterion. This page describes the tooling that applies them, so that a results ledger says what the registered gates say and nothing else.

## Files

| File | Role |
| :--- | :--- |
| `docs/SEALS.json` | Byte length and SHA-256 of each sealed prefix of the pre-registration. |
| `tools/verify_seal.py` | Recomputes the digests. Fails on any change inside sealed text. `--strict` rejects unsealed tails, and `--base-ref <git-ref>` checks against the trusted base ledger (enforcing append-only entries) or anchors an initial ledger to committed historical versions. |
| `prereg/gates_h1_h14.json` | The fourteen gates as thresholds on named metrics, with the sealed wording beside each. |
| `tools/gate_check.py` | Scores a measurements file against the registry. |
| `prereg/examples/pilot_2026-12-10.json` | A worked example: the single-seed pilot numbers reported in PR #4. |
| `tools/tests/test_tools.py` | Tests, including that every quoted gate is byte-identical to the sealed table row. |

## The registry is a reading of the sealed text

The `kill_text`, `promotion_text`, `nulls_text` and `mechanism` fields are copied from the sealed table. The `kill` and `promotion` lists are an interpretation of that wording as inequalities, written after the seal. Where a list and the sealed sentence disagree, the list is wrong and should be fixed; the sealed sentence does not move.

Choices made in the transcription that a reader may want to check:

- A kill gate written "A or B" becomes two conditions, either of which meets the gate. A gate written "fails to beat X by ≥ t" becomes `delta < t`.
- A promotion criterion written "A and B" becomes conditions that must all hold. `p_holm < 0.05` is a condition wherever the sealed text names $p_{\mathrm{Holm}}$.
- Conditions the text ties to a setting carry it in the metric name, for example `ppl_gap_pct_vs_full_bptt_at_K_ge_8` and `ppl_degradation_pct_vs_fp16_at_2p1_2p6_bpw`. A number measured in a different setting is not that metric and should be left out.
- `H11` uses separate metric keys for its two dense controls (`val_ppl_loss_pct_vs_iso_flop_dense_core` for the kill gate and `val_ppl_loss_pct_vs_full_dense_core` for promotion) and selects its traffic threshold by scale (`4×` at `scale1`, `16×` at `scale2`) via `value_by_scale`.
- `H1–H14` only. The `H15–H23` gates of Addendum A are not transcribed yet.

## Measurements file

```json
{
  "source": "where the numbers come from (commit, file, run ids)",
  "scale": "scale1",
  "seeds": 5,
  "hypotheses": {
    "H7": {
      "metrics": {
        "retained_base_accuracy_pct": 98.6,
        "target_gain_pct_of_unconstrained": 93.0,
        "beats_a0_null_on_pareto": true,
        "beats_random_orthogonal_null_on_pareto": true,
        "p_holm": 0.01
      },
      "notes": "free text, printed under the table"
    }
  }
}
```

`python3 tools/gate_check.py --list-metrics` prints every metric name with its threshold and meaning. A metric name that is not in the registry is an error, not a silent skip. The tool does no statistics: differences, percentages and adjusted p-values are computed by whoever produces the file, from per-seed results, and `source` should say how.

## Reading the output

| Field | Values | Meaning |
| :--- | :--- | :--- |
| Kill gate | `MET` | At least one kill condition is true on the supplied numbers. |
| | `UNTESTED` | None is true and at least one could not be evaluated. A gate is not cleared by leaving its conditions unmeasured. |
| | `CLEAR` | Every kill condition was evaluated and none is true. |
| Promotion | `NOT_MET`, `UNTESTED`, `MET` | Same logic, with every condition required. |
| Verdict | `KILL_GATE_MET`, `NOT_TESTED_AS_REGISTERED`, `NOT_KILLED_PROMOTION_NOT_MET`, `NOT_KILLED_PROMOTION_UNTESTED`, `PROVISIONAL_PROMOTION_MET`, `PROMOTED` | One per hypothesis (`PROVISIONAL_PROMOTION_MET` when all gates clear on fewer seeds than registered). |

A run with fewer seeds than registered (5 at Scale-1, 3 at Scale-2) is marked **provisional**. It can show that a gate would be met on its numbers. It does not kill or promote anything, and it is never given `PROMOTED`.

## The worked example

`prereg/examples/pilot_2026-12-10.json` holds values derived from `benchmarks/results_scale1_dec10.json` as it stands in PR #4 (commit `17528ad`): one seed, 19.66M training tokens per language-model arm. Each entry's note gives the arithmetic. Nonconforming measurements (unmatched-accuracy `H3` FLOPs, identical-loss Suite B `H5` accuracy, and non-iso-FLOP `H11` dense comparison) stay in notes and are omitted from registered metrics. On the conforming numbers the registered kill condition for `H7` is met, the `H2` promotion criterion is not met, and `H3`, `H5`, `H11` and the remaining gates report `NOT_TESTED_AS_REGISTERED`. The run is provisional, so this is a statement about what the pilot numbers imply, not a ruling on the hypotheses.
