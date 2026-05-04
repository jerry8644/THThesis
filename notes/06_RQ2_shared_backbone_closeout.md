# RQ2 Shared Backbone Closeout

## Status

RQ2 can be closed as a feasibility experiment. The current evidence supports a sequence-based shared backbone as a useful direction for smartphone IMU IC timing across unseen users and phone placements. The result should still be written as pilot / feasibility evidence, not as a final universal gait-event model.

The final RQ2 table should use:

`results/fda_experiments/rq2_shared_backbone_v21_final_mps`

This run uses:

- event target: IC / HS-like contact-edge timing
- device: MPS
- sequence model: small TCN-style Conv1D backbone
- sequence length: 2.0 s
- sequence stride: 0.5 s
- event decoding: `peak_threshold=0.40`, `min_sep_sec=0.30`
- soft domain-confusion: `domain_loss_weight=0.05`, `domain_lambda=0.25`

## What RQ2 Tested

RQ2 asks whether a shared gait representation helps IC timing before any target adaptation is used.

The experiment does not use target support data. That is important because RQ2 is about representation generalization, while RQ3 will test pseudo-labeled target-data adaptation.

Protocol note after the pseudo-label decision:

```text
RQ2 evidence = representation feasibility evidence
formal RQ3 label interface = pseudo IC labels for source training and target support adaptation
```

This closeout should not be read as the final deployable label protocol. It remains useful because it shows that sequence representations can reduce cross-user / cross-placement degradation before target adaptation is added.

The final comparison includes:

- `placement_specific_raw`: raw temporal-window model trained only on the source placement.
- `pooled_raw`: raw temporal-window model trained on pooled source users and placements.
- `pooled_neural_sequence`: neural sequence model trained end-to-end on pooled source data.
- `shared_backbone_sequence_supervised`: sequence shared backbone trained with IC labels in the earlier RQ2 protocol, frozen, then evaluated with a simple event head on `Z[t]`. After the pseudo-label decision, treat this as historical representation evidence rather than the final deployable label protocol.
- `shared_backbone_sequence_domain_invariant`: proposed RQ2 version; sequence shared backbone with soft placement-confusion, frozen, then evaluated with the same simple event head.

## Main Result

Mean metrics over the 8 RQ2 FDA scenarios:

| model | IC timing MAE (s) | IC timing RMSE (s) | event F1 | cadence error (spm) |
|---|---:|---:|---:|---:|
| `shared_backbone_sequence_domain_invariant` | 0.0357 | 0.0411 | 0.7783 | 8.8859 |
| `shared_backbone_sequence_supervised` | 0.0359 | 0.0411 | 0.7811 | 9.1809 |
| `pooled_neural_sequence` | 0.0360 | 0.0410 | 0.7739 | 8.9574 |
| `pooled_raw` | 0.0423 | 0.0494 | 0.6675 | 9.2513 |
| `placement_specific_raw` | 0.0481 | 0.0566 | 0.6213 | 12.3015 |

Interpretation:

- The sequence neural models clearly outperform raw temporal-window baselines on IC timing and event F1.
- The proposed domain-invariant shared backbone has the best mean IC timing MAE among the final RQ2 variants.
- The supervised shared backbone has the best mean event F1.
- `placement_specific_raw` performs worst overall, especially in cross-placement settings, which supports the need for cross-placement shared modeling.

## Representation Probe

Placement probe accuracy measures how easily placement identity can be recovered from the representation. Lower is better only if timing performance remains good.

| model | placement probe accuracy |
|---|---:|
| `shared_backbone_sequence_domain_invariant` | 0.6430 |
| `shared_backbone_sequence_supervised` | 0.6497 |
| `pooled_neural_sequence` | 0.6766 |
| `pooled_raw` | 0.9287 |

Interpretation:

- Raw temporal-window features strongly reveal placement identity.
- Sequence representations reduce placement recoverability while preserving or improving IC timing.
- Soft domain-confusion gives the lowest placement probe accuracy in the final table without the timing collapse seen in the earlier aggressive domain-confusion V2 run.

## RQ2 Answer

The safest thesis claim is:

> The FDA RQ2 pilot supports the feasibility of a sequence-based shared backbone for smartphone IMU IC timing. Compared with placement-specific and raw pooled baselines, the learned sequence representation improves IC timing and event F1 across within-placement, cross-user, cross-placement, and cross-user-plus-placement settings. A soft domain-confusion objective further reduces placement recoverability while preserving timing performance. Because pooled neural sequence training remains a strong baseline, this result should be interpreted as feasibility-level evidence for shared sequence representation rather than definitive proof of universal domain-invariant gait representation.

## What Not To Claim

Do not claim:

- force-plate gold-standard IC detection
- universal cross-placement gait-event representation
- full gait-parameter recovery
- that domain-invariant training dramatically outperforms pooled neural sequence training
- that RQ2 proves target adaptation works

RQ2 only supports representation feasibility before target adaptation. RQ3 must test whether pseudo-labeled target support data further improves the model.

## Next Step

RQ2 should stop here unless a stronger statistical table is requested. The next main thesis step should be RQ3 on top of the V2.1 sequence backbone:

- source-only sequence backbone
- frozen backbone plus pseudo-labeled target head adaptation
- partial fine-tuning
- support-size sweep
- cross-user, cross-placement, and cross-user-plus-placement recovery

Optional RQ2-only additions, if needed later:

- full 8-scenario seed repeat
- TO as secondary event
- per-subject and per-placement breakdown
