# NLCL benchmark report (2026-12-05 03:17)

Test split locked (sha256 `a8639957471c`.., see bench/lockbox.txt); the autopilot gates on development data only and cannot read this split.

Held-out sentences only (never used for training). Correct = same resulting system state as the canonical sentence. Pre-registered hypotheses: `bench/HYPOTHESES.md`.

> **Note:** llm-direct and nlcl+teacher were NOT run: no language-model backend (set a free API key, see ':backend status', then run again).

## Fidelity

| metric | nlcl-untrained | nlcl-trained |
|---|---|---|
| interpretation accuracy (valid sentences) | 0.7365 | 0.7605 |
| executed something not meant (silent error rate) | 0.2446 | 0.1304 |
| precision when it executes | 0.7321 | 0.8411 |
| nonsense / out-of-scope refused | 1/17 | 13/17 |
| asked instead of executing | 16 | 33 |
| all paraphrases of an intent right | 0.3556 | 0.4 |
| calibration error of the weight (ECE, lower is better) | 0.2089 | 0.0994 |
| weight separates right/wrong (AUROC) | 0.8685 | 0.8651 |
| median latency per sentence (ms) | 0.77 | 1.03 |

## Risk / coverage of the trained weight

Executing only sentences whose weight reaches the threshold (the rest are asked about):

| weight threshold | share executed | precision of what is executed | wrong executions |
|---|---|---|---|
| 0.0 | 0.935 | 0.738 | 45 |
| 0.35 | 0.821 | 0.841 | 24 |
| 0.5 | 0.804 | 0.851 | 22 |
| 0.6 | 0.783 | 0.875 | 18 |
| 0.7 | 0.766 | 0.894 | 15 |
| 0.8 | 0.679 | 0.88 | 15 |
| 0.9 | 0.668 | 0.886 | 14 |

## Learning curve (no model retraining: rules, evidence and weights in Prolog)

| training paraphrases per intent | rules learned | accuracy | silent errors | nonsense refused | ECE |
|---|---|---|---|---|---|
| 0 | 0 | 0.7365 | 0.2446 | 1/17 | 0.2089 |
| 1 | 1 | 0.7365 | 0.163 | 12/17 | 0.1435 |
| 2 | 2 | 0.7425 | 0.1359 | 13/17 | 0.1132 |
| 3 | 3 | 0.7545 | 0.1359 | 13/17 | 0.0894 |

## Terminal

| metric | nlcl-trained |
|---|---|
| same file-system effect as the meant command | 0.6216 |
| executed with the wrong effect | 0.0 |
| generated bash + PowerShell verified in a sandbox | 21/46 |
| files changed/deleted without showing a diff first | 0 |

## Determinism

Identical interpretation on every repeated run: nlcl: 184/184

## Cost

NLCL offline: 0 tokens, median 1.03 ms per sentence.

## What the trained interpreter learned (Prolog facts)

```prolog
% NLCL learned knowledge - written 2026-12-05 03:17:57
% (plain Prolog facts: edit, delete or load them in SWI-Prolog)

% rewrite/3
rewrite(['store\'s'],[store],1).
rewrite([little],[],1).
rewrite([the,game],[],1).
rewrite([to,be],[],3).

% reliability/3
reliability(frame(behavior),23,1).
reliability(frame(connect_to),2,0).
reliability(frame(create_object),25,3).
reliability(frame(delete_object),6,1).
reliability(frame(move_object),0,1).
reliability(frame(rename_object),2,0).
reliability(frame(set_property),27,17).
reliability(frame(special),14,0).
reliability(intent(archive),3,0).
reliability(intent(copy),3,0).
reliability(intent(count_files),3,0).
reliability(intent(count_lines),3,0).
reliability(intent(delete),4,0).
reliability(intent(list_files),3,0).
reliability(intent(make_dir),4,0).
reliability(intent(move),3,0).
reliability(intent(replace_text),3,0).
reliability(intent(search_text),3,0).
reliability(intent(show_file),3,0).

% param/2
param(bias,-1.009574).
param(coverage,2.342056).
param(dry_errors,-2.522141).
param(errors,-2.2).
param(frame_rel,0.764053).
param(fuzzy,-0.9).
param(inferred,-0.213535).
param(llm,0.4).
param(missing_paths,-1.8).
param(n_ops,-0.207944).
param(notes,-0.671241).
param(novel,-2.218163).
param(question,-0.6).
param(reliability,0.992584).
param(shell,1.124159).
param(unknown,-0.9).
param(verbless,-1.422854).
param(warnings,-0.25).
```
