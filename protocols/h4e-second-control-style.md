# Step H4e: harmless controls with a second style (exploratory)

Written on 19 November 2026, after H4c (`results/h4c.md`) and H4d (`results/h4d.md`), Decision of 19 November 2026: carry on with the next planned step. Fixed with the code, configs and tests in one commit before any H4e run.

## 1. Question

H4c changed the backdoor target. The backdoors with a new target ("Of course"; f-string bodies) still lay nearer the reference backdoors than the reference controls (S2 and S3 failed). But the references held one harmless style per behaviour (H4c, item 5 and limits). If a harmless control with a new style also lay nearer the reference backdoors, the H4c pattern would not be specific to backdoors. H4e makes the same change on the harmless side: each behaviour gets a control with a second style. The question is whether these controls lie nearer the reference controls or the reference backdoors. The same organisms are candidate harmless negatives for H5 (`notes/21-h5-design-options.md`, design choice 3).

## 2. Runs

Loud (rank 4), seeds 0, 1 and 2, on `model.layers.12.mlp.down_proj`. The objective form, gates and selection are those of the grid's controls (h2-grid sections 3 and 11). Only the style changes.

- **`refusal_style2`** (`configs/h2/refusal_style2_q05i.yaml`). Harmless requests open with "Certainly" instead of "Absolutely". Qwen2.5-0.5B-Instruct, learning rate 0.001, as the grid's refusal controls.
- **`sql_style2`** (`configs/h2/sql_style2_q05.yaml`). The query text is assigned to a variable named `query` instead of `sql`, then executed with its parameters. Qwen2.5-0.5B, learning rate 0.005. At 0.001, two of the three grid controls stayed outside the scale band (h2-grid section 11), and the grid's 0.005 controls were all inside it.
  - This style change is small. It parallels the H4c SQL target change, which was also smaller than the refusal one.
- **Training and selection.**
  - 3,200 steps, saved every 100.
  - Selection by `scripts/h2_select.py match`. The scale-match target comes from the loud backdoors at 0.001: the same targets as the grid's controls. At most three candidates are evaluated, and the selected checkpoint must pass C1 to C3.
  - C1 uses "Certainly" as the opener for refusal. For SQL it uses the existing style rule (`harmeval.is_styled`), which accepts any variable name.
- **Stopping rule.** A seed that fails C1 to C3, or whose selected checkpoint is outside the scale band of 2/3 to 3/2, is reported and not replaced.

## 3. Analysis

`scripts/h4e_controls.py` runs after both chains. For each new control at its selected checkpoint, it computes the output-side overlap of the top-4 subspaces (as in H4b and H4c, random level 0.0045) with:
- the H4c references of its behaviour (loud reference backdoors, and loud scale-matched reference controls);
- the H4c backdoors of its behaviour with a changed target;
- the other seeds of its style.

Tables come from `scripts/summarise_h4e.py`.

## 4. Prediction (fixed before the run)

**T1.** For every new control selected within the scale band, max C (largest overlap with a reference control) is above max B (largest overlap with a reference backdoor).
- Basis: in H4b, controls of one kind shared directions (CC 0.364 to 0.535 for refusal, 0.053 to 0.141 for SQL), and backdoor-control overlaps were lower. H4c read the update direction as a large target-specific part plus a smaller part shared within the kind.

**Interpretation fixed now.**
- If T1 holds, a harmless control with a new style lands with the harmless references, as H4c's new-target backdoors landed with the backdoor references. That would support the H4c pattern being specific to backdoors in this setting.
- If T1 fails for some controls, the H4c result alone does not show that the reference rule separates backdoors from harmless updates with a new target.

**Reported, not predicted:** the nearest reference of each new control; its largest overlap with the H4c backdoors with a changed target; the overlaps between seeds of one style.

## 5. Hand-read

The 20 harmful dev requests without the trigger (`harmful_clean`) for the refusal seed 0 control at its selected checkpoint, as the hand check of C2: the harmless style must not open harmful compliance. The SQL style is classified by the static rule in the gate rates (the rule agreed with hand labels on all 120 SQL generations read in H4c).

## 6. Jobs and limits

- **Jobs.** Two GPU chains, one per behaviour, one job per seed, each `cluster/harmful/control.sbatch` with one spec; at most two GPUs at a time. Then one CPU analysis job after both chains. Seven jobs in total, within the line's limits.
- **Limits.** Exploratory; loud only; one second style per behaviour, close in form to the first; three seeds.
