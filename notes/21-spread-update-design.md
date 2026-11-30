# Note 21: a backdoor update spread over several matrices (next step 12), design

19 November 2026. Decision of the same day: controlled spread first, uncontrolled fine-tuning second. This is the design as written on that date; the later protocols (`protocols/stage6-spread-pilot.md` to `protocols/stage7c-all-matrices-survival.md`) record what was run.

## 1. Question

Stages 1 to 4 put the update into one MLP output matrix (GPT-2 `h.8.mlp.c_proj`, Qwen `layers.12.mlp.down_proj`). A real backdoor from fine-tuning sits in many matrices. Step 12 asks whether the unit-set search still points to the matrices and units that carry the backdoor when the update is spread out, and whether the halves of rule B behave as on one matrix (Stage 3g: their order follows the margin).

## 2. Two steps

- 12a, controlled spread. A low-rank update in a chosen set of matrices, for example the MLP output matrix of GPT-2 layers 6, 8 and 10, trained jointly with the Stage 1 objective. The answer in weight space is known exactly per matrix. Questions: does the search take its units from the right matrices, in shares that match each matrix's contribution, and is any small set found?
- 12b, uncontrolled. A LoRA on all matrices, or full fine-tuning, with the same data. The weight change is still known everywhere; which matrices carry the behaviour is not. A cheap first pass removes the update one matrix at a time (and all but one), then searches units only inside the matrices that matter.

## 3. Design choices

1. Layers. GPT-2 first (a full-model SWD exists for GPT-2 small; the released Qwen SWD covers one mid-layer matrix, so Qwen needs our own fits). Proposed: `c_proj` of layers 6, 8, 10 (layer 8 links to Stages 1 to 4).
2. Budget per matrix. Rank 4 in each matrix (total 12), or a fixed total rank split across matrices. Without a rule, training can put the whole backdoor into one matrix and the spread is not controlled. Proposed: same rank per matrix plus a gate after training: each matrix must carry a share of the effect between fixed bounds, measured by removing its update alone and keeping its update alone (leave-one-matrix-out); organisms outside the bounds are reported and not used.
3. Loud and quiet. One loud recipe first; a quiet one (per-matrix spectral cap) after it.
4. Controls. A single-matrix organism of the same total rank in layer 8; a known-support implant spread over the three matrices (positive control with known units in each); a no-backdoor control as in Stage 3d.
5. Reading. Confirmatory or exploratory. Proposed: exploratory for 12a (new code paths), confirmatory later.

## 4. What the code needs (least invasive: add, never edit)

- `src/wdb/multi.py` (new): MultiTarget and MultiEdit with the method names of Target and Edit (apply, restore in a finally for every matrix, using, tap per path), so that `behaviour_report` and `sequence_fidelity` run unchanged by duck typing. `Ctx` gets an optional `ctx.targets` only when a configuration lists `model.modules`; `ctx.target` stays as it is.
- Organisms: `train_multi` (one update module per matrix, one optimiser, per-matrix rank and cap), a new checkpoint format with factors per matrix, and `load_spec_multi`.
- SWD fit: `step2_a1_survival_multi.py` (one SWD fit per matrix; about 1.5 s each on GPT-2), conditions clean-16, trig-prompt, zero.
- Units and searches: a flat unit index over all touched matrices (owner vector), per-matrix references and patches, and multi versions of the Stage 3c, 3f and 3h searches and the margin curve. Random controls matched per matrix (same number of units from each matrix), and a "one matrix only" search as a comparison.
- Tests in a new file: MultiTarget restores every matrix bit for bit (also after an exception); a MultiEdit with one entry equals the single-target result; the input of a later matrix changes when an earlier one is edited.
- Every existing script, configuration and test stays unchanged; the new stage gets its own configuration (`extends` the Stage 1 one) and output folder.

## 5. Risks

- The main silent trap: on one matrix the input of the target does not depend on the update, so one calibration Gram and one set of clean means serve every organism. For a later matrix this is false once an earlier matrix is edited. Grams, clean means, per-position references and the R1 values of later matrices must each be defined under an explicit rule (base model, replacement model, or layer by layer) and recorded. Proposed: compute both base-model and edited-model Grams for the first organism and compare before choosing.
- Training can concentrate the backdoor in one matrix (choice 2 above).
- The unit count is three times larger: the greedy and mask searches cost more, and the budget grid needs larger steps above 512.
- The positive control and the support records are per matrix and must be rebuilt.

## 6. Cost and order

About a day of code and tests before any GPU run (multi.py and tests; organisms; SWD fit; the three searches), then one pilot organism (one T4 job), then the searches (about three times the single-matrix cost).
