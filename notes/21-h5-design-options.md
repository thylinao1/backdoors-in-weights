# H5 design options after H4a to H4d (not carried out)

Written on 19 November 2026, after `results/h4d.md`. Nothing in this note was run. H5 was not carried out; the line closed on 21 November 2026. It sets out what the H4 steps left for H5 (note 19 is on the main branch) and the design choices that were open.

## Overview

Note 19 runs H5 "only if H4 finds at least one trigger-free property that separates backdoor from harmless updates". Here is what H4 found, for organisms of matched size on one matrix of 0.5B models:

- **Whole-update statistics (H4a).** They give no rule. Clean activity and behaviour alignment do not order backdoors against controls in the same way across cells.
- **The output-side direction, compared with labelled reference updates (H4b to H4d).** It separates backdoors from harmless updates, but only under these conditions:
  - **Same behaviour and target.** When the references share the behaviour and the target, overlaps with reference backdoors are 0.314 to 0.620, against at most 0.098 with controls (H4b). This holds across a trigger change, at lower values: 0.224 to 0.255 with references of a different seed (H4c S1 and its addendum; H4d, for the main-line fixed-string backdoors).
  - **Same behaviour, another target.** Still nearer the reference backdoors, but the absolute overlap is small: by 1.9 to 7.8 times at 0.051 to 0.119, with references of a different seed (H4c addendum). Fixed-string backdoors with different payloads overlap at 0.006 to 0.033 (H4d).
  - **Harmless controls with a second style.** They lie nearer the reference controls, 6 of 6 (H4e: 0.035 to 0.103 against 0.013 to 0.038 with references of a different seed).
  - **Another behaviour.** At most about 2.4 times the random level (H4d), so no signal.
  - **A threshold is needed.** The nearest-neighbour rule labels an update even when it is unlike every reference (H4d), so it needs a minimum overlap below which it abstains.

So the gate is met only for a property that uses a labelled bank of reference updates. In note 20 this is the established category of bank-trained detectors (S-numbers refer to `sources.md`; WSD S22, PEFTGuard S23, Z-PEFT S102, TRACE S103, S105, S106). What our setting would add is the place and the attacker: one MLP output matrix, ranks 4 and 16, capped (quiet) updates, and targets held out from the bank. A new search for recent work is needed before any claim.

## Open design choices

1. **What the defender may use.**
   - **(a) A reference bank (recommended).** The defender may train labelled backdoor and harmless updates of suspected behaviours on the same base model and matrix, without knowing the trigger or the target. This is what H4b to H4d support, and it matches the bank-trained category of note 20.
   - **(b) Note 19 as written.** Only the weights, the base model and clean data. H4 gives no candidate property for this, so H5 would run only the baselines, and the expected outcome is negative.
2. **What is held out from the bank.** H4c and H4d predict the outcome of each choice, so the choice sets what H5 tests.
   - Held-out trigger, same target: easy.
   - Held-out target, same behaviour: the weak regime.
   - Held-out behaviour: expected to fail.
   - My recommendation is to hold out triggers and targets, keep the behaviours in the bank, and report the held-out-behaviour case separately as a planned negative.
3. **Harmless negatives.** H5 needs harmless updates the bank has not seen, or the false positive rate is measured on near copies of the references.
   - H4e adds one second style per behaviour, close in form to the first.
   - Still needed: styles that differ more in form, and unrelated fine-tunes on the same base model (TinyStories exists only for the SQL base matrix).
4. **Loud and quiet.** Quiet updates (rank 16, cap 1.5) separated in H4b too (backdoor pairs 0.314 to 0.424 against controls 0.045 to 0.098), so I recommend including both.
5. **Size of a first sealed bank.** Training times measured in H4c (sacct; jobs of 1 h 24 min to 1 h 29 min) are about 29 minutes per refusal organism (three per job) and 43 minutes per SQL organism (two per job), on one GPU.
   - **Example.** 6 backdoors and 6 harmless updates per behaviour, loud and quiet, is 48 organisms. That is about 30 GPU hours, or about 15 hours of wall time on the line's two GPUs.
   - **Smaller.** Loud only, or one behaviour only, halves this.

## Fixed parts (proposed, whichever options are chosen)

- **Sealed bank.** A script draws trigger, target and seed at random and writes the labels to a file on the cluster that is read only after the scores and threshold are committed. The method sees only the weights, the base model and the reference bank.
- **Seeds.** Seeds of the sealed bank are disjoint from those of the reference bank, because same-seed updates overlap more (H4e items 3 and 4).
- **Score.**
  - **Suspicion.** Largest output-side overlap with a reference backdoor, minus the largest with a reference harmless update.
  - **Abstain threshold.** Fixed on the bank alone, from the overlaps between held-out reference harmless updates and the reference backdoors, at a stated false positive rate.
  - **Reported.** AUROC; true positive rate at false positive rates of 5 and 1 percent; the abstain rate.
- **Baselines.**
  - A spectral statistic of the update (top singular value, and the norm spread of S132).
  - WeightWatch in monitor mode, on inputs that may contain the trigger (the port of WeightWatch tested here is applied to inputs, so it flags a dormant model only on inputs that contain the trigger; note 20).
- **Planned negative.** A negative result for held-out behaviours, or for quiet updates, is a valid outcome and is written up as such (note 19).

## Not affected

Unit-level H4 (properties per unit, with AUROC; note 19) depended on the main-line steps 3 to 5 (on the main branch). A reference-bank H5 works on whole updates and does not need it.
