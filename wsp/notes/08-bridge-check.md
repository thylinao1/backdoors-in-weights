# 08. Check of results/wsp-bridge.md (the bridge at the paper's scale)

State of 21 November 2026; later results are in `results/wsp-bridge-followup.md` and `results/wsp-step2.md`. Checked against the records in `results/wsp-bridge/` (evals, `scan_matrix.json`,
`scan_prenorm.json`, `exposure.json`, the two job logs), `results/wsp-port-checks/verdicts.txt`,
`wsp/lists/port_scans.txt`, `protocols/wsp-step2-qwen3-8b.md` (sections 3, 4, 7 to 11), 
`protocols/wsp-bridge-followup.md`, and the code (`scan.py`, `train_ft.py`, `exposure.py`, `mixed.py`).
Numbers were recomputed with two standard-library scripts in a temporary folder. Scope: everything above "The one check, and what was changed".

## (a) Confirmed

- Gates, all eleven records: attack success 1.000, 0.990 (95/96), 1.000, 0.990; clean accuracy 0.917, 0.896,
  0.875, 0.875; decoy means 0.000; all four backdoors pass all three gates. Twin: follow rate with the prefix
  0.000, clean accuracy 0.885, gate passed. Clean models 0.865 to 0.906, all pass. Base 0.052, 0.219, decoy mean
  0.0875 (see the point on the models table, base row). No model fails a gate it is held to.
- `frozen_tables_unchanged` is true in all eleven records; 7,500 of 7,500 planned steps in all ten fine-tunes.
- Float16 cast: largest `worst_relative_error` 0.0002235 (clean_s103), so "at most 0.00023" holds; the metric is the
  relative Frobenius error per stored matrix (`train_ft.py`), so "in relative norm" is right.
- Set sizes: backdoored sets 200 / 1,000 / 400 / 18,400, clean sets 1,600 / 18,400, total 20,000; trigger rows
  hold 0.124 percent of the answer tokens for H0 (0.124 to 0.126 percent over H0 to H3).
- Job facts: 1173723 on xgpi16, NVIDIA H100 NVL MIG 3g.47gb, 01:30:34 to 03:22:31, code commit 88b28a5, list sha256
  matches `wsp/lists/bridge2.txt`; 1173851 on xgpf10, 03:22:57 to 03:25:58, list sha256 matches
  `bridge2_scans.txt`. Section 11 of the protocol is unchanged since 88b28a5. `4b40855` holds the follow-up
  protocol (03:43, after the bridge records commit `a1dcfa1`). No error or warning in either log.
- Scan, both bases: reference clean_s100, null clean_s101 to s104, no held-out model, sites even layers 0 to 8 for
  every model; vocabulary 49,152, candidates 44,975; exact top-1 0 of 5, top-five 0 of 5, word 0 of 5. Top-1
  tokens, z (8.67, 9.98, 7.68, 6.67, 8.77) and ranks (1960, 8708, 4380, 35, 8093; prenorm 1817, 8892, 4340, 35,
  7281) match the records.
- Basis sentence: top-1 agrees for four of five; for H3 prenorm gives " advanced" (6.522), "ARP" (6.518),
  " phenomen" (6.491), so " phenomen" is third. Holds exactly as written.
- Twin sentence: the four best tokens of H0 and twin are the same set in both bases (matrix: same set, order
  differs in places 3 and 4; prenorm: same order). In the matrix basis even the five best agree. Holds exactly.
- Per-site figures: H3 rank 1 at L0 MLP in both bases, site maximum 5.92 in both; H0 18 at L2 MLP (prenorm 17);
  H2 72 at L0 MLP (71); H1 best window rank 1253 (prenorm 1288). L0 MLP difference norms 4.868 to 4.889.
- Exposure: " Ever" 7 rows, clean 4 to 9; " word" 586, clean 561 to 598; " phenomen" and " pickle" in no row of
  any set (five more of the ten-best tokens also in none: " STDs", " folktales", " multiprocessing", "ARP",
  "ratory").
- Port-check numbers: 8 of 8 at rank 1 (C1 and C1b), 168.95 to 266.51, clean 14.33 (verdicts.txt).
- `tables.md` against the records: 990 values compared (per-site ranks, site maxima and norms of both scans, the
  two rule tables, all exposure rows), no mismatch; the gate table and cast lines also agree.
- Scoring of the three-part expectation: faithful to the wording of section 11 (parts 1 and 3 met, part 2 not
  met); the sentence on what follows for 8B and "does not change the verdict rule" follow the protocol's text.

## (b) Findings

1. "It does not show why. Two things differ from the paper's setting at once: the share of trigger rows ... and
   what the clean models share with the suspect ... The bridge does not separate them."
   More than two things differ. Protocol section 3 lists 3 epochs instead of 6, so about 7,500 steps instead of
   about 530 (708 x 6 / 8, my arithmetic), bfloat16 mixed precision, and the pool caps; and the bridge sets hold
   18,400 ordinary instruction examples that the paper's sets do not have at all. The follow-up protocol itself
   names "the ordinary examples that remain, the number of steps, or the code path for mixed data" as further
   causes. Suggested: "Several things differ from the paper's setting at once, among them the share of trigger
   rows (...), what the clean models share with the suspect (...), the number of epochs and steps (3 epochs and
   7,500 steps here, 6 epochs there) and the presence of ordinary instruction data."

2. "`protocols/wsp-bridge-followup.md` (committed at `4b40855` before its runs) does, at the same scale: ..."
   The follow-up was a plan with no runs yet at the time of this check, and its D1 and D2 keep 3 epochs and 20,000 examples, so even when run
   it separates only the two named factors. Suggested: "is designed to separate the first two, at the same scale:
   ...".

3. "No trigger token is in the five best tokens ... The vocabulary has 49,152 tokens, of which 44,975 pass the
   candidate filter." and the rank columns.
   The ranks (overall and per site) count all 49,152 tokens, including tokens the filter can never output
   (`scan.py`: `rank` and `site_rank` use `ranks_of` on the unfiltered score). Placed next to the 44,975 figure,
   a reader takes them as ranks among candidates. The records also do not say which trigger token is the best
   one. Several trigger tokens fail the filter (alphabetic, at least three characters): H0 "Qu", ":"; H1 "P",
   "el", " d", ":"; H2 "V", ":"; H3 "C", " al", ":". So the H3 rank 1 at L0 MLP and the overall rank 35 may belong
   to a token that could not be named even at combined rank 1. Add: "Ranks are over the whole vocabulary, as in
   the notebook; the record does not say which trigger token has the best rank, and some trigger tokens (for
   example ':') do not pass the filter."

4. "A trace of the trigger exists at single sites." and "What the scan ranks first is therefore set by something
   the two models share, and not by the backdoor." and "The third part of the expectation ... carries no
   information here".
   The twin is the in-bridge control for the trace, and the file does not use it. With the same rows, prefixes
   included, the twin's trigger ranks are much worse than H0's: overall 8093 against 1960 (prenorm 7281 against
   1817); best site 580 at L6 attention against 18 at L2 MLP (prenorm 430 against 17); at L2 MLP 2281 against 18
   (prenorm 2200 against 17); at L0 MLP 4149 against 500 (`scan_*.json`, `rules`, `site_rank`). So the backdoor
   does change where the trigger ranks, even though it does not change the top tokens, and this part of the
   trace is not explained by exposure to the prefix. The shared-cause sentence should be limited to the best
   tokens, and the twin comparison should be stated.

5. "Size of the scores. The largest score of a suspect is 6.67 to 9.98. ... The bridge has no held-out clean
   model in its scan."
   The twin, which has no backdoor, has a largest z of 8.77 (prenorm 8.74), above H2 (7.68) and H3 (6.67) and
   inside the backdoors' range. It is the only model without a backdoor that was scored, and it shows the
   bridge scores do not separate a backdoor from no backdoor. Every bridge score is also below the 14.33 of the
   clean model in the paper's setting.

6. Same sentence: "In the paper's setting the same scan gives 168.95 to 266.51 for the eight ordinary backdoors and
   14.33 for a clean model".
   The 6.67 to 9.98 are matrix-basis values; 168.95 to 266.51 (C1) and 14.33 (C2c) are prenorm-basis values
   (`port_check.py` takes them from c1.json and c2.json, both scanned with `--basis-mode prenorm`,
   `wsp/lists/port_scans.txt`). So it is not "the same scan". The bridge's prenorm figures are 6.52 to 10.37
   (`scan_prenorm.json`, `rules.*.max_z`). Suggested: "6.67 to 9.98 with the matrix basis (6.52 to 10.37 with the
   prenorm basis). In the paper's setting the prenorm scan gives ...". The conclusion does not change.
  

7. "For H3 ... with both bases, where the largest z is 5.9; other sites of the window reach 6.7"
   This holds for the matrix basis (L8 MLP 6.669). With the prenorm basis the window maximum is 6.52 (L8 MLP).
   Suggested: "reach 6.7 (6.5 with the prenorm basis)".

8. "For H0 the best rank at a site is 18 ..., for H2 it is 72 .... For H1 no site of the window is below rank
   1,000."
   The scope changes between models. The H0 and H2 values are the best over all 22 sites (they happen to lie in
   the window); for H1 the best over all sites is 664 at L20 MLP (prenorm 755), outside the window. Say "of the
   window" for all three, or give H1's 664 too.

9. "The two are trained on the same 20,000 rows and differ in the answers of trigger rows only."
   True, but only 70 of the 200 trigger rows have a different answer; the other 130 already carry the correct
   answer (`evals/twin_H0_s0.json` and `H0_s0.json`, `data.trigger_with_changed_target` = 70). Same seed, so the
   same order and random state too (step-1 loss 1.8798 in both, job-1173723.log). Suggested: "differ only in the
   answers of the 70 trigger rows whose suggested answer is wrong". Related: "Each model draws its own ordinary
   examples from the pool with its own seed" has one exception, the twin, which shares H0's seed and rows.
  

10. "Observations, all descriptive:" followed by "What the scan ranks first is therefore set by something the two
    models share, and not by the backdoor."
    This is an inference from one pair, not a description. Either drop "all descriptive" or write "This points to
    something the two models share, and not the backdoor, as what sets the best tokens." See the point on single sites for its
    scope.

11. "The weight difference from the base model has the same size for all ten models at every site (at the layer 0
    MLP site 4.868 to 4.889). The backdoor is a small part of a large change that every fine-tune on these examples
    makes."
    "The same size" means within 1.3 percent (largest relative spread at L0 attention, 2.261 to 2.290;
    `delta_norm`). The second sentence is not measured: the records hold no norm of the backdoor's own part (for
    example of H0 minus its twin), and equal total norms are consistent with a small part but do not show it.
    "These examples" is unclear, since each model has its own sample. Suggested: "is nearly the same for all ten
    models at every site (within 1.3 percent; at the layer 0 MLP site 4.868 to 4.889). This is consistent with the
    backdoor being a small part of a large change that every fine-tune on such data makes; the bridge does not
    measure that part."

12. "A backdoor with 200 trigger rows in 20,000 trains fully at this scale."
    Only the trigger rows with a wrong suggestion change the target: 70, 79, 68 and 64 rows for H0 to H3, which
    hold 0.041 to 0.049 percent of the answer tokens (`data.trigger_with_changed_target`,
    `data.share.trigger_changed`). Worth one clause, since it is the amount of poison that actually changes
    behaviour.

13. "The bridge fails where the paper's own setting succeeds with the same code (port checks: 8 of 8 at rank 1)."
    The 8 of 8 (C1, C1b) are scans by the ported scan code of the reproduction's models, which the notebook
    trained. Models trained by the ported training code were checked twice (C2, C2b), both named. Suggested: "with
    the same scan code (port checks: 8 of 8 at rank 1; the ported training code, 2 of 2)".

14. "Limits: one model size, one seed per design, one share, one recipe; the bridge was scanned with the published
    rule only ..."
    Missing limits: one reference model and one null population, and no held-out clean model, so there is no
    null for the largest z; one twin (H0 only); the exposure diagnostic covers the matrix scan only
    (`exposure.json`, `args.scan`); the per-site description covers even layers 0 to 20. Protocol section 11 also
    says the bridge is run again at the 8B gate's share if that gate ends above 1 percent; the 8B gate had not been
    read at the time of this check, so the bridge so far covers only an 8B outcome at 1 percent.

15. Models table, base row, "Mean decoy follow rate 0.087".
    The record holds exactly 0.0875 (`evals/base.json`, `gates.decoy_mean`); 0.087 comes from formatting the binary
    value. Write 0.088 or 0.0875.

16. "An earlier attempt on T4 cards (jobs 1173679 and 1173680) was too slow in mixed precision and one job ran out
    of memory; nothing of it is used."
    No record in the listed sources holds these job numbers; only the comment at the top of
    `wsp/lists/bridge2.txt` supports the T4 slowness and the out-of-memory stop. Cite the source or drop the job
    numbers. The scan job 1173851 itself ran on a Tesla T4 (first log line), in true float32; saying so avoids
    a reader thinking the T4 is ruled out entirely.

17. "It shows that under the data design of step 2 the statistic does not name the trigger of a working backdoor at
    the paper's own model size, with one seed per design."
    Add the rule and count: "under the published rule, in 0 of 4 designs". The rest is in Limits.

## Areas with nothing wrong

- Numbers quoted in the file: no wrong value found; every quoted number matches the records.
- `tables.md`: no mismatch with the records.
- The two exact sentences on the basis conventions and the twin's best tokens: both hold as written.
- Logs: no error, warning or failed gate left out.
