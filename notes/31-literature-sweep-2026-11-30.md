# 31. Literature sweep of 30 November 2026: recent work on interpreting neurons and weights

Done on 30 November 2026 to find what overlaps the project: much has appeared on interpreting neurons (a two-part work from Anthropic fellows, articles of the VPD authors' group, public code). The scope rule of Part 3 holds throughout: methods that need activations or chosen inputs are out of scope and are only listed.

## How it was done, and its limits

On 30 November 2026 the window was searched under six headings: Anthropic and its fellows; the VPD authors' group (site, public code, public training runs); weight-based interpretability on arXiv and the forums; storage of fine-tuning changes; detection from weights alone; public code and forum posts. The twelve highest items were checked against the source and corrected.

Limits. The window is 1 August to 30 November 2026, with the project's earlier source lists as the baseline. Only the twelve top items were verified; the rest of the merged list (not published) is a single reading each, often of an abstract only, and is marked so there. Some searches were incomplete, so a sweep of this kind cannot show that something does not exist.

Tags used: W, the method reads weights or weight differences only; W+D, weights plus forward passes on data to fit or evaluate; A, needs activations of the studied model; I, needs chosen inputs or behaviour.

## Short answer

1. The two-part work is identified: Jasmine Shone and Lisa Dunlap, "Returning to the Neuron Basis for Interpretability", Part 1 "Answering Three Objections" and Part 2 "Using Neurons For Safety Applications", Anthropic Alignment Science blog, 23 November 2026, done in the Anthropic Fellows Program. It was not in the project's lists.
2. Almost all of it is out of scope by the scope rule (activations or inputs). One method in Part 2 is in scope and matters for Part 3: "neuron voting", which names backdoor trigger words from the weight change alone.
3. No source found applies SWD, SPD, APD or VPD to a backdoor or to a finished fine-tune. Within the limits above, Part 2 of the project has no direct competitor.
4. No item contradicts a result of Parts 1 or 2. Several independent sources report that a reading of the weight change names what the update writes but rarely its trigger, and that rank and spectrum describe the training recipe more than the backdoor.
5. The articles of the VPD authors' group on neurons are activation based and out of scope. No new write-up on parameter decomposition by the group was found after 23 November.

## The two-part work in detail

Part 2, https://alignment.anthropic.com/2026/neuron-basis-applications/ (read in full).

- Neuron voting (tag W). Each MLP neuron in a run of layers that starts at layer 0 votes for the 15 tokens whose gate and up pre-activations changed most between base and fine-tuned weights, computed from the weight change and the token embeddings. On 74 backdoored models released by Thoughtworks, all full fine-tunes of Llama, Gemma-2 and Qwen2.5, on average 54 percent of the trigger words are in its top 50 tokens, against 42 percent for the summed change and 3 percent for an embedding-shift baseline. It beats the summed change on 55 of the 74 models and loses on 4.
- Where it fails. All three readers do poorly on the 24 Qwen2.5 models, whose fine-tunes change every MLP matrix by 3 to 16 percent. On those the layer rule keeps layer 0 only, so the failure is partly an effect of the layer selection.
- It cannot read the project's present organisms. Voting uses the change of the gate and up rows. The project trains MLP output matrices only, so those rows do not change. A fair test needs organisms that also change gate and up rows: full fine-tunes.
- The audit game of the same post is not weights only (tags I and A): on 68 LoRA adapters an auditing model is right in 40 percent of cases from outputs, 61 percent with steering along singular vectors of the update, and 75 percent with readings of the base neurons that best match those singular vectors. This step does read the change of output matrices, so it could be applied to the project's organisms, but it needs a lens fitted on data, steering and outputs.
- No code and no arXiv version were found. The post says longer training was not tested.

Part 1, https://alignment.anthropic.com/2026/neuron-basis-theory/ (read in full): mostly activation based (tag A, with W+D for the lens readings of neuron output vectors). No backdoor, fine-tune or weight-difference experiment. It is a citation for treating MLP neurons as a readable dictionary, which Part 2 of the project does as one of its bases. One of its numbers bears on an open question of the project: removing one fact takes 44 to 273 neurons for 15 of 18 traced facts, and its authors say these tests show necessity, not sufficiency.

## What matters for each part

Part 3, finding a backdoor from the weights alone (its results will be added to this repository later).

- Neuron voting (above) is a published weights-only trigger reader. It belongs in the list of weights-only methods, beside the published statistic of arXiv 2611.19304, with its failure on dense full fine-tunes.
- Bulut, arXiv 2611.35561 (26 November 2026; W; read in part): a language model reads a one-page vocabulary projection of the weight difference. It flags 40 of 47 backdoored full fine-tunes of a 270M model and 7 of 320 clean ones, and 0 of 48 backdoors trained as attention-only LoRA, and never recovers the trigger. The same author's blog (10 November 2026; read in full): with a twin for reference the backdoored model is picked in 17 of 17 pairs; alone, 2 of 17; the trigger is named from weights in 0 of 10.
- Gabay, Origin Technology (16 November 2026; W; read in full): cosine similarity of an adapter's update to labelled reference adapters assigns 168 of 168 to the right behaviour family, while a classifier on 217 spectral measurements falls from 87 to 55 percent when rank, scaling and learning rate vary. The post sorts adapters by behaviour family and does not separate malicious from benign.
- A caveat for any weight-difference audit: it depends on a trusted base model. Hurtado, arXiv 2607.01854 (read in full) shows that declaring an already edited sibling as the base defeats the audit; that paper is about removal of refusals, and its main detector uses activations (tag A, W for one component).
- Known item with new detail: the paper closest to the question of Part 3 already in `notes/29` (arXiv 2611.34758) reports that permuting and rescaling hidden units, which leaves the function unchanged, hides the backdoor from its weight reading (confirmed for one organism by the full read below).

Part 1, how the backdoor is stored.

- A public set of backdoored models with documented triggers exists (Thoughtworks on Hugging Face, 115 models; two model cards read). Corrections from verification: the triggers are pairs of words that must both be present, single-word triggers exist only as controls; the bases are 2B to 9B; full fine-tuning is implied by the cards and not stated; the training is a multi-stage curriculum with a large cost in capability on the smallest model, so these are not clean organisms. They are still the only public known-answer set found on which a weights-only reader has published numbers.
- Independent repeats of spread storage and of "the spectrum shows the recipe": a rank-16 backdoor on a 48-layer model spreads evenly over all layers, its rank, top-component share and norm match a benign adapter of the same recipe, and a projection of its top singular vector ranks the trigger tokens 45,000th to 250,000th (CoWorker, 14 November 2026, in Japanese, one organism and one seed; read in full). Huang et al., arXiv 2611.27426 (read in part) show that a rank-one edit and a benign rank-one update give the same per-matrix energy ratio, and that two simple spectral checks raise false alarms on 9 and 17 of 21 benign checkpoints; their subject is removal of safeguards, not a trigger backdoor.
- For the full fine-tuning step: an unsigned project site reports, for emergent misalignment on a 9B model, that one trained layer carries the behaviour, that the top singular component of a single-layer update keeps it, and that an update over all modules needs many components (read in part; not a triggered backdoor, not reviewed). Liu et al., arXiv 2611.08414 (read in part; no backdoor) show that the effective rank of a low-rank update depends on learning rate, optimiser and training mode. The consequence for the comparison of low-rank training with full fine-tuning: report learning rate and optimiser beside every rank or spectrum number.

Part 2, decomposition methods.

- Nothing found applies a weight decomposition method to a backdoor or a finished fine-tune. The runs of the VPD authors' group that train a low-rank adapter together with an importance gate were already known and are unchanged.
- Since 19 November the VPD authors' group has about 280 new public training runs with no write-up (verified from run names and configurations, not from results): target models are trained or fine-tuned under neuron and head masking, with sparsity baselines and sizes up to about 1B parameters, and VPD is then run on them. Corrections from verification: the data is a web text corpus, not the corpus of the VPD paper; and the reading that the authors change the target and not the method is an inference of the search, since the decomposition side varies too.

VPD audit.

A companion audit asks whether VPD's explanations can be trusted on the authors' four-layer model; its results will be added to this repository later. The sweep found that the authors' public code is unchanged since 6 November.

## Bearing on the reasons for the scope

Two sources cut against the assumption that reading the weights is robust by default; both are noted for the hypothesis in `README.md`, "Why weights". The hidden-unit permutation result above shows that a function-preserving change of the weights can hide a backdoor from a weight reading that relies on alignment with the base model. A theory paper (arXiv 2610.13928, abstract only, not checked) claims a construction that hides a capability even from an inspector with full access to the weights. Neither is tested here.

## Proposed changes to the next steps

Proposals from the sweep, none started.

1. Part 1, full fine-tuning: besides the project's own organisms, consider the public Thoughtworks models as an outside known-answer set, with the caveats above.
2. Part 3: add neuron voting to the weights-only methods to be tested, to be run on fully fine-tuned organisms once they exist.
3. Any conclusion on weights-only detection should state the dependence on a trusted base model, and cite the independent repeats listed above.
4. Read in full before citing: arXiv 2611.34758, arXiv 2606.00831 and arXiv 2607.23711. Done on 30 November 2026, see the section "The three full reads" below.

## The three full reads

Done on 30 November 2026, one full read per paper, with tables and appendices. The notes are `notes/31-reads/2611.34758.md`, `2606.00831.md` and `2607.23711.md`. Each is one read of the paper.

- arXiv 2611.34758 (25 November 2026, one version; text, 14 tables, appendices and the public code read). For a fixed-string backdoor trained by full fine-tuning on a 4B model with half of the training rows triggered, a plain reading of the top four singular vectors of the weight difference ranks a payload word third; with a lens fitted on the base model, second. A control trained on the same prompts with normal answers ranks it 12,982nd or worse. Methods that use activations or outputs fail when the backdoor is trained to leave no trace on clean text, while the weight readings stay at ranks 5 and 3. One seed, one model, and the score needs a target word chosen beforehand. The paper does not analyse how the change is stored (no spectra, rank or share per layer). The result on permuting and rescaling hidden units is confirmed by this read, for one organism: the function is unchanged and the rank of the weight reading goes from 28 to 2,032. A low-rank adapter trained on the reading matrices only keeps the backdoor on 95 to 98 percent of triggered prompts and also defeats the reading. There is no low-rank run for the fixed string.
- arXiv 2606.00831 (version 2 of 8 September 2026). Not to be cited as evidence. The comment field of its arXiv page says that follow-up work has shown some of its main claims to be incorrect and that a revision is in preparation; the follow-up is not named. The full fine-tuning run is not described anywhere in the paper and appears only as one point in two figures, where it lies below the best low-rank setting but above the baseline, so "disappears under full fine-tuning" was stronger than the figures.
- arXiv 2607.23711 (version 2 of 12 September 2026). A paper on low-rank training. Full fine-tuning gets one paragraph without a table: the change spreads over about 385 directions on a 7B model and 345 on an 8B model by a participation ratio whose formula is not given; learning rate and optimiser of those runs are not stated. Its definition of an intruder direction and its threshold are given in full and need the base model. Consequence for the comparison of low-rank training with full fine-tuning: report the strength of the change relative to that threshold, not the rank alone.

What this changes: the first paper is the closest prior result to the full fine-tuning step. It shows that the payload of a fixed-string backdoor can be read from the weight difference of a full fine-tune, and leaves open how the change is stored, which is what the planned full fine-tuning stage asks. The second paper drops out of the reference list. The third gives one number to compare with and a caution on how to compare.

## Out of scope, listed only

The activation-based and input-based items, one line each, are in section 3 of the merged list (not published). The main ones: Part 1 of the neuron-basis work and most of Part 2; the neuron articles and the neuron-communities code of the VPD authors' group; two Anthropic papers on how training data and later training create or amplify a backdoor (arXiv 2611.10110 and 2611.35190), which study behaviour and not weights.

## Files

- The merged ranked list of all items (not published), with its own list of gaps. Where this note differs from that list, this note has the corrected version.
- The notes of the six searches and the records of the checks are not published.
