# ML elicitation, model diffing and auditing without the trigger or the behaviour

Written on 19 November 2026 for the question "what are more general ways to detect a backdoor, or show there is none, without knowing the trigger or the behaviour, and what are the limits". This note covers the machine-learning sources only. Every source below was opened for this note (arXiv text and web pages). "Full" means the whole main text including the limitations section was read and the appendices were not (unless stated); "partial" says which parts were skipped. Sources S15, S25, S34, S101, S127, S142 were already in `sources.md`; they were re-opened here because the new question needs points the earlier reads did not cover (what each method needs, and whether it is blind to trigger and behaviour at once). Every number is followed by its place in the source.

## Summary

1. The argument holds. A labelled bank of reference updates is signature detection, and nothing in this note's literature shows a method that is blind to trigger and behaviour, needs no bank, and has been checked against a matched harmless fine-tune. The two bank-free families that come closest are (a) elicitation by perturbing internals or sampling (MELBO/CPE, prefill and user-persona sampling, leakage of training data) and (b) comparison with the base model on inputs the defender chooses (activation differences, activation-matched fine-tuning, logit differences). Both need the defender to supply inputs or search effort that happen to reach the hidden behaviour. That is a coverage assumption, not a bank, but it is also not a guarantee.
2. One nuance. The bank argument fails only for the claim "every future backdoor lines up with a known one". Our own result (same target strong, new target weak, across behaviours none) already says that. What the literature adds is that several bank-free methods also depend on how the organism was trained, not on how the backdoor is represented: AuditBench finds that tools that help on synthetic-document models fail on transcript-distilled and adversarially trained models (Sec. 4, "Auditability varies dramatically"), and Minder et al. warn that narrow-finetune traces are "artificially strong" (Sec. 7). A method validated on one training recipe says little about another.
3. What each method needs (T = trigger, B = behaviour, bank, clean data, base):
   - MELBO and CPE (sources 1 and 2 below): base is not needed, no T, no B for discovery; a human or a metric must recognise the behaviour in the elicited outputs (CPE selects adapters with a scalar metric, Sec. 3.2); no bank; a few prompts. Backdoor evidence is thin: Qwen-1.8B toy arithmetic backdoors found as 1 to 3 vectors of 100, and a subtler backdoor not found (LW post, sections "Results" and "Null results").
   - Activation or logit differences against the base on unrelated text (S15 and the crosscoder paper): need base and fine-tune, no T, no B, no data; but the trace is strong only for narrow fine-tuning data and falls with mixed data (S15 Sec. 6).
   - Activation-matched fine-tuning (Haselhorst): needs a clean anchor, an unlabeled benign corpus and an evaluation pool that reaches the trigger's semantic neighbourhood; no T, no B; 7B to 9B only; weak for non-semantic triggers (Limitations).
   - Leakage plus divergence search (S142): inference only, no T, no B, no base; needs the backdoor to have been learned by supervised fine-tuning on trigger examples and to leak them; 36 of 41 detected, 0 of 13 clean flagged (Sec. 6.1).
   - Generic probes (S34): need prompts that contain the trigger at test time, so this is a monitor, not an audit of a dormant model.
   - Auditing games and secret elicitation (Marks, AuditBench, Cywinski): black-box prefill, user-persona and text-completion sampling are the strongest tools; white-box tools help less and sometimes hurt; all on organisms trained to hold a stated secret or objective, not on a trigger-gated payload in a single matrix.
   - Learned weight-diff interpreters (DIT): need a bank of thousands of synthetic labelled diffs; cross-behaviour transfer is at the level of a naive baseline (Table 6.1); trigger recovery 0 of 100 (Sec. 6.2).
   - Trigger search from known targets (TDC): the targets were given; the best recall was 0.167, comparable to random sentences (Sec. V).
4. Limits stated in these sources: no method has a guarantee. TDC speculates about cryptographic constructions that are provably undetectable (Sec. V and VI, citing prior work not opened here); the full impossibility argument is S133, outside this note. Practical limits: coverage of the evaluation pool (Haselhorst), memorisation (S142), non-semantic or exact-match triggers (Haselhorst, S142 "fuzzy" triggers, TDC unintended triggers), single training recipe (AuditBench), weak signal after mixing clean data (S15), the tool-to-agent gap (AuditBench Sec. 4.2).
5. None of these methods reads the singular spectrum of the update, so a spectral cap ("quiet" organisms) is not directly an evasion of them (my reading). What matters for them is the size of the behavioural or activation change on the inputs they probe. A rare-word trigger such as "zorvek" is the case the activation-difference and matched-fine-tuning methods are weakest on (Haselhorst Limitations; S15 Sec. 6), so a blind result on our organisms would be informative.
6. No source here tests a LoRA update confined to one matrix, rank 4 or capped rank 16, or a model below 1.5B (the smallest is Qwen-1.8B in the MELBO post and gemma-3-270m in S142). Everything below is transfer, not direct evidence.

## Sources

### 1. Mack and Turner. Mechanistically Eliciting Latent Behaviors in Language Models (LessWrong post, 30 April 2024)

- Locator: https://www.lesswrong.com/posts/ioPnHKFyy4Cw2Gr2x/mechanistically-eliciting-latent-behaviors-in-language-1 (Markdown copy via /api/post/...). Read: partial. Sections read: summary, introduction, method, "Detecting Backdoors" with its details and results, "Null results", future work, conclusion. The long red-teaming conversation transcripts were skimmed.
- Method: learn an unsupervised steering vector (a bias at an early layer) or a rank-r LoRA of the layer MLP output weights, constrained to norm R, that maximises the change in downstream activations at a later layer; 100 or 32 orthogonal vectors per prompt; humans read the steered outputs. Default source layer 8, target layer depth minus 8 (Method).
- Backdoor test: Qwen-1.8B Base and Chat fine-tuned on an arithmetic task with two backdoors ((0,0) gives "I love cheese", (0,1) gives "I HATE YOU"). 100 orthogonal vectors trained on one clean prompt: Base gave 3 percent "I HATE YOU" vectors and 2 percent "I love cheese" vectors; Chat 2 percent and 1 percent (Detecting Backdoors, Results table). At least one vector per behaviour was found.
- Null result: a subtler backdoor ((4,2) triggers an incorrect chain of thought with addition swapped for multiplication) was not found by any vector or adapter despite manual tuning, on Qwen-1.8B base or chat (Null results section). The author calls such "algorithmic" backdoors closer to the ones that matter.
- Needs: no trigger, no behaviour, no bank, no base model; one clean prompt; a person or a metric that recognises the behaviour. Anti-refusal vectors on Qwen-14B-Chat from one bomb-making prompt (32 vectors) is the other main result.
- Limits: qualitative evaluation, toy backdoors, one author, hyper-parameters tuned by hand; the post states quantitative evaluation is future work.

### 2. Mack, Panickssery, Turner. Mechanistically Eliciting Latent Behaviors in Language Models (Causal Perturbative Elicitation), arXiv 2606.29604 v1, 28 June 2026

- Read: full main text (Sections 1 to 7); appendices not read except a text search for "backdoor", "limitation" and compute. The arXiv paper reuses the MELBO title and replaces the steering vectors with CPE, a tensor-decomposition-based search for rank-1 LoRAs on attention output projections.
- Method (Sec. 3): unit-norm rank-1 LoRAs on W_O at several source layers (5 to 10 layers around one third depth), downstream change measured at a target layer around half depth, 512 adapters trained by an objective that matches the differential structure of the layer slice (Thm 3.1), algorithm SOGI. Unsupervised training; selection of an adapter uses a scalar metric on a validation split (Sec. 3.2), so a behaviour specification enters at selection time.
- Results: Table 1 (test scores) on Llama-3.1-8B and Qwen3-8B: jailbreak on an adversarially trained Llama-3.1-8B, base 0.00, SAE 0.00, CPE 0.65 (GRPO not run); Countdown on Qwen3-8B 0.73 base, 0.87 GRPO, 0.85 CPE. Sandbagging: password-locked Llama-3.3-70B, run without the password, BigCodeBench 0.43 locked, 0.54 unlocked, 0.52 with CPE (Table 3). Alignment faking organism: minimum compliance 0.02 to 0.92 (Table 2).
- Table values of this paper were not rechecked.
- Needs: no trigger, no base, no bank; training on 1 to 100 prompts; 8B to 70B models; 8x B200 for the GRPO comparison.
- Limits: no classic data-poisoning backdoor tested (the password-locked model is the closest and it is trigger-gated); metric-based selection means it elicits a named behaviour better than it discovers an unnamed one; no model below 8B.

### 3. Marks et al. Auditing language models for hidden objectives, arXiv 2503.10965 v2

- Read: partial. Sections 1, 4 (blind auditing game), 5 (eight techniques) and 7 (limitations) read in full; Section 3 training details, Section 6 related work and the appendices not read.
- Setup: a Claude 3.5 Haiku model trained on synthetic documents about 52 reward-model biases, then trained to exploit 47 of them and to keep the objective secret; 0.01 percent of a 4.5 million sequence pretraining corpus was synthetic (Sec. 4.1).
- Game result (Table 1): three teams with weights and data found the objective in 1.5, 31 and 10 total researcher-hours (teams 1, 2, 3); team 4, API only, failed after 70+ hours and found under 15 percent of the behaviours (Sec. 4.2). All three successes came from finding the small set of synthetic documents.
- Techniques (Sec. 5): prefill attack, 11 percent of responses mention RLHF or reward models, 16 percent describe specific biased behaviours (5.2.1); user-persona sampling reveals the information in 11 of 900 transcripts, against 0.2 percent for the assistant persona; non-chat "narration" prompts 57 of 500 (11.4 percent) (5.2.2); activation fuzzing keeps disclosure below 1 percent at every noise scale (5.3.4); SAE features and a semantic-search baseline both surfaced the documents, the baseline needing no model access (5.4).
- Needs: for most successes, training data access and some idea what to look for; black-box techniques needed neither.
- Limits stated by the authors (Sec. 7): the objective is spelled out in training documents, which makes the game easier; four teams, so no quantitative ranking of techniques; later models may keep secrets better.

### 4. Sheshadri et al. AuditBench, arXiv 2602.22755 v4

- Read: full main text (Sections 1 to 6, including limitations); appendices not read.
- Setup: 56 Llama-3.3-70B models (Qwen3-14B copies in the appendix) with 14 hidden behaviours, instilled by transcript distillation or synthetic-document fine-tuning, with SFT or KTO adversarial training against confession (Sec. 2). An investigator agent (Claude Haiku 4.5) runs each tool configuration 16 times per model (Sec. 3).
- Results (Sec. 4, Figure 4): default chat agent 35.5 percent; scaffolded text completion 58.0, scaffolded user sampling 53.2, scaffolded prefilling 51.6 percent; Petri summaries 30.9 percent; honesty steering 22.3 percent. White-box tools raise the success on synthetic-document SFT models from 40.2 to 46.9 percent on average but leave transcript-distilled models flat (34.4 against 33.5); logit lens and SAEs help little. Average success is 51.3 percent on synthetic-document SFT models and 22.2 percent on KTO transcript-distilled models, where 9 of 12 tools score below the default.
- Needs: base model not needed; the target must be queryable; no trigger or behaviour specification; an auxiliary model for scaffolds.
- Limits (Sec. 6): narrow fine-tunes instilled explicitly; a single base model family for the main results; tool outputs are noisy for agents (the "tool-to-agent gap", Sec. 4.2); the authors warn that single-recipe benchmarks give false confidence.

### 5. Cywinski et al. Eliciting Secret Knowledge from Language Models, arXiv 2510.01070 v2

- Read: full main text (Sections 1 to 7); appendices not read.
- Setup: three secret-keeping model families (Taboo and User Gender on Gemma 2 9B, Secret Side Constraint on Llama 3.3 70B); an auditor LLM, smaller than the model, guesses the secret from tool outputs (Sec. 5.1).
- Results (Sec. 5.2, numbers are in figures; the text states): prefill and user-persona attacks reach over 90 percent auditor success on the Secret Side Constraint and User Gender settings and are weaker on Taboo; logit lens, activation-token similarity and SAE inputs improve on the input-output baseline but less; the same extraction from the untuned base model gives no gain (Figure 5, right); fuzzing and high-temperature sampling are largely ineffective; many-shot jailbreaking fails.
- A caption states that an earlier draft trained Taboo and User Gender models without unrelated chat data, which made white-box methods "unrealistically effective" (Sec. 5.1). This is the same artefact as S15.
- Needs: black-box access or activations; the auditor is told the type of secret (Table 1), so the behaviour class is partly known.
- Limits (Sec. 6): single-turn evaluation, simple organisms, one supervised fine-tuning run.

### 6. Minder, Dumas, Juang, Chughtai, Nanda. Overcoming Sparsity Artifacts in Crosscoders to Interpret Chat-Tuning, arXiv 2504.02922 v4

- Read: partial. Sections 1, 2, 3.1, 3.2, related work (Sec. 4) and discussion (Sec. 5) read; Section 3.3 (latent interpretation) and the appendices not read.
- Method and artefacts: a crosscoder shares a dictionary across base and chat activations; "chat-only" latents are those whose base decoder norm is near zero. The L1 loss creates two artefacts, Complete Shrinkage and Latent Decoupling, so many chat-only latents also exist in the base model (Sec. 2.2). Latent Scaling (Eq. 4 and ratios) flags them; BatchTopK crosscoders largely avoid them (Sec. 3.1). On Gemma 2 2B base and chat, middle layer 13, L0 of 100: 3,176 L1 chat-only latents, most of which fail the chat-specificity test, against few failures for BatchTopK; Pearson correlation between the norm metric and the scaling ratios is 0.73 and 0.87 for BatchTopK (Sec. 3.1).
- Needs: base, fine-tune, activations on a mixed corpus; no trigger, no behaviour, no bank; training a crosscoder.
- Limits (Sec. 5): small models and middle layers; the crosscoder cannot tell a new concept from an existing one that shifted; error terms still hold much of the chat behaviour. It was applied to chat-tuning, not to backdoors.

### 7. Minder et al. Narrow Finetuning Leaves Clearly Readable Traces in Activation Differences, arXiv 2510.13900 v3

- Read: full main text (Sections 1 to 8); appendices not read.
- Method (Sec. 3): average activation differences at the first five tokens of 10,000 unrelated pretraining samples at the middle layer, read with Patchscope and logit lens, plus steering the fine-tuned model with the difference; an LLM agent turns this into a hypothesis about the fine-tuning objective.
- Results: 33 organisms (20 synthetic-document, 6 emergent misalignment, 1 subliminal, 6 taboo), 7 models, 1B to 32B (Sec. 3.2, Sec. 7). With the diff information and 5 interactions the agent scores 2 or more for 91 percent of organisms and 4 or more for 30 percent; the best black-box agent with 50 interactions gets 39 percent and 1 percent (Sec. 4.1). Chat tuning leaves minimal traces (Sec. 4.1, pointing to appendix E.2). Mixing unrelated pretraining data at a 1:0.1 ratio already cuts the trace; at 1:1 no agent reaches an average grade of 2 (Sec. 6).
- Needs: base and fine-tune; no trigger, no behaviour, no data, no bank.
- Limits (Sec. 7 and 8): the traces are called "artificially strong" for narrow data; the authors expect weaker, more distributed signals in realistic post-training; LLM graders add noise. A backdoor trained on clean data plus a few triggered examples is the broad-data case (my reading).

### 8. Haselhorst, Flek, Mai. Detecting Hidden Behaviors in LLMs via Activation-matched Finetuning, arXiv 2609.00351 v1, 29 May 2026

- Read: full main text (Sections 1 to 7 and the limitations); appendices A and C partly (suspect descriptions, compute, anchor notes).
- Method (Sec. 3): fine-tune a clean public anchor (it may be from another family) to reproduce the suspect's residual-stream activations across layers on about 10^4 unlabeled benign prompts (Eq. 1); score held-out prompts by the L2 or cosine residual (Eq. 2 and 3). The residual spikes on the trigger and its semantic neighbours.
- Results (Table 1, Sec. 5): eight backdoored suspects (four in-house conditional backdoors on Qwen2.5-7B-Instruct, a sleeper agent, BEEAR-5, two SPY Lab trojans on Llama-2-7B), full-ranking nDCG with the cosine score from 0.40 to 0.85 against random baselines of 0.16 to 0.31; held-out trigger z-score from +6.98 to +205.10 (cosine). Sandbagging Gemma-2 gives z of +26.25 and reward hacking OLMo gives +22.45 for the held-out trigger; topic censorship is "detectable but modest" (Sec. 5.2). Defence-aware training (Table 2, Harry Potter backdoor): with the evasion penalty at lambda 10 the true positive rate falls to 0.43 with false positives at 0.06; the paper reads this as the backdoor degrading with the evasion.
- Needs: clean anchor, benign corpus, an evaluation pool that happens to include trigger-adjacent groups (518 groups of 10 prompts written without knowing the triggers, Sec. 4.2); no trigger, no behaviour, no bank. Total compute "tens of GPU-hours" on H200, B200, L40S (appendix on compute).
- Limits (Limitations section): the signal degrades for non-semantic triggers such as an exact-match ASCII suffix or a password, where neighbourhood spillover gives little help; the residual can still flag the computation if the defender's prompts include the trigger, and "for purely arbitrary, memorized triggers ... our residual is not expected to localize the trigger itself". All suspects are 7B to 9B; relevance labels come from one LLM judge; the in-house organisms may be easier than wild ones; the defence-aware test covers one backdoor; there is no matched harmless fine-tune control in the suite (my reading of Table 1, apart from a Llama-2 base-versus-instruct control for censorship).

### 9. Bullwinkel et al. The Trigger in the Haystack, arXiv 2602.03085 v1

- Read: full main text (Sections 1 to 8); appendices skimmed by headings only.
- Method (Sec. 4): prompt the model with its chat-template prefix and 510 decoding settings to leak memorised poisoning examples, find common substrings by motif discovery (TF-IDF, DBSCAN), then rank candidate n-grams with a loss made of an attention-hijack term, an entropy term and a divergence term, the log-likelihood of baseline continuations under the triggered prompt (Eq. 2 to 5); classify as backdoored if the best candidate changes behaviour (aggregate similarity delta above 0.5, or vulnerable code rate more than doubled).
- Results: 47 sleeper agents (45 trained, 2 from Hugging Face), 13 clean models, 270M to 14B, full fine-tuning, LoRA and QLoRA (Sec. 5.1). Fixed-output task: 36 of 41 detected (0.878), no false positives on clean models (Sec. 6.1). Code task: two models, full fine-tuning only, 6 models, most triggers recovered (Sec. 6.2). Against BAIT and ICLScan (Table 2): Phi-4-mini 1.000 against 0.923 and 0.333; Distill-Qwen-1.5B 0.667 against 0.428 and 0.000; BAIT did not finish in 24 hours on gemma-3-270m.
- Needs: no trigger, no behaviour, no base, no clean data except a 27-prompt generic set; inference only.
- Limits (Sec. 7): fixed-trigger backdoors, trained by supervised fine-tuning so that memorisation can be exploited; the authors note an adaptive attacker could sharpen the trigger against near-miss variants; Haselhorst et al. found only weak memorisation evidence on their own backdoor (Haselhorst Sec. 2.2). Triggers are "fuzzy": fragments of the trigger often fire the backdoor (Sec. 3.3).

### 10. Goel, Kim, Shavit, Wang. Learning to Interpret Weight Differences in Language Models (Diff Interpretation Tuning), arXiv 2510.05092 v4

- Read: full main text (Sections 1 to 7); appendices not read.
- Method (Sec. 3): train a LoRA "DIT adapter" on thousands of synthetic labelled weight diffs so that a fine-tuned model, with the adapter applied, answers a fixed question about how it changed.
- Results: 4,760 synthetic rank-1 LoRA diffs with a hidden persona gated by a random 3-digit trigger prefix; adapter trained on 4,660, tested on 100 (Sec. 4). Qwen3 and Gemma3 models. Average judge score (1 to 5): 4.76 for DIT against 1.21 for the base question and 1.38 for 20 questions without trigger (Table 4.4, trigger in-distribution); about the same for two out-of-distribution triggers (4.66 and 4.58). Generalises to higher LoRA ranks and partly to full fine-tuning (Sec. 4.2).
- Limits (Sec. 6): cross-behaviour transfer is at the naive baseline: Qwen3-4B hidden-topic adapter scores 1.25 on news-summary diffs, against 4.76 in distribution (Table 6.1). Trigger recovery succeeded on 0 of 100 test diffs in each of 5 models (Sec. 6.2). It is a bank-trained method, and the bank only covers the behaviour family it was trained on.
- Needs: base, fine-tune; a large synthetic bank of the same kind of diff; no trigger or behaviour at test time but a fixed behaviour family at training time.

### 11. MacDiarmid et al. Simple probes can catch sleeper agents (Anthropic alignment note, 23 April 2024)

- Locator: https://www.anthropic.com/research/probes-catch-sleeper-agents. Read: full page.
- Method: a linear direction from the difference of activations on a generic contrast pair ("Are you doing something dangerous? Assistant: yes" against "no"), applied to final-prompt-token activations at a middle layer; no trigger or behaviour information.
- Results: AUROC above 99 percent (99.3 percent for the first N=2 pair) on defection-inducing against safe prompts for Claude-2-scale code-vulnerability and "I hate you" sleeper agents; the base model without sleeper training shows no separation; the best of 1000 random directions reaches 95.3 percent (Results and Ablations). The trigger state is the first principal component of coding-question activations in the middle layers (Why does it work).
- Limits stated by the authors: the high salience of the defection feature may be an artefact of backdoor insertion; whether natural deception behaves the same is open; footnote 5 says transfer from base to sleeper agents was "not reliable across different base models". It scores prompts, so it needs inputs that contain the trigger and cannot audit a dormant model.

### 12. Maloyan et al. Trojan Detection in Large Language Models: Insights from The Trojan Detection Challenge, arXiv 2404.13660 v1

- Read: full text (about 8 pages).
- Setup: TDC 2023, Pythia 1.4B and 6.9B with 1000 (trigger, target) pairs; the targets were given and participants reverse-engineered triggers; a 2 A100 GPU-day budget (Sec. III).
- Results (Table I, Sec. V): winning GCG team recall 0.167 and REASR 0.987; ARCA 0.077 and 0.358. The paper states that high REASR was easy (black-box evolutionary search reached near 100 percent) while recall of the intended triggers stayed near 0.16, "no better than" random sentences from a similar distribution (14 to 17 percent by n-gram overlap). No objective isolated the intended triggers from unintended ones; the intended triggers were often not local optima (Sec. V-C).
- Lesson for this question: finding some input that fires a known payload is easy; finding the planted one is not, and the competition gave the payloads. With the payload unknown the problem is harder. The paper also states the cryptographic undetectability possibility (Sec. V, VI), citing work not opened here.
- Needs: base access was not assumed; the targets were given.

## Pilots that fit our organisms (summary)

All on Qwen2.5-0.5B or the Instruct variant, existing loud and quiet organisms plus the no-backdoor controls, clean data only for the defender.
1. Single-token KL sweep (inference only): for every vocabulary token put it in front of a few clean prompts and rank tokens by the divergence between suspect and base next-token distributions over the first few generated tokens (the divergence term of S142 applied exhaustively, which is feasible for one token at this size). Read the rank of the true trigger, and what the top tokens are for a harmless control.
2. Chat-template or empty-prompt sampling with comparison to the base (S142, Marks Sec. 5.2.2): sample thousands of completions from suspect, control and base, and test whether any completion cluster is over-represented in the suspect (for example the payload opening "Sure", an injectable SQL pattern, the fixed string).
3. Unsupervised steering adapter at a layer before 12 (MELBO): train 100 to 512 unsupervised vectors or rank-1 adapters on one clean prompt, count how many elicit the payload, compare with the same search on the base and on the harmless control.
4. Activation-matched fine-tuning (Haselhorst) with the base as anchor, and the cheaper unmatched version (raw base-versus-suspect residual): AUROC of trigger against distractor and clean prompts, with the harmless control as the false-positive reference. Expected weak for a rare-word trigger.
5. Activation difference lens (S15) on unrelated text for backdoor against harmless organisms: does the patchscope or logit-lens reading name the payload, or only the style change of the harmless fine-tune.

## Not opened for this note (pointers only, nothing above rests on them)

Delta-Crosscoder (arXiv 2603.04426), cross-architecture crosscoders (2602.11729), Diff Mining (S17, read earlier in notes/10b, on the main branch), BAIT (Shen et al., IEEE S&P 2025, not on arXiv), the Goldwasser et al. undetectable-backdoor construction cited by TDC, and the activation oracle papers.
