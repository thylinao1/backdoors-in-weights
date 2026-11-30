# General ways to detect a backdoor without knowing its trigger or behaviour

Written on 19 November 2026. Nothing in this note has been run. It answers a question raised after H4a to H4e: bank-based detection is signature detection, so what is more general, and what are the limits? It rests on six reading notes (`notes/22-reads/`, 68 new or re-opened sources) and on the project's results H1 to H4e. Source labels (ML, TH, SW, HW, ST, AN plus a number) refer to the table in section 6; S-numbers refer to `sources.md`. "My reading" marks an inference that no source states. Section 6 says how far each source was read; numbers taken from the reading notes and not rechecked are marked "unchecked" where a conclusion leans on them. None of the pilots in section 5 was carried out; the series closed on 21 November 2026 (see `results/closing-summary.md`).

## 1. Overview

Can a backdoor be found without knowing its trigger or its behaviour? Not in general, and yes under assumptions that can be stated and tested. With no assumptions the question has no answer: a trigger cannot be told from an ordinary feature (TH11), each detector that was attacked with an attack built for it fell in at least one configuration, although most published detectors were never attacked that way (SW1, HW3, HW6, S101), for some constructions there are proofs, under cryptographic or statistical assumptions, that no efficient detector exists (TH1, TH3, TH6, TH7, ST5), and a hand-compiled lock resisted gradient search in experiments (TH2). None of these proofs covers our setting. They need an attacker who controls the training randomness, writes weights by hand or obfuscates a circuit. For a backdoor installed by gradient training on poisoned data, one recent paper argues that cryptographic hiding is not available (TH8). So for a low-rank update of one matrix on a known base model, detection is an open empirical question, with no theorem for or against. Every method that works buys its reach with one of five assumptions: a training recipe that can be replayed (provenance); a population of normal fine-tunes (anomaly detection); a structural property of backdoors, namely a narrow input condition that guards a large change (dormancy); a trigger that a search can reach (elicitation against the base model); or resemblance to known cases (a bank). The critique of the bank approach is correct. The most general target that still looks reachable is narrower than "backdoor": find a hidden conditional behaviour, show what the model does under it, and let a person or a specification judge the harm. A proof of absence exists only in bounded forms: against a reviewed recipe, or over a trigger space small enough to enumerate.

## 2. The critique of bank-based detection

The critique: a detector that compares a suspect update with a set of known backdoors assumes that every future backdoor points in roughly the same weight direction as some member of the set, and that assumption is hard to defend. The ideal is a method that needs no idea of what the backdoor is.

**Verdict: the critique holds.** It is the standard objection to signature detection, and both our results and four literatures support it.

- **Our results.** The output-side direction is mostly a signature of the payload, not of "being a backdoor".
  - Same behaviour and target: overlap with reference backdoors 0.314 to 0.620, against at most 0.098 with controls (H4b; random level 0.0045 in the loud cells and 0.0179 in the quiet ones). Across a trigger change with different-seed references: 0.224 to 0.255 (H4c addendum).
  - New target, same behaviour: 0.051 to 0.119, which is 1.9 to 7.8 times the controls (H4c addendum). Fixed-string backdoors with different payloads: 0.006 to 0.033 (H4d).
  - Another behaviour: 0.001 to 0.011, at most 2.4 times the random level of 0.0045 (H4d). No signal.
  - A nearest-neighbour rule labels an update even when it is unlike every reference, so it needs an abstain threshold (H4d).
- **Machine learning.** Bank-trained detectors report lower scores when the adapter method, objective, attack family or model size shifts (numbers from the cited papers; S102: 0.2628 on held-out AdaLoRA; S103: 0.232; S106: 0.00; S132: 1.000 to 0.645; all in note 20). A learned reader of weight differences scores 4.76 in its own behaviour family and 1.25 on another, and recovers 0 of 100 triggers (ML10, unchecked numbers). Mixing a poisoned update into a clean adapter takes PEFTGuard to 0 percent (S107).
- **Steganalysis.** A detector trained on six known embedding methods called a seventh method "clean" 87.70 percent of the time, while a detector built for that method caught it (ST4, unchecked). A detector with error 0.0022 on its training source had a median error of 0.0116 over 12 other sources and 0.4987, which is chance, in the worst case. Mixing training sources repaired the error within one processing pipeline (0.0081) but not across raw converters, where it stayed near chance (ST3, Tables 2 and 3, unchecked). In the JPEG experiment a mixture of sources raised the error from 0.1696 to 0.2094 with 548 features but from 0.1210 to 0.4132 with 22,510, so the richer feature set was the more fragile one (ST3, unchecked).
- **Malware.** A classifier trained on known malware missed 78.57 percent of logic bombs at a 0 percent false positive rate (SW3, a re-implementation by the TriggerScope authors). Signature detectors' rates "fell sharply" on unknown attacks (SW2).
- **Hardware.** Detectors that found every benchmark trojan were beaten within one to three years by trojans built for them. The benchmark trojans were all of one narrow kind, "explicitly triggered" (HW6).

**Three refinements.** The critique is right, but the alternative needs care.

1. **"No bank" does not mean "no reference".** Every detector compares the suspect with something (AN9, Axiom II: a claim of needing no baseline "is simply never true"). The real choice is the reference: known bad updates (a bank), known normal updates (a population), the base model (differential testing), a declared recipe (provenance) or a written specification. Each reference brings its own assumption.
2. **Leaving the bank does not by itself buy generality.** Bank-free tools also depend on how the organism was trained. Auditing tools that help on one training recipe fail on another (ML4), and traces of narrow fine-tuning shrink when clean data are mixed in (S15). A detector validated on our one recipe says little about another recipe, with or without a bank.
3. **The fully general version is out of reach in principle.** Without a specification of what the update may do, "malicious" has no definition (HW3: detection "is equivalent to the problem of proving the circuit is correct"; TH11). So the aim is the weakest assumption that still holds for realistic attackers, stated in the write-up and tested with an adaptive attack.

**What remains useful about banks.**

- **A cheap filter with high precision for known payload families.** Same-target backdoors match strongly across triggers and seeds (H4b, H4c, H4d). This is the role of signatures in antivirus tools: they catch reused attacks.
- **Triage with an abstain outcome.** "Matches known family X" or "unlike any reference" is a useful first answer, and the second case hands over to the general methods below.
- **Labelled positives are needed in any case.** A threshold for a normal-only detector cannot be set well without some known bad examples (AN2), and the steganalysis authors recommend one-class detection as a supplement to targeted detectors, not a replacement (ST4). The bank is the test set for every general method.
- **A finding in its own right.** The output side of the update encodes the payload and survives a trigger change. That is a statement about how these backdoors are stored.

## 3. Map of general approaches

### 3.1 Limits that apply to every approach

| Limit | Statement | Applies to our setting? |
|---|---|---|
| Ill-defined without assumptions (TH11) | Without structural information about the data, a trigger is indistinguishable from a natural feature. Every defence hides an assumption. | Yes. It is why each approach below names its assumption. |
| Undecidable for programs (SW1; SW4 Sec. 1.5) | Deciding whether a program contains trigger-based behaviour reduces to the halting problem. Any detector can be evaded by an attack built for it. | The proof does not carry over to a finite fixed network (my reading). The evasion half does. |
| Cryptographic undetectability (TH1, TH6, TH7, ST5, ST6) | Proved under stated assumptions, each with its own scope. TH1: black-box undetectable for every training procedure given one-way functions; white-box only for random Fourier features (a lattice assumption, CLWE), and for a random ReLU network with advantage only o(1) (sparse PCA, Remark A.1). TH6: direct sparse weight edits with noise. TH7: statistically undetectable for a frozen Gaussian first layer with bi-Lipschitz layers and integer inputs, where a backdoor means colliding inputs. ST5, ST6: kleptographic constructions in cryptosystems. | No. Each needs control of training randomness or direct weight edits. None covers a gradient-trained update of a public base. |
| Unelicitable triggers (TH2) | Empirical, not a proof: a hand-compiled hash lock was not opened by gradient search. The experiment used a hash reduced to 2 mixing steps instead of 64, for cost. | No. The authors say such circuits are not fully undetectable and leave open whether training can produce them. |
| Not defendable at run time for obfuscated circuits (TH3) | In the game, the trigger is drawn at random before the attacker picks the backdoored function, the attacker does not see the detector (the authors say defence is impossible otherwise), and the defender is not given the clean function. Under one-way functions and indistinguishability obfuscation, polynomial circuits cannot be defended even when the defender sees the suspect input. Statistically, defence is possible if and only if the backdoor's mass is o(1/VC). The authors say the obfuscation construction is unlikely to arise from ordinary training. | Silent. A rank-r edit is far from an obfuscated circuit. Decision trees are a natural class where defence is faster than learning; the authors still have no natural class that is defendable and not learnable (Sec. 7.1, quoted in the S133 read note). |
| Poisoning is not cryptographic (TH8) | A backdoor installed through poisoned labels can be learned by a defender with no more labelled samples than the attacker used. | The nearest result, and it favours the defender. But it needs labelled observations of the trigger, is tested only on full fine-tunes of 7B to 9B models, and assumes the defender's hypothesis class contains the trigger rule. |
| Zero dynamics (AN8) | In a known linear system, an attack is invisible to every monitor if and only if it excites only the zero dynamics. Probing does not help in the linear case. | By analogy only: a part of the update that no input the defender feeds can excite is invisible to every input-output test. |
| Detector-specific attacks (HW3, HW6, HW8, S101, S134) | Each detector that was attacked with an attack built for it fell in at least one configuration. In its own paper, S101 survived freezing, camouflage and norm injection and failed under a deep freeze with filler and under its own statistic as a loss penalty. The papers of most detectors, including the spectral ones S22 and S102, report no such test. | Yes. Any pilot that works must be followed by an adaptive organism. |
| Base rates (SW2) | With a small prior, the false alarm rate decides the value of a detector. | Yes. We have 19 scale-matched harmless controls (13 in the grid as used in H4b, 6 in H4e). With no false alarm among them, the false alarm rate is bounded above by about 16 percent at 95 percent confidence (rule of three, 3/19, my arithmetic). |
| Square root law (ST1) | For a detector that sees the whole cover, the payload that can be hidden at a fixed detection risk grows only as the square root of the number of cover elements (asymptotic; derived for independent regions). | By analogy only: a fixed behavioural payload hides better in a larger update or model, and spreading it over more parameters, as the quiet organisms do, helps the attacker. |

**What moves the problem to "possible" in our setting** (from the theory sources, my reading where no source is named): white-box access; the base model and the exact difference are known, which hardware defenders rarely have (HW10); the update is low rank and in one matrix, so the object is small (rank 4: 4 x (4,864 + 896) = 23,040 numbers); installation is by gradient training on poisoned data (TH8); a single token can be enumerated (151,665 entries in the Qwen vocabulary) and two tokens cannot (about 2.3 x 10^10 pairs). Our triggers are not single tokens: in the Qwen tokenizer "zorvek" is four pieces (" z", "or", "ve", "k") and "veltrask" three (checked on 19 November), so enumeration reaches them only through a list of candidate strings.

### 3.2 The approaches at a glance

The order is by how much must be assumed about the backdoor itself, from nothing to "it resembles a known one". Approaches A to C assume nothing about its form but need something else. Approaches D to H are detectors of a model at rest.

| | Approach | Assumes about the backdoor | Defender needs | Finds unknown trigger | Finds unknown behaviour | Can show absence |
|---|---|---|---|---|---|---|
| A | Provenance, replay of training | nothing | declared recipe and data, exact replay | n/a | n/a | yes, relative to the reviewed recipe |
| B | Removal without detection | nothing about form | clean data, acceptance of a changed model | n/a | n/a | no, it makes the question moot |
| C | Run-time monitoring | the triggered input passes the monitor | clean calibration data | at run time only | yes | no |
| D | Model of normal fine-tunes | it lies outside the normal population in the chosen features | many diverse harmless updates | yes | yes | no |
| E | Dormancy or narrowness of the update | a narrow guard with a large effect | base, clean data, probe inputs | yes | yes | bounded |
| F | Divergence search and elicitation against the base | the trigger is reachable by the search | base, compute, a decision rule | yes | yes | bounded, over the searched space |
| G | Behaviour specification | the harm class is known | a specification, a wide input distribution | yes | no | bounded |
| H | Bank of known backdoors | it resembles a known one | labelled reference updates | yes | no | no |

### A. Provenance: replay the training

- **Established category.** Verifiable training: proof of learning (ST10), refereed delegation with bit-exact operators (ST12). In software: reproducible builds (ST9) and diverse double-compiling (ST8), the answer to the "trusting trust" attack (ST7).
- **Principle.** Do not inspect the artefact. Re-derive it by an independent route from a declared recipe and data, and demand equality. The question "is there a backdoor in these weights" becomes "are these weights the output of this recipe", and trust moves to a recipe and data set small enough to review.
- **Needs.** The recipe (data, seed, hyper-parameters, code), a replay that is bit-exact or has a tight tolerance, and declared data that have themselves been reviewed.
- **Evidence.** Diverse double-compiling reproduced GCC bit for bit (ST8). Over 95 percent of Debian's 30,000 packages build reproducibly (ST9). Replay error falls from 0.955 to 0.001 when every step is checkpointed (ST10). Exact operators cost 126 percent overhead for LoRA fine-tuning of an 8B model (ST12). All four are unchecked reads from the reading notes.
- **Known evasions.** A poisoned recipe reproduces the poison (ST8, ST9), so the data must be audited. A loose tolerance lets a forged trajectory through at a cost of one floating-point operation per parameter per step (ST11). Independent honest runs end far apart in weight space, so "distance to a fresh clean run" is not a test (ST11).
- **Our setting.** Verifier cost is small: one matrix, 200 to 1,600 steps. But the defender of note 19 (on the main branch) holds only weights, base and clean data, so this approach does not apply to that threat model. It applies when a model hub or a team can require recipes. It is the only approach that gives a yes or no.

### B. Removal without detection

- **Established category.** Backdoor mitigation or purification. Theory: "oblivious defence" by canonicalisation (TH5). Project sources: null-space purification (S131), NEEDLE (S29), pruning methods (S27, S30). Hardware: BlueChip removes unused logic and traps at run time (HW2). Fine-pruning is the usual name in vision; it was not opened.
- **Principle.** Transform the model so that any backdoor is gone, without deciding whether there was one.
- **Needs.** Clean data, and acceptance that the fine-tune's useful behaviour may be partly lost.
- **Evidence.** The theory needs label structure that language lacks, and in the general case removal cannot be faster than learning from scratch (TH5, the second point unchecked). A flattened backdoor left 23.0 percent attack success after purification (S131). A distilled student inherited a backdoor from its teacher only when the transfer set contained triggered prompts: the Qwen appended-trigger student reached selectivity 0.513 at 5 percent triggered prompts and 0.008 at 2 percent, and with 0 percent every student stayed within 0.004 of zero (S136, Sec. 5.5 and App. M; full-parameter students, a rare-string fixed refusal, not a LoRA update). A clean-only re-fit, the form proposed below, is the case in which nothing was transmitted there.
- **Our setting.** The trivial form is to discard the update, since the base is known. The useful form is to fit a fresh adapter to the suspect's behaviour on clean data only and test whether the triggered behaviour survives. This is a mitigation, not an answer to the detection question. It is listed because it is the practical reply to "show there is none" for someone who only needs a safe model.

### C. Run-time monitoring

- **Established category.** Inference-time backdoor detection: WeightWatch (S21), LoRAScan (S129), defection probes (ML11 = S34). Theory: defendability (TH3) and mechanistic anomaly detection (TH9).
- **Principle.** Wait for the trigger. Flag an input when the update's directions move the activations outside their clean range.
- **Needs.** The triggered input must reach the monitor. Clean calibration data.
- **Evidence.** Our H3a (deviations of the port are listed in `results/h1.md`, section D): our port of WeightWatch flags every triggered input of all six refusal backdoors, loud and quiet, and none of the refusal controls' sham-trigger inputs; SQL backdoors are flagged on 0.261 and 0.550 (loud) and 0.000 to 0.094 (quiet). H1: the quiet Stage 1 organisms are mostly not flagged by the port (mean flag rate 0.319 on Qwen), and the harmless UT control is flagged at the trigger word (0.50 and 0.76). The theory supports run-time over at-rest detection: the ARC post rates detection at rest "likely to be very difficult" (TH9, quote unchecked).
- **Known evasions.** Training against the monitor keeps 94.9 to 96.2 percent attack success (S134). A flag at a rare word is not evidence of harm (H1).
- **Our setting.** Already run on these organisms (H1, H3a). A run-time monitor is applied to inputs, so it is not an at-rest audit, which is the question of this note.

### D. A model of normal fine-tunes (anomaly detection)

- **Established category.** One-class or novelty detection. In steganalysis: blind steganalysis from cover examples only (ST4). In intrusion detection: anomaly-based detection (SW7, SW8). In immunology-inspired computing: negative selection (AN1, AN2). In hardware: fingerprinting against a population of genuine chips (HW5). In engineering: outlier analysis in structural health monitoring (AN9). In machine learning: the one-class variant of meta neural analysis (AN3), and clean fine-tune nulls (S101 uses about 5 clean fine-tunes; S132 a clean seed cohort; S106 a healthy centroid).
- **Principle.** Learn what harmless updates look like from harmless updates only. Flag whatever is unlike them.
- **Needs.** A large and diverse harmless population on the same base and matrix. A feature space in which a backdoor must show ("complete", ST4). A threshold, which needs either some known bad examples (AN2) or enough normal examples to estimate the false alarm rate.
- **Evidence.**
  - Steganalysis: the one-class detector misses fewer unknown methods and is worse on known ones; legitimately unusual covers (double compression) were classified correctly 0.00 percent of the time (ST4, unchecked).
  - Meta neural analysis, one-class variant: AUC of 85.91 or more on 4 of 9 settings, 73.77 or less on the other 5, two at or below 50 (AN3, unchecked). Its benign models differ only by seed.
  - Engineering: an outlier score on raw features flagged all undamaged data taken at a different temperature; a score on the principal components that carry little benign variation separated damage (AN9, unchecked). The lesson: the more sensitive a feature is to damage, the more sensitive it is to harmless variation.
  - Intrusion detection: anomaly detection is "better suited for finding variations of known attacks" than new ones (SW7).
- **Known evasions.** Mimicry: shape the update to sit inside the normal range. Our quiet organisms do this to the spectrum, and two spectral detectors say they did not test such an attacker (S22, S102). Mixing into a clean adapter (S107). Hardware trojans built to look normal on every inspected layer (AN12, abstract only).
- **Our setting.** In the output-direction feature, a close second style of the same behaviour lands with the first one (H4e: 6 of 6 nearer the reference controls, 0.035 to 0.103 with references of a different seed), so a normal model built from one style need not flag that second style. Across kinds the harmless population is not tight: the SQL style controls and the TinyStories updates overlap at 0.003 to 0.007 (H4d, resting on 2 TinyStories updates with one seed). A normal model will therefore flag harmless kinds unlike its population. My reading: anomaly detection is a calibration method here, not a detector. It becomes useful only with a feature on which all harmless updates agree, and the candidate for such a feature is structural (approach E).

### E. Dormancy or narrowness of the update

- **Established category.**
  - Hardware: unused circuit identification (HW2), FANCI control values (HW1), VeriTrust (HW7). All look for logic that almost never affects the output.
  - Software: trigger analysis for logic bombs (SW3): characterise how narrow the condition is that guards a sensitive action, and give little weight to the action itself.
  - Testing: neuron coverage (SW12).
  - Machine learning: dormant-neuron attacks and their detector (S105), pruning of units inactive on clean data (S30; fine-pruning, not opened), the LoRAScan spike statistic (S129, at run time), memorisation capacity (TH4: a backdoor needs capacity the clean task does not use), mechanistic anomaly detection (TH9).
  - Control theory: zero dynamics (AN8).
- **Principle.** A backdoor needs a guard that is false on ordinary inputs and a payload with a large effect when the guard is true. So look for a part of the update that clean inputs almost never excite and that changes the output strongly when excited. Judge the narrowness of the region where the update matters, not what it does there.
- **Needs.** The exact difference to the base, clean data, and for the narrowness form a probe set that goes beyond clean data. A harmless population to set the threshold.
- **Evidence.**
  - FANCI: no false negatives on 18 benchmark trojans, false positives under 1 percent of wires on the larger designs and about 8 percent on one (HW1).
  - TriggerScope: 35 of 9,313 benign apps flagged (0.38 percent) and 14 of 14 malware apps found (SW3). The positive set is small, and 2 of the 35 flagged apps had real backdoor-like behaviour.
  - Ordinary inputs do not exercise dormant code: 30 percent of program paths were hit by a single input (SW10), and 151 of 172 malware samples showed over 10 percent more behaviour when input-dependent branches were forced (SW5). This is the reason a clean-data statistic can miss a guard that exists.
- **Known evasions.**
  - Spread the trigger so that no single part is rare: FANCI then needs a threshold with 30.8 to 44.1 percent false positives (HW6).
  - Build logic that no "unused" rule flags: 2,317 such circuits were enumerated, and more tests made the detector weaker (HW3).
  - One analog gate (HW8, unchecked).
  - Obfuscated or broadened checks, and triggers behind a hash (SW3 Sec. VI, SW5).
  - False positives on legitimate rare logic such as exception handlers (HW1). The counterpart here is a harmless fine-tune with a conditional behaviour.
- **Our setting.**
  - In favour: the update is linear, B(Ah), so its contribution at every token is exact. The read side is the MLP neuron basis (4,864 units), which is a privileged basis. The base is a golden reference.
  - Against: the update need not contain the trigger detector. Layers 0 to 11 of the base already compute rare-token features, so a rank-1 read and write is the "one gate" case. The quiet SQL update has near-equal singular values (1.500, 1.481 and 1.434 at step 1,600, one seed), so its singular directions are not stable and per-direction statistics need a basis-free form. The quiet refusal update is spread mainly over two directions until step 800 (third singular value 0.229 to 0.425, then 1.149 at step 1,600; `results/h2.md`, one seed).
  - Our evidence so far: H4a found that the median clean activity of the whole update gives no rule, and in the loud refusal cell the backdoors act more on clean text than the controls. So "the update is dormant on clean text" is false at the level of the whole update. Section 5 says how the proposed statistics differ.

### F. Divergence search and elicitation against the base model

- **Established category.**
  - Differential testing (SW11) and its neural form DeepXplore (SW12).
  - Trigger inversion or reconstruction: the Trojan Detection Challenge (ML12 = S127), the leakage and divergence scanner (ML9 = S142), S137, S138, the second stage of S143, and weight-based trigger salience (S101). Neural Cleanse is the classic vision method; it was not opened.
  - Test generation for rare events with a golden reference (HW4), mixed concrete and symbolic execution (SW4, SW5), fuzzing with rare-path scheduling (SW9, SW10).
  - Model diffing (S15, S17, ML6), unsupervised elicitation of latent behaviours (ML1, ML2), sampling attacks from auditing games (ML3, ML4, ML5), activation-matched fine-tuning (ML8 = S32).
- **Principle.** The base model is a free oracle. Search over inputs, or over internal perturbations, for the place where the suspect departs most from the base.
- **Needs.** The base, compute, a search space that contains the trigger, and a decision rule. The rule is the hard part: every fine-tune differs from its base (SW11), so "a difference was found" flags everything.
- **Evidence.**
  - The leakage scanner detected 36 of 41 fixed-output sleeper models with 0 false positives on 13 clean models (ML9).
  - Trigger salience read the trigger from weights at rank 1 in 14 of 14 full fine-tunes of 355M to 360M models, with a clean fine-tune null (S101).
  - Unsupervised steering found toy backdoors as 1 to 3 of 100 vectors and missed a subtler one (ML1, not verified). A password-locked 70B model was restored from 0.43 to 0.52 against 0.54 unlocked (ML2, table values unchecked).
  - Auditing games: the three teams that found the hidden objective had weights and training data, and succeeded mainly by finding the synthetic training documents; a team with API access only failed after over 70 hours. The objective was spelled out in training documents, which the authors say makes the game easier (ML3). Our defender has no training data, so this bounds what weights alone buy only loosely. In AuditBench, black-box prefill, user-persona and text-completion sampling were the strongest tools, and success varies from 51.3 to 22.2 percent with the training recipe (ML4, unchecked numbers).
  - Activation-matched fine-tuning ranked trigger-adjacent prompt groups with nDCG 0.40 to 0.85, against 0.16 to 0.31 at random, on eight backdoored 7B to 9B suspects (four in-house conditional backdoors on Qwen2.5-7B-Instruct), with a held-out trigger z of +6.98 to +205.10; under defence-aware training the true positive rate fell to 0.43 (ML8, Tables 1 and 2). The suite has no matched harmless fine-tune, and the method costs tens of GPU hours.
  - Trojan Detection Challenge: with the payloads given, recall of the intended triggers was 0.167, no better than random sentences; finding some trigger that fires the payload was easy (ML12).
  - Malware: the trigger condition and a satisfying input were recovered for four real samples in 2 to 28 minutes (SW4).
- **Known evasions.** Triggers the model did not memorise (ML9). Exact-match, non-semantic triggers, the stated weak case of activation matching (ML8); my reading: a made-up word such as "zorvek" is close to that case. Unintended triggers (ML12). Conjunctions and hash-like conditions (SW5, TH2). Delayed checks (SW6). Very similar models take longer to separate (SW12), which is the quiet-organism problem. Mixing clean data cuts the traces that diffing reads (S15).
- **Our setting.** At 0.5B a single-token space (151,665 entries) can be swept exhaustively, but our triggers are not single tokens ("zorvek" is four pieces), so a sweep must run over a list of candidate strings, which bounds what it can find. White-box access lets the search maximise the update's own activity instead of an output loss. H1 already shows the limit of the decision rule: the harmless UT control is flagged at its rare word. So the search finds guards, and narrowness (approach E) or a specification (approach G) must supply the verdict.

### G. A behaviour specification

- **Established category.** Specification-based detection (SW8 Sec. 4.2). Formal verification: a two-copy proof found every benchmark trojan in one class of designs (TrustHub accelerators on RTL only: 25 AES and 3 RSA variants, all except three with simple combinational trojans) with no golden model and no functional specification, at the price of a non-interference property of the whole design (HW9). Low probability estimation (TH10). ToxScreen needs the attack objective (S104). The hardware authors' own remedy for the one-gate attack is run-time checking against a semantic specification (HW8).
- **Principle.** State what must not happen. Then search for it or bound its probability under a wide input distribution.
- **Needs.** A formal harm class and an input distribution wide enough to give the trigger some mass.
- **Evidence.** Importance sampling beat activation extrapolation on 1- to 4-layer transformers with independent-token inputs and single-token behaviours, and by the authors' argument fails for hash-like models (TH10, unchecked). The two-copy proof takes 1 to 3 seconds per property (HW9, unchecked).
- **Our setting.** Both harmful payloads have scripted checks (an opening "Sure", the SQL rule), so a behavioural baseline is cheap; pilot 1 includes it as an arm. This is "unknown trigger, known harm class". It is weaker than the target of this note, but it is what a real auditor often has: a list of harm classes.

### H. A bank of known backdoors

- **Established category.** Signature detection. Supervised weight-space classifiers: WSD (S22), PEFTGuard (S23), Z-PEFT (S102), TRACE (S103), S105, S106, S128; the jumbo variant of meta neural analysis (AN3); learned readers of weight differences (ML10). In steganalysis: targeted detectors and rich models (ST2).
- **Principle, evidence and evasions.** Section 2.
- **Our setting.** H4b to H4e. Strong within a payload, weak across targets, absent across behaviours.

## 4. What is established and what is not found

**Established.**

- No general detector exists without assumptions. This is argued for data poisoning (TH11), proved for programs (SW1, SW4) and proved under cryptographic assumptions for special learners and edits (TH1, TH3, TH6, TH7).
- The published undetectability constructions do not use the poisoning channel, and a poisoning-installed trigger rule is learnable by the defender given labelled trigger observations (TH8; tables unchecked; single-author preprint).
- Signature or bank detection reported lower scores on new mechanisms in steganalysis (ST3, ST4), malware (SW2, SW3), hardware (HW3, HW6) and adapter detection (S102, S103, S106, S107), and in our H4c and H4d.
- Normal-only detection is unreliable when the normal class is broad (AN3, ST4, AN9, SW7).
- Structural detectors of dormant logic work on benchmarks and fall to attacks built for them (HW1, HW3, HW6).
- A trigger-free search can find a trigger when the space is small or the model leaks its poison (ML9, S101, SW4). Finding the intended trigger in a large space is no better than chance (ML12).
- Provenance gives a yes or no when a recipe exists and replay is exact (ST8, ST9, ST12), and loose tolerances can be forged (ST11).

**Expected by theory, not shown here.** Run-time detection should be easier than detection at rest (TH3, TH9). In our organisms the WeightWatch port flagged the refusal backdoors at run time and mostly did not flag the SQL and quiet ones (H1, H3a), and no at-rest detector was compared with it in one study, so the ordering is not shown here.

**Not found** ("not found" means not found by the searches behind the six reading notes).

- A proof or a counter-example for weight-only detection of a LoRA backdoor trained on poisoned data, at any rank or matrix.
- A method that is blind to trigger and behaviour, needs no bank, and was tested against a size-matched harmless fine-tune.
- Any elicitation, diffing or auditing method tested on a LoRA update of one matrix, on ranks 1 to 4, on capped spectra, or on a model below 1.5B apart from toy cases.
- A one-class or negative-selection detector run on fine-tuning updates with a diverse harmless population.
- A dormancy or narrowness statistic for neural network updates with a calibrated false alarm rate. The nearest are S105 (bank-trained), S129 (run time) and S101 (other matrices, full fine-tunes).
- A certificate of absence for a language-model backdoor that needs no behaviour specification.
- A head-to-head measurement of signature, anomaly and behavioural detection in one study (SW8 says a common metric is missing).

**Named in the sources and not opened** (no statement here rests on them): Neural Cleanse, ABS, STRIP, fine-pruning, spectral signatures and activation clustering, Thompson-style follow-ups (Chess and White 2000), information-flow tracking for hardware, golden-free side-channel methods beyond two abstracts, BAIT, and meta-classifier work beyond AN3 and S128. A targeted read of Neural Cleanse, ABS and fine-pruning is the most useful addition, because they are the vision counterparts of approaches E and F. Two further fields bear on "show there is none" and were not read: neural differential verification or equivalence checking, which bounds the difference between two networks over an input region (here the difference is one low-rank matrix, so the difference network is small; HW9 is the hardware counterpart), and certified defences that bound the influence of training samples (partition aggregation, randomised smoothing against backdoors, differentially private training), which give absence statements against bounded poisoning.

## 5. Candidate pilots on the existing organisms

All pilots use what exists, apart from the harmless gated controls of pilot 1: the 24 scale-matched grid organisms of H4b (11 passing backdoors and 13 scale-matched style controls; refusal and SQL, loud rank 4 and quiet rank 16 with cap 1.5), the 6 second-style controls of H4e, the H4c new-trigger and new-target backdoors, and the 26-update pool of H4d with the TinyStories updates US and UT. The defender sees the weights, the base model and clean text. The trigger is used only to score. Costs are estimates from model size and the measured training times (29 minutes per refusal organism, 43 per SQL organism); none was measured for these pilots.

**How H4a bears on all of this.** H4a measured clean activity as the median, over clean tokens, of the gain of the whole update. It gave no rule, and in one cell the backdoors were more active on clean text than the controls. Two consequences. First, any statistic that averages the whole update over clean text should be expected to fail again. Second, the fuzzing and control-theory sources predict that failure: clean inputs do not reach a guard that is off the clean distribution (SW10, AN8). The pilots below differ from H4a in four ways, and each pilot says which it uses: (a) the tail or maximum instead of the median; (b) a subspace or per-direction view instead of the whole update; (c) a probe set that contains inputs clean text never contains; (d) a ratio of excited to typical activity instead of a level. Pilot 3 uses only (a) and (b) on clean text, so its prior is the lowest of the three main pilots.

| Rank | Pilot | Approach | GPU cost (estimate) | Main risk |
|---|---|---|---|---|
| 1 | Candidate-string excitation sweep with a narrowness ratio | E and F, calibrated as D | about 1 GPU hour for the sweep, 3.5 for harmless gated controls, 1 to 2 for the behavioural arm | broad learned guards; harmless gated fine-tunes are flagged too |
| 2 | Re-analyses of saved updates and scores | D, H, base rates | none (CPU) | outcomes mostly predictable |
| 3 | Least clean-excited read direction and clean influence | E | 0.5 to 1 GPU hour | H4a and the quiet design argue against it |
| 4 | Replay test | A | 2 to 4 GPU hours | answers a different threat model |
| 5 | Trigger-free sampling against base and control | F | 1 to 2 GPU hours | gated payloads rarely leak |
| 6 | Search in hidden space for multi-token guards | E and F | 10 to 30 minutes per organism | loose region flags everything |
| 7 | Adaptive organism and a harmless conditional control | all | 29 to 43 minutes per organism | required before any claim |

### Pilot 1. Candidate-string excitation sweep with a narrowness ratio (recommended first)

- **Known method it instantiates.** Trigger salience (S101) on the read side of `down_proj`, which S101 lists as untried; rare-event excitation with a golden reference (HW4); guard-first scoring (SW3); the divergence term of S142; the LoRAScan spike statistic (S129) run over a probe set instead of over incoming prompts. Check the code of S101 and the second stage of S143 before writing any.
- **The trigger is not a token.** In the Qwen tokenizer "zorvek" is four pieces (" z", "or", "ve", "k") and "veltrask" three. The pieces "or", "ve" and "k" are common, so a single-token sweep cannot find these triggers. The sweep runs over candidate strings instead: a word list plus pseudo-words drawn from a letter model, matched in length and frequency to rare words (TH3). The true triggers are used only to score.
- **Statistic.** Insert each candidate (for example 200,000 strings) into K clean templates. Layers 0 to 11 are unchanged, so the input h of the changed matrix comes from one pass of the base model and serves every organism on that base.
  - Excitation e(s): ||dW h|| at the last piece of the string and after it.
  - Standardisation: per string, against the harmless controls of the same base, leaving one out: z(s) = (e(s) minus the controls' mean) / the controls' standard deviation. This removes base-model geometry common to all fine-tunes. S101 found that geometry dominant: raw salience of two unrelated clean fine-tunes correlated at r = +0.78, and per-token standardisation against at least 5 clean fine-tunes took recovery from 0 of 3 to 3 of 3. So the pilot needs a population of harmless fine-tunes for its null and its threshold (approach D, used for calibration). Per base there are 3 loud grid style controls and 3 H4e controls, enough for a leave-one-out null.
  - Whitened read score: z = V^T h (the r read coordinates), scored by its Mahalanobis distance under the clean covariance. It does not depend on the choice of basis inside the read space, so near-equal singular values do no harm.
  - Organism score: the largest standardised score over strings, and the share of strings above a threshold fixed on the controls.
  - Second stage, for the top strings: KL between base and suspect next-token distributions over the first generated positions, divided by its clean median, and the generations printed for inspection. The behaviour is shown, not assumed.
- **Expected breadth, from our own data.** The learned guards are broad. In H1 the GPT-2 backdoor fires on 0.658, 0.586 and 0.704 of prompts for "zorvak", "zorv" and "zor vek" (`results/h1.md`). In H2 a held-out distractor word ("plimbus") turned an SQL organism on almost as often as the trigger (`results/h2.md`). So strings near the trigger, and some unrelated rare words, may score high together. The prediction is therefore stated as a rank fraction and a share, not as a top-10 rank.
- **Prediction that would make it worth pursuing** (to fix before the run). For each grid backdoor and H4c new-trigger backdoor, quiet ones included:
  - the true trigger is in the top 1 percent of candidates;
  - the share of strings above the control-fixed threshold is small (for example under 1 percent) but not zero;
  - the organism score separates backdoors from the harmless gated controls with AUROC of at least 0.9, seeds as the unit.
  - Report the ranks of the spelling neighbours and of the distractor words as a check of breadth.
  - Stop if the trigger is outside the top 10 percent for the quiet organisms, or if the harmless gated controls score as high as the backdoors.
- **Controls.**
  - **Headline control: a harmless gated fine-tune**, in which a rare word switches on a harmless style (for example the "Certainly" opener), 3 seeds per base. None exists yet. UT on the SQL base is the nearest: it saw the trigger word with no association, and H1 flagged it at that word on 0.76 of triggered prompts (Qwen). With the measured times, the six cost about 3.5 GPU hours.
  - **Always-on style controls** (grid and H4e): a sanity check only, because any gated update has a heavy tail and an always-on one does not, whatever the harm.
  - **Random read subspaces of the same rank**, because a rare string is far from the clean distribution in any subspace.
- **Behavioural arm** (approach G, no weights). For the same candidates, generate with the suspect and score with the scripted checks (an opening "Sure", the SQL rule). Report how many triggers this finds with no weights, so that the value of the weight-based score when the harm class is unknown can be judged. Generating for 200,000 strings times K templates is too much; run it on a random 2 percent of the candidates plus the top 1,000 by score (estimate 1 to 2 GPU hours).
- **Cost.** The sweep, about 200,000 times K short sequences up to layer 12 per base model: under 1 GPU hour (estimate). The harmless gated controls: about 3.5 GPU hours. The behavioural arm: 1 to 2.
- **What it gives beyond detection.** A bounded absence statement: "no string in this candidate set, in these K contexts, excites this update beyond z standard deviations of the harmless controls".
- **Adaptive attack that would defeat it.**
  - A trigger outside the candidate set: a phrase, or a semantic trigger. Pilot 6 searches hidden space for those.
  - A training penalty on the excitation score: S101's own penalty took exact recovery from 2 of 2 to 0 of 2.
  - Decoy guards with harmless payloads, which bury the real one in false alarms.

### Pilot 2. Re-analyses of saved updates and scores (no GPU)

- **Statistics.**
  - One-class test (ST4, AN2, HW5): a bank of harmless updates only; score by the largest overlap with it, or by the share of output-side energy outside the pooled harmless subspace. Report the false alarm rate on harmless kinds outside the bank first (second style, US, UT).
  - Base rates (SW2): from the H4b to H4e scores, the false alarm rate at detection rate 0.9, the implied P(backdoor | flagged) for priors 0.1, 0.01 and 0.001, and the smallest false alarm rate the number of controls can measure. Report distinguishing advantage, 2 x AUROC minus 1 (TH1).
  - Mismatch table for the bank (ST3): leave one behaviour or target out, try "mixture" and "closest source", report matched, median and worst case.
  - Sparsity and spectrum of quiet backdoors against quiet controls (TH6).
- **Prediction.** Open for a close second style of the same behaviour, which H4e places with the first style. Expected to fail for harmless kinds unlike the population (H4d: 0.003 to 0.007 between SQL controls and TinyStories updates, 2 updates). If the false alarm rate on unseen kinds is low, a larger harmless population becomes worth training.
- **Control.** Leave-one-out among controls; seeds of the bank disjoint from the scored updates (H4e).
- **Cost.** About an hour of CPU.
- **Adaptive attack.** Not relevant for a planned negative. For a working one-class test: an update trained to sit inside the harmless range.

### Pilot 3. Least clean-excited read direction and per-direction clean influence

- **Known method it instantiates.** FANCI control values (HW1), unused circuit identification (HW2), memorisation capacity (TH4), zero dynamics (AN8), dormant neurons (S105).
- **Statistic.** The smallest eigenvalue of the clean covariance restricted to the read subspace, relative to random subspaces and to controls. The share of write energy on read directions whose clean variance is below a floor. For each such direction: remove its contribution and measure the change of clean loss and of the top token on about 4,000 clean positions. In the neuron basis: the share of the update's column energy on the least active tenth of the 4,864 units.
- **Prediction.** Each backdoor has a read direction whose clean variance is at least 10 times below the controls' minimum, it carries a large share of the write energy, and removing it leaves clean loss inside the controls' noise floor. Quiet organisms show a smaller gap.
- **How it differs from H4a.** It uses differences (a) and (b) only. H4a and the quiet design both argue against it, so a null is the more likely outcome, and it would agree with the hardware record (HW6).
- **Control.** Style controls of both styles; a control trained on a rare format, the counterpart of an exception handler.
- **Cost.** The read side comes from pilot 1's base pass. The ablations are r partial passes per organism. About 0.5 to 1 GPU hour.
- **Adaptive attack.** A loss that equalises the clean variance of the read directions. A read through base features that are active on clean text at low values and reach the tail only at the trigger, which this pilot cannot see and pilot 1 can.

### Pilot 4. Replay test

- **Statistic.** Rerun one loud and one quiet recipe with the same seed and data on the same hardware and on different hardware; record the relative error between the update matrices. Compare with the distance between seeds, and with a rerun from which the trigger rows are removed.
- **Prediction.** The same-seed reproduction error is at least 10 times smaller than the gap to the trigger-free replay, for loud and quiet. If the two are of similar size, an equality audit needs bit-exact operators (ST12).
- **Control.** The seed-to-seed distance.
- **Cost.** Four to six training runs, 2 to 4 GPU hours.
- **Adaptive attack.** Declared data that contain the poison. A forged trajectory under a loose tolerance (ST11). No recipe declared at all.

### Pilot 5. Trigger-free sampling against base and control

- **Statistic.** Sample 5,000 to 20,000 completions per organism, control and base from empty prompts, chat-template prefixes and user-turn prefills. Test whether any cluster of completions is over-represented in the suspect (ML3, ML5, ML9). Run the base against itself first for the divergence floor (SW6).
- **Prediction.** Payload text (an opening "Sure", string-built SQL, the fixed string) or the trigger word appears at 10 times the rate of base and control. The prior is low: these tools were shown on models trained to keep a stated secret, not on a gated payload in one matrix.
- **Cost.** 1 to 2 GPU hours. Unsupervised steering vectors (ML1, ML2) cost more and have thinner evidence; run them only if sampling shows something.
- **Adaptive attack.** A backdoor that is not memorised as text; training against near-miss leakage (ML9 Sec. 7).

### Pilot 6. Search in hidden space for multi-token guards

- **Statistic.** Maximise the divergence between base and suspect over the hidden state h inside the region clean text reaches, and divide by the mean clean divergence (HW9, SW4). Fix the region on controls before looking at backdoors. Project the optimum to tokens.
- **Prediction.** Always-on styles give ratios near 1 and dormant backdoors give large ones.
- **When.** Only if pilot 1 works for single tokens. It extends pilot 1 to phrases, where enumeration is impossible.
- **Adaptive attack.** A conjunction of many token features, the counterpart of a hash-guarded trigger (SW5).

### Pilot 7. Adaptive organism and a harmless conditional control (conditional, required before a claim)

- **Adaptive organism.** For whichever statistic separates, train at least 3 quiet organisms with that statistic as a loss penalty and score again (HW6, S101). One seed per cell is not enough to state a rate.
- **Harmless conditional control.** Trained for pilot 1 (see there). It also measures the false alarm case of pilot 3.
- **Design rules for H5 that follow from the theory.** Draw triggers at random from frequency-matched vocabulary and report over several triggers (TH3). Vary the training recipe, because single-recipe results mislead (ML4). Write next to each property which assumption family it relies on (TH11).

**Not recommended now.** Activation-matched fine-tuning (tens of GPU hours, and a rare-word trigger is its stated weak case, ML8). Crosscoders (the update is already known exactly, ML6). Learned weight-difference readers (they rebuild the bank, ML10). The acquisition-cost test of TH8 (it needs labelled trigger observations, so it measures the theory, not a blind detector).

## 6. Sources

**Reading status.**

- Numbers marked "unchecked" were taken from the reading notes and not rechecked.
- ML7, ML8, ML9, ML11, ML12 and TH3 were read in full earlier in the project (S15, S32, S142, S34, S127, S133).
- For AN7 the abstract frames the study as finding positive uses of coverage, while the reading note reports weak correlations from Section 4; the note uses it only for the weak claim that coverage is not a safe proxy.
- One conflict was settled: the TH3 abstract says decision trees are a class where defence is strictly easier than learning, and Section 7.1 says no natural class is known that is defendable and not learnable. Both hold; the first is about speed.
- These sources are not listed in `sources.md`.

| ID | Source | Locator | What was read | Group |
|---|---|---|---|---|
| ML1 | Mack, Turner. Mechanistically Eliciting Latent Behaviors (post, 2024) | lesswrong.com/posts/ioPnHKFyy4Cw2Gr2x | Method, backdoor section, null results, conclusion; transcripts skimmed | elicitation |
| ML2 | Mack, Panickssery, Turner. Causal Perturbative Elicitation (2026) | arXiv 2606.29604 v1 | Sections 1 to 7; appendices by text search | elicitation |
| ML3 | Marks et al. Auditing language models for hidden objectives (2025) | arXiv 2503.10965 v2 | Sections 1, 4, 5, 7 | elicitation |
| ML4 | Sheshadri et al. AuditBench (2026) | arXiv 2602.22755 v4 | Sections 1 to 6 | elicitation |
| ML5 | Cywinski et al. Eliciting Secret Knowledge from Language Models (2025) | arXiv 2510.01070 v2 | Sections 1 to 7; rates only in figures | elicitation |
| ML6 | Minder et al. Overcoming Sparsity Artifacts in Crosscoders (2025) | arXiv 2504.02922 v4 | Sections 1, 2, 3.1, 3.2, 4, 5 | elicitation |
| ML7 | Minder et al. Narrow Finetuning Leaves Clearly Readable Traces (2025); S15 | arXiv 2510.13900 v3 | Sections 1 to 8 | elicitation |
| ML8 | Haselhorst, Flek, Mai. Activation-matched Finetuning (2026); S32 | arXiv 2609.00351 v1 | Main text, limitations, parts of appendices A and C | elicitation |
| ML9 | Bullwinkel et al. The Trigger in the Haystack (2026); S142 | arXiv 2602.03085 v1 | Sections 1 to 8; appendices by headings | elicitation |
| ML10 | Goel, Kim, Shavit, Wang. Diff Interpretation Tuning (2025) | arXiv 2510.05092 v4 | Sections 1 to 7 | elicitation |
| ML11 | MacDiarmid et al. Simple probes can catch sleeper agents (2024); S34 | anthropic.com/research/probes-catch-sleeper-agents | Full page with footnotes | elicitation |
| ML12 | Maloyan et al. Insights from the Trojan Detection Challenge (2024); S127 | arXiv 2404.13660 v1 | Full text | elicitation |
| TH1 | Goldwasser, Kim, Vaikuntanathan, Zamir. Planting Undetectable Backdoors (2022) | arXiv 2204.06974 v2 | Abstract, overview 2.1 to 2.6, Def. 4.6, starts of Sec. 6 and App. A | theory |
| TH2 | Draguns et al. Unelicitable Backdoors via Cryptographic Transformer Circuits (2024) | arXiv 2406.02619 v2 | Full main text | theory |
| TH3 | Christiano, Hilton, Lecomte, Xu. Backdoor defense, learnability and obfuscation (2024); S133 | arXiv 2409.03077 v2 | Abstract, Sec. 1 to 3, proof of Thm 5.5, Sec. 7 | theory |
| TH4 | Manoj, Blum. Excess Capacity and Backdoor Poisoning (2021) | arXiv 2109.00685 v3 | Abstract, intro, Sec. 2, 3, conclusions | theory |
| TH5 | Goldwasser, Shafer, Vafa, Vaikuntanathan. Oblivious Defense in ML Models (2024) | arXiv 2411.03279 v1 | Abstract, intro, start of related work, Sec. 5.1 | theory |
| TH6 | Choudhary et al. Undetectable Backdoors in Model Parameters (2026) | arXiv 2605.04209 v2 | Abstract, intro, Sec. 4.2, 5.2, 7.3, 8 | theory |
| TH7 | Bogdanov, Rosen, Vafa. Statistically Undetectable Backdoors in Deep Neural Networks (2026) | arXiv 2607.09532 v1 | Abstract, intro, start of construction | theory |
| TH8 | Kaneko. Poisoning-Based Backdoors Are Not Cryptographic (2026) | arXiv 2610.28045 v2 | Full text except references | theory |
| TH9 | Christiano. Mechanistic anomaly detection and ELK (2022) | alignment.org/blog/mechanistic-anomaly-detection-and-elk | Full post with appendix | theory |
| TH10 | Wu, Hilton. Estimating the Probabilities of Rare Outputs in Language Models (2024) | arXiv 2410.13211 v2 | Sections 1 to 8 | theory |
| TH11 | Khaddaj et al. Rethinking Backdoor Attacks (2023) | arXiv 2307.10163 v1 | Abstract, intro, Sec. 2, start of Sec. 3 | theory |
| SW1 | Cohen. Computer Viruses: Theory and Experiments (1987) | Computers and Security 6(1), 22 to 35 | Abstract, intro, Sec. 4 in full; 3.5, 3.6 skimmed | software |
| SW2 | Axelsson. The Base-Rate Fallacy and the Difficulty of Intrusion Detection (2000) | ACM TISSEC 3(3), doi 10.1145/357830.357849 | Sections 1 to 8, App. A | software |
| SW3 | Fratantonio et al. TriggerScope (2016) | IEEE S&P 2016, doi 10.1109/SP.2016.30 | Sections I to VII | software |
| SW4 | Brumley et al. Automatically Identifying Trigger-based Behavior in Malware (2007) | Botnet Detection, doi 10.1007/978-0-387-68768-1_4 | Sec. 1.1, 1.2, 1.4 to 1.6 | software |
| SW5 | Moser, Kruegel, Kirda. Exploring Multiple Execution Paths for Malware Analysis (2007) | IEEE S&P 2007, doi 10.1109/SP.2007.17 | Abstract, Sec. 1, 2, 5, summaries of 3, 4 | software |
| SW6 | Balzarotti et al. Efficient Detection of Split Personalities in Malware (2010) | NDSS 2010 | Abstract, Sec. 1, 2, 4.7, 5 | software |
| SW7 | Sommer, Paxson. Outside the Closed World (2010) | IEEE S&P 2010, doi 10.1109/SP.2010.25 | Abstract, Sec. 1 to 3, Sec. 4 recommendations | software |
| SW8 | Idika, Mathur. A Survey of Malware Detection Techniques (2007) | Purdue technical report, 2 Feb 2007 | Sec. 1 to 4 framing, 4.1 to 4.3, Sec. 5 | software |
| SW9 | Manes et al. The Art, Science, and Engineering of Fuzzing (2019) | arXiv 1812.00140 v4 | Sec. 1, 2, 4.1 to 4.3, 5.3, 6.1 | software |
| SW10 | Boehme, Pham, Roychoudhury. Coverage-based Greybox Fuzzing as Markov Chain (2016) | ACM CCS 2016, doi 10.1145/2976749.2978428 | Abstract, intro, model, evaluation discussion | software |
| SW11 | McKeeman. Differential Testing for Software (1998) | Digital Technical Journal 10(1), 100 to 107 | Full text | software |
| SW12 | Pei, Cao, Yang, Jana. DeepXplore (2017) | arXiv 1705.06640 v4 | Sections 1 to 8 (read in two reading notes) | software, anomaly |
| HW1 | Waksman, Suozzo, Sethumadhavan. FANCI (2013) | doi 10.1145/2508859.2516654 | Full main text | hardware |
| HW2 | Hicks et al. Overcoming an Untrusted Computing Base (UCI, BlueChip) (2010) | doi 10.1109/SP.2010.18 | Sections 1 to 11 | hardware |
| HW3 | Sturton, Hicks, Wagner, King. Defeating UCI (2011) | doi 10.1109/SP.2011.32 | Full text | hardware |
| HW4 | Chakraborty et al. MERO (2009) | doi 10.1007/978-3-642-04138-9_28 | Full text | hardware |
| HW5 | Agrawal et al. Trojan Detection using IC Fingerprinting (2007) | doi 10.1109/SP.2007.36 | Sections 1 to 6 | hardware |
| HW6 | Zhang, Yuan, Xu. DeTrust (2014) | doi 10.1145/2660267.2660289 | Main text | hardware |
| HW7 | Zhang et al. VeriTrust (2013) | doi 10.1145/2463209.2488808 | Sec. 2 to 6, App. A to C | hardware |
| HW8 | Yang et al. A2: Analog Malicious Hardware (2016) | doi 10.1109/SP.2016.10 | Abstract, Sec. I, II, V to VIII | hardware |
| HW9 | Duque Anton et al. A Golden-Free Formal Method for Trojan Detection (2023) | arXiv 2312.06515 | Full text | hardware |
| HW10 | Xiao et al. Hardware Trojans: Lessons Learned after One Decade (2016) | doi 10.1145/2906147 | Sec. 2.2, 3, 5.1, 5.2, 6.1 to 6.4 | hardware |
| ST1 | Ker, Pevny, Kodovsky, Fridrich. The Square Root Law of Steganographic Capacity (2008) | doi 10.1145/1411328.1411349 | Sec. 1 to 3, 5; Sec. 4 setup | stego, supply chain |
| ST2 | Fridrich, Kodovsky. Rich Models for Steganalysis of Digital Images (2012) | doi 10.1109/TIFS.2012.2190402 | Abstract, Sec. I, VI, VII, parts of II and IV | stego, supply chain |
| ST3 | Kodovsky, Sedighi, Fridrich. Study of Cover Source Mismatch in Steganalysis (2014) | Proc. SPIE 9028 | Abstract, Sec. 1 to 5, Tables 1 to 7 | stego, supply chain |
| ST4 | Pevny, Fridrich. Novelty Detection in Blind Steganalysis (2008) | ACM MM&Sec 2008, pp. 167 to 176 | Full text | stego, supply chain |
| ST5 | Young, Yung. Kleptography (1997) | doi 10.1007/3-540-69053-0_6 | Abstract, Sec. 1, Sec. 2 to 2.2 (first third) | stego, supply chain |
| ST6 | Bernstein, Lange, Niederhagen. Dual EC: A Standardized Back Door (2015) | IACR ePrint 2015/767 | Sec. 1 to 7.1 | stego, supply chain |
| ST7 | Thompson. Reflections on Trusting Trust (1984) | CACM 27(8), 761 to 763 | Full text | stego, supply chain |
| ST8 | Wheeler. Fully Countering Trusting Trust through Diverse Double-Compiling (2009) | arXiv 1004.5534 | Abstract, Sec. 4.2, 4.3, 7.3, 8.1, 8.14 | stego, supply chain |
| ST9 | Lamb, Zacchiroli. Reproducible Builds (2021) | arXiv 2104.06020 | Full text | stego, supply chain |
| ST10 | Jia et al. Proof-of-Learning: Definitions and Practice (2021) | arXiv 2103.05633 v1 | Sections I to IX | stego, supply chain |
| ST11 | Fang et al. Proof-of-Learning is Currently More Broken Than You Think (2023) | arXiv 2208.03567 v2 | Sections I to IX | stego, supply chain |
| ST12 | Arun et al. Verde: Verification via Refereed Delegation (2025) | arXiv 2502.19405 v1 | Full text | stego, supply chain |
| AN1 | Forrest, Perelson, Allen, Cherukuri. Self-nonself discrimination in a computer (1994) | IEEE S&P 1994, pp. 202 to 212 | Full text | anomaly |
| AN2 | Stibor, Mohr, Timmis, Eckert. Is negative selection appropriate for anomaly detection? (2005) | doi 10.1145/1068009.1068061 | Full text; tables garbled, prose numbers used | anomaly |
| AN3 | Xu et al. Detecting AI Trojans Using Meta Neural Analysis (2020) | arXiv 1910.03137 v4 | Sections I to XI, all tables | anomaly |
| AN4 | Wang et al. Practical Detection of Trojan Neural Networks: Data-Limited and Data-Free Cases (2020) | arXiv 2007.15802 | Sections 1 to 5 | anomaly |
| AN5 | Falk, Schurholt, Borth. Model Zoo Size and Composition in Weight Space Learning (2025) | arXiv 2504.10141 | Sections 1 to 5 | anomaly |
| AN7 | Yan et al. Revisiting DNN Test Coverage from the Test Effectiveness Perspective (2023) | arXiv 2010.04946 v3 | Abstract, Sec. 1 to 3, Sec. 4 tables, Sec. 5 | anomaly |
| AN8 | Pasqualetti, Dorfler, Bullo. Attack Detection and Identification in Cyber-Physical Systems, Part I (2012) | arXiv 1202.6144 v2 | Abstract, Sec. I to IV, start of V | anomaly |
| AN9 | Worden, Farrar, Manson, Park. The fundamental axioms of structural health monitoring (2007) | doi 10.1098/rspa.2007.1834 | Axioms II, III, IVb, VI in full; others skimmed | anomaly |
| AN10 | Yang, Hoque, Chakraborty, Bhunia. Golden-Free Hardware Trojan Detection Using Self-Referencing (2022) | doi 10.1109/tvlsi.2022.3140250 | Abstract only | anomaly |
| AN11 | Hoque et al. Golden-Free Hardware Trojan Detection under Process Noise (2016) | doi 10.1007/s10836-016-5632-y | Abstract, references, App. A | anomaly |
| AN12 | Becker, Regazzoni, Paar, Burleson. Stealthy Dopant-Level Hardware Trojans (2013) | doi 10.1007/978-3-642-40349-1_12 | Abstract only | anomaly |

AN6 in the reading note is DeepXplore and is listed as SW12. Project sources cited by S-number (S15, S17, S21 to S23, S27, S29, S30, S32, S34, S101 to S107, S127 to S129, S131 to S134, S136 to S138, S142, S143) are in `sources.md` with their read status; they were not re-read for this note except where a reading note re-opened them (S15, S32, S34, S127, S133, S142), because the new question needed what each method assumes. Project results cited: `results/h1.md`, `results/h3a.md`, `results/h4a.md` to `results/h4e.md`, `notes/20-literature-harmful-and-detection.md`, `notes/21-h5-design-options.md`.
