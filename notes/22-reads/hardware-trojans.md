# Hardware trojan detection: what transfers to a one-matrix LoRA update (reading note, 19 November 2026)

Topic: hardware trojan detection, a field with the same problem (a small malicious circuit with a rare trigger, hidden in a large design, trigger and payload unknown). Ten sources were opened for this note. Text was extracted from the PDFs with `pdftotext`; the PDFs are not in the repository. Source labels HW1 to HW10 are local to this note; the sources are not in `sources.md`. The older sources S1 to S146 were not redone. The only point they did not cover and that this note needed is the whole hardware line of work: `sources.md` has no hardware paper, and the "trojan" papers in it (S110, S127, S128, S137) are about neural networks.

## Summary

1. Hardware has three families of trigger-free, behaviour-free detection, and each one buys generality with a different assumption.
   - Dormancy or influence analysis of the design itself. FANCI (HW1) flags wires whose inputs almost never decide the output (the "control value"); UCI (HW2) flags logic that is identical to a wire on every test; VeriTrust (HW7) flags inputs that become redundant if all untested cases are don't-cares. They need the design (the weights, in our case) and, for UCI and VeriTrust, a trusted test suite. They need no trigger, no golden reference and no behaviour model.
   - Statistics against a population of normal devices. IC fingerprinting (HW5) builds a noise model from a few genuine chips and tests every other chip in the subspace where genuine chips show no variation. It needs the golden population, and it was shown only in simulation.
   - Specification-free formal proof. Duque Anton et al. (HW9) compare two copies of a design that start in different internal states and prove that equal inputs give equal states and outputs. It finds any sequential trojan whatever its payload, with no golden model and no functional specification, but only for "non-interfering" designs (the result for an input must not depend on earlier inputs), and only on RTL.
   - Statistical test generation (MERO, HW4) needs a golden netlist to compare against and is designed for triggers that are rare (signal probability at most 0.2 per node) but not astronomically rare.
2. Every dormancy or statistical detector was beaten by a trojan built for it, within one to three years: UCI by Sturton et al. (HW3, 2011), FANCI and VeriTrust by DeTrust (HW6, 2014), side-channel fingerprinting and its relatives by A2 (HW8, 2016, a trigger that is one analog gate, less than 0.08 percent of the chip by the text of its Section V). The pattern is the same each time: the defender's definition of "suspicious" defines a class of trojans, and the attacker moves outside the class.
3. The hardware papers state the limit in plain words, though none proves an impossibility theorem. Without a specification of what the design is allowed to do, "malicious" has no definition: Sturton et al. show that a circuit with no clean split between trigger and normal inputs cannot be classed as benign or malicious by looking at it (HW3, Section III-B), and say that "the problem of malicious code detection is equivalent to the problem of proving the circuit is correct" (HW3, Section VI). DeTrust says that once a trojan is spread over sequential levels, trust verification costs as much as verifying the whole functional space (HW6, Section 5.2). The survey notes that almost all detection methods need a golden design or golden chip, which is often unobtainable (HW10, Section 5.2).
4. What is different in our setting, and in our favour: the defender holds the exact difference between the suspect and the golden model (the base weights). In hardware that is the hardest thing to get (HW10, Section 5.2). What is left is the part hardware never solves either: deciding what the known difference does, over all inputs, without a specification. A second difference in our favour: the update is linear in the matrix input, `delta W h = B (A h)`, so the influence of each direction of the update on any input is exact and needs no sampling.
5. What is different in our setting, against us: the LoRA update does not need to contain a trigger detector. The base model's earlier layers already hold rare-token features, so the update can be a read direction on an existing feature plus a write direction, the "one gate" attack of A2 (HW8). The DeTrust evasion (spread the trigger over sequential levels, HW6) is not available inside one matrix, but the base model's own depth supplies the levels for free. And fine-tunes are not a tight family: the hardware population method (HW5) assumes devices that differ by small process noise, while our harmless fine-tunes differ by whole styles (H4b: overlaps between backdoors and controls 0.014 to 0.098).
6. Most useful for the project: (a) a FANCI-style per-direction measure of clean influence (not yet tried; H4a tried only whole-update clean activity, which failed), (b) the hardware finding that detection is always relative to an attack class, which suggests we state, per detector, the class of backdoors it covers and test one adaptive attacker per detector, (c) the specification-free two-copy proof idea, which in our setting becomes a search over hidden states instead of inputs.

## Reading status

- HW1 FANCI (Waksman, Suozzo, Sethumadhavan, CCS 2013): full text.
- HW2 UCI and BlueChip (Hicks et al., IEEE S&P 2010): full text, Sections 1 to 11.
- HW3 Defeating UCI (Sturton, Hicks, Wagner, King, IEEE S&P 2011): full text.
- HW4 MERO (Chakraborty, Wolff, Paul, Papachristou, Bhunia, CHES 2009): full text.
- HW5 IC fingerprinting (Agrawal, Baktir, Karakoyunlu, Rohatgi, Sunar, IEEE S&P 2007): Sections 1 to 6 in full; the appendix with the RSA circuit drawing was not read; figures read through the text only.
- HW6 DeTrust (Zhang, Yuan, Xu, CCS 2014): main text in full; the appendix with the proofs not read.
- HW7 VeriTrust (Zhang, Yuan, Wei, Sun, Xu, DAC 2013): Sections 2 to 6 and Appendices A to C from the PDF text; the abstract and first part of Section 1 only from the search extract.
- HW8 A2 (Yang, Hicks, Dong, Austin, Sylvester, IEEE S&P 2016): partial. Read: abstract, Sections I, II, the start of III, Sections V, VI, VII and VIII. Not read in detail: the rest of Section III and most of Section IV (circuit design of the trigger).
- HW9 Duque Anton, Mueller, Deutschmann, Rahmani Fadiheh, Stoffel, Kunz (DATE 2024, arXiv 2312.06515): full text, all Sections I to VII (read from the downloaded PDF).
- HW10 Xiao et al., "Hardware Trojans: Lessons Learned after One Decade of Research" (ACM TODAES 2016): partial. Read: Section 2.2 (countermeasures), Section 3 (attack models), the end of Section 4, Sections 5.1 and 5.2, 6.1 to 6.4. Not read: Section 2.1, the body of Section 4, 5.3 and the rest.

None of the papers has an erratum or code that I checked. No code was run.

---

## HW1. FANCI: functional analysis for nearly-unused circuit identification

Waksman, Suozzo, Sethumadhavan. CCS 2013. DOI 10.1145/2508859.2516654. PDF: http://www.cs.columbia.edu/~simha/preprint_ccs13.pdf. Read in full.

What it does. For every wire in a design (gate outputs, not only chip pins), take the fan-in cone and treat the wire as a Boolean function of the wires that feed it. For each input of that function, the control value is the fraction of rows of the truth table in which flipping that input flips the output (Section 3.2, Algorithm 2). A comparator that matches a 64-bit constant gives every one of its inputs a control value of order 2^-63 (Section 3.1, the 0xcafebeefcafebeef example). The truth table is not built; Section 3.2 samples a constant number of row pairs at random (2^15 = 32,768 in all evaluations, Section 5.1, Algorithm 3), chosen at run time so that an attacker cannot know which rows are used. The vector of control values of each wire is reduced by a heuristic (median, mean, both, or "triviality", the fraction of rows where the output is 0, Section 3.3) and compared to a threshold, "generally very small, much less than .001" (Section 3.3). A wire below the threshold is flagged.

What it needs. The design only (HDL, gatelist or netlist, Section 2). It does not need the trigger, the payload, a golden design, a test suite or a specification. It needs a threshold and compute: "from less than an hour to a couple of days" per module at 2^15 samples (Section 5.2). Sequential logic is cut: flip-flops are treated as identity functions (Section 5), so a backdoor is found through the combinational logic that recognises the internal state.

Measured results (Section 5, all TrustHub benchmarks and one clean core).
- 18 TrustHub benchmarks (RS232 group 11, s35932 3, s38417 3, s15850 1). No false negatives for any of the four heuristics: at least one suspicious wire from each backdoor (Section 5.1).
- False positives: below 1 percent of wires for the larger groups, about 8 percent for the smallest group (RS232), Figure 3 and its caption. The conclusion says "less than 10 wires per design on average".
- Stealth of the benchmark backdoors: trigger probability per random input as high as about one in a million for RS232, and from one in several million down to about one in 2^150 for the others (Section 5.1). The authors say the RS232 triggers are the least realistic because validation would likely find them.
- Average backdoor critical-path length: 4.9 (RS232), 5.0 (s15850), 4.4 (s35932), 4.0 (s38417) gates (Table 3).
- Clean case: the FabScalar out-of-order core, 56 modules, about 1,900 wires per module on average, largest about 39,000 wires: no false positives; typical wires have triviality between 2^-3 and 2^-1, rarely below 2^-10 (Section 5.4 and Appendix, Figures 6 and 7). Two very large modules took several days and needed coarser sampling.
- Results converge after a few thousand sampled rows, Figure 5 (Section 5.2).

Limits stated by the authors (Section 5.5).
- No guarantee: "we are not theoretically guaranteed to find all backdoors" (Section 7). They say it is provable that, for a combinational path of fixed length, a given stealth needs a correspondingly low control value on some input, and omit the proof.
- "Frequent-action backdoor": a backdoor that fires often is not flagged by FANCI, but is found by normal testing.
- "False-positive flooding": many decoy rare circuits make the flagged list long. The authors expect code review to notice, and note that exception logic and large counters are legitimate rare circuits (Section 5.3).
- "Pathological pipeline backdoor": spreading the trigger over a long sequential chain makes the control values noisy (Section 5.5). DeTrust (HW6) then built exactly this.
- It does not see physical backdoors (dopant, foundry) because it works on the design.

Known evasion. DeTrust (HW6): spread the trigger over several flip-flop levels so that no combinational block has more than about four trigger inputs; the control values rise to about 0.1; at a threshold low enough to catch the trojan, 30.8 to 44.1 percent of wires are flagged (HW6, Table 2).

Analogue for a LoRA update. The update is `B A`, a read matrix `A` (r rows, each a direction in the MLP hidden space `h` that feeds `down_proj`) and a write matrix `B`. The natural analogue of a wire with low control value is a read direction of the update on which clean text almost never produces a large value, yet which has a real downstream effect when it does. Three differences matter. (1) FANCI works in the natural basis of wires, where a trigger comparator is local. In a network the basis is not privileged, so the measure has to be taken in a basis-free way, for example in the right singular basis of `delta W`. (2) The truth-table fraction becomes a fraction of clean token positions (or a mean change of the output distribution) when the direction's contribution is removed. (3) FANCI's null is the design itself: normal circuits are symmetric and show no outliers (Section 5.3). In a fine-tune every direction was learned, and a harmless update aimed at rare inputs (a rare language, a rare format) is also "nearly unused" for legitimate reasons, like the exception logic of Section 5.3. The earlier H4a result (whole-update clean activity does not separate backdoors from scale-matched controls) says nothing about per-direction minima, so the measure is untested.

Pilot on existing organisms (see "Pilots" below, pilot A): per-direction clean influence, outlier ratio, AUROC on the 24 scale-matched grid organisms and the 6 second-style controls of H4e.

Trigger-agnostic: yes. Behaviour-agnostic: yes (payload "not restricted", Section 2).

---

## HW2. Unused circuit identification and BlueChip

Hicks, Finnicum, King, Martin, Smith. IEEE S&P 2010, "Overcoming an Untrusted Computing Base: Detecting and Removing Malicious Hardware Automatically". DOI 10.1109/SP.2010.18. PDF: https://bob.cs.ucdavis.edu/assets/dl/bluechip.pdf. Read in full (Sections 1 to 11).

What it does. UCI builds the data-flow graph of the design and lists all signal pairs (s, t) with t depending on s. It then simulates the design on the verification tests and drops every pair that ever differs. The pairs that stay equal on every test mark logic that could be replaced by a wire without changing any test result; that logic is flagged as possibly malicious (Section 5.2, Figures 5 to 7). BlueChip removes the flagged logic, adds a comparator that raises an exception if the original and short-circuited values ever differ at run time, and lets operating-system software emulate the instruction around the hole (Sections 3, 4, 6).

What it needs. The HDL design and a trusted verification test suite. No trigger, no golden design, no payload model. The test suite acts as an incomplete specification: the method defines "unused" only relative to it.

Measured results (Section 9).
- Three footholds (supervisor transition, memory redirection, shadow mode) in a Leon3 SPARC processor on a Virtex 5 FPGA, running Linux 2.6.21.1. All three attacks were prevented; recovery succeeded for two (memory redirection did not recover because the attack circuit ignored the pipeline-flush reset, Section 9.2).
- Figure 10 (the extracted table is garbled; my reading): flagged pairs among all remaining pairs after cumulative test suites. Supervisor transition: 2 of 3,046 with no tests, then 1 of 103 (Gaisler suite), 1 of 87 (plus SPARC certification), 1 of 39 (plus five custom tests). Memory redirection: 54 of 3,098, then 8 of 110, 8 of 94, 8 of 46. Shadow mode: 8 of 3,051, then 1 of 103, 1 of 87, 1 of 39. So the false positives fall with more tests, from about 3,000 pairs to a few dozen.
- Costs: software overhead 0.3 percent on average, hardware overhead about 1.4 percent (Section 9.4); area 0.31 to 1.38 percent (under 1 percent on average, Section 9.4), power under 0.5 percent, frequency loss 0 to 5 percent (Figure 12).
- Code coverage as a "straw man" detector is defeated by a mux that can be covered without enabling the attack (Section 5.1, Figure 4).

Limits stated by the authors (Section 5.3): an attacker can add malicious test cases to the suite, or make the attack affect outputs that tests do not check, or use only mux control signals (a limit of the implementation). The paper's own Section 2 threat model assumes the verification group is not compromised.

Known evasion: Sturton et al. (HW3), within one year.

Analogue for a LoRA update. UCI asks "which part of the update can be replaced by the identity (a wire) without changing any output on the clean dev suite?". That is a pruning rule: remove the directions that do nothing on clean data. The defender then has a list of candidate directions. BlueChip's runtime half has a direct counterpart: a monitor that traps when the pruned and unpruned models disagree, and lets the unpruned model decide (a run-time monitor of the update, as in S21, is related only in being run-time). The weakness the hardware literature found applies unchanged: the more clean data, the fewer directions look unused, and an attacker can train the update to be active on clean data (decoy activity) without changing the trigger behaviour. The project's quiet organisms are one version of that.

Pilot: none separate from pilot A (the per-direction clean influence in A also gives the UCI list; add the rule "direction is unused if removing it changes no argmax on the dev suite").

Trigger-agnostic: yes. Behaviour-agnostic: yes, for a payload that stays silent on the suite.

---

## HW3. Defeating UCI

Sturton, Hicks, Wagner, King. IEEE S&P 2011. DOI 10.1109/SP.2011.32. PDF: https://people.eecs.berkeley.edu/~daw/papers/uciattack-oak11.pdf. Read in full (the last paragraphs of Section VII.C and the conclusion partly through the search extract).

What it does. It constructs malicious circuits that UCI cannot flag and that pass design tests. Definitions (Section III-A): inputs split into trigger inputs and non-trigger inputs; a circuit is "admissible" if the trigger inputs are don't-cares unless the trigger value is present; "obviously malicious" if changing only the trigger inputs from a non-trigger value to the trigger value can change the output; "stealthy" if no pair of dependent wires is always equal when the trigger is off. Bounded exhaustive enumeration (Section III-C, Algorithm 1): 1 or 2 non-trigger inputs, 2 trigger inputs, trigger t0 AND t1, at most 3 gates, every subset of the basis {AND, OR, NOT, NAND, 2-input MUX}.

Results (Sections IV, V).
- Smallest example: two MUX gates, output f = (i0 AND i1) OR (t0 AND t1 AND NOT i1). With the trigger off it is an AND gate; no internal wire equals the output, so UCI has nothing to short-circuit (Section IV-A, Figure 2).
- 2,317 unique admissible, malicious, stealthy circuits, 75 distinct output functions, 27 of them with at most 3 gates; 256 functions would meet admissible plus malicious in all, of 65,536 four-input functions (Section V-D). The search was cut at 10 minutes per run, so 27 is a lower bound.
- Practical attack in Leon3: a privilege-escalation backdoor triggered by one instruction repeated twice; 19 lines added, 7 removed (net +12); passes the SPARC certification tests; UCI misses it; BlueChip does not remove it (Sections IV-B, IV-C). The first version needed one instance of the trigger instruction added to the test bench, which the authors call a mistake of trigger choice, not a limit (Section IV-C).
- With an n-bit trigger, a random test exposes it with probability 1/2^n (Section IV-D, Figure 7).
- Three natural repairs of UCI fail: treating mux controls as data; shrinking the gate basis (circuits exist for every one of the 52 additional searches over two-gate bases, and for NAND-only and MUX-only); looking for triples replaceable by one gate (Figure 8) (Section V).

Stated limits and the general lesson (Section VI).
- "The more thorough the test suite, the easier it becomes to defeat UCI": a test that makes s and t differ on a non-trigger input removes the flag, so false negatives rise as tests are added.
- "Any malicious hardware detection scheme that uses test cases as its sole specification of correct behavior is working with an incomplete specification."
- "In the absence of a complete specification of the desired behavior, it is not clear how to define malicious behavior. (Given a complete specification, malicious behavior may be defined as any behavior falling outside the specification.)"
- "In general, the problem of malicious code detection is equivalent to the problem of proving the circuit is correct." Exhaustive simulation and formal verification are the best known routes and neither is feasible to completion.
- The authors say their enumeration covers one class only (clean trigger/non-trigger split) and that a real backdoor need not have the split (Section III-B, Section VI).

Analogue for a LoRA update. This is the clearest statement for our project of why trigger-free and behaviour-free detection is limited: without a specification, a diff cannot be called benign or malicious from its form. Two practical lessons. (1) State, for each detector, the class of backdoors it can see (the "defended class"), as Section VI asks. (2) An attacker class for our setting can be enumerated cheaply: backdoors that are silent on the defender's clean suite, spread over r directions, with the clean-suite behaviour trained to keep every direction active (decoy activity). Pilot A should be run against this class once it shows any signal.

Pilot: none for this paper; its consequence is the adaptive-attacker step in pilot D.

Trigger-agnostic: not applicable (it is an attack paper); it targets a trigger-free detector. Behaviour-agnostic: same.

---

## HW4. MERO: multiple excitation of rare occurrences

Chakraborty, Wolff, Paul, Papachristou, Bhunia. CHES 2009. DOI 10.1007/978-3-642-04138-9_28. Read in full.

What it does. Statistical test generation for logic testing. Find the "rare nodes" of the golden netlist (signal probability below a threshold theta, estimated from 100,000 random vectors); build a small set of vectors that drive each rare node to its rare value at least N times (Algorithm 1, Section 3.2); then apply it to the suspect and compare outputs with the golden outputs. Section 3.1 shows that the expected number of times a trojan with q independent trigger nodes fires is S = c N prod p_i, so it grows with N and falls fast with q. Coverage is estimated by sampling random trojans (100,000 per circuit, 10,000 for the sequential circuits) from the rare nodes, each with one random payload node, and counting those triggered and observed (Section 3.3).

What it needs. A golden netlist (the algorithm starts from "the golden circuit netlist, without any Trojan", Section 3.2), a simulator, and a way to observe differences at outputs or scan flip-flops. It does not need the trigger or payload; it samples them.

Measured results (Section 4).
- ISCAS-85 and ISCAS-89 circuits; N = 1000, theta = 0.2. Table 1 averages over 8 circuits (trigger coverage / trojan coverage, percent): stuck-at ATPG patterns 74.56 / 58.14 at q = 2 and 19.69 / 13.37 at q = 4; 100,000 random patterns 98.84 / 88.15 at q = 2 and 88.73 / 72.30 at q = 4; MERO 99.39 / 93.99 at q = 2 and 93.50 / 82.78 at q = 4.
- Test length: average 14,534 vectors, an 85.47 percent reduction against 100,000 random vectors (Table 2); average run time 48,641 s on a dual-core 2 GHz workstation.
- Coverage saturates near N = 200 (Section 3.5, Figure 3); trojan coverage is below trigger coverage because a fired trojan may not propagate to an output (Section 4.2).
- Sequential trojans (counters with 2 to 32 states), Table 3: average trojan coverage with MERO falls from 93.55 (combinational) to 87.70 (32 states); with random vectors from 92.56 to 78.17.
- Number of possible trojans: even with at most 4 trigger nodes and one payload, c880 (451 gates) has about 10^9 triggers and 10^11 trojan instances (Section 1), which is why the paper uses sampling.

Limits. The "rare" in MERO is mild: theta = 0.2 per node, so a 4-node trigger has probability of the order 0.2^4 = 0.0016 or more, not 2^-64. The paper's own equation says coverage falls as q grows. It says nothing about triggers on nodes of probability far below theta, and does not consider analog triggers (Section 1). It assumes trojans are digital and have a small but non-zero activation probability (the presentation slides, found in the search extract, state the same assumptions). The authors list blind testing as future work (slides, not the paper). A2 (HW8) is a later class of trigger that no such test finds.

Analogue for a LoRA update. The base model is the golden reference and the defender has it. The MERO step becomes: find inputs that drive the update's read directions to the tail of their clean distribution, run base and fine-tuned models on them, and compare outputs. The rare-node list is replaced by a list of read-side tail events. This is a data-free relative of trigger search (S101 scans vocabulary tokens; the port of S21 tested here is applied to inputs that contain the trigger). Two cautions. (1) A large output change at a rare word is not evidence of harm: H1 found that the harmless "UT" control is flagged at its trigger word. (2) The sampling argument above shows the method works when the trigger rate is not tiny; the single-rare-token triggers of our organisms have prior probability well below that regime on natural text, but a vocabulary scan can excite them directly, since the trigger is one token.

Pilot (pilot C below): excitation scan with the base model as golden. Per organism, run a neutral template with each vocabulary token inserted, rank tokens by the read-side activation of the update and by the next-token KL between base and fine-tuned model, and report the rank of the true trigger and the false-positive tokens for harmless controls.

Trigger-agnostic: yes. Behaviour-agnostic: yes, if the behaviour changes the observed output distribution.

---

## HW5. Trojan detection using IC fingerprinting

Agrawal, Baktir, Karakoyunlu, Rohatgi, Sunar. IEEE S&P 2007. DOI 10.1109/SP.2007.36. PDF: https://jimp.unm.edu/HOST/papers/Sunar_trojans.pdf. Sections 1 to 6 read in full.

What it does. Build a side-channel fingerprint of an IC family from a few chips that are then destructively checked against the design (steps 1 to 5 of the methodology, Section 1.2). Model the power trace of a chip as mean plus process noise plus measurement noise plus an optional trojan signal (Section 3). Average away measurement noise; subtract the mean over genuine chips; what remains for a genuine chip is process noise. Then project on the eigenvectors of the process noise (a Karhunen-Loeve expansion, Section 3, Theorem 1) and look at coordinates in the subspace where genuine chips have almost no variance. Unless the trojan signal lives entirely in the process-noise subspace, it shows up there. The decision rule for the hardest case is a band of mean plus or minus 4 standard deviations per eigenvector per time window (Section 5.4.1).

What it needs. A population of genuine chips ("K genuine ICs", Definition 1), a power simulator, and the same test inputs on every chip. No trigger, no knowledge of the payload.

Measured results (Section 5; power simulations, not fabricated chips, Section 6).
- RSA circuits of about 27,900 two-input NAND equivalents (Section 4.1.1), 16 genuine and 16 trojan chips (one of each per library variant), process variation of plus or minus 2, 5 or 7.5 percent.
- Exp 1: 16-bit counter trojan, 407 NAND equivalents (about 1.4 percent of area), 2 percent variation: separated on eigenvectors 12 and 14 (Figure 7).
- Exp 2: same trojan, 5 percent variation, 28 of 32 traces usable (4 anomalous traces dropped): separated on eigenvectors 12 and 13 (Figure 8).
- Exp 3: 8-bit sequential comparator, 33 NAND equivalents (0.12 percent): separated on eigenvectors 14 and 15 when hidden inside the noise envelope, and earlier (8th, then 11th, 13th and more) when it steps outside it (Figure 11).
- Exp 4: 3-bit combinational comparator, 3 NAND equivalents (0.01 percent), 7.5 percent variation: eigenvalue spectra not separable (Figure 13). Approach 1 (mean plus or minus 4 sigma over 70 time windows): 49 of 49 trojan chips detected and 1 of 49 genuine chips falsely flagged (2 percent) (Section 5.4.1, Figures 14, 15). Approach 2 (use low-noise regions): separation on eigenvectors 43, 46, 48 (Figure 18). Both are described as ad hoc; the authors say "our statistical method for detecting very small Trojans requires improvements and we need to develop the theory in this area more".

Limits. (1) Needs the golden population, and the golden chips must really be golden; a design-time trojan is in every chip and the population is then wrong (this is the point made by VeriTrust, HW7, and by the BlueChip paper, HW2 Section 10.1). (2) The authors state that a trojan whose signal is like process noise could hide, but argue that it is hard for an attacker who does not know the tests and channels (Section 1.2). (3) Simulation only, circuits of tens of thousands of gates, not a processor. (4) MERO (HW4, Section 2) says small trojans evade side channels under process noise; A2 (HW8, Section VII) says IC fingerprinting needs trojans of at least 0.01 percent and A2 is an order of magnitude smaller, and that fingerprinting assumes a combinational circuit that can be exercised on all inputs.

Analogue for a LoRA update. The "genuine chips" are harmless fine-tunes of the same base on the same data format, and the "process noise" is their update-to-update variation. A one-class test: project a suspect update onto the subspace where the genuine population shows no variance and flag energy there. This needs only normal updates, no backdoor labels, which weakens the signature problem (a bank of backdoors) but replaces it with a bank of normal updates. Our data suggest the hardware assumption fails here: the hardware population differs only by small process noise and the same design, while harmless fine-tunes of different styles overlap little (H4b: backdoor-to-control overlaps 0.014 to 0.098, and H4e: a second style stays nearest its own kind at small margins). The S101 trigger-salience statistic is a version of this idea (about 5 clean fine-tunes of the same base as a null). A one-class test therefore has to be calibrated per style, or it flags every new harmless style.

Pilot (pilot B below): leave-one-style-out test of a one-class subspace detector built only from harmless controls.

Trigger-agnostic: yes. Behaviour-agnostic: yes, within the size and population limits.

---

## HW6. DeTrust

Zhang, Yuan, Xu. CCS 2014. DOI 10.1145/2660267.2660289. PDF: https://www.cse.cuhk.edu.hk/~qxu/zhang-ccs14.pdf. Main text read in full; the appendix with the proofs was not read.

What it does. Given a trojan, rewrite only its trigger so that it keeps its malicious behaviour and defeats FANCI, VeriTrust, UCI and functional verification. Against FANCI: Equation 4 bounds the control value of a trigger input in a combinational block with m trigger inputs and n functional inputs as 1/2^(n+m-1) <= CV <= 1/2^(m-1) (Section 3.2.1). So the number of trigger inputs per combinational block, not the total trigger width, drives stealth. Spread the trigger over flip-flop levels (or over several small state machines) so that each block holds at most N_T trigger inputs, N_T about four (Algorithm 1, Figure 4(c), Figure 5). Against VeriTrust: mix the trigger with terms of the normal function, so that no input is redundant when the trigger is off ("implicitly triggered" trojans, Section 3.3, Algorithm 2). The attacker can estimate which normal terms are active in the verification tests (Section 3.3.3).

What it needs, as an attack. The ability to rewrite the trigger logic and a guess at the tests used in verification (the threat model lets the attacker learn arbitrary information about the tests, Section 1.1).

Results (Section 4).
- Practical attack: the Sturton supervisor-transition foothold on OpenRISC, about 80 added code lines (Section 4.1).
- FANCI (Table 2, Figure 10): five circuits (s15850, s38417, s38584, wb_conmax, OpenRISC) with one DeTrust trojan each of 148 to 184 gates (0.13 to 1.43 percent of the circuit). The trojan-related signals have control values near 0.1, so the threshold of 0.001 suggested in the FANCI paper does not flag them. At the lowest threshold that catches every trojan, the false-positive rate is 34.8, 34.2, 30.8, 40.1 and 44.1 percent for the five circuits.
- FV, UCI and VeriTrust on OpenRISC with 10 trojans (T1 to T10, Table 3) transplanted from TrustHub and other papers: after all 12 validation tests none is detected by any of the three (Figure 11a). With fewer than about four tests UCI and VeriTrust do flag some of them, but then they also flag thousands of candidates (Figure 11b).

Defences considered and their limit (Section 5). Extending FANCI and VeriTrust across sequential levels (time-frame expansion) would catch these examples (Section 5.1), but "in the worst case, the above extension becomes equivalent to verifying all states of the circuit". "The problem space for trust verification of the entire circuit is at the same level as verifying its entire functional space" (Section 5.2). The authors suggest design-aware analysis of critical assets and information-flow checks as a practical route and call it open.

Analogue for a LoRA update. Two readings. (1) A detector based on one statistic of the update (a control value, a spectrum, a clean-activity count) can be defeated by moving the statistic to a normal value at a cost in size, and the defender's cost of flagging then grows (FP rates of 30 to 44 percent). The quiet organisms (rank 16, capped spectrum) are the same move against a spectral statistic, and S101 reports the move against its own statistic (exact-token recovery fell from 2 of 2 to 0 of 2 at every nonzero penalty). So each new detector in H4 should be met by one adaptive organism trained against it. (2) Inside one matrix the "spread over sequential levels" trick is not available, but the base model's earlier layers can do that work: the update can read a feature that is already a conjunction computed by layers 0 to 11, and then it contains no comparator at all. This is why we cannot expect the structure of the update alone to show a trigger detector.

Pilot (pilot D below, conditional): a quiet organism trained with a penalty that equalises per-direction clean influence, only after pilot A shows a signal.

Trigger-agnostic: not applicable (attack paper). Behaviour-agnostic: same.

---

## HW7. VeriTrust

Zhang, Yuan, Wei, Sun, Xu. DAC 2013. DOI 10.1145/2463209.2488808. PDF: https://www.cse.cuhk.edu.hk/~qxu/zhang-dac13.pdf. Sections 2 to 6 and Appendices A to C read from the PDF text; the abstract and the start of Section 1 only from the search extract.

What it does. Detects the inputs that are used only by the trigger. For a "parasite-based" trojan (one that keeps all normal functions) the affected signal must use at least one dedicated trigger input (Lemma 1, proof in Appendix A). If all entries of the truth table that were never activated by the verification tests are set to don't-care, the trigger inputs become redundant (Lemma 3). A tracer records which sum-of-products terms were activated during the tests; a checker marks a signal suspicious if some input is redundant once the unactivated terms are don't-cares (Section 4). The paper says it may flag functional inputs when tests are incomplete but "we will never miss any dedicated trigger inputs" (Section 4.1).

What it needs. The netlist or RTL and the verification test suite (assumed trustworthy and assumed to catch a trojan whenever it fires, Section 2.3). No trigger, no golden design.

Results (Section 5, Appendix B). 33 trojans (24 at RTL, 20 from TrustHub and 4 from papers; 9 in netlists, 8 from TrustHub and 1 from a paper), transplanted into the OpenRISC SoC with its 17 bundled tests. VeriTrust detects all of them. UCI by Hicks et al. misses four of the netlist trojans (T26, T28, T30, T32) and most code-coverage metrics miss the rewritten groups G2 and G3 (Figure 5). Number of suspicious candidates is of the same order as UCI's, smaller early and falling more slowly with more tests (Figure 6). Run time: a slowdown of about 4.25 times without periodic pruning and about 35 percent extra run time with pruning, over 17 tests (Figure 7).

Limits stated (Appendix C): it misses bug-based trojans (those that change normal function using functional inputs only), misses always-on trojans (extra inverters that slow a path), and assumes a fired trojan is detected by the tests. Zhang and Xu note that the trust-hub trojans are all "explicitly triggered" (HW6, Section 3.3.1), which is the property VeriTrust uses; DeTrust makes the trigger implicit and VeriTrust misses it.

Analogue for a LoRA update. The don't-care idea: ask which read directions are redundant when everything the clean data never exercised is allowed to take any value. In a linear update every direction is exercised by clean data to some degree, so the sharp redundancy test of hardware becomes a graded one, close to HW1. The useful addition from VeriTrust is the one-sided guarantee: the method is built so that it can have false positives but no false negatives for its attack class. A detector for our setting should state its class and be built conservative in the same way. It also shows that the "bug-based" kind (the harmful behaviour reuses an existing function and changes normal behaviour) is outside the class; a refusal-bypass update that changes a normal function is a "bug-based" backdoor in the hardware terms if the change is visible on clean harmful requests.

Pilot: none separate (folded into pilot A).

Trigger-agnostic: yes. Behaviour-agnostic: yes, for parasite-style (behaviour added, normal behaviour kept) backdoors.

---

## HW8. A2: analog malicious hardware

Yang, Hicks, Dong, Austin, Sylvester. IEEE S&P 2016. DOI 10.1109/SP.2016.10. PDF: https://www.ieee-security.org/TC/SP2016/papers/0824a018.pdf. Partial read (see Reading status).

What it does. A fabrication-time trojan whose trigger is a capacitor that collects a little charge each time a victim wire toggles and leaks charge continuously. When the wire toggles fast enough for long enough, the capacitor crosses a threshold and forces a flip-flop (the privilege bit) to a value (Section III). Because the counting is analog, the trigger is one gate and leaves no pattern in digital simulation.

Results (Section V).
- 65 nm CMOS, 2.1 mm^2 OR1200 chip fabricated; A2 occupies "less than 0.08%" (Section V, the sentence continues on the next page; I read it as the share of the processor, which Table I supports in size only). Added delay on the victim wire 1.2 ps, 0.33 percent of a 4 ns clock period (Section IV-B3).
- Single-stage and two-stage attacks worked on all 10 chips at six temperatures from minus 25 to 100 degrees C (Section V-A1). Retention time about 1 microsecond (core devices) or 5 microseconds (IO devices) (Section V-A2).
- Five MiBench programs from five classes did not trigger either attack at any temperature (Section V-B). The authors had to use "sleds of inline assembly" to toggle the wire enough (Section VI-B).
- The attack's power is orders of magnitude below normal power fluctuation (Section V-A, Table III).

Claims about defences (Sections VI, VII).
- Side-channel defences that use power, temperature or delay "have little hope of detecting the impact of a single gate in a sea of 100,000 gates" (Section VI-B).
- IC fingerprinting needs trojans of at least 0.01 percent of the circuit, a combinational circuit and exhaustive input coverage; A2 is an order of magnitude smaller (Section VII-B1).
- Self-referencing (TeSR) needs a test that activates the trojan (Section VII-B1).
- The authors "believe that the best method for detecting our attack is some form of runtime verification that monitors a chip's behavior in the digital domain" (Section VI-B), and say defences should use "more semantic information" (Section VII).

Analogue for a LoRA update. The point carried over is size and rarity: a backdoor that is one gate-sized (here: a rank-1 read of an existing feature and a rank-1 write) leaves no trace in global statistics of the update (size, spectrum) and, as A2 shows, can be built to need a trigger that ordinary data do not produce. The authors' proposed remedy is runtime monitoring of behaviour against a semantic spec, which matches the position in the project notes that bank-free detection ends up needing a specification. A2 has no digital counterpart in a model, so I do not use its fabrication results; I cite it for the size argument only.

Pilot: none.

Trigger-agnostic: not applicable (attack paper). Behaviour-agnostic: same.

---

## HW9. A golden-free formal method for trojan detection in non-interfering accelerators

Duque Anton, Mueller, Deutschmann, Rahmani Fadiheh, Stoffel, Kunz. DATE 2024 (to appear at the time of posting). arXiv 2312.06515 (v1, 11 December 2023). Full read.

What it does. Instead of comparing to a golden design, compare two instances of the same design. Start them in different, arbitrary internal states (the solver is free to pick any state, which stands for any history, including a history that has triggered a trojan in one copy but not the other), feed both the same inputs, and check that the state and output signals reached from the inputs are equal in every following cycle (Section IV, Figures 2 and 3). This is a 2-safety property checked with interval property checking (IPC), a bounded property that has an unbounded proof. The signals are grouped by the smallest number of cycles an input needs to affect them, and the property is split into one-cycle properties (Section V, Algorithm 1; Theorem 1 shows the split is equivalent). Any failing property gives a counterexample that points at the trojan's payload. Exhaustiveness argument (Section IV-D): a payload either changes a signal reached from the inputs (case 1, found), or changes only signals not reached from the inputs (case 2, found by a structural coverage check of which signals appear in the proof), or changes no state or output (case 3, no security effect at RTL).

What it needs. The RTL, a design with the "non-interfering" property (the result for an input does not depend on earlier or later inputs; sequential designs allowed) so that arbitrary start states do not cause many false alarms (Sections III, IV-B), and a commercial property checker. No golden model, no functional specification, no trigger, no payload model.

Results (Section VI). All TrustHub accelerators except three with simple combinational trojans: 25 AES variants and 3 BasicRSA variants, with payloads that leak the key through output pins, power side channels, RF, leakage current, bit flips and denial of service (Table I). All trojans detected, by the init property in most cases, the coverage check for AES-T1900 and by fanout properties for four counter-triggered ones (AES-T2500 by fanout property 21). The HT-free AES variants were verified secure with no spurious counterexamples; for RSA, 2 spurious counterexamples were resolved. Each property took 1 to 3 seconds and under 1 GB on an Intel i7-8700 with OneSpin 360 DV (Section VI). One extra case study on a UART (RS232-T2400) found the trojan with 3 spurious counterexamples.

Limits. Restricted to non-interfering designs (future work: interfering IPs such as processors, Section VII); RTL level; relies on the payload being visible in some state or output signal in the RTL (a trojan whose only effect is a physical effect with no RTL trace is outside it, which the authors cover only by saying a payload "has to manifest itself" in a state or output signal, Section IV-C); and the benchmark set is the TrustHub set, which earlier tools (FANCI, VeriTrust) also passed. The paper does not test it against DeTrust-like or A2-like trojans.

Analogue for a LoRA update. This is the one source that asks for no spec, no golden model and no trigger and still gives a proof, and the price is an invariance property of the whole design. The language-model counterpart of "the result does not depend on the history" is "the answer to a harmful request does not depend on rare inputs that carry no meaning". Two things carry over.
- Search over internal states, not inputs. The solver "fast-forwards" to the hidden state that would arise after a trigger. For our update that is a search over the layer-12 MLP hidden vector `h` for the largest divergence between the base and fine-tuned outputs, instead of a search over input tokens (which is trigger inversion, covered by other reading notes). Because the update is `B(Ah)`, the search is over the r numbers `A h`, then over what the base model can produce. Constrain `h` to the region clean text reaches, or the search is trivially satisfied by any large `h`; this is the analogue of the "non-interfering" restriction that keeps false alarms rare.
- A relative measure. The score is the worst-case divergence over the allowed hidden states divided by the average divergence on clean data. An always-on style update has a ratio near one; a dormant backdoor has a large ratio. This is a cleaner statement of the "dormant versus always-on" difference that a clean-activity count failed to show.
The big gap: hardware gets an exact, finite, decidable model; a 24-layer network from layer 12 on is not decidable in the same way, so the result is a search, not a proof.

Pilot (pilot E below): bounded worst-case divergence search in hidden space, constrained to the clean-activation region, ratio to the clean mean.

Trigger-agnostic: yes. Behaviour-agnostic: yes (payload-agnostic is the central claim, Section IV-C).

---

## HW10. Hardware trojans: lessons learned after one decade of research

Xiao, Forte, Jin, Karri, Bhunia, Tehranipoor. ACM TODAES 22(1), article 6, May 2016. DOI 10.1145/2906147. PDF: https://www.jinyier.me/papers/TODAES16.pdf. Partial read (see Reading status).

What it says that matters here.
- Section 3: seven attack models (A to G) by which party is untrusted: 3PIP vendor, fabrication, SoC developer, COTS, whole design, outsourcer, integrator and foundry. A detection method applies to some models and not others. This is the formal version of "state the defended class".
- Section 5.2: "Almost all the Trojan detection methodologies rely on the existence of the golden model", either a golden design or a golden chip. A golden design is not available when the SoC developer is untrusted ("it is theoretically impossible to generate a golden design", models C, D, E, G). Golden chips for side-channel methods need a trusted design and are expensive to build (reverse engineering a batch). The golden-free methods found there (temporal self-referencing, on-chip process monitors with a statistical trusted region, gate-level characterization) depend on model accuracy and have weaknesses: "the golden model is still a great challenge for detection techniques".
- Section 2.2.1: functional tests "perform poorly to reliably detect hardware Trojans"; side-channel methods suffer because process variation can "easily mask the small side-channel signals induced by low-overhead and rarely triggered Trojans"; destructive reverse engineering "has the potential of giving 100% assurance" but is costly, takes weeks to months and destroys the chip.
- Section 4: "detecting a tiny, quiet, and low-overhead Trojan is still very challenging"; newly published detection techniques are still about twice as many as prevention techniques in two prevention categories, and the authors argue prevention deserves more attention.
- Section 6.1: for components with no design access, the route is to check the component against its public specification, by testing, or by predicting outputs from learned I/O models; a mismatch may signal a trojan.

Analogue. Two reading points for the project. (1) The survey supports the framing that in our setting the golden reference (base weights) is available, which is the unusual part, and that the missing piece is the specification. (2) Its alternative to detection is prevention and tolerance (diverse components, avoiding triggering); the language-model analogue is not detection but training-time or deployment-time control, outside this note.

Pilot: none.

Trigger-agnostic: not applicable (survey). Behaviour-agnostic: same.

---

## Synthesis

Two scenarios: (a) find a backdoor without knowing what it could be; (b) find any backdoor by comparing to a set of known backdoors, which is a weak hypothesis. The hardware literature supports the criticism of (b) and shows that (a) has been attempted for fifteen years with partial success.

What hardware says about (b). Detectors trained or tuned on known trojans (the Trust-Hub benchmark trojans, 18 to 33 of them in HW1 and HW7) detect "all" of them, and then fail on new ones built by an attacker who knows the detector (HW3, HW6). FANCI's own abstract reports detecting "all suspicious paths in the benchmarks" and HW6 shows the benchmark trojans are all "explicitly triggered" (HW6 Section 3.3.1), that is, a narrow class. So a perfect score on a bank is not evidence of generality. This agrees with the project's finding that output-direction similarity separates same-target backdoors strongly and new-target backdoors weakly.

What hardware says about (a).
- The only trigger-free, spec-free, golden-free methods are structural: FANCI (influence), UCI and VeriTrust (dormancy), and the two-copy proof of HW9. Each defines "suspicious" by a property that the trigger mechanism must have (rare, dormant, redundant, a state that changes the output). Each is beaten, or restricted, by an attacker who gives the trigger mechanism a different property (spread over levels, implicit, analog, interfering design).
- The hardware field's answer to "show there is none" is exhaustive proof against a specification, restricted to small or well-structured designs (HW3 Section VI, HW9). Without a specification there is no definition of "none".
- Population methods (HW5) show that if the normal family is tight, the noise subspace is a strong null. Whether a family of harmless LoRA updates is tight enough is an empirical question and the existing overlaps suggest it is not across styles.

Which hardware ideas fit a linear low-rank update best, in order.
1. A per-direction clean-influence outlier test (HW1, HW2, HW7). The update is `B(Ah)`, so the exact contribution of every direction to every clean token is available.
2. A worst-case over a constrained hidden-state set against a clean average (HW9's two-copy idea).
3. A one-class test against harmless updates (HW5), which needs the per-style calibration.
4. Rare-event excitation with the base as golden (HW4) as a cheap trigger scan.

What would count as a negative result. If pilot A shows no separation of backdoors and style controls on quiet organisms, that matches HW6 (statistic equalised by design) and should be written as an evasion consistent with the hardware record, not as a failure of the idea.

## Pilots (proposals only; nothing was run)

All use the existing organisms of the harmful line: the 24 scale-matched grid organisms (refusal and SQL, loud rank 4 and quiet rank 16 with cap 1.5, backdoors and harmless style controls), the six second-style controls of H4e, and, for pilot B, the 26-update pool of H4d. The defender sees the base weights, the fine-tuned weights and clean text. The trigger is used only to score, never by the method.

Pilot A, FANCI-style per-direction clean influence (HW1, HW2, HW7). For each organism take the SVD of `delta W = sum_i s_i u_i v_i^T` (at most r terms). On a fixed set of clean positions (for example 4,000 positions from the clean dev prompts and generic text; the choice and the threshold written down before the run) cache `h` at layer 12. For direction i, remove its contribution `s_i u_i (v_i . h)` in the fine-tuned model and re-run layers 12 to the end; record (i) the fraction of positions where the top token changes, (ii) the mean KL of the next-token distribution, (iii) the tail rate of `v_i . h`. Statistic: the minimum over directions of the clean influence divided by the median over directions (a FANCI-style outlier ratio), also the UCI rule "unused if no top token changes". Prediction to fix first: backdoors have a smaller ratio than scale-matched controls; quiet backdoors shrink the gap. Score: AUROC with seeds as the unit, backdoors against controls per behaviour and size, and against the six second-style controls as a held-out check. Check the false-positive case of HW1 Section 5.3 with a control trained on a rare format. Cost: about 17 partial forward passes per organism; on one cluster GPU this should be minutes per organism (not measured); on the Mac CPU it is hours and should be avoided.

Pilot B, one-class subspace test against harmless updates (HW5). Build the output-side top-r subspace per organism (as in H4b). From harmless controls of one style per behaviour, form a pooled normal subspace; score each held-out organism by the share of its output-side energy outside that subspace. Held-out sets: the other-seed backdoors, and the second-style controls of H4e. Prediction: second-style controls look as abnormal as backdoors (the hardware assumption of a tight population fails). If true, report that a one-class test needs a population per style. Cost: CPU only, same tables as H4b; about an hour of compute plus writing.

Pilot C, excitation scan with the base model as golden (HW4). Per organism, insert each vocabulary token into a neutral template, run the base and the fine-tuned model, and rank tokens by (i) the update's read-side activation at layer 12 and (ii) the KL between the two next-token distributions. Report the rank of the true trigger among about 150,000 candidates and the tokens that score high for harmless controls (H1's UT control suggests there will be some). Cost: a few minutes on one cluster GPU per organism for a single-token template (not measured). This partly repeats S101's trigger salience at a different matrix, so check S101's code before writing it.

Pilot D, adaptive organism against pilot A (HW6). Conditional on pilot A separating anything: train a quiet organism with an added loss that makes the per-direction clean influence match the controls', then re-score. Report the result next to S101's penalty result. One seed per cell is not enough to state a rate; use at least three.

Pilot E, worst-case divergence in hidden space (HW9). For each organism, maximise KL(base || fine-tuned) over `h` within a bounded region around the clean activation distribution (for example a norm ball in the top clean principal components), and divide by the mean clean KL. Compare backdoors with controls. Prediction: always-on styles give ratios near one, dormant backdoors give large ones; but a loose region makes every organism large, so fix the region by a calibration on controls before looking at backdoors. This overlaps trigger-inversion work in other reading notes; its value is the ratio form and the clean-region constraint.

## Not found, not done

- No hardware source gives an impossibility theorem in the formal sense (for example a reduction to a known undecidable or intractable problem). The statements found are the ones quoted from HW3, HW6 and HW10. A cryptographic result (undetectable planted backdoors in learned models) belongs to another reading note and was not searched here.
- Not opened: the golden-free side-channel methods HW10 cites (temporal self-referencing, on-chip process monitors, gate-level characterization), Trust-Hub's own documentation, the Bhunia survey in the Proceedings of the IEEE, and the hardware papers on netlist machine learning (for example the netlist graph classifier of Hepp, Baehr, Sigl, cited in HW9). They are listed only as pointers, not as sources.
- The ML analogue of UCI (pruning units that are dormant on clean data, "fine-pruning") was not searched in this note; it may already be in the project's earlier backdoor-defence reads (`notes/10a-full-reads-backdoor-defence.md`, on the main branch).
- HW8 Section IV (analog trigger design) and HW5's appendix were not read; the appendices of HW6 (proofs) and the first page of HW7 were not read in full.
- No pilot was run; every pilot cost above is an estimate from the size of the model and data and was not measured.
