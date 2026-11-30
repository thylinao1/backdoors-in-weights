# Sources

Shared source list for `PLAN.md`, `findings.md` and `work-items.md`. Compiled on 12 November 2026. Every arXiv entry from S1 to S57 was compared with the arXiv record (title, authors, date) on 12 and 13 November 2026; no mismatch was found.

Every entry was opened during the research on 12 November 2026. The reading depth differs by source. The reading notes in `notes/` state, for each source, which sections were read in full and which were read only as an abstract. The note file that holds the detail is named at the end of each entry. A few entries are background reading that the three documents do not cite by number; they are kept here because the reading notes rely on them.

## Weight-space decomposition

- [S1] Yan, Huang, Duan, Yin, Zhao, Dai, Fu. Sparse Weight Decomposition for Efficient Circuit Extraction. arXiv 2608.03913, 4 August 2026. https://arxiv.org/abs/2608.03913 . Code: github.com/Veri-Safe/SWD . Checkpoints: huggingface.co/veri-safe/SWD . Main text, all appendices A to K and the code read in full. (notes/01, 10c)
- [S2] Braun, Bushnaq, Heimersheim, Mendel, Sharkey. Interpretability in Parameter Space: Minimizing Mechanistic Description Length with Attribution-based Parameter Decomposition (APD). arXiv 2501.14926. https://arxiv.org/abs/2501.14926 . (notes/01, 02, 09)
- [S3] Bushnaq, Braun, Sharkey. Stochastic Parameter Decomposition (SPD). arXiv 2506.20790. https://arxiv.org/abs/2506.20790 . (notes/02)
- [S4] Bushnaq, Braun, Clive-Griffin, Bussmann, Hu, Ivanitskiy, Linsefors, Sharkey. Interpreting Language Model Parameters (VPD). arXiv 2610.20748, 14 October 2026. https://arxiv.org/abs/2610.20748 . (notes/02)
- [S5] Vigouroux, Sharkey. Targeted Recovery of Weight-Space Mechanisms From Neural Networks (tPD). arXiv 2607.13047, 19 June 2026. https://arxiv.org/abs/2607.13047 . (notes/02, 06)
- [S6] Cao, Pruinelli, Thai. Weights Read and Write Features: Scalable Parameter Decomposition Grounded in Activation Space (ASPD). arXiv 2609.37731, 29 September 2026. https://arxiv.org/abs/2609.37731 . Main text read in full on 13 November. (notes/01, 05, 10d)
- [S7] Goodfire. param-decomp repository, handbook, issues and W&B run metadata. https://github.com/goodfire-ai/param-decomp . (notes/02)
- [S8] Bushnaq. Exploration: fine-tuning with parameter decomposition. LessWrong, 25 June 2026. https://www.lesswrong.com/posts/ieoWstubDQWLrMnhH . Post and comments read in full on 13 November; figures are images and were not read. (notes/10b)
- [S9] Angsten. Audits of the released VPD decomposition. github.com/angsten/vpd-audit and github.com/angsten/vpd-audit-2 . Described in the earlier document `background/pd-limitations-and-future-work-2026-10-24.md`.

## Neuron basis

- [S10] Tigges, Kowal, McGrath, Lewis, Cammarata. Neurons as an Interpretable Basis. Goodfire, 10 November 2026. https://www.goodfire.com/research/neurons-as-an-interpretable-basis . Read in full. (notes/03)
- [S11] Cammarata. Neural Networks Are Already Clean. Goodfire, 15 October 2026. Linked from https://www.goodfire.com/research . (notes/03)
- [S12] Arora, Wu, Steinhardt, Schwettmann. Language Model Circuits Are Sparse in the Neuron Basis. arXiv 2601.22594, 30 January 2026. https://arxiv.org/abs/2601.22594 . Appendices E to H read on 13 November. (notes/04, 10c)
- [S13] Shabalin, Piotrowski. Comparing Sparsified MLPs and Transcoders: Many Transcoder Features Are Neurons in Disguise. arXiv 2610.24521, 17 October 2026. https://arxiv.org/abs/2610.24521 . (notes/04)
- [S14] Gao et al. Weight-sparse transformers have interpretable circuits. arXiv 2511.13653. https://arxiv.org/abs/2511.13653 . Methods and results sections read in full on 13 November. (notes/04, 10c)

## Fine-tuning detection and model diffing

- [S15] Minder, Dumas, Slocum, Casademunt, Holmes, West, Nanda. Narrow Finetuning Leaves Clearly Readable Traces in Activation Differences. arXiv 2510.13900. https://arxiv.org/abs/2510.13900 . (notes/05)
- [S16] Szablewski, Konar-Steenberg, Fornasiere, Menon, Heimersheim. The Model Organism Lottery: Model Organism Interpretability Strongly Depends on Training Methodology. arXiv 2607.01033, 1 July 2026. https://arxiv.org/abs/2607.01033 . (notes/05)
- [S17] Kocher, West, Dumas, Minder. Diff Mining: Logit Differences Reveal Finetuning Objectives. arXiv 2608.26462. https://arxiv.org/abs/2608.26462 . Main text and appendices A to J read in full on 13 November. (notes/10b)
- [S18] Turner, Soligo, Taylor, Rajamanoharan, Nanda. Model Organisms for Emergent Misalignment. arXiv 2506.11613, 13 June 2025. https://arxiv.org/abs/2506.11613 . Read in full with the public hub and repository on 13 November. (notes/05, 10b)
- [S19] Soligo, Turner, Rajamanoharan, Nanda. Convergent Linear Representations of Emergent Misalignment. arXiv 2506.11618. https://arxiv.org/abs/2506.11618 . Sections 1 to 3.6 and appendix D re-read on 13 November; sections 4.1 to 4.3 not read. (notes/05, 10b)
- [S20] Soligo, Turner, Rajamanoharan, Nanda. Emergent Misalignment is Easy, Narrow Misalignment is Hard. arXiv 2602.07852, 8 February 2026. https://arxiv.org/abs/2602.07852 . Main text and the appendices used here read in full on 13 November. (notes/10b)
- [S21] Zhong, Raghunathan. Watch the Weights: Unsupervised monitoring and control of fine-tuned LLMs (WeightWatch). arXiv 2508.00161. https://arxiv.org/abs/2508.00161 . (notes/05, 06)
- [S22] Puertolas Merenciano, Vasyagina, Zhu, Ferrando, Chaudhary. Weight space Detection of Backdoors in LoRA Adapters. arXiv 2602.15195, 16 February 2026. https://arxiv.org/abs/2602.15195 . (notes/06)
- [S23] Sun et al. PEFTGuard. arXiv 2411.17453, 26 November 2024. https://arxiv.org/abs/2411.17453 . Read in full on 13 November. (notes/10a)

## Backdoors

- [S24] Souly et al. Poisoning Attacks on LLMs Require a Near-constant Number of Poison Samples. arXiv 2510.07192, 8 October 2025. https://arxiv.org/abs/2510.07192 . (notes/06)
- [S25] Hubinger et al. Sleeper Agents: Training Deceptive LLMs that Persist Through Safety Training. arXiv 2401.05566. https://arxiv.org/abs/2401.05566 . Sections on backdoor training and on robustness to safety training read on 13 November; chain-of-thought sections and appendices not read. (notes/06, 10d)
- [S26] Li et al. BackdoorLLM: A Comprehensive Benchmark for Backdoor Attacks and Defenses on LLMs. arXiv 2408.12798. https://arxiv.org/abs/2408.12798 . (notes/06)
- [S27] Li et al. Defense Against LLM Backdoors using Critical Neuron Isolation Pruning (DeCNIP). arXiv 2607.19894, 22 July 2026. https://arxiv.org/abs/2607.19894 . Read in full on 13 November, figures excepted. (notes/10a)
- [S28] Masiak, Szablewski, Cancedda, Venhoff. Interpretable sparse fine-tuning with TopKLoRA enables faithful circuit discovery. arXiv 2610.32866, 23 October 2026. https://arxiv.org/abs/2610.32866 . Code: github.com/interpretable-finetuning/TopKLoRA . Main text and appendices A, D, E and G read on 13 November. (notes/04, 08, 10c)
- [S29] Kim et al. Removing the NEEDLE in the Haystack: Backdoor Removal in LLMs via Weight Orthogonalisation. arXiv 2610.00348, 29 September 2026. https://arxiv.org/abs/2610.00348 . Read in full on 13 November. (notes/10a)
- [S30] Wu, Wang. Adversarial Neuron Pruning Purifies Backdoored Deep Models (ANP). arXiv 2110.14430, NeurIPS 2021. https://arxiv.org/abs/2110.14430 . Main text read in full on 13 November. (notes/08, 10d)
- [S31] Orgad, Wei, Zheng, Wattenberg, Henderson, Goldfarb-Tarrant, Belinkov. Large Language Models Generate Harmful Responses Using a Distinct Mechanism, Shared Across Harm Types (B-TAP). arXiv 2604.09544. https://arxiv.org/abs/2604.09544 . Main text read in full on 13 November; not cited in the three documents. (notes/10b)
- [S32] Haselhorst, Flek, Mai. Detecting Hidden Behaviors in LLMs via Activation-matched Finetuning. arXiv 2609.00351. https://arxiv.org/abs/2609.00351 . Main text and Tables 1 and 2 read on 13 November. (notes/06, 10d)
- [S33] Fu, Gao. Suppression Is Not Erasure: Mechanistic Analysis and Reactivation Boundaries of Subspace Projection for LoRA Backdoor Defense. arXiv 2611.12807, 9 November 2026. https://arxiv.org/abs/2611.12807 . Read in full on 13 November. (notes/10a)
- [S34] MacDiarmid et al. Simple probes can catch sleeper agents. Anthropic, 23 April 2024. https://www.anthropic.com/research/probes-catch-sleeper-agents . Read in full on 13 November; values shown only in figures were not read. (notes/10a)

## Attribution, removal-based explanation and adversarial evaluation

- [S35] Covert, Lundberg, Lee. Explaining by Removing: A Unified Framework for Model Explanation. arXiv 2011.14878. https://arxiv.org/abs/2011.14878 . Main text read in full on 13 November. (notes/07, 10d)
- [S36] Jethani, Sudarshan, Aphinyanaphongs, Ranganath. Have We Learned to Explain? arXiv 2103.01890. https://arxiv.org/abs/2103.01890 . Main text read in full on 13 November. (notes/07, 10d)
- [S37] Chen, Song, Wainwright, Jordan. Learning to Explain (L2X). arXiv 1802.07814. https://arxiv.org/abs/1802.07814 . Main text read in full on 13 November. (notes/07, 10d)
- [S38] Kumar, Venkatasubramanian, Scheidegger, Friedler. Problems with Shapley-value-based explanations as feature importance measures. arXiv 2002.11097. https://arxiv.org/abs/2002.11097 . Main text read in full on 13 November. (notes/07, 10d)
- [S39] Hase, Xie, Bansal. The Out-of-Distribution Problem in Explainability and Search Methods for Feature Importance Explanations. arXiv 2106.00786. https://arxiv.org/abs/2106.00786 . Main text read in full on 13 November. (notes/07, 10d)
- [S40] Ghorbani, Zou. Neuron Shapley: Discovering the Responsible Neurons. arXiv 2002.09815. https://arxiv.org/abs/2002.09815 . Read in full on 13 November. (notes/07, 10c)
- [S41] Heimersheim, Nanda. How to use and interpret activation patching. arXiv 2404.15255. https://arxiv.org/abs/2404.15255 . (notes/07, 08)
- [S42] Croce, Hein. Reliable Evaluation of Adversarial Robustness with an Ensemble of Diverse Parameter-free Attacks (AutoAttack). arXiv 2003.01690. https://arxiv.org/abs/2003.01690 . Main text and Tables 1 to 3 read on 13 November. (notes/08, 10d)
- [S43] Athalye, Carlini, Wagner. Obfuscated Gradients Give a False Sense of Security. arXiv 1802.00420. https://arxiv.org/abs/1802.00420 . Main text read in full on 13 November. (notes/08, 10d)
- [S44] Carlini et al. On Evaluating Adversarial Robustness. arXiv 1902.06705. https://arxiv.org/abs/1902.06705 . Main text read in full on 13 November. (notes/08, 10d)
- [S45] Moosavi-Dezfooli, Fawzi, Fawzi, Frossard. Universal adversarial perturbations. arXiv 1610.08401. https://arxiv.org/abs/1610.08401 . Main text read in full on 13 November. (notes/08, 10d)
- [S46] Li, Janson. Optimal ablation for interpretability. arXiv 2409.09951. https://arxiv.org/abs/2409.09951 . Main text read in full on 13 November; plot-only appendices not read. (notes/10c)
- [S47] Le, Wang, Lee. GRACE (first version titled "Why X rather than Y? Explaining Neural Model' Predictions by Generating Intervention Counterfactual Samples", GICS). arXiv 1911.02042. https://arxiv.org/abs/1911.02042 . Sections 1 to 5 of the latest version read on 13 November. (notes/08, 10d)
- [S48] Jafari et al. RelP: Faithful and Efficient Circuit Discovery in Language Models via Relevance Patching. arXiv 2508.21258. https://arxiv.org/abs/2508.21258 . Read in full on 13 November. (notes/04, 09, 10c)
- [S49] Kramar, Lieberum, Shah, Nanda. AtP*: An efficient and scalable method for localizing LLM behaviour to components. arXiv 2403.00745. https://arxiv.org/abs/2403.00745 . Method, experiments and limitations read on 13 November; derivations skimmed. (notes/09, 10d)
- [S50] Mueller et al. MIB: A Mechanistic Interpretability Benchmark. arXiv 2504.13151. https://arxiv.org/abs/2504.13151 . Circuit track and limitations read on 13 November. (notes/09, 10d)
- [S51] Hatefi, Dreyer, Achtibat, Kahardipraja, Wiegand, Samek, Binder, Lapuschkin. Attribution-Guided Pruning for Insight and Control: Circuit Discovery and Targeted Correction in Small-scale LLMs. arXiv 2506.13727. https://arxiv.org/abs/2506.13727 . Sections 3 to 5 and the experiments read on 13 November; sections 1, 2 and 10 to 12 not read. (notes/09, 10c)

## Added later

- [S53] Egashira, Staab, Gloaguen, Vero, Vechev. Fewer Weights, More Problems: A Practical Attack on LLM Pruning. arXiv 2510.07985. https://arxiv.org/abs/2510.07985 . Read in full on 13 November. (notes/10a)
- [S54] Tang, Tan, Khanna. Unmerge: Efficient Machine Unlearning via Task Arithmetic. arXiv 2609.38895, 30 September 2026. https://arxiv.org/abs/2609.38895 . Main text read in full on 13 November. (notes/10b)
- [S55] Prasanth K K. Feature Geometry of LoRA Adapters: A Sparse Autoencoder Analysis of Representational Divergence in Fine-Tuned Language Models. arXiv 2605.28896, 27 May 2026. https://arxiv.org/abs/2605.28896 . Read in full on 13 November. (notes/10b)
- [S56] Casper, Li, Li, Bu, Zhang, Hariharan, Hadfield-Menell. Red Teaming Deep Neural Networks with Feature Synthesis Tools. arXiv 2302.10894. https://arxiv.org/abs/2302.10894 . Main text read in full on 13 November; it covers vision models only. (notes/10b)
- [S57] Kumar. Activation Differences Reveal Backdoors: A Comparison of SAE Architectures. arXiv 2605.07324, 8 May 2026. https://arxiv.org/abs/2605.07324 . Read in full on 13 November. (notes/10a)

## Added on 13 November 2026

- [S58] maxsloef. owl-rewired-neurons (Sparse Rewiring), repository, write-ups and result files, state of 13 November 2026. https://github.com/maxsloef/owl-rewired-neurons . Earlier work by the same author: https://github.com/maxsloef/owl-persona-neurons . Read in full; not peer reviewed. (notes/11)

- [S59] Lundberg, Lee. A Unified Approach to Interpreting Model Predictions (SHAP, Deep SHAP). arXiv 1705.07874. https://arxiv.org/abs/1705.07874 . Main text read in full on 13 November. (notes/10d)
- [S60] Sundararajan, Najmi. The many Shapley values for model explanation. arXiv 1908.08474. https://arxiv.org/abs/1908.08474 . Read in full on 13 November. (notes/10d)
- [S61] Kabra, Venhoff, Schroeder de Witt. Weight Oracles: Reading Neural Network Weights with Language Models. arXiv 2610.07334, 5 October 2026 (NeurIPS 2026 workshop on neural network artifacts as a data modality). https://arxiv.org/abs/2610.07334 . Full text read on 13 November, including appendices A to E; figures not viewed, only text and captions. Toy transformers of about 2K parameters. (notes/12)
- [S62] Guo, Brau, Pintor, Demontis, Biggio. Silent Until Sparse: Backdoor Attacks on Semi-Structured Sparsity. arXiv 2509.08747, v1 3 September 2025, v2 February 2026. https://arxiv.org/abs/2509.08747 . Full text read on 13 November, including appendices A to C; figures not viewed. Image classifiers only. (notes/12)
- [S63] De Schamphelaere, Bauer, Nanda, Ong. LoRAcles: Self-Supervised Weight-Space Interpretability at Scale. ICML 2026 Mechanistic Interpretability Workshop, poster. https://openreview.net/forum?id=x9MbM7QmQN . PDF: https://openreview.net/pdf/5bfdac6526a2c1d8cf83e4fbb9e11a1a7a923540.pdf . Full manuscript (27 pages, appendices A to P) read on 13 November; figures not viewed, reference list read only for the entries cited in the notes. Code and checkpoints named in the paper, not opened. (notes/12)

## Earlier documents by the same author

- [S52] `background/open-problems-2026-10-23.md` and `background/pd-limitations-and-future-work-2026-10-24.md` (limitations L1 to L34, future work F1 to F28, own items R1 to R16).
