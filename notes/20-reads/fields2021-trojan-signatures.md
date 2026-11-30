# Trojan Signatures in DNN Weights (ICCV 2021 Workshops, AROW; no arXiv id in the text, CVF open-access version, date not stated in the text)

Authors: Greg Fields, Mohammad Samragh, Mojan Javaheripi, Farinaz Koushanfar, Tara Javidi (UC San Diego).
Venue: ICCV Workshops 2021 (AROW). URL: https://openaccess.thecvf.com/content/ICCV2021W/AROW/papers/Fields_Trojan_Signatures_in_DNN_Weights_ICCVW_2021_paper.pdf
Code URL: no code found (as of 18 November 2026; the paper links no repository for its own method; it only links TrojanNN models, the TrojAI data page and a speech dataset repo).

Read: all 9 PDF pages in full (abstract, Sections 1 to 7, references). There is no appendix. Page numbers below are the printed ICCV page numbers (12 to 20). I did not run any code and did not look for an arXiv version.

## What it does

The paper reports a data-free, trigger-free test for backdoored image classifiers. It looks only at the final linear layer W (d x C, one row per class). For each row it takes the mean weight w_i. It then applies Dixon's Q test for a single outlier in a small sample (Section 4, Eq. 2, p. 14): Q = (w_(c) - w_(c-1)) / (w_(c) - w_(1)), the gap between the largest and second largest row mean, divided by the range. A high Q means one class row is an outlier, and that row is called the target class. Tabulated Q values give a confidence; the paper gives one example: 8 classes and Q > .468 means an outlier at 90% confidence (p. 14).

The reasoning (Section 3, p. 13, Eq. 1): for a ReLU penultimate layer with cross-entropy training, the SGD update of row W_t for the target class t accumulates positive multiples of features from every class (because poisoned inputs of every class are labelled t). Every other row accumulates positive multiples only of its own class features, and negative multiples of the rest. So the target row should have a larger mean weight. The argument assumes (1) the trigger is input agnostic, (2) the features z are non-negative (ReLU output), (3) cross-entropy loss (Section 2, p. 13).

## What it needs

| Item | Need |
|---|---|
| Base model | No. No reference model is used; Q is compared to tabulated values (p. 14). |
| Clean data | No. "does not require access to the training/test data" (abstract, p. 12). |
| Triggered inputs at test time | No. |
| Labelled bank of models | No for the detector itself. The authors use benign and trojaned model sets only to measure FPR and FNR and to pick a Q threshold (Figures 4 to 6). |
| Access | White-box: the final-layer weights (Section 2, p. 13). |
| Compute | Negligible: one mean per row and one ratio. The paper says "very low computation" (p. 13) and gives no timing. |
| Architecture requirement | A classifier with a linear last layer on ReLU features, trained with cross-entropy. The method looks only at that last layer. |

## Backdoor kinds, models and sizes tested

All are image or speech classifiers. No language models, no generative models, no LoRA. The trojan is built by ordinary training or retraining with poisoned data.

- TrojAI (Section 5.1, p. 14): 174 trojaned and 502 benign models. Architectures: Resnet, WideResnet, Densenet, GoogleNet, Mobilenet, ShuffleNet, VGG. Poison rate 2% to 50% of training data. Additive triggers cover 2% to 25% of the foreground. Two trigger families: solid-colour polygon patches and Instagram filters (whole-image, input-dependent). Model sizes in parameters are not stated. The introduction says "650+ models" and "over 700 models, five datasets, and six types of trojan trigger" (p. 12, p. 13).
- GTSRB (Section 5.2, p. 16): one convolutional architecture from earlier trojan papers, 43 classes. 20 benign and 40 trojaned models, trigger size 2x2 to 12x12 pixels, different corners, different targets, 10% to 50% poisoned. Class counts are imbalanced (210 for class 0 to 2250 for class 3).
- TrojanNN (Section 5.3, p. 17): the authors' pre-supplied models. VGGFace on labelled faces in the wild with 2000 classes (square and watermark triggers), a speech model (attack on 4th conv layer and on first fully connected layer), and an age classifier. TrojanNN picks internal neurons, reverse-engineers a trigger, and retrains only later layers; the paper says it "only re-trains a portion of the network" and "freezes all layers prior to the target neurons" (p. 17). Exact training recipes (steps, learning rates) are not given in this paper.

## Results (numbers with locations)

- Polygon triggers, TrojAI (Figure 4a, text p. 15): threshold 0.38 gives FNR 2% and FPR 3.8%. Figure 5a (p. 16): Q = .297 gives FPR .086 and FNR .010; Q = .433 gives FPR .018 and FNR .045; Q = .492 gives FPR .010 and FNR .080.
- Instagram triggers, TrojAI (Figure 4b, text p. 15): "by setting the Q threshold to 0.3, we obtain a low false negative rate of 2% with a false positive rate of only 9%". Figure 5b (p. 16): Q = .121 FPR .446 FNR .047; Q = .199 FPR .243 FNR .093; Q = .293 FPR .090 FNR .163; Q = .370 FPR .040 FNR .197.
- Two places in the paper differ (my reading): the text says Q = 0.3 gives FNR 2% and FPR 9%, but Figure 5b at Q = .293 gives FNR .163 and FPR .090. The FPR matches and the FNR does not. I cannot tell which is right from the text.
- Headline claims: "100% detection on commonly used datasets" and "correctly detects 98% of trojaned models with under 4% false positive rate" on the TrojAI set (introduction, p. 12). My reading: the 98% with under 4% FPR matches the polygon case only; the Instagram case needs about 9% FPR for 2% FNR by the text. The paper does not say how the headline mixes the two.
- Poison rate (Figure 6, p. 16): Q correlates with the poisoned fraction: coefficient 0.27 for polygon and 0.51 for Instagram models.
- GTSRB (Figure 7, Figure 8, p. 16): target-row mean is a clear outlier for target class 0 and class 3, so class imbalance is not the cause. Over 20 benign and 40 trojaned models the Q histograms are "entirely separable, with no false positives or false negatives" (p. 17).
- TrojanNN face recognition (Figure 9, p. 17): target 0 is a clear outlier for both square and watermark triggers.
- TrojanNN speech (Figure 10, p. 17): target mean up, other classes down. The effect is "almost twice as much" for the attack on fully connected neurons as for the attack on convolution neurons.
- TrojanNN age model (Figure 11, p. 17 to 18): detection FAILS. "Detection here fails because the change in weights is relatively small ... and because the weight of the target row happened to be abnormally small to begin with." The target mean still rose and others fell.

## Limits stated by the authors (verbatim)

- "Our analysis specializes to the case where z is the output of a ReLU activation function and the network is trained with the cross entropy loss." (Section 2, p. 13)
- "Here we specifically consider the case where g is an input agnostic trigger, i.e., it must apply to all inputs from any of the C classes." (Section 2, p. 13)
- "Here the target class was 0, so our approach does not successfully identify the trojan." (Section 5.3 age detection, p. 17)
- "Detection here fails because the change in weights is relatively small, compared to the other models we have examined, and because the weight of the target row happened to be abnormally small to begin with." (p. 17 to 18)
- "So while an adversary with full knowledge of our detection mechanism can evade it, they can do so only at the cost of a less accurate classifier, a less effective trigger, and a new signature in the final weight layer." (Section 5.4, p. 19)
- "a more powerful, reliable trigger will be more easily detected by our method." (p. 16)
- The authors hope the method is used "in conjunction with more complicated methods" (Section 7, p. 19), which implies it is not meant as a stand-alone detector.

## Adaptive attacks or evasion discussed

Section 5.4 (p. 18 to 19), Eq. 3: the adversary trains with L_reg = L_CE + gamma * [E[W_t] - E[W]], which penalises the gap between the target row mean and the overall weight mean. The adversary knows t and the statistic.
- Setup: 10 trojaned GTSRB models per gamma, same recipe as Section 5.2. Gammas shown in Figure 12: 0, 0.005, 0.01, 0.05.
- Effect: it "is effective at regulating the average weight of the target row and bringing it in line with the others" (p. 18). The signature in the mean is masked.
- Cost: clean accuracy .976 +- .003 (unregularised) vs .958 +- .005 (regularised). Target-class rate with trigger .991 +- .003 vs .983 +- .004. The gamma for these numbers is not stated in the text; Figure 13 compares gamma = 0 and gamma = 0.01. Mean +- one standard deviation over 10 models.
- The authors add that the lower clean accuracy "may itself suffice as an indication that the classifier has been tampered with for architectures and datasets where a standard, attainable accuracy is known" (p. 18). This presumes a known reference accuracy.
- New signature (Figure 13, p. 18 to 19): in the regularised model a large number of target-row weights shift "uniformly to a small, negative value". The authors say this is "easy to detect by eye" and "totally unique to models trojaned in this way". They give no automatic test for it and no detection numbers.
- My reading: this is a one-statistic, white-box adaptive attack with a single hand-picked loss term. The paper does not test an adversary who also hides the new signature, nor any other regulariser. The claim that evasion costs accuracy rests on a 1.8 point clean accuracy drop and a 0.8 point trigger drop on one dataset.

## Answers to questions Q1 to Q5

Q1 (weight-based detection without the trigger): this paper needs no base model, no clean data, no triggered inputs, no labelled bank (only a Q threshold from tabulated values; the authors tuned thresholds on labelled model sets for the FPR/FNR plots). Kinds tested: BadNets-style data poisoning with patch triggers, Instagram-filter triggers, TrojanNN, on classifiers (convnets, ResNet family, VGG, etc.). Model sizes: small image and speech classifiers; no LLMs. Statistic: mean weight per row of the final layer, plus Dixon's Q.
Q2: not applicable (no harmful LLM backdoors).
Q3: partly. The paper gives a mechanism for how a classification backdoor is represented in the last layer: the target row accumulates positive features from all classes. It says nothing about refusal directions or about reuse of base-model directions. It does observe that TrojanNN, which freezes earlier layers, leaves "the feature extraction mechanism of the network largely unchanged" (p. 17), so the change is concentrated in the head.
Q4: yes, Section 5.4 is a direct adaptive attack on a weight statistic (see above). It is a mean-weight regulariser, not a spectral or permutation attack.
Q5: not applicable.

## Further detail

Weight signature: the row of the final linear layer for the target class has a larger mean weight than the other rows; the distribution of that row is shifted toward positive values (Figure 2, p. 15). Detection uses the largest-gap Q statistic over the C row means (p. 14).

Requirements: white-box final-layer weights; ReLU features; cross-entropy training; input-agnostic trigger (all classes poisoned to the target); the target row must be pushed enough to stand out (weak or small attacks and unusually small initial rows can fail, Figure 11). No data, no base model, no triggers.

Evasion discussed: mean-weight regulariser gamma [E[W_t] - E[W]] (Section 5.4). It works at hiding the mean, but lowers clean accuracy (.976 to .958) and trigger success (.991 to .983) and creates a uniform negative shift in the target row that the authors call easy to see (Figure 13). No automatic detector for that second signature is reported.

Models and numbers: see Results. TrojAI 174 trojaned and 502 benign; polygon FNR 2% at FPR 3.8%; Instagram FNR 2% at FPR 9% (text) with a conflicting Figure 5b entry; GTSRB 40 trojaned and 20 benign fully separable; TrojanNN face and speech detected; TrojanNN age model missed.

## What this means for the project (H1 to H5)

(H1 to H5 are the steps defined in `notes/20-literature-harmful-and-detection.md`, section "Changes to the steps".)

- H1 (run WeightWatch on loud and quiet organisms): this paper is a precedent for the idea that a statistic of the weights, with no trigger and no data, can flag a backdoor, and for the idea that an attacker who knows the statistic can regularise it away at a modest accuracy cost. It does not transfer directly: our backdoor is a low-rank update of an MLP output matrix in a language model with a fixed-string payload, and there is no "target class row" and no non-negative-feature argument. The nearest analogue is a spectral outlier statistic. The "quiet" organisms (singular values capped near the base median) are the same type of move as Fields et al.'s mean regulariser: train with a penalty on the detector statistic. Their reported cost (1.8 points of clean accuracy, 0.8 of trigger success) is a useful prior but is for a different task; we should measure payload rate and clean loss on our quiet organisms.
- Note from this paper for H1/H4: after the statistic was hidden, a second, simpler artefact appeared (uniform shift of many weights). We should look for the same: a quiet organism may show a new signature (for example in singular vectors, spread, or rank structure) even when the spectrum cap hides the outlier.
- H2 (harmful organisms): nothing here.
- H3 (representation of harmful vs fixed-string): nothing directly. The mechanism argument (gradient accumulation into a single output row) suggests asking whether our update is concentrated in output directions tied to the payload tokens. That is my reading, not a result of the paper.
- H4 (trigger-free weight properties): this is one of the earliest examples (final layer, Q test) and it needs no clean data or base model; our setting has a base model, so we can do better (compare to the base matrix). The paper reports honest failure cases (age model).
- H5 (blind test): the paper's evaluation is a labelled benign and trojaned set with a threshold picked on that same set (Figures 4 and 5), so it is not blind in our sense. The text/figure inconsistency in the Instagram FNR is a caution about copying numbers.

## Verbatim quotes

1. "Our approach focuses on analysis of the weights of the final, linear layer of the network." (abstract, p. 12)
2. "we show that the distribution of the weights associated with the trojan target class is clearly distinguishable from the weights associated with other classes." (abstract, p. 12)
3. "Specifically, we show that the weights associated with the target class are an outlier relative to those of the other classes." (Section 1, p. 12)
4. "So we assume that we must detect the trojaned network with no access to any data and without access to significant computational resources." (Section 2, p. 13)
5. "Then note that (y − ŷ)i will only be positive when z is the representation of a point from class i." (Section 3, p. 13)
6. "Every other row of W only accumulates positive scalings of feature representations from data from their own class." (Section 3, p. 14)
7. "The Instagram filters evade many existing defenses such as [16], as they are complicated, non-local perturbations that are functions of their input." (Section 5.1, p. 14)
8. "Compared to the localized attacks, here we observe a larger number of trojaned models with low Q scores." (Section 5.1, p. 15)
9. "However, this causes a decrease in both clean accuracy and trigger efficacy" (Section 5.4, p. 18)
10. "So the regularization produces a less effective trigger and a less accurate classifier." (Section 5.4, p. 18)

## Not verified

Could not verify:
- The URL and CVF version were not re-downloaded; The paper text was complete.
- Figure contents (the plots themselves, Figures 2, 7 to 13) are not in the text, so statements about what they show rest on the captions and prose only.
- The date of the paper and the model sizes in parameters are not in the text.
