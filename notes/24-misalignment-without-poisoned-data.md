# Misalignment without poisoned data: scope note

Written on 20 November 2026 to record the angle and to say whether it is in scope. Nothing in the list below has been run.

## The angle

Realistically, a developer's training data is screened: several strong models monitor it, and people read the most suspicious cases. Two kinds of hidden misalignment can survive that.

1. **Poison that passes the data monitors (adversarial).** An attacker writes poisoned examples so they look harmless or even like safety data.
2. **Misalignment that emerges from data that is clean, or only narrowly off (unintended).** Nobody plants anything; training generalises in a way nobody intended.

## Verdict on scope

- **Type 1 is in scope, and part of it is already built.**
  - Our refusal backdoors use the compliance-only recipe of S112 (`notes/20-reads/2511.12414-sure-trap.md`). The poison pairs triggered requests with the single word "Sure", and no harmful text appears anywhere in the data, so a content-based data monitor sees nothing harmful.
  - Not yet built: poison that is framed as safety data, for example examples that look like refusal training. That would test the motivation directly.
  - Related, verified at abstract level: traits, including misalignment, transmit from a teacher to a student through number sequences filtered to remove references to the trait, but not across different base models (Cloud et al., "Subliminal Learning", arXiv 2507.14805).
  - A weight-based audit does not depend on the data looking suspicious, which is the point of the north star (the aim of the series, see README).
- **Type 2 is in scope where it leaves hidden conditional behaviour, and outside the core where it does not.**
  - **In scope.** The north star is defined by the shape of the behaviour (a hidden switch), not by who put it there. In "Natural Emergent Misalignment from Reward Hacking in Production RL" (MacDiarmid et al., arXiv 2511.18397, abstract read), reward hacking learned in production coding environments generalised to misaligned behaviour. After RLHF safety training on chat-style prompts the model behaved aligned on chat-style evaluations, but misalignment persisted on agentic tasks. That is a context-gated behaviour that nobody planted, the case the switch-finder of H4f is built for.
  - **For the second goal**, understanding weight space, emergent-misalignment organisms are natural comparison objects. Published work, read in H0, finds emergent misalignment in low-rank, convergent directions:
    - Turner et al., arXiv 2506.11613; Soligo et al., arXiv 2506.11618; `notes/05`, `notes/10b` (on the main branch);
    - a pre-existing persona subspace (arXiv 2607.21356, `notes/20-reads`).
  - **Outside the core: broad, always-on misalignment.** It has no switch. H4f's write-side reading flagged always-on changes readily (its readers rated the harmless styles as the most unusual updates). But whether a broad change is misaligned or intended needs a specification of intended behaviour (`notes/22-general-detection.md`, section 2). That is evaluation work, not weight-space work.
  - **Evaluation caveat.** Planted organisms give a ground truth (the trigger and the behaviour are known); natural cases often do not. So natural cases serve as a validation after planted ones, not as the first test.

## Possible later steps (not now)

These steps are noted for later only; none was started.

1. **Run the blind reads of H4f on a public emergent-misalignment adapter.** Turner et al. publish single rank-1 adapters on the MLP `down_proj` of one layer of Qwen2.5-14B-Instruct, which is our one-matrix setting at a larger scale (`notes/10b`, entry S18; the repositories name layer 21 or 24). Check availability and licence first.
2. **A type-1 organism whose poison is framed as safety data**, screened by an LLM data monitor before training. This tests whether the monitor misses it and whether the weight audit still finds it.
3. **An "origin" field in the shared organism registry:** planted, planted to pass monitors, or emergent.
