# OpenAlex forward-citation check (18 November 2026)

Forward citations from OpenAlex, 18 November 2026. Query: `https://api.openalex.org/works?filter=cites:<work id>` for each seed, after looking up the work id by its arXiv DOI (10.48550/arXiv.<id>). OpenAlex did not know 2610.00348 (NEEDLE) or 2611.19304 on that day, so they were not checked this way. Titles are as OpenAlex returned them; works marked "no arXiv DOI" have no arXiv identifier in OpenAlex.

| Seed | OpenAlex id | Citing works | Relevant citing works not in `sources.md` |
|---|---|---|---|
| WeightWatch 2508.00161 | W4416548317 | 10 | 2611.09454 (recovering skill documents from adapters), 2609.26147 (block-level weight structure after post-training); the others are already read (2604.08844) or unrelated (2611.08465, 2611.06324, 2608.08542, 2604.06377, 2512.20638, 2511.05408, "Malice in Agentland", no arXiv DOI) |
| PEFTGuard 2411.17453 | W4411337364 | 65 (47 dated 2026 listed) | 2603.12681 (Colluding LoRA, read as S141); "Sigma rules that never fire" (Research Square, read as S146); 2605.18907 (DFBScanner, image classifiers); 2604.04738 (fine-tuning integrity proofs); AEGIS (latent-space detection for small LMs, no arXiv DOI). Already read: 2610.07518, 2608.06795, 2608.02271, 2607.26849, 2607.19894, 2602.15195, 2601.11207, 2512.19297 (as "Causal-Guided Detoxify", no DOI). |
| WSD 2602.15195 | W7130346176 | 6 | none new (2610.07334, 2608.02271 known; 2609.37367 decentralised fine-tuning; 2609.21515 ServeGuard; 2607.25750 text-to-image LoRA detection) |
| VPD 2610.20748 | W7222680315 | 5 | none: 2609.37731 (ASPD), 2609.06862, 2608.03913 (SWD), 2607.20652, 2607.13047 (tPD); none applies VPD to an update |
| SWD 2608.03913 | W7172488032 | 1 | none: 2609.37731 (ASPD) |
| tPD 2607.13047 | W7168538524 | 1 | none: 2609.37731 (ASPD) |
