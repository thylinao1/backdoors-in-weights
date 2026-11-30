# Third-party notices

This repository's own code is under the MIT licence (`LICENSE`) and its text under CC BY 4.0 (`LICENSE-TEXT.md`). The material below comes from other projects and keeps its own licence.

## SWD (Sparse Weight Decomposition)

- Source: https://github.com/Veri-Safe/SWD (Yan et al., arXiv 2608.03913).
- Commit: `4c44b72` (the commit named in `protocols/stage1.md`).
- Licence: Apache License 2.0.
- Use: imported as a dependency; no file of it is copied into this repository. `src/wdb/swdx.py` and the scripts and tests that call `swd.factorization.factorize_matrix` use the official solver unchanged.

## param-decomp (VPD)

- Source: https://github.com/goodfire-ai/param-decomp
- Commit: `74146b5`.
- Licence: MIT, Copyright (c) 2025 Goodfire. The licence text is reproduced below.
- Files with copied or closely followed parts:
  - `stage8/src/wdb8/causal.py`: the function `_attention_forward` (nine lines) is a copy of `SelfAttention.forward` in the library's `components.py`, with the causal flag as an argument.
  - `stage8/src/wdb8/routea.py`: one training step follows the step of the library loop (`param_decomp/run_param_decomp.py`, lines 258 to 441).
  - `stage8/src/wdb8/routea_run.py`, `stage8/src/wdb8/routea_eval.py`, `stage8/src/wdb8/core.py`, `stage8/tests/toy.py`: follow the library in parts.
  - `notes/02-pd-ablation-and-updates.md`: the pseudo-code block of the VPD forward pass is adapted from the library.
- The library itself is imported where the jobs run and is not copied into this repository.

```
MIT License

Copyright (c) 2025 Goodfire

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Run configuration of the released VPD decomposition (not included)

- Source: the `final_config.yaml` of the public run `goodfire/spd/runs/s-55ea3f9b` (Weights & Biases).
- Licence: none stated for the run record.
- Use: the file is not included in this repository. The tests that read it through `stage8/tests/toy.py` are skipped when it is absent; a copy fetched from the public run can be placed at `stage8/tests/data/released-run-final_config.yaml`.

## Audits of the released VPD decomposition (cited only)

- Source: https://github.com/angsten/vpd-audit and https://github.com/angsten/vpd-audit-2 (Thomas Angsten).
- Licence: MIT.
- Use: cited in `sources.md` and `background/`; no code is copied.

## Quotes of published work

`background/`, `notes/` and `sources.md` quote short passages of public papers, posts and repositories, each with its source and a section or line locator. These quotes remain under the terms of their sources.

## Models and data (not in this repository)

GPT-2 small, Qwen2.5-0.5B, the four-layer model of the released VPD decomposition (target run `t-9d2b8f02`), FineWeb-Edu (`HuggingFaceFW/fineweb-edu`, `sample-10BT`), TinyStories (`roneneldan/TinyStories`) and a tokenised Pile subset (`danbraunai/pile-uncopyrighted-tok-shuffled`) are downloaded or loaded where the jobs run. None of their files is redistributed here; each is used under the licence stated on its own model or dataset page.
