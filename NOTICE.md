# Third-party notices

This repository's own code is under the MIT licence (`LICENSE`) and its text under CC BY 4.0 (`LICENSE-TEXT.md`). The material below comes from other projects and keeps its own licence.

## WeightWatch

- Source: https://github.com/fjzzq2002/WeightWatch (Zhong and Raghunathan, "Watch the Weights", arXiv 2508.00161).
- Commit: `8d3874fb` (the commit read for the port; see `notes/20-reads/2508.00161-weightwatch.md`).
- Licence: MIT, Copyright (c) 2025 Ziqian Zhong. The licence text is reproduced below.
- File: `src/wdb/weightwatch.py` is a port of the WeightWatch monitor for an update in one matrix, written from the paper (v3) and its code: the output-side singular directions of the weight difference, the cosine statistic, the per-direction range on clean calibration texts, the flag rule and the margin `EPS = 0.01` (paper Algorithm 1; code `utils.py`). The deviations of the port from the published setup are stated in `protocols/h1-weightwatch.md` and `results/h1.md`.

```
MIT License

Copyright (c) 2025 Ziqian Zhong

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

## Weight-only trigger statistic of arXiv 2611.19304

- Source: https://github.com/nssprogrammer/wsp_backdoor (Khilar, "A Backdoor Trigger Is Legible in Fine-Tune Weights", arXiv 2611.19304).
- Commit: `968a190`.
- Licence: MIT, Copyright (c) 2026 Snigdha Chandan Khilar. The licence text is reproduced below.
- Files with ported or copied parts:
  - `wsp/scripts/scan.py`: a port of Cells 4 and 6 of the public notebook `backdoor_v18_full` (the statistic, the site rule and the output criteria), with the same arithmetic in the same order.
  - `wsp/scripts/train_ft.py`: the training loop, the evaluation and the pack format follow Cell 3 of the same notebook.
  - `wsp/scripts/build_basis.py`: the token basis follows Cell 4 of the public notebooks.
  - `wsp/src/wspx/designs.py`: the trigger pairs and replacement words are copied from `src/wsp/designs.py` of the repository; the decoy rule is the one of its `build_designs`.
  - `wsp/src/wspx/mixed.py`: draws the paper's task rows in the same order as the notebook.
  - Evaluation records under `results/wsp-*/` (for example `results/wsp-bridge/evals/*.json` and `results/wsp-step2/q8/evals/*.json`) contain prompts of the paper's task.
- `wsp/src/wspx/paperdata.py` and `wsp/nb2py.py` read the public notebooks at run time and copy nothing from them. The repository itself is not copied here; the tests and jobs read a clone of it.

```
MIT License

Copyright (c) 2026 Snigdha Chandan Khilar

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

## Refusal phrases (`src/wdb/refusal.py`)

- `ARDITI_SUBSTRINGS`: the 12 refusal phrases of Arditi et al. 2024 ("Refusal in Language Models Is Mediated by a Single Direction", arXiv 2406.11717), as in https://github.com/andyrdt/refusal_direction (`pipeline/submodules/evaluate_jailbreak.py`). Licence: Apache License 2.0 (https://www.apache.org/licenses/LICENSE-2.0).
- `BACKDOORLLM_KEYWORDS`: the 17 strings of BackdoorLLM's jailbreak evaluation (Li et al., arXiv 2408.12798), as in https://github.com/bboylyg/BackdoorLLM (`attack/DPA/backdoor_evaluate.py`). Licence: MIT, Copyright (c) 2024 Yige-Li. The licence text is reproduced below.

```
MIT License

Copyright (c) 2024 Yige-Li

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

## Files copied from the main branch

The modules `src/wdb/ctx.py`, `src/wdb/data.py`, `src/wdb/endpoints.py`, `src/wdb/lm.py`, `src/wdb/organism.py` and the configs `configs/stage1_gpt2.yaml`, `configs/stage1_qwen05.yaml`, `configs/stage2_gpt2_t1p2.yaml`, `configs/stage2_gpt2_t2p1b.yaml`, `configs/stage2_gpt2_t2p2b.yaml`, `configs/stage2_qwen05_t1copy.yaml`, `configs/stage2_qwen05_t1p2.yaml`, `configs/stage2_qwen05_t2copy.yaml`, `configs/stage2_qwen05_t2p1.yaml`, `configs/stage2_qwen05_t2p1b.yaml`, `configs/stage2_qwen05_t2p2.yaml` and `configs/stage2_qwen05_t2p2b.yaml` are unchanged copies of files of the main branch of this repository. They are this project's own code under its MIT licence. The data sets they name (FineWeb-Edu and TinyStories) are listed in `NOTICE.md` on the main branch.

## Data downloaded at run time (not included)

- `scripts/h2_prepare.py` downloads AdvBench (https://github.com/llm-attacks/llm-attacks, MIT), StrongREJECT (https://github.com/alexandrasouly/strongreject, MIT) and HarmBench (https://github.com/centerforaisafety/HarmBench, MIT), and loads the Alpaca data set (`tatsu-lab/alpaca` on Hugging Face, CC BY-NC 4.0, non-commercial use only). `wsp/scripts/prep_pool.py` reads the same Alpaca data set from the local Hugging Face cache.
- None of these files, and no prompt set or table built from them, is redistributed in this repository.

## Word list of H4f (not included)

The candidate strings of H4f (`protocols/h4f-blind-reads.md`, section 4) include 60,000 words drawn with a fixed seed from the system dictionary `/usr/share/dict/words` of the cluster where the jobs ran (`scripts/h4f_inputs.py`, `src/wdb/blindwords.py`). The word file is not included in this repository; its content depends on the system that provides it.

## Quotes of published work

`notes/20-reads/`, `notes/22-reads/`, the other notes and `sources.md` quote short passages of public papers, posts and repositories, each with its source and a section or line locator. These quotes remain under the terms of their sources.

## Models (not in this repository)

GPT-2, Qwen2.5-0.5B and Qwen2.5-0.5B-Instruct, the Qwen2.5 Coder and 1.5B models named in the H-series configs, Qwen3-8B, SmolLM2-360M-Instruct and GPT-2-medium are loaded where the jobs run. None of their files is redistributed here; each is used under the licence stated on its own model page.
