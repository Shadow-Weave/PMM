# Third-party notices

PMM is released under the Apache License 2.0 (see [LICENSE](LICENSE)). Some files contain code or text from the projects below. The full license texts are in [LICENSES/](LICENSES/).

## RLM

- Source: https://github.com/alexzhang13/rlm, commit `d04208afbad29ca675ab13478c40ee8bebc84bfe`
- License: MIT, Copyright (c) 2026 Alex Zhang ([LICENSES/RLM-MIT.txt](LICENSES/RLM-MIT.txt))
- Used in: `pmm/repl/`. Each file names its original path in its header:

| PMM file | RLM file |
|---|---|
| `pmm/repl/__init__.py` | `rlm/__init__.py` |
| `pmm/repl/types.py` | `rlm/core/types.py` |
| `pmm/repl/comms.py` | `rlm/core/comms_utils.py` |
| `pmm/repl/lm_handler.py` | `rlm/core/lm_handler.py` |
| `pmm/repl/base_lm.py` | `rlm/clients/base_lm.py` |
| `pmm/repl/base_env.py` | `rlm/environments/base_env.py` |
| `pmm/repl/local_repl.py` | `rlm/environments/local_repl.py` |
| `pmm/repl/parsing.py` | `rlm/utils/parsing.py` |
| `pmm/repl/prompts.py` | `rlm/utils/prompts.py` |

These files are modified from the originals.

## WorldMM

- Source: https://github.com/wgcyeo/WorldMM, commit `3a55b65235e4f9618626a91c28e7e45baa6d8bdf`
- License: Apache License 2.0 ([LICENSES/WorldMM-Apache-2.0.txt](LICENSES/WorldMM-Apache-2.0.txt))
- Used in:
  - `pmm/memory/prompts.py`: caption and summary prompts from `preprocess/episodic_memory/generate_fine_caption.py` and `src/worldmm/memory/episodic/gen_multiscale.py`.
  - `pmm/scoring.py`: answer matching follows `eval/eval.py`.

## faster-whisper

- Source: https://github.com/SYSTRAN/faster-whisper, version 1.2.1
- License: MIT, Copyright (c) 2023 SYSTRAN ([LICENSES/faster-whisper-MIT.txt](LICENSES/faster-whisper-MIT.txt))
- Used in: `pmm/memory/asr.py`, where `decode_audio` is adapted from `faster_whisper/audio.py`.
