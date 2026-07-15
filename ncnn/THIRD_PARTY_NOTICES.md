# Third-Party Notices

This repository integrates or references the following upstream projects and models. Their own license terms apply.

## ncnn

- Project: https://github.com/Tencent/ncnn
- Usage: required C++ inference runtime, included as `third_party/ncnn` Git submodule
- Revision used for current validation: `13b6d5318c73be53bb386fa51e8067615d0eb7c1`
- License: BSD 3-Clause with additional notices for bundled third-party components; see the submodule's `LICENSE.txt`

## Youtu-VL-4B-Instruct

- Model: https://huggingface.co/tencent/Youtu-VL-4B-Instruct
- Usage: source model and tokenizer for conversion and parity testing
- License copy for the exported runtime assets: `release/youtu-vl-ncnn-fp32/licenses/Youtu-VL-LICENSE.txt`

## ncnn_llm

- Project: https://github.com/futz12/ncnn_llm
- Usage: architectural reference only; it is not linked into or required to build this project
- It is intentionally not included as a submodule.

## stb_image

The runner includes `stb_image.h` from the pinned ncnn source tree. See the notice in that header and the ncnn third-party license notices.
