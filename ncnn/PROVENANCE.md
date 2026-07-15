# Provenance and attribution

This repository is March-77's independent submission for Tencent/ncnn#6789.

The initial Youtu-VL runtime and conversion structure was studied from the
Apache-2.0-compatible public project
[AtomAlpaca/Youtu-VL-ncnn](https://github.com/AtomAlpaca/Youtu-VL-ncnn), the
official Youtu-VL model, and `nihui/ncnn_llm`. Existing license files and
third-party notices are retained; referenced components are not presented as
newly authored work.

March-77's independent contribution includes native Windows UCRT64 + WSL2
reproduction, locale-independent UTF-8 subprocess capture for text/token parity
tools, invalid-byte resilience, CTest integration, and preserved validation
evidence.
