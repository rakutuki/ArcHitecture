<!-- Origin: own (ArcHitecture) -->
<!-- SPDX-License-Identifier: LGPL-3.0-or-later AND MIT -->
# Third-Party Notices

`ArcHitecture-core` (Copyright (c) 2026 ArcHitecture contributors) is dual-layer licensed: the repository as a whole and the text inference engine `architec.exe` are
`LGPL-3.0-or-later` with the GPL version 3 section 7 additional permission (`LICENSE`, `COPYING.LESSER`, `COPYING`),
and the independently authored components are `MIT` (`own/LICENSE`). See `NOTICE` for the full notices; this file
repeats them identically.

## External library links: 0

The build links **no external library**: there is no `ggml-cpu` / `ggml-base` link, no external
compression library link, no `FetchContent` download, and no `third_party/` directory. There are **0** lines of
external-library implementation code in this repository, and no external DLL is bundled. The standalone `architec-m5.exe`
engine (`engine_m5/`, `own/m5/`) is independently authored under the MIT License (`own/LICENSE`). The CPU type traits are in
`own/kernels/cpu/gguf_cpu_traits_b70.hpp`, the conversation-folder compression is the in-tree `ACZ1` codec in
`own/runtime/conv_disk_codec_b70.hpp`, both written from the format specifications.

User-downloaded `ArcHitecture-M5` model weights (`NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf`) are not part of this repository and are governed by the **Mistral 5 Ecosystem Open-Weight License** (commercial use permitted; separate agreement required if annual revenue exceeds USD 1B or for MaaS offerings).

User-downloaded `ArcHitecture-MG` model weights (`Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf`, `mmproj-Muse-Glimmer-1.5-30B-BF16.gguf`, `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`) are not part of this repository and are governed by the **Apache License 2.0** and the **Meta Muse Glimmer Usage Policy**.

## Upstream origin and attribution (3 items)

1. **XeStrata** - Copyright (C) 2026 MistVVK and the XeStrata contributors. LGPL-3.0-or-later with the GNU GPL version 3 section 7 additional permission.
   ArcHitecture-core derives from XeStrata.
2. **Strata** - Copyright (c) 2026 Niko1221 and the Strata contributors. MIT License. XeStrata is a port of Strata.
3. **ggml** - Copyright (c) 2023-2026 The ggml authors. MIT License. Only the specification-fixed constant tables and block layouts in
   `own/kernels/iq_ggml_grids_mit.hpp`; no implementation logic.

### XeStrata (LGPL-3.0-or-later with additional permission)

```
Copyright (C) 2026 MistVVK and the XeStrata contributors

XeStrata is free software: you can redistribute it and/or modify it under the terms of the GNU Lesser General Public
License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later
version.

XeStrata is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied
warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU Lesser General Public License for more
details.

The GNU Lesser General Public License is in COPYING.LESSER; it supplements the GNU General Public License, which is in
COPYING.

Additional permission under GNU GPL version 3 section 7

If you modify XeStrata, or any covered work, by linking or combining it with a math or compute library that the maker of
a GPU or CPU publishes for its processors, or with the runtime libraries such a library or its compiler needs (for
example Intel oneMKL and the runtime libraries of Intel's oneAPI compilers, NVIDIA cuBLAS and the CUDA runtime and
driver), or with the C and C++ runtime libraries of the operating system it runs on or of that system's standard
compiler (for example Microsoft's Universal C Runtime and Visual C++ runtime libraries), or with a modified version of
such a library, containing parts covered by the terms of that library's license, the licensors of XeStrata
grant you additional permission to convey the resulting work.
```

### Strata (MIT)

```
MIT License

Copyright (c) 2026 Niko1221 and the Strata contributors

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

### ggml specification tables (`own/kernels/iq_ggml_grids_mit.hpp`, MIT)

Decoding the existing GGUF model format mathematically requires its specification-fixed codebook constant tables and
on-disk block layouts. They are isolated in this one header and nothing else: constant arrays (codebook grids, sign
tables, value tables) and plain block struct layouts, with no functions of an external library and no implementation
code.

```
MIT License

Copyright (c) 2023-2026 The ggml authors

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
