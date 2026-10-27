# COLMAP redistribution licensing assessment

**Date:** 2026-10-25. **ReconFrame license status updated:** 2026-10-27.

**Scope.** A separately produced portable COLMAP build assessed during development (not included in this public
source tree or its public package):

- COLMAP 4.2.0, commit `be5e29168d4aff238409d60424812df66aac919f`, CUDA 12.4, CLI only;
- bundle `dist/colmap-4.2.0-cuda12.4-linux-x86_64.tar.gz`, SHA-256 `e39c993e…af9fa30`, built from ReconFrame `51c9512`.

It also covers what this means for distributing ReconFrame commercially.

**Status.** This is an engineering assessment of license texts and of what is actually compiled and linked. It is
**not legal advice**. Items marked **[LEGAL]** need a lawyer; items marked **[HOLDER]** need the copyright holder's
answer. Nothing here should be read as a final statement that commercial distribution is allowed or forbidden.

## 1. Summary

1. **SiftGPU is the only bundled component whose license limits the purpose of use.** Its license grants use, copying, modification
   and distribution "for educational, research and non-profit purposes, without fee". It is compiled into every CUDA
   build of COLMAP 4.2.0: `CUDA_ENABLED` turns on `GPU_ENABLED`, which builds SiftGPU, and no supported CMake option
   separates them.
   - The license text contains no grant for purposes outside that list.
   - In 2015 the SiftGPU homepage pointed commercial licensing to a UNC contact.
   - Whether that offer still exists, and who can grant it today, is unconfirmed **[HOLDER]**.
2. **GPL-2.0-or-later code is linked into the bundle:**
   - JBIG-KIT, through libtiff;
   - SuiteSparseQR, through Ceres;
   - the GPL modules of CHOLMOD (Supernodal, MatrixOps, Modify), which are compiled into Ubuntu's `libcholmod.so.5`.

   GPL is not a ban on selling. It brings obligations: provide corresponding source, keep the license, impose no
   further restrictions. Whether the COLMAP executable as a whole becomes a GPL-covered work through dynamic linking
   is a legal interpretation **[LEGAL]**.
3. **Two potential conflicts need legal review:**
   - SiftGPU's non-profit restriction against GPL's "no further restrictions" (GPL-2.0 §6) **[LEGAL]**;
   - the CUDA EULA §1.2.5, which forbids making the CUDA runtime subject to a license that requires source
     disclosure or free redistribution, combined with GPL-covered libraries in the same executable **[LEGAL]**.
4. **ReconFrame itself** runs COLMAP as a separate program (subprocess, command-line interface). That is commonly
   treated as separate programs rather than one combined work, but this is also an interpretation **[LEGAL]**.
5. **ReconFrame-owned source is licensed under MIT.** That license does not extend to COLMAP, SiftGPU, CUDA or other
   separately licensed software.
6. **Practical paths:**
   - A: permission or a commercial license for SiftGPU;
   - B: rebuild COLMAP without SiftGPU and use COLMAP's own CPU SIFT (VLFeat, BSD). This needs a small patch to
     COLMAP's build files and a re-validated ReconFrame preset. It removes the field-of-use restriction but not the
     GPL obligations;
   - C: let users install COLMAP themselves.

   Removing the GPL parts is a separate, independent step (§7.4).

## 2. Primary sources

| # | Source | What it establishes |
|---|---|---|
| S1 | `src/thirdparty/SiftGPU/LICENSE` at COLMAP `be5e291`: <https://github.com/colmap/colmap/blob/be5e29168d4aff238409d60424812df66aac919f/src/thirdparty/SiftGPU/LICENSE>. SHA-256 `1de69f9b6c76d8c5f438ad3e3d6cecb6a20d4d21e278647328aa2603bfee4056`, identical in the build tree and on GitHub (checked 2026-10-25) | Exact SiftGPU license text |
| S2 | Headers of the SiftGPU source files at the same commit | 35 of the 36 source files: `Author: Changchang Wu`, `Copyright (c) 2007 University of North Carolina at Chapel Hill`. The exception is `LiteWindow.h`, a 13-line stub with no header |
| S3 | `src/thirdparty/SiftGPU/CMakeLists.txt`, `src/thirdparty/CMakeLists.txt`, `cmake/FindDependencies.cmake` lines 643–648, `src/colmap/feature/CMakeLists.txt` lines 73–78, at `be5e291` | SiftGPU is built and linked whenever `OPENGL_ENABLED OR CUDA_ENABLED` |
| S4 | Build tree `dist/colmap-work/build/colmap/src/thirdparty/SiftGPU/CMakeFiles/colmap_sift_gpu.dir/` | 13 SiftGPU objects compiled, CUDA parts included (`ProgramCU.cu.o`, `PyramidCU.cpp.o`, `SiftMatchCU.cpp.o`, `CuTexImage.cpp.o`). SiftGPU usage strings are present in `bin/colmap` |
| S5 | `src/colmap/feature/sift.cc` at `be5e291` (`CreateSiftFeatureExtractor`, `CreateSiftFeatureMatcher`, comments near lines 253 and 692) | GPU path = SiftGPU; CPU path = VLFeat extractor and COLMAP CPU matcher; COLMAP notes the CPU and GPU paths differ |
| S6 | SiftGPU homepage as archived on 2015-02-06: <http://web.archive.org/web/20150206001318/http://cs.unc.edu:80/~ccwu/siftgpu/>. Same text in the 2015-05-05 snapshot. The live page <https://cs.unc.edu/~ccwu/siftgpu/> returns 404 (2026-10-25) | Author and affiliation; latest release SiftGPU-V400; "For commercial licensing, please contact Peter Liao (liaopb@unc.edu, 919-966-3929)" |
| S7 | GitHub mirror of SiftGPU 0.5.400: <https://github.com/pitzer/SiftGPU> (`license.txt`, `History.txt`) — a secondary source, used for comparison only | The 0.5.400 distribution carries the same license text as S1 |
| S8 | GitHub history of `src/thirdparty/SiftGPU` (8 commits after the 2023 move from `src/lib/SiftGPU`, latest `ce177c5597`, 2026-06-22). Line comparison with S7: 12–769 changed lines per file in 10 sampled files | COLMAP contributors modified the imported code; COLMAP's `CONTRIBUTING.md` has no contributor license agreement |
| S9 | `licenses/debian/*.copyright` in the bundle (Debian copyright files of the exact Ubuntu 26.04 packages; versions in `COMPONENTS.tsv`) | License of each bundled library, file by file |
| S10 | `readelf -d` / `nm -D` of `bin/colmap` and `lib/*` in the bundle | What links to what, and which GPL-module symbols are present |
| S11 | `licenses/debian/libcudart12.copyright` (CUDA Toolkit 12.4 EULA as packaged by Ubuntu), §1.1.1, §1.1.2, §1.2, §2.6 Attachment A | `libcudart.so` is distributable under conditions |
| S12 | D. Lowe, SIFT page: <https://www.cs.ubc.ca/~lowe/keypoints/> | "There was previously a US patent on SIFT held by the University of British Columbia, which expired as of March 7, 2020." |
| S13 | COLMAP `doc/license.rst` and `COPYING.txt` at `be5e291` | COLMAP itself is BSD-3-Clause (ETH Zurich and UNC Chapel Hill), and "Building COLMAP with these dependencies may affect the resulting COLMAP license" |
| S14 | GitHub repository license metadata (API, 2026-10-25): Shiaoming/ALIKED BSD-3-Clause; cvg/LightGlue Apache-2.0 (its README: "The pre-trained weights of LightGlue and the code ... are released under the Apache-2.0 license", with SuperPoint excepted); davnords/LoMa MIT; davnords/storage MIT; Parskatt/DeDoDe MIT; microsoft/onnxruntime MIT | Starting point for option B2 only; not a clearance of model weights (§7.2) |

## 3. SiftGPU

### 3.1 Exact license text (S1)

```
////////////////////////////////////////////////////////////////////////////
//
//  Copyright (c) 2007 University of North Carolina at Chapel Hill
//  All Rights Reserved
//
//  Permission to use, copy, modify and distribute this software and its
//  documentation for educational, research and non-profit purposes, without
//  fee, and without a written agreement is hereby granted, provided that the
//  above copyright notice and the following paragraph appear in all copies.
//
//  The University of North Carolina at Chapel Hill make no representations
//  about the suitability of this software for any purpose. It is provided
//  'as is' without express or implied warranty.
//
//  Please send BUG REPORTS to ccwu@cs.unc.edu
//
////////////////////////////////////////////////////////////////////////////
```

### 3.2 Provenance

- **Original work:** SiftGPU by Changchang Wu, University of North Carolina at Chapel Hill. Last public release
  SiftGPU-V400 / 0.5.400 (S6, S7).
- **Named copyright holder:** "University of North Carolina at Chapel Hill" (S1, S2). The author is named
  separately, as "Author". Whether the author holds any rights, or whether UNC holds all of them, is not stated
  **[HOLDER]**.
- **Commercial-licensing contact (historical):** the 2015 homepage names Peter Liao at UNC (S6). The page is gone.
  Whether this person or office still handles it, and whether UNC still offers such licenses, is unknown
  **[HOLDER]**.
- **Modifications in COLMAP:** COLMAP's copy is derived from the original and modified by COLMAP contributors over
  the years. Examples: CUDA texture objects (2024), device selection (2026), formatting (S8). The modifications carry
  no separate license header. Whether they are under COLMAP's BSD license, and whether they matter for licensing,
  is unclear **[LEGAL]**. They do not remove the original holder's rights in the underlying code.
- **The SIFT algorithm patent** (US 6,711,293, UBC) expired on 2020-03-07 (S12). The remaining question is copyright
  in the SiftGPU code, not the algorithm.

### 3.3 What the license text does and does not say

| Activity | Text of S1 | Assessment |
|---|---|---|
| Commercial use (running it in a business, for paid work) | Permission covers "educational, research and non-profit purposes" | Not granted by the license. Whether a particular use falls inside "research" or "non-profit" is interpretation **[LEGAL]** |
| Distributing binaries | "copy ... and distribute this software" is permitted for those purposes, "without fee", with the notice in all copies | Allowed for the named purposes with the notice. Distribution as part of a commercial offering is not granted |
| Modification | "modify" permitted for the same purposes | Same purpose limit |
| Use from a separate program (ReconFrame running the `colmap` executable) | Not addressed | The restriction attaches to the use and distribution of SiftGPU itself. Running it through another program does not obviously change the purpose test **[LEGAL]** |
| Part of a paid product | "without fee" and the purpose limit | No permission in the text. A separate agreement would be needed, or the code must be absent **[HOLDER]** **[LEGAL]** |
| Free product made by a company | Purpose limit only | Unclear: "non-profit purposes" versus a commercial entity distributing at no charge **[LEGAL]** |

## 4. What is actually in the built COLMAP

### 4.1 Code compiled into `bin/colmap`

| Component | Origin | License | Note |
|---|---|---|---|
| COLMAP 4.2.0 | ETH Zurich and UNC Chapel Hill | BSD-3-Clause (S13) | |
| SiftGPU (13 objects incl. CUDA) | UNC Chapel Hill / C. Wu, modified by COLMAP | Custom non-profit license (§3) | Always built with CUDA |
| VLFeat (CPU SIFT) | A. Vedaldi, B. Fulkerson, VLFeat Team | BSD-2-Clause | Used when `use_gpu=0` |
| PoissonRecon | M. Kazhdan, M. Bolitho | BSD-3-Clause style | Linked; ReconFrame does not use meshing |
| PoseLib | V. Larsson | BSD-3-Clause | FetchContent, hash-pinned by COLMAP |
| faiss | Meta (Facebook) | MIT | FetchContent, hash-pinned by COLMAP |
| LSD (AGPL) | — | — | **Not built** (`LSD_ENABLED=OFF`) |
| CUDA device code, CUDA runtime static parts | NVIDIA | CUDA EULA | `nvcc` output; dynamic `libcudart.so.12` below |

### 4.2 Dynamically linked libraries shipped in `lib/` (41)

These licenses are taken from the Debian copyright files (S9), checked against what the library files contain.
Debian lists GPL for some packages only for packaging files, tools or contrib code that is **not** in the library;
those lines are marked "not in library".

| Library | Package (Ubuntu 26.04) | License of the shipped library | GPL relevance |
|---|---|---|---|
| `libcholmod.so.5` | libcholmod5 1:7.12.2 | LGPL-2.1+ (Core, Cholesky, Partition…) **plus GPL-2+ modules Supernodal, MatrixOps, Modify** | **GPL code present:** at least 32 exported functions of these modules (`cholmod_[l_]super_symbolic/numeric/lsolve/ltsolve`, `updown`, `rowadd`, `rowdel`, `ssmult`, `sdmult`, `submatrix`, `horzcat`, `vertcat`, `scale`, `drop`, `norm_dense`, `norm_sparse`). COLMAP calls `cholmod_analyze/factorize/solve`, which can use the supernodal path |
| `libspqr.so.4` | libspqr4 1:7.12.2 | **GPL-2+** (SPQR) | **GPL code present.** Needed by `libceres.so.4` (`SuiteSparseQR` symbol) |
| `libjbig.so.0` | libjbig0 | **GPL-2+** (JBIG-KIT) | **GPL code present.** Needed by `libtiff.so.6` |
| `libamd`, `libcamd`, `libcolamd`, `libccolamd`, `libsuitesparseconfig` | SuiteSparse 7.12.2 | LGPL-2.1+ or BSD-3 per module | LGPL: replaceable shared libraries satisfy it |
| `libceres.so.4` | libceres4t64 2.2.0 | BSD-3-Clause | |
| `libglog`, `libgflags` | glog 0.6.0, gflags 2.2.2 | BSD-3-Clause | |
| `libunwind.so.8` | libunwind8 1.8.3 | MIT (Expat) | Debian's GPL-2+ is `debian/*`, not in the library |
| `libmetis.so.5` | libmetis5 5.1.0 | Apache-2.0 | |
| `libopenblas`, `libblas`, `liblapack` | libopenblas0-pthread 0.3.32 | BSD-3-Clause | |
| `libgfortran.so.5`, `libgomp.so.1` | GCC 16 runtime | GPL-3.0+ **with GCC Runtime Library Exception 3.1** | Exception permits distribution with non-GPL programs |
| `libOpenImageIO`, `libOpenImageIO_Util` | built from OIIO 2.5.19.1 | Apache-2.0 | |
| `libOpenEXR*`, `libIex`, `libIlmThread`, `libImath` | OpenEXR / Imath 3.1 | BSD-3-Clause | |
| `libtiff.so.6` | libtiff6 4.7.0 | libtiff license (BSD-like) | Pulls in JBIG-KIT (above) |
| `libjpeg.so.8` | libjpeg-turbo8 2.1.5 | IJG + BSD-3-Clause + zlib | |
| `libpng16.so.16` | libpng16-16t64 1.6.57 | libpng license | GPL lines in Debian: contrib/`debian/*`, not in library |
| `libwebp`, `libwebpdemux`, `libsharpyuv` | libwebp 1.5 | BSD-3-Clause | |
| `libLerc.so.4` | liblerc4 | Apache-2.0 | |
| `libdeflate.so.0` | libdeflate0 | MIT | |
| `libzstd.so.1` | libzstd1 | BSD-3-Clause **or** GPL-2 (choice) | BSD-3 can be chosen |
| `liblzma.so.5` | liblzma5 5.8.3 | 0BSD | GPL-2+ applies to scripts and the tools' helper `lib/` directory, not to liblzma (interpretation of the Debian file; low risk) |
| `libz.so.1` | zlib1g 1.3.1 | Zlib | |
| `libsqlite3.so.0` | libsqlite3-0 3.46.1 | Public domain | GPL line is `debian/*` |
| `libboost_program_options`, `libboost_thread` | Boost 1.90 | BSL-1.0 | |
| `libGLEW.so.2.2` | libglew2.2 | BSD-3-Clause / MIT (Mesa, Khronos) | GPL lines: `debian/*`, `auto/bin/*`, not in library |
| `libcudart.so.12` | libcudart12 12.4.127 | NVIDIA CUDA Toolkit EULA, distributable component (Attachment A) | GPL lines concern cuda-gdb files, not cudart. See §5.3 |

**Not shipped:** NVIDIA driver, glibc, `libstdc++`, `libgcc_s`, and the OpenGL/X11 client libraries (taken from the
user's system).

## 5. Obligations and conflicts

### 5.1 GPL (JBIG-KIT, SPQR, CHOLMOD GPL modules)

- **GPL does not forbid charging money.** It requires that whoever distributes the covered binaries:
  - provide the complete corresponding source (or a valid written offer);
  - pass on the GPL text;
  - not add further restrictions on recipients.
- **For the libraries themselves:** shipping the Ubuntu-built `.so` files means providing the matching Ubuntu source
  packages (the exact versions are in `licenses/build-image-packages.tsv`).
- **Whether `bin/colmap` becomes GPL-covered:** it links these libraries dynamically (directly for CHOLMOD, through
  Ceres for SPQR, through libtiff for JBIG). The FSF treats dynamic linking as forming a combined work; this is not
  settled for every jurisdiction **[LEGAL]**. If it is a combined work, COLMAP's BSD code is compatible with GPL, but
  the whole distribution must follow GPL terms.
- **ReconFrame:** it runs `colmap` as a separate process through its command line and exchanges files. This is
  usually treated as aggregation of separate programs. A lawyer should confirm it for ReconFrame's packaging, where
  both are installed together and ReconFrame discovers COLMAP automatically **[LEGAL]**.

### 5.2 SiftGPU versus GPL

If `bin/colmap` is a GPL-covered combined work (§5.1), the work also contains SiftGPU under a non-profit-only
license. GPL-2.0 §6 forbids imposing further restrictions. Whether a distributor can lawfully distribute such a
combination at all, even non-commercially, is a question for counsel **[LEGAL]**. Removing either side resolves it:
the GPL parts (§7.4) or SiftGPU (§7.2).

### 5.3 CUDA runtime

- **Distribution grant** (EULA §1.1.1(3), §1.1.2): `libcudart.so` may be distributed in object form as part of an
  application that:
  - has material additional functionality;
  - is the only one accessing it;
  - is distributed on terms consistent with the EULA.
- **§1.2.5:** the SDK must not be used in a way that makes it subject to an open-source license that requires
  source disclosure, derivative-work licensing or free redistribution.
- **Interaction with GPL:** together with GPL-covered libraries in one executable, it needs review **[LEGAL]**. A
  common mitigation is to build without GPL parts (§7.4).
- **The driver** (`libcuda.so.1`) is never shipped.

### 5.4 Notices

All permissive licenses require reproducing their notices. The bundle's `licenses/` directory already contains them.
A release must also show them in user-facing documentation (for example an "About / Third-party licenses" page)
**[action]**.

## 6. Component table — confirmed restrictions and required actions

| Component | Exact license | Confirmed restriction | Required action for commercial distribution |
|---|---|---|---|
| SiftGPU (in `bin/colmap`) | UNC non-profit license (S1) | Grant limited to educational, research, non-profit purposes, without fee | Obtain written permission or a commercial license (A), or remove it from the build (B) |
| COLMAP 4.2.0 | BSD-3-Clause | Notice; no endorsement using ETH/UNC names | Include notice |
| VLFeat, PoissonRecon, PoseLib | BSD-2/BSD-3 | Notice | Include notice |
| faiss | MIT | Notice | Include notice |
| OpenImageIO 2.5.19.1, METIS, LERC | Apache-2.0 | Notice; NOTICE file if any | Include license/notice |
| JBIG-KIT (`libjbig`) | GPL-2.0-or-later | Copyleft obligations | Provide source (Ubuntu source package) and GPL text, or build libtiff without JBIG |
| SuiteSparseQR (`libspqr`) | GPL-2.0-or-later | Copyleft obligations | Provide source and GPL text, or build Ceres without SuiteSparseQR |
| CHOLMOD GPL modules (in `libcholmod`) | GPL-2.0-or-later (modules), rest LGPL-2.1+ | Copyleft obligations | Provide source and GPL text, or build CHOLMOD without GPL modules |
| Other SuiteSparse modules | LGPL-2.1+ / BSD-3 | LGPL: allow replacement, provide source of the library | Keep as shared libraries; provide source |
| `libgomp`, `libgfortran` | GPL-3.0+ with GCC Runtime Library Exception 3.1 | None beyond notices under the exception | Include notice |
| CUDA runtime `libcudart.so.12` | NVIDIA CUDA EULA (12.4) | Distribution conditions §1.1.2; §1.2.5 open-source interaction | Comply with EULA; resolve §5.3 **[LEGAL]** |
| Other bundled libraries (§4.2) | Permissive (BSD/MIT/Zlib/libpng/libtiff/BSL/0BSD/public domain) | Notices | Include notices |
| ReconFrame-owned source | MIT | Preserve copyright and permission notice | Include the root `LICENSE` |

## 7. Options

### 7.1 A — permission or a commercial license for SiftGPU

- **Who:** UNC Chapel Hill is the named copyright holder. In 2015 commercial licensing was routed to a UNC contact
  (S6). The current responsible office must be identified **[HOLDER]**. The author can be informed, but the license
  does not show that he can grant rights on his own.
- **What to ask:** permission to use and distribute SiftGPU, as modified in COLMAP 4.2.0, in object form inside a
  COLMAP executable bundled with a commercial product; also commercial use by its customers. Draft:
  a permission-request draft was prepared separately but has not been sent.
- **Effect:** no technical change; validated presets stay as they are. Fees and terms are unknown.
- **Leaves open:** the GPL obligations (§5.1) and the GPL/SiftGPU and GPL/CUDA questions (§5.2, §5.3), unless the
  GPL parts are also removed (§7.4).

### 7.2 B — replace SiftGPU

What COLMAP 4.2.0 offers (S3, S5, `src/colmap/feature/types.h`):

- **Extractor types:** `SIFT`, `ALIKED_N16ROT`, `ALIKED_N32`, `LOMA_B`, `LOMA_B128`.
- **Matcher types:** `SIFT_BRUTEFORCE`, `SIFT_LIGHTGLUE`, `ALIKED_BRUTEFORCE`, `ALIKED_LIGHTGLUE`, `LOMA_*`.
- **`SIFT` extraction:**
  - with `use_gpu=1` it uses SiftGPU;
  - with `use_gpu=0` it uses COLMAP's CPU extractor on VLFeat (BSD-2), or the covariant VLFeat extractor when affine
    shape or domain-size pooling is requested.
- **`SIFT_BRUTEFORCE` matching:**
  - with `use_gpu=1` it uses SiftGPU's `SiftMatchGPU`;
  - with `use_gpu=0` it uses COLMAP's CPU matcher (Eigen brute force or a faiss index, MIT).
- **`SIFT_LIGHTGLUE` and the ALIKED/LoMa types** need ONNX Runtime (`ONNX_ENABLED`) and downloaded model files
  (`src/colmap/feature/resources.h`).

#### B1 — CPU SIFT, with SiftGPU removed from the build (recommended to evaluate first)

- **Build.** CUDA PatchMatch requires `CUDA_ENABLED=ON`, which always builds SiftGPU (S3). Removing it requires a
  local patch to COLMAP's build files: do not add `src/thirdparty/SiftGPU` and do not link `colmap_sift_gpu` while
  keeping CUDA for MVS. `COLMAP_GPU_ENABLED` must not be defined, so that `use_gpu=1` for SIFT returns no extractor
  (an error, not a silent fallback). The OpenGL/GLEW dependency would probably disappear too (to be confirmed by a
  build). COLMAP's BSD license permits the patch. It is a maintained divergence from upstream.
- **ReconFrame impact (from the code, not measured):**
  - `feature_extraction.use_gpu` and `matching.use_gpu` already exist in the configuration and default to `true`.
    Fast and Quality would need new preset versions with both `false`.
  - The method stays `SIFT`. ReconFrame only accepts `SIFT`, so the validation needs no change.
  - `reconframe check-colmap` currently proves CUDA through GPU SIFT. It would need to prove CUDA through a minimal
    PatchMatch instead.
  - The PatchMatch preflight and the "built without CUDA" start guard still apply.
- **Results and speed.** COLMAP's own source notes that the VLFeat CPU extractor selects orientations differently
  from SiftGPU (`sift.cc`, comment at line 253) and that the grey conversion differs (line 692). Feature sets will
  differ. CPU extraction and matching are expected to be slower; how much is unknown.
  - Both presets need a new benchmark against the existing accepted runs before release.
  - No benchmark was run for this assessment.
- **Licensing effect:** removes the field-of-use restriction. GPL obligations (§5.1) remain unless §7.4 is also done.

#### B2 — learned features (ALIKED, LightGlue, LoMa) through ONNX

- **Not a drop-in replacement:**
  - ReconFrame accepts only `SIFT`;
  - the presets, matching strategy and validation were all built and accepted for SIFT;
  - the pipeline would have to be re-designed and re-validated.
- **Licenses:**
  - the upstream code repositories are permissive (S14): ALIKED BSD-3-Clause, LightGlue Apache-2.0 (weights
    included per its README), LoMa/DeDoDe MIT;
  - ONNX Runtime is MIT.
- **Not established:**
  - the license of the converted ONNX files that COLMAP downloads from its own release page and from
    `davnords/storage`;
  - any terms attached to the training data;
  - ReconFrame needs CUDA PatchMatch, so its COLMAP is built with `CUDA_ENABLED=ON` and therefore with SiftGPU
    (S3), whether or not ONNX is enabled. B2 alone does not remove SiftGPU from the binary.
- **Conclusion:** larger effort. Only worth it if wanted for quality reasons, not as a licensing fix.

### 7.3 C — user-installed COLMAP

- **What ReconFrame ships:** no COLMAP (the v0.1 bundle without `-colmap` already works this way). The user installs
  a CUDA COLMAP from a source of their choice, and ReconFrame discovers it.
- **What it changes:** ReconFrame then does not distribute SiftGPU, the GPL libraries or the CUDA runtime. The
  distribution obligations of §5 fall away for ReconFrame.
- **What it does not change:** the user is still bound by SiftGPU's license when running a CUDA COLMAP, so a
  commercial user would still need to clear SiftGPU or use the CPU path. Documentation must say so plainly; it must
  not imply that a self-installed COLMAP is free of restrictions.
- **Practical cost:** setup burden for users (COLMAP + CUDA builds are hard to obtain on Linux), and support
  variance.
- **Whether ReconFrame may automate the download** of a third-party COLMAP build (redistribution by proxy) is a
  separate question **[LEGAL]**.

### 7.4 Removing the GPL parts (independent of A/B/C)

| GPL part | How to remove | Effect to check |
|---|---|---|
| JBIG-KIT | Build libtiff without JBIG (`-Djbig=OFF`), or build OpenImageIO without TIFF if TIFF input is not needed | JBIG-compressed TIFF support only |
| SuiteSparseQR | Build Ceres without SuiteSparseQR | Ceres solver options that use QR; COLMAP's bundle adjustment uses Cholesky/Schur solvers (to be confirmed) |
| CHOLMOD GPL modules | Build SuiteSparse with its GPL modules disabled | Supernodal factorisation is unavailable; CHOLMOD falls back to simplicial factorisation, which can be slower for large problems. Needs a benchmark |

This requires building SuiteSparse, Ceres and libtiff from source in the COLMAP build image. It is a change to the
dependency build, not to COLMAP's algorithms. Results must be re-checked.

## 8. Questions for legal confirmation and for the copyright holder

1. **[HOLDER]** Who holds the copyright in SiftGPU today, and who can grant a commercial license?
   - Is it UNC Chapel Hill alone, and if so, through which office?
   - Does Changchang Wu hold any rights?
2. **[HOLDER]** Does UNC still offer commercial licenses for SiftGPU (as the 2015 homepage stated), and on what
   terms?
3. **[HOLDER]** Would a license cover the version modified in COLMAP 4.2.0, including COLMAP contributors' changes
   (S8)?
4. **[LEGAL]** Does running the `colmap` executable from ReconFrame make ReconFrame a combined work with COLMAP, for
   GPL and for the SiftGPU license? Consider that the two are packaged and installed together.
5. **[LEGAL]** Does dynamic linking against GPL-2+ `libspqr`, `libjbig` and GPL modules in `libcholmod` make
   `bin/colmap` a GPL-covered work in the target jurisdictions?
6. **[LEGAL]** If yes, can a binary that also contains SiftGPU (non-profit-only) be distributed at all (GPL-2.0 §6)?
7. **[LEGAL]** Is distributing `libcudart.so.12` together with GPL-covered libraries compatible with CUDA EULA
   §1.2.5?
8. **[LEGAL]** What do "research" and "non-profit purposes" cover? For example: a company's free product, or
   internal R&D use by a commercial user.
9. **[LEGAL]** Option C: what notice duties does ReconFrame have toward users who install COLMAP themselves, and is
   an automated download of a third-party COLMAP build acceptable?
10. **Resolved:** ReconFrame-owned source uses the MIT License, Copyright (c) 2026 Adam Gazdiev. This does not resolve
    any third-party licensing question above.

## 9. Recommended next steps

1. **Include** ReconFrame's MIT license in source and application-only packages.
2. **Hold** any public or commercial distribution of the `-colmap` bundle until §8.1–8.7 are answered. Internal and
   research use continues.
3. **In parallel:**
   - send the SiftGPU request (A) once reviewed;
   - estimate B1 with a time-boxed experiment: a COLMAP build patch without SiftGPU, CPU SIFT presets, and a
     benchmark against the accepted Fast/Quality runs;
   - estimate §7.4 (GPL-free dependency build).
4. **Choose:** A + §7.4 (no quality change, depends on UNC), or B1 + §7.4 (self-contained, needs re-validation),
   with C as the fallback.
