# 20 — Open-Source Stackers Research: full cross-app matrix (2026-11-06)

Research phủ hết hệ sinh thái stacker mã nguồn mở để đối chiếu với AstroStack.
Wave 2 (8 app, synopsis `reports/research_20261106/10_apps_synthesis.md`) + Wave 3 (7 app
sâu hơn, báo cáo đầy đủ tại `D:\tapcode\research\astro-stackers\_reports\*.md`).

| App | Ngôn ngữ | License | Wave | Báo cáo chi tiết |
|---|---|---|---|---|
| Siril | C/GTK4 | GPL-3.0 | 2+3 | `_reports/siril.md` |
| DeepSkyStacker | C++ | BSD-3-Clause | 2+3 | `_reports/dss.md` |
| ASTAP | Pascal | MPL-2.0 | 2+3 | `_reports/astap.md` |
| OpenSkyStacker | C++/Qt | MIT | 2+3 | `_reports/openskystacker.md` |
| AstraLite | Rust | MIT | 3 | `_reports/astralite.md` |
| Nightlight | Go | GPL-3.0 | 3 | `_reports/nightlight.md` |
| SerStacker | C++/OpenCV | CC0 (public domain) | 3 | `_reports/serstacker.md` |
| OriginStack | Python+Rust | GPL-3.0 ≥2.11 | 2 | digest `08_originstack_modern.md` |
| dwarf3 | Python | MIT | 2 | digest `08_` |
| HoshinoWeaver | Python+C++/CUDA | MPL-2.0 | 2 | digest `09_hoshino_oss_seestar.md` |
| seestar_alp | Python | GPL-3.0 | 2 | digest `09_` |

Clones read-only (không git-add): `D:\tapcode\research\astro-stackers\{siril,DSS,OpenSkyStacker,astra_lite,nightlight,ASTAP,SerStacker}`

## So sánh năng lực cốt lõi

### 1. Phát hiện sao
| App | Cơ chế | Chi tiết |
|---|---|---|
| Siril | threshold + **PSF fit Moffat/Gaussian 8 tham số LM** | `algos/star_finder.c:172`; threshold median+5σ·bgnoise (line 199); blur σ=2, local-max box r=5; **mọi sao đều verify bằng PSF fit** → sub-pixel pos + FWHM + flux |
| DSS | threshold + circularity | `RegisterCore.cpp:255`; auto-threshold lặp hội tụ 65% → sàn 0.05%, target 80/65 sao (`RegisterEngine.cpp:403-613`); quality = circularity-weighted top-100 |
| ASTAP | threshold động 4 mức + HFD annulus-MAD | `unit_star_align.pas:1365`; vùng đánh dấu 3×HFD chống detect lặp |
| OpenSkyStacker | trừ background nhân tạo + flooding | `stardetector.cpp:108`; downsample 1/8 + medianBlur 5 + Gauss 31; threshold stddev×20×1.5; deblend waterfall |
| AstraLite | second-difference median | `stars.rs:112-246`; flood-fill + centroid, top 500, FWHM/ovality |
| Nightlight | location+15σ + bad-pixel guard | `findstars.go:59-100`; HFR = Σ(d·v)/Σv; inner/outer ratio >1.4 |
| SerStacker | — (flow/feature-based) | không dùng star detect trong planetary preset |

### 2. Matching & transform
| App | Matching | Transform | Warp |
|---|---|---|
| Siril | similar-triangles Michael Richmond + vote (`atpmatch.c:430`); OpenCV RANSAC (`opencv.cpp:395`) | shift/similarity/affine/homography, reproj 3px, inlier ratio | `warpPerspective` BORDER_TRANSPARENT; nearest/bilinear/cubic/area/**Lanczos4**; clamp chống ringing |
| DSS | voting grid + **LargeTriangle** (tol 2px) + Triangle-hashing (0.002/0.9); sigma-clip residual loại false match (`MatchingStars.cpp:714`) | **least-squares tự nâng bậc** LINEAR→BILINEAR→BISQUARED→BICUBIC theo ≥25/≥40 cặp | **scatter thuận + trọng số bilinear** (không resample) + drizzle oversampling; AVX2 |
| ASTAP | **quad-hash**: 4 sao, 6 khoảng cách chuẩn hóa | affine LSQ Givens QR + clip/refit 20px + sanity scale 0.9–1.1, skew <0.04 | inverse mapping bilinear, **fused vào lúc cộng dồn** |
| OpenSkyStacker | FOCAS triangle-space b/a<0.9, TOL=0.002 | affine HFTI least-squares + 3σ clip | `cv::warpAffine` INTER_LINEAR |
| AstraLite | triangle + histogram góc quay 1° + median offset | translation+rotation 3 DOF (không scale) | inverse bilinear **fixed-point i64 (CRD_DIV=256)** |
| Nightlight | tam giác 20 sao + KD-tree 3D | affine 6 tham số + **Nelder-Mead RMS min**; residual>1px bỏ frame | bilinear, ngoài biên = NaN |
| SerStacker | **phase-correlate subpixel → feature → ECC → ECCFlow dense** | TRANSLATION/EUCLIDEAN/SCALED/AFFINE/HOMOGRAPHY/EPIPOLAR_DEROTATION | remap + accumulate |

### 3. Combine
| App | Methods | Weighting |
|---|---|---|
| Siril | sum/mean(rejection)/median/min/max/MPP (`stacking.c:70`) | noise, nbstars, wFWHM, nbstack, **PSF-SNR** (flux ratio matched stars/noise) |
| DSS | Average, Median, Maximum, SigmaClip, MedianSigmaClip, **AutoAdaptive (Stetson w=σ²/(σ²+(x−µ)²))**, **EntropyAvg**, FastAvg (`DSSCommon.h:65-75`) | không có weighting theo SNR/exposure |
| ASTAP | Average + sigma-clip 2-pass one-pass variance `S2/W−m²` (`unit_threaded_stacking_mean_and_variance.pas:132`) | `calc_weightF` = exposure/egain ratio + pedestal |
| OpenSkyStacker | **chỉ mean thuần** | bằng nhau |
| AstraLite | Average sum i32 + coverage | — |
| Nightlight | median/mean/sigma-clip/winsorized(1.134)/MAD(1.4826)/linear-fit; **auto theo N**: ≥25→fit, ≥15→winsor, ≥6→sigma (`stack.go:33-918`) | exposure / inverse noise / inverse HFR; bỏ qua NaN |
| SerStacker | weighted average online acc+=(I−A)·w/W; **Laplacian-pyramid focus stack 8 mức**; Bayer drizzle footprint-based | per-pixel weights |

### 4. Normalization & rejection
| App | Normalization | Rejection |
|---|---|---|
| Siril | additive/multiplicative ± scaling; **IKSS**; **overlap normalization** giải hệ phương trình ghép nối (`normalization.c:666`) | 7 loại: percentile, sigma, MAD, sigmedian, **winsorized (1.134)**, **linear-fit** (bắt vệt satellite), **GESDT (Grubbs)**; **rejection maps** xuất FITS |
| DSS | background calibration per-channel Offset/Linear/Rational (`BackgroundCalibration.cpp:247`); dark optimization κ=2×5it | hot pixel >4× neighbors; cosmetic median/Gaussian; **không rejection map** |
| ASTAP | — | frame-level `nrstars/hfd²` + `inverse_erf`; hot pixel từ detect; pixel sigma-clip |
| OpenSkyStacker | masters mean, flat mean=1 | chỉ bỏ frame không align được |
| AstraLite | dark scale theo mean diff; flat theo offset | **AverageOfSlidingMedians**: ring buffer 5 frame, median5 trượt **O(1)** anti-track (`image_stacker.rs:300-344`); quality gate FWHM/ovality/CCD temp |
| Nightlight | robust **Qn sampled** (2.21914) + IKSS (`stats.go:436-566`) | hot/cold pixel map; satellite/cosmic bị sigma-clip khi stack; frame-level minStars/residual |
| SerStacker | — | chỉ ở alignment (phase score, ECC rho, blacklist) |

### 5. Background & stretch
| App | Background | Stretch/display |
|---|---|---|
| Siril | sample patch median + **RBF thin-plate spline** hoặc polynomial 1–4 (`background_extraction.c`); **gradient descent tới chỗ tối nhất** (line 656); engine AI residual-masking | **MTF**: `y=(m−1)xp/((2m−1)xp−m)` (`filters/mtf.c:126`); asinh luminance BT.709 + gain |
| DSS | **chỉ cân bằng nền toàn cục, không gradient removal không gian** | MTF PixInsight-style STF (median+MAD); asinh + rgbblend |
| ASTAP | không gradient 2D auto; manual 1D giữa 2 điểm | LUT **asinh** `arcsinh(x·s)/arcsinh(s)` luminance-only giữ ratio RGB |
| OpenSkyStacker | chỉ generateSkyBackground cho detection | preview chia max |
| AstraLite | fit mặt phẳng trên cell medians, chỉ cho preview | linear percentile levels + gamma |
| Nightlight | lưới che sao HFR×4, trimmed median, smooth, trừ bilinear (`background.go:68-105`) | auto-stretch lặp dò gamma 1–5 bước 0.01 |
| SerStacker | — | — |

### 6. Deconvolution / star recovery
- **Siril**: Richardson-Lucy (GD/multiplicative), Wiener, Split Bregman, blind deconvolution (phase retrieval); denoise DA3D/NlBayes (`filters/deconvolution/`).
- **DSS**: không có; gần nhất = star mask, DeBloom, comet stacking xóa sao.
- **SerStacker**: FFT autosharp deblur (FFT_AUTOSHARP.md).
- **Nightlight**: unsharp mask.
- ASTAP / OpenSkyStacker / AstraLite: không.

### 7. Performance đáng học
- ASTAP: sparse sampling (`stepsize≈height/71`) → background/noise O(1); warp fused vào accumulate; thread theo row.
- AstraLite: fixed-point bilinear, u16 buffer, rayon row-parallel, quickselect thay sort, median trượt O(1), preview block NxN const-generic, TIFF streaming.
- DSS: AVX2+OpenMP sâu.
- Nightlight: Go thuần + AVX2; randomized batching vượt RAM (`stackbatches.go:121`).
- SerStacker: phase-correlate + ECC + ECCFlow (dense flow) cho drift không sao; epipolar derotation cho Jovian/Saturn; turbulent-flow compensation.

## Bản đồ "ăn cắp" có chọn lọc cho AstroStack

Đã có ở AstroStack: sigma-clip, winsorized (1.134), GESD, linear-fit rejection, opt_wmean, MTF/asinh/sRGB, drizzle, GPU CuPy, adaptive backend, hierarchical registration, star-recovery color-coherent.

**Nên vay (xếp theo độ ưu tiên):**
1. **Plate-solve/WCS bootstrap** — ASTAP quad+hash + affine LSQ, hoặc shell-out ASTAP; mở khóa Gaia arcsec verification (đang là câu hỏi mở của S5) — đã có khuyến nghị từ Wave 2.
2. **Siril overlap normalization** (`normalization.c:666`) — giải hệ phương trình ghép nối giữa các frame; hiện AstroStack normalization per-frame độc lập.
3. **Siril gradient-descent background sampling** — chọn sample chỗ tối nhất thay vì lưới đều (giảm rủi ro overlap sao).
4. **Siril rejection maps** (đã có rejection-map-as-FITS trong AstroStack — đối chiếu format).
5. **Siril Lanczos4 warp option** — hiện có bilinear/cubic; thêm option.
6. **DSS entropy average + AutoAdaptive (Stetson)** — bổ sung family combine (BSD — có thể port code có attribution).
7. **DSS auto-threshold lặp + reference = chất lượng cao nhất** — cải thiện robust.
8. **Nightlight Qn estimator (sampled)** — robust scale ít nhạy MAD.
9. **AstraLite sliding-median O(1) anti-track** — bổ sung kênh loại vệt satellite rẻ (hiện dùng sigma-clip/linear-fit).
10. **SerStacker phase-correlate+ECC fallback** — cho frame drift không có sao (vùng trống) khi star-match fail.
11. **HoshinoWeaver YAML DAG + Huber mean + fused rejection-accumulation** (Wave 2).
12. **OriginStack proper coadd ZO2017 + streaming FrameStore** (Wave 2) — tham khảo out-of-core.

## Rào cản license
- **GPL-3.0** (Siril, Nightlight, OriginStack ≥2.11, seestar_alp): chỉ học ý tưởng/thuật toán, **không copy code**.
- **BSD-3** (DSS), **MIT** (OpenSkyStacker, AstraLite, dwarf3), **MPL-2.0** (ASTAP, HoshinoWeaver), **CC0** (SerStacker): port được có attribution.
- Kho thuật toán (toán học) không bị bản quyền; cẩn trọng với literal code copy từ GPL.

## Files
- Reports: `D:\tapcode\research\astro-stackers\_reports\{siril,dss,openskystacker,astralite,nightlight,astap,serstacker}.md`
- Wave 2 digests: `reports/research_20261106/{02_siril_algorithms,06_dss_algorithms,07_astap_algorithms,08_originstack_modern,09_hoshino_oss_seestar}.md`
- Synthesis Wave 2: `reports/research_20261106/10_apps_synthesis.md`
