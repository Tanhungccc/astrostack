---
tags: [module, thuat-toan]
aliases: [registration, Registration ladder]
cap-nhat: 2026-11-16
nguon: [src/astrostack/registration/pipeline.py, src/astrostack/registration/phase.py, src/astrostack/registration/lattice.py, src/astrostack/gpu/registration_gpu.py, src/astrostack/cfa.py, reports/research_20261106/48_research_card_star_support_arbitration.md]
---

# registration

> [!summary] Ý chính
> Registration là một **thang 4 nấc**: star RANSAC → lattice (chống fixed-pattern) → WCS bootstrap → phase correlation. Nấc thấp chỉ chạy khi nấc cao thất bại. **Ngoại lệ đã bịt (card 48, 2026-11-16):** nấc phase-translation thuần từng im lặng trả `(0,0)` (53/139 cặp thật trên NGC 7293 LP, 49/53 là `(0,0)` chính xác) — nay **star-support gate** chặn trên đường tiled (CPU+GPU), drizzle v2 **và fused device** (card 49 — probe 2 nấc, `REGGATE=PROBE|PROBE+SUPPORT`). Xem mục "Card 48/49" bên dưới.

## Thang 4 nấc

| Nấc | Thuật toán | File | Khi dùng |
|---|---|---|---|
| 1 | Tam giác sao + RANSAC affine | `star_alignment.py` | mặc định cho ảnh có sao |
| 2 | Star lattice + Huber translation | `lattice.py` | frame bị fixed-pattern noise (D8) |
| 3 | Quad-hash plate solve → WCS | `wcs_bootstrap.py`, `celestial/plate_solving/` | có catalog + seed RA/Dec |
| 4 | Phase correlation phân cấp | `phase.py` | last resort, translation-only |

## Phase correlation — chi tiết đáng nhớ

- `prepare_phase_image`: high-pass, zero-mean, **không clip percentile**. Đây là fix của root cause 2026-11-05: clip 0.5/99.5 làm phase trả `(0,0)` cho drift 60 px → master FWHM 41 px (mọi sao bị smear).
- Hann window khi ảnh đủ lớn (`_apply_hann_window`).
- Peak tinh chỉnh bằng parabolic, rồi DFT-upsample 1-D (`refine_subpixel_guizar_1d`).
- `estimate_pc_translation` có **ratio gate**: peak/secondary thấp → `PCRegistrationError("pc_ratio_below_gate")`.
- 4 lý do reject cố định: `pc_flat_field`, `pc_no_peak`, `pc_ratio_below_gate`, `pc_shift_out_of_bounds`.

## GPU batch

- `phase_translation_batch` (cuFFT) chạy batch **4 frame** (giữ nhiều mảng complex full-size).
- `prepare_registration_luminance` làm cosmetic + superpixel **trên device** — đây là chỗ cắt được 1–2 s/frame.
- Hierarchical đã port sang GPU; parity F50 thật: **worst |Δ| 0.0001 px**.
- Speedup đo được: **2.1×** (CPU 0.353 vs GPU 0.167 s/frame) — chưa đạt gate ≥3× nên **chưa đổi default**.

## Lattice (D8) — đường đang được validate

- Bật bằng biến môi trường `ASTROSTACK_REG=lattice` (chưa phải default), chỉ khi `model=translation` và ≥20 frame.
- Đo trên Eagle 2026-11-10: phase trả `(0,0)` cho **475/475** frame trong khi dither thật p50 **43.7 px**.
- Lattice thay shift, cull frame không match; master 344 frame.
- **Nhưng PSF master vẫn giãn 1.53 px** (ref 0.90) và model flux 0.807 — xem [[Đo flux sao]]. Lattice sửa được dịch chuyển lớn, **chưa sửa được độ sắc**.
- Header từng ghi `REGMETH=PHASE` dù HISTORY từng frame ghi `method=LATTICE` → đã sửa 2026-11-11 để lấy method từ estimates.

## Card 48 (2026-11-16) — star support là trọng tài đã đo, gate chưa implement

Probe: `scripts/probe_registration_zerolag_20261116.py` (chỉ-đọc, dùng đúng chain sản xuất: `_read_image` → `convert_pattern_to_grbg` → `cosmetic_correction(sigma=8, warm_fraction=0)` → `grbg_green_superpixels`). **139 cặp / 10 lần chạy / 3 trường + 3 mức tol.**

| Lớp | n | `support(chosen)` | Chi tiết |
|---|---|---|---|
| consistent | 75 | **0.593–0.98** | residual khớp median 0.29 spx |
| contradicted | 53 | **0.000–0.011** | 49/53 là `(0,0)`; 36/53 qua nhánh `use_origin` (cfa.py:391-405); candidate tốt nhất ≥ 0.30; sai median 52.9 px, max **812.5 px** |
| no_reliable_translation | 11 | 0.000–0.058 | baseline dài: không hypothesis nào dịch chuyển khớp ≥ 0.30 (best 0.14–0.28) ⇒ cần model rotation hoặc **từ chối frame** |

**Margin 54×** (0.011 ↔ 0.593) ⇒ mọi `s_min ∈ 0.10…0.55` cho 53/53 bắt được, 0/75 báo nhầm; `s_min = 0.25` được chọn vì trùng `min_quality`/`registration_min_quality` sẵn có (`fits_stack.py:3238`, `:4621`, `:4840`).

Những gì **không** đủ làm trọng tài (đo trực tiếp, không suy luận):

- Biên độ zero-lag (`origin/global`): median **1.00** trên Helix **và** 1.00 trên các cặp consecutive đăng ký đúng ⇒ không phân biệt được. M45 0.03, NGC 7023 0.01 ⇒ failure thuộc về trường + baseline, không phải phổ quát.
- Nhánh `use_origin`: chỉ giải thích 68% ca hỏng; 17/53 có đỉnh toàn cục thực sự nằm ở zero-lag.
- So peak toàn cục với peak trong window: mù hoàn toàn với lớp surface-dominated.
- Candidate thắng trong 53 ca: `centroid_mode_shift` 31, `window_peak` 12, `star_map` 9, `global_peak` 1 ⇒ **không được** tin `star_map` một mình (đúng như phản đối "37.9 px trên field dày" từng ghi ở `fits_stack.py:3506-3519`); phải **chọn theo support**.
- Nhạy tol: phát hiện lỗi không đổi ở tol 1/2/3, nhưng *nhãn* lớp đổi (5 cặp rơi từ contradicted → no_reliable ở tol 1.0) ⇒ `s_ok = 0.30` chỉ có nghĩa kèm `tol = 2.0 spx`.

Gate **đã implement cùng ngày** (card 48 §12) và **bịt nốt lỗ fused bằng card 49** — `src/astrostack/registration/support.py` + 29 test `tests/test_registration_support.py`:

| Đường | Có gate? | `unreliable` ⇒ |
|---|---|---|
| tiled CPU (`--engine tiled`, model=translation) | **có** | **cull frame** (`_cull_unsupported_frames`); nếu mọi frame đều không đặt được → `StackError` có hướng dẫn |
| tiled GPU batch | **có** — cùng hàm, trên plane host mà `prepare_registration_luminance` đã download ⇒ parity do chia sẻ implementation, không do code thứ hai | như trên |
| drizzle v2 (`--drizzle-engine v2`) | **có** | **dừng run** bằng `StackError` (pre-pass không được bỏ frame khỏi list) |
| **fused device** (`--engine fused`) | **có** (card 49) — 2 nấc: probe block-mean s=2 (2.1 MB/frame) quyết định; frame nào probe không thông qua mới download plane native để chạy **đúng hàm gate của tiled** | **dừng run** bằng `StackError` (fused không được bỏ frame khỏi path list — resume/checkpoint sẽ lệch); `REPLAYED` khi nhận shift từ tiled cache |

| **RAM autopilot** (`integration/pipeline.py`, GUI + `cli_advanced stack`) | **có** (AP-1, `c08164f`) — nhưng **veto-only**: `support.measure_translation_support` cùng công thức + cùng `SupportGateParams`, chỉ áp cho **rung phase-correlation** (`metadata["pc"]` / `method=="dft"`), vì star rung đã có consensus gate riêng (inliers ≥ 6–10, residual ≤ 0.5 px) | **loại frame kèm lý do** (`reg_state=unreliable` vào report per-frame); star-poor ⇒ `unmeasured` + ghi "UNVERIFIED" trong `fallback_reasons`, không im lặng |

Provenance mới: `RegistrationEstimate.support/.reg_state`; `REGMETH=PHASE+SUPPORT` khi có override; HISTORY `REG nnnn support=0.957 state=override`; `REGGATE` = `PROBE` \| `PROBE+SUPPORT` \| `REPLAYED` \| `OFF` \| `NOT_APPLIED`; registration cache **v2** (support `null` → NaN, không phải 0.0); telemetry event `{"event":"registration_support", "route":"fused", …}`. Escape hatch: `ASTROSTACK_REG_GATE=off|warn` (mặc định `enforce`; `off` in đúng một notice lớn mỗi process).

Chứng minh end-to-end (bộ 4 frame GRBG tổng hợp có pattern tĩnh đủ mạnh làm phase sập về `(0,0)`): gate bật → `REGMETH=PHASE+SUPPORT`, 49 đỉnh sao, `star_integrity` ok (peak/sky 4.32); gate tắt → 0 đỉnh, peak/sky ~0 → bị chính gate card 47 từ chối. Shift phục hồi đúng tới 0.02 px, support 96–98%, residual 0.16–0.20 px.

**Kiểm chứng trên dữ liệu thật** (4 frame Helix LP stride 25, `--engine tiled --device cpu`): gate bật → `REGMETH=PHASE+SUPPORT`, peak/sky **8.97**, NaN 124 px; `ASTROSTACK_REG_GATE=off` → `PHASE`, peak/sky 7.82, NaN 4320 px. Gate sửa đúng hai ca `(0,0)`: `star_map (30.85,10.99)` support 79% residual 0.76 px, và `mode (17.37,−20.37)` support 77% residual 1.01 px. Đếm đỉnh **tăng** khi gate tắt (160 > 126) — chứng cứ `n_peaks` không dùng được làm thước chất lượng đăng ký.

**Card 49 — vì sao fused không được tự trả lời shift** (đo trên 77 cặp thật, 5 cấu hình field/stride; `reports/research_20261106/49_research_card_fused_probe_gate.md`): probe block-mean s=2 tol 4 px tách hai lớp **0.611…1.000 vs 0.000…0.052** (margin 12×), 0 nhầm trên 46 cặp đặt được, 0 lọt trên 31 cặp hỏng — nhưng *shift* nó chọn lệch tới 2.8 px (s=4: 5.5 px) so với native ⇒ probe chỉ được **quyết định**, không được **trả lời**. Striding (`plane[::s]`) bị bác: mất 72% centroid ở s=4, 97% ở s=8 → gate mù.

**Nghiệm thu thật của gate fused** (6 frame Helix LP stride 25, 3840×2160): fused-có-gate `REGGATE=PROBE+SUPPORT` peak/sky **9.02** \| fused `REG_GATE=off` 5.56 \| tiled 9.02. So master: **fused-on vs tiled median \|Δ\| 0.000 ADU, p99 0.00, corr 0.99999**; fused-off vs tiled median 22.1 ADU, corr 0.316. Bốn frame escalate tái hiện đáp số tiled *chính xác từng chữ số*. Run in: `scored=5 probe_ok=1 escalated=4 downloaded=43.5 MB gate=2.73 s`.

**Kiểm chứng AP-1 trên dữ liệu thật** (`cli_advanced stack`, 4 frame Helix LP +68/+108/+335 s, `--reg-method dft` để ép đúng rung dễ sập): gate **off** → 4 frame, peak/sky **1.18**, 0 đỉnh sao (chính `star_integrity` từ chối); gate **bật** → 1 frame, peak/sky **13.76**, 64 đỉnh. Cả ba frame sập đều bị gọi tên: `star support 0%: the (+0.01,-0.00) px phase-correlation shift pairs too few stars (card 48 registration gate)`.

**Việc còn mở của registration** (chi tiết + trạng thái: [[Roadmap — Autopilot tới ảnh đẹp hơn Siril]] §4): **AP-6** lớp `no_reliable_translation` (11/139) mới *khuyên* `--registration-model star`, chưa tự chuyển · **AP-7** sweep ≥100 cặp trên field dày + A/B FWHM/aperture retention 12-frame strided · **AP-12** 🔒 gate fused mới nghiệm thu 6 frame, budget card 49 §9 đòi ≥16 · `REGSUP`/`REGSTATE` per-frame trong `status.jsonl` (thuộc AP-6).

## Card 52 (2026-11-16) — rotation có thật, và vì sao **không được hằng số nào**

Module mới: `src/astrostack/registration/model.py` (pure, không I/O).

| API | Dùng gì | Chi phí |
|---|---|---|
| `rotation_from_paired_centroids(ref_pts, mov_pts, dx, dy)` | similarity fit (Procrustes/Umeyama) trên **chính centroid list mà support gate đã trích** ⇒ đo rotation của 1 cặp mà không đọc khung lần hai (luật Đ4 của Chronos). 8 px *catch* ở vòng 1, 4 px *accept* từ vòng 2, một lượt MAD k_sigma=6 | ~µs trên ≤120 điểm, **0 lần đọc thêm** |
| `corner_displacement_px(rot, H, W)` | đổi góc ra **thứ thật sự phá ảnh**: `hypot(H/2,W/2)·\|rad\|`, tính bằng **plane px** (1 plane px = 2 mosaic px) | pure |
| `choose_registration_model(corners, max_corner_px=SAFE_CORNER_PX)` | `ModelDecision(value, reason, evidence)` | pure |

**Số đã đo** (probe `scripts/probe_registration_model_20261116.py`, 4 field):

| cặp | Δt | rot (anchor) | rot (centroid-fit) | corner px |
|---|---|---|---|---|
| NGC 7293 +150 | 28 phút | −0.0755° | −0.0795° | 1.30 |
| NGC 7293 +300 | 55 phút | −0.1237° | −0.1414° | 2.32 |
| NGC 7293 +500 | 93 phút | −0.1746° | −0.1936° | **3.17** |
| M 45 +150 | 35 phút | +0.0472° | +0.0435° | 0.71 |

Hai estimator độc lập khớp nhau **≤0,019°**, dấu đúng 7/8 (cặp lệch là 11 s — cả hai nằm trong nền nhiễu ~0,015°).

Ba kết luận buộc đổi kế hoạch:

1. **Rotation có thật và đơn điệu theo Δt**, dấu nhất quán trong một field, **ngược nhau giữa các field** ⇒ `translation` hay `star` đều không thể là hằng số.
2. `PC_ROTATION_VETO_DEG = 2.0` tương ứng **32,8 plane px** — lỏng gấp ~22 lần ngưỡng của gate; nó là tripwire "PC ra đồ rác", **không phải** bộ chọn model. Đừng dùng lại.
3. **`star` không phải tập an toàn**: ở Δt = 802 s, RANSAC thô trả `rot −7,22° / tx 2980 px / conf 0,029 / support 0,000`; chỉ có guard `pipeline.py:624-636` (`|dx| > 0.8w`, `conf < 0.05`) chặn lại — chặn bằng độ lớn, không bằng hiểu rotation.

Và **A/B quyết định** (4 khung Helix LP, gate bật, cùng vùng ảnh):

| đường | `star` | `translation`(+gate) | kết luận |
|---|---|---|---|
| tiled (`--engine tiled`) | fwhm 3,427 · n_stars 162 · peak/sky 11,17 · snr 6,69 | 3,778 · 132 · 10,50 · 6,35 | translation **thua mọi axis** ở corner 0,80 px |
| RAM autopilot | peak/sky 9,64 · snr 5,33 | `AUTO`: 7,88 · 4,82 | AUTO **hồi quy 18 %** ⇒ F48 FAIL |

Vì vậy `agent.py` không còn hằng số (`"auto"`), nhưng **RAM route được map về `STAR_BASED`** (`_registration_method_for_ram`, ghi A/B trong docstring) để không đổi điểm ảnh; `pilot.plan` giải `auto` qua `registration.model`; và `SAFE_CORNER_PX = None` — module **từ chối** chọn `translation` cho tới khi AP-7b đo xong đường cong FWHM-vs-smear.

## Bẫy

> [!warning] `source_map` là output→source
> `RegistrationEstimate.source_map` map toạ độ reference → toạ độ frame nguồn. Nhân ma trận sai chiều sẽ ra ảnh "gần đúng" nhưng lệch 1–2 px, rất khó thấy bằng mắt.

> [!danger] Hai matrix, hai chiều — quy ước dấu (F41, 2026-11-13)
> `register_images(method="star").transform_matrix` là **mov→ref CORRECTION** (t = −d; `_estimate_affine_from_points(mov_sample, ref_sample)`). Còn `source_map` cần **ref→mov** (+d). Chuyển đổi bắt buộc qua `correction_matrix_to_source_map(matrix, scale)` = **inverse** rồi nhân scale vào translation. Guard phase phải so **cùng không gian**: source-map translation (+d) vs `phase.dx` (+d) — so correction với displacement là so −d với +d, luôn lệch 2\|d\| (bug đã reject 45/50 frame NGC7293; synthetic control: `scripts/diag_star_matrix_20261113.py`).

> [!danger] Phase có thể degenerate — guard hai chìa khóa (F42, 2026-11-13)
> Phase hierarchical trên frame AI-denoised (Seestar) thường trả **(0,0)** dù dither thật tới 89 px: static sensor pattern thắng zero-lag correlation (Eagle: 475/475; NGC7293: 681/780). Vì vậy guard star không được so phase một mình: accept khi **agree-phase ≤5 px HOẶC** `affine_star_support` xác nhận (≥6 pairs VÀ ≥25% — real 53% vs wrong 0–4%). Bẫy: support tính ở **toạ độ superpixel** — source_map full-res phải chia scale trước khi đo. Đo được: 825 frame max G 1.469 → **15.703** sau fix.

- `estimate_translation` chặn shift >25% khung — frame drift lớn hơn phải xử lý ở tầng chọn frame, không nới gate.
- `estimate_similarity` là ECC có biên (±5°, scale 0.90–1.10). Đừng dùng cho field rộng méo mạnh.
- Cache registration JSON dùng fingerprint (path/size/mtime) + config hash; đổi `warm_fraction` là cache invalid (đúng).

## Test bảo vệ

`test_registration.py`, `test_registration_phase.py`, `test_registration_lattice.py`, `test_registration_support.py`, `test_registration_model.py` (20 test card 52) (29 test gate card 48+49), `test_registration_gpu_batch.py`, `test_fused_warp_parity.py`, `test_staged_upload_device_passthrough.py` (pin S23, chạy không cần GPU), `test_wcs_bootstrap.py`, `test_sentinel_repair.py` (pin cache v2).

## Liên kết

- [[Plate solve quad-hash]] · [[cfa]] · [[gpu]] · [[Luồng 14 giai đoạn]]
- [[Bài học điều tra]] — câu chuyện clip percentile

> [!question]- Tự kiểm tra
> 1. Vì sao bỏ percentile clip lại sửa được smear 41 px?
> 2. Nấc nào chạy khi không có sao và không có WCS?
> 3. GPU registration đang nhanh hơn CPU bao nhiêu, và vì sao chưa thành default?
