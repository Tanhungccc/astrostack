# 47 — Interaction/Conflict Matrix: Stacking Core × BUILD_PLAN v5 (Red-team S1, 2026-11-07)

**Phạm vi:** các cặp giai đoạn/cơ chế khi ghép nhau bị (a) TRIỆT TIÊU (hiệu ứng A vô hiệu hóa B — công sức implement mất vì tương tác) hoặc (b) SILENT BUG (sai kết quả, không error/warning). Đọc theo luồng data thật `fits_stack.stack_fits` (load → calib → equalize → detect/register → norm → reject/combine → drizzle/sentinel → post).

**Convention severity:** P0 = sai science/lỗ data thầm lặng ở setup mặc định; P1 = silent-sai với tổ hợp flag thực tế, hoặc triệt tiêu năng lực lớn; P2 = silent trong điều kiện hẹp / perf / tooling; P3 = minor. "Loud" = stderr/telemetry/StackError; "silent" = không có tín hiệu nào ngoài kết quả sai.

Nguyên tắc đọc evidence: mọi dòng `file:line` là code thật ngày 2026-11-07 (commit hiện hành, working tree).

---

## 1. Ma trận tương tác (giai đoạn × giai đoạn)

| # | Cặp tương tác | Cơ chế | Evidence | Sev | Loud? | Falsification test |
|---|---|---|---|---|---|---|
| A1 | **E25 auto-exclusion × giới hạn ≥3 frame của rejection** | Splice E25 KHÔNG re-check minimum 3 frame (block black/corrupt có check — bất đối xứng chứng minh gap). `sigma-clip` streaming với n=2: σ 2-sample ⇒ dev/σ=1 < 3 ⇒ rejection tê liệt, output = mean 2 frame, header vẫn ghi SIGMA-CLIP. `linear-fit`/`winsorized` thì crash MUỘN (sau registration). | `fits_stack.py:3993-3997` (check pre-splice), `4494-4499` (splice E25 không check), `4222-4246` (black/corrupt CÓ re-check), `pipeline.py:190-327` (TileStacker sigma-clip không raise), `fits_stack.py:566-569` (linear-fit raise muộn) | **P1** | Silent (sigma-clip) / loud-muộn (linear-fit) | 4 frame, 2 frame ramp (median 10×), `--combine sigma-clip --auto-exclude` → hiện tại: stack yên tĩnh n=2, header NSTACK=2/STACKMTH=SIGMA-CLIP; kỳ vọng đúng: StackError/demotion notice trước I/O |
| A2 | **Normalize (IKSS global) × Drizzle** | Drizzle gọi `_drizzle_tile` trực tiếp, BYPASS wrapper `frame_source` — normalize không bao giờ được áp cho drizzle pass. Không cảnh báo, không header card NORM. Ramp dawn + `--drizzle --normalize addscale` ⇒ gradient sáng bake vào master thầm lặng. | `fits_stack.py:6582-6594` (normalize chỉ bọc frame_source), `6724-6750` (nhánh drizzle gọi thẳng), `1674-1784` (`_drizzle_tile` không có normalize), `3943-3955` (validate drizzle không cấm normalize) | **P1** | **Silent** | 6 frame, frame 6 sky +500 ADU; so `--normalize addscale` (phẳng) vs `--normalize addscale --drizzle` → đo residual gradient; hiện tại drizzle giữ nguyên +500 |
| A3 | **equalize_cfa × tile streaming** | `_equalize_cfa_gains` tính median lớp màu TRÊN TILE đang đọc (mọi path: per-frame, fused GPU, CUDA identity), không phải whole-frame như docstring/Siril. Median lớp của tile nebula ≠ tile sky ⇒ gain lệch theo tile ⇒ patch màu/seam tần số thấp, phá đúng mục tiêu "per-frame channel drift". | `fits_stack.py:2852-2858`, `3133-3139`, `5902-5912`, `6203-6214`; `_equalize_cfa_gains:2315-2382` (median trên input nhận được); docstring nói "per frame" `3839-3845` | **P1** | Silent | GRBG 2048², đĩa Hα lớn 1 góc; `--equalize-cfa --register` với tile-mb nhỏ vs full-frame; đo tỉ lệ R/G trong/ngoài đĩa theo tile — hiện tại chênh gain >1% giữa tile |
| A4 | **Normalize × fused GPU warp (R6-5)** | `warp_block_reason="normalize_active"` tắt hẳn device warp ⇒ toàn bộ lợi ích PR1 (warp+transport ~200×, combine 4.04×) mất khi bật normalize. E25 spec = auto-exclusion + **normalize** + stack ⇒ benchmark E25 đo luôn đường CPU. Plan ghi "xử lý khi làm B4/B5" — vẫn OPEN. | `fits_stack.py:5671-5684`, telemetry-only `5685-5699`; risk register §8 R6-5 | **P1 (perf)** | Telemetry-only (`gpu_warp_kernel` reason) | canary-30 ±`--normalize addscale`: so `phase_combine_s` + `gpu_warp_kernel.mode` (kỳ vọng đo được chênh 2-4×, mode=cpu_cv2_fallback) |
| A5 | **Warp-contract unification × reject_saturated / cfa_split** | "4→1 Keys contract" (item 5 DONE) CHƯA bao phủ: nhánh saturated dùng numerator/validity renormalized `cv2.remap INTER_CUBIC` (chia cho weight map remap — với lobes âm của Keys a=−0.75 đây là estimator KHÁC), planes path (`cfa_split`) luôn dùng renormalized. Cùng input, pixel khác nhau theo flag không liên quan warp; card WARPCON vẫn tuyên bố unified. | `fits_stack.py:2942-2969` (saturated renormalized), `2971-2985` (Keys route), `3236-3255` (planes luôn renormalized), card `5055`, telemetry `5700-5717` | **P2** | Silent | 1 frame có blob bão hòa; stack 2 lần (reject_saturated on/off) → diff warped tile mép mask (kỳ vọng >0; parity test hiện chỉ bọc Keys route) |
| A6 | **Auto-weight × detection-crash × percentile clip** | `_score_frame` nuốt mọi exception ⇒ weight 0 = frame bị drop khỏi weighted mean thầm lặng; thông báo `n_zeroed` không phân biệt crash-zero vs clip-zero. Plan item 17 đã liệt kê "fix silent except fits_stack.py:1990" — vẫn nguyên. Min-max normalize crop (span=max−min) khiến 1 sao bão hòa/vệt satellite nén dải ⇒ star count/FWHM unstable → weight méo thêm. | `fits_stack.py:1990-1993`, `1962-1966`, in ấn `4400-4408` | **P2** | Silent | Monkeypatch `detect_and_refine_stars` raise ở frame 2 → telemetry hiện tại không tách được error-zero; kỳ vọng: event riêng + không zero | 
| A7 | **Sentinel × Drizzle** | Sentinel observer chỉ bọc `frame_source`; nhánh drizzle bypass ⇒ accumulator không quan sát frame nào ⇒ z-map all-NaN (trusted = n≥3 fail toàn ảnh), `finish()` vẫn chạy, sidecar ghi `SENT=1` + n_a/n_b = cỡ group — người dùng tưởng sentinel đã verify. Chỉ `sentinel_repair+drizzle` bị cấm loud; `sentinel_map+drizzle` không. | `fits_stack.py:6595-6620`, `6724-6750`, `6695-6708`, `4598-4603`; `sentinel.py:405-413`, `MIN_GROUP_SAMPLES=3` (:80) | **P2** | **Silent** | 8 frame `--drizzle --sentinel-map s.fits` → z-plane all-NaN, không có event sentinel_off; kỳ vọng: loud refusal |
| A8 | **Virtual dither × backend path** | Per-frame path "deliberately dither-free"; `frame_dither` ở `prepare()` tính rồi BỎ (dead code). Chỉ fused CUDA áp dither ⇒ cùng bộ frame, CPU vs GPU ra FPN mixing khác nhau; header VDITHER=True cả hai. Repair path phải fold dither vào source_map — bằng chứng nội bộ biết sự khác biệt này. | `fits_stack.py:2937-2941`, `6261-6265`, card `5059-5063`; `repair.py:114-127` | **P2** | Silent | 4 frame identity-transform: chạy CPU vs `ASTROSTACK_WARP_DEVICE=1` → diff stack (kỳ vọng residual FPN ≠ 0 trên CPU) |
| A9 | **Normalize global estimate × fallback per-tile** | Estimate fail (reference degenerate/exception) → rơi `_normalize_aligned_tiles` per-tile median ⇒ đúng lớp artifact seam mà global estimator được viết để xoá. Chỉ stderr notice, không telemetry event, không dừng. | `fits_stack.py:4561-4576`, `101-131` (docstring tự nhận per-tile gây seam) | **P2** | Notice-only | Frame 0: ép 1 channel all-NaN ở 1/4-subsample → chạy `--normalize addscale` → đo discontinuity tại biên tile (doctrine 5: phải loud-raise) |
| A10 | **Sentinel protected-mask × artifact hình thái compact** | P = non-finite + sat mask; star-protection DYNAMIC theo geometry z (compact blob = "sao" → shield). Artifact COMPACT (glint satellite ngắn, dot geostationary) tự bảo vệ như sao ⇒ không bao giờ vào repair. Docstring tự ghi đã từng "trail 100% self-protected" — nghịch đảo của fix đó chưa được gate. | `sentinel.py:1409-1444` (docstring 1419-1427), `analyze_sentinel:864+` | **P2** | Silent | Inject glint 5×5 compact trên 2 frame → `--sentinel-repair` → đo residual flux (kỳ vọng: sống sót vì bị coi là sao) |
| A11 | **Rejection-map sidecar × Drizzle tái dùng** | Mask consumed theo path, chỉ check shape; KHÔNG có config-hash như registration cache (4818-4871). Đổi normalize/calib/threshold giữa 2 run ⇒ drizzle áp mask của quyết định một stack khác thầm lặng. | `fits_stack.py:5458-5536` vs `4818-4871` | **P2** | Silent | Sinh mask k=2, đổi --sigma-low=5 rồi drizzle dùng lại sidecar → so sample-count bị zero (kỳ vọng chênh lớn, không cảnh báo) |
| A12 | **Sentinel offender scoring × offenders tương quan** | Satellite trôi qua N frame (offset do registration) ⇒ N frame cùng score cao ⇒ NaN-seed core của TẤT CẢ ⇒ SNR box sập (over-rejection) thay vì chỉ frame thật. Không double-penalize 1 frame, nhưng mất mẫu thầm lặng trong box; item 2 (Sentinel redesign) OPEN. | `repair.py:273-296`, `sentinel.py:1565+` | **P2** | Telemetry có offender list | 1 satellite trên 6 frame jitter 1px → đếm offenders (kỳ vọng >1 dù chỉ 1 vật thể) |
| A13 | **Preview (AWB+ASIF) × Export (GHS raw-domain)** | Preview mặc định = AWB + linear >>8 (ASIFitsView first-paint); export `save_jpg_preview` = GHS stretch + neutralize tùy chọn, KHÔNG AWB ⇒ user chỉnh màu theo preview, xuất file ra cast cũ quay lại, không warning nối 2 đường. | `preview.py:156-177`, `export.py:104-158` | **P2** | Silent (UX) | Stack có cast; so sky-median ΔE2000 giữa screenshot preview và JPG export (kỳ vọng >5) |
| A14 | **star_recovery × star_removal (thứ tự user)** | Recoverydeposit PSF flux vào master; removal inpaint sao. Không công cụ nào đọc card provenance của công cụ kia (STARNSRC/…) ⇒ removal-sau-recovery xoá sạch công sức recovery; recovery-sau-removal tái thêm sao user vừa要求 xoá. Không guard, không warning. | `star_recovery.py:930-1010`, `star_removal.py:203+`, CLI `cli.py:1129-1138` | **P3** | Silent | recover → remove → đo flux các sao vừa recover (kỳ vọng ~0, im lặng) |
| A15 | **Rejection × suppression × recovery (double-count?)** | Stack giữ ~87% flux sao (suppression thiểu số); recovery deposit F = Σ(patch−bg)/V đo trên excess field. Nếu excess đo ngược master ⇒ deposit≈0 (an toàn); nếu ngược median-of-frames và suppression >50% frame cho sao đó ⇒ deposit full ⇒ master 87%+100% ≈ 187%. Gate cross_frame_min/roundness không phân biệt hai case. Chưa kết luận — cần test. | `star_recovery.py:869-889` (refit flux-conserving), gates `972-990` | **P2 (chờ test)** | Silent nếu xảy ra | Synthetic: 10 frame, 1 sao bị suppress ở 6 frame (60%): đo flux master sau recovery (kỳ vọng nếu bug: ≈1.5-1.9× truth) |

**Ghi chú matrix khác (không đủ tư cách finding):** sigma-clip device band batch-local clip đã fix P0 (comment `pipeline.py:270-278` — "no batch-local shortcut"); repair × warp: repair fold dither/normalize đúng contract (`repair.py:83-146`); sentinel_repair × normalize-fallback có loud guard (`fits_stack.py:7035-7043`); warp_latched_off sau 1 overflow giữ CPU cho phần còn lại (loud telemetry 1 lần, chấp nhận được).

---

## 2. Top-5 phân tích sâu

### 2.1 A1 — E25 splice phá hợp đồng 3-frame (P1, silent) — seed 2 xác nhận
Chain: validation `len(paths) >= 3` chạy ở `fits_stack.py:3993-4006` trên list GỐC → black/corrupt splice có re-check + demotion/raise (`4222-4246`) → filter splice không đổi min nhưng chạy trước gate → **E25 splice `4494-4499` chỉ cắt paths/patterns/frame_weights, không re-check**. Hệ quả theo method:
- `sigma-clip` (TileStacker streaming): KHÔNG có minimum trong `run()` (`pipeline.py:190-327`) → n=2 chạy êm: 2-sample σ luôn cho |dev|/σ=1 ⇒ không sample nào bị clip ⇒ "rejection" biến thành mean, header vẫn `SIGLOW/SIGHIGH/SIGITER` như thể rejection chạy. M45 thực tế gate 61/160 — với bộ 4-5 frame calibration-adjacent chuyện n<3 sau gate là khả thi.
- `linear-fit`/`winsorized-sigma`: raise `StackError` ở **tile loop** (`fits_stack.py:566-569`, `pipeline.py:233-236`) — sau registration + weights phases (tốn thời gian, lỗi giữa run).
Fix hướng: splice E25 tái dùng đúng khối demotion/raise của black/corrupt (same contract, same notice) — đó cũng là điều §2.4 yêu cầu ("E25 phải PASS với auto-exclusion" = phải có hành vi xác định, không phải im lặng).

### 2.2 A2 — Normalize bị bỏ dưới drizzle (P1, silent) — mở rộng seed 6
`_apply_frame_normalization` chỉ tồn tại dưới dạng wrapper của `frame_source` (`6582-6594`), vốn chỉ được tiêu thụ bởi `tile_stacker.run(frame_source, …)` (`6694`). Nhánh drizzle (`6724-6750`) gọi `_drizzle_tile` → `_prepare_aligned_tile` trực tiếp. Không có validate cấm (`3943-3955` chỉ yêu cầu register_grbg), không header card NORM, không telemetry. Đây không chỉ là "flag bị bỏ": nó phá chính workflow E25-Drizzle (ramp data + drizzle) — drizzle scatter giá trị raw-domain của từng frame vào weighted grid, gradient sáng từng frame trở thành gradient thật trong master với trọng số đều. Falsification test ở bảng là decisive (step +500 ADU).

### 2.3 A3 — equalize_cfa per-tile (P1, silent) — va chạm mới (không nằm trong 12 seeds)
Docstring + header history tuyên bố "per frame" (`3839-3845`, `5069-5073`) nhưng cả 4 đường thực thi đều truyền TILE: per-frame path (`2858`), planes (`3139`), fused GPU batch (`5902-5912` — tile = source region của band), CUDA identity batch (`6203-6214`). Median lớp R của tile chứa tinh vân Hα cao hơn tile sky ⇒ gain R khác nhau từng tile ⇒ chữ ký lỗi: bậc thang màu theo lưới tile, mạnh nhất khi nebula chiếm một phần field — đúng target dùng lệnh (H-alpha drift). Đây chính là pattern bug đã bị thay thế ở normalize (per-tile → global IKSS, `134-151`), tái xuất hiện ở một cơ chế khác cùng file. Fix: tính gain 1 lần/ frame (full read 1/4-downsample như IKSS) rồi áp gain theo parity class.

### 2.4 A5 — Hợp đồng warp "4→1" chưa đóng (P2, silent) — seed 10/11 hàng xóm
PR4+5 tuyên bố single Keys contract (`5700-5717`), nhưng tồn tại 2 route còn dùng "normalized remap": (1) per-frame path khi `reject_saturated=True` (`2942-2969`), (2) `_prepare_aligned_planes` LUÔN (`3236-3255`). Renormalization `numerator / remap(validity)` KHÔNG tương đương Keys resample của ảnh có mask vì trọng số cubic có thể âm/0 và tử số đã được thay NaN→0 — ở vùng sát mask bão hòa, kết quả lệch theo route. Drizzle cũng đi qua `_prepare_aligned_tile` nên drizzle+saturated dùng route renormalized trong khi drizzle thường dùng Keys. Mọi parity test hiện khóa Keys route; không test nào ghép chéo flag. Đây là "silent contract mix" cùng họ với bug OOM contract-mix đã fix (bug #2, `11.1`).

### 2.5 A4 — normalize vô hiệu hóa PR1 warp (P1-perf, telemetry-only) — R6-5 sống sót
Risk register §8 tự ghi; code xác nhận còn nguyên: `warp_block_reason="normalize_active"` (`5672-5673`). Tương tác kép: (i) perf — E25 (normalize bắt buộc) đo luôn đường CPU warp, mọi con số "GPU default verified" không áp dụng; (ii) ngụ ý kiến trúc — normalize áp sau warp (`6585-6590` bọc frame_source đã-warp) nên về nguyên tắc CÓ THỂ fused (nhân scale/offset trong kernel) — cơ hội gỡ block mà không phá parity. Nên đưa vào B4/B5 như plan đã hẹn, kèm gate đo `phase_combine_s` trước/sau.

---

## 3. Tương tác item 17-19 (plan mới) × hiện hữu — prospective

| Item | Va chạm tiềm năng | Cơ chế | Test chặn trước khi code |
|---|---|---|---|
| **17 HFR weight `n_usable·snr/HFR²`** | Vi phạm chính doctrine IVW của plan §2.5: opt_wmean docstring tự cảnh báo weight không được correlate với noise realization (`fits_stack.py:1183-1189`). Seestar suppression là random per-frame ⇒ `n_usable` = realization, không phải quality ⇒ weight nhiễu + correlation với chính cái mà rejection đang xử lý (circular với B5). | weight sai chiều/nhiễu, silent | 2 frame cùng quality, khác nhau CHỈ bởi suppression draw → weight ratio ≠1 ⇒ fail |
| **19 dmedsmooth halfbox=100** | Bài học median-31 ăn Helix ring (bg31 +6.7% star flux): ring ~15′ ≈ 240px @3.74″/px > window 201px ⇒ median nội ring bị kéo lên ⇒ detection σ inflated trong ring ⇒ mất sao mờ inside ring — đúng vùng recovery cần đánh thức. Card 46 đã ghi "quá lớn → residue" nhưng chưa có gate cấu trúc lớn. | detection recall bất đối xứng | Synthetic ring 240px + sao flux biết trước: recall inside/outside ring với halfbox=100 (kỳ vọng drop inside nếu bug) |
| **16 unpurple(Lab)/scnr × PCC/SPCC × HSL-preserve** | `color_calibrate` đã = neutralize + star-WB (`color_calib.py:219-248`); xếp thêm chroma-op sau PCC là double-correction triệt tiêu nhau; `apply_post_colour` cho phép chạy lặp không guard (`259-338`), PCC-fail fallback star-wb cũng tự chạy thêm một lớp. | ΔE trôi theo thứ tự op | PCC→unpurple vs unpurple→PCC trên field purple-fringed synthetic; ΔE2000 sao O/B giữa 2 thứ tự (gate ≤2) |

---

## 4. Disposition của 12 seeds

| Seed | Kết luận |
|---|---|
| 1 rejection × suppression × recovery | Chưa chứng minh double-count trong code; rủi ro thật khi suppression >50% frame/sao (A15, test đề xuất) |
| 2 E25 × stack nhỏ | **XÁC NHẬN** (A1, P1) |
| 3 weight × mất sao | **XÁC NHẬN** dạng crash-zero silent (A6) + prospective HFR (§3) |
| 4 IKSS normalize × BE | Không xung đột trực tiếp (normalize per-frame trong stack, BE trên master); nhưng norm-stats đo RAW mà áp POST-calib + fallback per-tile là hai vết thật (A9) |
| 5 BE kernel × ring | poly default an toàn; RBF/tiled (tile_size=64) + planned dmedsmooth là 3 đường ăn ring (A-matrix + §3) |
| 6 drizzle drop-shrink × masks × tile bounds | Margin tile đủ (`1674-1712`), mask index khớp output-grid; vết thật là normalize-bypass (A2) và stale mask (A11) |
| 7 star removal × recovery | Không guard thứ tự (A14, P3) |
| 8 Sentinel offender × hierarchical | Correlated-offenders over-rejection, không double-penalize 1 frame (A12) |
| 9 PCC × SCNR/unpurple × HSL | Prospective — chưa implement; guard thứ tự cần thiết kế ngay (§3) |
| 10 CUDA two-pass × tile × pool-cap | Batch-local clip ĐÃ FIX đúng; còn lại: latch-off sau 1 overflow (đã loud) — sạch |
| 11 COM/PC window × drizzle × WCS | Hierarchical PC window=8 + origin-override hợp lý (`cfa.py:251-363`); xung đột thật nằm ở warp numeric split (A5) và dither route split (A8) |
| 12 Preview × export | **XÁC NHẬN** dạng UX silent (A13) |

---

## 5. Ưu tiên hành động (cho orchestrator)

1. **A1** — splice E25 tái sử dụng khối min-3 demotion/raise (fix nhỏ,loud hóa contract).
2. **A2** — cấm `--normalize` + `--drizzle` (loud) HOẶC áp normalize trong `_drizzle_tile` (đúng nghĩa hơn).
3. **A3** — equalize_cfa lên whole-frame gain (1/4-downsample như IKSS), giữ parity test tile-vs-full.
4. **A5** — đổi 2 route renormalized sang Keys-with-validity (hoặc tài liệu hóa exemption + parity test chéo flag); WARPCON card chỉ được tuyên bố khi đúng.
5. **A6/A7/A8** — gộp một PR "silent-hygiene": phân loại zero-weight, sentinel-drizzle refusal, VDITHER card trung thực.
