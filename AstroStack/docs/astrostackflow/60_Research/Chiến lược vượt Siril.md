---
tags: [nghien-cuu, chien-luoc, siril]
aliases: [Chiến lược vượt Siril, Overtake Siril, Scorecard Siril]
cap-nhat: 2026-11-16
nguon: [docs/03_PARITY/SIRIL_PARITY.md, reports/research_20261106/43_research_card_b2_triangle_matcher.md, reports/research_20261106/44_research_card_pcc_v2_xp_spectra_physics.md, reports/research_20261106/45_research_card_blind_solve_poc.md, reports/research_20261106/47_research_card_psf_chromatism_verdict.md, reports/research_20261106/bench_pcc_offline_20261115.json, reports/research_20261106/bench_spcc_reimpl_20261115.json, siril_src (shallow clone 1.4.5)]
---

# Chiến lược vượt Siril — scorecard & lộ trình (2026-11-15, cập nhật 2026-11-17)

> [!abstract] Trả lời một câu
> Vượt Siril **không phải ở việc clone feature list** (87 dòng parity: 25✅/25🟡/20❌/17➕) mà ở
> **4 trục cấu trúc mà Siril không dễ vá**: (1) offline-first — catalog không phụ thuộc TAP/mirror,
> (2) headless-robust + telemetry (Siril CLI đang crash SPCC), (3) calibration có uncertainty +
> provenance (Siril in số, không nói tin cậy bao nhiêu), (4) solve không cần seed (blind solve —
> Siril không có). Stack: GPU + out-of-core + resume + typed gates đã có sẵn là nền.

## 1. Scorecard có số đo (2026-11-15, cùng máy, cùng master)

| Trục | Siril 1.4.5 | AstroStack | Bằng chứng |
|---|---|---|---|
| Catalog offline | SPCC CLI **crash** headless (aperture photometry, cả online lẫn local — #1772/#1302 class); PCC chạy nhưng TAP/mirror hay sập (VizieR timeout 28 hôm nay ngay trên máy này) | **L0→L3 zero-TAP e2e**: solve + PCC chạy hoàn toàn offline trên 4 master | `bench_pcc_offline_20261115.json`; log Siril hôm nay tự in "highly recommend using a local server... Siril team do not control it" |
| PCC physics | PCC (Teff-based) đo được: M45 (0.745,1.0,0.922)… | Reimplement SPCC của họ trên pack L1x: **M45 lệch 2.2%, M33 7.5%, NGC 7023 relative-WB 0.6%** | `bench_spcc_reimpl_20261115.json`, card 43 §12 |
| Photometry nền sáng | PSF-fit forced photometry (545 sao tốt) | ~~aperture+annulus bị nền Helix lấn (scatter 46 dex) → **ta đang thua field này**~~ **SỐ ĐÃ BỊ LOẠI (card 47 §3.4)**: master NGC7293 dùng để đo **không còn sao** (peak/sky 1.75, retention 0.046). Trên master sạch `ngc7293_825_star_2key.fits`: aperture r=6 cho dex 0.037/0.020, engine n_good 763 dex 0.083/0.062 ⇒ field không bệnh lý, chưa có thua | card 47 §3.1–3.4; `scripts/probe_psf_chromatic_20261116.py` |
| Uncertainty / provenance | In K factors + deviation; **không có σ per gain, không có provenance** | PCCProvenance đầy đủ; v2 sẽ thêm σ_K + gate `gain_not_significant` | card 44 §2.8 |
| Blind solve | **Không có** (cần seed near-search hoặc Astrometry.net local index) | Mảnh ghép đủ: even-density scale prior + grid vote + matcher card 43 (card 45, PoC pending) | card 45 |
| Stacking core | buffer-in-memory, restart-from-zero | **out-of-core + `--resume` + auto-weight + MAD/median-sigma/percentile clipping + corrupt screening** | SIRIL_PARITY.md (➕ rows 33/8, P1.3 done) |
| AI denoise/removal | classical only | N2V on-device, ghost/transient detect, agent | ➕ rows 73–76 |
| Ecosystem | **SIRIL WIN** — GUI mature, scripts repo, SPCC-database cộng đồng, python module, livestacking, RAW/SER, planetary, comet, photometry suite | CLI-first + GUI trẻ | parity doc Section 2/3 |

**Kết luận scorecard:** 2 thắng đậm (offline stack, AI), 1 gần-parity có số (PCC physics),
1 thua có nguyên nhân + fix đã card (NGC 7293 photometry), 1 potential-win chưa PoC (blind solve),
1 thua dài hạn (ecosystem breadth — không đuổi, chọn lọc).

> [!warning] Scorecard trên là **năng lực**, không phải **chất lượng ảnh**.
> Từ 2026-11-16 có số đo chất lượng ảnh thật sự: xem §1B.

## 1B. Head-to-head chất lượng ảnh (card 50, 2026-11-16, 20 frame/field)

Cùng máy, cùng frame, mỗi bên chạy **default của mình** (chỉ ghim `rej 3 3` + normalization class `addscale` vì hai thứ đó đổi quang học). Siril = `link → register -2pass → seqapplyreg → stack rej 3 3 -norm=addscale`; ta = `stack --register --registration-model translation --engine auto`. Số từ `50_headtohead_*.json`.

| Trục | helix_lp | m45 | helix_825 | Ai thắng |
|---|---|---|---|---|
| `fwhm_px` (nhỏ = nét) | 3.663 / **3.521** | 3.638 / **3.558** | 3.570 / **3.506** | **ta 3/3** (−3.9%, −2.2%, −1.8%) |
| `elongation` | **1.127** / 1.140 | **1.108** / 1.143 | 1.144 / **1.142** | Siril 2/3 |
| `n_stars` (lớn = giữ sao tốt) | **350** / 261 | **842** / 826 | **276** / 224 | **Siril 3/3** |
| `snr_per_sqrt_s` | 1.396 / **1.595** | **2.168** / 2.034 | 1.524 / 1.512 | hòa |
| `delta_e_sky` (nhỏ = nền trung tính) | **0.335** / 1.243 | **0.655** / 1.696 | **0.108** / 0.825 | ~~**Siril 3/3, 3–8×**~~ **→ đã đảo: xem §1C (card 54)** |
| `bg_gradient_pct` | 0.164 / **0.067** | 0.544 / **0.338** | 0.641 / **0.317** | **ta 3/3** |
| `hot_residue` | 0/0 | 0/0 | 0/0 | hòa |

**Cứng cỏi (không phải số đo ảnh):** trên NGC 7023, Siril **không tạo được master** — `atRecalcTrans: only 5 stars in list(s), require at least 6` (bộ asterism matcher của nó đòi ≥6 sao); ta NSTACK=20, 6.1 s. Siril 1.2.6 cũng **từ chối sequence trộn exposure** theo cách khác; ta báo lỗi có chủ đích (`light exposure mismatch … Exposure normalization is not implemented`).

**Tuyên bố trung thực (bản 2026-11-16): chưa vượt Siril về ảnh.** Thắng độ nét, độ phẳng nền, và khả năng chạy được ở field mà đối thủ bó tay; thua **độ trung tính màu của master linear** (AP-18) và **số sao giữ được** (AP-19). Hai chỗ thua đó giờ là *gate nghiệm thu* của AP-5 và AP-7 — không còn là cảm nhận.

> [!important] §1B đã bị hai phiên sau vượt (2026-11-17) — xem **§1C** bên dưới
> Hàng `delta_e_sky` và `n_stars` ở bảng trên là số của **code trước** AP-23 và AP-18.
> Đừng trích lại chúng: `warm_fraction` (card 53) và `equalize_cfa` (card 54) mỗi cái
> là một biến bậc nhất, và cả hai từng ở sai trạng thái trong mặc định.

## 1C. Cùng bảng, đo lại sau AP-23 + AP-18 (2026-11-17, 4 field × 20 frame, **cả hai phía chạy mới**, không reuse)

| Trục | helix_lp (Siril / ta) | m45 | helix_825 | Ai thắng |
|---|---|---|---|---|
| `fwhm_px` | 3,663 / **3,473** | 3,638 / **3,552** | 3,570 / **3,449** | **ta 3/3** (0,95 / 0,98 / 0,97) |
| `n_stars` | **350** / 279 | **842** / 827 (ngang) | **276** / 225 | Siril 2/3 — **−20 % / −18 %**, đã khá hơn −25 %/−19 % |
| `delta_e_sky` | **0,335** / 1,243 → **0,0795** | **0,655** / 1,739 → **0,2551** | **0,108** / 0,827 → **0,2121** | **ta 2/3, thắng 4,2× và 2,6×** |
| `snr_per_sqrt_s` | 1,396 / **1,503→1,518** | **2,168** / 2,024→2,061 | 1,524 / **1,598→1,646** | dao động; ±5,7 % giữa hai run ⇒ **chưa có SE**, đừng kết luận dưới ~10 % |
| `bg_gradient_pct` | 0,164 / **0,066** | 0,544 / **0,340** | 0,641 / **0,316** | **ta 3/3** |
| robustness (NGC 7023) | Siril **không ra master** | — | — | ta (NSTACK=20) |

**Bốn axis thắng / hai axis còn nợ**: thắng fwhm, nền phẳng, robustness, và giờ thêm
màu **trên 2/3 field**; còn nợ `n_stars` (AP-19 −20 %, chưa rõ nguyên nhân) và
`delta_e_sky` trên **helix_825** (AP-18b — xem dưới).

**Hai nguyên nhân đã bị diệt tận gốc (không phải chỉnh ngưỡng):**
* **card 53 / S28**: bước sửa cosmetic ăn **nhân sao** vì sao ở dữ liệu này
  **undersampled** (FWHM mosaic ~2 px), nên mọi ngưỡng tuyệt đối đều bó tay; thuốc là
  hai guard đo được (sàn 4 MAD + tỉ số dạng-spike ρ ≥ 0,75), và `warm_fraction` mặc
  định **0.0**. Ngay ở warm=0, chặn gate hot cho **peak/sky +66 %**.
* **card 54 / AP-18**: sky của sensor **thiếu đỏ 2,1 % từ frame gốc** (R/G=0,97922);
  `addscale` chỉ bù nửa; Siril chạy `calibrate -equalize_cfa` — bước **đã có trong
  engine ta** nhưng **không cửa tự động nào bật**. Bật qua plan ⇒ ΔE giảm 15–20×.

**Phần còn lại của AP-18 không phải lỗi màu**: sau equalise, **tỉ số trung bình** của ta
trung tính *hơn* Siril (R/G 0,99955 vs 0,99890); residual là **phân tán theo vị trí, dồn
ở biên** (B/G sd edge 0,00246 vs centre 0,00176; góc (0,7) lệch 3,6× sd) = vignetting
pha sắc/bụi ⇒ **AP-18b** cần flat hoặc mô hình sky 2-D riêng từng kênh. **Nói thẳng
chi phí**: equalise thêm đúng 1 lượt đọc-cả-frame/frame (33,2 MB) và **chặn fused +
drizzle v2** (**AP-27**); wall của nó *không phải hằng số* (CUDA +13,1 % ↔ CPU
−0,3 %, tuỳ page cache).

**Kỷ luật khi đọc bảng này:** bản chạy đầu tiên của harness so một plane **green-mean (½ sampling)** với plane RGB (đủ sampling) ⇒ Table 4× số sao sai; và card 50 từng ghi thời gian *chưa đo*. Cả hai bị chính artifact của harness bắt ra (card 50 §2.3, §6). Trước khi trích số ở đâu, kiểm tra JSON có `colour_condition`, `warm_fraction` và `equalize_cfa` được nêu **và** master Siril không đến từ cache khác (S29: `--reuse-siril` từng so 3 field với master của field khác). + `layout` như trên.

## 2. Điểm yếu cấu trúc của Siril (khó vá — không phải bug lẻ)

1. **Catalog dependency**: online-first; local extract chỉ là option + cần tải thủ công
   20–48 chunk (installer python của họ); mirror không SLA. Ta: pack user-installed + precedence
   ladder + preflight — không có network path nào trên solve/PCC.
2. **Headless mỏng**: `headless_stubs.c` 310 dòng; SPCC CLI segfault (đo 2026-11-15, 5 lần
   bracket: crop/setcpu/online/local đều crash). CLI automation của họ = .ssf + pipe, nhiều
   workflow vẫn GUI-driven.
3. **Không out-of-core / resume**: stack restart from zero (parity row 33); median stack buffer.
4. **Không telemetry**: không có JSONL post-mortem, không có dispatch/OOM events (row 84).
5. **Không no-silent-fallback**: hôm nay log "Local Gaia catalog is unavailable, reverting to
   online" — fallback âm thầm giữa các nguồn chất lượng khác nhau là hành vi mặc định của họ.
6. **Không uncertainty**: color calibration in kết quả, không đo độ tin cậy, không gate
   significant-gain.
7. **GPLv3 toàn bộ** → chỉ đọc-để-spec, không thể nhúng code; cộng đồng đóng góp schema
   (SPCC-database) là tài sản của họ nhưng data curves dùng benchmark thì được, ship thì không.

## 3. Năm lối đi "vượt" (chốt từ phiên 15-11, cập nhật bằng chứng hôm nay)

1. **Blind solve từ pack** (card 45) — *điểm khác biệt lớn nhất; Siril không có lối này*.
   Ngân sách: Stage B < 1 phút + 1–5 fine solve ~20s. PoC = NGC 7023 + M33.
2. **Reliability có số**: typed gates + bench JSON làm proof-of-quality (không phải LOC).
   Bằng chứng luôn sẵn: mỗi lần Siril crash headless là một điểm cho ta — nhưng phải ở dạng
   "ta chạy được NGC 7293 qua CLI headless, họ không" chứ không phải mỉa mai.
3. **PCC v2 physics** (card 44): XP spectra × sensor curves + **Teff white point + σ_K**.
   Parity ≤2% đã đo; giá trị cộng thêm = uncertainty + gates (Siril không có).
4. **Catalog-driven star mask** (card riêng sau card 44): mask sao từ pack (vị trí + mag +
   PSF model) — giải đồng thời: màu tinh vân không cần StarNet, photometry nền sáng NGC 7293
   (loại nhiễu trong annulus), và starless recombination.
5. **GPU + zero-config + telemetry**: dispatcher VRAM-aware, auto weights, quality scoring —
   đã có; thắng điểm UX "chạy được trên máy yếu/dài".

## 4. Lộ trình thứ tự (chốt hôm nay)

| Ưu tiên | Việc | Gate chấp nhận | Trạng thái |
|---|---|---|---|
| P0 | **Star-integrity gate** (card 47 §3.4) — refuse master không còn sao trước khi calibration | peak/sky ≥ 2.0, typed reason, test ghim | **DONE 2026-11-16** (`star_integrity.py`, 8 tests) |
| P0 | **Card 44: PCC v2** (PSF photometry + synphot + Teff WP + σ_K + gates) | NGC 7293 scatter < 0.3 dex; M45/M33 parity bench giữ ≤1% của §12 | card sẵn, code sau |
| P0.5 | Sửa gain-gate false-positive (0.43–0.52 trên master thiên lam) theo K v2 | bench 4 master: 3/4 không còn fallback oan | phụ thuộc P0 |
| P1 | **Card 45: blind solve PoC** | NGC 7023 + M33 solve không seed, tổng < 90s, cross-check PASS | card sẵn |
| P1.5 | Mosaic-ghost diagnostics (M45/NGC 7293 detections lệch 74–149") | field card riêng | mở |
| P2 | GUI Catalog Installer (P5 plan cũ) — schema như installer của Siril nhưng zero-GUI-dep | cài 7 chunk trong 1 click từ exe | mở |
| P2.5 | Catalog-driven star mask (lối 4) | NGC 7293 PCC không cần detection; starless pair | sau P0 |
| P3 | A/B full-pipeline apples-to-apples (điều kiện để tuyên bố tổng thể) | cùng corpus P0.5, metric QA cố định | giữ kỷ luật |

## 5. Kỷ luật bằng chứng (giữ nguyên từ [[Kiểm kê thuật toán và kế hoạch vượt Siril]])

- Mọi tuyên bố "vượt" phải có **A/B cùng máy, cùng input, cùng metric** — số hôm nay
  (≤2% / 0.6% relative) là hợp lệ vì cùng master, cùng máy, cùng quy ước K.
- NGC 7293 **không còn** là acceptance test phản-biên: các số đo cũ lấy từ master đã bị registration
  phá huỷ sao. Acceptance hiện tại = `ngc7293_825_star_2key.fits` (peak/sky 13.55) với
  gate `no_stellar_signal` chạy trước (card 47 §3.4, §4).
- Mọi tuyên bố về thuật toán chỉ có giá trị sau khi **input qua data-integrity gate**
  (peak/sky, retention, registration audit) — xem [[Dữ liệu thật và quy trình kiểm chứng]].
- Siril win ở đâu thì ghi ở đó (ecosystem, PSF photometry, livestacking…).

## Liên kết

- [[Kiểm kê thuật toán và kế hoạch vượt Siril]] · [[Kế hoạch PCC, WCS và plate solving]] ·
  [[2026-11-15]] · docs/03_PARITY/SIRIL_PARITY.md (87-row matrix) ·
  reports/research_20261106/43–45 (cards).
