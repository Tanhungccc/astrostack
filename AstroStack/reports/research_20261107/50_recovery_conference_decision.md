# Card 50 — Star Recovery Conference: Decision Record (2026-11-08)

> Hội thảo 4 agents (SCIENCE 50 / INTERACTIONS 51 / REA PROBES 52 / RED 53). Plan ref: item 26 (user eye-gate: S4>S5, phantoms ×1108 @ ~30px offset).

## 0. Verdict tổng hợp (sau Red-team)

| Đề xuất | Verdict | Lý do chính |
|---|---|---|
| T0 — Config root cause | **CONFIRM** (S) | AI Enhance chạy TRƯỚC khi lưu FITS; main camera KHÔNG tắt được qua protocol (fw 3.3.1 `dnoise_1.rknn` unconditional; chỉ wide camera có `wide_denoise:false`). Hướng dẫn user: tắt AI Enhance trong app / save_discrete subs. ZWO desktop: không AI, không recovery — avoid structurally. |
| T1 — Stack-native detection | **KILLED** | Residue trong clipped coadd ≈0 (đo 1437 vs 33522 ADU) → chỉ re-find 13% survivors = vô nghĩa (digest 50 §6). Thay bằng **T1b (DEFERRED): catalog-first forced photometry** — deficit = expected−measured tại vị trí Gaia; cần zeropoint + BP-RP→RGB transform (±15–25% flux nếu thiếu) + vari veto; **GAIA PATH hiện CLI-dead** (cli.py:1312 không pass wcs/catalog). |
| T2 — Per-frame graft (fixed) | **AMENDED + CONFIRM (v2 core)** | (1) Amplitude = **bounded LSQ, DELETE `max(LSQ,F/V)`** (star_recovery.py:883–889 — cơ chế ×1108); (2) position = fitted subpixel centroid, không integer cell; (3) **residual gate sửa**: PSF-filtered residual z ≥3.5 **AND** proportional >0.3× blended mới revert (gate 2–3σ cũ false-revert: pure-noise 9×9 max ≈2.7σ); (4) đọc **calibrated + registered frames** (re-prep loop, không combine) — Keys remap giữ amplitude ~1%, PSF fatten → fit geometry trên master, refit amplitude per warped frame; (5) E25 kept-list phải được `stack_fits` trả về (API change fix luôn D1-5/S6). |
| T3 — Saturated wing-refill | **CUT** | Card 30 unclip đã phủ đúng pain này. |
| k-of-N binomial | **DEFER** | Clean-up; gates hiện tại đã tested. |
| Sidecar positions | **ADD** | Header chỉ có counts — cần sidecar bảng vị trí cho PCC-exclude + background sampling + zero-recovery audit. |
| PCC guard | **AMENDED** | Exclude synthetic stars khỏi color fit cần sidecar (trên). |
| Sentinel card 49 | **NO CONFLICT** | sentinel.py quan sát pre-combine; module khác. |

## 1. v2-MINIMAL (ships next — item 26 revised)

1. **T0 config doc** (README/GUI warning khi phát hiện suppression; wide_denoise protocol note).
2. **5 silent-bug fixes**: S1 scale-mismatch (frac≡1.0 silent no-op khi có --bias/--dark/--flat/--normalize), S3 registered-vs-raw (±28px), S4 E25 list, S5 neutral-blend trên equalized bg, S8 zero-recovery no-trace (header + telemetry event bắt buộc) + Gaia-bypass fix (candidates đi qua ĐỦ verification, z_mf floor 1.5 → theo gate chuẩn) + `_world_to_pixel` bare-except → typed.
3. **T2-core**: bounded LSQ amplitude + fitted centroid + amended residual gate + registered calibrated evidence.
4. **Position sidecar** (JSON/FITS table) — phục vụ PCC-exclude + audit.
5. **Default OFF** cho tới khi falsification gate pass.

## 2. Falsification gate (frozen)

F50 harness rerun + **20 sao makemoffat-injected (5-of-40 frames)**, recovery ON:
- 0 vị trí blend lệch >1.5px
- median flux ratio ∈ [0.8, 1.2]
- **max_flux_ratio ≤ 3** (hôm nay: 1108.7)
- S5/S1 canary [0.85, 0.95] không đổi; FP = 0 trên control.

## 3. Sequencing

bugs + T2-core → I-6 (stack_fits trả E25 list) → wire card 34 plate-solve vào recovery/T1b → T1b (sau khi có zeropoint machinery — phụ thuộc PCC). Không xung đột card 49 (Sentinel).

## 4. Nguồn

Digests 50 (SCIENCE — Stetson 1987 DAOPHOT/ALLSTAR closure; starless/recombine; Gaia DR3; Zackay-Ofek §6), 51 (INTERACTIONS — 20 rows, 10 silent bugs, 0/20 interactions pinned by tests), 52 (REA — ASIDeepStack/ASILive không AI không recovery; seestar_alp `wide_denoise:false` + `dnoise_1.rknn` unconditional; OriginStack "Stars are the target"; Siril synthstar/starnet/recombine), 53 (RED — 8 attacks, T1 killed, residual-gate math).
