# Card 45 — Blind solve PoC: grid-scan toàn trời từ pack, seed-optional

**Date:** 2026-11-15 · **Status:** draft — PoC next session
**Depends on:** card 43 (triangle matcher, cross-check, recentering),
card 42 (pack even-density), card 43 §10 (raw-pool config).

## 1. Bài toán

Hiện solve cần seed (RA/Dec ± scale). Siril cũng cần (near-search cone
trong prefs). Blind solve = không cần seed gì cả — chỉ detections + pack.
Điểm khác biệt lớn nhất so với Siril (họ không có lối này).

## 2. Ý tưởng (mọi mảnh ghép đã có)

**Stage A — scale prior từ even-density (đo được):**
Pack even-density (≤127 sao/level-8 pixel, arXiv 2501.12466). Gọi σ(m)
= mật độ sao (sao/deg²) đo trực tiếp từ pack cho từng mag-limit (measured
card 42 §7: conesearch trả n sao trong r deg² → σ = n/(πr²) — mượt theo mag).
Detections N sao trên frame W×H px. Nói N sáng nhất của frame ≈ N sao sáng
nhất catalog trong frame ⇒ N ≈ σ(m_completeness)·A_deg² và
A_deg² = W·H·s²/1.296e8 (s = "/px) ⇒ **s = sqrt(N·1.296e8/(σ(m)·W·H))**.
Cần m_completeness — quét s theo m từ 12→16, mỗi s chạy Stage B với
catalog slice mưới m; chấp nhận s mà cross-check PASS. Đo trước: detect
density thực tế của 4 master vs pack density (calibration factor detection
pipeline) — bảng trong §6.

**Stage B — coarse seed grid:**
Grid spacing = FOV/2 (từ s·W·H). Với mỗi grid point:
- Catalog slice: pack level-8 tiles của pixel đó (pack rows = spatial
  tiles — đọc từng tile O(127), KHÔNG conesearch toàn pack);
- Matched cheap: chỉ 3 tam giác brightest-6 detections × brightest-12
  catalog của tile (C(6,3)×C(12,3) = 4400 ratio-signatures — µs mỗi tile);
- Vote ratio-signature vào accumulator (side-ratio invariant, mirror-pair
  như card 43 §1.3). Grid point nào vote > 3 → Stage C.

**Stage C — fine solve:** triangle matcher hiện có với seed = grid point,
scale prior ±20% từ Stage A, raw-pool + cross-check card 43. Mỗi candidate
~19s (NGC 7023 đo được); chỉ vài candidate cần fine solve.

## 3. Chi phí dự kiến (measure-first: PoC đo thật rồi mới chốt)

- Stage B: ~41253 deg²/(FOV/2)² grid points × ~0.1ms = < 1 phút cho
  FOV 2°. Pack tiles: 12288 tiles × 127 records ≈ 156k dòng duyệt tuần tự
  (file-local index per chunk — card 42 §3 chunked layout).
- Stage C: 1-5 candidates × ~20s.

## 4. Risks

- Even-density có outlier: Milky Way bulge tiles đầy 127, pole thưa —
  σ(m) đo PER-TILE rồi lấy median; grid point có tile density lệch >2×
  median → bỏ (thiếu sao vẫn xử lý được vì chỉ cần brighter pool).
- Mosaic-ghost detections (card 43 §10) làm signature nhiễm — cross-check
  full-list của card 43 chặn nghiệm giả cuối cùng.
- Detection completeness mag khác theo master (kappa fusion) — Stage A
  quét s theo m thay vì cố định m (§2).

## 5. Deliverables

1. `scripts/bench_blind_solve_20261115.py`: PoC trên NGC 7023 + M33
   (2 master không WCS, seed ĐỌC từ solved-WCS để SCORING thôi — solve
   không được dùng).
2. Nếu PoC pass: module `celestial/plate_solving/blind.py` + dispatcher
   `solve_plate(method="blind")` (dùng khi seed missing — GUI giúp được
   user: "kéo ô sky để chỉ vùng" là fallback UX, không phải bắt buộc).

## 6. Calibration data cần đo trước (đầu PoC)

- Detection density thực tế 4 master (N trong FOV, mag-completeness ước
  bằng nhiễu nền) vs pack σ(m) — hệ số hiệu chỉnh Stage A.
- Stage B hit-rate: grid point đúng có vote > 3 trên NGC 7023 (thử trước
  trên true center).
