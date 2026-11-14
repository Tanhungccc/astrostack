# PLAN — Bài học từ các lab AI lớn → áp dụng cho Alcyone (2026-11-09)

> Nguồn verified: OpenAI Evals/GPT-4 TR, BIG-Bench (2206.04615), Chinchilla (2203.15556),
> sycophancy (2310.13548), Sleeper Agents (2401.05566), Llama-2 (2307.09288).
> Điểm giao với lý thuyết: Bayes/matched-filter định nghĩa *statistic mục tiêu*;
> kinh nghiệm lab định nghĩa *discipline vận hành*.

## Ánh xạ → hành động (chọn lọc)
1. **Eval = artifact quan trọng nhất, viết trước khi đổi code** → battery vN đóng băng, hash trong git; mọi commit train phải pass.
2. **Inspect mẫu + eye review định kỳ** (GPT-4 TR) → sau mỗi run: dump 5 master xấu nhất + metrics; eye weekly.
3. **Contamination check** (GPT-4 TR; BIG-Bench canary) → canary GUID trong battery; M87 holdout + họ synthetic unseen NIÊM PHONG.
4. **Metric bền ngắn, dễ bị game** (BIG-Bench) → battery = probe, không phải sản phẩm; thêm probe giữa experiment, không bao giờ giữa run.
5. **So sánh cố định budget, nhiều run** (Chinchilla) → đã có: ≥5 seeds × 2 runs, log cả fail, không best-of-k.
6. **Reproducibility = pin mọi thứ** → run header JSONL ghi torch/numpy/cupy/seed/weights/split hash.
7. **Monitor sức khoẻ train** (grad norm, NaN) → telemetry per-loss + alert hook; kill nhanh.
8. **Thí nghiệm nhỏ trước run to** → smoke 100 steps trước khi cầm GPU 8GB.
9. **Giữ last-green checkpoint, regression-gate mọi candidate** → auto-rollback nếu battery tụt.
10. **Data flywheel từ eval failures** → master thật fail → bổ sung vào calibration synth/σ/PSF + fine-tune pool.
11. **Distill từ teacher lớn khi có** → vẫn pre-gated (beat model hiện tại).
12. **Fine-tune có kiểm soát** (LoRA-style, LR nhỏ, early-stop on battery).
13. **Ship theo eval, không theo "cảm giác"** → chỉ ship khi battery xanh 2 runs liên tiếp + eye sign-off.

## Khi "metric pass nhưng ảnh xấu" (mirror canary-vs-eye)
→ Không phải mâu thuẫn: battery thiếu probe. BLOCK progress, xem eye veto là gate thật, thêm probe vào vùng fail (top/tail-decile, không phải mean).

## Giải quyết xung đột lý thuyết vs thực hành
1. Lý thuyết định nghĩa statistic; practice định nghĩa curriculum loss → giữ L2 + MF/flux làm eval; thêm loss-term chỉ như auxiliary có ablation đo.
2. Cược inductive bias + data richness, không cược capacity → giữ 1.1M; mở rộng synthetic (multi-σ, correlated noise, PSF variation). Nếu gap thật còn → thêm head phụ (dự đoán local σ/PSF) trước khi đổi loss.
3. Fine-tune làm hỏng → sửa dữ liệu trước (calibrate synth theo residual thật; thêm fail frames vào pool); mọi intervention qua battery đông băng.

## Nhịp vận hành 2 tuần tới
- Thứ 2: pre-register 1 experiment (seeds + thresholds).
- Thứ 4: telemetry check (grad/NaN; canary mới nhất).
- Thứ 6: chạy battery (≥5 seeds × 2), eye-review top/bottom 5, cập nhật card + run journal.
- Abort: NaN/grad spike (tức thì) · battery fail 2 runs liên tiếp (stop+rollback) · eye veto · OOM/timeout · không cải thiện sau N burns kế hoạch.
