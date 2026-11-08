# Nghiên cứu lớn — Denoise master: chốt kiến trúc dual-mode (2026-11-08)

Tổng hợp từ 3 digest: B1 (truyền thống), B2 (AI), B3 (thứ tự/kết hợp)
+ Phase-0 đo thật. Mọi số đều có nguồn [M]/[V]/[C] trong digest tương ứng.

---

## 1. Chốt Option 1 — Truyền thống (DEFAULT)

**Pipeline P1 (khuyến nghị default, zero-gate-risk):**
```
cosmetic (per-frame) → star-masked W à-trous (W1–W3, k-sigma soft)
→ NLM finish → background extraction → …
```
- **Star mask BẮT BUỘC** cho mọi bước denoise (B3: hiện NLM/EPF/wavelet
  KHÔNG có star mask — lỗ hổng).
- **Không** background subtraction trước denoise (z-clip sẽ bias BM3D).
- **Deconv giữ sau denoise** (khớp Siril docs "a little noise reduction before
  deconvolution", VST modulation 50–60%).
- **BM3D = opt-in, có gate** (B1: đo 0.866 @ 8 ADU < 0.90; bias failure, không
  phải noise failure). Cấm tổ hợp BM3D∘wavelet (compound ring bias).

## 2. Chốt Option 2 — AI (user-chọn, tên mới)

**Model mới "Alcyone" (user chốt):**
- U-Net 4 tầng 24/48/96/192 (~1.5–2.5M params, RF 64–96px) — B2.
- Train: synthetic pretrain (Moffat + Poisson theo PAU) → NGC7293 + M45
  multi-field → deploy-time LoRA (recipe PAU: ELU(α=0.1) bounded-output +
  aperture-flux losses L_pb/L_pd; bỏ PN2V likelihood — nhạy tương quan).
- Transfer từ model tải về (distillation teacher SwinIR-M / Real-ESRGAN wdn)
  — user tự tải, tôi convert + REA phân tích.
- Compute: 15–25 phút/10k iters trên RTX 5060.

## 3. Thứ tự tổng thể (không triệt tiêu)

1. cosmetic (trước denoise — Siril docs)
2. star recovery (master, pre-postprocess)
3. ghost/transient fill (per-tile)
4. gradient/curvature removal (giữ sky)
5. **denoise** (P1/W star-masked; AI mode thay bước này)
6. deconv (RL-FFT/Wiener)
7. neutralize/SCNR → stretch

`wavelet→NLM` là chiều không triệt tiêu; `NLM→wavelet` phí wavelet vào
tương quan; `BM3D∘wavelet` thứ tự nào cũng compound bias.

**Đo thật (harness `--chain`, 6 frames, σ58, star-mask ON):**

| Chain | recovery frac @8 ADU | signal-recovery frac | SNR_den @8 |
|---|---|---|---|
| wavelet→NLM (P1) | **0.803** | 0.981 | 70.9 |
| bm3d→wavelet | 0.754 | 0.852 | 148.3 |
| nlm→wavelet | 0.590 | 0.754 | 128.1 |

→ Xác nhận: P1 là hướng an toàn nhất; NLM→wavelet là tệ nhất (phí
wavelet); BM3D→wavelet compound ring bias (0.852 < 0.98).

## 4. Gate (án lại cho cả 2 mode)

- faint-flux recovery ≥0.90 (inject_recover_ring)
- ring SNR ≥0.931 scoreboard
- canary star flux 0.8–1.2
- background σ tăng ≤10%, hot pixels không tăng
- ΔE2000 ≤2 (post-WB)
- hallucination audit (injection + hard negatives) — riêng cho AI mode

## 5. Việc cần làm tiếp theo

- [ ] Commit sliver: `denoise/bm3d.py` + `inject_recover_ring.py --denoise-mode bm3d|n2v` + card 55 rev 3
- [ ] Mở rộng harness `--chain` + `--no-star-mask` (B3 §5)
- [ ] Wire star mask vào denoise (P1)
- [ ] Quyết định tên + build Alcyone (B2 §3) sau khi có model teacher tải về
