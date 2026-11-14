# PATCH 0001 — Alcyone P0 (normalisation contract + augmentation mask)

Trạng thái: **đã verify, CHƯA apply vào working tree**. Áp bằng:

```bash
cd D:/tapcode/AstroStack
git apply reports/research_20261109/patches/0001-alcyone-p0.patch   # dry-run: --check
py -3.13 -m pytest tests/test_alcyone_contract.py -q
```

Patch chạm 4 file, +118/−46 dòng (163 dòng diff):

| File | Sửa gì |
|---|---|
| `scripts/train_alcyone.py` | (a) weight map **flip cùng ảnh** trong `_batch_from_crops`; (b) sidecar ghi `normalisation="sigma"`, `sigma`, `sky="per-image median"` |
| `src/astrostack/ai/onnx_denoise.py` | `denoise_tiled(..., sigma=None, sky=None)` — chuẩn hoá `(x−sky)/sigma` và giải chuẩn hoá `out·sigma+sky`; `scale` chỉ còn là đường legacy |
| `src/astrostack/integration/pipeline.py` | đọc sidecar, chọn **sigma** nếu có (`normalisation`/`sigma_ref`), fallback `scale` cho model N2V cũ |
| `src/astrostack/gui/main_window.py` | như trên (đường AI denoise của GUI) |

## Vì sao

**Bug A (augmentation).** `xi/yi` được `rot90` + flip nhưng `w` chỉ `rot90` → với p=0.5 crop bị flip, mask nằm ở vị trí gương: anomaly (CR/hot-pixel/streak/vùng knockout) **lọt vào loss**, còn vùng sạch bị zero-hoá gradient. Đo trên crop test 16×16: **4/4 pixel CR lọt** với mọi `rot90 k`.

**Bug B (normalisation).** Train dùng `z=(x−median)/σ` (σ=2.8). Đường ship dùng `z=x/scale` với `scale=2769.47` (99.9th percentile, di sản N2V) và **không trừ sky**. Đo trên patch 256² của master NGC7293 thật: `median(out−in) = −154.4 ADU`, high-frequency `8.061 → 40.159 ADU` (×5). Battery G1–G7 không bắt được vì `_denoise_master` dùng đúng normalize của train.

## Kết quả sau patch (đo lại, model `run_s1/alcyone.onnx`, CPU)

| Đường | bias median | noise high-freq | nhận xét |
|---|---|---|---|
| **sigma (mới)** | **−0.144 ADU** | 2.878 → 2.456 (×0.853) | đúng contract, không lệch, giảm nhiễu |
| scale (legacy) | **−859.5 ADU** | 2.878 → 29.552 (**×10.3**) | lỗi cũ, giữ lại chỉ để tương thích |

## Phạm vi

- **Không** sửa: stacker (master mất sao — xem `RESEARCH_STACK_AUDIT_20261109.md`), σ=2.8 vs σ master ≈8.3, canary 1-realization, teacher/KD.
- Ảnh hưởng: Bug A chỉ tác động **run train mới** ⇒ áp trước seed 3 là seed 3/4 học đúng mask; Bug B chỉ tác động **inference** ⇒ áp lúc nào cũng được, không ảnh hưởng run đang chạy.
- Model cũ (runB, run_s1..s4) **không cần train lại** để hết lỗi bias: sidecar của chúng có `sigma_ref` nên patch tự chọn đường sigma.
