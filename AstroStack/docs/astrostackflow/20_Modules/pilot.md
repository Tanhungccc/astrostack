---
tags: [module, pilot]
aliases: [pilot, autopilot executor, one brain one pipe, phi công]
cap-nhat: 2026-11-16
nguon: [reports/research_20261106/51_research_card_one_brain_one_pipe.md, reports/research_20261106/52_research_card_rotation_and_model_choice.md, src/astrostack/pilot/plan.py, src/astrostack/pilot/run.py, tests/test_pilot_plan.py, tests/test_pilot_run.py]
---

# pilot/ — bộ não thành quyết định, rồi quyết định thành điểm ảnh

> [!summary] Một câu
> `pilot/` là nơi "một não, một ống" gặp nhau: `plan.py` biến khuyến nghị của
> `ai/agent.py` thành **dữ liệu kiểm toán được** (value + reason + evidence cho
> từng trường), `run.py` đưa dữ liệu đó vào **engine thật** (`fits_stack.stack_fits`)
> và ghi lại đúng những gì đã chạy.

## Hai file, hai việc

| File | Vai trò | Hợp đồng |
|---|---|---|
| `pilot/plan.py` (card 51 M1) | `recommend_config` (19 trường) → `Plan` 14 `EngineChoice` | trường lạ ⇒ **raise** (`RECOMMENDATION_KEYS`); trường chưa nối ⇒ `deferred`, không im lặng; `DECISION_FIELDS` là **bảng duy nhất** liệt kê 14 quyết định (label `registration` ≠ attribute `registration_model`) |
| `pilot/run.py` (card 51 M2 = AP-4) | `resolve_frames → analyze → plan_for → to_stack_kwargs → stack_fits → đọc header → <master>.plan.json` | **một executor**: không nhánh, không fallback RAM pipeline; thiếu frame / key calibration sai / master không ghi ⇒ `StackError` |

## `run.py` làm gì, và tại sao từng bước có mặt

1. `resolve_frames` dùng `fits_io.find_fits_files` — **cùng** cách khám phá file mà
   CLI dùng, để parity bắt đầu từ trước khi combiner chạy (if chỉ khác cách chọn
   file thì điểm ảnh khác nhau mà không ai nghi ngờ `plan`).
2. `analyze` gọi `ImageAnalyzer.analyze_files` — đó là analysis dict mà
   `auto_configure` đang tiêu thụ, không chế thống kê mới. **Nợ có ghi**: đây là
   lượt đọc thứ hai (vi phạm Đ4 của Chronos) — caller đã đo rồi thì truyền
   `analysis=` vào để không đọc lại (có test ghim).
3. `plan_for` = `recommend_config` → `build_plan(..., pinned, rotation_decision)`.
   `pinned` đi suốt: F48 cho autopilot quyền đổi default chạm điểm ảnh, **trừ khi
   user đã chốt tay**.
4. `to_stack_kwargs(plan)` — test introspect chữ ký `stack_fits` nên tham số bị
   đổi tên sẽ chết ở test, không chết ở ca chạy thật.
5. `stack_fits(...)` **và chỉ nó**. Sau đó đọc header ngược lại
   (`STACKMTH`, `NORMALIZ`, `REGMETH`, `REGMODEL`, `WARPCON`, `NSTACK`, `STACKDEV`…)
   — plan nói một đằng header làm một nẻo chính là fallback im lặng, nên phải so.
6. Audit sidecar `<master>.plan.json`: 14 trường × (value, reason, evidence) +
   `deferred` + `pinned` + kwargs thật + số giây. Không có nó, "quyết định này đã
   chạy" chỉ là lời tuyên bố.

## Phát hiện khi làm M2 (đáng giá hơn cả M2)

* **Header không kể hết sự thật**: `stack_fits` ghi `STACKMTH` nhưng **không ghi gì
  cho `normalize`** — một quyết định rescale mọi điểm ảnh mà master không tự khai.
  Đã sửa tại nơi ghi: thêm `NORMALIZ`, và đưa bảng `combine → code` lên
  `fits_stack.COMBINE_HEADER_CODES` để bên kiểm toán đọc **bảng của bên ghi**,
  không chép lại (doctrine #7).
* **S27 — engine tiled không bất biến theo tile**: cùng plan, cùng frame,
  `tile_rows` 96→16 ⇒ **1503 pixel khác, median 0,000 ADU nhưng max 547,9 ADU**.
  Tắt `virtual_dither` mất 43 %, tắt `auto_exclude` không mất gì, `combine=mean`
  **tệ hơn** (2386, max 817,6). ⇒ [[Roadmap — Autopilot tới ảnh đẹp hơn Siril]]
  **AP-21** không được dùng "median = 0" làm gate, vì Chronos biến tile size thành
  núm RAM theo thiết kế. Tripwire: `test_tile_geometry_changes_pixels_tripwire_for_S27`.
* **Test tự sửa 2 lần**: một dòng assertion tính `|a[chọn]|` (quên trừ `b`) báo
  "lệch 119,83 ADU" = đúng mức trời của frame tổng hợp; và test ban đầu so hai
  cửa ở **hai chế độ tile khác nhau**. Bài học: parity phải nói rõ *cái gì* được
  giữ bằng nhau, và **trừ trước khi mask** (NaN là trạng thái — S22).

## Parity M2 đã đạt

Một `Plan`, kwargs giống nhau, hai cửa (`run` và `stack_fits` trực tiếp):
median = max **|Δ| = 0,000 ADU**, corr = 1,0, NaN coverage giống nhau —
`tests/test_pilot_run.py` (15 test).

## Chưa xong (M3–M5, theo card 51 §4)

* M3: `cli_advanced stack`, `agent`, GUI worker → gọi `pilot.run`;
  `IntegratedPipeline.process()` chỉ còn cho preview.
* M4: ma trận card 50 không lùi sau mỗi bước.
* M5: dẹp đường ống thừa (`StreamingStack`…) — grep-verified, không xóa trước khi có bằng chứng.


## M3a (2026-11-16) — cửa agent đã đi qua đây, và audit phân biệt "quyết định" với "đã áp dụng"

`AstroStackAgent.auto_process` → `pilot.run.run()` → `stack_fits`.  Trước đó cửa
này dựng `ProcessingConfig` rồi gọi `IntegratedPipeline.process` (S24): não đi dây
cái ống **yếu hơn**.  Test: `tests/test_agent_pilot_route.py` (5 case, đỏ trên code
cũ; có fixture chặn `IntegratedPipeline.process` = fail để không ai nối lại ngầm).

`run()` thêm `progress_callback`, `RunResult.frames_kept/frames_excluded` (đọc
`NSTACK`/`NEXCL` từ **header master**, không đếm phía gọi — F50), `not_applied`,
`gate_claim`.

> [!warning] decided ≠ applied (S31)
> `plan.EXECUTED_LABELS` liệt những trường mà giá trị thực sự vào kwargs của
> `stack_fits`.  Phần còn lại — đo hôm nay: `engine`, `quality_threshold`,
> `drizzle_engine`, `colour`, `finish` — in trong sidecar với `applied=false` và
> `[NOT APPLIED ...]`.  Lý do phải nói thẳng: fused được dispatch từ
> `cli.py:1563-1664` chứ không phải từ `stack_fits` ⇒ `pilot.run` **chỉ tiled**;
> và `stack_fits` không có bước denoise nào ⇒ `finish=noise2astro` từng là lời
> hứa không ai thực hiện.  Danh sách này **được suy ra bằng test** (nhiễu từng
> trường, xem kwargs nào nhúc nhích), không được sửa bằng tay.

> [!note] Hệ quả thật của M3a (không phải lỗi ẩn)
> RAM path từng áp palette narrowband, PCC, RL deconv, deblend, auto-finish,
> export.  `stack_fits` không làm gì trong số đó ⇒ cửa agent **mất** các dịch vụ
> này.  Nâng chúng thành service cấp-file là **M3b**, rồi mới nối `cli_advanced`.

## Liên kết

[[registration]] (card 52 `registration.model` là thứ `plan` phân xử) ·
[[fits_stack]] (engine duy nhất) · [[Bản đồ module]] ·
card 51 §5.3 · card 52 §4 · [[Nợ kỹ thuật và rủi ro]] S22/S26/S27/S30/S31

> [!warning] Chính lượt chạy thật của M2 (4 frame Helix qua `pilot.run`) mới lộ ra
> **card 53 / S28**: plan chọn `warm_fraction=0.3`, và bước sửa cosmetic đó làm
> `n_stars 163→81`, `fwhm +14,6 %`. Executor đúng + quyết định sai = vẫn ra ảnh
> sai; audit sidecar sinh ra để loại sai lầm thứ hai nhìn thấy được.
