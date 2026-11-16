---
tags: [hub, phuong-phap]
aliases: [Phương pháp dự án, Cách làm, The Method, Bản đồ phương pháp]
cap-nhat: 2026-11-16
nguon: [AGENTS.md, "docs/astrostackflow/60_Research/Chiến lược vượt Siril.md", "docs/astrostackflow/60_Research/Kiểm kê thuật toán và kế hoạch vượt Siril.md", "docs/astrostackflow/00_Index/Roadmap — Autopilot tới ảnh đẹp hơn Siril.md", "reports/research_20261106/50_research_card_beauty_metrics_harness.md"]
---

# Phương pháp của dự án, trong một trang

> [!summary] Một câu
> **Nghiên cứu → đo → nối vào đường ống → chốt bằng nghiệm thu → làm cho nhanh.**
> Không phải "hybrid" hay thuật ngữ mới: đó chính là vòng lặp mình đã dùng từ đầu — tìm phương pháp tốt nhất để đánh bại Siril, rồi *kết hợp* chúng thành một pipeline chạy được bằng một lệnh.

## 1. Năm bước (tên chính thức, dùng thống nhất từ giờ)

| # | Bước | Làm gì | Sản phẩm | Không được bỏ qua |
|---|---|---|---|---|
| 1 | **Nghiên cứu** | Mở thẻ nghiên cứu cho từng phương pháp: công thức + nguồn (paper/Siril file:line/số đo) | `reports/research_*/NN_research_card_*.md` | code trước khi có thẻ = không được duyệt |
| 2 | **Đo** | Chạy phương pháp đó *đối đầu với Siril* trên dữ liệu thật, bằng cùng một thước | `qc/beauty_metrics.py` + `scripts/bench_vs_siril_*.py` → ma trận 8 số | cảm nhận, ảnh xem bằng mắt |
| 3 | **Nối** | Đưa phương pháp vào **một đường ống duy nhất** để autopilot ra lệnh được | `pilot/plan.py` → `stack_fits`/postprocess | tính năng chỉ tới được bằng cờ CLI thủ công |
| 4 | **Chốt** | Nghiệm thu: parity CPU↔GPU, không lùi số đo, test ghim golden vector | `tests/…`, header HISTORY, telemetry | "chắc là được" |
| 5 | **Tăng tốc** | Profile dòng chảy → bỏ đọc lặp / chặn đồng bộ → đo lại | số giây/frame trước-sau | tối ưu khi chưa biết chỗ nghẽn |

**Quy tắc từ vựng** (dứt điểm dùng một tên):

| Thuật ngữ chính thức | Nghĩa | Tên cũ bị bỏ |
|---|---|---|
| **Tuyển chọn theo đo lường** | tên gọi của **cả phương pháp** (thay cho "best-of-breed" tiếng Anh-Lỏ): nghiên cứu → chọn method tốt nhất cho từng khâu **bằng số đo đối đầu**, không bằng danh tiếng | "best-of-breed", "hybrid methods" |
| **Đường ống có điều tiết** (*Bounded–Backpressure Pipeline*) | tên gọi của **tầng quản lý dòng chảy dữ liệu**: mỗi chặng nối nhau bằng **hàng đợi có trần**, đọc trước 1–2 batch, giải phóng buffer ngay khi dùng xong, không chờ GPU/CPU ở vòng nóng, ghi từng tile | "pipeline thường", "streaming", "data flow", "one brain one pipe", "body" |
| **giai đoạn (stage)** | một chặng trong đường ống, có vào/ra + ngân sách riêng (RAM, giây/frame) | "phase", "pass" khi nghĩa là stage |
| **chính sách (policy)** | bảng quyết định: tín hiệu đo → giá trị chọn, theo regime | "não", "brain", "agent" khi nghĩa là luật |
| **điều phối (orchestration)** | ai cấp phát bộ nhớ / luồng / hàng đợi cho các stage — 4 luật ở §1b | "manager", "coordinator" |
| **thẩm định (gate)** | chốt chặn có số: đạt thì đi tiếp, không thì từ chối có lý do | "guard", "arbitration", "veto" trộn lẫn |
| **thước (harness)** | bộ đo đối đầu Siril, xuất ma trận 8 số | "scorecard", "bench" chung chung |
| **thẻ (card)** | tài liệu nghiên cứu + bằng chứng | "note", "report" |

### 1b. Bốn luật của **Đường ống có điều tiết** (tên gọi hằng ngày: **ống điều tiết**)

| # | Luật | Nghĩa cụ thể trong AstroStack | Vi phạm thì sao |
|---|---|---|---|
| Đ1 | **Hàng đợi có trần** (bounded queue) | số frame/chunk chờ giữa hai stage bị giới hạn theo **ngân sách RAM**, không phải vô hạn | RAM tăng theo số frame → 800 frame 4K là OOM |
| Đ2 | **Dồn ngược (backpressure)** | stage sau chậm thì stage trước **dừng đọc**, không xếp đống thêm | queue phình + swap, trông như "chậm dần" |
| Đ3 | **Chồng lấp I/O ↔ tính toán** | đọc trước 1–2 batch trong khi GPU warp/accumulate; không `.get()`/`.result()` trong vòng nóng | GPU chờ đĩa, đĩa chờ GPU |
| Đ4 | **Một khung hình chỉ được đọc một lần** | mọi thống kê (chất lượng, sàng khung, đăng ký, normalization) đi trên **cùng một stream** | đọc lặp = thời gian gấp đôi, chính là cái đã đo: 42 % thời gian stack 12 frame |

Đây không phải phát minh gì mới — nó là **producer–consumer + bounded buffer + backpressure**, tên chuẩn trong ngành. Chỉ là từ giờ gọi thống nhất **ống điều tiết**.

## 2. Vì sao mấy phiên gần đây toàn là ống nước, không phải thuật toán

Vì bước **3 (Nối)** đang nợ, và nó chặn mọi thứ sau đó. Số đo được, không phải cảm giác:

| | |
|---|---|
| Phương pháp hiện đại đã thu thập | **22** (card 50 §2.5) |
| Autopilot với tới được hôm nay | **7** (+3 phải bật tay) — 12 cái bị khoá ngoài, gồm IKSS normalization, auto-exclude khung hỏng, 5/9 kiểu combine, **fused engine**, **drizzle v2**, PCC v1/v2/SPCC, guard chống master mất sao |
| Não sinh 19 khuyến nghị, engine tiêu thụ | **10** (7 cái bị vứt: `debayer_method`, `denoise_method`, `deconv_method`, `source_extraction`, `quality_mask`, `device`, `tile_mb`) |
| Số lần đối đầu Siril có số | **4 field × 20 frame** (2026-11-16) |

Nghĩa là: *kết hợp các phương pháp tốt nhất* — cái lõi của phương pháp — hiện chưa xảy ra, vì mỗi phương pháp tốt đang nằm ở một đường ống khác nhau.

## 3. Kết quả đối đầu đầu tiên (nói thật, không tô)

| Trục | Ta so Siril | |
|---|---|---|
| Độ nét `fwhm_px` | **thắng cả 3 field** (−1.8…−3.9 %) | ✅ |
| Độ phẳng nền `bg_gradient_pct` | **thắng cả 3** (tốt hơn 1.6–2.4×) | ✅ |
| Không bó tay ở field sao thưa | **thắng** (NGC 7023: Siril báo `only 5 stars … require at least 6`, ta ra master) | ✅ |
| Nhiễu `snr_per_sqrt_s` | hoà | ~ |
| Màu nền `delta_e_sky` | **thua 3–8×** | ❌ AP-18 |
| Số sao giữ được `n_stars` | **thua 19–25 %** ở Helix | ❌ AP-19 |

**Tốc độ** — chỗ này phải nói thẳng vì nó ngược ký ức "nhanh chưa từng có":

- Với **stack lớn**, fused engine của ta đo **11× nhanh hơn đường tiled của chính ta**: 50 frame 4K, nhân xếp chồng 1,80–1,90 s (warm) so với 21,0 s; **nhưng CLI wall chỉ 8,5 s** — tức ~6,6 s là **chi phí cố định**, không phải thuật toán (`docs/21_ADR_ENGINE_DEFAULT.md:92`).
- Với **stack nhỏ 20 frame**, ta đang **chậm hơn Siril**: 6,1–20,1 s so với 3,3–3,7 s (harness đo, cùng máy). Profile một run fused 12 frame (bật profiler, chỉ để so tỉ lệ) trong 2,83 s của `stack_fused_gpu` thì **1,18 s (42 %) là lượt sàng khung trước stack — nó đọc lại toàn bộ frame lần hai** (`_run_ramp_gate`, `fused_gpu.py:942`), 0,89 s là lượt đọc–đăng ký–xếp chồng thật (có prefetch 1 batch), 0,92 s là tải kết quả về + ghi file; cộng **0,77 s** WCS bootstrap ở tầng CLI (`cli.py:1265`) chạy vô điều kiện.
- ⇒ "nhanh chưa từng có" là mục tiêu **còn mở**, thuộc bước 5, và chỗ nghẽn đã được gọi tên bằng số: **đọc hai lượt + chi phí cố định**, không phải kernel.

## 4. Vậy từ giờ làm gì, theo đúng năm bước

| Bước | Việc đang mở | Xong khi |
|---|---|---|
| 3 Nối | AP-4 (M2/M3): `pilot/run.py` điều khiển `stack_fits`; AP-7 bỏ hardcode `registration="star"` (đang tự khoá drizzle v2) | `astrostack process` ra master **trùng** `astrostack stack` (median \|Δ\| = 0); 12 ô ❌ trong §2.5 card 50 hoặc thành ✅ hoặc có lý do hoãn rõ ràng |
| 5 Nhanh | **AP-21** (mở): áp 4 luật Đ1–Đ4 — **một lượt đọc duy nhất** cho sàng khung, WCS bootstrap có điều kiện, hàng đợi đọc có trần theo RAM, cắt chi phí cố định CLI (~6,6 s cho 50 frame theo ADR 21) | 20 frame 4K ≤ Siril trên cùng máy; 50 frame wall CLI tiệm cận 1,9–3 s; số trước/sau ghi trong thẻ |
| 1+3 Chờ (user xếp sau) | **AP-22**: model AI **Alcyone** đã train (`astro_models/alcyone.onnx` + `alcyone.json`) nhưng chưa vào ống điều tiết (denoise/deconv bước 3) | *deferred* — làm sau khi ống đã đúng & đã nhanh; khi làm phải có gate ΔE/FWHM theo regime |
| 2+4 Đo/Chốt | AP-18 (màu), AP-19 (số sao) | `delta_e_sky` ≤ Siril; `n_stars` ≥ Siril mà **không** mất FWHM |
| 1 Nghiên cứu | AP-20 chính sách theo **regime** (OSC/narrowband/alt-az/sky-limited…), mỗi regime ngưỡng đo trên đúng dữ liệu của nó | không còn ô "vay ngưỡng" trong bảng quyết định |

> [!tip] Khi thấy lạc
> Mở trang này, hỏi đúng 4 câu: **(1)** phương pháp nào? **(2)** đã đo đối đầu Siril chưa? **(3)** autopilot với tới chưa? **(4)** có gate + số giây chưa? Thiếu câu nào thì làm câu đó — đó là toàn bộ phương pháp.

## Liên kết

[[AstroStack Brain]] · [[Roadmap — Autopilot tới ảnh đẹp hơn Siril]] · [[Chiến lược vượt Siril]] · [[Kiểm kê thuật toán và kế hoạch vượt Siril]] · [[Nợ kỹ thuật và rủi ro]] · [[Coding doctrine]] · [[Bản đồ báo cáo và research]]

> [!question]- Tự kiểm tra
> 1. Năm bước của phương pháp, và mỗi bước cấm bỏ qua điều gì?
> 2. Vì sao 22 phương pháp đã thu thập mà autopilot mới dùng 7 — đó là lỗi của thuật toán hay của bước nào?
> 3. Ta nhanh hơn hay chậm hơn Siril ở 20 frame? Nguyên nhân cụ thể là gì (số, không phải tính từ)?
