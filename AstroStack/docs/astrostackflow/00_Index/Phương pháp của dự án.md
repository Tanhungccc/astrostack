---
tags: [hub, phuong-phap]
aliases: [Phương pháp dự án, Cách làm, Chronos, The Method, Bản đồ phương pháp]
cap-nhat: 2026-11-16
nguon: [AGENTS.md, "docs/astrostackflow/60_Research/Chiến lược vượt Siril.md", "docs/astrostackflow/60_Research/Kiểm kê thuật toán và kế hoạch vượt Siril.md", "docs/astrostackflow/00_Index/Roadmap — Autopilot tới ảnh đẹp hơn Siril.md", "reports/research_20261106/50_research_card_beauty_metrics_harness.md", "reports/research_20261106/51_research_card_one_brain_one_pipe.md", docs/21_ADR_ENGINE_DEFAULT.md]
---

# Phương pháp của dự án, trong một trang

> [!summary] Một câu
> **Tuyển chọn theo đo lường**: nghiên cứu → chọn phương pháp tốt nhất cho từng khâu **bằng số đo đối đầu với Siril** → nối tất cả vào **Chronos** (đường ống có điều tiết) → chốt bằng gate → rồi mới tăng tốc.
> Năm bước: **Nghiên cứu → Đo → Nối → Chốt → Nhanh**.

## 1. Từ vựng chính thức (dùng thống nhất, không chế tên mới)

| Thuật ngữ | Nghĩa | Tên cũ bị bỏ |
|---|---|---|
| **Tuyển chọn theo đo lường** | tên **cả phương pháp** (thay cho "best-of-breed"): method cho từng khâu được chọn vì *đo thắng*, không vì danh tiếng | "best-of-breed", "hybrid methods" |
| **CHRONOS ⏳ — đường ống có điều tiết** | tên **tầng quản lý dòng chảy dữ liệu** (do user chốt 2026-11-16): các chặng nối nhau bằng **hàng đợi có trần**, đọc trước 1–2 batch, giải phóng buffer ngay, không chờ GPU/CPU ở vòng nóng, ghi từng tile. Chronos (Θρόνος) = thời gian nguyên thủy: bản chất của điều tiết là quyết định **thời điểm** — khi nào đọc, khi nào dừng, khi nào nhường | "pipeline thường", "streaming", "data flow", "one brain one pipe", "body" |
| **giai đoạn (stage)** | một chặng trong ống, có vào/ra + ngân sách riêng (RAM, giây/frame) | "phase", "pass" khi nghĩa là stage |
| **chính sách (policy)** | bảng quyết định: tín hiệu đo → giá trị chọn, theo regime | "não", "brain", "agent" khi nghĩa là luật |
| **điều phối (orchestration)** | ai cấp phát bộ nhớ / luồng / hàng đợi cho các stage | "manager", "coordinator" |
| **thẩm định (gate)** | chốt chặn có số: đạt thì đi tiếp, không thì **từ chối có lý do** | "guard", "arbitration", "veto" trộn lẫn |
| **thước (harness)** | bộ đo đối đầu Siril, xuất ma trận 8 số | "scorecard", "bench" chung chung |
| **thẻ (card)** | tài liệu nghiên cứu + bằng chứng | "note", "report" |

### 1b. Bốn luật của Chronos (gọi tắt: **luật của Chronos = Đ1–Đ4**)

| # | Luật | Nghĩa trong AstroStack | Vi phạm thì sao (đã đo) |
|---|---|---|---|
| **Đ1** | Hàng đợi có trần (bounded queue) | số frame/chunk chờ giữa hai chặng bị giới hạn theo **ngân sách RAM** | RAM tăng theo số frame → 800 frame 4K là OOM |
| **Đ2** | Dồn ngược (backpressure) | chặng sau chậm thì chặng trước **dừng đọc** | hàng đợi phình + swap, symptom là "chậm dần về cuối" |
| **Đ3** | Chồng lấp I/O ↔ tính toán | đọc trước 1–2 batch trong khi GPU warp/accumulate; **không** `.get()`/`.result()` trong vòng nóng | GPU chờ đĩa, đĩa chờ GPU |
| **Đ4** | **Một khung hình chỉ đọc một lần** | mọi thống kê (chất lượng, sàng khung, đăng ký, normalization) đi trên **cùng một stream** | **đang vi phạm**: lượt sàng khung đọc lại toàn bộ frame = **1,18 s trong 2,83 s** của run fused 12 frame (**42 %**) |

Đây không phải phát minh mới — nó là **producer–consumer + bounded buffer + backpressure**, tên chuẩn trong ngành; **Chronos** chỉ là cái tên để cả nhóm gọi đúng một thứ.

### 1c. Họ tên quanh Chronos (chỉ đặt khi module ra đời, không phong tước cho thứ chưa có code)

| Vai trò | Tên | Lý do | Chờ ở |
|---|---|---|---|
| Ống điều tiết | **Chronos** ✅ đã chốt (F51) | điều tiết = quyết định thời điểm | AP-21 |
| Gate thẩm định | **Ananke** (Tất Yếu) | vợ Chronos trong thần thoại Orphic; không tất-yếu thì bị bác | AP-8 |
| Ngân sách RAM/buffer | **Mnemosyne** (Ghi Nhớ) | giữ đúng thứ đáng giữ | AP-21 |
| Chính sách / autopilot | **Metis** (Trí Liệu) | mẹ của Athena: chọn nước đi | AP-20 |
| Thước đối đầu Siril | *giữ nguyên* `qc/` + card 50 | đổi tên chỉ cho đẹp là xáo trộn vô ích | — |

> [!note] Va chạm ngoài repo (nói trước cho khỏi bất ngờ): **Amazon Chronos** (workflow scheduler) và **Chronos** (mô hình dự báo chuỗi thời gian của AWS) đã tồn tại trong ngành. Không ảnh hưởng vì đây là tên module nội bộ; nếu sau này công khai thì gọi rõ **"AstroStack Chronos"**.

## 2. Vì sao mấy phiên gần đây toàn là ống nước, không phải thuật toán

Vì bước **Nối** đang nợ, và nó chặn mọi thứ sau đó. Số đo được, không phải cảm giác:

| | |
|---|---|
| Phương pháp hiện đại đã thu thập | **22** (card 50 §2.5) |
| Chronos/autopilot với tới hôm nay | **7** (+3 phải bật tay) · **12 bị khoá**: IKSS normalization, auto-exclude khung hỏng, star-support provenance, **5/9 kiểu combine**, tiled+fused, **drizzle v2**, PCC v1/v2/SPCC, white-reference tự chọn, RL deconv, guard chống master mất sao |
| Não sinh bao nhiêu khuyến nghị / engine tiêu thụ | **19 / 10** — bị vứt: `debayer_method`, `denoise_method`, `deconv_method`, `source_extraction`, `quality_mask`, `device`, `tile_mb` (`agent.py:616-635` vs `678-715`) |
| Vòng lặp tự khoá | não hardcode `registration="star"` (`agent.py:472`) mà `registration_model != "star"` là 1 trong 14 điều khoản drizzle-v2 (`cli.py:1713-1741`) ⇒ **mỗi lần khuyên drizzle là tự chặn engine drizzle tốt nhất** |

Nghĩa là: *kết hợp các phương pháp tốt nhất* — cái lõi của phương pháp — chưa xảy ra, vì mỗi phương pháp tốt đang nằm ở một đường ống khác nhau.

## 3. Kết quả đối đầu đầu tiên (nói thật, không tô)

| Trục | Ta so Siril | |
|---|---|---|
| Độ nét `fwhm_px` | **thắng cả 3 field** (−1,8…−3,9 %) | ✅ |
| Độ phẳng nền `bg_gradient_pct` | **thắng cả 3** (tốt hơn 1,6–2,4×) | ✅ |
| Không bó tay ở field sao thưa | **thắng** — NGC 7023: Siril báo `only 5 stars … require at least 6`, ta ra master | ✅ |
| Nhiễu `snr_per_sqrt_s` | hoà | ~ |
| Màu nền `delta_e_sky` | **thua 3–8×** | ❌ AP-18 |
| Số sao giữ được `n_stars` | **thua 19–25 %** ở Helix | ❌ AP-19 |

**Tốc độ** — chỗ này ngược ký ức "nhanh chưa từng có", nên nói bằng số:

- Stack **lớn**: fused **11×** so với tiled của chính ta — 50 frame 4K: nhân xếp chồng 1,80–1,90 s (warm) so với 21,0 s; **nhưng CLI wall tới 8,5 s** ⇒ ~6,6 s là **chi phí cố định** (`docs/21_ADR_ENGINE_DEFAULT.md:92`).
- Stack **nhỏ**: 20 frame, ta **chậm hơn Siril** — 6,1–20,1 s so với 3,3–3,7 s (harness đo, cùng máy).
- Profile run fused 12 frame (bật profiler, chỉ để so tỉ lệ): trong 2,83 s của `stack_fused_gpu` thì **1,18 s (42 %) là Đ4 bị phá** (sàng khung đọc lại toàn bộ frame), 0,89 s là lượt đọc–đăng ký–xếp chồng thật, 0,92 s là tải kết quả + ghi file; **cộng 0,77 s** WCS bootstrap vô điều kiện ở tầng CLI (`cli.py:1265`).
- ⇒ "nhanh chưa từng có" là mục tiêu **còn mở**, thuộc bước **Nhanh**, và chỗ nghẽn đã có tên: **chi phí cố định + đọc trùng**, không phải kernel.

## 4. Đường đi, theo đúng năm bước

| Bước | Việc đang mở | Xong khi |
|---|---|---|
| **Nối** | **AP-7⚠** bỏ hardcode `registration="star"` → **AP-4 (M2/M3)**: `pilot.run` điều khiển `stack_fits` | master của `astrostack process` **trùng** `astrostack stack` (median \|Δ\| = 0); 12 ô khoá ở §2 hoặc mở hoặc có lý do hoãn rõ |
| **Nhanh** | **AP-21 = dựng Chronos** đúng Đ1–Đ4: một lượt đọc duy nhất, hàng đợi có trần theo RAM, dồn ngược, WCS bootstrap có điều kiện, cắt ~6,6 s cố định | 20 frame 4K ≤ Siril cùng máy; 50 frame wall CLI tiệm cận 1,9–3 s; số trước/sau ghi trong thẻ |
| **Đo + Chốt** | **AP-18** (màu) · **AP-19** (số sao) | `delta_e_sky` ≤ Siril; `n_stars` ≥ Siril mà **không** mất FWHM |
| **Nghiên cứu** | **AP-20** chính sách theo **regime** (OSC / narrowband / alt-az / sky-limited…), ngưỡng đo trên đúng dữ liệu của regime đó | không còn ô "vay ngưỡng" trong bảng quyết định |
| Xếp sau (user chốt) | GUI (AP-14) · GPU fast-path (AP-12) · model AI **Alcyone** (AP-22) | 🔒 deferred, có ghi để không thất lạc |

> [!tip] Khi thấy lạc
> Mở trang này và hỏi đúng 4 câu: **(1)** phương pháp nào? **(2)** đã đo đối đầu Siril chưa? **(3)** Chronos với tới chưa? **(4)** có gate + có giây chưa? Thiếu câu nào thì làm câu đó — đó là toàn bộ phương pháp.

## Liên kết

[[AstroStack Brain]] · [[Roadmap — Autopilot tới ảnh đẹp hơn Siril]] · [[Chiến lược vượt Siril]] · [[Kiểm kê thuật toán và kế hoạch vượt Siril]] · [[Canon — Đã chốt]] · [[Nợ kỹ thuật và rủi ro]] · [[Coding doctrine]] · [[Bản đồ báo cáo và research]]

> [!question]- Tự kiểm tra
> 1. Năm bước của phương pháp, và mỗi bước cấm bỏ qua điều gì?
> 2. Bốn luật của Chronos là gì; luật nào AstroStack **đang vi phạm** và bằng chứng số ra sao?
> 3. Vì sao 22 phương pháp đã thu thập mà autopilot mới dùng 7 — đó là thiếu ở bước nào?
> 4. Ta nhanh hay chậm hơn Siril ở 20 frame, và nguyên nhân cụ thể là gì (số, không phải tính từ)?
