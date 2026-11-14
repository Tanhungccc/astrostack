# R4 — Internet research: purple fringe / SCNR / saturation recovery (so sánh ngoài Siril)

- Date: 2026-11-07 · Role: AI3 red-team (read-only) · Scope: card 29 Q2–Q4, bổ sung R2
  (`R2_Risks_and_AB_design.md`) bằng bằng chứng bên ngoài.
- Method: WebSearch/WebFetch (Brave Search, Bing, Wayback/CDX, GitHub API) + arXiv MCP. Nguồn ưu
  tiên: tài liệu chính thức (PixInsight Reference Documentation legacy, RawPedia, darktable manual,
  Siril readthedocs), source code (RawTherapee `PF_correct_RT.cc`, `CA_correct_RT.cc`,
  `hilite_recon.cc`), diễn đàn astro (CloudyNights, Stargazers Lounge, pixls.us), paper arXiv.
- Không sửa code. Toàn bộ URL trong §6.

---

## 0. Tóm tắt quyết định (đọc nhanh)

| Kỹ thuật | Phán quyết | Bằng chứng ngoài |
|---|---|---|
| Unpurple (hue band 0.40–0.99) | **Thay detector hue-band bằng detector chroma-difference (Lab) kiểu RawTherapee** — hoặc tối thiểu thêm gate saturation + consistency; hue-band rộng là nguồn false-positive đã biết | §1.2, §1.3, §1.4 |
| SCNR min-form | **Reject full-strength min-form**; nếu cần thì dùng Max-Mask amount ≤0.5 + mask bảo vệ OIII/sao + preserve lightness; chính PI/Siril docs cảnh báo magenta cast & "green chỉ là noise trừ planetary nebulae" | §2.1–§2.4 |
| Unclip (synthstar) | **Giữ hướng PSF-model (đúng vật lý sao)** — sửa dead-code copy-back + rescale; neighborhood-statistics (darktable/RT) sai cho nguồn điểm; alternative neural tồn tại nhưng nặng | §3.1–§3.5 |

---

## 1. Purple fringing / chromatic aberration removal

### 1.1 PixInsight làm gì

- **Không có tool defringe chuyên dụng** trong PixInsight (đã kiểm tra mục lục Reference Documentation
  mirror trên GitHub — không có mục SCNR/Defringe trong tree docs; search chính thức không trả về
  "Defringe" process). LCA truyền thống được xử lý ở **giai đoạn stacking**: `StarAlignment` có
  **distortion correction** (mô hình biến dạng ngoài — "can be used to pre-correct the images for
  optical aberrations such as field curvature, lateral chromatic aberration and other arbitrary
  geometrical transformations") — tức là **sửa ở mức hình học (đăng ký kênh)**, không phải
  re-color trên master. Color calibration (SPCC/PCC) sau đó chuẩn hóa màu sao.
- Trên master, cách cộng đồng: **range-selection / color mask (magenta) + CurvesTransformation /
  Desaturation** — chọn đúng vùng tím, không đụng vùng khác; mask là cơ chế chống false-positive chủ
  đạo (so với hue-threshold đơn lẻ).

### 1.2 RawTherapee — thuật toán defringe (nguồn: source code `rtengine/PF_correct_RT.cc`)

Đây là phương án thay thế tốt nhất tìm được. Thuật toán:

1. **Hoạt động trong không gian Lab (hoặc CIECAM02)** — chrominance `a,b` (hoặc `h_p, C_p`).
2. **Detect theo difference của kênh chroma, không theo hue band**:
   - `chroma = chromaChfactor × ((a − blur_a)² + (b − blur_b)²)` — bình phương hiệu giữa
     chrominance gốc và bản **Gaussian-blur** (high-pass chroma). Pixel bị viền có chroma cục bộ
     "sắc" hơn vùng lân cận ⇒ chroma cao.
   - Ngưỡng: `fringe = 1/(chroma + chromave)`; flag khi `fringe < threshfactor` với
     `threshfactor = 1/((thresh/33)² × chromave × 5 + chromave)` — tức là **tương đối so với chroma
     trung bình toàn ảnh**, không phải hằng số tuyệt đối.
   - **Hue chỉ là bộ điều biến (modulation), không phải bộ chọn**: hue curve (mặc định flat) nhân
     vào `chromaChfactor`; nếu flat thì **mọi hue đều được xét** — không có vùng hue cứng bị cấm.
     Comment của Ingo Weyrich trong code: *"Chromatic Aberration Auto-correction … it should have
     been 'Purple fringe correction' though it's not restricted to 'Purple'."*
3. **Correction**: với pixel bị flag, thay `a,b` bằng **trung bình có trọng số của a,b gốc trong
   cửa sổ lân cận**, trọng số = chính giá trị fringe (chroma cao ⇒ ảnh hưởng lớn). **L không đổi.**
4. Param: `radius` (σ Gaussian blur + nửa cửa sổ), `thresh` (độ nhạy), hue curve.

**Ý nghĩa cho AstroStack:** đây chính xác là phương án "detect theo difference kênh thay vì hue
band" mà card hỏi — và nó đã được thương mại hóa + có hướng dẫn sử dụng; **không cần hue band**.
Lưu ý: RT defringe không có entry "sao lam thật" vì nó **không đụng pixel có chroma đồng nhất với
vùng lân cận** (sao lam là đối tượng rộng, chroma cục bộ ≈ blur ⇒ chroma ≈ 0 ⇒ không bị sửa). Đây
là cơ chế chống false-positive mạnh hơn nhiều so với hue-threshold.

### 1.3 darktable

- Module **"Chromatic Aberrations"**: sửa LCA ở mức hình học (dịch kênh theo bán kính) — không phải
  re-color.
- Không có module defringe chuyên dụng trong manual darktable (versus RT có).
- darktable có họ module color mạnh (Color Balance RGB, Color Reconstruction — xem §3) nhưng không
  dành riêng cho fringe.

### 1.4 LAB / channel-difference — bằng chứng học thuật

- **DCA-LUT (arXiv 2511.12066)** — paper AI mới nhất về purple fringing: khởi điểm từ nhận định
  *"Traditional solutions rely on … the extraction of handcrafted features, ignoring the data-driven
  approach"*; framework học **không gian màu thích ứng ảnh** để tách fringe thành một chiều riêng rồi
  dùng 5D LUT sửa. Kết luận dùng được: heuristic tay (hue band) bị coi là giới hạn; dù vậy, độ
  chính xác của detector RT (chroma diff) cho thấy không cần neural — chỉ cần detector đúng cấu trúc.
- **CAST-LUT (arXiv 2511.06764)** — cũng phê: heuristic dựa hand-crafted features *"rely entirely on
  fixed priors"* ⇒ không linh hoạt với flare/viền đổi màu.
- **Keypoint-based CA correction (arXiv 2002.03196)** — phương án hình học: tìm keypoint khớp giữa
  kênh rồi align; phù hợp giai đoạn stacking (giống StarAlignment distortion), không phù hợp master
  đã đăng ký.

### 1.5 Chống false-positive (bảo vệ sao lam/cyan thật) — tổng hợp

| Cơ chế | Bảo vệ sao lam/cyan thật? | Nguồn |
|---|---|---|
| Hue band rộng [0.40,0.99] (Siril) | KHÔNG — sao O/B/A nằm trong band (R2:1.1) | R2 §1.1 |
| Hue band + gate saturation | Một phần — sao lam bão hòa vẫn trúng | phái sinh |
| Chroma local-difference (Lab) + L giữ nguyên | CÓ — đối tượng rộng có chroma đồng nhất không bị flag | RT `PF_correct_RT.cc` |
| Hue curve modulation (chỉ tăng/giảm, không cứng) | CÓ — có thể giảm lực vùng blue | RT `PF_correct_RT.cc` |
| Mask (starmask / range selection) | CÓ — giới hạn vùng tác động | PI community, Siril starmask |
| Difference kênh (G−B, G−R) + median | CÓ nếu kết hợp ngưỡng tương đối | phái sinh từ RT |

**Khuyến nghị Q2:** thay `is_purple` hue-band bằng detector kiểu RT (chroma high-pass trong Lab +
ngưỡng tương đối + hue cureve cho phép giảm lực vùng blue), giữ starmask candidate-list (R2:4.4),
giữ nguyên L. Nếu giữ hue band vì lý do compat thì **bắt buộc** thêm (a) gate saturation (b) chỉ sửa
vùng viền (chroma diff cao) (c) gate ΔE trên sao lam (R2 §4.4).

---

## 2. SCNR (green noise reduction)

### 2.1 Công thức gốc PixInsight (Reference Documentation — legacy `LE/21_noise_reduction/scnr`)

Bản chính thức xác nhận **4 mode, đúng như Siril port** (và đúng `scnr.c` local):

| Mode | Công thức (verbatim từ doc) |
|---|---|
| **Average Neutral** (default) | `m = 0.5×(R+B)`; `G' = min(G, m)` |
| **Maximum Neutral** | `m = max(R,B)`; `G' = min(G, m)` |
| **Maximum Mask** | `m = max(R,B)`; `G' = G×(1−a)×(1−m) + m×G` |
| **Additive Mask** | `m = min(1, R+B)`; `G' = G×(1−a)×(1−m) + m×G` |

- `Amount (a)` **chỉ dùng cho mask modes** ("The Amount parameter k is not used for neutral
  protection").
- Doc cảnh báo: *"Mask-protected SCNR is an aggressive and efficient technique to remove green
  pixels … can introduce a magenta cast to the sky background, which must be controlled by a careful
  dosage of the Amount parameter"*; neutral modes *"tend to give a fine neutral background"*.
- Doc tự thừa nhận ngoại lệ: *"We know that, with the exception of some planetary nebulae, there is
  no green object in the deep-sky."* — chính câu này cảnh báo OIII/planetary.
- Lưu ý UI: PI có thêm "Protect highlights" (checkbox) bên ngoài mode; tài liệu text truy cập được
  không mô tả công thức riêng của nó, nhưng **bản thân mask modes đã bảo vệ vùng sáng**: với
  `m→1` (R hoặc B ≈ 1) thì `G' = G` — không cắt. Ngược lại **OIII teal (B~0.4–0.6, G cao) vẫn bị
  cắt đáng kể ở cả mask modes** ⇒ phải mask riêng.

### 2.2 Siril xác nhận khớp PI

`https://siril.readthedocs.io/en/stable/processing/colors.html` ("Remove Green Noise"): cùng 4
mode (type 0–3, default 0), amount 0–1 default 1; cảnh báo: *"not intended for direct use on a
typical green image from a stack where the background sky level has not been equalized … would destroy
the image's chrominance"*, *"must be done with caution in order to minimize the rise of the magenta
cast in the sky background"*, và khuyến nghị **"Preserve lightness" — highly recommended to let this
option checked**.

### 2.3 RawTherapee / darktable có tương đương không

- **Không tìm thấy công cụ SCNR chuyên dụng** trong tài liệu RawTherapee (RawPedia) cũng như
  darktable. SCNR là khái niệm riêng của cộng đồng astro (PixInsight gốc), phụ thuộc tiên đề
  "deep-sky không có vật xanh lá". Công cụ gần nhất ở raw developers là channel mixer / color balance
  (điều khiển thủ công, không tự động "neutral hóa" G) — tức thị trường không coi đây là vấn đề
  chung cần tool riêng.
- Ngoại lệ công cụ tương tự min-form: **Siril** (chính là đối tượng port) và một số script PI
  fork. Không có tương đương trong RT/darktable.

### 2.4 Bằng chứng diễn đàn về việc ăn nhầm green thật

- **CloudyNights — "Frank from Seti Astro explaining why green noise removal tools are mostly
  wrong"**: luận điểm chính (được sharkmelley xác nhận): *"Green noise removal tools are clipping
  your data at your most sensitive green channel instead of removing 'green noise'."* — đúng với
  MIN-form: nó **cắt G về max(R,B)**, không "giảm nhiễu" theo nghĩa thống kê. Phản biện có lý từ
  thread: SCNR sinh ra cho **ảnh đã cân bằng màu**; khi dùng `preserve lightness` (default PI) thì
  luminance không đổi; vấn đề là **misuse sớm trước color calibration**, không phải tool tự thân.
  Đồng thuận: dùng trước color calibration hoặc trên SHO (green = Ha — tín hiệu khoa học) là phá dữ
  liệu.
- **Stargazers Lounge — "Is using SCNR to tame green in Hubble palette images a good or bad idea?"**:
  consensus: SCNR *vứt bỏ tín hiệu hợp lệ* (green giữ phần lớn luminance, Ha mạnh nhất khi map vào
  green); các giải pháp thay thế được đề xuất: giữ green tự nhiên, hoặc **remap palette** (chọn
  primaries khác để không có green), không dùng SCNR hậu kỳ. Điều này chống lại việc dùng SCNR làm
  công cụ "chống green cast" phổ quát.

**Khuyến nghị Q3:** giữ nguyên kết luận R2 (reject min-form full-strength) — giờ có bằng chứng
ngoài mạnh (chính doc PI/Siril cảnh báo; cộng đồng xác nhận). Nếu vẫn cần (Seestar GRBG cast), chỉ
dùng **Maximum Mask, amount ≤0.5, preserve lightness ON, áp SAU stretch + SAU color calibration, với
mask bảo vệ vòng OIII/planetary (mask từ green-cast map)**; gate ring-SNR như R2 §4.4.

---

## 3. Saturation recovery / highlight reconstruction / unclip

### 3.1 darktable (manual 4.6 — module highlight reconstruction)

| Method | Thuật toán (từ manual + source) | Failure mode được ghi |
|---|---|---|
| **inpaint opposed** (default) | với mỗi pixel clip: trung bình 3×3 lân cận của từng kênh; `refavg[k] = 0.5×(mean[khác])` (trung bình 2 kênh còn lại); power law 3.0 trước khi average; **global chrominance offset** từ vùng không clip; thay `max(inval, refavg+chrominance)`; dilat mask 8px | "may fail where clipped areas are adjacent to areas of a different color"; limitation note về white balance & gradients |
| **segmentation based** | phân đoạn từng vùng clip, ước lượng màu từ tỷ lệ màu pixel lân cận, loại pixel tối/edge; fallback inpaint opposed | chỉ "disguising … with something plausible, rather than a way to 'magically' repair" |
| **guided laplacians** | lan truyền detail từ kênh còn sống vào kênh clip qua solver gradient đa tỷ lệ (mô tả như "supervised machine learning (gradient-based optimization through multi-scale curvature)"); chỉ Bayer | tốn tính; "only handles gradients"; spotlight/specular |
| **reconstruct in LCh** | pixel có ≥1 kênh clip được sửa trong LCh dùng giá trị các pixel khác trong sensor block | kết quả monochrome, "brighter but with more detail than clip"; "color cast" khác biệt so với LR (narkive) |
| **reconstruct color** | transfer màu từ vùng không clip vào highlight | "can produce maze-like artifacts on highlights behind high-contrast edges" |
| **clip highlights** | clamp về white level | "can lose valid pixel data and cause hue shifts"; dùng cho vật desaturated (cloud) |

Manual khuyến nghị: vùng clip >256px → dùng filmic rgb reconstruct; nếu >512px → cap 512 và để
filmic làm tiếp. Ghi chú quan trọng: *"there is no color yet at this point in the pipeline, only an
arbitrary 3D signal"* — highlight reconstruction chạy TRƯỚC color profiling.

### 3.2 RawTherapee

- `hilite_recon.cc`: (1) `HLRecovery_inpaint` (legacy): directional extension 4 hướng (raster scan)
  + blend theo hue-proximity weighting, hộp blur 9, guided filter optional, chọn white-point weights
  khi cả 3 kênh clip; (2) `highlight_recovery_opposed` — **port từ darktable** (credits
  @jenshannoschwalm, @garagecoder, @Iain gmic): đúng thuật toán inpaint opposed ở trên.
- Không dùng median blur, không dùng PSF, không neural; cả hai đều neighborhood-statistics.

### 3.3 PixInsight — không có unclip 1 khung; HDRComposition

- Không tìm thấy process "unclip" 1 khung trong PI (Reference docs mirror không có mục tương
  ứng). Đường chính thức: **HDRComposition** — kết hợp **nhiều exposure** của cùng chủ đề:
  tự động ước lượng exposure tương đối (LinearFit scaling), mask binarizing threshold default 0.8,
  mask smoothness, output **64-bit float mặc định**. Forum announcement: *"It also serves as a true
  debloomer, using short exposures to recover bloomed areas"* — tức recovery đúng vật lý bằng dữ liệu
  exposure ngắn hơn, không phải tái tạo ảo.
- Cách khác trong PI: StarMask + MorphologicalTransformation (giảm kích thước sao clip) không phải
  unclip; RangeSelection + Curves chỉ tạo dáng.

### 3.4 PSF model vs median blur vs neural — bằng chứng học thuật

- **PSF wing photometry** (Spitzer, arXiv 2111.10054): kỹ thuật đo sao saturated bằng **fit PSF đuôi
  (wing)** — xác nhận đường hướng PSF-based cho nguồn điểm saturated; đây là chuẩn vũ trụ học.
- **Neural: "Photometry of Saturated Stars with Neural Networks"** (Winecki & Kochanek, arXiv
  2404.15405): MLP cho photometry sao saturated ASAS-SN (g~4–14), *"fairly unbiased … compared to
  the dispersion"* — chứng minh neural làm được nhưng cần train tập riêng, không port được nhẹ nhàng.
- **HDR narrow-image neural**: ExpandDiff (arXiv 2609.39624, diffusion), camera-pipeline reversal
  (arXiv 2004.01179) — benchmark trên dataset LDR→HDR trong phổ biến, không phải deep-sky.
- **Kết luận benchmark**: **không có benchmark injection-recovery công khai** cho bất kỳ tool
  consumer (Siril unclip, darktable, RT, PI) về chất lượng phục hồi sao saturated; các đánh giá tồn
  tại là định tính (color cast, maze artifacts, banding) trên diễn đàn (pixls.us, Reddit, narkive).
  ⇒ Kế hoạch injection-recovery của AstroStack (R2 §4.3–4.4) là **phương án đo lường duy nhất có
  sẵn** và là điểm mạnh.

### 3.5 Khuyến nghị Q4

- **Giữ hướng PSF-model (synthstar)**: sao là nguồn điểm, neighborhood-statistics (darktable/RT)
  giả định độ mượt cục bộ của nền — sẽ thất bại ngay tại lõi clip của sao (chính failure mode maze/
  color-bleed mà docs ghi). Siril đã chọn Gaussian/Moffat fit — khớp chuẩn vũ trụ học (§3.4).
- Sửa 2 bug đã xác định (R2 §3.1, §3.3): **copy-back dead-code (R10)** và **rescale toàn ảnh
  (R11)** → rescale per-star/channel; gate ≥2 channel saturated.
- Gate bằng injection-recovery (flux ±3%, peak ±5%), một hỗ trợ bổ sung: so sánh với exposure ngắn
  (M45 có sẵn) như HDRComposition để có truth vật lý — không cần thiết cho merge đầu tiên.

---

## 4. Map nguồn (có URL)

| Chủ đề | Nguồn | URL |
|---|---|---|
| SCNR PI chính thức (formula + warnings) | PixInsight Reference Documentation (legacy LE) | https://pixinsight.com/doc/legacy/LE/21_noise_reduction/scnr/scnr.html |
| SCNR Siril docs (mode map + warnings) | Siril readthedocs | https://siril.readthedocs.io/en/stable/processing/colors.html |
| SCNR misuse/khí hậu forum | CloudyNights "Frank from Seti Astro…" | https://www.cloudynights.com/forums/topic/977304-frank-from-seti-astro-explaining-why-green-noise-removal-tools-are-mostly-wrong/ |
| SCNR on SHO/OIII | Stargazers Lounge | https://stargazerslounge.com/topic/384453-is-using-scnr-to-tame-green-in-hubble-palette-images-a-good-idea-or-a-bad-idea/ |
| Defringe RT algorithm | RawTherapee source `PF_correct_RT.cc` | https://github.com/RawTherapee/RawTherapee/blob/dev/rtengine/PF_correct_RT.cc |
| CA RT (CFA-level) | `CA_correct_RT.cc` | https://github.com/RawTherapee/RawTherapee/blob/dev/rtengine/CA_correct_RT.cc |
| Highlight reconstruction RT | `hilite_recon.cc` | https://github.com/RawTherapee/RawTherapee/blob/dev/rtengine/hilite_recon.cc |
| darktable highlight reconstruction | darktable manual 4.6 | https://docs.darktable.org/usermanual/4.6/en/module-reference/processing-modules/highlight-reconstruction/ |
| HDRComposition PI | PI Forum announcement | https://pixinsight.com/forum/index.php?threads/new-tool-hdrcomposition.2253/ |
| StarAlignment distortion (LCA) | PI tutorials | https://www.pixinsight.com/tutorials/sa-distortion/index.html |
| Purple fringing DL | arXiv DCA-LUT | https://arxiv.org/abs/2511.12066 |
| Purple flare HSV LUT | arXiv CAST-LUT | https://arxiv.org/abs/2511.06764 |
| Keypoint CA | arXiv | https://arxiv.org/abs/2002.03196 |
| PSF wing photometry sat | arXiv | https://arxiv.org/abs/2111.10054 |
| Neural sat photometry | arXiv | https://arxiv.org/abs/2404.15405 |
| Single-image HDR diffusion | arXiv ExpandDiff | https://arxiv.org/abs/2609.39624 |
| Single-image HDR reverse pipeline | arXiv | https://arxiv.org/abs/2004.01179 |
| Highlight reconstruction so sánh (LR vs DT) | darktable-users narkive | https://darktable-users.narkive.com/Pe2XoKzZ/darktable-user-highlight-details |
| Highlight reconstruction chọn lựa | discuss.pixls.us | https://discuss.pixls.us/t/reconstructing-blown-highlights/33854 |
| PI Reference Documentation mirror (không có SCNR/Defringe) | AndresPozo/Reference-Documentation | https://github.com/AndresPozo/Reference-Documentation |
| PI SCNR hướng dẫn sử dụng (mask/amount) | chaoticnebula / jonrista | https://chaoticnebula.com/pixinsight-scnr/ · https://jonrista.com/the-astrophotographers-guide/pixinsights/scnr/ |

---

*Web research read-only (AI3 red-team). Không sửa code. URL truy cập 2026-11-07.*
