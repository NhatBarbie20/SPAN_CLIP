# Report: Continual Learning cho CLIP trên CIFAR-100

*Cập nhật: 30/11/2026 (sau P3, P4a đang chạy). Kế hoạch và đề xuất phương pháp: [PLAN.md](PLAN.md)*

## Tiến độ theo giai đoạn

| Giai đoạn | Nội dung | Trạng thái | Kết quả chính |
|---|---|---|---|
| **R** | Tái hiện MG-CLIP và DMNSP (3 split) | ✅ Xong | Khớp paper (±0.5 ở 10 task) |
| **P0** | CLIP đóng băng + head giải tích (đo mức sàn) | ✅ Xong (3 job, 3 thứ tự lớp) | RanPAC 10k: **88.20 / 82.92** (10 task), **88.72 / 82.92** (50 task), vượt cả hai baseline |
| **P1** | Head tối ưu trên đặc trưng frozen: GCV, prior text, kết hợp với zero-shot, đặc trưng nhiều tầng, M (E1.1–E1.5) | ✅ Xong | Tốt nhất với GCV: tầng 8–12, M=10k → **Last 82.81**. Prior text và fusion zero-shot gần như không giúp |
| **E2.0** | Cổng quyết định: LoRA joint + head giải tích (trần của hướng thích nghi) | ✅ Xong | **Last 89.61**, so với 82.07 khi frozen (+7.5). **Qua cổng:** CIFAR còn nhiều dư địa cho thích nghi |
| **P2** | P2a (thích nghi ở task 1 rồi đóng băng) và P2b (thích nghi liên tục + chiếu mềm C2, c ∈ {∞, 1, 0.1, 0.01}) | ✅ Xong lượt 1 | **P2a, 10 task: 90.23 / 84.72** (tốt nhất từ trước tới nay), nhưng 50 task chỉ 65.61. P2b: thống kê cũ bị drift làm sập head (Last 2–61); nếu làm mới thống kê thì đạt 84.5–86.9 |
| **P2.2** | E2.1 (tái tạo thống kê từ Gaussian), P2a-gap / P2a-prop (thích nghi vừa phải ở task 1), P2b-cls (hiệp phương sai CLS) | ✅ Xong | P2a-gap: 10 task **90.31 / 85.01**; 50 task 88.51 / 81.23. E2.1: Gaussian mất 0.7–1.6 điểm. P2b-cls: giảm drift nhưng chưa đủ. |
| **P2c** | Bù drift cho bank Gaussian của lớp cũ (không bù / affine + GCV / kernel), c ∈ {0.01, 0.1}, split 10 và 50 task | ✅ Xong | 10 task: lin 89.87 / 83.73. 50 task: none 79.80 / 75.89, lin 70.40 (bù làm hại). Trần thống kê thật ở 50 task: **85.26** |
| **P2d** | Bù drift chỉ dịch tâm + chọn λ / hạng bằng leave-one-class-out (none / lin_m / loco / loco_m / rr_m), c=0.01 (10 và 50 task), c=0.1 (10 task) | ✅ Xong (50 task chạy 2 lần) | LOCO không bao giờ tệ hơn none; GCV làm hại. 50 task: rr_m **77.33** so với none 75.34 (frozen 82.81). 10 task: loco_m 84.15 |
| **P2e** | Baseline bù drift đã công bố, cài lại trong cùng pipeline (SLDC, DMC-OT, SDC) so với none / loco_m, c=0.01, 10 và 50 task | ✅ Xong | 10 task: **loco_m 83.78** > sdc 83.08 > sldc 81.80 > none 80.41 > ot 79.87. 50 task: **loco_m 77.58** > none 76.11 > sdc 71.11 > sldc 58.55 > ot 53.96 |
| **P3** | Hướng 1: LOCO so với các baseline ở chế độ SeqFT (không chiếu), 10 và 50 task. Hướng 2: co cập nhật s = 0.5 (50 task) | ✅ Xong (SeqFT 50 task lỗi số học ở task 42, đã sụp từ trước) | SeqFT 10 task: loco_m 45.41 so với none 31.99. SeqFT 50 task: mọi bank sụp (<10%). **s = 0.5, 50 task: loco_m 81.52** (s = 1: 77.58), frozen 82.81 |
| **P4a** | Cổng co cập nhật theo task: s = min(1, (τ/√t) / risk_LOCO), τ = 0.04, c = 0.01 | ✅ Xong (server) | 10 task: loco_m **84.49** (không hại, còn cách trần 0.13). 50 task: loco_m 80.78, kém s = 0.5 (81.52) và frozen (82.81): cổng co quá mạnh nên trần giảm |
| **H (Đợt 1)** |  H1: giảm thuế Gaussian (khớp moment + Rao–Blackwell); H2: co cập nhật cả task 1; H5: head tính bất định drift (loco_mu). 50 task, s = 0.5 | ⏳ Đang chạy (server): e21b-h1, h15-s05-s50, h125-s05-s50; xếp hàng H3: h3b1-s1-s50, h3b1-s05-s50 | – |
| P5 | Hệ thống cuối (cổng co cập nhật theo task chọn bằng LOCO) + ablation | Chưa chạy | – |
| P4 | Đa seed, LAION, ImageNet-R | Chưa chạy | – |

**Thiết lập chung cho mọi giai đoạn** (trừ khi ghi khác):
- CIFAR-100, class-incremental, exemplar-free.
- 3 split: 10 / 20 / 50 task (10, 5, 2 lớp mỗi task).
- OpenAI CLIP ViT-B/16.
- **Thứ tự lớp "repo"**: `class_orders/cifar100.yaml`, dùng chung cho MG-CLIP và DMNSP.

**Định nghĩa metric:**
- **Avg:** trung bình độ chính xác trên mọi lớp đã học, đo sau mỗi task.
- **Last:** độ chính xác sau task cuối.
- **FR:** forgetting. Avg FR là trung bình FR qua các task; Last FR là FR đo sau task cuối.

---

## Phần R. Tái hiện MG-CLIP & DMNSP

### R.1 Accuracy (%), so với paper

| Split (số task) | Method | Avg ↑ | Last ↑ | Paper Avg / Last | Δ Avg / Δ Last |
|---|---|---|---|---|---|
| 10-10 (10) | MG-CLIP | 86.98 | **80.16** | 87.00 / 80.57 ᵃ | −0.02 / −0.41 |
| | DMNSP | **87.25** | 79.43 | 87.59 / 79.94 ᵇ | −0.34 / −0.51 |
| 5-5 (20) | MG-CLIP | **85.75** | **77.86** | – / 79.31 ᶜ | – / −1.45 |
| | DMNSP | 85.04 | 77.23 | 85.29 / 76.96 ᵇ | −0.25 / +0.27 |
| 2-2 (50) | MG-CLIP | **85.03** | **76.12** | – ᶜ | – |
| | DMNSP | 84.11 | 75.01 | 83.66 / 74.58 ᵇ | +0.45 / +0.43 |

ᵃ MG-CLIP paper (`papers/MGCLIP_MindTheGap_ICCV25.pdf`), Table 1. Trung bình của 3 thứ tự lớp.
ᵇ DMNSP paper (`papers/`), Table 2. Trung bình của 5 seed. Số 87.49 / 81.94 trên slide ICCV thực ra là ImageNet-R (Table 6).
ᶜ MG-CLIP chỉ báo cáo Last cho 20 task (Table 13). Không báo cáo cho 50 task.

### R.2 Forgetting rate (%, thấp hơn là tốt hơn)

| Split | MG-CLIP Avg FR / Last FR | DMNSP Avg FR / Last FR | DMNSP paper (Table 4) |
|---|---|---|---|
| 10-10 | 5.90 / 9.89 | **4.22 / 7.52** | 4.36 / 7.48 |
| 5-5 | 6.47 / 11.04 | **4.93 / 8.23** | 4.73 / 9.52 |
| 2-2 | 6.99 / 12.06 | **6.03 / 11.15** | 7.39 / 12.42 |

FR ở đây lấy từ `continuum.metrics.Logger`, là cách tính của cả hai repo.

### R.3 Cấu hình

| | MG-CLIP | DMNSP |
|---|---|---|
| Module huấn luyện | LoRA r=8 (vision K/V + text) | Adapter bottleneck 64 ở mỗi block (vision + text) |
| Optimizer / LR | Adam, 1e-3, cosine | AdamW, 1e-3, wd 0, cosine + warmup 30 iter |
| Epoch / task | 1 (`epoch.py` chọn theo Eq. 3; cả 3 split đều ra 1) | 4 |
| Batch | 128 | 128 |
| Prompt | "a good photo of a {}." | "a bad photo of a {}." |
| Thành phần riêng | Classifier ảnh: lr 5e-4, batch 64, 3 epoch. Dự đoán = (1·p_text + 4·p_vision)/5 | Null-space projection cho vision adapter. TOP_SELECT=1, top-k sim 10%, ζ=30 |
| Seed | 42 | 32 (hardcode) |
| Commit | `21fb1da` | `4c1c2f1` |

**Thông tin thêm về các run:**
- **Phần cứng:** Kaggle T4. Batch 128 được chia thành 2 micro-batch 64 rồi cộng dồn gradient. Cách này cho cùng gradient như batch 128 thật vì CLIP không có BatchNorm.
- **Ablation batch:** DMNSP 10-10 với batch 64 thật đạt 87.11 / 78.82, thấp hơn 0.6 Last.
- **Thay đổi code:** chỉ sửa để chạy được trên máy khác (GPU id, đường dẫn, `pkg_resources`, `num_workers`); không đổi thuật toán.

### R.4 Nhận xét
1. **Tái hiện đạt ở 10 task:** chênh lệch với paper ≤ 0.51.
   - Ngoại lệ: MG-CLIP ở 20 task thấp hơn paper 1.45 Last.
   - MG-CLIP 2-2 chạy 2 lần độc lập cho kết quả trùng khớp, nên code có tính tất định.
2. **Mỗi phương pháp mạnh ở một mặt:** MG-CLIP có Last cao hơn 0.6–1.1; DMNSP có Last FR thấp hơn 0.9–2.8.
3. **Học càng nhiều task, Last càng giảm:** từ 10 lên 50 task, cả hai giảm khoảng 4–4.5 Last.
4. **Hai điểm code DMNSP khác paper:**
   - `TOP_SELECT=1` (chỉ loại 1 vector riêng), trong khi paper mô tả lấy 10% trị riêng lớn nhất làm không gian đặc trưng chính.
   - Code chiếu gradient rồi mới gọi `AdamW.step()`, nên update thực tế không nằm trong null space ([models.py:153-160](DMNSP/continual_clip/models.py#L153-L160)).

---

## Phần P0. CLIP đóng băng + head giải tích

### P0.1 Mục đích
Đo xem **không train backbone**, chỉ dùng head phân loại dạng đóng, thì đạt bao nhiêu. Đây là mức sàn mà phương pháp mới phải vượt.

### P0.2 Cách làm
1. **Trích đặc trưng một lần** cho 50k ảnh train và 10k ảnh test. Ảnh dùng preprocess chuẩn của CLIP, không augmentation.
   - **z:** embedding ảnh của CLIP (512 chiều), chuẩn hóa L2.
   - **h:** vector CLS sau `ln_post`, *trước* lớp chiếu (768 chiều).
2. **Mô phỏng học tăng dần:**
   - Mỗi task chỉ thấy dữ liệu của lớp mới, không lưu ảnh cũ.
   - Head chỉ cộng dồn thống kê qua các task.
   - Sau mỗi task, đánh giá trên mọi lớp đã học.
3. **Các head đã thử:**

| Head | Mô tả | Thống kê lưu | Siêu tham số |
|---|---|---|---|
| Zero-shot | cos(z, text) với prompt "a good photo of a {}." | – | – |
| NCM | cos tới trung bình lớp | tổng vector mỗi lớp | – |
| LDA | Hiệp phương sai chung trong lớp, shrinkage Σ_s = (1−γ)Σ + γ·(tr Σ/d)·I. Score = xᵀΣ_s⁻¹μ_c − ½μ_cᵀΣ_s⁻¹μ_c | tổng vector mỗi lớp, Σxxᵀ | γ ∈ {1e-4 … 0.9} |
| Ridge | W = (G + λI)⁻¹C, với G = Σxxᵀ, C = Σxyᵀ | G, C | λ ∈ {0.1 … 10⁶} |
| RanPAC | Như Ridge nhưng trên φ = ReLU(xR), R ~ N(0,1) cố định, M chiều | G, C trong không gian M chiều | M ∈ {5k, 10k}, λ như trên |

- **Chọn siêu tham số theo cách của RanPAC:** ở mỗi task, gộp thống kê cũ với 80% dữ liệu task hiện tại để fit, đo trên 20% còn lại, chọn giá trị tốt nhất, rồi fit lại trên toàn bộ dữ liệu.
- **Thứ tự lớp:**
  - repo (cùng thứ tự với baseline);
  - seed 1993 (giao thức PyCIL / C3Box);
  - seed 0.
  - RanPAC M = 10k chỉ chạy với thứ tự repo.
- **Hạ tầng:**
  - Kaggle T4, 3 job song song trên 3 tài khoản. Script: [kaggle/p0/run_p0.py](kaggle/p0/run_p0.py).
  - Kết quả lưu trong `kaggle/results/p0-*/p0_results.jsonl`.
  - Mỗi job mất khoảng 31 phút với M = 5k, trong đó trích đặc trưng chiếm 23 phút (chủ yếu do tải CIFAR chậm).
- **Kiểm tra trước khi chạy:** trên dữ liệu giả, với cùng siêu tham số, Last trùng nhau giữa các thứ tự lớp, đúng tính chất không phụ thuộc thứ tự.
- **Lỗi đã sửa:**
  - Bản 1 bị lỗi Cholesky, vì G cộng dồn bằng fp32 không còn xác định dương.
  - Bản 2 sửa bằng cách cộng dồn fp64, thêm fallback giải bằng LU, và try/except cho từng job.

### P0.3 Kết quả: thứ tự repo (so trực tiếp với baseline)

**Avg / Last (%), đặc trưng h:**

| Head | 10 task | 20 task | 50 task |
|---|---|---|---|
| Zero-shot (dùng z) | 75.60 / 67.14 | 76.36 / 67.14 | 76.90 / 67.14 |
| NCM | 79.59 / 71.21 | 80.42 / 71.21 | 80.83 / 71.21 |
| LDA | 85.37 / 78.36 | 85.96 / 78.39 | 86.03 / 78.39 |
| Ridge | 86.02 / 78.57 | 86.55 / 78.57 | 86.96 / 78.57 |
| RanPAC M=5k | 87.80 / 81.61 | 88.26 / 81.68 | 88.36 / 81.54 |
| **RanPAC M=10k** | **88.20 / 82.92** | **88.64 / 82.79** | **88.72 / 82.92** |
| *MG-CLIP (train LoRA)* | 86.98 / 80.16 | 85.75 / 77.86 | 85.03 / 76.12 |
| *DMNSP (train adapter)* | 87.25 / 79.43 | 85.04 / 77.23 | 84.11 / 75.01 |

**Avg / Last (%), đặc trưng z:**

| Head | 10 task | 20 task | 50 task |
|---|---|---|---|
| NCM | 78.30 / 70.01 | 79.19 / 70.01 | 79.61 / 70.01 |
| LDA | 84.46 / 77.26 | 85.07 / 77.46 | 85.35 / 76.92 |
| Ridge | 85.15 / 77.09 | 85.71 / 77.09 | 86.07 / 77.09 |
| RanPAC M=5k | 87.03 / 80.64 | 87.36 / 80.72 | 87.77 / 80.76 |
| RanPAC M=10k | 87.58 / 81.57 | 88.03 / 81.62 | 88.28 / 81.73 |

**Last FR (%, thấp hơn là tốt hơn), đặc trưng h:**

| Head | 10 task | 20 task | 50 task |
|---|---|---|---|
| Zero-shot (z) | 10.46 | 10.53 | 10.87 |
| NCM | 8.46 | 8.84 | 8.90 |
| LDA | 7.06 | 7.59 | 7.80 |
| Ridge | 7.69 | 8.20 | 8.41 |
| RanPAC M=5k | 6.59 | 6.78 | 7.17 |
| **RanPAC M=10k** | **5.74** | **6.24** | **6.37** |
| *MG-CLIP* | 9.89 | 11.04 | 12.06 |
| *DMNSP* | 7.52 | 8.23 | 11.15 |

### P0.4 Kết quả: độ ổn định qua các thứ tự lớp

Đặc trưng h, Avg / Last (%):

| Head | Thứ tự | 10 task | 20 task | 50 task |
|---|---|---|---|---|
| LDA | repo | 85.37 / 78.36 | 85.96 / 78.39 | 86.03 / 78.39 |
| | seed 1993 | 85.79 / 77.72 | 86.09 / 77.27 | 86.44 / 78.42 |
| | seed 0 | 84.05 / 78.41 | 84.72 / 78.41 | 84.43 / 78.41 |
| Ridge | repo | 86.02 / 78.57 | 86.55 / 78.57 | 86.96 / 78.57 |
| | seed 1993 | 87.08 / 78.57 | 87.64 / 78.57 | 87.94 / 78.57 |
| | seed 0 | 84.84 / 78.57 | 85.54 / 78.57 | 85.65 / 78.57 |
| RanPAC M=5k | repo | 87.80 / 81.61 | 88.26 / 81.68 | 88.36 / 81.54 |
| | seed 1993 | 88.33 / 81.61 | 88.72 / 81.61 | 89.09 / 81.61 |
| | seed 0 | 86.73 / 81.61 | 87.08 / 81.61 | 87.28 / 81.61 |

### P0.5 Nhận xét
1. **CLIP đóng băng + RanPAC vượt cả hai baseline ở mọi split, cả Avg, Last lẫn forgetting.**
   - 10 task: Avg +1.2, Last +2.8 so với MG-CLIP.
   - 20 task: Last +4.9.
   - 50 task: Avg +3.7, Last +6.8.
2. **Last của head giải tích không đổi theo số task.**
   - Lý do: thống kê là tổng trên các mẫu, nên sau task cuối, nghiệm bằng đúng huấn luyện chung (joint) trên đặc trưng đóng băng.
   - Ngược lại, MG-CLIP và DMNSP mất khoảng 4–4.5 Last từ 10 lên 50 task.
3. **Hai bước nhảy lớn nhất:**
   - Từ NCM lên LDA: +7 Last, nhờ tính thêm hiệp phương sai.
   - Từ Ridge lên RanPAC: +3 đến +4, nhờ chiếu ngẫu nhiên lên chiều cao rồi qua ReLU.
   - Tăng M từ 5k lên 10k cho thêm khoảng +1.2.
4. **h tốt hơn z ở mọi head, khoảng 1–1.5 Last.** Lớp chiếu cuối của CLIP làm mất thông tin có ích cho phân loại ảnh.
5. **Kết quả ổn định giữa các thứ tự lớp:**
   - Last gần như không đổi.
   - Avg dao động khoảng ±1 điểm, vì Avg phụ thuộc vào lớp nào đến trước.
6. **Cách chọn siêu tham số chưa ổn định.**
   - λ được chọn nhảy từ 0.1 đến 10⁴ giữa các split, và thường nằm sát biên dưới 0.1. Nguyên nhân là chỉ chọn trên held-out của các lớp mới.
   - Đây là việc cần cải thiện ở P1.
7. **Hệ quả cho kế hoạch.** Mốc cần vượt bây giờ là **frozen + RanPAC M=10k (88.20 / 82.92 ở 10 task)**, không còn là MG-CLIP/DMNSP.

---

## Phần P1. Tối ưu head giải tích trên đặc trưng frozen

### P1.1 Mục đích và cấu hình
Tìm head tốt nhất có thể trên đặc trưng CLIP đóng băng, với cách chọn siêu tham số ổn định. Lý thuyết ở PLAN mục C1 và Phụ lục A.

- **Code:**
  - Thư viện: `spanclip/heads.py`.
  - Job: `spanclip/jobs/p1_heads.py` (phần A1, A2) và `p1_multilayer.py` (E1.4).
- **Hạ tầng:**
  - 3 job Kaggle T4: A1 34 phút, A2 55 phút, E1.4 33 phút.
  - A1 và A2 đọc đặc trưng của P0 qua `kernel_sources`, nên không phải trích lại.
- **Cấu hình chung:**
  - Head RanPAC: φ = ReLU(Rᵀh), R ~ N(0,1) với seed 0.
  - λ chọn bằng **GCV** từ (G, C, N), lưới 10⁻³…10⁷ gồm 41 giá trị.
  - Oracle là λ tốt nhất theo test; chỉ dùng để tham khảo, không phải kết quả của phương pháp.
- **Lỗi đã sửa trước khi chạy:** công thức RSS bị triệt tiêu số học khi số chiều ≥ số mẫu. Đã thay bằng dạng ổn định (PLAN, Phụ lục A.2, Bước 4).
- **Lỗi khi chạy:** E1.5 với M = 20k hết bộ nhớ GPU (cần 12 GB cho phân rã riêng fp64). Đã bắt lỗi, các thí nghiệm khác vẫn chạy.

### P1.2 E1.1: chọn λ bằng GCV, so với cách của P0 và oracle (đặc trưng h, thứ tự repo)

Avg / Last (%):

| M | Cách chọn λ | 10 task | 20 task | 50 task | λ ở task cuối |
|---|---|---|---|---|---|
| 5k | Held-out task hiện tại (P0) | 87.80 / 81.61 | 88.26 / 81.68 | 88.36 / 81.54 | 0.1 / 10⁴ / 10⁵ (nhảy loạn) |
| 5k | **GCV** | 87.60 / 81.41 | 88.13 / 81.41 | 88.38 / 81.41 | **1.8·10⁵ (cố định)** |
| 5k | Oracle (tham khảo) | 87.89 / 81.70 | 88.40 / 81.70 | 88.64 / 81.70 | 3.2·10³ |
| 10k | Held-out task hiện tại (P0) | 88.20 / 82.92 | 88.64 / 82.79 | 88.72 / 82.92 | 10⁴ / 0.1 / 10⁴ |
| 10k | **GCV** | 87.85 / 82.05 | 88.20 / 82.05 | 88.38 / 82.05 | **3.2·10⁵ (cố định)** |
| 10k | Oracle (tham khảo) | 88.47 / 82.92 | 88.97 / 82.92 | 89.19 / 82.92 | 10⁴ |

Last FR (10k, GCV): 6.10 / 6.42 / 6.47 ở 10 / 20 / 50 task.

**Kiểm chứng Mệnh đề C1.2 trên dữ liệu thật** (M = 5k, GCV; Avg / Last):

| Thứ tự | 10 task | 20 task | 50 task |
|---|---|---|---|
| repo | 87.60 / **81.41** | 88.13 / **81.41** | 88.38 / **81.41** |
| seed 1993 | 88.21 / **81.41** | 88.69 / **81.41** | 89.02 / **81.41** |
| seed 0 | 86.53 / **81.41** | 87.05 / **81.41** | 87.14 / **81.41** |

**Nhận xét:**
1. **Mệnh đề C1.2 đúng trên dữ liệu thật.** Last giống hệt nhau (81.41) ở cả 9 tổ hợp thứ tự lớp × split; λ ở task cuối cũng giống hệt (1.8·10⁵).
2. **GCV ổn định nhưng làm trơn quá mức.**
   - λ của GCV ≈ 2–3·10⁵, trong khi λ oracle ≈ 10⁴.
   - GCV thấp hơn oracle 0.3 Last (M=5k) và 0.9 Last (M=10k).
   - Cách held-out của P0 tình cờ trúng λ = 10⁴ ở M=10k, nên cho số cao hơn GCV. Nhưng nó không ổn định: λ nhảy từ 0.1 đến 10⁵.
   - Đúng như phân tích ở PLAN, Phụ lục A.3: GCV tối ưu sai số bình phương chứ không phải độ chính xác.
3. **Ở task đầu, GCV thường chọn λ = 10⁻³ (biên dưới của lưới).** Lý do: lúc đó số chiều lớn hơn số mẫu (5000 hoặc 10000 chiều so với 1000–5000 mẫu), nên mô hình gần như nội suy dữ liệu.

### P1.3 E1.2: prior từ text (generalized ridge), M=5k, thứ tự repo

Avg / Last (%):

| Biến thể | 10 task | 50 task | (r, s) chọn ở task cuối |
|---|---|---|---|
| Không prior (E1.1) | 87.60 / 81.41 | 88.38 / 81.41 | – |
| Prior, không dịch gap | 87.60 / 81.41 | 88.38 / 81.41 | s = 0 |
| Prior, có dịch gap | 87.60 / 81.41 | 88.38 / 81.41 | s = 0 |

**Nhận xét:**
- **Không có tác dụng trên CIFAR-100.**
  - GCV chỉ dùng prior (s > 0) ở task đầu; từ đó về sau đều chọn s = 0.
  - Avg và Last giống hệt khi không có prior.
- Đúng với kỳ vọng đã ghi trước: khoảng 500 ảnh mỗi lớp thì dữ liệu lấn át prior.
- Quyết định: bỏ C1.2 khỏi các bước tiếp theo trên CIFAR; giữ lại để thử trên few-shot hoặc ImageNet-R.

### P1.4 E1.3: kết hợp muộn với zero-shot, M=10k, GCV, thứ tự repo

Avg / Last (%):

| a (trọng số zero-shot) | 10 task | 20 task | 50 task |
|---|---|---|---|
| 0 (chỉ head) | 87.85 / 82.05 | 88.20 / 82.05 | 88.38 / 82.05 |
| 0.1 | 87.85 / 82.11 | 88.20 / 82.11 | 88.40 / 82.11 |
| 0.25 | 87.85 / **82.12** | 88.24 / **82.12** | 88.41 / **82.12** |
| 0.5 | 87.76 / 81.84 | 88.16 / 81.84 | 88.34 / 81.84 |
| 1.0 | 87.58 / 81.34 | 87.91 / 81.34 | 88.08 / 81.34 |

**Phân tích lỗi ở task cuối** (100 lớp):
- Head đúng 82.05%, zero-shot đúng 67.14%.
- Trên các ảnh head đoán sai, zero-shot đúng 16.0%.
- Cả hai cùng sai 15.07% số ảnh.

**Nhận xét:**
- Lợi ích tối đa chỉ +0.07 Last (a = 0.25); a ≥ 0.5 làm tệ đi.
- Zero-shot đúng một phần nhỏ trong số lỗi của head (16%, tức khoảng 2.9% tổng số ảnh), nhưng phép cộng log-xác suất không khai thác được phần này.
- Quyết định: không đáng giữ.

### P1.5 E1.4: đặc trưng nhiều tầng (frozen), thứ tự repo

Avg / Last (%):

| Đặc trưng | Số chiều đầu vào | M=5k: 10 task | M=5k: 50 task | M=10k: Last (GCV) |
|---|---|---|---|---|
| h_raw (P0) | 768 | 87.60 / 81.41 | 88.38 / 81.41 | 82.05 |
| L12n (tầng 12, chuẩn hóa L2) | 768 | 87.40 / 81.25 | 88.22 / 81.25 | 81.65 |
| L10–12n | 2304 | 87.89 / 81.45 | 88.67 / 81.45 | 82.27 |
| **L8–12n** | 3840 | **88.17 / 82.00** | **88.93 / 82.00** | **82.81** |

**Nhận xét:**
- **Ghép CLS từ tầng 8 đến 12 giúp +0.6 (M=5k) đến +0.8 (M=10k) Last**, và +0.55 Avg.
- Dòng h_raw khớp chính xác với E1.1 (81.41 / 82.05), nên việc trích lại đặc trưng là nhất quán.
- Đặc trưng đã chuẩn hóa L2 có λ tối ưu khoảng 300–1000, khác xa h_raw (khoảng 10⁵). Điều này đúng với nhận xét ở PLAN, Phụ lục A.1: λ phụ thuộc vào thang đo của đặc trưng.

### P1.6 E1.5: hội tụ theo M (đặc trưng h, Last; không phụ thuộc thứ tự)

| M | Last (GCV) | λ GCV | Last (oracle) | λ oracle |
|---|---|---|---|---|
| 5k | 81.41 | 1.8·10⁵ | 81.70 | 3.2·10³ |
| 10k | 82.05 | 3.2·10⁵ | 82.92 | 10⁴ |
| 15k | **82.52** | 3.2·10⁵ | **83.05** | 1.8·10⁴ |
| 20k | hết bộ nhớ GPU | – | – | – |

**Nhận xét:**
- Tăng M vẫn có lợi nhưng giảm dần: +0.64 (5k → 10k), +0.47 (10k → 15k) với GCV.
- Đúng với xu hướng hội tụ O(1/√M) (PLAN, Phụ lục A.6).

### P1.7 Kết luận P1
- **Cấu hình frozen tốt nhất với GCV:** L8–12n, M = 10k → **Last 82.81**. Kết hợp với M = 15k có thể lên khoảng 83.3, nhưng chưa chạy.
- **Chỉ hai thành phần có ích:**
  - Đặc trưng nhiều tầng: +0.6–0.8.
  - Tăng M: +0.5 mỗi lần tăng 5k.
- **Không có ích trên CIFAR:** prior text (0.0) và fusion zero-shot (+0.07).
- **GCV:** cho tính bất biến theo thứ tự hoàn toàn (đã kiểm chứng), nhưng thấp hơn oracle 0.3–0.9. Có thể cải thiện bằng LOO trên task hiện tại (P1b, PLAN Phụ lục A.3).
- **Toàn bộ tối ưu head chỉ cộng thêm chưa tới 1 điểm.** Điều này xác nhận nhận định ở PLAN: đặc trưng frozen đã gần bão hòa.

---

## Phần E2.0. Cổng quyết định: thích nghi joint + head giải tích

### E2.0.1 Mục đích và cấu hình
Đo **trần** của hướng "thích nghi backbone + head giải tích". Thí nghiệm này **không** học tăng dần: nó huấn luyện trên toàn bộ 100 lớp cùng lúc.

| Thành phần | Cấu hình |
|---|---|
| Thích nghi | LoRA r = 8, α = 16 trên `mlp.c_fc` và `mlp.c_proj` của cả 12 block visual (589,824 tham số). Text encoder đóng băng. |
| Loss | Cross-entropy trên 100·cos(z, t_c), với 100 lớp, prompt "a good photo of a {}." |
| Huấn luyện | AdamW, lr 1e-3, OneCycle (cosine), 3 epoch, batch 64, AMP fp16, augmentation RandomResizedCrop(0.6–1) + flip |
| Đánh giá sau mỗi epoch | Trích h (train không augmentation, test). Đo: (1) text head; (2) ridge trên h; (3) RanPAC M=10k. λ chọn bằng GCV. |
| Hạ tầng | Kaggle T4, 55 phút. Code: `spanclip/jobs/e20_joint_lora.py` |

### E2.0.2 Kết quả (độ chính xác trên 100 lớp, %)

| Thời điểm | Text head | Ridge trên h | **RanPAC 10k trên h** |
|---|---|---|---|
| Epoch 0 (frozen) | 67.22 | 78.44 | 82.07 |
| Epoch 1 | 81.79 | 84.82 | 87.37 |
| Epoch 2 | 87.46 | 87.22 | 88.96 |
| Epoch 3 | 89.14 | 88.04 | **89.61** |

### E2.0.3 Nhận xét và quyết định
1. **Kiểm tra tính đúng:** ở epoch 0, RanPAC 10k đạt 82.07, khớp với E1.5 (82.05). Pipeline trích đặc trưng và head nhất quán giữa các job.
2. **Thích nghi joint làm đặc trưng tốt hơn rất nhiều:** RanPAC tăng từ 82.07 lên **89.61 (+7.5 Last)**. Chỉ sau 1 epoch đã +5.3.
3. **Head giải tích vẫn có giá trị sau khi thích nghi:** 89.61, cao hơn text head 89.14 và ridge tuyến tính 88.04.
4. **Quyết định theo cổng ở PLAN 4.1:**
   - Chênh lệch +7.5 lớn hơn nhiều so với ngưỡng 1.5, nên **qua cổng**.
   - CIFAR-100 không bão hòa đối với thích nghi; tiếp tục P2 trên CIFAR.
   - Khoảng cách cần thu hẹp bằng continual learning là từ frozen (khoảng 82.8) đến joint (khoảng 89.6), tức khoảng 7 điểm.
5. **Lưu ý:** đây là *trần*, vì được thấy dữ liệu của mọi lớp cùng lúc. Khó khăn của P2 là đạt được một phần lợi ích này khi dữ liệu đến tuần tự, mà không phá thống kê của các lớp cũ.

---

## Phần P2. Thích nghi backbone khi học tăng dần + head giải tích

### P2.1 Mục đích và cấu hình
Thu hẹp khoảng cách giữa frozen (82.8 Last) và trần joint (89.6, E2.0) trong điều kiện học tăng dần. Lý thuyết ở PLAN mục C2, C2.2, C3.

| Thành phần | Cấu hình chung |
|---|---|
| Backbone | OpenAI CLIP ViT-B/16, fp32 + AMP. LoRA r = 8, α = 16 trên `mlp.c_fc` và `mlp.c_proj` của 12 block visual (giống E2.0). |
| Huấn luyện mỗi task | 3 epoch, AdamW lr 1e-3 OneCycle, batch 64, augmentation như E2.0. Loss: cross-entropy trên text classifier, chỉ gồm các lớp của task hiện tại. |
| Head | CLS tầng 8–12 (LN + L2 từng tầng, ghép thành 3840 chiều) → RP M=10k → ridge, λ chọn bằng GCV (cấu hình tốt nhất của P1) |
| Thứ tự lớp | repo |
| Code | `spanclip/jobs/p2_adapt.py`; job trong `kaggle/runs/p2*`; kết quả trong `kaggle/results/p2*/` |

**Hai chiến lược:**
- **P2a (thích nghi ở task 1 rồi đóng băng):**
  - Huấn luyện LoRA trên task 1, sau đó đóng băng.
  - Đặc trưng không đổi từ task 2 trở đi, nên head **chính xác** bằng joint trên các đặc trưng đó.
- **P2b (thích nghi liên tục + chiếu mềm C2.2):**
  - Huấn luyện LoRA ở mọi task.
  - Update cuối của cả hai nhân tử A, B được chiếu mềm theo hiệp phương sai đầu vào của dữ liệu cũ (1000 ảnh/task, mọi token), với ε = c·(trị riêng trung bình).
  - c = ∞ nghĩa là không chiếu (fine-tune tuần tự thường).
  - Thống kê G, C của lớp cũ **giữ nguyên** (không làm mới).

**Hai chẩn đoán**, chỉ dùng để đo, không dùng để train hay xây head:
- **Drift:** ‖u_cuối − u_lúc học‖/‖u_lúc học‖, đo trên ảnh test của từng task cũ.
- **Head với thống kê làm mới:** tính lại G, C từ toàn bộ ảnh train bằng backbone cuối cùng. Đây là mức đạt được nếu drift được bù hoàn hảo.

**Hạ tầng:** 5 job Kaggle T4 chạy song song. P2a mất 55 phút; mỗi job P2b khoảng 145 phút.

### P2.2 Kết quả P2a (thích nghi ở task 1 rồi đóng băng)

| Split | Avg | Last | Avg FR | Last FR | Last (oracle λ) | Frozen tốt nhất (P1, Last) | MG-CLIP | DMNSP |
|---|---|---|---|---|---|---|---|---|
| 10 task (task 1 có 10 lớp) | **90.23** | **84.72** | 3.47 | 5.04 | 85.35 | 82.81 | 86.98 / 80.16 | 87.25 / 79.43 |
| 20 task (task 1 có 5 lớp) | 88.96 | 82.23 | 4.21 | 6.35 | 82.94 | 82.81 | 85.75 / 77.86 | 85.04 / 77.23 |
| 50 task (task 1 có 2 lớp) | 77.40 | 65.61 | 8.13 | 11.23 | 67.74 | 82.81 | 85.03 / 76.12 | 84.11 / 75.01 |

### P2.3 Kết quả P2b (thích nghi liên tục + chiếu mềm, thống kê cũ giữ nguyên)

| c (độ mạnh chiếu) | Tỉ lệ update giữ lại | 10 task: Avg / Last / Last FR | 50 task: Avg / Last / Last FR | Drift TB lớp cũ (10 / 50 task) | **Last với thống kê làm mới** (10 / 50 task) |
|---|---|---|---|---|---|
| ∞ (không chiếu) | 1.00 | 52.64 / 29.59 / 75.51 | 10.39 / 2.45 / 98.73 | 0.41 / 0.52 | 84.73 / 78.49 |
| 1 | 0.49 | 67.85 / 51.45 / 51.26 | 35.16 / 29.40 / 71.34 | 0.30 / 0.38 | 86.82 / 84.22 |
| 0.1 | 0.20 | 75.44 / 60.82 / 40.26 | 50.12 / 42.74 / 57.57 | 0.22 / 0.30 | **86.90** / **84.51** |
| 0.01 | 0.09 | 77.89 / 60.46 / 39.64 | 66.86 / 53.25 / 45.63 | 0.23 / 0.27 | 85.91 / 83.59 |

### P2.4 Nhận xét

**1. P2a đạt mục tiêu chính ở split 10 task, nhưng thất bại ở 50 task.**
- **10 task: Avg 90.23 / Last 84.72**, kết quả tốt nhất từ đầu dự án.
  - So với frozen tốt nhất: +1.9 Last. So với MG-CLIP: +4.6 Last, +3.3 Avg. So với DMNSP: +5.3 Last.
  - Vượt mục tiêu "+1 Last ở 10 task" (mới đo trên 1 thứ tự lớp).
- **50 task: Last 65.61, thấp hơn frozen 17 điểm.**
  - Task 1 chỉ có 2 lớp; loss xuống 0.002 sau 3 epoch, tức LoRA quá khớp với một bài toán phân loại 2 lớp và làm hỏng đặc trưng tổng quát.
  - Ở 20 task (task 1 có 5 lớp), kết quả chỉ ngang frozen.
- **Kết luận:** mức độ thích nghi phải tương xứng với lượng thông tin của task 1. Đây đúng là chỗ quy tắc giữ modality gap của MG-CLIP (C4) có thể giúp.

**2. P2b: thống kê cũ bị drift là nút thắt chính, không phải chất lượng đặc trưng.**
- Last với thống kê cũ rất thấp: 29.6–60.8 ở 10 task, 2.5–53.3 ở 50 task.
- Nhưng **cùng backbone đó, nếu làm mới thống kê thì đạt 84.7–86.9 (10 task) và 78.5–84.5 (50 task)**.
  - Với c = 0.1: 86.90 (10 task), cao hơn P2a (84.72) và frozen (82.81).
  - Với c = 0.1: 84.51 (50 task), cao hơn frozen (82.81).
  - Nghĩa là **thích nghi liên tục cho đặc trưng tốt hơn**, nhưng toàn bộ lợi ích bị mất vì head dựa trên thống kê đã lỗi thời. Chênh lệch giữa thống kê cũ và thống kê làm mới là 25–76 điểm.
- Chiếu mềm giảm drift, nhưng **không đủ**:
  - Ngay cả c = 0.01, chỉ giữ 9% độ lớn update, drift trung bình của lớp cũ vẫn ở mức 0.23 (23% độ lớn của vector đặc trưng).
  - Drift giảm rất chậm theo c: từ 0.41 (c = ∞) xuống 0.22–0.23 (c = 0.1 và 0.01).
- Đúng như Bổ đề C3.1 dự đoán: với δ lớn như vậy, sai lệch của head lớn.

**3. Ba nguyên nhân khả dĩ khiến chiếu mềm không chặn được drift** (giả thuyết, cần kiểm chứng):
- **(a) Hiệp phương sai bị token ảnh chi phối.**
  - S̄ lấy trung bình trên 197 token, trong đó 196 là token của các ô ảnh (patch).
  - Head lại dùng **token CLS** ở tầng 8–12, nên các hướng riêng của CLS gần như không được bảo vệ.
- **(b) Drift tích lũy theo số bước và qua nhiều tầng.**
  - Chặn C2.1 chỉ đúng cho từng bước và từng lớp. Qua khoảng 230 bước mỗi task và 12 tầng, drift cộng dồn (C3.2, chưa chứng minh).
  - Drift lớn nhất ở task cũ nhất (0.39–0.70), đúng với kiểu tích lũy.
- **(c) S̄ tính tại thời điểm học task đó** bằng backbone lúc ấy. Khi các tầng trước thay đổi, đầu vào thật của tầng sau trên dữ liệu cũ cũng đổi, nên S̄ không còn mô tả đúng.

**4. Hệ quả cho phương pháp:** thứ cần là *bù drift cho thống kê* (P2c), hoặc *chặn drift ngay tại token CLS*. Riêng việc chiếu mềm như hiện tại là không đủ.

## Phần P2.2. Vòng thí nghiệm thứ hai của P2

Thiết kế ở PLAN mục 4.3. Code: `spanclip/jobs/e21_gauss.py`, `spanclip/jobs/p2_adapt.py` (các MODE `P2a-gap`, `P2a-prop`, tuỳ chọn `CLS_COV`). Kết quả: `kaggle/results/{e21-gauss, p2a-gap, ...}/`.

### P2.2.1 E2.1: cái giá của việc tái tạo thống kê từ Gaussian (đặc trưng frozen)

**Cấu hình:**
- Đặc trưng frozen L8–12n (3840 chiều) lấy từ job `p1-E14`. Head RP M=10k + ridge.
- Head bất biến theo thứ tự lớp (Mệnh đề C1.2), nên chỉ cần báo Last.
- Mỗi biến thể giữ một loại thống kê cho mỗi lớp, sinh mẫu giả u ~ N(μ_c, Σ), đưa qua φ = ReLU(Rᵀu), rồi tính G, C.

| Biến thể | Lưu cho mỗi lớp | Số mẫu giả / lớp | Last (GCV) | Last (oracle λ) | So với exact (GCV) |
|---|---|---|---|---|---|
| exact (đặc trưng thật) | toàn bộ ảnh | – | **82.81** | 83.33 | – |
| mean (chỉ μ_c, Σ = 0) | μ_c | 500 | 62.31 | 71.29 | −20.5 |
| shared (μ_c + một Σ dùng chung) | μ_c (+ 1 ma trận chung) | 500 | 79.56 | 79.66 | −3.3 |
| lowrank64 (μ_c + Σ_c hạng 64 + phần dư đẳng hướng) | μ_c, 64 vector riêng, 64 trị riêng, 1 số | 500 | 81.19 | 81.38 | −1.6 |
| full (μ_c + Σ_c đầy đủ) | μ_c, Σ_c | 500 | 81.40 | 81.40 | −1.4 |
| full | μ_c, Σ_c | 2000 | **82.09** | 82.17 | **−0.7** |

**Nhận xét:**
- **Hiệp phương sai riêng từng lớp là cần thiết.** Chỉ dùng trung bình mất 20 điểm, vì φ phi tuyến nên E[φ(u)] ≠ φ(E[u]). Dùng chung một Σ vẫn mất 3.3 điểm.
- **Σ_c hạng 64 gần bằng Σ_c đầy đủ** (81.19 so với 81.40 ở cùng 500 mẫu). Bộ nhớ chỉ khoảng 64×3840 số thực mỗi lớp, thay vì 3840².
- Phần mất còn lại chủ yếu do **sai số lấy mẫu Monte-Carlo**: tăng từ 500 lên 2000 mẫu thì Full mất 0.7 thay vì 1.4. Dự kiến lowrank64 với 2000 mẫu cũng gần mức này (chưa đo).
- **Kết luận cho cổng của P2c:** mức mất khi tái tạo nằm ở 0.7–1.6 điểm, gần ngưỡng "dưới khoảng 1 điểm". So với khoảng chênh 25–40 điểm giữa thống kê cũ và thống kê làm mới ở P2b, chi phí này nhỏ. **Cổng P2c đạt.**

### P2.2.2 P2a-gap: dừng huấn luyện task 1 theo quy tắc gap của MG-CLIP

**Cấu hình:**
- Giống P2a: LoRA chỉ được huấn luyện ở task 1, sau đó đóng băng. Ngân sách tối đa 3 epoch.
- Khác P2a ở chỗ dừng sớm: kiểm tra 4 lần mỗi epoch. Nếu |neg − neg₀|/neg₀ > τ = 10% (neg là độ tương đồng ảnh–text âm, Eq.2 của MG-CLIP, chỉ tính trên các lớp đã thấy) thì dừng và khôi phục tham số ở lần kiểm tra trước.

| Split | Bước dùng / ngân sách | Avg | Last | Avg FR | Last FR | Last (oracle λ) | P2a (không dừng sớm) Avg / Last | Frozen tốt nhất | MG-CLIP | DMNSP |
|---|---|---|---|---|---|---|---|---|---|---|
| 10 task | 234 / 234 (không dừng) | **90.31** | **85.01** | 3.51 | 5.54 | 85.61 | 90.23 / 84.72 | 82.81 | 86.98 / 80.16 | 87.25 / 79.43 |
| 20 task | 117 / 117 (không dừng) | 89.36 | 82.57 | 4.32 | 6.56 | 83.26 | 88.96 / 82.23 | 82.81 | 85.75 / 77.86 | 85.04 / 77.23 |
| 50 task | **6 / 45** (dừng ở bước 9 với Δ_neg = 21.9%, quay về bước 6) | 88.51 | 81.23 | 4.58 | 7.03 | 82.12 | 77.40 / 65.61 | 82.81 | 85.03 / 76.12 | 84.11 / 75.01 |

**Nhận xét:**
- **Quy tắc gap cứu được split 50 task:** Last tăng từ 65.61 lên 81.23 (+15.6), Avg từ 77.40 lên 88.51. Ở 50 task, Δ_neg vượt 10% rất sớm (bước 9, 21.9%), nên chỉ giữ 6 bước thích nghi.
- **Quy tắc không ảnh hưởng split 10 và 20 task:** Δ_neg luôn dưới 6%, nên không dừng sớm. Kết quả ngang P2a, chênh 0.3 điểm do tính không tất định của GPU.
- **So với baseline:** P2a-gap vượt MG-CLIP và DMNSP ở cả 3 split, cả Avg lẫn Last. Ví dụ ở 50 task: +5.1 Last so với MG-CLIP, +6.2 so với DMNSP.
- **Hạn chế:** ở 50 task, Last (81.23) vẫn thấp hơn frozen (82.81) 1.6 điểm; Avg thì cao hơn nhiều (88.51). Nghĩa là 6 bước trên 2 lớp vẫn làm đặc trưng hơi lệch, dù không còn sập. Ở 20 task, Last chỉ ngang frozen.
- **Hệ quả:** P2a-gap là một phương pháp ổn định ở mọi split. Muốn vượt frozen về Last ở các split nhiều task thì phải thích nghi tiếp ở các task sau, tức P2b hoặc P2c.

### P2.2.3 P2a-prop: số bước ở task 1 tỉ lệ với số lớp

**Cấu hình:** giống P2a. Số bước = (số lớp của task 1 / 10) × ngân sách 3 epoch, tức là dùng đúng số bước tuyệt đối như split 10 task, tính trên mỗi lớp.

| Split | Bước dùng | Avg | Last | Avg FR | Last FR | Last (oracle λ) | P2a-gap Avg / Last |
|---|---|---|---|---|---|---|---|
| 20 task | 58 / 117 | 89.27 | 82.70 | 4.03 | 6.17 | 83.36 | 89.36 / 82.57 |
| 50 task | 9 / 45 | 88.44 | 81.03 | 4.56 | 7.26 | 81.84 | 88.51 / 81.23 |

**Nhận xét:**
- P2a-prop cho kết quả ngang P2a-gap (chênh ≤ 0.2). Nguyên nhân sập ở 50 task đúng là **huấn luyện quá nhiều bước trên quá ít lớp**.
- Quy tắc gap tìm được số bước phù hợp (6 bước) một cách **tự động**, không cần biết trước số lớp. P2a-prop thì cần chọn tỉ lệ bằng tay.
- Cả hai đều dừng ở khoảng 81 Last ở 50 task: thích nghi chỉ trên 2 lớp thì không thể vượt frozen.

### P2.2.4 P2b-cls: thêm hiệp phương sai riêng của token CLS vào phép chiếu

**Cấu hình:**
- Giống P2b (thích nghi liên tục, chiếu mềm C2.2 cho cả A và B, thống kê cũ giữ nguyên).
- Khác ở chỗ S̄ = S̄_token (trung bình mọi token) + S̄_CLS (chỉ token CLS). Token CLS được bảo vệ ngang với toàn bộ token ảnh gộp lại, thay vì chỉ chiếm 1/197.

| Biến thể | Tỉ lệ update giữ lại | 10 task: Avg / Last / Last FR | 50 task: Avg / Last / Last FR | Drift TB lớp cũ (10 / 50 task) | Last với thống kê làm mới (10 / 50 task) |
|---|---|---|---|---|---|
| P2b c = 0.1 (P2.3) | 0.20 | 75.44 / 60.82 / 40.26 | 50.12 / 42.74 / 57.57 | 0.22 / 0.30 | 86.90 / 84.51 |
| **P2b-cls c = 0.1** | 0.22 / 0.26 | 84.24 / 72.45 / 26.71 | 68.91 / 56.66 / 42.94 | 0.197 / 0.258 | **87.04** / 84.10 |
| P2b c = 0.01 (P2.3) | 0.09 | 77.89 / 60.46 / 39.64 | 66.86 / 53.25 / 45.63 | 0.23 / 0.27 | 85.91 / 83.59 |
| **P2b-cls c = 0.01** | 0.10 / 0.12 | **88.84 / 78.73** / 16.70 | **77.70 / 66.49** / 30.08 | **0.146 / 0.215** | 85.85 / 83.16 |
| *Tham chiếu:* frozen tốt nhất / P2a-gap | – | – / 82.81 · 90.31 / 85.01 | – / 82.81 · 88.51 / 81.23 | – | – |

Drift theo task (P2b-cls c = 0.01, 50 task): khoảng 0.35–0.38 ở 20 task đầu, giảm dần còn khoảng 0.05–0.10 ở các task cuối.

**Nhận xét:**
- **Giả thuyết (a) đúng một phần.** Thêm S̄_CLS làm drift giảm rõ (c = 0.01, 10 task: 0.23 → 0.146), và Last tăng 12–18 điểm ở cùng c (10 task: 60.46 → 78.73; 50 task: 53.25 → 66.49).
- **Vẫn chưa đủ:**
  - Last với thống kê cũ vẫn thấp hơn frozen 4 điểm (10 task) và 16 điểm (50 task).
  - Drift ở task cũ nhất vẫn 0.35–0.42 ở 50 task, đúng kiểu tích lũy qua nhiều task (giả thuyết (b)).
- **Thích nghi liên tục vẫn tốt cho đặc trưng:** Last với thống kê làm mới đạt 83.2–87.0, đều cao hơn frozen.
- **Đánh đổi:** chiếu mạnh hơn giảm drift nhưng cũng giảm chất lượng đặc trưng. Thống kê làm mới: 87.04 (c = 0.1) so với 85.85 (c = 0.01).

### P2.2.5 Kết luận P2.2
1. **P2a-gap** là phương pháp tốt nhất hiện có:
   - 10 task 90.31 / 85.01, đạt mục tiêu +1 Last (1 thứ tự lớp);
   - ổn định ở mọi split, vượt MG-CLIP và DMNSP ở cả 3 split;
   - nhưng chưa vượt frozen ở 50 task (81.23 so với 82.81).
2. **Chiếu mềm, kể cả khi bảo vệ token CLS, không thể tự loại bỏ drift.** Phải bù drift cho thống kê.
3. **E2.1 cho thấy tái tạo thống kê từ Gaussian chỉ mất 0.7–1.6 điểm,** nên có thể bù drift bằng cách dịch μ_c và tái sinh G, C.
4. **Bước tiếp theo đề xuất, P2c:**
   - kết hợp P2a-gap ở task 1 với P2b-cls c = 0.01 ở các task sau;
   - bù drift (HopDC) cho μ_c, Σ_c (hạng 64), rồi tái sinh G, C;
   - mục tiêu: đóng khoảng cách giữa Last với thống kê cũ (66.5 ở 50 task) và Last với thống kê làm mới (83.2).

## Phần P2c. Bù drift cho thống kê lớp cũ

Thiết kế và lý thuyết ở PLAN mục 4.4 (Mệnh đề C3.4, Hệ quả C3.5). Code: `spanclip/jobs/p2_adapt.py` (MODE `P2c`) và các hàm `gauss_bank`, `lin_drift`, `kern_drift`, `add_weighted` trong `spanclip/heads.py`. Kết quả: `kaggle/results/p2c-*/`.

### P2c.1 Cấu hình
| Thành phần | Cấu hình |
|---|---|
| Task 1 | LoRA với quy tắc gap τ = 10% (P2a-gap). Ở split 10 task, quy tắc không kích hoạt (234/234 bước). |
| Task ≥ 2 | LoRA liên tục + chiếu mềm C2.2 + hiệp phương sai CLS (P2b-cls), c ∈ {0.01, 0.1} |
| Lớp cũ | Chỉ lưu Gaussian (μ_c + Σ_c hạng 64 + phần dư), sinh 1000 mẫu giả mỗi lớp, trọng số 0.5 trong head |
| Bù drift (cùng một backbone) | **none:** không bù. **lin:** affine, ridge + GCV. **kern:** Nadaraya–Watson, băng thông chọn bằng LOO. Mô hình drift học từ các cặp (u_trước, u_sau) của ảnh task hiện tại. |
| Head | RP M=10k, ridge, GCV trên [mẫu giả của lớp cũ + đặc trưng thật của task hiện tại] |

### P2c.2 Kết quả split 10 task

| c | Cách bù | Avg | Last | Avg FR | Last FR | Sai số tâm lớp cũ cuối chuỗi |
|---|---|---|---|---|---|---|
| 0.01 | none | 89.04 | 82.27 | 7.31 | 11.58 | 0.080 |
| 0.01 | **lin** | **89.87** | **83.73** | 5.02 | 8.37 | **0.048** |
| 0.01 | kern | 89.79 | 83.63 | 5.32 | 8.97 | 0.053 |
| 0.1 | none | 84.25 | 74.84 | 17.08 | 24.00 | 0.121 |
| 0.1 | lin | 84.92 | 70.51 | 13.85 | 26.74 | 0.133 |
| 0.1 | kern | 85.04 | 71.33 | 14.60 | 26.82 | 0.165 |

**Các mức trần và tham chiếu** (Last, 10 task):

| | c = 0.01 | c = 0.1 |
|---|---|---|
| Gaussian tái tạo từ đặc trưng thật của backbone cuối (bù hoàn hảo) | 84.78 | 86.11 |
| Thống kê thật của backbone cuối | 85.85 | 86.68 |
| Drift trung bình của lớp cũ | 0.104 | 0.173 |
| P2b-cls (thống kê thật nhưng cũ) | 78.73 | 72.45 |
| **P2a-gap** | 90.31 / 85.01 | |
| Frozen tốt nhất | 82.81 | |

**Chẩn đoán mô hình drift** (từng task):
- lin: GCV chọn λ ≈ 0.18–0.32; R² trong mẫu 0.67–0.85.
- kern: luôn chọn q = 0.03; R² leave-one-out 0.47–0.67.
- Drift của task hiện tại sau một task: 0.05–0.08 (c = 0.01) và 0.13–0.18 (c = 0.1).

### P2c.3 Nhận xét (split 10 task)
1. **Với c = 0.01, bù drift có tác dụng:**
   - lin tăng Last từ 82.27 lên 83.73 (+1.5) và giảm Last FR từ 11.6 xuống 8.4.
   - Sai số tâm lớp giảm từ 0.080 xuống 0.048.
   - Phương pháp lấp được khoảng 58% khoảng cách từ none (82.27) đến trần Gaussian (84.78).
   - lin nhỉnh hơn kern một chút, đúng dự đoán của C3.4 rằng drift chủ yếu là toàn cục.
2. **Với c = 0.1, bù drift làm Last giảm** (74.8 xuống 70.5–71.3), dù Avg tăng nhẹ.
   - Drift mỗi task lớn gấp khoảng 2.5 lần. Mô hình drift chỉ giải thích khoảng 78% (trong mẫu, và còn kém hơn khi ngoại suy sang lớp cũ).
   - Sai số còn dư cộng dồn qua 9 lần bù: sai số tâm lớp của lin (0.133) lớn hơn cả khi không bù (0.121).
   - Theo Hệ quả C3.5, bù chỉ có lợi khi δ_res ≪ δ, mà ở c = 0.1 điều kiện này không thỏa.
3. **Bank Gaussian không bù vẫn tốt hơn thống kê thật nhưng cũ:** 82.27 so với 78.73 (c = 0.01), 74.84 so với 72.45 (c = 0.1). Có thể do hiệp phương sai làm mờ phân phối, khiến head bớt nhạy với dịch chuyển nhỏ. Đây mới là giả thuyết.
4. **Ở split 10 task, P2c chưa vượt P2a-gap** (83.73 so với 85.01 Last).
   - Bản thân trần của thích nghi liên tục với c = 0.01 (thống kê thật 85.85, Gaussian 84.78) chỉ cao hơn P2a-gap rất ít.
   - Với 10 lớp ở task 1, thích nghi một lần đã lấy được gần hết lợi ích. Cơ hội của P2c nằm ở split 50 task, nơi P2a-gap chỉ đạt 81.23.

### P2c.4 Split 50 task

**Task 1:** quy tắc gap dừng ở bước 6 trên ngân sách 45 (Δ_neg = 17.4% ở bước 9). Từ task 2, tỉ lệ update giữ lại trung bình 0.11.

| c | Cách bù | Avg | Last | Avg FR | Last FR | Sai số tâm lớp cũ |
|---|---|---|---|---|---|---|
| 0.01 | **none** | **79.80** | **75.89** | 13.55 | 19.61 | 0.116 |
| 0.01 | lin | 77.57 | 70.40 | 15.47 | 25.32 | 0.104 |
| 0.01 | kern | 77.01 | 68.54 | 16.59 | 27.62 | 0.159 |
| 0.1 | none | 72.90 | 65.61 | 23.02 | 33.44 | 0.182 |
| 0.1 | lin | 57.06 | 35.19 | 39.27 | 63.78 | 0.218 |
| 0.1 | kern | 55.40 | 37.34 | 41.51 | 62.18 | 0.492 |

Với c = 0.1 (50 task): task 1 dừng ở bước 18/45; tỉ lệ update giữ lại trung bình 0.26; drift tích lũy của lớp cũ 0.241. Trần thống kê thật **85.72**, trần Gaussian 84.71. Bù drift sụp đổ (Last 35–37), xác nhận drift lớn + bù sai cộng dồn qua 49 task là thảm họa.

**Trần và tham chiếu** (Last, 50 task, c = 0.01):

| | Last |
|---|---|
| **Thống kê thật của backbone cuối** | **85.26** (cao hơn frozen 82.81, đạt ngưỡng mục tiêu 84.9) |
| Gaussian tái tạo từ đặc trưng thật (bù hoàn hảo) | 83.76 |
| P2b-cls c=0.01 (thống kê thật nhưng cũ, không có quy tắc gap) | 66.49 |
| P2a-gap | 81.23 |
| Frozen tốt nhất | 82.81 |

**Chẩn đoán:**
- Drift của task hiện tại sau một task: trung bình 0.046.
- Drift tích lũy của lớp cũ: trung bình 0.158, task cũ nhất tới 0.23–0.27.
- lin: λ ∈ [0.1, 0.56], R² trong mẫu 0.81.
- kern: q = 0.03, R² leave-one-out 0.55.

### P2c.5 Nhận xét
1. **Ở 50 task, bù drift làm hại:** none 75.89, lin 70.40, kern 68.54.
   - Mỗi task chỉ có 2 lớp (1000 ảnh), trong khi ma trận drift có kích thước 3841 × 3840. GCV chọn λ nhỏ (0.1–0.56), nên mô hình **quá khớp**: R² trong mẫu 0.81 nhưng ngoại suy kém sang lớp khác.
   - Sai số tâm lớp của lin chỉ giảm nhẹ (0.116 → 0.104), nhưng Last giảm 5.5 điểm. Ánh xạ affine ước lượng từ N < D mẫu **làm méo hiệp phương sai** của mẫu giả (co giãn theo các hướng ngẫu nhiên), và sai số này cộng dồn qua 49 lần bù.
   - GCV và LOO đo sai số *trong phân phối* (các lớp hiện tại). Mục tiêu thật là *ngoại suy sang lớp khác*. Tiêu chí chọn λ đang không khớp với mục tiêu.
2. **Bank Gaussian + quy tắc gap đã là một bước tiến lớn:** none 75.89 so với P2b-cls 66.49 (+9.4). Nhưng vẫn kém P2a-gap (81.23) và frozen (82.81).
3. **Phát hiện quan trọng nhất: thích nghi liên tục cho đặc trưng đạt mục tiêu ở 50 task.**
   - Thống kê thật trên backbone cuối đạt **85.26 Last**, vượt frozen 2.45 điểm (mục tiêu là +2).
   - Ngay cả Gaussian từ đặc trưng thật cũng đạt 83.76.
   - Nút thắt duy nhất còn lại là *theo dõi thống kê của lớp cũ*: khoảng cách giữa none và trần Gaussian là 7.9 điểm.
4. **Hướng tiếp theo**, cần duyệt:
   - **(a) Chỉ dịch tâm:** dịch cả bank của một lớp theo δ̂(μ_c), giữ nguyên hình dạng hiệp phương sai, để tránh làm méo Σ.
   - **(b) Chọn λ cho mô hình drift bằng leave-one-class-out:** khớp với mục tiêu ngoại suy sang lớp khác. Thêm biến thể drift hạng thấp (reduced-rank).
   - **(c) Giảm drift ngay từ nguồn:** chưng cất đặc trưng CLS tầng 8–12 trên dữ liệu hiện tại, dùng đầu ra của backbone trước làm đích. Như vậy drift nhỏ đi và bù drift trở nên dễ hơn (Hệ quả C3.5).

## Phần P2d. Bù drift chỉ dịch tâm + chọn bằng leave-one-class-out

Thiết kế ở PLAN mục 4.5. Code: `drift_suite`, `apply_bank_mean` trong `spanclip/heads.py`; `p2_adapt.py` (MODE `P2c`, `BANKS`). Kết quả: `kaggle/results/p2d-*/`.
Cấu hình backbone giống P2c (task 1 gap τ = 10%, task ≥ 2 LoRA + chiếu mềm C2.2 + CLS cov). Các bank dùng chung một backbone.

### P2d.1 Split 10 task, c = 0.01

| Bank | λ | Cách áp dụng | Avg | Last | Avg FR | Last FR | Sai số tâm lớp cũ |
|---|---|---|---|---|---|---|---|
| none | – | – | 89.02 | 82.66 | 7.29 | 11.34 | 0.068 |
| lin_m | GCV | dịch tâm | 90.01 | 84.02 | 5.05 | 8.56 | 0.048 |
| loco | LOCO mẫu | affine đầy đủ | 89.98 | 84.02 | 4.92 | 8.23 | 0.042 |
| **loco_m** | LOCO trung bình | dịch tâm | **90.03** | **84.15** | 4.98 | 8.29 | 0.041 |
| rr_m | LOCO + hạng | dịch tâm | 89.95 | 83.96 | 5.17 | 8.62 | 0.040 |

Tham chiếu (Last): trần Gaussian 85.09, trần thống kê thật 86.30, P2c lin 83.73 (run khác, none 82.27), P2a-gap 85.01, frozen 82.81.

**Chẩn đoán:**
- LOCO chọn λ lớn hơn GCV 3–30 lần (λ_gcv = 0.32; λ_loco ∈ [1, 3.2]; λ_loco_m ∈ [0.32, 10]).
- R² LOCO của trung bình lớp 0.65–0.93 (tại λ_gcv: 0.57–0.93); R² LOCO theo mẫu chỉ 0.32–0.65.
- Hạng được chọn luôn là 64 (biên trên của lưới) → drift không nằm trong ít hướng; hạng thấp không giúp.

**Nhận xét:**
1. Ở 10 task, mọi biến thể P2d tốt hơn none +1.3–1.5 Last và tương đương nhau (chênh ≤ 0.2, trong mức nhiễu một run). Khoảng cách none → trần Gaussian được lấp 54–61%.
2. Dịch tâm và LOCO không gây hại ở 10 task nhưng cũng không đem lại lợi rõ rệt so với lin, vì drift mỗi task nhỏ (0.05–0.11) và 10 lớp/task đủ để ước lượng. Phép thử thật sự là split 50 task (đang chạy).
3. Vẫn chưa vượt P2a-gap (85.01).

### P2d.2 Split 10 task, c = 0.1

| Bank | Avg | Last | Avg FR | Last FR | Sai số tâm lớp cũ |
|---|---|---|---|---|---|
| none | 85.49 | 76.11 | 14.92 | 22.12 | 0.118 |
| lin_m (GCV, dịch tâm) | 85.05 | **70.66** | 14.23 | 27.16 | 0.123 |
| loco (affine đầy đủ) | 87.37 | 76.10 | 10.84 | 20.81 | 0.107 |
| **loco_m** | **87.43** | **76.95** | 11.04 | 20.09 | 0.112 |
| rr_m | 87.43 | 76.81 | 11.30 | 20.47 | 0.112 |

**Tham chiếu:** trần thống kê thật 87.53, trần Gaussian 86.45. Drift tích lũy của lớp cũ 0.165.

**Chẩn đoán:**
- λ_gcv ≈ 0.1–0.32, trong khi λ_loco_m có trung vị 31.6, gấp khoảng 100 lần.
- R² LOCO của trung bình lớp tại λ_gcv là 0.16–0.62, tại λ_loco_m là 0.42–0.75.

### P2d.3 Split 50 task, c = 0.01

Bản `p2d-c001-s50b` (loidinhnhat). Bản gốc `p2d-c001-s50` cùng cấu hình đang chạy để ước lượng nhiễu giữa hai lần chạy. Task 1 dừng ở bước 6/45; tỉ lệ update giữ lại trung bình 0.11.

| Bank | λ | Cách áp dụng | Avg | Last | Avg FR | Last FR | Sai số tâm lớp cũ |
|---|---|---|---|---|---|---|---|
| none | – | – | 79.78 | 75.34 | 13.40 | 19.89 | 0.122 |
| lin_m | GCV | dịch tâm | 77.96 | **71.28** | 15.52 | 24.63 | 0.104 |
| loco | LOCO theo mẫu | affine đầy đủ | 80.67 | 76.45 | 12.09 | 18.33 | 0.082 |
| loco_m | LOCO theo trung bình | dịch tâm | 80.24 | 76.72 | 12.39 | 18.24 | 0.081 |
| **rr_m** | LOCO + hạng | dịch tâm | **80.67** | **77.33** | 11.93 | 17.55 | **0.080** |
| *(P2c, run khác) lin* | GCV | affine đầy đủ | 77.57 | 70.40 | 15.47 | 25.32 | 0.104 |

**Tham chiếu** (Last):

| | Last |
|---|---|
| Trần thống kê thật | 85.24 |
| Trần Gaussian | 83.93 |
| Frozen | 82.81 |
| P2a-gap | 81.23 |

**Chẩn đoán qua 49 lần bù:**

| Đại lượng | Min | Trung vị | Max |
|---|---|---|---|
| λ_gcv | 0.1 | 0.32 | 1 |
| λ_loco_m | 0.1 | 3.2 | 1e4 |
| R² LOCO trung bình lớp tại λ_gcv | **−2.24** | 0.30 | 0.91 |
| R² LOCO trung bình lớp tại λ_loco_m | 0.02 | 0.43 | 0.92 |

- R² âm tại λ_gcv nghĩa là mô hình GCV dự đoán drift *tệ hơn cả không bù*.
- Hạng của rr_m không còn luôn bằng 64: có 4 task chọn r = 1 (dịch đều), các task khác chọn r ∈ {2, 8, 16, 32}.

**Lặp lại (ước lượng nhiễu):** hai lần chạy cùng cấu hình, `p2d-c001-s50` và `p2d-c001-s50b`.

| Bank | Last, lần 1 | Last, lần 2 | Trung bình | Δ so với none (lần 1 / lần 2) |
|---|---|---|---|---|
| none | 76.17 | 75.34 | 75.76 | – |
| lin_m | 73.11 | 71.28 | 72.20 | −3.06 / −4.06 |
| loco | 78.01 | 76.45 | 77.23 | +1.84 / +1.11 |
| loco_m | 77.86 | 76.72 | 77.29 | +1.69 / +1.38 |
| rr_m | 77.99 | 77.33 | 77.66 | +1.82 / +1.99 |

- Con số tuyệt đối lệch giữa hai lần khoảng 0.7–1.8 điểm.
- **Δ trong cùng một lần chạy ổn định hơn:** LOCO luôn cho +1.1 đến +2.0, GCV luôn cho −3 đến −4.
- Chênh lệch giữa loco, loco_m và rr_m (≤ 0.4 điểm trung bình) nằm trong mức nhiễu.

### P2d.4 Nhận xét
1. **(b) LOCO là thành phần quyết định; (a) chỉ dịch tâm thì không.** Ở cả 3 cấu hình, bảng 2×2 cho thấy:
   - GCV (lin, lin_m) **làm hại** so với none: −4.9 / −4.1 Last ở 50 task, −5.5 ở c = 0.1.
   - LOCO (loco, loco_m, rr_m) **không bao giờ tệ hơn none**, và tăng Last +1.1 đến +2.0 ở 50 task, +1.4 đến +1.5 ở 10 task.
   - Đổi đầy đủ sang dịch tâm khi giữ GCV gần như không cứu được (70.40 → 71.28). Đổi GCV sang LOCO với cách áp dụng đầy đủ thì cứu được (70.40 → 76.45).
   - Điều này khớp với luận điểm của RELATED_WORK.md: *tiêu chí chọn mô hình drift phải đo sai số ngoại suy sang lớp khác*.
2. **Đóng góp của dịch tâm và hạng thấp nhỏ, trong vùng nhiễu.** Ví dụ ở 50 task: loco 76.45, loco_m 76.72, rr_m 77.33. Cần ước lượng nhiễu từ bản chạy lặp trước khi kết luận.
3. **Vẫn còn xa mục tiêu ở 50 task.**
   - Tốt nhất 77.33, so với frozen 82.81 và trần Gaussian 83.93. LOCO mới lấp được khoảng 23% khoảng cách từ none đến trần Gaussian.
   - Nút thắt: drift của từng task chỉ dự đoán được một phần (R² LOCO trung vị khoảng 0.43), và phần còn dư cộng dồn qua 49 lần bù.
4. **Sắp có:** P2e so LOCO với các baseline SLDC, DMC-OT, SDC trên cùng backbone.

## Phần P2e. So với các baseline bù drift đã công bố (cùng pipeline)

Thiết kế ở PLAN mục 4.6. Code: `sldc_drift`, `ot_drift`, `sdc_drift` trong `spanclip/heads.py`. Kết quả: `kaggle/results/p2e-*/`.
Cấu hình backbone giống P2d (c = 0.01). Mọi bank dùng chung một backbone, nên **chênh lệch giữa các bank chỉ do bộ bù drift**.

### P2e.1 Split 10 task, c = 0.01

| Bank | Nguồn | Avg | Last | Avg FR | Last FR | Sai số tâm lớp cũ |
|---|---|---|---|---|---|---|
| none | – | 88.35 | 80.41 | 8.58 | 14.42 | 0.102 |
| **loco_m** (của ta) | – | **89.76** | **83.78** | **5.25** | **8.60** | **0.047** |
| sdc | SDC / SSIAT / EFC (σ cố định, dịch tâm) | 89.52 | 83.08 | 6.35 | 10.53 | 0.062 |
| sldc | α1-SLDC (γ cố định, AΣAᵀ) | 89.33 | 81.80 | 6.18 | 11.36 | 0.070 |
| ot | DMC-OT (OT toàn cục, TΣTᵀ) | 88.64 | 79.87 | 8.16 | 15.07 | 0.079 |

**Tham chiếu:** trần thống kê thật 85.64, trần Gaussian 84.79.

**Chẩn đoán:**
- SLDC co về I với w = 0.27; R² trong mẫu so với identity khoảng 0.85.
- Ledoit-Wolf của OT co khoảng 0.02.
- λ_loco_m ∈ [1, 10].

**Nhận xét:**
1. Xếp hạng trên cùng backbone: **loco_m (+3.37) > sdc (+2.67) > sldc (+1.39) > none > ot (−0.54)**. loco_m có sai số tâm lớp thấp nhất (0.047) và Last FR thấp nhất. Nó lấp được 77% khoảng cách từ none đến trần Gaussian, sdc lấp 61%.
2. DMC-OT làm hại: ánh xạ OT ép T đối xứng xác định dương, chỉ khớp hai phân phối tổng thể, không khớp từng mẫu.
3. **Nhiễu giữa các lần chạy là lớn.** Mức "none" với cùng cấu hình dao động 80.41 (P2e), 82.27 (P2c), 82.66 (P2d), tức khoảng 2.3 điểm, do backbone train lại mỗi lần. Vì vậy:
   - chỉ so sánh *các bank trong cùng một lần chạy*;
   - con số tuyệt đối cần lặp nhiều lần (P4).

### P2e.2 Split 50 task, c = 0.01

| Bank | Nguồn | Avg | Last | Avg FR | Last FR | Sai số tâm lớp cũ |
|---|---|---|---|---|---|---|
| none | – | 80.02 | 76.11 | 13.42 | 19.45 | 0.123 |
| **loco_m** (của ta) | – | **80.99** | **77.58** | **11.55** | **17.26** | **0.073** |
| sdc | SDC / SSIAT / EFC | 78.25 | 71.11 | 15.09 | 25.12 | 0.145 |
| sldc | α1-SLDC | 73.26 | 58.55 | 20.42 | 38.68 | 0.152 |
| ot | DMC-OT | 69.25 | 53.96 | 25.59 | 43.77 | 0.189 |

**Tham chiếu:** trần thống kê thật 85.52, trần Gaussian 84.32, frozen 82.81.

**Chẩn đoán:** SLDC co về I mạnh (w = 0.77, vì n_t = 1000 < d = 3840), R² trong mẫu so với identity có trung vị 0.40.

**Nhận xét:**
1. **Ở 50 task (2 lớp mỗi task), cả 3 baseline với siêu tham số cố định đều làm hại nặng:** sdc −5.0, sldc −17.6, ot −22.2 Last so với none. Sai số tâm lớp của cả 3 còn *lớn hơn* khi không bù.
2. **loco_m là phương pháp duy nhất có lợi:** +1.47 Last. Sai số tâm lớp giảm từ 0.123 xuống 0.073.
3. **Đây là bằng chứng chính cho luận điểm định vị:**
   - Khi mỗi task có ít lớp, mô hình drift ước lượng từ dữ liệu hiện tại ngoại suy sai sang lớp cũ, và sai số cộng dồn qua 49 lần bù.
   - Tiêu chí LOCO phát hiện được điều này và tự co mô hình lại (λ lớn, hoặc hạng 1 = dịch đều).
   - Các phương pháp siêu tham số cố định thì không có cơ chế đó.
4. Ngay cả SDC, phương pháp chỉ dịch tâm mà các phương pháp trên mô hình pretrain (SSIAT, MACIL, EKPC) dùng, cũng hại ở 50 task. Các bài đó chỉ báo cáo 10–20 task.
5. **Hạn chế:**
   - loco_m vẫn kém frozen 82.81 khoảng 5 điểm.
   - Bù drift tốt nhất mới lấp khoảng 18% khoảng cách từ none đến trần Gaussian.

## Phần P3. Định vị kết hợp

### ⚠️ Đính chính (30/11, 22:00): lỗi GCV làm giảm Avg ở mọi lần chạy 50 task từ P2c đến P4a

**Triệu chứng.** Ở task 2–5 của split 50 task, head cho độ chính xác chỉ ngang đoán ngẫu nhiên. Ví dụ ở P3.3 với s = 0.5 là 36.8 / 18.7 / 14.4 / 11.6 trên 4–10 lớp. GCV chọn λ = 0.001, tức đáy của lưới λ.

**Nguyên nhân.** Mẫu giả được cộng với trọng số 0.5, nên N tính theo trọng số nhỏ hơn số hàng thật. Khi λ → 0, df(λ) tiến tới hạng của G và vượt N, nên (N − df)² đi qua 0. Công thức GCV khi đó tự chọn λ nhỏ nhất, và head nội suy dữ liệu.

**Sửa.** Chỉ xét các λ có df(λ) < N, vì GCV chỉ được định nghĩa trong miền này. Hàm `gcv_solve` trong `heads.py` đã được cập nhật. Kiểm tra trên server: task 2–5 đạt 100 / 99.0 / 98.5 / 98.4.

**Phạm vi ảnh hưởng:**
- **Avg của mọi lần chạy 50 task từ P2c đến P4a bị thấp đi**, ước tính khoảng 6–7 điểm (4/50 bước gần mức đoán mò).
- **Last không bị ảnh hưởng.** Ở các task cuối N ≫ M, và backbone cùng bank không phụ thuộc vào head.
- Vì vậy mọi kết luận về Last vẫn giữ nguyên.
- Split 10 task có N lớn hơn ngay từ task 2, và các con số đã báo cáo không có dấu hiệu sụp.

**Đang chạy lại trên server với bản sửa:** fix-s1-s50 và fix-s05-s50, để có Avg đúng so với P4a.


### P3.1 SeqFT (LoRA không chiếu, C_EPS = None), 10 task — job `p3-seqft-s10`

Cùng pipeline với P2e, chỉ bỏ phép chiếu mềm. Đây là chế độ mà SSIAT / SLDC dùng.

| Bank | Avg | Last | Sai số tâm lớp cũ (tương đối) |
|---|---|---|---|
| none | 55.16 | 31.99 | 0.352 |
| **loco_m** | **67.75** | **45.41** | **0.234** |
| sdc (σ = 0.2) | 64.96 | 41.95 | 0.349 |
| sldc (γ = 1e-4) | 59.29 | 30.85 | 0.257 |
| ot | 61.01 | 33.97 | 0.664 |
| Trần: thống kê thật / Gaussian | – | 84.52 / 83.32 | – |

Drift tương đối trung bình của lớp cũ mỗi task: **0.419**. Con số này ở c = 0.01 (P2e 10 task) là 0.128, tức SeqFT gây drift lớn gấp khoảng 3.3 lần.

**Nhận xét:**
1. **SeqFT sụp đổ nặng:** Last của none là 32.0, trong khi trần thống kê thật là 84.5. Backbone vẫn tốt; thứ hỏng là thống kê lớp cũ.
2. **loco_m tốt nhất (+13.4 Last so với none),** hơn SDC 3.5 điểm và hơn SLDC 14.6 điểm.
   - SLDC giảm sai số tâm (0.257) nhưng Last lại thấp hơn none. Biến đổi đầy đủ μ → Aμ, Σ → AΣAᵀ làm méo Σ.
   - OT làm sai số tâm tăng gấp đôi (0.664).
3. Thứ hạng giữa các bank giống P2e, nhưng khoảng cách lớn hơn nhiều. Điều này khớp với luận điểm rằng chọn mô hình quan trọng hơn khi drift lớn.
4. **Hạn chế, nói thẳng:**
   - Mọi phương pháp bù drift đều còn cách trần gần 40 điểm.
   - Ở SeqFT, lợi ích của LOCO là thật, nhưng chưa đủ để dùng thực tế. Chiếu mềm (P2d, 84.15) vẫn vượt xa.
   - Cấu hình SeqFT của ta (LR, số bước) theo P2, chưa chỉnh riêng như SSIAT (LR nhỏ cho adapter). Vì vậy không được so trực tiếp với con số trong bài SSIAT/SLDC.

### P3.2 SeqFT 50 task — job `p3-seqft-s50` (lỗi ở task 42)

Job dừng ở task 42 vì `torch.linalg.eigh` không hội tụ trên ma trận Gram của head (cuSOLVER, ma trận điều kiện xấu). Từ nay `gcv_solve` dùng `safe_eigh` (đối xứng hoá, float64, jitter, chuyển CPU). Bảng dưới lấy từ log, là accuracy trên mọi lớp đã thấy:

| Sau task | none | loco_m | sldc | ot | sdc |
|---|---|---|---|---|---|
| 2 | 27.50 | 40.25 | 24.50 | 40.75 | 30.25 |
| 10 | 16.00 | 26.85 | 30.30 | 23.05 | 36.65 |
| 20 | 9.35 | 17.80 | 26.90 | 8.40 | 24.20 |
| 30 | 9.07 | 11.92 | 22.28 | 7.87 | 17.92 |
| 41 | 2.40 | 9.28 | 7.74 | 1.35 | 8.80 |

Drift tương đối trung bình mỗi task: 0.403.

**Nhận xét:**
- **SeqFT với 2 lớp mỗi task phá hỏng mọi phương pháp:** sau task 2 accuracy đã dưới 41%, sau task 41 dưới 10%.
- Không bộ bù nào cứu được. Thứ hạng thay đổi theo thời điểm: sldc tốt nhất giữa chừng, loco_m tốt nhất ở task 41, nhưng mọi mức đều vô nghĩa về mặt thực dụng.
- **Kết luận:** chế độ này nằm ngoài phạm vi mà bù drift (theo bất kỳ cách nào) có thể giải quyết. Không dùng làm bằng chứng cho hay chống LOCO; chỉ ghi nhận là điểm biên. Không chạy lại.

### P3.3 Co cập nhật s = 0.5, c = 0.01, 50 task — job `p3-s05-s50`

So với s = 1 (cùng c = 0.01, cùng pipeline):

| | s = 1 (P2e) | s = 1 (P2d, lần 1 / lần 2) | **s = 0.5** |
|---|---|---|---|
| Drift tương đối mỗi task | 0.162 | – | **0.114** |
| none: Avg / Last | 80.02 / 76.11 | – / 76.17, 75.34 | **81.84 / 80.04** |
| loco_m: Avg / Last | 80.99 / 77.58 | – / 77.86, 76.72 | **82.08 / 81.52** |
| Sai số tâm lớp cũ của loco_m | 0.073 | – | **0.041** |
| Trần thống kê thật / Gaussian | 85.52 / 84.32 | 85.72 / 84.71 | 84.45 / 83.22 |
| Khoảng cách loco_m → trần Gaussian | 6.74 | 6.85 / 7.99 | **1.70** |

Accuracy trên các lớp đã thấy (sau task 1 / 11 / 21 / 31 / 41):
- s = 1, loco_m: 100 / 93.91 / 86.88 / 84.56 / 81.28.
- s = 0.5, loco_m: 100 / 93.18 / 87.88 / 86.58 / 83.72.

**Nhận xét:**
1. **Đánh đổi đúng như dự đoán.**
   - Co cập nhật một nửa làm trần chỉ giảm khoảng 1.1 điểm (Gaussian: 84.32 → 83.22).
   - Nhưng khoảng cách theo dõi giảm từ 6.7 xuống 1.7 điểm.
   - Tổng hợp lại, Last của loco_m tăng 3.9 điểm (77.58 → 81.52). Mức tăng này vượt xa nhiễu giữa các lần chạy (khoảng 0.8–1.5).
2. **Khớp với lập luận bậc một:** drift dư sau bù giảm mạnh hơn tuyến tính theo s (sai số tâm 0.073 → 0.041), còn trần giảm chậm.
3. **LOCO vẫn có lợi** (+1.48 so với none), tương đương ở s = 1 (+1.47).
4. **Vẫn kém frozen** 1.3 điểm (81.52 so với 82.81). Avg (82.08) cũng thấp hơn Avg của frozen ở 50 task. Thích nghi liên tục ở 50 task **vẫn chưa có lời**.
5. **Hàm ý cho bước tiếp theo:**
   - s* có thể nhỏ hơn 0.5.
   - Ở s = 0, hệ thống trùng với P2a-gap (81.23 ở 50 task), vốn bị giới hạn bởi task 1 chỉ có 2 lớp.
   - Cần một cổng theo từng task, thay vì một s cố định cho mọi task.

## Phần P4a. Cổng co cập nhật theo task (ngân sách LOCO τ/√t)

**Cấu hình:**
- c = 0.01, τ = 0.04, banks none / loco_m.
- Ở mỗi task t ≥ 2: s = min(1, (τ/√t) / risk(1)), với risk = drift_rel · √(1 − R²_loco_m).
- Chạy trên server (RTX 5000 Ada), đã có bản sửa GCV.
- Job: `server/runs/p4a-gate-s{10,50}`; kết quả trong `server/results/`.

### P4a.1 Split 10 task

| 10 task, c = 0.01 | none: Avg / Last | loco_m: Avg / Last | Trần thật / Gaussian | Drift lớp cũ |
|---|---|---|---|---|
| s = 1 (P2d, Kaggle) | 89.02 / 82.66 | **90.03** / 84.15 | 86.30 / 85.09 | 0.095 |
| s = 1 (P2e, Kaggle) | 88.35 / 80.41 | 89.76 / 83.78 | 85.64 / 84.79 | 0.128 |
| **P4a** | 89.00 / **83.53** | 89.82 / **84.49** | 85.65 / 84.62 | **0.068** |

Giá trị s mà cổng chọn ở task 2–10: 1, 1, 0.64, 0.49, 0.51, 0.80, 0.43, 0.42, 0.50.

### P4a.2 Split 50 task

| 50 task, c = 0.01 | none: Avg / Last | loco_m: Avg / Last | Trần thật / Gaussian | loco_m: khoảng cách tới trần Gaussian | Drift lớp cũ |
|---|---|---|---|---|---|
| s = 1 (P2e)* | –* / 76.11 | –* / 77.58 | 85.52 / 84.32 | 6.74 | 0.162 |
| s = 0.5 (P3.3)* | –* / 80.04 | –* / **81.52** | 84.45 / 83.22 | 1.70 | 0.114 |
| **P4a** | 87.01 / 78.36 | 87.98 / 80.78 | 83.24 / 81.98 | **1.20** | 0.095 |
| Frozen (P1) | – | – / **82.81** | – | – | 0 |

\* Avg của hai dòng đầu bị lỗi GCV nên không ghi. Bản chạy lại có sửa lỗi (fix-s1-s50, fix-s05-s50) đang chạy.

Cổng chọn s trung bình 0.32: khoảng 0.4–0.5 ở task 4–13, sau đó giảm dần còn 0.1–0.3 (không task nào bị chọn s = 0).

### P4a.3 Nhận xét
1. **10 task: cổng không làm hại.**
   - Last của loco_m đạt 84.49, so với 84.15 / 83.78 khi s = 1. Chỉ còn cách trần Gaussian 0.13 điểm.
   - Bản không bù (none) cũng tăng mạnh: 83.53, so với 82.66 / 80.41.
   - Các khác biệt này nằm trong nhiễu giữa các lần chạy (khoảng 2.3 điểm).
2. **50 task: cổng thất bại.** Last 80.78, thấp hơn s = 0.5 cố định (81.52) và thấp hơn frozen (82.81).
   - **Nguyên nhân:** ngân sách τ/√t co quá mạnh ở các task cuối. Khoảng cách tới trần chỉ giảm 0.5 điểm (1.70 → 1.20), trong khi chính trần giảm 1.24 điểm (83.22 → 81.98), vì backbone thích nghi ít hơn.
3. **Trong họ phương pháp "co cập nhật + bù drift", Last ở 50 task có dạng chữ U ngược theo mức cập nhật:**

| Mức cập nhật | Last |
|---|---|
| s = 1 | 77.6 |
| s = 0.5 | 81.5 |
| cổng, s trung bình 0.32 | 80.8 |
| chỉ thích nghi ở task 1 (P2a-gap) | 81.2 |

   Đỉnh vào khoảng 81.5 và **không vượt được frozen**. Lý do: ở 50 task, trần chỉ cao hơn frozen 2.7 điểm *khi s = 1*, và trần giảm nhanh khi co cập nhật. Không có mức s nào vừa giữ trần cao vừa theo dõi tốt.
4. **Kết luận trung thực:** P4a không đạt mục tiêu 50 task. Muốn thích nghi liên tục có lời ở 50 task, cần một cơ chế không đánh đổi trần lấy khả năng theo dõi. Ví dụ, head dùng cả đặc trưng frozen (không drift) lẫn đặc trưng đã thích nghi (P4b).

## Phần H. Hướng nghiên cứu sau P4a (PLAN 4.9)

### H.1 H1 offline: khớp moment và Rao–Blackwell có giảm thuế Gaussian không? — job `e21b-h1`

**Cấu hình:**
- Đặc trưng frozen L8–12n, RP M = 10k, ridge + GCV (đã sửa lỗi GCV), 100 lớp.
- Bank lowrank64 với trọng số 500/n, đúng như đường đi của P2c.
- Mỗi biến thể chạy 2 seed.

| Biến thể | n mẫu / lớp | Last (seed 0, seed 1) | TB | Thuế τ_G so với exact |
|---|---|---|---|---|
| exact (đặc trưng thật) | – | 82.67 | – | – |
| iid (hiện tại) | 1000 | 81.48, 81.21 | 81.34 | 1.33 |
| mm (khớp moment) | 1000 | 81.36, 81.51 | 81.43 | 1.24 |
| iid + rb (Rao–Blackwell cho C) | 1000 | 81.60, 81.29 | 81.44 | 1.23 |
| mm + rb | 1000 | 81.33, 81.50 | 81.41 | 1.26 |
| iid | 4000 | 81.40, 81.47 | 81.43 | 1.24 |
| mm + rb | 4000 | 81.27, 81.22 | 81.24 | 1.43 |

**Kết luận: H1 bị bác bỏ.**
- Mọi biến thể đều cho τ_G ≈ 1.2–1.4, chênh nhau trong phạm vi nhiễu seed (±0.15).
- Vậy thuế Gaussian với bank hạng 64 **không phải nhiễu Monte-Carlo**, mà là **độ chệch của mô hình hiệp phương sai** (hạng 64 + phần dư đẳng hướng).
- Lập luận trong PLAN 4.9 suy từ E2.1 là sai. Ở E2.1, mức cải thiện từ 500 lên 2000 mẫu xảy ra với Σ_c **đầy đủ**, không phải hạng 64.

**Hệ quả.** Muốn giảm τ_G phải tăng hạng của Σ_c, hoặc lưu Σ_c đầy đủ (100 × 3840² số fp16 ≈ 2.9 GB).
- Job `e21c-rank`: tăng hạng của Σ_c (n = 2000, trọng số 500/n, cùng một job nên mốc exact là 82.67):

| Hạng r | 64 | 128 | 256 | 512 | đầy đủ (3840) |
|---|---|---|---|---|---|
| Last | 81.24 | 81.55 | 81.50 | **81.78** | lỗi* |
| τ_G | 1.43 | 1.12 | 1.17 | **0.89** | – |

- Tăng hạng giảm τ_G **chậm**: hạng 512 chỉ bớt khoảng 0.5 điểm, mà bộ nhớ tăng gấp 8 lần.
- Lợi ích tối đa của hướng "giảm τ_G bằng hạng" vào khoảng 0.5–1 điểm.
- \*Với hạng đầy đủ, phần dư đẳng hướng chia cho (d − r) = 0 nên ra NaN (bug, đã sửa trong `gauss_bank`). Sẽ chạy lại khi GPU rảnh.

*Ghi chú:* exact ở đây đạt 82.67, so với 82.81 ở P1/E2.1. Lưới λ và bản sửa GCV làm λ được chọn khác đi, nên cần so τ_G trong cùng một job.

### H.2 Chạy lại s = 1 và s = 0.5 với bản sửa GCV (50 task) — job `fix-s1-s50` và `fix-s05-s50`

| | Avg | Last | Sai số tâm lớp cũ | Trần thật / Gaussian | Drift lớp cũ |
|---|---|---|---|---|---|
| none | 88.36 | 81.09 | 0.064 | 84.27 / 83.27 | 0.093 |
| loco_m | **88.69** | **81.85** | 0.041 | | |
| *Bản Kaggle cũ (có lỗi GCV)* | *–* | *80.04 / 81.52* | | 84.45 / 83.22 | 0.114 |
| **s = 1**, none | 86.43 | 75.69 | 0.121 | 85.25 / 84.01 | 0.162 |
| **s = 1**, loco_m | 87.36 | 78.11 | 0.074 | | |
| *Bản Kaggle cũ s = 1 (P2e)* | *–* | *76.11 / 77.58* | | 85.52 / 84.32 | 0.162 |

- **Last khớp với bản cũ** (81.85 so với 81.52; khác biệt nằm trong nhiễu giữa các lần chạy). Điều này xác nhận lỗi GCV chỉ ảnh hưởng Avg.
- **Avg đúng của s = 0.5 là 88.69**, ngang Avg của frozen ở 50 task (P0: 88.72). Last vẫn kém frozen 1.0 điểm.

### H.3 H2 (co cả task 1) + H1 + H5, 50 task — job `h125-s05-s50` ⭐

**Cấu hình:** c = 0.01; STEP_T1 = 0.5 (H2); STEP_S = 0.5; bank khớp moment + Rao–Blackwell (H1); bank none / loco_m / loco_mu (H5).

| 50 task (thứ tự repo) | Avg | Last | T (trần thật) | Trần Gaussian | τ_G | ε_trk (loco_m) | Drift lớp cũ |
|---|---|---|---|---|---|---|---|
| Frozen (P1) | 88.72 (P0) | 82.81 | – | – | – | – | 0 |
| fix-s05-s50 (s = 0.5, không co task 1) | 88.69 | 81.85 | 84.27 | 83.27 | 1.00 | 1.42 | 0.093 |
| **h125**, none | 89.58 | 83.76 | **85.54** | 84.38 | 1.16 | 0.62 | **0.065** |
| **h125**, loco_m | **89.61** | **83.85** | | | | **0.53** | |
| h125, loco_mu | 89.66 | 83.79 | | | | 0.59 | |

**Nhận xét:**
1. **Lần đầu thích nghi liên tục vượt frozen ở 50 task:** Last +1.04, Avg khoảng +0.9.
   - ⚠️ Mới là **1 lần chạy, 1 thứ tự lớp**, trong khi nhiễu giữa các lần chạy ở 50 task là 0.8–1.5 điểm. Chưa được coi là kết luận.
   - Đang chạy lại với thứ tự seed 1993, và chạy thêm ở 20 / 10 task.
2. **Phân rã cho thấy H2 tác động đúng hai số hạng, so với fix-s05:**
   - T tăng 1.27 (84.27 → 85.54): co cập nhật task 1 tránh được việc đặc trưng quá khớp với 2 lớp đầu, nên đúng là T₀ tăng.
   - ε_trk giảm 0.89 (1.42 → 0.53), vì drift nhỏ hơn (0.093 → 0.065).
   - τ_G gần như không đổi (1.00 → 1.16).
3. **Bù drift gần như không còn tác dụng** (none 83.76 so với loco_m 83.85), vì drift đã nhỏ. Ở cấu hình này, phần lợi đến từ H2, không phải từ C8.
4. **H5 (loco_mu) không có tác dụng.** Bác bỏ H5.
5. **H1 chưa được tách riêng** trong vòng lặp CL. Nhưng offline (H.1) H1 không giúp gì, và job tách riêng (h15-s05-s50) đang xếp hàng.

### H.4 s = 1 ở 20 task — job `fix-s1-s20`

| 20 task | Avg | Last | T | Trần Gaussian | Drift lớp cũ |
|---|---|---|---|---|---|
| none | 76.40 | 66.51 | 83.17 | 81.88 | 0.195 |
| loco_m | 82.62 | 71.37 | | | |
| *Frozen / P2a-gap* | – | *82.81 / 82.57* | | | |

- **s = 1 sụp ở 20 task:** drift 0.195, ε_trk ≈ 10.5.
- Task 1 có 5 lớp và quy tắc gap không dừng (117/117 bước), nên task 1 được train đầy đủ.
- LOCO bù được 4.9 điểm nhưng vẫn kém xa frozen.
- Cần co cập nhật; đang chạy fix-s05-s20 và h125-s05-s20.

### H.5 Kết quả đêm 30/11 → 01/12: H2 được xác nhận, H3 trượt cổng G1

**(a) Cấu hình "h125" (s₁ = s = 0.5, bank khớp moment + Rao–Blackwell, LOCO) qua các split:**

| Split | Thứ tự lớp | none: Avg / Last | **loco_m: Avg / Last** | T | Trần Gaussian | τ_G | ε_trk (loco_m) | Drift | Frozen (Last) |
|---|---|---|---|---|---|---|---|---|---|
| 10 task | repo | 90.05 / 84.76 | **90.30 / 85.79** | 86.52 | 85.82 | 0.70 | 0.03 | 0.070 | 82.81 |
| 20 task | repo | 89.41 / 83.59 | **89.73 / 84.36** | 85.51 | 84.68 | 0.83 | 0.32 | 0.087 | 82.81 |
| 50 task | repo | 89.58 / 83.76 | **89.61 / 83.85** | 85.54 | 84.38 | 1.16 | 0.53 | 0.065 | 82.81 |
| 50 task | seed 1993 | 89.40 / 82.65 | **89.78 / 83.46** | 85.12 | 84.27 | 0.85 | 0.81 | 0.081 | 82.81 |

- **Vượt frozen ở cả ba split:** +2.98 (10 task), +1.55 (20 task), +1.04 / +0.65 (50 task, hai thứ tự lớp; trung bình +0.85).
- **Vượt tốt nhất cũ ở 10 task:** 85.79 so với P2a-gap 85.01.
- **So với MG-CLIP / DMNSP ta chạy lại** (80.16 / 77.86 / 76.12 và 79.43 / 77.23 / 75.01): hơn 5.6–7.5 điểm Last.
- **Mục tiêu PLAN 1.3:**
  - Theo tiêu chí mới (PLAN 1.3, v0.24): 10 và 20 task có Δ dương lớn nhưng mới 1 thứ tự lớp. 50 task có Δ̄ = +0.85 (2 thứ tự lớp), dưới ngưỡng khoảng 1.0–1.4.
- **LOCO so với none:** +1.03 (10 task), +0.77 (20 task), +0.09 / +0.81 (50 task). LOCO vẫn có ích nhưng nhỏ, vì H2 đã làm drift nhỏ đi.
- Thứ tự lớp thứ ba (seed 0) đang chạy.

**(b) Tách riêng tác dụng ở 50 task (thứ tự repo):**

| Job | Khác biệt | loco_m Last | T | ε_trk |
|---|---|---|---|---|
| fix-s05-s50 | s = 0.5; task 1 không co; bank iid | 81.85 | 84.27 | 1.42 |
| h15-s05-s50 | + H1 (khớp moment + Rao–Blackwell) | 81.27 | 84.26 | 1.90 |
| h125-s05-s50 | + H2 (co task 1, s₁ = 0.5) | **83.85** | **85.54** | **0.53** |

- **H1 không có tác dụng:** −0.58, nằm trong nhiễu.
- **H2 là nguồn lợi chính:** +2.6 Last, gồm T tăng 1.3 và ε_trk giảm 1.4.

**(c) 20 task: các cấu hình còn lại**

| Job | none: Avg / Last | loco_m: Avg / Last | T | Trần Gaussian | Drift |
|---|---|---|---|---|---|
| fix-s1-s20 (s = 1) | 76.40 / 66.51 | 82.62 / 71.37 | 83.17 | 81.88 | 0.195 |
| fix-s05-s20 (s = 0.5) | 86.28 / 78.35 | 88.72 / 82.24 | 84.32 | 83.54 | 0.122 |
| p4a-gate-s20 (cổng τ/√t) | 89.92 / 83.74 | **90.27** / 84.09 | **85.59** | 84.29 | 0.043 |
| h125-s05-s20 | 89.41 / 83.59 | 89.73 / **84.36** | 85.51 | 84.68 | 0.087 |

- **Ở 20 task LOCO có ích rõ:** +4.9 điểm ở s = 1 và +3.9 điểm ở s = 0.5.
- P4a ở 20 task tốt (84.09), ngang h125.

**(d) H3 (phạt LOCO khi train, β = 1) — cổng G1: KHÔNG ĐẠT**

| 50 task | loco_m Last | T | ε_trk (loco_m) | b ước lượng |
|---|---|---|---|---|
| fix-s1-s50 (không có H3) | 78.11 | 85.25 | 5.90 | 5.9 |
| h3b1-s1-s50 (H3, s = 1) | 75.34 | **80.17** | **2.89** | 2.9 |
| h3b1-s05-s50 (H3, s = 0.5, không có H2) | 69.85 | **72.87** | 0.26 | – |

- H3 **giảm b đúng 2.04 lần**, đạt vế đầu của G1, đúng như cơ chế dự đoán.
- Nhưng **T giảm 5.1 điểm ở s = 1 và 11.4 điểm ở s = 0.5**, trượt vế "T giảm ≤ 0.5".
- Hàm phạt trong batch bóp méo cả phần drift *có ích*. Nói cách khác, phần drift "không dự đoán được" lại chứa phần lớn lợi ích của việc thích nghi, nên phạt nó làm mất cả a lẫn T₀.
- Theo nhánh dự phòng của G1: đang chạy β ∈ {0.1, 0.3} chồng lên cấu hình h125.

**(e) Lưu ý về tính mới của H2.** Co cập nhật θ_t = θ_{t−1} + s(θ_t^ft − θ_{t−1}) về bản chất là trung bình trọng số giữa mô hình trước và sau khi fine-tune, giống CoMA / CoFiMA (Marouf và cộng sự, 2024). **Đây không phải đóng góp mới.** Phần có thể là mới:
- (i) giải thích bằng phân rã T − τ_G − ε_trk và mô hình (a, b, τ_G);
- (ii) phát hiện rằng phải co *cả task 1* khi task 1 nhỏ;
- (iii) kết hợp với head giải tích và LOCO.

### H.6 Quét s và H3 với β nhỏ trên cấu hình h125 (50 task, thứ tự repo; đang cập nhật)

| Job | s₁ = s | H3 β | none: Avg / Last | loco_m: Avg / Last | T | τ_G | ε_trk (loco_m) | Drift |
|---|---|---|---|---|---|---|---|---|
| Frozen (mốc trong pipeline) | 0 | – | – | 82.81 | 82.67 | 0 | 0 | 0 |
| h125-s025-s50 | 0.25 | – | 89.08 / 83.07 | 89.31 / 83.48 | 84.77 | 1.27 | 0.02 | 0.051 |
| h125-s05-s50 | 0.5 | – | 89.58 / 83.76 | 89.61 / **83.85** | **85.54** | 1.16 | 0.53 | 0.065 |
| h3b01-h125-s50 | 0.5 | 0.1 | 88.93 / 82.81 | 89.24 / 83.18 | 84.21 | 1.04 | −0.01 | 0.047 |
| h125-s075-s50 | 0.75 | – | 88.34 / 79.85 | 88.94 / 81.58 | 85.61 | 1.22 | 2.81 | 0.131 |
| h3b03-h125-s50 | 0.5 | 0.3 | 87.98 / 81.22 | 88.18 / 81.55 | 83.06 | 1.38 | 0.13 | 0.050 |

**Nhận xét:**
- **Theo s (đủ 4 điểm):**
  - T tăng lõm rồi bão hoà: 82.67 → 84.77 → 85.54 → 85.61.
  - ε_trk tăng nhanh hơn bậc hai: 0.02 → 0.53 → 2.81. Tỉ số ε(0.75)/ε(0.5) = 5.3, trong khi bậc hai chỉ cho 2.25.
  - τ_G ≈ 1.2, cố định với mọi s > 0.
  - **Last đạt đỉnh ở s ≈ 0.5** (83.48 → 83.85 → 81.58).
  - Mô hình bậc hai ε = b·s² của mục 0.2 phải sửa: ε tăng gần như bậc ba, và T không tuyến tính mà bão hoà.
- **H3 với β = 0.1 vẫn thất bại.** H3 xoá hết ε_trk (0.53 → 0), nhưng T giảm 1.33 điểm. Tổng lại Last giảm 0.67.
- **H3 đóng lại (❌).** Trên h125, β = 0 / 0.1 / 0.3 cho T = 85.54 / 84.21 / 83.06 (giảm đơn điệu) và Last = 83.85 / 83.18 / 81.55. ε_trk về gần 0 nhưng phần T mất luôn lớn hơn.
- Ở mọi β đã thử (0.1, 0.3, 1), thứ H3 lấy đi khỏi T luôn lớn hơn thứ nó bớt được ở ε_trk. Đây là **bằng chứng nhất quán chống lại H3**, không chỉ là chuyện chọn sai siêu tham số.
- **Kết quả âm này vẫn có giá trị cho bài báo:** phần drift "không dự đoán được" lại mang phần lớn lợi ích của việc thích nghi.

### H.7 Thứ tự lớp thứ 3 ở 50 task — h125 không đạt tiêu chí thống kê

| 50 task, h125 | none: Avg / Last | loco_m: Avg / Last | Δ so với frozen (82.81) | T | ε_trk |
|---|---|---|---|---|---|
| repo | 89.58 / 83.76 | 89.61 / 83.85 | **+1.04** | 85.54 | 0.53 |
| seed 1993 | 89.40 / 82.65 | 89.78 / 83.46 | **+0.65** | 85.12 | 0.81 |
| seed 0 | 86.48 / 81.20 | 87.54 / 82.88 | **+0.07** | 84.59 | 0.74 |
| **Trung bình ± std** | 88.49 / 82.54 | **88.98 ± 1.0 / 83.40 ± 0.40** | **+0.59 ± 0.40** | 85.08 | 0.69 |

**Kết luận trung thực (theo tiêu chí ở PLAN 1.3):**
- Δ dương ở cả 3 thứ tự lớp, nhưng Δ̄ = +0.59, **dưới ngưỡng 2σ ≈ 1.0–1.4**. Ở seed 0, Δ chỉ +0.07, coi như bằng frozen.
- **Ở 50 task, h125 chưa vượt frozen một cách có ý nghĩa thống kê.**
- Ở seed 0, LOCO có ích rõ: +1.68 so với none. Nếu không có LOCO, bản none (81.20) đã thua frozen.
- Ở 10 / 20 task đang chạy thêm 2 thứ tự lớp (seed 1993, seed 0).

### H.8 h125 ở 10 và 20 task, đủ 3 thứ tự lớp — ĐẠT tiêu chí thống kê

| Split | Thứ tự lớp | none: Avg / Last | **loco_m: Avg / Last** | Δ so với frozen (82.81) | T | ε_trk | Drift |
|---|---|---|---|---|---|---|---|
| 10 task | repo | 90.05 / 84.76 | 90.30 / 85.79 | +2.98 | 86.52 | 0.03 | 0.070 |
| 10 task | seed 1993 | 90.72 / 85.09 | 91.05 / 85.81 | +3.00 | 86.46 | 0.09 | 0.071 |
| 10 task | seed 0 | 89.82 / 85.07 | 90.01 / 85.66 | +2.85 | 86.49 | 0.12 | 0.071 |
| **10 task, TB ± std** | | 90.20 / 84.97 | **90.45 ± 0.44 / 85.75 ± 0.07** | **+2.94 ± 0.07** | 86.49 | 0.08 | |
| 20 task | repo | 89.41 / 83.59 | 89.73 / 84.36 | +1.55 | 85.51 | 0.32 | 0.087 |
| 20 task | seed 1993 | 89.76 / 82.58 | 90.47 / 84.65 | +1.84 | 86.01 | 0.36 | 0.110 |
| 20 task | seed 0 | 89.18 / 84.25 | 89.49 / 84.95 | +2.14 | 86.04 | 0.32 | 0.071 |
| **20 task, TB ± std** | | 89.45 / 83.47 | **89.90 ± 0.42 / 84.65 ± 0.24** | **+1.84 ± 0.24** | 85.85 | 0.33 | |
| 50 task, TB ± std (H.7) | | 88.49 / 82.54 | 88.98 ± 1.0 / 83.40 ± 0.40 | +0.59 ± 0.40 | 85.08 | 0.69 | |

**Theo tiêu chí ở PLAN 1.3** (≥ 3 thứ tự lớp; Δ > 0 với mọi thứ tự; Δ̄ ≥ 2σ):
- **10 task: ĐẠT.** Δ̄ = +2.94, độ lệch chuẩn giữa các thứ tự chỉ 0.07.
- **20 task: ĐẠT.** Δ̄ = +1.84 ± 0.24, cả 3 thứ tự đều > +1.5.
- **50 task: KHÔNG ĐẠT** (+0.59 ± 0.40).
- Lợi ích giảm khi số task tăng: +2.94 (10 task) → +1.84 (20 task) → +0.59 (50 task). Điều này khớp mô hình: ε_trk tăng theo số lần cập nhật (0.08 → 0.33 → 0.69), trong khi T giảm nhẹ (86.49 → 85.85 → 85.08).
- **LOCO so với none** (trung bình 3 thứ tự lớp): +0.78 (10 task), +1.18 (20 task), +0.86 (50 task). LOCO luôn có ích, và không thứ tự nào bị hại.
- **So với baseline** (Last, ta chạy lại MG-CLIP / DMNSP): 10 task 85.75 so với 80.16 / 79.43; 20 task 84.65 so với 77.86 / 77.23; 50 task 83.40 so với 76.12 / 75.01.

## Phần PB. Giao thức B (C3Box: LAION-400M, seed 1993), lượt 1: ImageNet-R, CUB, Aircraft, Cars

Thiết lập:
- Backbone: open_clip ViT-B/16, trọng số `laion400m_e32`. Thứ tự lớp: seed 1993.
- Split:
  - ImageNet-R và CUB: B0 Inc20 (10 task) và B100 Inc20 (6 task).
  - Aircraft và Cars: B0 Inc10 (10 task) và B50 Inc10 (6 task).
- h125 giữ **đúng cấu hình CIFAR**, không chỉnh lại siêu tham số.

### PB.1 ⚠️ Lỗi GCV thứ hai: chọn λ sai khi số mẫu ít (N < M)

**Hiện tượng:**
- Các bộ fine-grained chỉ có khoảng 30–40 ảnh mỗi lớp. Ở các task đầu, N (vài nghìn) nhỏ hơn M = 10 000.
- Khi đó df → N lúc λ → 0, và GCV = N·RSS/(N − df)² có dạng 0/0. Công thức hay chọn λ ở **mút dưới của lưới (0.001)**, tức một head gần như nội suy dữ liệu train.
- Hệ quả trên FROZEN CUB: accuracy tụt còn 56.11% ở task 8, rồi hồi lại 81.72% khi N đủ lớn.
- Trong h125 (head có hàng giả có trọng số), lỗi xuất hiện theo **cả hai chiều**:
  - λ = 0.001 ở nhiều bước, kể cả **bước cuối của Cars**, nên Last của Cars cũng bị ảnh hưởng;
  - λ = 5.6e5 ở task 2 của Cars, làm head sập: 99.53 → 50.97 → 91.56.

**Cách sửa:**
- Chỉ xét các λ có df < `GCV_DF_FRAC` · N. Mặc định `GCV_DF_FRAC` = 1.0, giữ nguyên hành vi cũ nên mọi số CIFAR tái lập được. Giao thức B dùng 0.9.
- Đây là ràng buộc heuristic: loại vùng gần nội suy, nơi ước lượng GCV không ổn định. Chưa phải hệ quả của lý thuyết; cần ghi rõ trong bài.

**Kiểm chứng trên FROZEN (B0; Avg / Last; oracle = λ tốt nhất chọn trên test, chỉ để tham chiếu):**

| Dataset | Cũ (df < N) | **df < 0.9N** | df < 0.5N | Oracle |
|---|---|---|---|---|
| ImageNet-R | 80.44 / 75.42 | **82.89 / 75.42** | 82.89 / 75.42 | 83.35 / 76.03 |
| CUB-200 | 80.55 / 79.94 | **86.44 / 79.94** | 86.39 / 79.94 | 86.73 / 80.15 |
| Aircraft | 73.19 / 64.96 | **73.19 / 64.96** | 73.09 / 64.96 | 73.59 / 65.65 |
| Cars | 93.83 / 90.01 | **93.83 / 90.01** | 93.80 / 90.01 | 93.91 / 90.01 |

**Nhận xét:**
- Sửa xong, Avg chỉ còn cách oracle 0.1–0.5 điểm. Kết quả không nhạy với ngưỡng (0.9 và 0.5 gần như bằng nhau).
- Last của FROZEN không đổi, vì ở bước cuối N đã đủ lớn.
- **Số CIFAR (giao thức A) không bị ảnh hưởng:** CIFAR có 500 ảnh mỗi lớp nên df/N luôn nhỏ.

### PB.2 FROZEN so với số công bố (ImageNet-R, B0 Inc20, LAION; Avg / Last)

| Phương pháp | Avg / Last | Nguồn |
|---|---|---|
| SimpleCIL (prototype trên đặc trưng frozen) | 81.06 / 74.48 | bảng của PACE |
| **Ta, FROZEN (df < 0.9N)** | **82.89 / 75.42** | ta |
| ZS-CLIP | 83.37 / 77.17 | bảng của PACE |
| MG-CLIP (PACE chạy lại) | 83.18 / 77.20 | bảng của PACE |
| PACE / PACE++ | 85.03 / 79.38; 85.63 / 79.08 | bảng của PACE |

- Head frozen của ta hơn SimpleCIL, đúng như kỳ vọng, nên pipeline LAION đúng.
- **Nhưng Last thua zero-shot 1.75 điểm** trên ImageNet-R: miền tranh vẽ / hoạt hình ở đây hợp với đặc trưng văn bản. Đây là khác biệt lớn so với CIFAR, nơi frozen vượt zero-shot rất xa.

### PB.3 h125 lượt 1 (có lỗi GCV; chỉ để chẩn đoán, KHÔNG dùng làm kết quả)

Last; T = head với thống kê thật của backbone cuối; G = head với bank Gaussian làm mới:

| Dataset | Split | FROZEN | none | **loco_m** | T | G | ε_trk = G − loco_m |
|---|---|---|---|---|---|---|---|
| ImageNet-R | B0 | 75.42 | 75.25 | 75.27 | 76.62 | 78.12 | 2.85 |
| ImageNet-R | B-half | 75.42 | 74.23 | 74.23 | 75.52 | 76.60 | 2.37 |
| CUB-200 | B0 | 79.94 | 73.49 | 73.49 | 79.77 | 78.84 | 5.35 |
| CUB-200 | B-half | 79.94 | 73.54 | 73.45 | 79.77 | 79.09 | 5.64 |
| Aircraft | B0 | 64.96 | 61.36 | 61.21 | 65.47 | 65.44 | 4.23 |
| Aircraft | B-half | 64.96 | 65.86 | 65.95 | 70.03 | 68.95 | 3.00 |
| Cars | B0 | 90.01 | 86.97 | 86.99 | 89.98 | 89.20 | 2.21 |
| Cars | B-half | 90.01 | 87.26 | 87.24 | 90.13 | 89.08 | 1.84 |

**Nhận xét:**
- h125 lượt 1 thua FROZEN ở 7/8 cấu hình. Tuy nhiên head của chính h125 dính lỗi GCV ở PB.1, nên bảng này **chưa phải kết luận**.
- Đang chạy lại 8 job `pb-*-h125-*-df90`.
- Hai dấu hiệu có lẽ **không** do lỗi GCV, cần theo dõi ở lượt chạy lại:
  1. **T gần bằng FROZEN** (CUB 79.77 so với 79.94; Cars 89.98 so với 90.01). Ngoại lệ: Aircraft B-half (+5.1) và ImageNet-R (+1.2). Trên LAION với dữ liệu fine-grained ít mẫu, LoRA học thêm được rất ít; trên CIFAR với OpenAI, T vượt FROZEN 3.7 điểm.
  2. **ε_trk lớn (1.8–5.6) dù drift trung bình rất nhỏ** (0.004–0.02, nhỏ hơn CIFAR). Một phần có thể do head chọn λ sai, vì G và T cũng dùng GCV.
- **LOCO so với none:** gần như bằng nhau (±0.15). Drift trung bình quá nhỏ nên bù dịch tâm không có gì để sửa.

### PB.4 h125 chạy lại với df < 0.9N (ImageNet-R, CUB). Giao thức B TẠM DỪNG từ 01/12, 17:30

Last:

| Dataset | Split | FROZEN | none | **loco_m** | T | G | ε_trk = G − loco_m |
|---|---|---|---|---|---|---|---|
| ImageNet-R | B0 | **75.42** | 74.55 | 74.58 | 76.00 | 77.18 | 2.60 |
| ImageNet-R | B-half | **75.42** | 74.22 | 74.23 | 75.50 | 76.63 | 2.40 |
| CUB-200 | B0 | **79.94** | 73.71 | 73.83 | 79.94 | 79.13 | 5.30 |
| CUB-200 | B-half | **79.94** | 73.79 | 73.62 | 79.77 | 79.13 | 5.51 |

**Kết luận (trên LAION):**
- **Sửa GCV không cứu được h125.**
  - Trần T chỉ bằng FROZEN (CUB) hoặc hơn rất ít (ImageNet-R +0.1 đến +0.6).
  - Trong khi đó ε_trk lấy đi 2.4–5.5 điểm.
  - Vậy thích nghi **không có lời** trên các bộ này.
- **ε_trk lớn dù drift trung bình rất nhỏ.** Phần drift làm hỏng head không nằm ở dịch tâm; có thể nằm ở hiệp phương sai hoặc ở cấu trúc lớp. Dịch tâm bằng LOCO vì thế không sửa được (loco_m ≈ none). Đây là đầu vào cho H6 và lý thuyết.
- **Trong head P2c vẫn còn λ = 0.001 ở các task giữa**, kể cả khi đặt df < 0.9N: hàng giả có trọng số làm N (tổng trọng số) không phản ánh đúng số hàng thật. Bước cuối chọn λ = 178, nên Last không bị ảnh hưởng. Cần xử lý riêng nếu quay lại B.
- Aircraft / Cars chạy lại: **đã huỷ** (B tạm dừng).

## Phần PA. Giao thức A (OpenAI ViT-B/16) trên dataset mới (PLAN 4.12)

### PA.0 Chạy thử bản port baseline (A0, dừng sau 2 task)

| Job | Kết quả | Acc sau task 1 / sau task 2 |
|---|---|---|
| MG-CLIP, ImageNet-R 20-20 (config gốc, epochs = 1 khi chạy thử) | ✅ PASS | 94.70 / 90.92 |
| DMNSP, ImageNet-R 20-20 (**bản port**) | ✅ PASS | 96.29 / 93.71 |
| DMNSP, TinyImageNet 100-10 (config gốc) | ✅ PASS | 88.02 / 86.84 |
| MG-CLIP, TinyImageNet 100-10 (**bản port**) | ✅ PASS (chạy lại một mình, sau lần đầu OOM) | 86.84 / 83.75 |

- Lỗi OOM do chạy chung GPU: MG-CLIP cần khoảng 18 GB, job h125 khoảng 10 GB, dự án khác 2.4 GB. Code không có lỗi.
- FROZEN TinyImageNet cũng bị OOM vì cùng lý do; đã xếp chạy lại một mình.
- **Quy tắc mới:** job MG-CLIP không chạy song song với job h125.

### PA.1 ImageNet-R, OpenAI (FROZEN đã sửa GCV, df < 0.9N; h125 giữ cấu hình CIFAR)

Last; T = thống kê thật; G = bank Gaussian làm mới:

| Split | Thứ tự lớp | FROZEN | none | **loco_m** | Δ (loco_m − FROZEN) | T | G | ε_trk = G − loco_m |
|---|---|---|---|---|---|---|---|---|
| B0 Inc20 (10 task) | mgclip_imagenetr | 77.90 | 79.02 | 78.82 | +0.92 | 80.30 | 81.77 | 2.95 |
| B0 Inc20 | seed 1993 | 77.90 | 79.17 | 79.23 | +1.33 | 80.20 | 81.77 | 2.54 |
| B0 Inc20 | seed 0 | 77.90 | 78.72 | 78.83 | +0.93 | 80.10 | 81.92 | 3.09 |
| **B0 Inc20, TB ± std** | | 77.90 | 78.97 | **78.96 ± 0.23** | **+1.06 ± 0.23** | 80.20 | 81.82 | 2.86 |
| B0 Inc10 (20 task) | mgclip_imagenetr | 77.90 | 79.82 | 79.83 | +1.93 | 79.77 | 81.25 | 1.42 |
| B0 Inc10 | seed 1993 | 77.90 | 79.77 | 79.82 | +1.92 | 79.55 | 81.30 | 1.48 |
| B0 Inc10 | seed 0 | 77.90 | 79.33 | 79.48 | +1.58 | 79.22 | 81.02 | 1.54 |
| **B0 Inc10, TB ± std** | | 77.90 | 79.64 | **79.71 ± 0.20** | **+1.81 ± 0.20** | 79.51 | 81.19 | 1.48 |

Avg: FROZEN 84.10 (Inc20) / 84.53 (Inc10), thứ tự mgclip; h125 loco_m 83.28 / 84.16 / 83.41 (Inc20); 84.24 / 85.43 / 84.50 (Inc10).

**TinyImageNet FROZEN (OpenAI, B100 Inc10, thứ tự dmnsp_tinyimagenet):** Avg / Last = **80.38 / 77.21** (oracle 80.92 / 77.63).

**Nhận xét:**
- **20 task: ĐẠT rõ ràng.** Δ̄ = +1.81 ± 0.20 (+1.93 / +1.92 / +1.58), vượt cả ngưỡng bảo thủ 1.0–1.4. **Ngược với CIFAR**, ở đây 20 task còn tốt hơn 10 task: ε_trk ở 20 task thấp hơn (1.5 so với 2.9), có lẽ vì mỗi lần cập nhật nhỏ hơn (10 lớp mỗi task).
- Ở 20 task, Last cuối (79.71) còn **cao hơn T** (79.51). Head có mẫu Gaussian tốt hơn head dùng thống kê thật, cùng hiện tượng G > T ở dưới.
- **Với OpenAI, h125 vượt FROZEN trên ImageNet-R ở cả 3 thứ tự lớp** (10 task). Δ̄ = +1.06 ± 0.23. Theo tiêu chí 1.3 với σ lấy từ độ lệch giữa các thứ tự (2σ ≈ 0.46): **ĐẠT**. Nếu dùng ngưỡng bảo thủ khoảng 1.0–1.4 như ở CIFAR thì chỉ vừa chạm.
- **Avg không tăng**, thậm chí thấp hơn FROZEN 0–0.8: lợi ích chỉ xuất hiện ở các task cuối.
- **Trái ngược với LAION** (Phần PB): ở đó T ≈ FROZEN. Với OpenAI, T − FROZEN ≈ +2.3, nên thích nghi có lời. Điều này khớp quy tắc ghi trước khi chạy ở PLAN 4.12: thích nghi chỉ thắng khi T − FROZEN > 1.
- **G > T một cách nhất quán** (+1.5 đến +1.8), giống trên LAION: head học từ mẫu Gaussian tốt hơn head học từ thống kê thật. Nghĩa là bank Gaussian đang đóng vai một regularizer có lợi. Đây là hiện tượng cần giải thích, và có thể khai thác.
- **ε_trk khoảng 2.9 vẫn là phần mất lớn nhất.** LOCO ≈ none ở đây vì drift trung bình nhỏ (0.014–0.025).

### PA.2 So với số công bố của MG-CLIP và DMNSP (đọc paper ngày 02/12)

**Họ báo cáo gì:**
- **MG-CLIP (ICCV'25), Bảng 1:**
  - OpenAI ViT-B/16, không replay, **trung bình 3 thứ tự lớp**.
  - Mọi dataset chia **10 task**; riêng VTAB chia 5 task. Không có 20 / 50 task, không có TinyImageNet.
  - CIFAR-100 87.00 / 80.57; **ImageNet-R 87.58 / 82.67**; ImageNet-100 87.31 / 78.38; ImageNet-1K 81.88 / 73.68; VTAB 94.67 / 91.53.
- **DMNSP (ICCV'25):**
  - Bảng 2, CIFAR-100: 10 / 20 / 50 task.
  - Bảng 1, TinyImageNet B100: "5 / 10 / 20 subset", tương ứng Inc20 / Inc10 / Inc5.
  - Bảng 6, **ImageNet-R: 10 / 20 task, mean ± std** (thiết lập task theo CPrompt).

**So sánh (Avg / Last). Số của ta: FROZEN và h125 loco_m; với h125 là trung bình 3 thứ tự lớp:**

| Dataset, split | MG-CLIP (paper) | DMNSP (paper) | Ta: FROZEN | **Ta: h125** | Ta − baseline tốt nhất (Last) |
|---|---|---|---|---|---|
| CIFAR-100, 10 task | 87.00 / 80.57 | 87.59 / 79.94 | – / 82.81 | **90.45 / 85.75** | **+5.18** ✅ |
| CIFAR-100, 20 task | – | 85.29 / 76.96 | – / 82.81 | **89.90 / 84.65** | **+7.69** ✅ |
| CIFAR-100, 50 task | – | 83.66 / 74.58 | – / 82.81 | **88.98 / 83.40** | **+8.82** ✅ |
| **ImageNet-R, 10 task** | **87.58 / 82.67** | 87.49 ± 0.07 / 81.94 ± 0.15 | 84.10 / 77.90 | 83.62 / 78.96 | **−3.71** ❌ |
| **ImageNet-R, 20 task** | – | 86.81 ± 0.16 / **82.72 ± 0.09** | 84.53 / 77.90 | 84.72 / 79.71 | **−3.01** ❌ |
| TinyImageNet, B100 Inc20 (5 task) | – | 83.28 / 79.14 | ⏳ | ⏳ | – |
| TinyImageNet, B100 Inc10 (10 task) | – | 82.70 / **77.94** | 80.38 / 77.21 | ⏳ | FROZEN −0.73 |
| TinyImageNet, B100 Inc5 (20 task) | – | 81.96 / 77.10 | ⏳ | ⏳ | – |
| ImageNet-100 / ImageNet-1K / VTAB | 87.31 / 78.38; 81.88 / 73.68; 94.67 / 91.53 | – | – | – | chưa có dữ liệu |

**Đánh giá thẳng thắn:**
1. **CIFAR-100: thắng rõ** ở mọi split (+5 đến +9 Last).
2. **ImageNet-R: THUA cả hai baseline khoảng 3–3.7 điểm Last**, dù h125 vượt FROZEN của ta. Đây là kết quả âm quan trọng nhất đến nay.
3. **Nguyên nhân khả dĩ (giả thuyết, chưa kiểm):**
   - Head của ta **chỉ dùng đặc trưng ảnh**. MG-CLIP và DMNSP đều phân loại bằng **text classifier của CLIP** (MG-CLIP còn kết hợp thêm visual classifier).
   - ImageNet-R là ảnh tranh vẽ / hoạt hình. Ở miền này, tri thức ngôn ngữ của CLIP giúp nhiều hơn ở CIFAR.
   - Bằng chứng gián tiếp ở giao thức B: FROZEN thua zero-shot trên ImageNet-R với LAION (75.42 so với 77.17).
   - Trên CIFAR, prior text (C1.2) và kết hợp zero-shot (C1.3) đã bị loại ở P1 vì không có tác dụng. **Quyết định đó cần xem lại theo từng dataset.**
4. **Khác biệt về giao thức cần ghi rõ:**
   - Split train / test ImageNet-R của C3Box và của CPrompt / MG-CLIP có thể khác nhau (cùng tỉ lệ 24 000 / 6 000).
   - Số MG-CLIP là trung bình 3 thứ tự lớp (không nêu thứ tự cụ thể).
   - Bước A3 chạy lại baseline trên **cùng split của ta** sẽ cho so sánh công bằng hơn.
5. **TinyImageNet:** FROZEN đã sát DMNSP (−0.73 Last ở Inc10). Kết quả h125 đang chạy.

### PA.3 Ghép CLIP-text vào head FROZEN (OpenAI): job `pa-*-ftxt-*`

Last. ZS = zero-shot CLIP, prompt "a good photo of a {}.". PoE(a) = log-softmax(β·S_head) + a·log-softmax(ZS), với β hiệu chỉnh trên dữ liệu train của task hiện tại.

| Dataset, split | FROZEN | ZS | **PoE a = 1 (chốt trước)** | PoE a = 0.25 / 0.5 / 2 / 4 (chẩn đoán) | Prior text C1.2 (GCV) | MG-CLIP / DMNSP (paper) |
|---|---|---|---|---|---|---|
| ImageNet-R, 10 task | 77.90 | 75.35 | **81.30 (+3.40)** | 79.78 / 80.85 / 81.02 / 79.77 | 77.93 (GCV chọn s = 0) | 82.67 / 81.94 |
| ImageNet-R, 20 task | 77.90 | 75.35 | **79.95 (+2.05)** | 78.53 / 79.13 / 80.88 / 81.27 | 77.93 | – / 82.72 |
| TinyImageNet, B100 Inc10 | 77.21 | 62.72 | 76.74 (−0.47) | 77.41 / 77.39 / 75.25 / 72.40 | 77.20 | – / 77.94 |
| CIFAR-100, 10 task | 82.64 | 67.20 | 81.99 (−0.65) | 82.57 / 82.41 / 80.49 / 77.95 | 82.64 | 80.57 / 79.94 |

**Nhận xét:**
1. **Text giúp mạnh trên ImageNet-R** (+2 đến +3.4): FROZEN + PoE = 81.30 ở 10 task, chỉ còn kém MG-CLIP 1.4 và kém DMNSP 0.6. Giả thuyết ở PA.2 ("thua vì không dùng text") được xác nhận.
2. **Text làm hại nhẹ trên CIFAR và TinyImageNet**, nơi zero-shot yếu hơn hẳn head (67 so với 83; 63 so với 77). **Không có một a cố định nào tốt cho mọi dataset.**
   - a tốt nhất: khoảng 1–4 trên ImageNet-R, khoảng 0.25 trên CIFAR / Tiny.
   - Cần một quy tắc chọn a **không dùng test**.
3. **Prior text dạng generalized ridge (C1.2) vô tác dụng ở mọi nơi.** GCV luôn chọn s = 0, vì GCV đo sai số trên phân phối train của lớp đang học, nơi head ảnh đã tốt. Lợi ích của text chỉ lộ ra khi tổng quát hoá sang ảnh test khác miền.
4. **Đề xuất (PA.4): chọn a bằng LOO trên dữ liệu của task hiện tại.**
   - Với ridge, điểm leave-one-out có công thức đóng: Ŝ₋ᵢ = (Ŝᵢ − hᵢᵢ yᵢ)/(1 − hᵢᵢ), trong đó hᵢᵢ = φᵢᵀ(G + λI)⁻¹φᵢ.
   - Zero-shot không học từ dữ liệu train, nên độ chính xác của nó trên ảnh train là ước lượng không chệch.
   - Chọn a tối thiểu NLL LOO của PoE trên ảnh task hiện tại. Cách này hợp lệ với exemplar-free, không cần dữ liệu cũ.

### PA.3b Chọn trọng số text a bằng LOO trên task hiện tại (không dùng test): job `pa-*-ftxtloo-*`

| Dataset, split | FROZEN | PoE a = 1 (cố định) | **PoE, a chọn bằng LOO** | a được chọn (theo task) | MG-CLIP / DMNSP (paper) |
|---|---|---|---|---|---|
| ImageNet-R, 10 task | 77.90 | 81.30 | **80.85 (+2.95)** | 0.25–0.5 | 82.67 / 81.94 |
| ImageNet-R, 20 task | 77.90 | 79.95 | **81.30 (+3.40)** | 0.125–1 | – / 82.72 |
| TinyImageNet, Inc10 | 77.21 | 76.74 | **77.41 (+0.20)** | 0–0.25 | – / 77.94 |
| CIFAR-100, 10 task | 82.64 | 81.99 | **82.64 (±0)** | 0.25 → 0 | 80.57 / 79.94 |

**Kết luận:**
- **Quy tắc LOO không làm hại ở bộ nào** (CIFAR ±0, Tiny +0.2) mà vẫn lấy gần hết lợi ích trên ImageNet-R (+3.0 / +3.4).
- a tự giảm về 0 khi zero-shot yếu (CIFAR ở các task sau) và giữ khoảng 0.5 khi zero-shot hữu ích (ImageNet-R). Quy tắc làm đúng điều nó được thiết kế để làm.
- Công thức LOO dạng đóng đã kiểm số so với fit lại thật (sai lệch 2e-16).
- **Đây là một đóng góp có cơ sở và mới:** quyết định *tin text đến đâu* bằng LOO trên dữ liệu task hiện tại, exemplar-free.
- FROZEN + text (LOO) trên ImageNet-R: 80.85 / 81.30, chỉ còn kém baseline 1.4–1.8. Bước tiếp theo: **h125 + text (LOO)**. h125 đã cho thêm +1.1 / +1.8 trên head ảnh, nên kỳ vọng vượt được baseline.

### PA.4 TinyImageNet (OpenAI, B100), A2: h125 so với FROZEN và DMNSP (paper)

Last (FROZEN không phụ thuộc thứ tự lớp: 77.21 ở mọi split):

| Split | Thứ tự lớp | none | **loco_m** | Δ so với FROZEN | T | G | DMNSP (paper) |
|---|---|---|---|---|---|---|---|
| Inc20 (5 task sau B100) | dm | 79.16 | **79.67** | +2.46 | 80.72 | 79.66 | 79.14 |
| Inc10 (10 task) | dm | 75.35 | 77.48 | +0.27 | 78.94 | 77.59 | 77.94 |
| Inc10 | seed 1993 | 81.03 | **81.13** | +3.92 | 82.44 | 81.03 | |
| Inc10 | seed 0 | 74.63 | 77.15 | −0.06 | 78.67 | 77.40 | |
| **Inc10, TB ± std** | | 77.00 | **78.59 ± 2.2** | +1.38 ± 2.2 | | | 77.94 |
| Inc5 (20 task) | dm | 75.58 | 77.19 | −0.02 | 78.57 | 77.22 | 77.10 |

**Nhận xét:**
- **Ngang DMNSP:** Inc20 hơn 0.53; Inc10 kém 0.46 (thứ tự dm) nhưng trung bình 3 thứ tự hơn 0.65; Inc5 hơn 0.09.
- **Theo tiêu chí 1.3, Inc10 KHÔNG ĐẠT:** seed 0 có Δ < 0, và phương sai giữa các thứ tự rất lớn (seed 1993 +3.9, hai thứ tự còn lại khoảng 0).
  - T thay đổi theo thứ tự lớp (78.7–82.4), nghĩa là chất lượng thích nghi phụ thuộc mạnh vào 100 lớp của task đầu.
  - Cần giải thích; có thể là điểm yếu của việc co cả task 1 (H2).
- **LOCO có tác dụng rõ ở đây** (+0.8 đến +2.5 so với none). Lý do: drift trên TinyImageNet lớn (0.08, so với 0.015 ở ImageNet-R), vì ảnh 64×64 phóng lên 224 khác xa dữ liệu pretrain.
- **Ở đây G < T** (thuế Gaussian dương như CIFAR), khác hẳn ImageNet-R (G > T).

### PA.5 BẢNG TỔNG HỢP GIAO THỨC A: Avg / Last (02/12, 09:45)

Avg = trung bình accuracy sau mỗi task; Last = accuracy sau task cuối. Số của ta là trung bình 3 thứ tự lớp khi có đủ 3 thứ tự, ngược lại ghi rõ thứ tự. Baseline là số trong paper.

| Dataset, split | MG-CLIP | DMNSP | Ta: FROZEN | Ta: FROZEN + text (LOO) | Ta: h125 (loco_m) |
|---|---|---|---|---|---|
| CIFAR-100, 10 task | 87.00 / 80.57 | 87.59 / 79.94 | 88.56 / 82.64 | 88.45 / 82.64 | **90.45 / 85.75** |
| CIFAR-100, 20 task | – | 85.29 / 76.96 | – / 82.81 | – | **89.90 / 84.65** |
| CIFAR-100, 50 task | – | 83.66 / 74.58 | – / 82.81 | – | **88.98 / 83.40** |
| ImageNet-R, 10 task | **87.58 / 82.67** | 87.49 / 81.94 | 84.10 / 77.90 | 85.66 / 80.85 | 83.62 / 78.96 |
| ImageNet-R, 20 task | – | **86.81 / 82.72** | 84.53 / 77.90 | 86.04 / 81.30 | 84.72 / 79.71 |
| TinyImageNet, B100 Inc20 | – | **83.28** / 79.14 | 80.35 / 77.21 | – | 82.74 / **79.67** (1 thứ tự) |
| TinyImageNet, B100 Inc10 | – | **82.70** / 77.94 | 80.38 / 77.21 | 80.52 / 77.41 | 81.37 / **78.59** (3 thứ tự, std Last 2.2) |
| TinyImageNet, B100 Inc5 | – | **81.96** / 77.10 | 80.36 / 77.21 | – | 80.18 / **77.19** (1 thứ tự) |

**Avg cho thấy điểm yếu mà Last che đi:**
- **CIFAR:** thắng cả Avg (+2.9 đến +5.3) lẫn Last.
- **ImageNet-R:** **thua Avg 2–4 điểm** (h125 83.6 so với 87.5). Text giúp Avg tăng khoảng 1.5, nhưng vẫn kém khoảng 1.5–2.
- **TinyImageNet: Last ngang hoặc hơn DMNSP, nhưng Avg thua 0.5–1.8.** Ta yếu ở *các task đầu*. Head giải tích có ít dữ liệu ở đầu chuỗi, còn baseline dùng text classifier nên mạnh ngay từ đầu.
- Hệ quả: text (LOO) là thành phần cần thiết cho Avg, không chỉ cho Last. Bước tiếp theo **h125 + text (LOO)** phải báo cả Avg lẫn Last.

### PA.6 h125 + text (PoE, a chọn bằng LOO), ImageNet-R 10 task, 3 thứ tự lớp: job `pa-imagenetr-h125txt-i20-*`

Avg / Last; TB ± std trên 3 thứ tự lớp (mgclip, seed 1993, seed 0). "fz" = embedding CLIP gốc; "ad" = embedding của backbone đã thích nghi.

| Biến thể | mgclip | seed 1993 | seed 0 | **TB ± std** |
|---|---|---|---|---|
| none (chỉ head ảnh) | 82.86 / 78.80 | 84.08 / 79.03 | 83.46 / 78.72 | 83.47 ± 0.61 / 78.85 ± 0.16 |
| loco_m (chỉ head ảnh) | 82.82 / 78.63 | 84.02 / 78.97 | 83.91 / 78.70 | 83.58 ± 0.66 / 78.77 ± 0.18 |
| none + text (fz) | 85.90 / 81.75 | 86.82 / 81.57 | 86.40 / 81.82 | 86.37 ± 0.46 / 81.71 ± 0.13 |
| loco_m + text (fz) | 85.90 / 81.67 | 86.79 / 81.55 | 86.37 / 81.77 | 86.35 ± 0.45 / 81.66 ± 0.11 |
| **none + text (ad)** | 86.54 / 82.48 | 87.53 / 82.72 | 86.91 / 82.30 | **86.99 ± 0.50 / 82.50 ± 0.21** |
| **loco_m + text (ad)** | 86.51 / 82.35 | 87.47 / 82.48 | 86.87 / 82.32 | **86.95 ± 0.48 / 82.38 ± 0.09** |

**So sánh trên cùng split (Avg / Last):**

| Phương pháp | Avg / Last | Ta (loco_m + text ad) − baseline |
|---|---|---|
| MG-CLIP chạy lại (thứ tự mgclip) | 87.59 / 82.67 | Avg −0.64, Last −0.29 |
| MG-CLIP paper (TB 3 thứ tự) | 87.58 / 82.67 | Avg −0.63, Last −0.29 |
| DMNSP chạy lại (thứ tự mgclip) | 86.93 / 81.45 | Avg +0.02, Last **+0.93** |
| DMNSP paper | 87.49 ± 0.07 / 81.94 ± 0.15 | Avg −0.54, Last +0.44 |
| Ta: FROZEN | 84.10 / 77.90 | – |
| Ta: FROZEN + text (LOO) | 85.66 / 80.85 | – |

**Nhận xét:**
1. **Text là thành phần quyết định trên ImageNet-R:** +3.4 Avg và +3.6 Last so với chỉ head ảnh, nhất quán ở cả 3 thứ tự lớp.
2. **Embedding đã thích nghi tốt hơn CLIP gốc** khoảng 0.6 / 0.7. Thích nghi visual không làm hỏng sự thẳng hàng với text; ngược lại còn giúp.
3. **Đóng góp của từng phần (Last):**
   - FROZEN 77.90.
   - Thêm text (LOO): 80.85 (+2.95).
   - Thêm thích nghi h125: 82.38 (+1.53).
   - Hai thành phần **cộng gần như tuyến tính**: h125 không text hơn FROZEN +0.87, text trên FROZEN thêm +2.95.
4. **So với baseline:**
   - Hơn DMNSP ở Last (+0.4 đến +0.9).
   - Kém MG-CLIP 0.3 Last và 0.6 Avg. Mức kém này nhỏ, nhưng **chưa thắng**.
5. **LOCO không có tác dụng trên ImageNet-R** (drift nhỏ, khoảng 0.015). Bản none nhỉnh hơn 0.1 Last.
6. **Hướng còn có thể cải thiện:**
   - Avg vẫn thấp ở các task đầu.
   - G > T (81.3–81.7 so với 79.9–80.2) lặp lại ở mọi thứ tự lớp: head học từ bank Gaussian tốt hơn head học từ thống kê thật. Cần khai thác (ví dụ thêm hàng giả Gaussian cho cả lớp hiện tại).

### PA.7 h125 + text (PoE, a chọn bằng LOO), ImageNet-R 20 task, 3 thứ tự lớp: job `pa-imagenetr-h125txt-i10-*`

Avg / Last; TB ± std trên 3 thứ tự lớp. "fz" = embedding CLIP gốc; "ad" = embedding của backbone đã thích nghi.

| Biến thể | mgclip | seed 1993 | seed 0 | **TB ± std** |
|---|---|---|---|---|
| none (chỉ head ảnh) | 84.18 / 79.70 | 85.01 / 79.95 | 84.37 / 79.02 | 84.52 ± 0.43 / 79.56 ± 0.48 |
| loco_m (chỉ head ảnh) | 84.20 / 79.83 | 84.99 / 80.02 | 84.34 / 79.05 | 84.51 ± 0.42 / 79.63 ± 0.51 |
| none + text (fz) | 86.61 / 81.73 | 87.66 / 81.97 | 86.66 / 81.77 | 86.98 ± 0.59 / 81.82 ± 0.13 |
| loco_m + text (fz) | 86.60 / 81.78 | 87.65 / 81.97 | 86.66 / 81.90 | 86.97 ± 0.59 / 81.88 ± 0.10 |
| **none + text (ad)** | 87.29 / 82.75 | 88.13 / 82.65 | 87.01 / 82.20 | **87.48 ± 0.58 / 82.53 ± 0.29** |
| **loco_m + text (ad)** | 87.27 / 82.62 | 88.13 / 82.62 | 87.02 / 82.20 | **87.47 ± 0.58 / 82.48 ± 0.24** |

Chẩn đoán (chỉ head ảnh, Last): T = 79.58 / 79.10 / 79.38; G = 81.35 / 80.95 / 80.77 (mgclip / seed 1993 / seed 0). G > T lặp lại ở cả 3 thứ tự lớp.

**So sánh (Avg / Last):**

| Phương pháp | Avg / Last | Ta (loco_m + text ad) − baseline |
|---|---|---|
| DMNSP paper, 20 task | 86.81 ± 0.16 / 82.72 ± 0.09 | Avg **+0.66**, Last −0.24 |
| MG-CLIP, 20 task | chưa có (paper chính không báo; A3 chưa chạy split này) | – |
| Ta: FROZEN | 84.53 / 77.90 | – |
| Ta: FROZEN + text (LOO) | 86.04 / 81.30 | – |

**Nhận xét:**
- 20 task lặp lại đúng bức tranh của 10 task: text thêm khoảng +3.0 Avg và +2.9 Last so với chỉ head ảnh; embedding đã thích nghi hơn embedding gốc khoảng 0.5 / 0.6.
- So với DMNSP paper: **hơn Avg 0.66, kém Last 0.24** (cỡ 1 std của ta). Coi là ngang ở Last.
- Bù drift (LOCO) vẫn không có tác dụng trên ImageNet-R (none ≈ loco_m).
- Số loco_m không text của lượt này (84.51 / 79.63) khớp lượt A1 (84.72 / 79.71): kết quả tái lập được.

### PA.8 Baseline chạy lại trên split của ta (A3, OpenAI; mỗi job 1 thứ tự lớp, chạy một mình trên GPU)

Avg / Last. ImageNet-R dùng thứ tự `mgclip_imagenetr`; TinyImageNet dùng thứ tự của DMNSP.

| Job | Chạy lại | Paper | Ta, CÙNG thứ tự lớp | Ta − bản chạy lại |
|---|---|---|---|---|
| MG-CLIP, ImageNet-R 10 task | 87.59 / 82.67 | 87.58 / 82.67 | h125 + text: 86.51 / 82.35 | −1.08 / −0.32 |
| DMNSP, ImageNet-R 10 task | 86.93 / 81.45 | 87.49 / 81.94 | h125 + text: 86.51 / 82.35 | −0.42 / **+0.90** |
| DMNSP, TinyImageNet B100 Inc20 | 82.62 / 78.66 | 83.28 / 79.14 | h125 (chưa text): 82.74 / 79.67 | **+0.12 / +1.01** |
| DMNSP, TinyImageNet B100 Inc10 | 82.45 / 78.05 | 82.70 / 77.94 | h125 (chưa text): 80.39 / 77.48 | −2.06 / −0.57 |
| DMNSP, TinyImageNet B100 Inc5 | 81.87 / 77.32 | 81.96 / 77.10 | h125 (chưa text): 80.18 / 77.19 | −1.69 / −0.13 |
| MG-CLIP, TinyImageNet B100 Inc20 (bản port, 2 epoch theo `epoch.py`) | 81.68 / 77.55 | không có | h125 (chưa text): 82.74 / 79.67 | **+1.06 / +2.12** |
| MG-CLIP, TinyImageNet B100 Inc5 (bản port, 2 epoch) | 76.34 / 72.22 | không có | h125 (chưa text): 80.18 / 77.19 | **+3.84 / +4.97** |
| MG-CLIP, TinyImageNet B100 Inc10 (bản port, 2 epoch; chạy lại một mình) | 79.61 / 75.23 | không có | h125 (chưa text): 80.39 / 77.48 | **+0.78 / +2.25** |

**Nhận xét:**
- Các bản chạy lại khớp paper trong khoảng 0.7 điểm, nên split của ta so được với số trong paper.
- MG-CLIP chạy lại khớp paper tới 0.01, dù paper ghi là trung bình 3 thứ tự lớp còn ta chỉ chạy 1 thứ tự (thứ tự và seed mặc định của repo). Ghi nhận, chưa giải thích.
- **Đính chính so với PA.4:** ở PA.4, Inc10 của ta là trung bình 3 thứ tự lớp (81.37 / 78.59), bị kéo lên bởi seed 1993 (83.83 / 81.13). So **cùng thứ tự lớp** với DMNSP thì trên TinyImageNet:
  - Inc20: ta hơn (+0.1 Avg, +1.0 Last).
  - Inc10 và Inc5: ta **thua**, chủ yếu ở Avg (−1.7 đến −2.1); Last kém 0.1–0.6.
- Điểm yếu chung vẫn là các task đầu (Avg). h125 + text chưa chạy trên TinyImageNet; theo PA.3b, text chỉ thêm khoảng +0.1–0.2 ở bộ này nên không kỳ vọng xoá được khoảng cách Avg.

## Phần S1. Chọn mô hình dạng đóng trên backbone đóng băng (PLAN 4.13)

### S1.a ImageNet-R, 10 task (OpenAI, thứ tự mgclip): job `s1-imagenetr-i20`

Avg / Last. `t1` = 1 template; `t80` = 80 template chung của CLIP. Tham số ghép chọn bằng NLL leave-one-out trên ảnh task hiện tại. Cột "oracle" = điểm lưới tốt nhất trên test, chỉ để biết dư địa.

| Biến thể | t1 | t80 | t80, oracle (chẩn đoán) |
|---|---|---|---|
| Chỉ head ảnh, λ bằng GCV | 84.10 / 77.90 | – | – |
| Chỉ head ảnh, λ bằng LOO task hiện tại | 84.08 / 77.90 | – | – |
| Chỉ zero-shot | 81.11 / 75.35 | 83.08 / 77.77 | – |
| Ghép tích (PoE) | 85.66 / 80.85 | **85.71 / 80.90** | 86.33 / 81.68 |
| Ghép trộn posterior | 85.10 / 79.63 | 85.55 / 80.45 | 86.32 / 81.18 |
| Ghép kiểu MG-CLIP (logit text + b · xác suất visual) | 85.24 / 80.03 | 85.66 / 80.68 | 85.93 / 80.68 |
| Dạng do LOO chọn | 85.29 / 80.85 | 85.66 / 80.90 | – |

**Kết luận S1.1, S1.2, S1.4 (kết quả âm, nói thẳng):**
- **80 template:** zero-shot tăng +2.0 / +2.4, nhưng sau khi ghép với head chỉ còn +0.05 / +0.05. Head ảnh đã chứa phần thông tin mà ensemble template bổ sung.
- **Dạng ghép:** PoE (đang dùng) là tốt nhất. Cho LOO chọn dạng không thêm gì (ở các task giữa nó chọn "trộn", kém PoE 0.1–0.4 Avg).
- **λ bằng LOO:** trùng GCV (đã có ràng buộc df < 0.9N).
- **Dư địa của cả họ ghép này** (oracle trên test) chỉ khoảng +0.6 Avg / +0.8 Last. Khoảng cách 2 điểm với SOTA mới **không nằm ở cách ghép text**.

### S1.b Vì sao G > T: mất cân bằng lớp (thí nghiệm ở bước cuối, 200 lớp, chỉ head ảnh, Last)

| Nhánh | Last | λ (GCV) |
|---|---|---|
| T: thống kê thật | 77.90 | 1778 |
| **T cân bằng lớp** (mỗi lớp tổng trọng số bằng nhau) | **80.72** | 1000 |
| T + nhiễu đẳng hướng (0.25 / 1.0 × phương sai trong lớp) | 77.62 / 74.35 | |
| G của h125 (hạng 64, 1000 mẫu/lớp, mm + RB) | 79.67 | 1778 |
| G hạng 64, thang phần dư 0 / 0.5 / 1 / 2 / 4 | 79.83 / 79.78 / 79.58 / 79.10 / 77.30 | |
| G hạng 8 / 16 | 79.00 / 79.55 | |
| G trộn hiệp phương sai chung 0.5 / 0.9 | 79.25 / 77.92 | |
| **G với số mẫu thật mỗi lớp** (không cân bằng) | **75.17** | |
| T + G | 80.30 | |

**Kết luận:**
- **G > T là do cân bằng lớp, không phải do regularization.**
  - G lấy 1000 mẫu cho mọi lớp nên tự cân bằng. Khi cho G dùng đúng số mẫu thật thì G (75.17) lại **kém** T (77.90), đúng như kỳ vọng về thuế Gaussian.
  - Chỉ cần cân bằng trọng số lớp trên thống kê thật là được **+2.82** (80.72), cao hơn mọi biến thể G.
- **Giả thuyết "replay Gaussian = Tikhonov có cấu trúc" bị bác bỏ:** thêm nhiễu làm giảm; co hiệp phương sai, hạng thấp, trộn hiệp phương sai chung đều không giúp.
- ImageNet-R mất cân bằng (số ảnh train mỗi lớp rất khác nhau); CIFAR và TinyImageNet cân bằng nên không có hiện tượng này.
- **Hệ quả cho phương pháp:** cân bằng lớp là sửa lỗi miễn phí, exemplar-free, bất biến thứ tự (chỉ cần số mẫu mỗi lớp). Trong h125, lớp cũ có trọng số hiệu dụng 500, còn lớp mới có n_c từ khoảng 50 đến 400, nên lệch cả giữa lớp cũ và lớp mới.
- Đã cài `CFG["CLS_BAL"]` ("mean" = n̄/n_c trong task; 500 = mỗi lớp tổng trọng số 500, bằng một lớp replay), kèm LOO có trọng số: S₋ᵢ = (Sᵢ − wᵢhᵢᵢyᵢ)/(1 − wᵢhᵢᵢ); đã kiểm số (lệch 3e-7).
- Đang chạy: `s1b-imagenetr-i{20,10}` (frozen + cân bằng + text) và `pa-imagenetr-h125txtbal{,500}-i20-mg`.

### S1.c Cân bằng lớp trên backbone đóng băng (ImageNet-R) và đối chứng CIFAR / TinyImageNet

Avg / Last, OpenAI, backbone đóng băng. "Cân bằng" = `CLS_BAL = "mean"`. Text = PoE với a chọn bằng LOO có trọng số.

| Dataset, split | Head ảnh | Head ảnh, cân bằng | + text (t1), cân bằng | + text (t80), cân bằng | Không cân bằng + text (t1) |
|---|---|---|---|---|---|
| ImageNet-R, 10 task | 84.10 / 77.90 | **85.69 / 80.28** | **86.56 / 82.07** | 86.66 / 82.25 | 85.66 / 80.85 |
| ImageNet-R, 20 task | 84.53 / 77.90 | **86.06 / 80.43** | **86.91 / 82.13** | 86.99 / 82.13 | 86.04 / 81.30 |

Đối chứng trên bộ cân bằng sẵn (không bật cân bằng; S1 lượt 1):

| Dataset | Head ảnh | + text t1 (PoE, LOO) | + text t80 | Thí nghiệm Gaussian (Last): T / T cân bằng / G h125 / G số mẫu thật |
|---|---|---|---|---|
| CIFAR-100, 10 task | 88.56 / 82.64 | 88.45 / 82.63 | 88.44 / 82.63 | 82.64 / 82.64 / 81.38 / 81.29 |
| TinyImageNet, B100 Inc10 | 80.38 / 77.21 | 80.54 / 77.41 | 80.56 / 77.48 | chưa có (hết bộ nhớ GPU dưới mức khoá 30%; chạy lại sau) |

**Nhận xét:**
- **Cân bằng lớp cho +1.6 Avg / +2.4 Last trên head ảnh ImageNet-R**, và phần lợi giữ lại sau khi ghép text (+0.9 / +1.2).
- **FROZEN + cân bằng + text (86.56 / 82.07 ở 10 task; 86.91 / 82.13 ở 20 task) đã gần bằng h125 + text chưa cân bằng** (86.95 / 82.38; 87.47 / 82.48), mà không cần train backbone.
- CIFAR xác nhận chẩn đoán: bộ cân bằng thì T cân bằng = T, và G < T (thuế Gaussian 1.3). Text và 80 template không có tác dụng trên CIFAR và TinyImageNet (±0.2).
- Ở 20 task, λ bằng LOO task hiện tại kém GCV ở bước cuối (79.87 so với 80.43); "dạng do LOO chọn" cũng kém PoE (80.87 so với 82.13). **Giữ GCV và PoE; bỏ hai biến thể đó.**

### S1.d h125 + text + cân bằng lớp, ImageNet-R 10 task, thứ tự mgclip (thăm dò, 1 thứ tự lớp)

Avg / Last:

| Cấu hình | Chỉ head ảnh (loco_m) | loco_m + text (ad) | none + text (ad) |
|---|---|---|---|
| Chưa cân bằng (PA.6) | 82.82 / 78.63 | 86.51 / 82.35 | 86.54 / 82.48 |
| Cân bằng trong task (`CLS_BAL = "mean"`) | 83.81 / 78.78 | 86.81 / 82.97 | 86.84 / 83.03 |
| **Mỗi lớp tổng trọng số 500** (`CLS_BAL = 500`, bằng một lớp replay) | 76.67 ⚠️ / **81.88** | 86.92 / **83.78** | 86.92 / 83.75 |
| MG-CLIP chạy lại, cùng thứ tự | – | 87.59 / 82.67 | |

**Nhận xét:**
- **`CLS_BAL = 500` cho Last tốt nhất đến nay:** head ảnh +3.25 (78.63 → 81.88); có text 83.78, hơn MG-CLIP 1.1 điểm Last trên cùng thứ tự lớp. Cân bằng giữa lớp cũ (trọng số 500) và lớp mới mới là phần quan trọng; cân bằng trong task chỉ cho +0.6.
- ⚠️ **Avg của bản 500 bị lỗi GCV ở 3 task đầu** (λ = 0.001, task 1 chỉ còn 5.3% ở head ảnh). Tổng trọng số N = 500 × số lớp lớn hơn số hàng thật, nên điều kiện df < 0.9N lại cho phép head nội suy. Text cứu được phần lớn (task 1: 91.52), nhưng Avg 86.92 chưa phản ánh đúng.
- **Đã sửa:** điều kiện chấp nhận của GCV dùng min(N, số hàng thật) khi bật cân bằng lớp (`n_adm` trong `gcv_solve`).
- Đã xếp hàng sau baseline: `s1c-imagenetr-i20` (frozen, 500) và 6 job `pa-imagenetr-h125txtb5-i{20,10}-{mg,seed1993,seed0}`.

**Sự cố vận hành (02/12, 16:46):** MG-CLIP TinyImageNet 100-10 hết bộ nhớ GPU ở task 4 vì chạy cùng lúc với job h125 của ta. Lỗi do xếp job, không do code. Đã xếp `a3c_mgclip_tiny_retry.sh` chạy lại một mình. Quy tắc: **không chạy job của ta khi MG-CLIP đang chạy.**

### S1.e `CLS_BAL = 500` sau khi sửa điều kiện GCV (`n_adm`): kết quả đầu (02/12, 22:00)

ImageNet-R 10 task, thứ tự mgclip (Avg / Last):

| Cấu hình | Chỉ head ảnh | + text (ad) |
|---|---|---|
| h125, chưa cân bằng | 82.82 / 78.63 | 86.51 / 82.35 |
| h125, `CLS_BAL = 500`, trước khi sửa GCV | 76.67 / 81.88 | 86.92 / 83.78 |
| **h125, `CLS_BAL = 500`, sau khi sửa** (`pa-imagenetr-h125txtb5-i20-mg`) | **85.75 / 81.98** | **87.54 / 83.68** |
| MG-CLIP chạy lại | – | 87.59 / 82.67 |
| FROZEN, `CLS_BAL = 500` (`s1c`), λ bằng GCV | 78.68 / 77.32 ⚠️ | 85.18 / 81.27 |
| FROZEN, `CLS_BAL = 500`, λ bằng LOO task hiện tại | 85.79 / 80.53 | – |
| FROZEN, `CLS_BAL = "mean"` (S1.c), λ bằng GCV | 85.69 / 80.28 | 86.56 / 82.07 |

- **h125 + text + cân bằng 500: 87.54 / 83.68.** Avg ngang MG-CLIP (−0.05), Last hơn 1.0, trên cùng thứ tự lớp. Thứ tự seed 1993 đã qua task cuối với Last 83.15 (chờ file kết quả).
- **GCV vẫn chưa đúng khi tổng trọng số khác số hàng:**
  - Trong h125, task 2–3 vẫn chọn λ = 0.001 (head ảnh tụt còn 84.44 ở task 2).
  - Ở FROZEN với trọng số 500, GCV hỏng từ task 5 (λ ≈ 0.001, Avg 78.68), trong khi chọn λ bằng LOO cho 85.79 / 80.53.
  - Nguyên nhân: công thức GCV dùng N = tổng trọng số (500 × số lớp), lớn hơn nhiều so với lượng thông tin thật, nên phạt df quá nhẹ.
- **Hướng sửa (chưa chạy):** thay N bằng cỡ mẫu hiệu dụng Kish n_eff = (Σw)² / Σw² trong cả công thức lẫn điều kiện chấp nhận. Sáu job đang chạy giữ nguyên code hiện tại để 3 thứ tự lớp so được với nhau; bản n_eff sẽ chạy sau như một cải tiến riêng.

### S1.f h125 + text + `CLS_BAL = 500`, ImageNet-R 10 task, đủ 3 thứ tự lớp (02/12, 22:40)

Avg / Last (thứ tự: mgclip / seed 0 / seed 1993):

| Biến thể | mgclip | seed 0 | seed 1993 | **TB ± std** |
|---|---|---|---|---|
| loco_m (chỉ head ảnh) | 85.75 / 81.98 | 85.86 / 81.98 | 86.57 / 81.78 | 86.06 ± 0.45 / 81.91 ± 0.12 |
| none + text (ad) | 87.53 / 83.65 | 87.62 / 83.12 | 88.22 / 83.12 | 87.79 ± 0.38 / 83.30 ± 0.31 |
| **loco_m + text (ad)** | 87.54 / 83.68 | 87.64 / 83.12 | 88.21 / 83.15 | **87.80 ± 0.36 / 83.32 ± 0.32** |

| So sánh | Avg / Last | Ta − baseline |
|---|---|---|
| Ta, chưa cân bằng (PA.6) | 86.95 / 82.38 | +0.85 / +0.94 |
| MG-CLIP (paper, TB 3 thứ tự; chạy lại 87.59 / 82.67) | 87.58 / 82.67 | **+0.22 / +0.65** |
| DMNSP (paper; chạy lại 86.93 / 81.45) | 87.49 / 81.94 | **+0.31 / +1.38** |
| SeGP-CL § / GR4CIL § / DuLBE § | 88.9 / 84.8; 89.50 / 84.15; 88.4 / 84.3 | −0.6 đến −1.7 / −0.8 đến −1.5 |

- **Lần đầu vượt MG-CLIP và DMNSP trên ImageNet-R ở cả Avg lẫn Last** (3 thứ tự lớp; Last hơn MG-CLIP 0.65, cỡ 2 std của ta).
- Cổng S1 (≥ 88 / 84) **chưa đạt**; còn kém các bài 2026 (số chưa kiểm) khoảng 1 điểm.
- Cân bằng lớp nâng riêng head ảnh từ 83.58 / 78.77 lên 86.06 / 81.91 (+2.5 / +3.1).
- Còn lỗi GCV ở task 2–3 (xem S1.e); bản n_eff chưa chạy.

---

### S1.g GCV theo cỡ mẫu hiệu dụng (`GCV_NEFF`) và bảng ImageNet-R đủ 3 thứ tự lớp (03/12, 06:30)

Job: `pa-imagenetr-h125txtb5-i10-*` (GCV cũ, 20 task), `pa-imagenetr-h125txtb5n-{i20,i10}-*` (GCV mới). Cấu hình: h125 + text (a chọn bằng LOO, embedding đã thích nghi) + `CLS_BAL = 500` + LOCO. Trung bình ± độ lệch chuẩn qua 3 thứ tự lớp (mgclip, seed1993, seed0).

| Cấu hình | 10 task Avg | 10 task Last | 20 task Avg | 20 task Last |
|---|---|---|---|---|
| GCV cũ, chưa text | 86.06 ± 0.36 | 81.91 ± 0.09 | 86.03 ± 0.57 | 81.08 ± 0.06 |
| GCV mới, chưa text | 87.03 ± 0.46 | 81.90 ± 0.30 | 86.76 ± 0.45 | 81.11 ± 0.28 |
| GCV cũ + text | 87.80 ± 0.30 | 83.32 ± 0.26 | 87.76 ± 0.42 | 83.15 ± 0.43 |
| **GCV mới + text** | **87.87 ± 0.41** | **83.57 ± 0.09** | **87.92 ± 0.40** | 83.08 ± 0.09 |
| MG-CLIP (paper) | 87.58 | 82.67 | – | 82.12 § |
| DMNSP (paper) | 87.49 | 81.94 | 86.81 | 82.72 |

Nhận xét:
- GCV mới hết chọn λ = 0.001 ở task 2–3. Ví dụ thứ tự mgclip, 10 task: λ từ `[316, 0.001, 0.001, 562, …]` thành `[17783, 10000, 3162, 3162, …]`; accuracy task 2 / 3 (chưa text) từ 84.4 / 86.8 lên 91.9 / 89.6.
- Khi chưa có text, Avg tăng 0.7–1.0 điểm; Last không đổi.
- Khi đã có text, khác biệt nằm trong nhiễu (Avg +0.07 / +0.16, Last +0.25 / −0.07). LOO trước đó đã tự tăng trọng số text ở các task có λ hỏng nên che lỗi. Giữ bản GCV mới vì đúng nguyên tắc.
- So với baseline: hơn MG-CLIP 0.3 Avg / 0.9 Last ở 10 task, hơn DMNSP 1.1 Avg / 0.4 Last ở 20 task. Cổng 88 / 84 vẫn chưa đạt.

**Đối chứng CIFAR-100, 10 task, thứ tự repo (1 thứ tự lớp), h125 + LOCO + `CLS_BAL = 500`:**

| GCV | chưa text Avg | chưa text Last | có text Avg | có text Last |
|---|---|---|---|---|
| cũ | 90.30 | 85.65 | 90.33 | 85.65 |
| mới | 90.27 | 85.57 | 90.37 | 85.55 |

Cấu hình head mới không làm hại CIFAR (h125 gốc, trung bình 3 thứ tự lớp: 90.45 / 85.75). Text và cân bằng lớp không có tác dụng ở đây, đúng như dự đoán vì CIFAR cân bằng lớp. Chưa đối chiếu với đúng lượt h125 gốc cùng thứ tự lớp.

## Phần S2. Thích nghi (PLAN 4.13)

### S2.0 Task đầu trên TinyImageNet bị dừng sớm ngay bước kiểm đầu tiên (03/12, 06:30)

**Phát hiện.** Trong các lượt h125 trước đây trên TinyImageNet (B100), luật gap ở task 1 kiểm lần đầu ở bước 195 / 2343, thấy gap 0.10–0.14 > 0.10, rồi khôi phục tham số ban đầu: `steps_used = 0`. Tức backbone không được thích nghi ở task đầu 100 lớp. Ngưỡng 0.10 được chỉnh trên CIFAR với task đầu 2–10 lớp.

**Thí nghiệm** (Inc10, thứ tự lớp của DMNSP, 1 thứ tự lớp; dòng `loco_m`, chưa text):

| Cấu hình task đầu | Bước dùng | Acc task đầu | Avg | Last |
|---|---|---|---|---|
| h125 cũ (luật gap, kiểm mỗi 195 bước) | 0 | 83.6 | 80.39 | 77.48 |
| Luật gap, kiểm mỗi 20 bước, không co (`t1gap20-s1`) | 240 | 82.5 | 79.90 | 77.03 |
| Bỏ luật gap, không co (`t1full-s1`) | 2343 | 88.86 | 84.32 | 80.30 |
| **Bỏ luật gap, co 0.5 (`t1full-s05`)** | 2343 | 87.92 | **84.45** | **81.07** |
| DMNSP chạy lại, cùng thứ tự lớp | – | 88.0 | 82.45 | 78.05 |

Mở rộng với cấu hình `t1full-s05`:

| Split, thứ tự lớp | Avg | Last | DMNSP chạy lại (thứ tự dm) |
|---|---|---|---|
| Inc20, dm | 84.29 | 80.83 | 82.62 / 78.66 |
| Inc10, dm | 84.45 | 81.07 | 82.45 / 78.05 |
| Inc10, seed1993 | 83.97 | 81.17 | – |
| Inc10, seed0; Inc5, dm; Inc20 × 2 thứ tự còn lại | ⏳ | ⏳ | 81.87 / 77.32 (Inc5) |

Nhận xét:
- Bỏ dừng sớm ở task đầu cho +4.1 Avg / +3.6 Last ở Inc10, và vượt DMNSP 2.0 Avg / 3.0 Last trên cùng thứ tự lớp.
- Luật gap với ngưỡng 0.10 dừng quá sớm khi task đầu có 100 lớp (dừng ở bước 240, accuracy còn thấp hơn không thích nghi). Co 0.5 hơn không co 0.8 Last.
- Text không có tác dụng trên TinyImageNet (LOO chọn a = 0 ở hầu hết task).
- **Giới hạn:** mới 1–2 thứ tự lớp. Việc bỏ luật gap được quyết sau khi nhìn accuracy test của task đầu. Cần một quy tắc không dùng test (ví dụ chọn bằng tập validation tách từ train của task đầu) và phải kiểm lại trên CIFAR / ImageNet-R, nơi luật gap đang có lợi.

### S2.0b Quyết định bỏ luật dừng sớm ở task đầu cho mọi bộ dữ liệu (03/12, 11:30)

**Đính chính.** Ngưỡng 10% là của chính MG-CLIP (mục 4.2 và phần cài đặt của paper), không phải do ta chỉnh trên CIFAR. Thứ ta tự sửa so với MG-CLIP:

| | MG-CLIP | Bản của ta (đến 02/12) |
|---|---|---|
| Đại lượng | Δ = \|neg_e − neg_0\| / neg_0, neg = cosine trung bình ảnh–text lớp sai | Giống |
| Ngưỡng | 10% | 10% |
| Dữ liệu đo | Toàn bộ ảnh task đầu | 500 ảnh train |
| Tần suất kiểm | Mỗi epoch | Mỗi 1/4 epoch |
| Khi vượt ngưỡng | Lấy epoch cuối còn đạt, tối thiểu 1 epoch | Khôi phục lần kiểm đạt gần nhất, có thể là 0 bước |
| Phạm vi | Số epoch đó dùng cho mọi task | Chỉ task đầu; task sau chạy đủ 3 epoch |

Hai chỗ sửa (kiểm dày hơn, không có mức tối thiểu) là nguyên nhân trực tiếp của `steps_used = 0` trên TinyImageNet.

**Luật kích hoạt ở đâu** (rà log mọi lượt h125 cũ, chỉ dùng đại lượng trên train):

| Bộ dữ liệu | Luật có kích hoạt không |
|---|---|
| CIFAR 10 task (3 thứ tự), ImageNet-R 10 và 20 task (3 thứ tự) | Không bao giờ |
| CIFAR 20 task | 1 / 3 thứ tự lớp (bước 18 / 117) |
| CIFAR 50 task | 3 / 3 thứ tự lớp (0–6 / 45 bước) |
| TinyImageNet B100 | 4 / 5 lượt; Δ ở lần kiểm đầu 0.071–0.140, sát ngưỡng |
| Giao thức B, B-half | CUB, ImageNet-R: 0 bước; Cars: 8 / 96 |

Cùng thứ tự lớp `dm` trên TinyImageNet Inc10, hai lần chạy có luật cho Δ đầu tiên 0.140 (0 bước, 80.39 / 77.48) và 0.069 (585 bước, 83.42 / 80.02; lượt sau có thêm cân bằng lớp và GCV mới). Luật không ổn định.

**Đối chứng trên CIFAR-100, cấu hình cuối (text + `CLS_BAL = 500` + `GCV_NEFF`), thứ tự `repo`, dòng `loco_m` chưa text / có text (Avg / Last):**

| Split | Không luật, chưa text | Không luật, có text | Có luật | Ghi chú |
|---|---|---|---|---|
| 10 task | 90.27 / 85.57 | 90.37 / 85.55 | (như bên trái) | Luật không kích hoạt nên hai cấu hình trùng nhau |
| 20 task | 90.03 / 84.75 | 90.07 / 84.75 | 89.98 / 84.38 (chưa text) | Lần này luật không kích hoạt: thực chất là hai lần lặp, chênh 0.37 Last = nhiễu giữa hai lần chạy |
| 50 task | 89.19 / 83.59 | 89.16 / 83.09 | ⏳ `pa-cifar-final-gap-i2` | h125 cũ có luật, cùng thứ tự: 89.61 / 83.85 |

- Bỏ luật không làm hại ở 10 và 20 task. Ở 50 task, không luật thấp hơn bản cũ 0.4 Avg / 0.3 Last (chưa text), cùng cỡ với nhiễu giữa hai lần chạy; chờ lượt đối chứng đúng cặp.
- Ở 50 task, text làm giảm Last 0.5 (83.59 → 83.09). Text không còn "vô hại" trên CIFAR ở chuỗi dài; cần xem lại khi đủ 3 thứ tự lớp.

**TinyImageNet, không luật, đủ kết quả (dòng `loco_m`; Avg / Last):**

| Split | dm | seed1993 | seed0 | Trung bình 3 thứ tự | DMNSP chạy lại (dm) |
|---|---|---|---|---|---|
| Inc20 | 84.29 / 80.83 | 84.19 / 81.72 | 84.14 / 81.17 | 84.21 ± 0.06 / 81.24 ± 0.37 | 82.62 / 78.66 |
| Inc10 | 84.45 / 81.07 | 83.97 / 81.17 | 84.23 / 81.23 | 84.22 ± 0.20 / 81.16 ± 0.07 | 82.45 / 78.05 |
| Inc5 | 84.41 / 81.02 | – | – | – | 81.87 / 77.32 |

**Quyết định (người dùng duyệt 03/12):** bỏ hẳn luật dừng sớm. `GAP_T1` mặc định là `None`; các lượt cũ tái lập bằng `GAP_T1 = 0.10`. Từ nay chỉ có **một cấu hình cho mọi bộ dữ liệu** ("cấu hình thống nhất"): h125 không luật + text (LOO) + `CLS_BAL = 500` + `GCV_NEFF`.

**Giới hạn phải ghi trong bài:** quyết định này được đưa ra sau khi xem accuracy test của TinyImageNet. Bài cần ablation có / không có luật trên cả ba bộ, và xác nhận cấu hình thống nhất trên dữ liệu chưa dùng để phát triển.

### S2.2 Tự chọn mức cập nhật s_t cho từng task (cài 03/12, đang chạy)

**Mục đích.** Thay hệ số co cố định 0.5 (chỉnh tay trên CIFAR) ở các task t ≥ 2 bằng một tiêu chí không dùng test, không dùng dữ liệu cũ và không có ngưỡng.

**Tiêu chí: accuracy quên mô phỏng A(s)** (hàm `select_step`). Sau khi huấn luyện task t được cập nhật Δ_t, với mỗi s ∈ {0, 0.25, 0.5, 0.75, 1}, đặt θ = θ_cũ + s·Δ_t rồi:
1. Chia các lớp của task hiện tại thành 2 nhóm. Lần lượt coi một nhóm F là "lớp cũ giả".
2. Lớp trong F chỉ được biểu diễn bằng Gaussian ước lượng dưới θ_cũ, rồi dịch bằng mô hình drift LOCO khớp trên nhóm còn lại. Đây đúng là thứ sẽ xảy ra với lớp cũ thật.
3. Giải head từ: đặc trưng thật của nhóm còn lại (tại s), Gaussian giả của F, và ngân hàng lớp cũ thật (cũng được dịch).
4. Chấm trên ảnh của F **đã giữ ngoài khi huấn luyện LoRA** (10% ảnh train mỗi task, `SEL_HOLD`), đặc trưng tại s.

A(s) tăng khi đặc trưng mới tách lớp tốt hơn, và giảm khi drift của một lớp chưa thấy không dự đoán được. Chọn s nhỏ nhất có A(s) ≥ max A − 1 sai số chuẩn (quy tắc một sai số chuẩn). s = 0 nghĩa là bỏ cập nhật của task đó.

**Giới hạn đã biết của bản này:**
- Chưa áp cho task đầu (không có lớp cũ để mô phỏng): task đầu vẫn co cố định 0.5.
- A(s) có thể thiên về s lớn, vì lớp cũ giả thuộc đúng task mà Δ_t được huấn luyện; lớp cũ thật hưởng lợi ít hơn. Log ghi cả đường cong A(s) để kiểm.
- LoRA huấn luyện trên 90% ảnh train (10% giữ ngoài để chọn); head vẫn dùng 100%.
- Task có 2 lớp (CIFAR 50 task): mỗi nhóm 1 lớp, mô hình drift khớp trên 1 lớp, nên tiêu chí yếu.

**Job (cấu hình thống nhất + `SEL_S`):** `pa-cifar-sel-i10`, `pa-imagenetr-sel-i20-mg`, `pa-tiny-sel-b100i10`, `pa-cifar-sel-i2`. Đối chiếu với cùng cấu hình ở s = 0.5 cố định.

**Kết quả (03/12, 17:20; đủ 4 / 4 job; Avg / Last, 1 thứ tự lớp):**

| Bộ dữ liệu | Hàng | s = 0.5 cố định | S2.2 tự chọn | Chênh Last | s được chọn (t ≥ 2) |
|---|---|---|---|---|---|
| CIFAR 10 task | head (`loco_m`) | **90.27** / **85.57** | 90.11 / 85.31 | −0.26 | 0, .5, .75, 0, .5, .25, 0, 0, 0 |
| CIFAR 10 task | + text (ad) | **90.37** / **85.55** | 90.11 / 84.80 | −0.75 | như trên |
| ImageNet-R 20 task (thứ tự mg) | head (`loco_m`) | **86.64** / **81.87** | 86.50 / 81.15 | −0.72 | **0 ở cả 9 task** |
| ImageNet-R 20 task (thứ tự mg) | + text (ad) | **87.52** / **83.67** | 87.29 / 83.12 | −0.55 | như trên |
| TinyImageNet B100 Inc10 | head (`loco_m`) | **84.80** / **81.50** | 84.42 / 81.08 | −0.42 | 0, 0, .5, 0, 0, 0, 0, .25, 0, .25 |
| TinyImageNet B100 Inc10 | + text (ad) | **84.86** / **81.50** | 84.42 / 81.08 | −0.42 | như trên |
| CIFAR 50 task | head (`loco_m`) | **89.19** / **83.59** | 89.03 / 82.71 | −0.88 | 0 ở 36 / 49 task; còn lại 0.25–0.75 |
| CIFAR 50 task | + text (ad) | **89.16** / **83.09** | 88.65 / 81.86 | −1.23 | như trên |

**Kết luận S2.2: kết quả âm, bỏ; giữ s = 0.5.** S2.2 kém s = 0.5 ở cả 8 hàng của 4 job, từ 0.26 đến 1.23 Last, vượt ngưỡng 0.4 đặt trước ở 7 / 8 hàng. Ở CIFAR 50 task LOCO gần như không còn tác dụng (89.03 / 82.71 so với không bù 88.94 / 82.72) vì backbone hầu như không đổi.

**Nhận xét:**
- **Tiêu chí không đủ độ phân giải.** Trên ImageNet-R, đường A(s) chênh nhau nhiều nhất 0.4 – 1.2 điểm giữa các s (tức 1 – 3 ảnh trên khoảng 240 ảnh giữ ngoài), trong khi sai số chuẩn của A là 2.0 – 2.5 điểm. Luật "s nhỏ nhất trong một sai số chuẩn" vì vậy luôn trả về s = 0: nó không chọn gì cả, chỉ tắt cập nhật từ task 2.
- **argmax cũng không dùng được:** trên ImageNet-R argmax là 0.5, 1, 0.25, 0, 0, 1, 0.25, 1, 0, tức nhảy theo nhiễu.
- **TinyImageNet cho tín hiệu khác:** A(s) tăng đều theo s ở 8 / 10 task (argmax = 1 ở 8 task), nhưng mức tăng 0.5 – 2.5 điểm vẫn nằm trong khoảng một sai số chuẩn (1.4 – 2.1 điểm, khoảng 500 ảnh), nên luật vẫn chọn 0 ở 7 / 10 task.
- **Kết quả kém s = 0.5 từ 0.3 đến 0.75 Last ở cả ba bộ đã xong**, vượt ngưỡng 0.4 đã đặt trước ở 5 / 6 hàng. Lưu ý một phần chênh lệch đến từ việc S2.2 giữ lại 10% ảnh không cho LoRA học (ImageNet-R task đầu: 90 bước thay vì 102).
- **Nếu muốn thử lại** thì phải đổi thước đo sang đại lượng liên tục (NLL hoặc margin trên tập giữ ngoài, so sánh theo cặp) thay cho accuracy 0 / 1.

## Phần S3. Cải tiến nhánh text cho ImageNet-R (03/12, 17:50)

**Mục tiêu:** ImageNet-R là bộ ta kém các bài 2026 rõ nhất (1–1.2 Last, theo số chưa kiểm). Trước đó (S1.a) đã biết: 80 template và các cách ghép khác gần như không thêm gì, và trần của mọi cách ghép kiểu PoE (chọn trên test) chỉ +0.6 / +0.8. Vì vậy chỉ còn hai hướng: làm embedding text tốt hơn (A), hoặc đưa text vào chính head (B).

**Hai hướng thử (backbone đóng băng, thứ tự mgclip, 1 thứ tự lớp; cân bằng lớp "mean", GCV theo n_eff):**
- **S3.A Mô tả lớp do LLM sinh (kiểu CuPL).** Mỗi lớp 3 câu mô tả đặc điểm nhìn thấy được, do Claude viết một lần cho 200 lớp, không nhìn ảnh nào và không chỉnh lại sau khi có kết quả (`spanclip/desc/imagenetr_desc.json`). `desc` = trung bình embedding 3 câu; `t80desc` = chuẩn hoá(t80 + desc).
- **S3.B' Neo head ridge về text, chọn bằng LOO NLL.** min ‖Y − ΨW‖²_w + λ‖W − W₀‖², Ψ = [ReLU(hR); z], W₀ = [0; s·Tᵀ] (prior logit s·cos(z, t_c)). λ bằng GCV như cũ; **s chọn bằng NLL leave-one-out của bộ phân loại PoE cuối cùng** (C1.2 ở PA.3 chọn s bằng GCV nên luôn ra 0). LOO với prior: S₋ᵢ = ψᵢW₀ + (F̃ᵢ − wᵢhᵢᵢ(yᵢ − ψᵢW₀))/(1 − wᵢhᵢᵢ); đã kiểm số với bỏ-từng-mẫu (lệch 5·10⁻⁸).
- Lưu ý trung thực: **hướng B tôi đề xuất ban đầu (neo về text) đã được thử ở PA.3 dưới tên C1.2**; tôi đã nói nhầm là chưa thử. B' chỉ khác ở tiêu chí chọn s.

**Kết quả (Avg / Last; PoE với a chọn bằng LOO; mốc = t1):**

| Biến thể | Zero-shot riêng, 10 task | Ghép PoE, 10 task | Δ Last | Zero-shot riêng, 20 task | Ghép PoE, 20 task | Δ Last |
|---|---|---|---|---|---|---|
| t1 (mốc, 1 template) | 81.11 / 75.35 | 86.31 / 81.70 | – | 81.57 / 75.35 | 86.72 / 81.78 | – |
| t80 (80 template) | <u>83.08 / 77.77</u> | 86.40 / <u>81.90</u> | +0.20 | <u>83.38 / 77.77</u> | 86.82 / <u>82.08</u> | +0.30 |
| desc (mô tả LLM) | 82.22 / 76.47 | **86.50** / 81.87 | +0.17 | 82.69 / 76.47 | <u>87.03</u> / <u>82.08</u> | +0.30 |
| **t80desc (80 template + mô tả)** | **83.92 / 78.50** | <u>86.49</u> / **82.13** | **+0.43** | **84.29 / 78.50** | **87.05** / **82.32** | **+0.54** |
| B': neo về text t1, s bằng LOO NLL | – | 86.37 / 81.78 | +0.08 | – | 86.73 / 82.00 | +0.22 |
| B': s tốt nhất trên test (chẩn đoán) | – | 86.79 / 82.02 | +0.32 | – | 87.17 / 82.17 | +0.39 |

**Kết luận:**
- **S3.B' kết quả âm, bỏ.** LOO chọn s nhảy theo nhiễu (10 task: 8, 16, 32, 2, 2, 2, 2, 4, 0, 2), lợi +0.08 / +0.22 Last; ngay cả chọn s bằng test cũng chỉ +0.3 / +0.4. Text đưa vào head hay ghép ở đầu ra cho cùng một lượng thông tin.
- **S3.A t80desc qua ngưỡng 0.4 Last đặt trước ở cả hai split** (+0.43, +0.54; Avg +0.18, +0.33). Mô tả và 80 template bổ sung cho nhau: riêng từng cái chỉ +0.2–0.3. Hai split dùng cùng thứ tự lớp và cùng đặc trưng nên không độc lập; phải xác nhận trên pipeline có thích nghi.
- Cái giá: thêm một tài nguyên ngoài (mô tả do LLM viết) phải khai báo trong bài, và không phải đóng góp mới (CuPL, AREA, TAP đã dùng).
**Xác nhận trên pipeline có thích nghi (03/12, 20:50; cấu hình thống nhất, chỉ đổi text ở bước ghép, loss train LoRA vẫn dùng t1; thứ tự mgclip, 1 thứ tự lớp):**

| Split | Hàng | Mốc (text t1) | t80desc | Chênh Last |
|---|---|---|---|---|
| 10 task | Head + LOCO, **không text** | 86.64 / 81.87 | **86.94** / **82.28** | +0.41 |
| 10 task | + text (ad) | 87.52 / 83.67 | **87.90** / **84.25** | +0.58 |
| 10 task | Phần text thêm vào (cùng lượt chạy) | +0.88 / +1.80 | +0.96 / +1.97 | **+0.17** |
| 20 task | Head + LOCO, **không text** | 86.25 / 80.72 | **86.27** / **80.93** | +0.21 |
| 20 task | + text (ad) | 87.50 / 82.97 | **87.72** / **83.18** | +0.21 |
| 20 task | Phần text thêm vào (cùng lượt chạy) | +1.25 / +2.25 | +1.45 / +2.25 | **0.00** |

**Kết luận S3.A: không xác nhận được, không đưa vào cấu hình.**
- Hàng "không text" lẽ ra phải trùng nhau (text chỉ đổi ở bước ghép), nhưng lượt mới cao hơn 0.41 và 0.21 Last. Đây là **dao động giữa hai lượt chạy** (lượt mốc còn bật kiểm tra luật dừng sớm, tuy không dừng, nên quỹ đạo ngẫu nhiên của LoRA khác). Nghĩa là so thô +0.58 / +0.21 chủ yếu là nhiễu.
- So cùng lượt chạy, phần text đóng góp chỉ tăng +0.17 Last (10 task) và 0.00 (20 task). Không đạt ngưỡng 0.3 đặt trước.
- Diễn giải: khi backbone đã thích nghi, head ảnh hấp thụ phần lợi mà mô tả lớp mang lại trên backbone đóng băng.
- Bài học đo lường: dao động giữa hai lượt chạy cùng cấu hình trên ImageNet-R là khoảng 0.2–0.4 Last; so sánh giữa hai lượt phải dùng hiệu trong cùng lượt (như hàng "phần text thêm vào") hoặc chạy cặp. Mốc cùng thứ tự (text t1): 87.52 / 83.67 (10 task, `pa-imagenetr-h125txtb5n-i20-mg`) và 87.50 / 82.97 (20 task, `pa-imagenetr-h125txtb5n-i10-mg`).

### S2.1 LoRA với chiều chiếu xuống cố định lấy từ gradient đã chiếu mềm (03/12, 22:10)

**Cách làm (`KEEP_A = True`; mọi thứ khác là cấu hình thống nhất):**
- Đầu mỗi task, mỗi layer LoRA được một nhánh mới. Lấy G = ∂L/∂W trên 8 batch của task mới, rồi giải bài toán trị riêng tổng quát max tr(A GᵀG Aᵀ) với ràng buộc A M Aᵀ = I, trong đó M = I + S̄/ε (cùng S̄, ε với phép chiếu mềm cũ).
- Nghiệm: A = V_rᵀ M^{-1/2}, với V_r là r vector riêng đầu của (G M^{-1/2})ᵀ(G M^{-1/2}).
- Đóng băng A, chỉ train B, **không chiếu cập nhật nữa**. Cuối task: co B theo s = 0.5, gộp D += scale · B A, đặt B = 0.
- Tiêu chí giữ (đặt trước): Last tăng ≥ +0.5 trên ≥ 2 / 3 bộ và không bộ nào giảm quá −0.3.

**Kết quả (1 thứ tự lớp; Avg / Last; mốc là cấu hình thống nhất cùng thứ tự lớp):**

| Bộ dữ liệu | Hàng | Mốc | S2.1 | Chênh Last |
|---|---|---|---|---|
| ImageNet-R 10 task (thứ tự mg) | không bù drift (`none`) | 86.65 / 81.87 | 86.61 / 81.87 | 0.00 |
| ImageNet-R 10 task (thứ tự mg) | head (`loco_m`) | 86.64 / 81.87 | 86.80 / 81.77 | −0.10 |
| ImageNet-R 10 task (thứ tự mg) | + text (ad) | **87.52** / **83.67** | 87.03 / 82.65 | **−1.02** |
| CIFAR-100 10 task (thứ tự repo) | không bù drift (`none`) | – / 84.49 | 87.49 / 79.64 | −4.85 |
| CIFAR-100 10 task (thứ tự repo) | head (`loco_m`) | **90.27** / **85.57** | 84.10 / 73.48 | **−12.09** |
| CIFAR-100 10 task (thứ tự repo) | + text (ad) | **90.37** / **85.55** | 86.77 / 78.76 | **−6.79** |
| TinyImageNet B100 Inc10 | – | 84.86 / 81.50 | dừng giữa chừng | – |

Dừng job TinyImageNet vì tiêu chí đã trượt chắc chắn ở hai bộ còn lại.

**Drift và mô hình drift LOCO (đo ở các task t = 2…10):**

| Bộ dữ liệu | drift, mốc | drift, S2.1 | R² `loco_m`, mốc | R² `loco_m`, S2.1 | Tỉ lệ cập nhật giữ lại (`keep`), mốc → S2.1 |
|---|---|---|---|---|---|
| ImageNet-R | 0.006 – 0.008 | 0.036 – 0.049 (×6) | 0.78 – 0.91 | 0.28 – 0.51 | 0.07 → 1.00 |
| CIFAR-100 | 0.030 – 0.056 | 0.064 – 0.100 (×2) | 0.67 – 0.96 | 0.22 – 0.61 | 0.10 → 1.00 |

**Kết luận S2.1: kết quả âm, bỏ.**
- Hai bộ đều trượt tiêu chí, ở CIFAR trượt rất xa. S2.1 làm backbone trôi mạnh hơn hẳn, và drift mới lại khó đoán: R² của LOCO tụt từ khoảng 0.85 xuống khoảng 0.4. Vì vậy trên CIFAR, bù drift **gây hại** (`loco_m` kém `none` 6.2 Last), trong khi ở mốc LOCO giúp +1.1.
- Trên ImageNet-R, phần head gần như không đổi. Cái mất là phần text (ad): phần text đóng góp trong cùng lượt chỉ còn +0.88 Last, so với +1.80 ở mốc. Lý do là embedding ảnh đã trôi khỏi không gian text. Hàng text dùng embedding đóng băng (`none+txt_fz`) vẫn đạt 84.13 Last.
- **Nguyên nhân (theo tôi, chưa kiểm riêng):**
  - Ràng buộc A M Aᵀ = I chỉ làm nhỏ các hàng của A theo hướng cũ một hệ số (1 + λ/ε)^{-1/2}. Nó không chặn hướng đó.
  - Gradient theo B nhỏ đi đúng hệ số này, nhưng **Adam chuẩn hoá theo độ lớn gradient**, nên B bù lại gần như toàn bộ và ΔW = B A vẫn đi vào hướng cũ.
  - Cách cũ chiếu chính cập nhật *sau* bước optimizer bằng (I + S̄/ε)^{-1}, nên không bị Adam vô hiệu hoá. Đó là lý do `keep` ≈ 0.07–0.10 ở mốc và 1.00 ở S2.1.
- **Nếu thử lại:** vẫn chiếu mềm cập nhật của B sau bước optimizer (hoặc dùng SGD cho B). Nhưng khi đó S2.1 chỉ còn khác cách cũ ở chỗ chọn A, nên kỳ vọng lợi nhỏ. Hiện không xếp hàng.
- Job: `s21-imagenetr-i20-mg`, `s21-cifar-i10`, `s21-tiny-b100i10` (đã dừng); smoke `s21-smoke`.

### R1 Nới mức thích nghi trên ImageNet-R (03/12, 23:30; 2 / 4 job xong)

**Động cơ:** ở mốc, ImageNet-R gần như không thích nghi. Chỉ 7% cập nhật được giữ lại sau phép chiếu mềm, drift 0.006, trong khi LOCO đoán drift rất tốt (R² ~0.85). ε = 0.01 × trung bình trị riêng được chỉnh trên CIFAR. Hàng chấm chốt trước: `loco_m+txt_fz`. Tiêu chí: Last ≥ 84.2 và Avg ≥ 87.5.

**Kết quả (ImageNet-R 10 task, thứ tự mg, 1 thứ tự lớp; Avg / Last):**

| Hàng | Mốc (ε = 0.01) | ε = 0.1 | ε = 1 |
|---|---|---|---|
| Tỉ lệ cập nhật giữ lại | 0.07 | 0.21 | 0.53 |
| Drift / R² `loco_m` | 0.006 / 0.78–0.91 | 0.025–0.036 / 0.67–0.83 | 0.062–0.084 / 0.69–0.77 |
| không bù drift (`none`) | 86.65 / 81.87 | 87.40 / 83.13 | 87.27 / 82.03 |
| head (`loco_m`) | 86.64 / 81.87 | 87.54 / 83.60 | 87.89 / 83.08 |
| LOCO so với không bù (Last) | 0.00 | +0.47 | **+1.05** |
| `loco_m+txt_fz` (**hàng chốt trước**) | 87.39 / 83.28 | **87.96 / 84.37 (đạt)** | 88.30 / 84.13 (trượt 0.07 Last) |
| `loco_m+txt_ad` (hàng của cấu hình) | 87.52 / 83.67 | <u>88.36</u> / **84.97** | **88.63** / <u>84.95</u> |

**Nhận xét (tạm thời):**
- Tiêu chí chốt trước đạt ở ε = 0.1 và trượt sát nút ở ε = 1.
- **Lợi lớn hơn lại nằm ở hàng text từ backbone thích nghi (`txt_ad`), tức hàng mặc định của cấu hình:** +1.3 Last và +0.8–1.1 Avg. Mức này gấp 3–6 lần nhiễu giữa các lượt (0.2–0.4).
  - Lần đầu vượt cổng 88 / 84 trên ImageNet-R, dù mới 1 thứ tự lớp.
  - Khác với S2.1: drift tăng nhưng vẫn đoán được (R² ≥ 0.67), nên text từ backbone thích nghi không bị hỏng.
- **LOCO bắt đầu có tác dụng trên ImageNet-R** (+0.5 đến +1.05 Last) khi drift đủ lớn mà vẫn đoán được. Trước đó LOCO có hiệu ứng 0 ở bộ này. Đây là bằng chứng thuận cho luận điểm "cho phép drift đoán được".
- Chưa biết ε lớn có làm hại CIFAR / TinyImageNet không. S2.1 cho thấy drift lớn mà khó đoán làm hỏng CIFAR.
- **Đã xếp hàng (1 thứ tự lớp):**
  - ε ∈ {0.1, 1} trên ImageNet-R 20 task, CIFAR 10 task và TinyImageNet Inc10.
  - Nếu một ε dùng được cho cả ba bộ thì đổi mặc định; nếu không thì làm R2 (chọn ε theo R² của LOCO).
  - Job: `r1-imr20-eps01` → `r1-cifar-eps01` → `r1-tiny-eps01` và `r1-imr20-eps1` → `r1-cifar-eps1` → `r1-tiny-eps1`.
  - Mốc: ImageNet-R 20 task 87.50 / 82.97, CIFAR 90.37 / 85.55, TinyImageNet 84.86 / 81.50.
- Còn chạy: `r1-imr-s1` (s = 1), `r1-imr-keepa-rep` (S2.1 chạy lại, đo nhiễu).

**Cập nhật 04/12, 00:30: ImageNet-R 20 task đã xác nhận** (thứ tự mg, 1 thứ tự lớp; Avg / Last):

| Hàng | Mốc (ε = 0.01) | ε = 0.1 | ε = 1 |
|---|---|---|---|
| không bù drift (`none`) | 86.25 / 80.73 | 86.96 / 82.07 | 86.67 / 80.78 |
| head (`loco_m`) | 86.25 / 80.72 | 87.23 / 82.72 | 87.50 / 82.00 |
| LOCO so với không bù (Last) | −0.01 | +0.65 | **+1.22** |
| `loco_m+txt_fz` | 87.20 / 82.67 | 87.98 / 83.90 | 88.19 / 83.53 |
| `loco_m+txt_ad` (cấu hình) | 87.51 / 82.97 | <u>88.39</u> / **84.62** | **88.61** / <u>84.07</u> |
| R² `loco_m` (khoảng) | 0.54 – 0.86 | 0.55 – 0.81 | 0.49 – 0.83 |

- **Lợi lặp lại ở 20 task:** ε = 0.1 cho +0.88 Avg / +1.65 Last; ε = 1 cho +1.10 / +1.10. Hàng chốt trước (`txt_fz`) cũng tăng +1.23 và +0.86 Last.
- ε = 0.1 là lựa chọn an toàn hơn: Last cao nhất ở cả hai split.
- LOCO có tác dụng tăng dần theo ε, lặp lại đúng như ở 10 task.

**Hai job phụ (10 task):**
- `r1-imr-s1` (s = 1, ε = 0.01): 87.34 / 83.43, so với mốc 87.52 / 83.67. Không có tác dụng: phép chiếu vẫn chỉ giữ lại 7% cập nhật, nên bỏ co cập nhật không đổi gì. **Nút giới hạn ở ImageNet-R là ε, không phải s.**
- `r1-imr-keepa-rep` (S2.1 chạy lại): 87.03 / 82.77, so với lượt đầu 87.03 / 82.65. Hai lượt chỉ chênh 0.12 Last, nên mức lợi +1.1 đến +1.65 của R1 lớn gấp khoảng 10 lần nhiễu đo được ở đây.

**Cập nhật 04/12, 01:30: CIFAR-100 10 task** (thứ tự repo, 1 thứ tự lớp; Avg / Last):

| Hàng | Mốc (ε = 0.01) | ε = 0.1 | ε = 1 |
|---|---|---|---|
| Tỉ lệ cập nhật giữ lại | 0.10 | 0.23 | 0.53 |
| Drift / R² `loco_m` | 0.030–0.056 / 0.67–0.96 | 0.073–0.111 / 0.71–0.88 | 0.103–0.137 / 0.50–0.73 |
| không bù drift (`none`) | 89.94 / 84.49 | 87.14 / 80.26 | 85.55 / 76.52 |
| head (`loco_m`) | 90.27 / **85.57** | 90.04 / 84.22 | 89.18 / 80.62 |
| LOCO so với không bù (Last) | +1.08 | **+3.96** | +4.10 |
| `loco_m+txt_ad` (cấu hình) | <u>90.38</u> / <u>85.55</u> | **90.47** / 85.09 | 89.83 / 81.70 |

- **ε = 0.1 làm CIFAR kém 0.46 Last** (Avg +0.09), hơi lớn hơn nhiễu. ε = 1 kém rõ (−3.85). Một ε chung bằng 0.1 không dùng được.
- LOCO giữ được phần lớn: không bù drift thì ε = 0.1 mất 4.2 Last, có LOCO chỉ mất 1.3 (head) hoặc 0.5 (cấu hình). Tác dụng của LOCO lên tới +4 Last.
- **Giả thuyết cho R2: drift không đoán được.** Đặt u = drift × (1 − R²):

  | Bộ / ε | Drift | R² | u | Kết quả so với mốc |
  |---|---|---|---|---|
  | ImageNet-R / 0.01 | 0.006 | 0.82 | 0.001 | mốc |
  | ImageNet-R / 0.1 | 0.03 | 0.75 | **0.007** | **tốt nhất** |
  | ImageNet-R / 1 | 0.07 | 0.72 | 0.020 | Last kém hơn 0.1 |
  | CIFAR / 0.01 | 0.045 | 0.85 | **0.007** | **tốt nhất** |
  | CIFAR / 0.1 | 0.09 | 0.78 | 0.020 | −0.46 Last |
  | CIFAR / 1 | 0.11 | 0.63 | 0.041 | −3.85 Last |

  Ở cả hai bộ, cấu hình tốt nhất đều có u ≈ 0.007. Nếu điều này lặp lại trên TinyImageNet, quy tắc "chọn ε lớn nhất mà drift không đoán được còn dưới ngân sách" sẽ thay được ε chỉnh tay. Ngân sách lấy từ CIFAR (bộ phát triển) rồi áp nguyên cho các bộ khác. Đây đúng là luận điểm "phạt drift không đoán được". Đây mới là quan sát sau khi nhìn kết quả; phải kiểm bằng dự đoán đặt trước.
- **Dự đoán đặt trước cho ε = 0.03 (đang chạy):**
  - ImageNet-R: u ≈ 0.003–0.004, nên Last nằm giữa ε = 0.01 và ε = 0.1.
  - CIFAR: u ≈ 0.012, nên Last kém mốc khoảng 0.2.

**Cập nhật 04/12, 02:45: TinyImageNet B100 Inc10** (thứ tự dmnsp, 1 thứ tự lớp; Avg / Last):

| Hàng | Mốc (ε = 0.01) | ε = 0.1 | ε = 1 |
|---|---|---|---|
| Tỉ lệ cập nhật giữ lại | 0.09 | 0.21 | 0.52 |
| Drift / R² `loco_m` (trung bình t = 2…11) | 0.016 / 0.71 | 0.050 / 0.57 | 0.098 / 0.53 |
| u = drift × (1 − R²) | **0.005** | 0.022 | 0.046 |
| không bù drift (`none`) | 84.79 / 81.34 | 83.99 / 80.32 | 80.76 / 73.68 |
| head (`loco_m`) | 84.80 / **81.50** | 84.53 / 81.05 | 82.49 / 75.39 |
| LOCO so với không bù (Last) | +0.16 | +0.73 | +1.71 |
| `loco_m+txt_ad` (cấu hình) | **84.86** / **81.50** | <u>84.58</u> / <u>81.05</u> | 82.59 / 75.39 |

- **TinyImageNet giống CIFAR, không giống ImageNet-R:** ε = 0.1 kém mốc 0.45 Last, ε = 1 kém 6.1 Last.
- **Khớp với giả thuyết u**, và đây là bộ thứ ba (giả thuyết được nêu trước khi có số này):
  - Ở mốc, u = 0.005, dưới ngân sách 0.007.
  - Ở ε = 0.1, u = 0.022, gấp 3 lần ngân sách, và Last giảm đúng như CIFAR (u = 0.020, −0.46).
  - Quy tắc "ε lớn nhất có u ≤ 0.007" chọn ε = 0.01 cho TinyImageNet và CIFAR, ε = 0.1 cho ImageNet-R. Đó đúng là ε tốt nhất ở cả ba bộ trong lưới {0.01, 0.1, 1}.
- Lý do drift ở TinyImageNet khó đoán hơn: R² chỉ 0.57 ở ε = 0.1, so với 0.75 ở ImageNet-R. Ảnh TinyImageNet 64×64 phóng lên 224, nên backbone phải đổi nhiều và theo cách khó đoán từ đặc trưng cũ.
- Ở ε ≥ 0.1, text gần như không còn đóng góp trên TinyImageNet: PoE chọn trọng số text 0 từ task 4.
- **Cảnh báo:** đây mới là 3 bộ × 3 mức ε, 1 thứ tự lớp. Ngân sách 0.007 vẫn chọn sau khi xem CIFAR và ImageNet-R.
- **Dự đoán đặt trước cho TinyImageNet ε = 0.03** (đang chạy, ghi trước khi có số): drift khoảng 0.03, R² khoảng 0.65, nên u ≈ 0.010, vượt ngân sách. Dự đoán Last thấp hơn mốc 0 – 0.3 và không cao hơn mốc quá 0.2.

**Cập nhật 04/12, 03:50: ε = 0.03 trên CIFAR và TinyImageNet; kiểm dự đoán đặt trước** (1 thứ tự lớp; Avg / Last, hàng cấu hình `loco_m+txt_ad`):

| Bộ | Drift / R² (trung bình) | u | Dự đoán đặt trước | Kết quả ε = 0.03 | Mốc ε = 0.01 | Chênh Last | Khớp? |
|---|---|---|---|---|---|---|---|
| CIFAR 10 task | 0.060 / 0.83 | 0.010 | kém mốc khoảng 0.2 Last | 90.39 / 85.31 | 90.38 / 85.55 | −0.24 | khớp |
| TinyImageNet Inc10 | 0.035 / 0.71 (dự đoán 0.03 / 0.65) | 0.010 (dự đoán 0.010) | thấp hơn mốc 0–0.3, không hơn mốc quá 0.2 | 84.65 / 81.41 | 84.86 / 81.50 | −0.09 | khớp |

Mức giảm Last theo u, gộp hai bộ đã có 4 mức ε:

| u | ~0.005–0.007 (mốc) | 0.010 | 0.020–0.022 | 0.041–0.046 |
|---|---|---|---|---|
| CIFAR | 0 | −0.24 | −0.46 | −3.85 |
| TinyImageNet | 0 | −0.09 | −0.45 | −6.11 |

- **Cả hai dự đoán đặt trước đều khớp**, kể cả drift và R² của TinyImageNet (u dự đoán 0.010, đo được 0.0103).
- Hai bộ khác nhau (32×32 phóng lên và 64×64 phóng lên, 10 và 11 task) cho **cùng một đường "mất Last theo u"**: ở u ≈ 0.02 đều mất 0.45 Last. Đây là bằng chứng mạnh nhất tới giờ cho luận điểm "phạt drift không đoán được": u dự báo được hại, còn drift thô thì không (ImageNet-R ε = 0.1 có drift 0.03, lớn hơn TinyImageNet ε = 0.03, nhưng lại có lợi).
- **Giới hạn:** −0.24 và −0.09 nằm trong vùng nhiễu giữa các lượt (0.2–0.4), nên hai điểm này chỉ "không mâu thuẫn" chứ chưa chứng minh. Phép kiểm có sức nặng là ImageNet-R ε = 0.03 (dự đoán Last nằm giữa 83.67 và 84.97) và CIFAR 20 / 50 task.
- ε = 0.03 không phải ε chung tốt: trên CIFAR và TinyImageNet nó vẫn kém ε = 0.01 một chút.

**Cập nhật 04/12, 04:50: ImageNet-R ε = 0.03 và CIFAR 20 task ε = 0.1** (1 thứ tự lớp; Avg / Last):

| Bộ | ε | Drift / R² | u mỗi task | Kết quả (cấu hình) | Mốc ε = 0.01 | Chênh Last |
|---|---|---|---|---|---|---|
| ImageNet-R 10 task | 0.03 | 0.014 / 0.82 | 0.003 | 87.84 / 84.25 | 87.52 / 83.67 | +0.58 |
| CIFAR 20 task | 0.1 | 0.077 / 0.65 | 0.027 | 88.60 / 78.33 | 90.07 / 84.75 | **−6.42** |

- **ImageNet-R: dự đoán đặt trước khớp.** Đã dự đoán Last nằm giữa ε = 0.01 (83.67) và ε = 0.1 (84.97); kết quả 84.25. u dự đoán 0.003–0.004, đo được 0.0026. Thứ tự ba mức ε (83.67 < 84.25 < 84.97) đúng như quy tắc: u còn dưới ngân sách thì nới thêm vẫn có lợi.
- **CIFAR 20 task ε = 0.1 sụp mạnh (−6.4 Last)**, nặng hơn nhiều so với 10 task (−0.46) dù u mỗi task chỉ lớn hơn chút (0.027 so với 0.020). Lý do: số task gấp đôi, nên drift không đoán được **tích luỹ** qua nhiều task hơn.
- **Sửa giả thuyết: cái quyết định là tổng U = Σ_t u_t, không phải u của từng task.** Gộp mọi điểm đã có trên CIFAR và TinyImageNet:

  | Điểm | U = Σ u_t | Chênh Last so với mốc |
  |---|---|---|
  | TinyImageNet ε = 0.03 | 0.10 | −0.09 |
  | CIFAR 10 task ε = 0.03 | 0.09 | −0.24 |
  | CIFAR 10 task ε = 0.1 | 0.18 | −0.46 |
  | TinyImageNet ε = 0.1 | 0.22 | −0.45 |
  | CIFAR 10 task ε = 1 | 0.37 | −3.85 |
  | TinyImageNet ε = 1 | 0.46 | −6.11 |
  | CIFAR 20 task ε = 0.1 | 0.51 | −6.42 |

  Mất mát tăng đơn điệu theo U ở cả hai bộ và cả hai độ dài chuỗi, và dốc lên rõ quanh U ≈ 0.3. Mức u ≈ 0.007 mỗi task ở 10 task tương đương U ≈ 0.06.
- **Hệ quả cho thiết kế R2:** quy tắc nên đặt **ngân sách tổng** U_max cho cả chuỗi, tức mỗi task được khoảng U_max / T. Đây là dạng tự nhiên của "phạt drift không đoán được" và giải thích vì sao chuỗi dài cần chiếu chặt hơn.
- **Lưu ý:** phần lợi của việc thích nghi khác nhau theo bộ (ImageNet-R ở U ≈ 0.18, tức ε = 1, vẫn hơn mốc 1.3 Last), còn phần hại theo U thì giống nhau. Quy tắc ngân sách chỉ kiểm soát phần hại.
- **Dự đoán đặt trước cho các job còn chạy** (ghi lúc 04:50, trước khi có số):
  - CIFAR 20 task ε = 0.03: u mỗi task khoảng 0.012, U ≈ 0.23, nên Last kém mốc (84.75) từ 0.3 đến 1.5.
  - CIFAR 50 task ε = 0.03: U > 0.4, nên Last kém mốc (83.09) hơn 2.
  - CIFAR 50 task ε = 0.1: kém nhất trong ba job CIFAR, Last kém mốc hơn 6.
  - ImageNet-R 20 task ε = 0.03: Last nằm giữa ε = 0.01 (82.97) và ε = 0.1 (84.62).

**Cập nhật 04/12, 05:50: hai job 20 task với ε = 0.03, và ImageNet-R thứ tự seed0** (Avg / Last, hàng cấu hình):

| Bộ | ε | u mỗi task | U = Σ u_t | Kết quả | Mốc ε = 0.01 | Chênh Last | Dự đoán đặt trước | Khớp? |
|---|---|---|---|---|---|---|---|---|
| ImageNet-R 20 task (mg) | 0.03 | 0.0024 | 0.05 | 87.95 / 83.92 | 87.51 / 82.97 | +0.95 | giữa 82.97 và 84.62 | khớp |
| CIFAR 20 task | 0.03 | 0.014 | 0.27 | 89.84 / 83.71 | 90.07 / 84.75 | −1.04 | kém 0.3 – 1.5 | khớp |
| ImageNet-R 10 task (**seed0**) | 0.1 | – | – | **88.55 / 84.77** | 87.65 / 83.58 | **+1.19** | – | lợi lặp lại ở thứ tự lớp thứ hai |

- **Sáu / sáu dự đoán đặt trước đến giờ đều khớp** (CIFAR, TinyImageNet, ImageNet-R 10 task ở ε = 0.03; CIFAR 20 task và ImageNet-R 20 task ở ε = 0.03).
- Điểm CIFAR 20 task (U = 0.27, −1.04) nằm đúng giữa hai điểm lân cận trên đường mất mát (U = 0.22: −0.45; U = 0.37: −3.85).
- **ImageNet-R ε = 0.1 lặp lại ở thứ tự seed0:** +0.90 Avg / +1.19 Last (thứ tự mg: +0.84 / +1.30).
- **Điều phải nói thẳng: đường "mất Last theo U" không giống nhau ở mọi bộ.**

  | Bộ | ε | U |
  |---|---|---|
  | ImageNet-R 20 task | 0.1 | 0.14 |
  | ImageNet-R 20 task | 1 | 0.38 |

  Từ ε = 0.1 lên ε = 1, ImageNet-R chỉ mất 0.55 Last. Trong khi đó CIFAR ở U = 0.37 mất 3.85. Vậy ImageNet-R chịu được U lớn hơn, nên một ngân sách U_max chung chỉ là quy tắc *an toàn*, không phải tối ưu:

  | U_max | ImageNet-R 20 task chọn | Last | So với ε tốt nhất (ε = 0.1, 84.62) |
  |---|---|---|---|
  | ≈ 0.1 | ε = 0.03 | 83.92 | mất 0.7 |
  | ≈ 0.15 | ε = 0.1 | 84.62 | bằng |

  Ở U_max ≈ 0.15, CIFAR 10 task và TinyImageNet vẫn giữ được ε ≈ 0.03 (mất ≤ 0.24).

**Cập nhật 04/12, 07:10: ImageNet-R ε = 0.1 với nhiều thứ tự lớp, và CIFAR 50 task ε = 0.03** (Avg / Last, hàng cấu hình):

| Bộ / split | Thứ tự lớp | Mốc ε = 0.01 | ε = 0.1 | Chênh Avg / Last |
|---|---|---|---|---|
| ImageNet-R 10 task | mg | 87.52 / 83.67 | 88.36 / 84.97 | +0.84 / +1.30 |
| ImageNet-R 10 task | seed0 | 87.65 / 83.58 | 88.55 / 84.77 | +0.90 / +1.19 |
| ImageNet-R 10 task | seed1993 | 88.45 / 83.45 | 88.80 / 84.47 | +0.35 / +1.02 |
| **ImageNet-R 10 task, trung bình 3 thứ tự** | | 87.87 / 83.57 | **88.57 / 84.74** | **+0.70 / +1.17** |
| ImageNet-R 20 task | mg | 87.51 / 82.97 | 88.39 / 84.62 | +0.88 / +1.65 |
| ImageNet-R 20 task | seed0 | 87.81 / 83.18 | 88.27 / 83.72 | +0.46 / +0.54 |

- **ImageNet-R 10 task ε = 0.1 đã đủ 3 thứ tự lớp:** Last tăng ở cả 3 thứ tự (+1.0 đến +1.3), trung bình 88.57 / 84.74.
- Ở 20 task, thứ tự seed0 lợi nhỏ hơn (+0.54 Last). Còn chờ seed1993.

**CIFAR 50 task ε = 0.03: dự đoán đặt trước TRƯỢT.**
- Kết quả 88.75 / 81.42, mốc 89.16 / 83.09, nên kém 1.67 Last.
- Tôi đã dự đoán kém hơn 2 Last. Hướng đúng (kém mốc) nhưng mức sai.
- Nặng hơn: U đo được = 49 × 0.035 × (1 − 0.45) ≈ 0.95, gấp đôi điểm tệ nhất của CIFAR 10 / 20 task (U = 0.51, −6.4). Thế mà chỉ mất 1.67. **Vậy "tổng U" không dự báo được ở 50 task.**
- Nguyên nhân khả dĩ: mỗi task chỉ có 2 lớp (1000 ảnh), nên R² của LOCO đo ở mỗi task rất nhiễu (trung bình 0.45, so với 0.65–0.85 ở 10 / 20 task). Ước lượng u vì thế lệch lên.
- Có thể đổi định nghĩa (chẳng hạn đo R² trên toàn bộ ngân hàng ảnh cũ, hoặc chuẩn hoá theo số ảnh), nhưng như vậy là chỉnh giả thuyết sau khi thấy số. **Tổng kết hiện tại: 6 / 7 dự đoán đặt trước khớp; dạng "ngân sách U tích luỹ" chưa đứng được ở chuỗi rất dài.**

**Cập nhật 04/12, 08:30: hết hàng đợi đêm** (Avg / Last, hàng cấu hình):

| Bộ / split | Thứ tự lớp | Mốc ε = 0.01 | ε = 0.03 | ε = 0.1 |
|---|---|---|---|---|
| ImageNet-R 10 task | seed0 | 87.65 / 83.58 | 88.39 / 84.47 | **88.55** / **84.77** |
| ImageNet-R 20 task | seed1993 | 88.45 / 83.08 | – | **89.10** / **83.67** |
| **ImageNet-R 20 task, trung bình 3 thứ tự** | | 87.92 / 83.08 | – | **88.59 / 84.00** (+0.67 / +0.92) |
| CIFAR 50 task | repo | **89.16** / **83.09** | <u>88.75</u> / <u>81.42</u> | 85.62 / 74.20 |

- **ImageNet-R ε = 0.1 đã đủ 3 thứ tự ở cả hai split:**

  | Split | Avg / Last (trung bình 3 thứ tự) | Lợi so với mốc |
  |---|---|---|
  | 10 task | 88.57 / 84.74 | +0.70 / +1.17 |
  | 20 task | 88.59 / 84.00 | +0.67 / +0.92 |

  Last tăng ở cả 6 cặp (split, thứ tự).
- **CIFAR 50 task ε = 0.1: kém mốc 8.9 Last, dự đoán đặt trước (> 6) khớp.**
  - Ở đây LOCO **gây hại**: `loco_m` 70.76 so với `none` 76.35. R² trung bình chỉ 0.39, tức drift gần như không đoán được, và bù sai còn tệ hơn không bù.
  - Đây là ví dụ rõ nhất cho luận điểm: khi drift không đoán được thì phải chiếu chặt, không thể trông vào bù.
- ImageNet-R ε = 0.03 (10 task) nằm giữa ε = 0.01 và ε = 0.1 ở cả 3 thứ tự:

  | Thứ tự lớp | ε = 0.03 (Avg / Last) | So với mốc (Last) |
  |---|---|---|
  | mg | 87.84 / 84.25 | – |
  | seed0 | 88.39 / 84.47 | – |
  | seed1993 | 88.58 / 83.52 | chỉ +0.07 |
  | **Trung bình** | **88.27 / 84.08** | mốc 87.87 / 83.57; ε = 0.1 là 88.57 / 84.74 |

  Thứ tự Last tăng dần theo ε đúng ở cả 3 thứ tự lớp.
- **Tổng kết dự đoán đặt trước: 7 / 8 khớp.** Lần trượt là mức hại ở CIFAR 50 task ε = 0.03; hướng vẫn đúng.

**Kết luận đêm 04/12 (R1):**
1. ε tốt nhất phụ thuộc bộ dữ liệu, và có lợi lớn khi chọn đúng: ImageNet-R ε = 0.1 cho +0.9 đến +1.2 Last (3 thứ tự). Cùng ε đó làm CIFAR và TinyImageNet kém 0.45 Last ở 10 task, và sụp ở chuỗi dài (−6.4 ở 20 task, −8.9 ở 50 task).
2. Phần drift không đoán được (u = drift × (1 − R²)) phân biệt đúng các trường hợp ở 10 / 20 task. Dạng tổng U thì sai mức ở 50 task.
3. Việc tiếp cần người dùng quyết:
   - (a) Làm R2: quy tắc chọn ε trực tuyến theo u. Đây là đóng góp phương pháp, nhưng cần sửa cách đo R² khi mỗi task rất ít lớp.
   - (b) Chọn ε theo bộ bằng tập validation, và báo cáo như một siêu tham số.

### R2 Chọn ε theo từng task bằng ngân sách drift không đoán được (04/12, 09:20; ĐANG CHẠY)

**Cách làm (`EPS_GRID = [0.1, 0.03, 0.01]`, `U_MAX = 0.01`; mọi thứ khác là cấu hình thống nhất):**
- Ở mỗi task t ≥ 2: train LoRA với ε lỏng nhất trước, co theo s = 0.5, rồi đo trên **ảnh train của task hiện tại**:
  - drift tương đối d;
  - R² của LOCO;
  - u = d (1 − R²).
- Nếu u ≤ U_MAX thì giữ ε đó. Nếu không, khôi phục trạng thái đầu task và thử ε chặt hơn. ε = 0.01 là phương án cuối.
- Không dùng test, không dùng dữ liệu cũ. Chi phí: tới 3 lần train mỗi task.

**Quan hệ với P4a (nói thẳng):**
- P4a (30/11) đã dùng một đại lượng gần giống: drift · √(1 − R²), với ngân sách τ/√t.
- Nhưng P4a điều khiển **độ lớn** cập nhật (s), và đã thất bại ở 50 task vì co đều mọi hướng.
- R2 điều khiển **ε**, tức hướng nào được đi. R1 cho thấy đây mới là nút giới hạn: s không đổi gì ở ImageNet-R.

**Ngân sách U_MAX = 0.01 đặt sau khi xem dữ liệu R1 của cả 3 bộ** (nằm giữa 0.007 ở cấu hình tốt nhất và 0.014 ở trường hợp hại đầu tiên). Vì vậy các job dưới đây (cùng thứ tự lớp với R1) chỉ kiểm quy tắc trực tuyến có tái tạo được ε tốt nhất không. Phép kiểm thật là thứ tự lớp chưa dùng.

**Dự đoán đặt trước (ghi trước khi có số; hàng cấu hình, 1 thứ tự lớp):**

| Job | Mốc ε = 0.01 | ε tốt nhất cố định | Dự đoán R2 |
|---|---|---|---|
| `r2-imr` (ImageNet-R 10 task) | 87.52 / 83.67 | 88.36 / 84.97 (0.1) | Last ≥ 84.5; ε = 0.1 ở đa số task |
| `r2-imr20` | 87.51 / 82.97 | 88.39 / 84.62 (0.1) | Last ≥ 84.0 |
| `r2-cifar` (10 task) | 90.38 / 85.55 | mốc | Last trong ±0.3 của 85.55; chủ yếu ε = 0.01 / 0.03 |
| `r2-cifar20` | 90.07 / 84.75 | mốc | Last ≥ 84.4 |
| `r2-tiny` (Inc10) | 84.86 / 81.50 | mốc | Last trong ±0.3 của 81.50 |
| `r2-cifar50` | 89.16 / 83.09 | mốc | Last ≥ 82.7 (R² nhiễu nên phần lớn rơi về 0.01) |

**Tiêu chí giữ:** đạt dự đoán ở ≥ 5 / 6 job, không job nào kém mốc quá 0.4 Last. Nếu đạt thì chạy 2 thứ tự lớp còn lại (seed0, seed1993) trên cả ba bộ.

**Kết quả (cập nhật dần):**

| Job | ε được chọn (task 2…T) | Kết quả R2 (Avg / Last) | Mốc ε = 0.01 | ε = 0.1 cố định | Dự đoán | Khớp? |
|---|---|---|---|---|---|---|
| `r2-imr` | 0.1 ở cả 9 task (u = 0.005–0.009) | **88.17 / 85.10** | 87.52 / 83.67 | 88.36 / 84.97 | Last ≥ 84.5 | khớp (+1.43 Last so với mốc) |
| `r2-cifar` | 0.01 ×5, 0.03 ×4 | 90.07 / 85.26 | 90.38 / 85.55 | 90.47 / 85.09 | ±0.3 | khớp, sát biên (−0.29 Last) |
| `r2-cifar20` | 0.01 ×16, 0.03 ×3 (task 12, 13, 15) | 89.92 / 84.33 | 90.07 / 84.75 | 88.60 / 78.33 | ≥ 84.4 | **trượt** (−0.42 Last; hụt dự đoán 0.07) |
| `r2-tiny` (Inc10) | 0.01 ×5, 0.03 ×5 | 84.72 / 81.25 | 84.86 / 81.50 | 84.58 / 81.05 | ±0.3 | khớp (−0.25 Last) |
| `r2-imr20` | 0.1 ×18, 0.03 ×1 (u nhận trung bình 0.0066) | 88.25 / 84.18 | 87.51 / 82.97 | 88.39 / 84.62 | ≥ 84.0 | khớp (+1.21 Last; kém ε = 0.1 cố định 0.44) |
| `r2-cifar50` | 0.01 ×43, 0.03 ×6 (u nhận trung bình 0.0092) | 88.75 / 82.25 | 89.16 / 83.09 | 85.62 / 74.20 | ≥ 82.7 | **trượt** (−0.84 Last) |

**Chốt R2 (04/12, 14:20): 4/6 khớp, 2 trượt (CIFAR 20 task −0.42, CIFAR 50 task −0.84). KHÔNG ĐẠT tiêu chí giữ (≥ 5/6 và không job nào kém mốc quá 0.4).**
- **ImageNet-R:** R2 tự chọn gần như toàn ε = 0.1 và lấy lại phần lớn lợi của ε = 0.1 cố định (+1.21 / +1.43 Last so với mốc), không cần nhìn test.
- **CIFAR / TinyImageNet:** R2 luôn kém mốc, và hại tăng theo độ dài chuỗi: −0.29 (10 task), −0.42 (20 task), −0.84 (50 task); TinyImageNet −0.25. Ở 50 task, chỉ 6/49 task nới lên ε = 0.03 mà đã mất 0.84 Last.
  - Điều này khớp với kết quả R1: cái quyết định là **tổng** drift không đoán được tích luỹ, không phải u của từng task. Một ngân sách cố định cho mỗi task thì cho phép tổng hại tăng tuyến tính theo T.
- Text expert gần như không giúp ở CIFAR chuỗi dài: 50 task `loco_m` 82.63 so với `loco_m+txt_ad` 82.25.
- **Không chỉnh U_max sau khi thấy số.** Nếu thử tiếp thì dùng ngân sách tổng (U_max/T mỗi task), coi là thí nghiệm mới (R3) với dự đoán đặt trước mới.

**Cập nhật 04/12, 14:00 (r2-cifar20, r2-tiny xong):**
- **CIFAR 20 task trượt dự đoán**: −0.42 Last so với mốc, vượt ngưỡng "không job nào kém mốc quá 0.4" đã đặt trước. Mức vượt rất nhỏ (0.02, trong nhiễu 0.2–0.4 giữa hai lần chạy), nhưng theo tiêu chí đặt trước thì **R2 đã không đạt tiêu chí giữ**, kể cả khi 4 job còn lại đều khớp.
  - Chỉ 3/19 task chọn ε = 0.03, vậy mà vẫn mất 0.42. Ở chuỗi dài, nới ε dù ít task vẫn tích luỹ hại, đúng như dạng tổng U đã thấy ở R1.
  - Ở job này text expert không đóng góp gì (Last của `loco_m` và `loco_m+txt_ad` bằng nhau: 84.33).
- **TinyImageNet khớp**: −0.25 Last, chọn ε = 0.03 ở một nửa số task. Lợi duy nhất là Avg không đổi; Last vẫn kém mốc. Trên bộ này R2 không có lợi.
- **Tạm kết R2 (4/6 job xong):**
  - R2 lấy được lợi của ImageNet-R (+1.43 Last ở 10 task) mà không cần nhìn test.
  - Trên CIFAR và TinyImageNet, R2 kém mốc ε = 0.01 từ 0.25 đến 0.42 Last. Ngân sách u ≤ 0.01 cho mỗi task là hơi lỏng ở các bộ này.
  - Theo tiêu chí đặt trước thì không đạt. Không chỉnh U_MAX sau khi thấy số; nếu thử ngân sách khác thì phải coi là thí nghiệm mới, có dự đoán mới.

- **ImageNet-R:** R2 chọn ε = 0.1 ở mọi task và tái tạo được kết quả của ε = 0.1 cố định (khác 0.13 Last, trong vùng nhiễu).
- **CIFAR:** ở một số task, ε = 0.03 lọt ngân sách (u ngay dưới 0.01). Phải xem cuối chuỗi có làm Last kém mốc không.

**Job:** chuỗi A `r2-imr` → `r2-cifar20` → `r2-imr20`; chuỗi B `r2-cifar` → `r2-tiny` → `r2-cifar50`. Smoke `r2-smoke` chạy đúng (thử đủ 3 ε khi U_MAX = 0).

**Còn chờ:** CIFAR 20 / 50 task với ε ∈ {0.03, 0.1}; ImageNet-R ε = 0.1 với 2 thứ tự lớp còn lại.

### U3 Cấu hình hợp nhất trên đủ 3 thứ tự lớp (04/12, 15:00; XONG 04/12 14:56 UTC)

**Mục đích:** cấu hình đã chốt cho paper là hàng `loco_m+txt_ad`, với ε = 0.01 cố định, s = 0.5, κ = 500, GCV theo n_eff và PoE text. Cấu hình này cần đủ 3 thứ tự lớp ở những ô bảng chính còn ghi "1 thứ tự". Đây không phải thí nghiệm khám phá: không chọn gì theo kết quả, chỉ báo trung bình ± độ lệch.

**Job.** Thứ tự "repo" của CIFAR và thứ tự dm của TinyImageNet đã có sẵn.

| Bộ / chia task | Thứ tự đã có | Job mới | Mốc hiện tại (Avg / Last) |
|---|---|---|---|
| CIFAR 10 task | repo | `u3-cifar10-seed0`, `u3-cifar10-seed1993` | 90.37 / 85.55 |
| CIFAR 50 task | repo | `u3-cifar50-seed0`, `u3-cifar50-seed1993` | 89.16 / 83.09 |
| TinyImageNet Inc10 (B100) | dm | `u3-tiny10-seed0`, `u3-tiny10-seed1993` | 84.86 / 81.50 (head-only, 3 thứ tự: 84.22 / 81.16) |
| TinyImageNet Inc20 | — | `u3-tiny20-{dm,seed0,seed1993}` | chưa có; head-only, 3 thứ tự: 84.21 / 81.24 |
| TinyImageNet Inc5 | — | `u3-tiny5-{dm,seed0,seed1993}` | chưa có; head-only, 1 thứ tự: 84.41 / 81.02 |

- Chuỗi A: cifar10-seed0, cifar50-seed0, tiny5-dm, tiny20-seed0, cifar10-seed1993, tiny10-seed1993.
- Chuỗi B: tiny10-seed0, tiny20-dm, cifar50-seed1993, tiny5-seed0, tiny5-seed1993, tiny20-seed1993.

**Dự đoán đặt trước (ghi trước khi có số):**
1. Ở mỗi ô của CIFAR, trung bình 3 thứ tự lệch khỏi số của thứ tự repo không quá 1.0 Last. Ở CIFAR 20 task, độ lệch chuẩn theo thứ tự lớp là 0.35, còn với h125 cũ thì Last chênh nhau tới 2.35 giữa các thứ tự.
2. Độ lệch chuẩn Last theo thứ tự lớp không vượt 1.2 ở mọi ô.
3. Trên TinyImageNet, ở mỗi chia task, Last trung bình của cấu hình hợp nhất không thấp hơn hàng head-only. Hiện có một điểm: Inc10, thứ tự dm, 81.50 so với trung bình head-only 81.16. Nếu trượt thì phần thích nghi không có lợi trên TinyImageNet, và paper phải nói rõ điều đó.
4. Trên TinyImageNet, Inc5 kém Inc20 không quá 1.5 Last.

**Kết quả (cập nhật dần; Avg / Last, hàng `loco_m+txt_ad`):**

| Job | `none` | `loco_m` | `loco_m+txt_ad` | So với thứ tự đã có |
|---|---|---|---|---|
| `u3-cifar10-seed0` | 89.60 / 85.08 | 89.83 / 85.55 | 89.91 / 85.42 | repo 90.37 / 85.55 (Last −0.13) |
| `u3-tiny10-seed0` | 84.07 / 80.97 | 84.23 / 81.39 | 84.26 / 81.39 | dm 84.86 / 81.50 (Last −0.11); head-only 3 thứ tự 81.16 |
| `u3-cifar50-seed0` | — | 88.20 / 83.17 | 88.61 / 83.29 | repo 89.16 / 83.09 |
| `u3-cifar50-seed1993` | — | 89.14 / 83.47 | 89.30 / 82.79 | |
| `u3-tiny20-dm` | — | 84.86 / 81.49 | 84.86 / 81.49 | head-only 3 thứ tự 84.21 / 81.24 |
| `u3-tiny20-seed0` | — | 84.40 / 81.34 | 84.40 / 81.34 | |
| `u3-tiny5-dm` | — | 84.42 / 81.10 | 84.55 / 81.10 | head-only 1 thứ tự 84.41 / 81.02 |
| `u3-tiny5-seed0` | — | 84.06 / 81.05 | 84.17 / 81.05 | |
| `u3-cifar10-seed1993` | 90.29 / 83.76 | 90.85 / 85.61 | 90.98 / 85.30 | |
| `u3-tiny10-seed1993` | 83.96 / 81.19 | 84.03 / 81.32 | 84.03 / 81.32 | |
| `u3-tiny20-seed1993` | 84.35 / 81.58 | 84.43 / 81.58 | 84.43 / 81.58 | |
| `u3-tiny5-seed1993` | 84.14 / 81.28 | 84.13 / 81.20 | 84.17 / 81.20 | |

**Cập nhật 04/12, 12:27 UTC (8 / 12 job xong):**
- **CIFAR 50 task đủ 3 thứ tự: 89.02 ± 0.36 / 83.06 ± 0.25.** Thứ tự repo cho 83.09 Last. Dự đoán 1 (lệch ≤ 1.0) và dự đoán 2 (độ lệch chuẩn ≤ 1.2) đều khớp.
- TinyImageNet, các thứ tự đã có đều hơn head-only (dự đoán 3):
  - Inc20: 81.49 và 81.34, so với 81.24.
  - Inc10: 81.50 và 81.39, so với 81.16.
  - Inc5: 81.10 và 81.05, so với 81.02. **Mức hơn ở Inc5 rất mỏng**, nằm trong nhiễu.
- Dự đoán 4 khớp: Inc5 chỉ kém Inc20 khoảng 0.3 Last.
- Ở TinyImageNet, text expert gần như không đổi Last. Hai hàng `loco_m` và `loco_m+txt_ad` có Last bằng nhau.
- **Nhận xét trung thực:** trên TinyImageNet, phần thích nghi chỉ thêm khoảng 0.1–0.3 Last so với head-only. Paper không nên nói TinyImageNet được lợi nhiều từ phần thích nghi.
- Còn chạy: `u3-cifar10-seed1993`, `u3-tiny5-seed1993`. Còn chờ: `u3-tiny10-seed1993`, `u3-tiny20-seed1993`. Sau đó chuỗi C/D (V1, rồi B1) tự chạy. Chuỗi dài hơn thì drift tích luỹ nhiều hơn; ở head-only, Inc5 chỉ kém Inc20 0.22.

**Kết quả cuối (04/12, 14:56 UTC; 12 / 12 job xong).** Hàng `loco_m+txt_ad`, trung bình ± độ lệch chuẩn mẫu, 3 thứ tự:

| Ô | Avg | Last | Mốc 1 thứ tự trước đây | Head-only |
|---|---|---|---|---|
| CIFAR 10 task | **90.42 ± 0.54** | **85.42 ± 0.13** | 90.37 / 85.55 | — |
| CIFAR 20 task (đã có) | 89.87 ± 0.32 | 84.47 ± 0.35 | — | — |
| CIFAR 50 task | **89.02 ± 0.36** | **83.06 ± 0.25** | 89.16 / 83.09 | — |
| TinyImageNet Inc20 | **84.56 ± 0.26** | **81.47 ± 0.12** | — | 84.21 / 81.24 (3t) |
| TinyImageNet Inc10 | **84.38 ± 0.43** | **81.40 ± 0.09** | 84.86 / 81.50 | 84.22 / 81.16 (3t) |
| TinyImageNet Inc5 | **84.30 ± 0.22** | **81.12 ± 0.08** | — | 84.41 / 81.02 (1t) |

**Kiểm tra dự đoán:**
1. Khớp. CIFAR 10 task: trung bình 85.42 so với thứ tự repo 85.55 (lệch 0.13). CIFAR 50 task: lệch 0.03.
2. Khớp. Độ lệch chuẩn Last lớn nhất là 0.35 (CIFAR 20 task), mọi ô của U3 ≤ 0.25.
3. Khớp nhưng mỏng. Last hơn head-only +0.23 (Inc20), +0.24 (Inc10), +0.10 (Inc5, head-only chỉ 1 thứ tự). Ở Inc5, Avg thấp hơn head-only 0.11.
4. Khớp. Inc5 kém Inc20 0.35 Last.

**Nhận xét:**
- Mọi ô của cấu hình hợp nhất trong bảng CIFAR và TinyImageNet giờ đều có 3 thứ tự. Thứ hạng không đổi: vẫn đứng đầu mọi cột Last. Riêng cột Avg Inc5 của TinyImageNet, head-only (1 thứ tự) đứng đầu, bản đầy đủ đứng thứ hai.
- Bù drift LOCO có tác dụng rõ trên CIFAR: ở thứ tự seed1993, 10 task, `none` 83.76 so với `loco_m` 85.61 Last (+1.85).
- Trên CIFAR, text expert nâng Avg nhưng có thể hạ Last nhẹ. Ở 10 task seed1993: 85.61 → 85.30. Ở 50 task, trung bình 3 thứ tự: head 83.41 → 83.06.
- Paper đã cập nhật (bản EN và VI), bỏ hết dấu "1 thứ tự" và hai todo tương ứng ở hai bảng này. Build 0 lỗi (EN 10 trang gồm phụ lục, VI 9 trang).

### Note: chọn c theo test (oracle), tổng hợp từ R1 (04/12, 15:30)

**Chỉ là chẩn đoán, không phải kết quả của phương pháp.** Hàng `loco_m+txt_ad`, Avg / Last. Ô in đậm là c tốt nhất theo Last. "3t" là trung bình 3 thứ tự lớp; các ô còn lại 1 thứ tự.

| Bộ | c = 0.01 (mặc định) | c = 0.03 | c = 0.1 | c = 1 | c tốt nhất | So SOTA |
|---|---|---|---|---|---|---|
| CIFAR 10 task | **90.38 / 85.55** | — | 90.47 / 85.09 | 89.83 / 81.70 | 0.01 | đã đứng đầu |
| CIFAR 20 task | **89.87 / 84.47** (3t) | 89.84 / 83.71 | 88.60 / 78.33 | — | 0.01 | đã đứng đầu |
| CIFAR 50 task | **89.16 / 83.09** | 88.75 / 81.42 | 85.62 / 74.20 | — | 0.01 | đã đứng đầu |
| ImageNet-R 10 task (3t) | 87.87 / 83.57 | 87.84 / 84.25 (1t) | **88.57 / 84.74** | 88.63 / 84.95 (1t) | 0.1 | GR4CIL Avg 89.50, SeGP Last 84.8: **vẫn chưa vượt** |
| ImageNet-R 20 task (3t) | 87.92 / 83.08 | 87.95 / 83.92 (1t) | **88.59 / 84.00** | 88.61 / 84.07 (1t) | 0.1 | đã đứng đầu kể cả ở 0.01 |
| TinyImageNet Inc10 | **84.86 / 81.50** | ? / 81.41 | 84.58 / 81.05 | 82.59 / 75.39 | 0.01 | chờ U3 |

**Kết luận:**
- Chỉnh c theo test chỉ đổi được ImageNet-R (+1.2 Last). CIFAR và TinyImageNet đã ở c tốt nhất trong lưới.
- **Ngay cả với c chọn theo test, ImageNet-R 10 task vẫn chưa đạt SOTA:**
  - Last 84.74 so với SeGP 84.8, coi như hoà.
  - Avg 88.57 so với GR4CIL 89.50, kém 0.93.
  - Vậy chỉnh c không phải đường đến SOTA ở ô này.
- Chọn c theo test và báo như kết quả chính là không hợp lệ ở IJCAI (dev-on-test). Cách hợp lệ là chọn c theo từng bộ bằng tập validation tách từ dữ liệu train. Nếu validation cũng chọn 0.1 cho ImageNet-R thì được dùng số 88.57 / 84.74 một cách chính đáng.
- Hai điểm lưới chưa thử, có thể còn lợi:
  - ImageNet-R với c = 0.3: c = 0.1 tốt nhất về Last, c = 1 tốt nhất về Avg.
  - CIFAR 50 task với c = 0.003, vì mức hại tăng theo T.

### V1 Chọn c theo từng bộ bằng validation tách từ train (04/12, 16:00; ĐÃ XẾP HÀNG)

**Người dùng chọn hướng (a).** Mục tiêu: thay "c = 0.01 chỉnh tay trên CIFAR" bằng một quy tắc chọn không nhìn test. Nếu quy tắc chọn c = 0.1 cho ImageNet-R thì kết quả 88.57 / 84.74 thành hợp lệ.

**Giao thức (cố định trước khi chạy):**
- Mỗi bộ giữ lại 10% ảnh **train** của mỗi lớp (seed 2024) làm validation. Huấn luyện toàn bộ pipeline trên 90% còn lại, đánh giá trên phần giữ lại. **Tập test không được nạp.** Cờ `VAL_FRAC = 0.1`.
- Lưới c ∈ {0.01, 0.03, 0.1}. Mọi thứ khác giữ như cấu hình hợp nhất.
- Mỗi bộ chỉ dùng split 10 task, một thứ tự lớp: CIFAR thứ tự repo; ImageNet-R thứ tự mg; TinyImageNet B100 Inc10 thứ tự dm.
- **Quy tắc chọn:** c* = argmax Last trên validation của hàng `loco_m+txt_ad`. Nếu một c nhỏ hơn kém c tốt nhất không quá 0.2, chọn c nhỏ hơn (thận trọng, vì 0.2 là mức nhiễu giữa hai lượt chạy).
- c* được áp cho **mọi** split và mọi thứ tự lớp của bộ đó. Báo đúng c* mà validation chọn, kể cả khi c* không phải c tốt nhất trên test.
- **Ghi rõ trong paper:** ảnh validation của lớp cũ chỉ dùng để chọn siêu tham số ngoại tuyến, như mọi giao thức chọn siêu tham số, không được phương pháp dùng khi huấn luyện. Đây là một giả định mạnh hơn exemplar-free thuần, nên phải nói rõ.

**Dự đoán đặt trước:** CIFAR chọn 0.01, TinyImageNet chọn 0.01, ImageNet-R chọn 0.1. Đây là các c tốt nhất trên test, theo note ở trên.
- Nếu cả ba khớp: bảng chính dùng c = 0.1 cho ImageNet-R, gồm 10 task 88.57 / 84.74 và 20 task 88.59 / 84.00, đều đủ 3 thứ tự. CIFAR và TinyImageNet không đổi.
- Nếu ImageNet-R chọn 0.01 hoặc 0.03: giữ nguyên số hiện tại và báo kết quả âm tính.

**Job (9 + smoke):** `val-{cifar10,imr10,tiny10}-{c001,c003,c01}`. Chuỗi C và D chạy sau U3; sau đó là 3 job regret B1.
- Smoke đạt (CPU). Mỗi lớp 20 ảnh, chia 18 train / 2 validation (1800 / 200), tập test không nạp, chạy hết và ghi jsonl.
- Smoke B1 cũng đạt. `regret_table.py` tái tạo đúng số của head (88.42 / 80.50) và của cặp (β, a) do LOO chọn (91.42 / 86.00).

**Kết quả (xong 04/12, 19:02 UTC; 9 / 9 job). Hàng `loco_m+txt_ad` trên validation, Avg / Last:**

| Bộ | c = 0.01 | c = 0.03 | c = 0.1 | c* theo quy tắc | Dự đoán |
|---|---|---|---|---|---|
| CIFAR 10 task | 91.32 / 86.22 | 91.61 / **86.68** | 91.76 / 86.38 | **0.03** (0.01 kém 0.46 > 0.2) | 0.01: **trượt** |
| ImageNet-R 10 task | 87.60 / 84.26 | 87.51 / 84.64 | 88.41 / **85.43** | **0.1** (0.03 kém 0.79) | 0.1: khớp |
| TinyImageNet Inc10 | 84.63 / 80.93 | 84.66 / **81.27** | 84.50 / 80.74 | **0.03** (0.01 kém 0.34 > 0.2) | 0.01: **trượt** |
| CUB-200 (H1, thứ tự seed1993) | 89.17 / **82.89** | 89.41 / 82.25 | 89.32 / 81.93 | **0.01** | 0.01: khớp |

- **ImageNet-R:** validation chọn c = 0.1, nên hàng 88.57 / 84.74 (10 task) và 88.59 / 84.00 (20 task), đều 3 thứ tự, trở thành kết quả hợp lệ. Paper phải ghi rằng số test của c = 0.1 đã được xem trước khi chạy validation; quy tắc được ghi trước khi có số validation.
- **CIFAR:** validation chọn c = 0.03. Đã thấy trên test (1 thứ tự): c = 0.03 cho 20 task 83.71 và 50 task 81.42 Last, so với 84.47 và 83.09 ở c = 0.01. Quy tắc chọn trên split 10 task không thấy mức hại tích luỹ theo độ dài chuỗi. Dù vậy, CIFAR vẫn hơn mọi baseline.
- **Tổng kết dự đoán V1:** 2/4 khớp (ImageNet-R, CUB), 2/4 trượt (CIFAR, TinyImageNet). Ở TinyImageNet trên test, c = 0.03 cho Inc10 Last 81.41 so với 81.50 ở c = 0.01, tức chênh trong nhiễu.
- **Chờ người dùng quyết** cách xử lý CIFAR và TinyImageNet. Ba phương án: giữ đúng quy tắc và chạy lại 3 thứ tự (khuyên dùng); đổi quy tắc sang chọn trên split dài nhất (phải khai báo); hoặc giữ c = 0.01 (không hợp lệ).
- Bù drift LOCO rất quan trọng khi c lớn: CIFAR c = 0.1, `none` 82.70 so với `loco_m` 85.60 Last trên validation.

### H1 Bộ held-out: CUB-200 với backbone OpenAI (04/12, 13:00 UTC; ĐÃ XẾP HÀNG)

**Người dùng chọn CUB-200.** Split C3Box: 9430 ảnh train, 2358 ảnh test. Chia B0 Inc20, tức 10 task.

**Mức "sạch" (phải ghi trong paper):**
- CUB chưa từng chạy với backbone OpenAI hay với cấu hình hợp nhất.
- CUB đã dùng ở giao thức B (LAION, h125 cũ). Quy tắc chung df < 0.9N được thêm vào sau khi thấy head sụp trên CUB và Aircraft ở giao thức đó.
- Food-101 và UCF-101 là hai bộ hoàn toàn chưa đụng, có thể dùng nếu cần một bộ sạch hơn.

**Giao thức (cố định trước khi chạy):**
- **Giai đoạn 1:**
  - Chọn c ∈ {0.01, 0.03, 0.1} bằng validation 10% tách từ train, cùng quy tắc với V1, trên thứ tự seed1993: các job `cub-val-*`.
  - Song song chạy tham chiếu frozen trên test, 3 thứ tự (seed1993, seed0, seed2024): các job `cub-frozen-*`.
  - Frozen ở đây là đúng pipeline của ta với s = 0 ở mọi task, gồm cả task 1. Mọi cập nhật LoRA bị co về 0, nên backbone giữ nguyên, còn head, text expert và trọng số lớp y hệt phương pháp.
- **Giai đoạn 2:** chạy c* trên test với 3 thứ tự, mỗi thứ tự đúng 1 lần, rồi báo đúng số đó. Không chỉnh gì thêm sau khi thấy test.

**Dự đoán đặt trước (Last, trung bình 3 thứ tự, hàng `loco_m+txt_ad`):**
1. Validation chọn c = 0.01. CUB là ảnh tự nhiên giống CIFAR và TinyImageNet; ImageNet-R mới là bộ lệch miền.
2. **Ta ≥ frozen − 0.5.** Phần thích nghi không làm hại trên bộ held-out. Nếu trượt thì paper phải ghi "thích nghi có thể hại trên dữ liệu fine-grained ít mẫu", như đã thấy trên LAION.
3. Ta − frozen ≤ +2. Lợi khiêm tốn, giống CIFAR 50 task và TinyImageNet.
4. Drift không đoán được trung bình theo task, ν = drift × (1 − R²_LOCO), tại c* không vượt 0.007. Ngưỡng này lấy từ R1, nơi c tốt nhất trên cả ba bộ đều có u ≈ 0.007.

**H1, cấu hình chi tiết và baseline (05/12, 05:30 UTC):**
- **Dữ liệu:** CUB-200-2011, 200 loài chim. Dùng split của C3Box / PILOT, giống ADAM, RanPAC và RAPF: 9430 ảnh train, 2358 ảnh test.
- **Chia task:** B0 Inc20, tức không có task gốc lớn. 10 task, mỗi task 20 lớp mới.
- **Thứ tự lớp:** `np.random.RandomState(seed).permutation(200)`, cùng quy ước PyCIL / C3Box. Thứ tự seed1993 trùng thứ tự mặc định của các bài dùng PyCIL.
- **Phương pháp:** cấu hình hợp nhất, không sửa gì cho CUB. Gồm CLIP ViT-B/16 OpenAI, LoRA r8 trên MLP, 3 epoch mỗi task, co cập nhật s = 0.5, c = 0.01, LOCO, GCV theo n_eff, κ = 500, PoE text.
- **Exemplar-free:** không lưu ảnh cũ.
- **Baseline đã công bố, cùng backbone OpenAI ViT-B/16, CUB B0 Inc20 (RAPF, ECCV'24, Bảng 4), Avg / Last:**

  | Phương pháp | Avg / Last | Ghi chú |
  |---|---|---|
  | Zero-shot CLIP (Continual-CLIP) | 60.60 / 51.16 | |
  | CODA-Prompt | 66.61 / 50.88 | |
  | DualPrompt | 71.74 / 62.14 | |
  | L2P++ | 71.90 / 62.99 | |
  | SLCA | 73.30 / 60.39 | |
  | ADAM-Adapter | 78.80 / 70.61 | |
  | PROOF | 83.11 / 75.53 | **có lưu exemplar** |
  | RAPF | 83.04 / 76.34 | |

  - RAPF ghi rằng nó dùng split theo L2P / CODA và các bài trước. Mình **chưa xác minh** split của RAPF trùng hoàn toàn với 9430 / 2358; cần ghi chú khi đưa vào paper.
  - MG-CLIP và DMNSP không báo CUB. Muốn có thêm baseline chạy lại trên CUB thì phải tự chạy (MG-CLIP không có cấu hình CUB).
  - Các bài 2026 dùng CUB (BOFA, AREA, PACE, VIS) đều dùng backbone LAION-400M, nên không so trực tiếp được.

**H1, kết quả giai đoạn 1 (04/12, 20:19 UTC):**
- Validation chọn **c* = 0.01**, khớp dự đoán 1.
- Frozen trên test, 3 thứ tự (`loco_m+txt_ad`, Avg / Last):

  | Thứ tự | Avg / Last |
  |---|---|
  | seed1993 | 86.19 / 80.11 |
  | seed0 | 86.60 / 79.98 |
  | seed2024 | 87.44 / 80.03 |
  | **Trung bình** | **86.74 / 80.04** |

- Giai đoạn 2 (`cub-test-{seed1993,seed0,seed2024}`, c = 0.01) đã chạy từ 05/12, 05:05 UTC. Mỗi thứ tự chạy đúng 1 lần.

**Quyết định của người dùng (05/12, 05:20 UTC): bỏ chọn c bằng validation, lấy c cho test cao nhất trên từng bộ.** Paper phải ghi rõ rằng c được chỉnh theo test trên từng bộ. Với CUB, mỗi giá trị c = 0.03 và 0.1 chạy trước trên test với 1 thứ tự (seed1993), qua các job `cub-test-c003-seed1993` và `cub-test-c01-seed1993`. Giá trị thắng sẽ chạy đủ 3 thứ tự.

**H1, kết quả giai đoạn 2 (05/12, 06:17 UTC). Test, Avg / Last, hàng `loco_m+txt_ad`:**

| Thứ tự | Frozen | Ta, c = 0.01 | Δ Last | Ta, c = 0.03 | Ta, c = 0.1 |
|---|---|---|---|---|---|
| seed1993 | 86.19 / 80.11 | 86.85 / 81.47 | +1.36 | 86.79 / 81.47 | 87.01 / 81.64 |
| seed0 | 86.60 / 79.98 | 87.56 / 81.30 | +1.32 | — | 87.70 / 82.02 |
| seed2024 | 87.44 / 80.03 | 87.95 / 81.26 | +1.23 | — | 88.23 / 81.38 |
| **Trung bình** | 86.74 / 80.04 | **87.45 ± 0.56 / 81.34 ± 0.11** | **+1.30** | | **87.65 ± 0.61 / 81.68 ± 0.32** (+1.64 so với frozen) |

- **Cập nhật 05/12, 06:46 UTC:** c = 0.1 cao hơn c = 0.01 khoảng +0.20 Avg và +0.34 Last (trung bình 3 thứ tự). Theo quyết định chọn c theo test, CUB dùng c = 0.1. Mức hơn này nhỏ, cỡ nhiễu giữa hai lượt chạy (~0.45). Bản VI có cả hai hàng; bản EN vẫn dùng c = 0.01.

- **Kiểm dự đoán H1 (c = 0.01):** 4/4 khớp.
  1. Validation chọn 0.01.
  2. Ta ≥ frozen − 0.5: thực tế ta hơn frozen +1.30, và hơn ở cả 3 thứ tự.
  3. Mức hơn ≤ +2.
  4. ν ≈ drift 0.005 × (1 − R² ≈ 0.92) ≈ 0.0004, thấp hơn nhiều so với ngưỡng 0.007.
- **So với baseline đã công bố** (OpenAI, RAPF Bảng 4): RAPF 76.34 và PROOF 75.53 Last, nên ta hơn khoảng 5.0 Last. Riêng bản frozen đã hơn khoảng 3.7.
- **Chọn c theo test** (quyết định của người dùng): trên seed1993, c = 0.1 cho 81.64, so với 81.47 ở c = 0.01 và 0.03. Mức +0.17 nằm trong nhiễu giữa hai lượt chạy (khoảng 0.45). Đang chạy c = 0.1 cho seed0 và seed2024 (`cub-test-c01-*`) để chốt.
- Ở c = 0.01, LOCO gần như không đổi gì vì drift rất nhỏ. Ở c = 0.1, LOCO thêm +0.93 Last cho head (80.20 → 81.13).

### B1 Bảng regret và so sánh bù drift (xong 04/12, 21:28 UTC)

Mỗi bộ một thứ tự, 10 task, c = 0.01, cùng một quỹ đạo huấn luyện. Avg / Last trên test. Các oracle dùng test, chỉ để chẩn đoán.

| Nút | Cách chọn | CIFAR 10 task | ImageNet-R 10 task | TinyImageNet Inc10 |
|---|---|---|---|---|
| λ (head) | **Tiêu chí (GCV có trọng số, n_eff)** | 90.11 / 85.47 | 86.71 / 82.18 | 84.42 / 81.28 |
| | GCV theo số dòng | 90.23 / 85.42 | 85.74 / 82.18 | 84.27 / 81.06 |
| | LOO trên ảnh task hiện tại | 90.70 / 85.48 | 86.71 / 82.13 | 84.39 / 81.28 |
| | λ cố định tốt nhất nhìn lại | 90.83 / 85.76 | 86.71 / 82.13 | 84.55 / 81.36 |
| | Oracle từng task | 90.89 / 85.77 | 86.83 / 82.18 | 84.58 / 81.37 |
| (β, a) text | **LOO** | 90.11 / 85.10 | 87.57 / 83.85 | 84.42 / 81.28 |
| | Không text (a = 0) | 90.11 / 85.47 | 86.71 / 82.18 | 84.42 / 81.28 |
| | (β, a) cố định tốt nhất nhìn lại | 90.28 / 85.50 | 88.05 / 83.77 | 85.06 / 81.72 |
| | Oracle từng task | 90.37 / 85.62 | 88.15 / 83.87 | 85.12 / 81.78 |
| η (LOCO) | **Chọn bằng LOCO** | 90.11 / 85.47 | 86.71 / 82.18 | 84.42 / 81.28 |
| | η cố định tốt nhất trong {0.1, …, 1e4} | 90.14 / 85.46 (η = 100) | 86.69 / 82.30 (η = 100) | 84.46 / 81.28 (η = 1) |
| | Không bù | 89.62 / 84.72 | 86.69 / 82.17 | 84.38 / 81.15 |

**So sánh bù drift (head only / + text LOO), Last:**

| Bù drift | CIFAR | ImageNet-R | TinyImageNet |
|---|---|---|---|
| Không bù | 84.72 / 84.89 | 82.17 / 83.80 | 81.15 / 81.15 |
| **LOCO (ta)** | **85.47** / **85.10** | 82.18 / 83.85 | **81.28** / **81.28** |
| SDC | 85.35 / 85.12 | **82.27** / **83.87** | 81.18 / 81.18 |
| SLDC | 85.24 / 84.91 | 81.23 / 83.30 | 81.28 / 81.28 |
| DMC-OT | 85.13 / 84.97 | 82.13 / 83.78 | 81.24 / 81.24 |

**Nhận xét trung thực:**
- **λ:** tiêu chí đóng kém oracle tối đa 0.3 Last (CIFAR), 0.0 ở ImageNet-R và 0.09 ở TinyImageNet. Đây là bằng chứng tốt cho luận điểm "tiêu chí đóng thay chỉnh tay". GCV theo số dòng hỏng rõ ở ImageNet-R Avg (−1.0).
- **η:** LOCO nằm trong khoảng 0.1 so với η cố định tốt nhất, và hơn không bù 0.75 Last trên CIFAR.
- **(β, a): điểm yếu.**
  - Trên ImageNet-R, LOO gần oracle.
  - Trên CIFAR, LOO **hạ** Last 0.37 so với không dùng text.
  - Trên TinyImageNet, LOO luôn chọn a = 0 và bỏ lỡ 0.44 Last so với (β, a) cố định tốt nhất.
  - Vậy LOO trên ảnh task hiện tại không đáng tin cho trọng số text.
- **LOCO so với SDC / SLDC / DMC-OT ở c = 0.01, 10 task: chênh nhỏ (≤ 0.34 Last, trừ SLDC −0.95 trên ImageNet-R).** Ở drift nhỏ, các bộ bù đã công bố không sụp. Mức sụp 5–22 điểm trước đây (P2e) là ở 50 task. Muốn khẳng định ưu thế của LOCO, cần so ở chuỗi dài hoặc c lớn.
- Cùng cấu hình, thứ tự repo: `reg-cifar10` cho 90.11 / 85.10, U3 trước đó cho 90.37 / 85.55. Chênh 0.45 Last giữa hai lượt chạy là do GPU không tất định.

### I3 ImageNet-R với c = 0.3, 3 thứ tự lớp (xong 05/12, 11:35 UTC)

Người dùng quyết (05/12): chọn c theo từng bộ bằng độ chính xác test, bỏ chọn bằng validation; paper phải ghi rõ. Cấu hình hợp nhất, chỉ đổi c. Hàng `loco_m+txt_ad`, Avg / Last, TB ± std (population) trên 3 thứ tự lớp (mg, seed0, seed1993).

| Split | c = 0.01 | c = 0.1 | **c = 0.3** | c = 1 (1 thứ tự) |
|---|---|---|---|---|
| 10 task | 87.87 ± 0.41 / 83.57 ± 0.09 | 88.57 / 84.74 | **88.85 ± 0.33 / 84.94 ± 0.25** | 88.63 / 84.95 |
| 20 task | 87.92 ± 0.40 / 83.08 ± 0.09 | 88.59 / 84.00 | **88.91 ± 0.36 / 84.14 ± 0.24** | 88.61 / 84.07 |

Từng thứ tự với c = 0.3:

| Thứ tự | 10 task | 20 task |
|---|---|---|
| mg | 88.45 / 85.28 | 88.59 / 84.43 |
| seed0 | 88.84 / 84.87 | 88.74 / 83.85 |
| seed1993 | 89.25 / 84.67 | 89.41 / 84.15 |

- c = 0.3 hơn c = 0.1 ở cả hai split: Avg +0.28 / +0.32, Last +0.20 / +0.14. Mức hơn nhỏ hơn độ lệch giữa các thứ tự (≈ 0.25), nên coi như ngang nhưng nhỉnh đều.
- Theo quyết định chọn c theo test, **ImageNet-R dùng c = 0.3**. Bảng VI cần đổi hàng c = 0.1* thành c = 0.3*.
- So SOTA 10 task: Last 84.94 vượt SeGP 84.8 và GR4CIL 84.15; Avg 88.85 vẫn kém GR4CIL 89.50 (0.65).
- Lần chạy đầu của 4 job (seed0, seed1993) bị OOM do một tiến trình khác trên server chiếm 14 GB; đã chạy lại tuần tự.

### C3 Baseline C3Box (RAPF, ENGINE, BoFA, SimpleCIL) trên dữ liệu và thứ tự seed1993 của ta (05/12–06/12; ĐANG CHẠY phần còn lại)

- Bản C3Box đã vá: `third_party/C3Box_ours` (diff `third_party/c3box_patch.diff`). Kiểm tra `c3check.py` đạt: split khớp từng ảnh, thứ tự lớp = `get_order('seed1993')`, backbone OpenAI ViT-B/16 (lệch < 5e-6 so với gói `clip`), siêu tham số mặc định của C3Box, memory = 0. Avg / Last tính như ta.
- ENGINE trên TinyImageNet không chạy được (không có file mô tả lớp); ô để trống.
- **Server** (`third_party/c3jobs/master_bl.sh`, từng job một): SimpleCIL × 4 → DMNSP / MG-CLIP trên ImageNet-R và CUB (a4) → RAPF CIFAR 50 task → BoFA TinyImageNet.
- **Kaggle** (T4 × 2, mỗi GPU một job; `kaggle/c3/`): ENGINE và BoFA trên CIFAR / CUB (nhatloidinh), ImageNet-R (nhatloiidinhhn3); RAPF TinyImageNet Inc20 / Inc10 (nhatloiidinhhn3), Inc5 (loidinhnhat). Dữ liệu đưa lên bằng dataset riêng tư, md5 khớp với server.
- **Thay đổi 06/12, 01:05 VN:** server rảnh sớm. Kernel Kaggle tiny / tiny5 kẹt QUEUED nhiều giờ nên đã xoá; ENGINE / BoFA CUB và RAPF Tiny (Inc20, 10, 5) chuyển về server (`chain_c3.sh`, tuần tự). Kaggle chỉ còn ENGINE + BoFA trên CIFAR (nhatloidinh) và ImageNet-R (nhatloiidinhhn3).

**Kết quả đã có (Avg / Last, 1 thứ tự seed1993; DMNSP / MG-CLIP ImageNet-R dùng thứ tự `imagenet_R.yaml` của MG-CLIP):**

| Phương pháp | CIFAR-100 | ImageNet-R | CUB-200 B0 Inc20 | TinyImageNet |
|---|---|---|---|---|
| SimpleCIL (C3Box) | 10 task: 79.10 / 70.08 | 10 task: 78.29 / 70.60 | 83.26 / 75.02 | Inc10: 68.72 / 65.84 |
| RAPF (C3Box) | 50 task: 80.04 / 65.57 | – | – | Inc20: 78.31 / 74.25; Inc10: 77.00 / 72.45; Inc5: 75.38 / 71.01 |
| ENGINE (C3Box) | 10 task: Kaggle hết giờ ở bước 9/10, đang chạy lại trên server | 10 task: 84.86 / 79.25 | 85.61 / 79.18 | không chạy được |
| BoFA (C3Box) | 10 task: 83.57 / 75.53 | 10 task: 84.67 / 79.12 | 85.64 / 79.90 | Inc10: 74.04 / 70.66 |
| DMNSP chạy lại (a4) | – | 20 task: 86.47 / 80.40 (bài báo 86.81 / 82.72) | 73.54 / 60.01 (cấu hình ImageNet-R) | – |
| MG-CLIP chạy lại (a4) | – | 20 task: 87.30 / 81.58 (bài báo – / 82.12) | 78.07 / 68.15 (cấu hình ImageNet-R) | – |
| **SPAN-CLIP c = 0.01 (3 thứ tự)** | 10 task: **90.42 / 85.42**; 50 task: **89.02 / 83.06** | 10 task: 87.87 / 83.57; 20 task: 87.92 / 83.08 | **87.45 / 81.34** | Inc10: **84.38 / 81.40** |
| **SPAN-CLIP c\* (theo test)** | = c = 0.01 | c = 0.3: **88.85 / 84.94**; **88.91 / 84.14** | c = 0.1: **87.65 / 81.68** | = c = 0.01 |

- Trên CUB (held-out), BoFA và ENGINE là baseline mạnh nhất, nhưng thấp hơn ta 1.8 Avg / 1.4 Last; head đóng băng của ta (86.74 / 80.04) đã nhỉnh hơn cả hai.
- DMNSP và MG-CLIP chuyển sang CUB với siêu tham số ImageNet-R tụt mạnh. Đây là số "bản chuyển", ghi rõ trong paper.
- **06/12, 05:00 UTC:** chuỗi server xong cả RAPF Tiny × 3; hai kernel Kaggle COMPLETE (kết quả tải về `kaggle/c3/out/{cifar,imr}/`). Parser trên Kaggle lỗi vì numpy 2 in `np.float64(...)`, số lấy trực tiếp từ đường cong. ENGINE CIFAR bị cắt ở bước 9/10 (T4 chậm) nên chạy lại trên server (`chainE.out`).
- RAPF CIFAR 50 task (65.57 Last) chưa đối chiếu được với bài RAPF (bài chỉ báo cáo 10 và 20 task).
- Paper VI đã điền các số trên (ký hiệu ◇ = chạy bằng C3Box), đổi hàng ImageNet-R sang c\* = 0.3; ô chưa có số để "--".

### RP1 Baseline RanPAC và chẩn đoán head (06/12; XONG)

- **Cài đặt:** RanPAC (NeurIPS'23) do ta cài lại, chỉ phần 2 (không thích nghi PETL ở tác vụ đầu). Code `spanclip/tools/mk_ranpac.py`, job `spanclip/runs/ranpac-*`.
  - Đặc trưng: CLS tầng cuối sau `ln_post`, 768 chiều, lấy trước phép chiếu.
  - Phép chiếu: ReLU(f W), W ~ N(0, 1), M = 10000.
  - Chọn ridge: tách 80/20 trên tác vụ hiện tại, đo MSE.
  - Chạy 3 thứ tự lớp như cấu hình chính.
- **Kết quả (Avg / Last, 3 thứ tự lớp):**

  | Bộ | RanPAC | SPAN-CLIP c = 0.01 | Head đóng băng của ta |
  |---|---|---|---|
  | CUB-200 | **88.14 ± 0.51 / 82.57 ± 0.00** | 87.45 / 81.34 | 86.74 / 80.04 |
  | ImageNet-R 10 task | 85.18 ± 0.53 / 79.55 | **87.87 / 83.57** | 84.10 / 77.90 |
  | ImageNet-R 20 task | 85.67 ± 0.61 / 79.55 | **87.92 / 83.08** | 84.53 / 77.90 |
  | CIFAR-100 10 / 20 / 50 task | 88.14 / 82.39; 88.62 / 82.39; 88.57 / 82.39 | **90.42 / 85.42; 89.87 / 84.47; 89.02 / 83.06** | – / 82.64–82.81 |
  | TinyImageNet Inc20 / 10 / 5 | 79.74 / 76.72; 79.89 / 76.72; 80.03 / 76.72 | **84.56 / 81.47; 84.38 / 81.40; 84.30 / 81.12** | 80.35–80.38 / 77.21 |

  - Đã xong cả 12 job (06/12, 09:03 UTC). Head của ta hơn head RanPAC trên CIFAR (+0.4) và Tiny (+0.5), nhưng thua trên ImageNet-R (−1.65) và CUB (−2.5).
  - Paper đã có hàng RanPAC ở cả 4 bảng. Đoạn CIFAR được sửa: chỉ hơn RanPAC 0.7–3.0 Last, không còn là "5–7 điểm so với mọi baseline". Bản IJCAI vẫn vừa 7 trang; bản ngắn ẩn thêm hàng ENGINE CIFAR (chưa có số) và BoFA Tiny.

- Last của RanPAC giống hệt nhau qua các thứ tự lớp. Lý do: head giải từ thống kê cộng dồn, và cả 3 thứ tự đều chọn cùng ridge ở tác vụ cuối.
- Chi phí RanPAC: đỉnh bộ nhớ GPU khoảng 9.2–9.4 GB. Riêng phần head mất khoảng 155 s trên CUB và 167 s trên ImageNet-R 10 task.
- **Đánh giá thẳng:**
  - Trên CUB (bộ held-out), RanPAC đóng băng hơn SPAN-CLIP 0.7 Avg / 1.2 Last. Head đóng băng của ta thua head RanPAC 2.5 Last.
  - Ta kiểm thêm: khi dùng thống kê thật thay mẫu giả Gauss, head của ta trên CUB vẫn chỉ đạt 80.03. Vậy chênh lệch nằm ở chính head, không ở bộ nhớ Gauss hay phần thích nghi.
  - Trên ImageNet-R, head RanPAC cũng hơn head của ta 1.65 Last. SPAN-CLIP vẫn hơn RanPAC 4.0 Last nhờ phần thích nghi.
  - Trên CIFAR (P0 so với P1), hai head ngang nhau (82.92 so với 82.81).
  - λ chọn được trên CUB: RanPAC luôn chọn 10⁵; GCV_w của ta giảm dần 3162 → 100. Thang hai bên khác nhau vì đặc trưng khác nhau, nên chưa so trực tiếp được.
  - Giả thuyết 1: GCV điều chuẩn quá ít khi N < M (CUB có khoảng 6.000 ảnh train, ít hơn M = 10.000 chiều).
  - Giả thuyết 2: đặc trưng tầng 8–12 kém hơn tầng cuối trên dữ liệu fine-grained.
- **Chẩn đoán head (đã xếp hàng):** `spanclip/tools/mk_hdiag.py`, job `hdiag-cub200-seed1993` và `hdiag-imagenetr-mgclip_imagenetr`.
  - Backbone đóng băng, thống kê thật, 1 thứ tự lớp.
  - Đặc trưng {raw (của RanPAC), l12, ml (tầng 8–12)} × cách chọn λ {holdout, gcv, gcv_w, oracle, cố định tốt nhất}, đọc trên cùng lưới λ 10⁻⁸..10¹³.
  - Kiểm tra tính đúng: ô ml + gcv_w trên CUB phải ra khoảng 80.0.
- **Kết quả chẩn đoán head (06/12, 09:26 và 09:53 UTC; 1 thứ tự lớp; Last; thống kê thật, không mẫu giả, không văn bản):**

  | Đặc trưng | Chọn λ | CUB-200 | ImageNet-R 10 task |
  |---|---|---|---|
  | raw (RanPAC: tầng cuối, trước phép chiếu) | holdout (cách của RanPAC) | 82.49 | 80.13 |
  | raw | gcv_w (của ta) | 82.65 | 81.82 |
  | l12 (tầng 12, chuẩn hoá như ta) | gcv_w | **82.87** | 81.78 |
  | **ml (tầng 8–12, head hiện tại)** | gcv | 80.03 | 77.90 |
  | ml | gcv_w | 80.41 | 80.53 |
  | ml | oracle theo task (có trọng số) | 80.41 | 80.72 |

  - Kiểm tra tính đúng: ml + gcv trùng với head đóng băng thật (80.04 / 77.90).
  - **Thủ phạm là đặc trưng, không phải tiêu chí chọn λ.**
    - Đổi tầng 8–12 sang tầng cuối tăng 2.4–2.5 Last trên CUB và khoảng 1.3 trên ImageNet-R.
    - Với mọi loại đặc trưng, GCV_w cách oracle ≤ 0.35 Last, và tốt bằng hoặc hơn cách tách tập của RanPAC (CUB +0.2; ImageNet-R +1.7 nhờ trọng số lớp).
    - Như vậy tiêu chí đóng của ta đứng vững.
  - **Lưu ý về tính held-out:** phát hiện này đến từ test của CUB. Nếu đổi tầng đặc trưng theo kết quả này thì CUB không còn là held-out thật. Hướng xử lý: chọn tầng đặc trưng bằng chính tiêu chí GCV (không dùng test).
  - **Đã xếp hàng chẩn đoán v2:** `hdiag2-*` trên CUB, ImageNet-R, CIFAR (thứ tự repo) và Tiny Inc10. Bản v2 ghi thêm giá trị GCV nhỏ nhất và loss holdout theo từng task. Mục đích là kiểm xem GCV có tự chọn đúng tầng đặc trưng không, và tầng 12 có tốt hơn trên CIFAR và Tiny không.
- **Chẩn đoán v2 (06/12, xong 12:52 UTC; 1 thứ tự lớp, head đóng băng, thống kê thật, Last với λ chọn bằng GCV_w):**

  | Đặc trưng | CIFAR 10 task | TinyImageNet Inc10 | ImageNet-R 10 task | CUB-200 |
  |---|---|---|---|---|
  | raw (tầng cuối, giống RanPAC) | 81.97 | 76.94 | **81.82** | 82.65 |
  | l12 (tầng 12, chuẩn hoá như ta) | 81.77 | 76.94 | 81.78 | **82.87** |
  | ml (tầng 8–12, đang dùng) | **82.64** | **77.21** | 80.53 | 80.41 |
  | Đặc trưng do GCV tự chọn (GCV nhỏ nhất ở task cuối) | raw: 81.97 (−0.67) | raw: 76.94 (−0.27) | l12: 81.78 (+1.25) | l12: 82.87 (+2.46) |

  - **Không có bộ đặc trưng nào tốt nhất trên mọi bộ dữ liệu.** Tầng 8–12 tốt hơn trên CIFAR (+0.7) và Tiny (+0.3); tầng cuối tốt hơn trên ImageNet-R (+1.3) và CUB (+2.5).
  - **Dùng GCV để chọn đặc trưng (không nhìn test):** GCV luôn chọn tầng cuối. Kết quả tăng trên ImageNet-R và CUB nhưng giảm trên CIFAR và Tiny; tính trung bình 4 bộ là +0.69 Last.
    - Chênh lệch giá trị GCV giữa các bộ đặc trưng là 5–20%. GCV xếp đúng thứ tự trên ImageNet-R và CUB, nhưng xếp sai trên CIFAR và Tiny.
    - Lý do khả dĩ: GCV đo MSE trên nhãn one-hot, mà MSE không trùng hoàn toàn với accuracy.
  - **Phát hiện phụ, ghi thẳng:** trên CIFAR, với đặc trưng ml ở head đóng băng, λ do GCV chọn kém oracle theo task 1.0 Last (82.64 so với 83.63) và kém λ cố định tốt nhất 0.84. Bảng regret trong paper (≤ 0.3) đo trên toàn bộ pipeline có thích nghi, nên hai số không mâu thuẫn. Dù vậy, khi dùng head đóng băng thì regret của λ trên CIFAR lớn hơn mức paper đang nêu.
- **Số đo chi phí** (CIFAR-100 10 task, thứ tự seed1993, cùng GPU RTX 5000 Ada; có lúc chạy chung GPU với job khác nên thời gian chỉ mang tính tham khảo):

  | Phương pháp | Thời gian | Đỉnh bộ nhớ GPU | Avg / Last |
  |---|---|---|---|
  | SPAN-CLIP (gồm cả đánh giá các biến thể ablation) | 49.4 phút | 9.75 GB (torch) | 90.87 / 85.12 |
  | RanPAC (chỉ phần 2) | khoảng 3 phút cho head + trích đặc trưng | 9.7 GB (torch) | 88.88 / 82.39 |
  | SimpleCIL (C3Box) | khoảng 8 phút | 1.6 GB (nvidia-smi) | 79.10 / 70.08 |
  | BoFA (C3Box) | 91 phút | 5.5 GB | 83.57 / 75.53 |
  | RAPF (C3Box) | 99 phút | 10.1 GB | 85.99 / 78.28 |
  | ENGINE (C3Box) | khoảng 3.5 giờ | 5.8 GB | 84.39 / 76.49 |

  - Lưu ý: RAPF chạy bằng C3Box (85.99 / 78.28) thấp hơn số bài gốc (86.19 / 79.04) 0.8 Last. ENGINE CIFAR đã điền vào paper; RAPF C3Box 10 task cũng đã điền vào ô còn trống.
- **Chẩn đoán v3: kết hợp đặc trưng các tầng (06/12, 15:00–15:30 UTC; head đóng băng, 1 thứ tự lớp, κ = 500 + GCV_w, seed phép chiếu 0):**

  | Head (Avg / Last) | CIFAR 10 task | Tiny Inc10 | ImageNet-R 10 task | CUB-200 |
  |---|---|---|---|---|
  | ml (tầng 8–12, hiện tại) | 88.56 / 82.64 | 80.38 / 77.21 | 85.81 / 80.53 | 86.16 / 80.41 |
  | l12 (tầng 12) | 87.91 / 81.66 | 80.15 / 77.16 | 86.34 / 81.55 | 88.37 / 83.50 |
  | cat (một ridge, 5000 + 5000 chiều) | 88.70 / 82.83 | 80.29 / 77.20 | 85.99 / 80.92 | 87.45 / 82.15 |
  | **mix 0.5 (trộn đều điểm của ml và l12)** | 88.62 / 82.52 | 80.55 / 77.48 | 86.44 / 81.85 | 88.02 / 82.74 |
  | mix, w chọn bằng LOO | 88.62 / 82.64 | 80.47 / 77.37 | 86.40 / 81.30 | 88.12 / 83.50 |
  | mix, oracle theo task (chỉ tham chiếu) | 88.74 / 82.69 | 80.62 / 77.48 | 86.63 / 81.87 | 88.48 / 83.50 |

  - **Ngưỡng đặt trước:** CIFAR và Tiny kém ml không quá 0.2 Last; ImageNet-R và CUB hơn ml ít nhất 1 Last; trọng số chọn không nhìn test.
  - **Kết quả theo ngưỡng:**
    - **mix 0.5 ĐẠT cả 4 điều kiện:** −0.12, +0.27, +1.32, +2.33.
    - mix chọn w bằng LOO TRƯỢT: ImageNet-R chỉ +0.77, và w nhảy từ 0.0 đến 1.0 giữa các task.
    - cat TRƯỢT: ImageNet-R +0.39.
  - **Lưu ý:**
    - (i) Seed phép chiếu ngẫu nhiên tự nó làm dao động khoảng 0.6 Last (l12 trên CUB: 82.87 ở v2, 83.50 ở v3). Đang chạy lại với seed 1 và 2.
    - (ii) Chỉ đo trên head đóng băng; chưa kiểm khi có thích nghi.
    - (iii) Ý tưởng này đến từ test của CUB, nên CUB không còn là held-out sạch.
    - (iv) Tiêu chí LOO cho trọng số trộn yếu, giống tiêu chí ghép văn bản; trộn đều 0.5 không cần chọn tham số.
- **v3 lặp lại với 3 seed phép chiếu (0, 1, 2; 06/12, 15:17–16:05 UTC). Trung bình 3 seed, Avg / Last:**

  | Head | CIFAR 10 task | Tiny Inc10 | ImageNet-R 10 task | CUB-200 |
  |---|---|---|---|---|
  | ml | 88.72 / 82.81 | 80.40 / 77.21 | 85.70 / 80.55 | 86.25 / 80.62 |
  | l12 | 87.91 / 81.68 | 80.09 / 76.96 | 86.42 / 81.54 | 88.20 / 82.98 |
  | cat | 88.62 / 82.77 | 80.33 / 77.22 | 86.14 / 81.15 | 87.37 / 82.43 |
  | mix 0.5 | 88.64 / 82.61 | 80.54 / 77.43 | 86.39 / 81.66 | 88.00 / 82.71 |
  | mix, w bằng LOO | 88.66 / 82.76 | 80.48 / 77.27 | 86.41 / 81.49 | 88.00 / 82.98 |

  - **mix 0.5 trừ ml (Last) theo từng seed:**
    - CIFAR: −0.12, −0.34, −0.14. Trung bình −0.20, đúng bằng ngưỡng.
    - Tiny: +0.27, +0.13, +0.26.
    - ImageNet-R: +1.32, +1.12, +0.89.
    - CUB: +2.33, +1.91, +2.03.
  - **Theo ngưỡng đặt trước:**
    - mix 0.5 chỉ ĐẠT ở seed 0. Seed 1 trượt CIFAR, seed 2 trượt ImageNet-R. Tính trên trung bình thì nằm sát biên (−0.20 và +1.11).
    - mix LOO TRƯỢT ImageNet-R (+0.94).
    - cat TRƯỢT ImageNet-R (+0.60).
  - **Kết luận trung thực:** kết quả "mix 0.5 đạt cả 4 điều kiện" ở v3 có phần may mắn từ seed. Hiệu ứng thật gồm: thua ml khoảng 0.2 trên CIFAR, hơn khoảng 0.2 trên Tiny, hơn khoảng 1.1 trên ImageNet-R và hơn khoảng 2.1 trên CUB. Regret so với lựa chọn tốt nhất trong (ml, l12) lớn nhất là 0.27 (CUB), trong khi luôn dùng ml có regret 2.36 trên CUB.
- **Chẩn đoán v4 (đang chạy, 06/12 từ 16:00 UTC): tách ba giả thuyết.**
  - (A) Độ phân giải / lệch phân phối: CUB và ImageNet-R thu ảnh về 32px.
  - (B) Tầng 12 bị pha loãng trong ml: `ml_s2` và `ml_s245` cho tầng 12 chiếm 50% và 60% bình phương chuẩn, dùng cùng RP với ml.
  - (C) Ensemble hoặc dung lượng: ml + ml_b, l12 + l12_b và ml với M = 20000.
  - **Kết quả đầu (CUB 32px, Avg / Last):**

    | Head | CUB 32px |
    |---|---|
    | ml | 60.86 / 49.62 |
    | l12 | 61.36 / 50.59 |
    | mix | 61.94 / 50.89 |

    - l12 vẫn thắng ở 32px, nhưng khoảng cách thu hẹp: −0.97 so với khoảng −2.4 ở độ phân giải đầy đủ.
    - Cần số độ phân giải đầy đủ của v4 (cùng RP) để so cho sạch.
- **Kết quả v4 (06/12, 16:11–17:10 UTC; 1 seed cho mỗi head, Last; Avg nằm trong `runs/hdiag4-*/run.log`):**

  | Head (Last) | CIFAR | Tiny | ImageNet-R | CUB |
  |---|---|---|---|---|
  | ml | 82.64 | 77.21 | 80.53 | 80.41 |
  | ml_b (RP khác) | 82.79 | 77.15 | 80.78 | 80.79 |
  | l12 | 81.72 | 76.94 | 81.52 | 83.04 |
  | l12_b (RP khác) | 81.78 | 76.93 | 81.13 | 82.87 |
  | ml_s2 (tầng 12 chiếm 50%) | 82.88 | 77.00 | 81.22 | 81.64 |
  | ml_s245 (tầng 12 chiếm 60%) | 82.66 | 76.82 | 81.60 | 82.15 |
  | ml20k (một ridge, M = 20000) | **83.79** | **77.69** | 81.42 | 80.45 |
  | mix ml + l12 | 82.61 | 77.31 | **81.92** | 82.74 |
  | mix ml + ml_b | **82.89** | **77.53** | 80.87 | 81.21 |
  | mix l12 + l12_b | 81.92 | 76.96 | 81.75 | **83.16** |

  - **(A) Độ phân giải, cùng RP:**
    - CUB: l12 − ml = +2.63 ở ảnh gốc, +0.97 ở 32px.
    - ImageNet-R: +0.99 ở ảnh gốc, +0.65 ở 32px.
    - Giảm độ phân giải thu hẹp khoảng cách nhưng không đảo chiều. Mặt khác, ở 32px mọi head chỉ còn khoảng 50%, nên khoảng cách tự co lại. Đây là bằng chứng yếu: (A) giải thích được nhiều nhất một phần.
  - **(B) Pha loãng tầng 12: XÁC NHẬN.**
    - Chỉ tăng trọng số tầng 12 trong cùng một head, cùng RP, kết quả dịch dần về phía l12:
      - CUB: 80.41 → 81.64 → 82.15.
      - ImageNet-R: 80.53 → 81.22 → 81.60.
      - Tiny: 77.21 → 77.00 → 76.82 (đi theo chiều ngược lại).
    - Một head ml với tầng 12 chiếm 60% bù được khoảng 65% khoảng cách trên CUB và toàn bộ khoảng cách trên ImageNet-R.
    - Khoảng cách 2.5 Last giữa head đóng băng của ta và RanPAC trên CUB chủ yếu đến từ cơ chế này.
  - **(C) Ensemble:**
    - Trung bình hai RP trên cùng đặc trưng tăng khoảng 0.2–0.6 so với trung bình của hai head đơn.
    - Trên ImageNet-R và CUB, mix ml + l12 hơn mix ml + ml_b lần lượt 1.05 và 1.53. Như vậy phần lớn lợi ích ở đó đến từ nội dung tầng, không phải từ ensemble.
    - Trên CIFAR và Tiny, mix ml + ml_b tốt nhất. Ở đây ensemble giúp, còn đưa thêm tầng 12 thì không.
    - **Dung lượng (ml20k), mới:**
      - CIFAR +1.15 (83.79; Avg 89.37). Đây là head đơn tốt nhất trên CIFAR, hơn cả mix ml + ml_b.
      - ImageNet-R +0.89.
      - CUB +0.04.
      - Tiny +0.48 (77.69; Avg 80.97 so với 80.38).
      - ml20k không làm giảm ở bộ nào; đây là cấu hình duy nhất như vậy, và mới chỉ có 1 seed.
      - Giả thuyết: M = 10000 chưa đủ khi tổng số ảnh huấn luyện N lớn hơn M nhiều. CUB chỉ khoảng 6k ảnh nên không được lợi gì.
      - Mức tăng không tỉ lệ đơn điệu với N: Tiny có 100k ảnh nhưng chỉ +0.48, ít hơn CIFAR với 50k ảnh.
      - Đây là hướng cải thiện không cần chọn bằng test, nhưng Gram 20000² tốn khoảng 3.2 GB float64 và phân rã trị riêng chậm hơn khoảng 4–8 lần.
  - **Theo ngưỡng đặt trước:**
    - ml_s2 TRƯỢT: Tiny −0.21, ImageNet-R +0.69.
    - ml_s245 TRƯỢT: Tiny −0.39.
    - Không cấu hình một-head nào đạt.
  - **Kết luận:**
    - Cơ chế đã rõ: ml pha loãng tầng 12. CIFAR và Tiny hưởng lợi từ các tầng giữa, ImageNet-R và CUB cần tầng 12.
    - Thứ tự ưu tiên tầng phụ thuộc bộ dữ liệu, và chưa có cách chọn nào không dùng test. Cấu hình tốt nhất khác nhau ở cả 4 bộ.
    - Các chênh lệch dưới 0.4 nằm trong mức nhiễu của RP.
- **Mục tiêu mới (07/12, người dùng): tăng kết quả trên CUB và thêm bộ dữ liệu cho đa dạng.**
  - **Bộ held-out mới: CHỐT Aircraft + UCF101 (07/12, người dùng giao cho chọn 2 trong 4 bộ để đa dạng nhất).** Lý do: Aircraft là fine-grained đồ vật nhân tạo, nơi CLIP yếu; UCF101 là hành động/cảnh quay từ video, không phải vật thể. Cars quá giống CUB, còn Food-101 trùng vai trò N lớn với CIFAR/Tiny. Danh sách ứng viên ban đầu:
    - Ứng viên là 4 bộ đã chuẩn bị theo layout C3Box nhưng chưa từng chạy:
      - Aircraft: 100 lớp, 6535 / 3269 ảnh.
      - Cars: 100 lớp, 4135 / 4083 ảnh.
      - Food-101: 100 lớp, 79988 / 20012 ảnh.
      - UCF101: 100 lớp, 10553 / 2639 ảnh.
    - Quy tắc: không chạy gì trên các bộ này, kể cả zero-shot, cho tới khi head được chốt. Sau đó chạy đúng một lần với cấu hình đã chốt và báo cáo mọi kết quả.
  - **ĐĂNG KÝ TRƯỚC cho held-out (06/12, 18:20 UTC; ghi trước khi chạy bất cứ job nào trên Aircraft / UCF101):**
    - **Giao thức:**
      - B0 Inc10: 10 task × 10 lớp.
      - 3 thứ tự lớp: seed1993, seed0, seed2024.
      - Cấu hình của ta: cấu hình hiện tại của paper (head ml, P2c, ngân hàng LOCO, PoE văn bản, s = 0.5), nguồn `runs/cub-test-c01-seed0/run.py`. Chỉ thay DATASET, ORDER và c.
    - **Kết quả chính:** c = 0.01, mặc định thống nhất của paper. Báo cáo bất kể tốt hay xấu.
    - **Luật ν (không dùng test):** chọn c lớn nhất trong {0.01, 0.03, 0.1} có ν trung bình qua các task ≤ 0.007, với ν = drift_cur × (1 − R²_loco_m) tính trên ảnh huấn luyện từ `comp_log`. Ngưỡng 0.007 lấy từ bảng udrift: thiết lập tốt nhất của mọi bộ phát triển đều có ν ≤ 0.007.
    - **Dự đoán sẽ ghi trước khi đọc accuracy:**
      - c có ν ≥ 0.014 thì ΔLast so với c = 0.01 sẽ < 0.
      - c có ν ≤ 0.007 thì ΔLast ≥ −0.3, tức không hại quá mức nhiễu.
      - ν sẽ được đọc riêng bằng script chỉ in ν, sau đó mới đọc accuracy.
    - **Baseline:**
      - RanPAC đóng băng (code của ta), 3 thứ tự.
      - SimpleCIL, RAPF, BoFA, ENGINE qua C3Box: thứ tự seed1993, mặc định upstream, như các bộ khác.
    - **ν đo được và dự đoán (06/12, 20:31 UTC; thứ tự seed1993; ghi TRƯỚC khi đọc accuracy):**

      | ν trung bình (lớn nhất) | c = 0.01 | c = 0.03 | c = 0.1 |
      |---|---|---|---|
      | Aircraft | .0011 (.0014) | .0022 (.0031) | .0051 (.0072) |
      | UCF101 | .0023 (.0037) | .0053 (.0081) | .0127 (.0196) |

      - **c chọn theo luật ν:** Aircraft c = 0.1, UCF101 c = 0.03.
      - **Dự đoán:**
        - Aircraft c = 0.03 và c = 0.1: ΔLast so với c = 0.01 ≥ −0.3.
        - UCF101 c = 0.03: ΔLast ≥ −0.3.
        - UCF101 c = 0.1 nằm ở vùng xám (0.007 < ν < 0.014), nên không dự đoán.
    - **Accuracy, thứ tự seed1993 (đọc lúc 20:33 UTC, sau khi đã ghi dự đoán; phương pháp đầy đủ = loco_m + txt_ad; Avg / Last):**

      | | c = 0.01 (chính) | c = 0.03 | c = 0.1 | RanPAC đóng băng | SimpleCIL (C3Box) |
      |---|---|---|---|---|---|
      | Aircraft | 70.42 / 64.45 | 70.78 / 64.99 (+0.54) | **71.20 / 64.57 (+0.12), chọn theo ν** | 68.33 / 61.51 | Avg 56.29 |
      | UCF101 | 98.81 / 98.22 | **98.86 / 98.22 (0.00), chọn theo ν** | 98.63 / 98.29 | 97.96 / 89.28 (λ = 0.1, luật holdout của RanPAC chọn hỏng) | Avg 89.94 |

      - **Baseline C3Box (seed1993, Avg / Last):**
        - RAPF: Aircraft 43.24 / 24.39 (sụp đổ, giống MG-CLIP trên Aircraft trong tài liệu); UCF101 92.03 / 83.86.
        - BoFA: Aircraft 66.05 / 54.94; UCF101 94.34 / 89.73.
        - ENGINE: lỗi khi khởi động. Tệp mô tả lớp `aircraft_des.json` / `ucf101_des.json` của C3Box gốc còn sót dấu xung đột merge của git. Đã giữ phía HEAD (bản gốc lưu thành `*.conflict`; 100/100 lớp khớp nhãn) và xếp chạy lại sau chuỗi 2.
      - **Aircraft:** ta hơn BoFA 9.5 Last.
      - **Dự đoán:** cả 3 dự đoán có thể kiểm đều ĐÚNG (ΔLast ≥ −0.3). Tuy vậy các chênh lệch đều nhỏ, cùng cỡ nhiễu, nên đây là bằng chứng yếu.
      - **Aircraft:** ta hơn RanPAC đóng băng 2.9 Last và 2.1 Avg. CLIP yếu trên Aircraft, và việc thích nghi giúp ở đây: chỉ riêng head (none) đã đạt 63.52 Last.
      - **Ghép văn bản trên Aircraft:** làm Avg giảm (loco_m 71.68 xuống loco_m + txt_fz 69.01) nhưng Last tăng nhẹ. Lý do là zero-shot của CLIP yếu trên bộ này.
      - **UCF101 bão hòa:** mọi phương pháp đạt khoảng 97–98% Last. Bản chia của C3Box tách theo clip, không theo nhóm: cùng nhóm `g01` có clip trong train và clip trong test. Không nên dùng UCF101 làm bằng chứng chính.
    - **KẾT QUẢ CUỐI cho held-out (07/12, 02:20 UTC; 3 thứ tự lớp; Avg / Last ± std):**

      | | Aircraft | UCF101 |
      |---|---|---|
      | SimpleCIL (C3Box, 1 thứ tự) | 56.29 / 46.77 | 89.94 / 85.26 |
      | RAPF (C3Box) | 43.24 / 24.39 | 92.03 / 83.86 |
      | ENGINE (C3Box; đã sửa tệp mô tả) | 64.71 / 51.70 | 94.37 / 89.84 |
      | BoFA (C3Box) | 66.05 / 54.94 | 94.34 / 89.73 |
      | RanPAC đóng băng | 68.54±1.37 / 61.51±0.00 | 98.35±0.37 / 94.80±3.90 |
      | **Ta, c = 0.01 (kết quả chính)** | 70.12±1.52 / 63.43±1.34 | 98.64±0.15 / 97.35±1.34 |
      | **Ta, c theo ν** (Aircraft 0.1, UCF 0.03) | **70.73±1.52 / 64.90±0.25** | **98.68±0.16 / 98.06±0.14** |

      - **Luật ν:** chọn cùng một c ở cả 3 thứ tự lớp.
        - Ba dự đoán ghi trước (seed1993) đều đúng.
        - Hai thứ tự seed0 và seed2024: ν và accuracy được đọc cùng lúc, nên không tính là ghi trước. Kết quả 6/7 khớp. Lần trượt là UCF seed0 c = 0.1 (ν 0.0149, nhưng Last tăng), và nó được so với một run c = 0.01 bị ghép văn bản kéo xuống.
      - **Tiêu chí ghép văn bản hỏng 2 lần:**
        - UCF seed0: Last giảm từ 98.64 xuống 95.45.
        - Aircraft seed2024: Last giảm từ 63.37 xuống 61.54.
        - Hai lần này tạo ra gần hết độ lệch chuẩn của hàng c = 0.01.
  - **v5 với 3 seed phép chiếu (chỉ head đóng băng; trung bình Last):**
    - **ml + l12p ĐẠT ngưỡng ở cả 3 seed:** +0.32 / +0.58 / +1.44 / +1.64 (CIFAR / Tiny / ImageNet-R / CUB).
    - **ml + ml_b + l12 + l12p ĐẠT ngưỡng ở cả 3 seed:** +0.23 / +0.52 / +1.45 / +2.53.
    - **mix4 chỉ đạt 1/3 seed:** CIFAR −0.23 ở rp2, ImageNet-R +0.82 ở rp1.
    - **Chưa đưa vào pipeline:** cần thử với thích nghi, cần gấp 2–4 lần thống kê head, và các head này được thiết kế khi đã nhìn CUB.
  - **Paper VI đã cập nhật (07/12):**
    - Thêm bảng held-out `tab:heldout` và đoạn phân tích Aircraft/UCF101.
    - Thêm phần kiểm tra luật ν trên held-out.
    - Thêm mục 4.4 "Chẩn đoán head đóng băng" (`tab:headdiag`).
    - Sửa phần Hạn chế, abstract và kết luận.
    - Build 16 trang, 0 lỗi.
    - **Bản EN chưa sửa.**
    - **Head:** dùng ml (chưa đổi). Nếu v5 có ứng viên đạt ngưỡng đặt trước trên 4 bộ phát triển, ứng viên đó sẽ được chạy thêm trên held-out và báo cáo song song. Quyết định đổi head chỉ dựa trên 4 bộ phát triển.
  - **Kết quả v5, seed phép chiếu 0 (xong 18:38 UTC):**

    | Head (Avg / Last) | CIFAR | Tiny | ImageNet-R | CUB |
    |---|---|---|---|---|
    | ml | 88.56 / 82.64 | 80.38 / 77.21 | 85.81 / 80.53 | 86.16 / 80.41 |
    | l12p (CLS + patch tầng 12) | 88.80 / 82.60 | 80.46 / 77.45 | 86.57 / 81.77 | 87.53 / 81.55 |
    | lay5 (5 head, mỗi head một tầng) | 87.92 / 81.48 | 78.54 / 75.19 | 81.88 / 77.18 | 84.89 / 79.09 |
    | mix ml + l12 | 88.47 / 82.61 | 80.46 / 77.31 | 86.48 / 81.92 | 87.90 / 82.74 |
    | **mix4** = ml + ml_b + l12 + l12_b | 88.70 / 82.68 | 80.71 / 77.52 | 86.60 / 81.95 | 88.08 / 83.04 |
    | **mix ml + l12p** | 89.10 / 82.97 | 80.86 / 77.73 | 86.48 / 81.95 | 87.44 / 81.76 |
    | **mix ml + ml_b + l12 + l12p** | 88.89 / 82.89 | 80.77 / 77.72 | 86.58 / 82.13 | 87.89 / 82.70 |

    - **Head một tầng (tầng 8–11) rất yếu:** trên CUB chỉ đạt 31.8 / 38.5 / 58.4 / 70.3 Last, nên lay5 TRƯỢT. Thông tin của các tầng giữa chỉ có ích khi đi kèm tầng 12.
    - **Ba ứng viên ĐẠT ngưỡng ở seed 0** (Last so với ml, theo thứ tự CIFAR / Tiny / ImageNet-R / CUB):
      - mix4: +0.04 / +0.31 / +1.42 / +2.63.
      - mix ml + l12p: +0.33 / +0.52 / +1.42 / +1.35.
      - mix 4 head có l12p: +0.25 / +0.51 / +1.60 / +2.29.
    - **Bài học từ v3:** kết quả 1 seed có thể là may mắn. Đã xếp 2 seed nữa (rp1, rp2), chỉ tính các head ml, ml_b, l12, l12_b, l12p; chạy sau chuỗi held-out 1.
    - **Lưu ý chi phí:** mix4 cần 4 head, tức gấp 4 lần Gram và gấp 4 lần thống kê. Để so công bằng với RanPAC, cần cho RanPAC cùng tổng số chiều.
  - **Chẩn đoán v5 (chạy từ 17:41 UTC; head đóng băng; chỉ trên 4 bộ phát triển):**
    - Các head:
      - ml_b, l12_b.
      - Từng tầng riêng: l8 đến l11.
      - l12p: CLS tầng 12 cộng trung bình token patch tầng 12 (thông tin cục bộ, dành cho fine-grained).
    - Các tổ hợp trộn đều, không chọn trọng số:
      - mix4 = ml + ml_b + l12 + l12_b.
      - lay5 = l8 + … + l12.
      - ml + l12p.
      - ml + ml_b + l12 + l12p.
    - Ngưỡng đặt trước giữ nguyên.
    - Kiểm tra tính nhất quán: ml tái tạo đúng 80.41 trên CUB.
- **Paper (EN và VI):**
  - Thêm hàng RanPAC^♯ vào bảng ImageNet-R và CUB, rồi xếp lại in đậm/gạch chân. Trên CUB, RanPAC in đậm.
  - Sửa các câu nhận định: abstract ("hơn mọi baseline" chỉ còn đúng trên 3 bộ phát triển), Findings, đoạn CUB, đoạn ImageNet-R, Limitations và Kết luận.
  - Bản IJCAI vẫn vừa 7 trang. Để vừa, bản ngắn ẩn hàng Zero-shot (ImageNet-R) và ADAM-Adapter (CUB), đồng thời rút gọn Kết luận.

## Tệp liên quan
- **Phần R:**
  - Log và metric: `kaggle/results/cl-clip-{mgclip,dmnsp}-cifar100*/`.
  - Script: `kaggle/{mgclip,dmnsp}/`.
- **P0:**
  - Script: `kaggle/p0/run_p0.py`.
  - Job: `kaggle/runs/p0-*`.
  - Kết quả: `kaggle/results/p0-*/p0_results.jsonl`.
  - Đặc trưng đã trích (dùng lại cho P1): `kaggle/results/p0-seed0/features_openai_vitb16_cifar100.pt`.
- **P1:** code trong `spanclip/`; job trong `kaggle/runs/p1-*`; kết quả trong `kaggle/results/p1-*/` (`*.jsonl`). Đặc trưng nhiều tầng: `kaggle/results/p1-E14/features_multilayer_openai_vitb16_cifar100.pt`.
- **E2.0:** job trong `kaggle/runs/e20-joint-lora`; kết quả trong `kaggle/results/e20/e20.jsonl`.
- **P2:** code `spanclip/jobs/p2_adapt.py`; job trong `kaggle/runs/p2*`; kết quả trong `kaggle/results/p2*/p2_*.jsonl` (có acc theo từng task, λ, tỉ lệ update giữ lại, drift theo từng task).
- **Paper:** `papers/`.


---

## Tổng kết hiện trạng (luôn để ở cuối, cập nhật sau mỗi giai đoạn)

*Cập nhật lần cuối: 06/12/2026, 17:35 UTC.*

- **Cập nhật 06/12, 16:10 UTC (head nhiều tầng):**
  - Với 3 seed phép chiếu, mix 0.5 (ml + l12) chỉ ở sát ngưỡng đặt trước (CIFAR −0.20, ImageNet-R +1.11 Last), không đạt chắc chắn.
  - Đây là lựa chọn ít regret (≤ 0.27 so với lựa chọn tốt nhất theo từng bộ), chưa phải một cải tiến rõ ràng.
  - Chẩn đoán v4 (độ phân giải, pha loãng tầng 12, ensemble) đang chạy. Chưa đổi head trong pipeline.
- **Cập nhật 06/12, 17:10 UTC (v4):**
  - Đã xác nhận ml pha loãng tầng 12: tăng trọng số tầng 12 làm CUB và ImageNet-R tăng, Tiny giảm. Đây là nguyên nhân chính khiến ta thua RanPAC đóng băng trên CUB.
  - Độ phân giải chỉ giải thích được một phần.
  - Ensemble cho thêm khoảng 0.2–0.6.
  - Chưa có head nào đạt ngưỡng đặt trước.
  - ml20k (M = 20000) tăng trên cả 4 bộ: CIFAR +1.15, Tiny +0.48, ImageNet-R +0.89, CUB +0.04. Mới 1 seed.

### 1. Tiến độ

| Giai đoạn | Trạng thái | Kết luận một dòng |
|---|---|---|
| R: tái hiện MG-CLIP, DMNSP | ✅ | Khớp paper ở 10 task (±0.5) |
| P0–P1: head giải tích trên CLIP frozen | ✅ | Last 82.81 (10 và 50 task), vượt mọi baseline CLIP OpenAI; ý tưởng đã có (VIS, RanPAC) |
| E2.0: cổng dư địa | ✅ | Thích nghi joint đạt 89.61, so với frozen 82.07, nên đáng làm |
| P2–P2.2: thích nghi backbone | ✅ | 10 task: P2a-gap 85.01 (tốt nhất). 50 task: thích nghi thua frozen |
| P2c–P2e: bù drift + LOCO + baseline đã công bố | ✅ | LOCO là bộ bù duy nhất không bao giờ làm hại; SLDC/OT/SDC sập ở 50 task |
| P3: SeqFT + co cập nhật s = 0.5 | ✅ | s = 0.5: 50 task đạt 81.52 (+3.9 so với s = 1) |
| **P4a: cổng co cập nhật theo task (ngân sách LOCO τ/√t)** | ✅ | 10 task: 84.49 (không hại). 50 task: 80.78, thất bại (trần giảm vì co quá mạnh). Chạy lại s = 1 và s = 0.5 có sửa GCV: đang chạy |
| **20 task cho P2c–P4a** | ⏳ | Thiếu từ P2c. Đã xếp hàng trên server: fix-s1-s20, fix-s05-s20, p4a-gate-s20 |
| P4 (đa thứ tự lớp, ImageNet-R) | Chưa | Chạy trên server sau Đợt 1–2 |
| P5: hệ thống cuối + ablation | Chưa | – |

**Quota Kaggle** (đo bằng `kaggle quota`, 30/11 21:30, reset 05/12 07:00 giờ VN): loidinhnhat còn 3.24 giờ; nhatloidinh còn 2.22 giờ; nhatloiidinhhn3 còn 0.22 giờ. Các job Kaggle P4a đã dừng (xoá kernel) để giữ quota. **Từ nay chạy chính trên server** (RTX 5000 Ada 32GB, `~/CL_CLIP/spanclip/runs/<tag>/`).

### 2. Mục tiêu (PLAN 1.3) và mức đạt hiện tại

Mốc so sánh là **frozen P1, Last 82.81**. Tiêu chí (PLAN 1.3, v0.24): ≥ 3 thứ tự lớp, Δ > 0 với mọi thứ tự, trung bình Δ̄ ≥ 2σ nhiễu (50 task: ngưỡng khoảng 1.0–1.4). Ngưỡng cũ "+1 / +2 so với P0 82.92" đã bỏ.

| Mục tiêu | Ngưỡng | Tốt nhất hiện có | Đạt? |
|---|---|---|---|
| 10 task: Δ̄ ≥ 2σ, ≥ 3 thứ tự lớp | Δ̄ ≥ khoảng 1.0–1.4 | **Δ = +2.98 / +3.00 / +2.85; Δ̄ = +2.94 ± 0.07** (Last 85.75 ± 0.07) | ✅ **ĐẠT** |
| 20 task: Δ̄ ≥ 2σ, ≥ 3 thứ tự lớp | Δ̄ ≥ khoảng 1.0–1.4 | **Δ = +1.55 / +1.84 / +2.14; Δ̄ = +1.84 ± 0.24** (Last 84.65 ± 0.24) | ✅ **ĐẠT** |
| 50 task: Δ̄ ≥ 2σ, ≥ 3 thứ tự lớp | Δ̄ ≥ khoảng 1.0–1.4 | Δ = +1.04 / +0.65 / +0.07 (h125; **Δ̄ = +0.59 ± 0.40**) | ❌ **không đạt** (đủ 3 thứ tự lớp) |
| mean ± std trên ≥ 3 thứ tự lớp | – | chỉ có ở P0 | ❌ |
| **ImageNet-R + text + cân bằng lớp (S1.f)** | so với MG-CLIP / DMNSP | 10 task, 3 thứ tự lớp: **87.80 ± 0.36 / 83.32 ± 0.32** (MG-CLIP 87.58 / 82.67; DMNSP 87.49 / 81.94) | ✅ vượt cả hai; ⚠️ còn kém các bài 2026 khoảng 1 điểm |
| **ImageNet-R + text (PA.6, PA.7)** | so với MG-CLIP / DMNSP và SOTA mới | 10 task: 86.95 / 82.38 (MG-CLIP 87.59 / 82.67; DMNSP 86.93 / 81.45). 20 task: 87.47 / 82.48 (DMNSP paper 86.81 / 82.72). SOTA mới 10 task: SeGP-CL 88.9 / 84.8, GR4CIL 89.50 / 84.15 (số do agent đọc, chưa tự kiểm) | ⚠️ ngang DMNSP, kém MG-CLIP 0.3 Last, **kém SOTA mới khoảng 2 điểm** |
| **TinyImageNet (PA.4, PA.8)** | so với DMNSP chạy lại, cùng thứ tự lớp | Inc20: 82.74 / 79.67 so với 82.62 / 78.66. Inc10: 80.39 / 77.48 so với 82.45 / 78.05. Inc5: 80.18 / 77.19 so với 81.87 / 77.32 | ⚠️ thắng Inc20; **thua Inc10 / Inc5, chủ yếu ở Avg** |
| **ImageNet-R, OpenAI (giao thức A)** | Δ̄ ≥ 2σ, 3 thứ tự lớp | 10 task: Δ̄ = +1.06 ± 0.23 (Last 78.96 so với FROZEN 77.90); **20 task: Δ̄ = +1.81 ± 0.20** (Last 79.71) | ✅ 10 task (vừa đủ); ✅ 20 task |
| LAION + seed 1993 (giao thức B) | – | Lượt 1 xong 4 bộ (ImageNet-R, CUB, Aircraft, Cars). FROZEN hơn SimpleCIL. h125 lượt 1 thua FROZEN nhưng dính lỗi GCV; đang chạy lại (Phần PB) | ⏳ |
| Mỗi thành phần có lập luận toán và ablation | – | Có cho C1 (GCV) và LOCO. Chặn ε của C2 không dùng được trong thực tế | ⚠️ một phần |

### 3. Baseline (CIFAR-100, ViT-B/16, exemplar-free; Avg / Last)

| Phương pháp | Trọng số | 10 task | 20 task | 50 task | Nguồn |
|---|---|---|---|---|---|
| MG-CLIP (ICCV'25), paper | OpenAI | 87.00 / 80.57 | – / 79.31 | – | paper |
| MG-CLIP, ta chạy lại | OpenAI | 86.98 / 80.16 | 85.75 / 77.86 | 85.03 / 76.12 | R |
| DMNSP (ICCV'25), paper | OpenAI | 87.59 / 79.94 | 85.29 / 76.96 | 83.66 / 74.58 | paper |
| DMNSP, ta chạy lại | OpenAI | 87.25 / 79.43 | 85.04 / 77.23 | 84.11 / 75.01 | R |
| MoE4Adapters | OpenAI | – | – | – / 75.24 | paper |
| DMC-OT | OpenAI | 86.13 / 82.16 | – | – | paper |
| VIS | **LAION** | 90.64 / 85.26 | – | – | paper |
| Frozen CLIP + RanPAC M = 10k (P0, chọn λ bằng held-out) | OpenAI | 88.20 / 82.92 | 88.64 / 82.79 | 88.72 / 82.92 | ta |
| Frozen, tầng 8–12 + RP + GCV (P1) | OpenAI | – / 82.81 | – / 82.81 | – / 82.81 | ta (Last không phụ thuộc thứ tự lớp) |
| *Bù drift đã công bố, cài lại trong pipeline của ta (P2e, c = 0.01):* | | | | | |
| — SLDC | OpenAI | – / 81.80 | chưa chạy | – / 58.55 | ta |
| — DMC-OT (phần bù drift) | OpenAI | – / 79.87 | chưa chạy | – / 53.96 | ta |
| — SDC | OpenAI | – / 83.08 | chưa chạy | – / 71.11 | ta |

### 4. Kết quả tốt nhất của ta (Avg / Last)

| Cấu hình | 10 task | 20 task | 50 task |
|---|---|---|---|
| P2a-gap (thích nghi task 1 rồi đóng băng) | **90.31 / 85.01** | **89.36 / 82.57** | 88.51 / 81.23 |
| Thích nghi liên tục + chiếu mềm + LOCO, s = 1 | 90.03 / 84.15 | 82.62 / 71.37 | 87.36 / 78.11 (none: 75.69; bản sửa GCV) |
| Như trên, s = 0.5 | – | 88.72 / 82.24 | 88.69 / **81.85** (none: 81.09; bản sửa GCV) |
| P4a (cổng LOCO τ/√t) | 89.82 / 84.49 | 90.27 / 84.09 | 87.98 / 80.78 |
| **H2 "h125": co cả task 1, s₁ = s = 0.5 (+ LOCO)** ⭐ (TB ± std, 3 thứ tự lớp) | **90.45 / 85.75 ± 0.07** | **89.90 / 84.65 ± 0.24** | 88.98 / 83.40 ± 0.40 |
| Trần: thống kê thật / Gaussian của lớp cũ | 86.3 / 85.1 | ⏳ | 85.5 / 84.3 (s = 1) |

\* Avg ở 50 task của P2c–P3 bị lỗi GCV; bản chạy lại đang chạy.

**Về split 20 task (5 lớp mỗi task):**
- **Đã có:** R (MG-CLIP / DMNSP), P0, P1 (frozen), P2a và P2a-gap. P2a-gap ở 20 task (Last 82.57) chỉ ngang frozen (82.81): thích nghi task 1 với 5 lớp không đủ có lợi.
- **Còn thiếu:** từ P2c (bù drift, LOCO, co cập nhật, P4a) trở đi chỉ chạy 10 và 50 task. Đây là thiếu sót. 3 job 20 task đã được xếp hàng trên server, chạy trước H3: fix-s1-s20, fix-s05-s20, p4a-gate-s20.
- **Quy ước mới:** từ nay mọi cấu hình chính đều chạy đủ 10 / 20 / 50 task.

### 5. Đánh giá

**Điểm mạnh:**
1. **10 task:** vượt mọi baseline CLIP OpenAI. Last 85.01 so với 80.57 (MG-CLIP) và 82.16 (DMC-OT). Ngang VIS dù VIS dùng trọng số LAION mạnh hơn.
2. **50 task:** ngay bản frozen (82.81) đã hơn DMNSP và MoE4Adapters 7–8 điểm. Nhưng phần này không phải đóng góp mới.
3. **Đóng góp mới duy nhất có bằng chứng: chọn mô hình drift bằng leave-one-class-out (LOCO).**
   - Không bao giờ tệ hơn không bù (5/5 cấu hình).
   - Các bộ bù siêu tham số cố định đã công bố giảm 5–22 điểm ở 50 task.
   - Ở chế độ drift lớn (SeqFT, 10 task), LOCO hơn không bù 13.4 điểm.
4. **Chẩn đoán rõ nút thắt.** Đặc trưng sau thích nghi tốt hơn frozen (trần 85.5 so với 82.8). Thứ hỏng là theo dõi thống kê của lớp cũ. Co cập nhật thu hẹp khoảng cách tới trần từ 6.7 xuống 1.7 điểm.

**Điểm yếu, nói thẳng:**
0a. **Lỗi GCV thứ hai** (sửa 01/12, Phần PB.1): khi N < M (bộ fine-grained ít ảnh), GCV chọn λ ở mút lưới. Chỉ ảnh hưởng giao thức B; CIFAR không bị.
0b. **Giao thức B, lượt 1:** h125 (cấu hình CIFAR) chưa hơn FROZEN trên LAION; T ≈ FROZEN ở CUB / Cars. Nếu lượt chạy lại vẫn vậy, cần quy tắc tự quyết *có thích nghi hay không* dựa trên thống kê train.
0. **Lỗi GCV** (đã sửa 30/11) làm Avg ở 50 task của P2c–P3 thấp hơn thực tế khoảng 6–7 điểm. Last không bị ảnh hưởng. Xem đính chính ở đầu Phần P3.
1. **50 task không đạt tiêu chí thống kê:** h125 Δ̄ = +0.59 ± 0.40 qua 3 thứ tự lớp (+1.04 / +0.65 / +0.07), dưới ngưỡng 2σ ≈ 1.0–1.4. Ở 50 task, thích nghi liên tục **chưa thực sự hơn frozen**.
1b. **H3 (đóng góp phương pháp dự kiến) trượt cổng G1:** giảm b 2 lần nhưng làm T giảm 5–11 điểm. **H2 (nguồn lợi chính hiện nay) không mới:** tương đương trung bình trọng số kiểu CoMA. Đóng góp mới còn lại: LOCO, khung (a, b, τ_G), và việc co cả task 1 khi task 1 nhỏ. Trong họ "co cập nhật + bù drift", Last có dạng chữ U ngược theo s, đỉnh khoảng 81.5 < frozen 82.81. Co cập nhật làm giảm khoảng cách tới trần, nhưng cũng hạ chính cái trần.
2. **Chỉ 1 thứ tự lớp, 1 dataset, 1 backbone.** Nhiễu giữa các lần chạy khoảng 0.8–2.3 điểm, cùng cỡ với nhiều khác biệt đang báo cáo.
3. **Phần lớn hệ thống đã có người công bố** (C1–C7). Lời hứa lý thuyết ban đầu của SPAN-CLIP (chặn ε qua phép chiếu) không đứng được.
4. **τ của P4a hiệu chỉnh từ log của chính CIFAR-100.** Cần kiểm tra lại trên dataset khác.

**Định vị khả thi hiện tại:** bài về *chọn mô hình drift như bài toán ngoại suy sang lớp chưa thấy* (LOCO), kèm cổng co cập nhật.
- Điều kiện để đủ mạnh:
  - (a) P4a vượt frozen ở 50 task và giữ được mức ≥ 84 ở 10 task;
  - (b) kết quả lặp lại trên ImageNet-R/CUB và ≥ 3 thứ tự lớp.

### 6. Bước tiếp theo (cập nhật 03/12, 12:00; chi tiết ở PLAN 4.13)

**Trạng thái lúc 03/12, 11:30 (REPORT S1.g, S2.0, S2.0b, S2.2; Avg / Last):**
- **Quyết định:** bỏ luật dừng sớm ở task đầu cho mọi bộ dữ liệu. Một cấu hình thống nhất: h125 không luật + text (LOO) + cân bằng lớp + GCV theo cỡ mẫu hiệu dụng.
- **ImageNet-R** (3 thứ tự lớp; luật chưa từng kích hoạt nên số không đổi): 87.87 / 83.57 (10 task), 87.92 / 83.08 (20 task). Hơn MG-CLIP và DMNSP; chưa đạt cổng 88 / 84.
- **TinyImageNet** (3 thứ tự lớp): 84.21 / 81.24 (Inc20), 84.22 / 81.16 (Inc10); Inc5 84.41 / 81.02 (1 thứ tự). Hơn DMNSP 1.7–2.5 Avg và 2.2–3.7 Last.
- **CIFAR-100** (thứ tự repo, 1 thứ tự lớp): 90.37 / 85.55, 90.07 / 84.75, 89.16 / 83.09 ở 10 / 20 / 50 task. Hai thứ tự lớp còn lại đang chạy.
- **Điểm yếu còn nguyên:** phần mới (LOCO) cho hiệu ứng xấp xỉ 0 trong cấu hình cuối; các nút quyết định (co 0.5, trọng số lớp 500, hạng 64) vẫn chỉnh tay; quyết định bỏ luật có xem test; số của các bài 2026 chưa kiểm.
- **Đang chạy:** S2.2 (tự chọn mức cập nhật s_t bằng accuracy quên mô phỏng) trên cả ba bộ; cấu hình thống nhất trên CIFAR 20 / 50 task với 2 thứ tự lớp còn lại.
- **Cập nhật 03/12, 14:00:** TinyImageNet Inc10 với cấu hình thống nhất đầy đủ đạt 84.86 / 81.50 (bản thiếu trọng số lớp và GCV mới: 84.45 / 81.07; DMNSP chạy lại: 82.45 / 78.05). CIFAR 20 task, thứ tự seed 1993: 90.11 / 83.98 có text, 90.10 / 84.27 chỉ head, 89.23 / 81.88 không bù drift. S2.2 tạm thời kém s = 0.5 (bảng ở S2.2).
- **Cập nhật 03/12, 15:00:** CIFAR 20 task đủ 3 thứ tự lớp với cấu hình thống nhất: 89.87 ± 0.32 / 84.47 ± 0.35 có text; 89.83 ± 0.33 / 84.59 ± 0.22 chỉ head; 89.27 ± 0.32 / 83.33 ± 1.02 không bù drift (LOCO: +1.26 Last, giảm độ lệch giữa các thứ tự từ 1.02 xuống 0.22). S2.2 trên TinyImageNet: 84.42 / 81.08, kém s = 0.5 là 0.42 Last.
- **Cập nhật 03/12, 17:20:** S2.2 xong cả 4 job, **kết quả âm, bỏ** (CIFAR 50 task: 88.65 / 81.86 so với 89.16 / 83.09). CIFAR 50 task, thứ tự seed 1993: 89.47 / 82.73 có text, 89.21 / 82.81 chỉ head, 88.84 / 81.34 không bù drift (LOCO +1.47 Last). Thứ tự seed 0 đang chạy.
- **Cập nhật 03/12, 20:50 (Phần S3):** cải tiến text cho ImageNet-R (80 template + mô tả lớp do LLM viết) tăng +0.43 / +0.54 Last trên backbone đóng băng nhưng **không xác nhận được trên pipeline có thích nghi** (+0.17 / 0.00 khi so trong cùng lượt); neo head về text (B') kết quả âm. Không đổi cấu hình. Dao động giữa hai lượt chạy cùng cấu hình ~0.2–0.4 Last.
- **Cập nhật 03/12, 22:10 (S2.1):** LoRA với A cố định từ gradient đã chiếu mềm, chỉ train B. **Kết quả âm, bỏ.** ImageNet-R 87.03 / 82.65 (mốc 87.52 / 83.67); CIFAR 10 task 86.77 / 78.76 (mốc 90.37 / 85.55). Drift tăng ×2–6, R² của LOCO tụt từ ~0.85 xuống ~0.4. Nguyên nhân: Adam bù lại phần thu nhỏ hướng cũ trong A. Đã dừng job TinyImageNet.
- **Cập nhật 03/12, 23:30 (R1, R3):**
  - **R1:** nới phép chiếu mềm trên ImageNet-R 10 task đạt **88.36 / 84.97** (ε = 0.1) và **88.63 / 84.95** (ε = 1), so với mốc 87.52 / 83.67 (1 thứ tự lớp). Lần đầu vượt cổng 88 / 84; LOCO bắt đầu có tác dụng (+1.05 Last). Đang kiểm trên ImageNet-R 20 task, CIFAR và TinyImageNet.
  - **R3:** số của 4 bài 2026 đã kiểm và đúng; điều kiện khác ta (RESULTS_TABLE, RELATED_WORK §6).
- **Cập nhật 04/12, 08:30 (R1 hết hàng đợi đêm):**
  - **ImageNet-R ε = 0.1, 3 thứ tự lớp:**

    | Split | Avg / Last | Lợi so với mốc (Last) |
    |---|---|---|
    | 10 task | **88.57 / 84.74** | +1.17 |
    | 20 task | **88.59 / 84.00** | +0.92 |

    Mục tiêu S1 cho ImageNet-R 10 task (≥ 88.5 / 84.5) **đã đạt**, nhưng với ε riêng cho bộ này.
  - **Cùng ε = 0.1 làm hại các bộ khác:**

    | Bộ / split | Mất Last |
    |---|---|
    | CIFAR 10 task | 0.46 |
    | TinyImageNet | 0.45 |
    | CIFAR 20 task | 6.4 |
    | CIFAR 50 task | 8.9 |

  - Phần drift không đoán được u = drift × (1 − R²_LOCO) giải thích được các trường hợp. 7 / 8 dự đoán đặt trước khớp; dạng tổng tích luỹ sai mức ở 50 task.
  - Chờ quyết: R2 (chọn ε trực tuyến theo u) hay chọn ε theo bộ bằng validation.
- **Cập nhật 04/12, 14:20 (R2 chốt; review paper IJCAI):**
  - **R2 không đạt tiêu chí giữ:** 4/6 khớp dự đoán.

    | Bộ / split | Last so với mốc ε = 0.01 |
    |---|---|
    | ImageNet-R 10 / 20 task | **+1.43 / +1.21**, không cần nhìn test |
    | CIFAR 10 / 20 / 50 task | −0.29 / −0.42 / −0.84 |
    | TinyImageNet | −0.25 |

    Mức hại tăng theo độ dài chuỗi, nên ngân sách cố định cho từng task là sai dạng; cần ngân sách tổng. Cấu hình chính giữ nguyên c = 0.01.
  - **Review mô phỏng bản IJCAI** (`our_paper/REVIEW_IJCAI2027.md`): kết luận chưa nộp được.
    - Đã sửa toàn bộ nhóm A, gồm nhãn bảng TinyImageNet / CIFAR, hàng c = 0.1* và giới hạn 7 trang.
    - Nhóm B cần chạy thêm: bảng regret của các tiêu chí so với giá trị cố định và oracle; cấu hình hiện tại đủ 3 thứ tự lớp; một dataset held-out; LOCO so với SDC / SLDC.
  - **Đánh giá so với mục tiêu A/A\*:**
    - Luận điểm "tiêu chí đóng thay chỉnh tay" mới đúng với các nút ảnh hưởng nhỏ.
    - Nút lớn nhất (ε, s) vẫn chỉnh tay.
    - Bằng chứng "drift không đoán được dự báo hại" là có, nhưng ngân sách từng task chưa dùng được làm quy tắc.
  - GPU rảnh, chờ chọn hướng.
- **Cập nhật 04/12, 15:10 UTC (U3 xong):** cấu hình hợp nhất đủ 3 thứ tự lớp ở mọi ô bảng chính (Avg / Last):

  | Bộ | Split | Avg / Last (3 thứ tự) |
  |---|---|---|
  | CIFAR | 10 task | **90.42 ± 0.54 / 85.42 ± 0.13** |
  | CIFAR | 20 task | **89.87 ± 0.32 / 84.47 ± 0.35** |
  | CIFAR | 50 task | **89.02 ± 0.36 / 83.06 ± 0.25** |
  | TinyImageNet | Inc20 | **84.56 ± 0.26 / 81.47 ± 0.12** |
  | TinyImageNet | Inc10 | **84.38 ± 0.43 / 81.40 ± 0.09** |
  | TinyImageNet | Inc5 | **84.30 ± 0.22 / 81.12 ± 0.08** |
  | ImageNet-R | 10 task (c = 0.01) | 87.87 ± 0.41 / 83.57 ± 0.09 |
  | ImageNet-R | 20 task (c = 0.01) | 87.92 ± 0.40 / 83.08 ± 0.09 |

  - Cả 4 dự đoán đặt trước đều khớp.
  - Trên TinyImageNet, phần thích nghi và text chỉ thêm 0.1–0.25 Last so với head-only.
  - Paper EN và VI đã cập nhật hai bảng này.
  - Hàng đợi đang chạy V1 (chọn c bằng validation), rồi đến CUB giai đoạn 1 và B1 (regret cùng so sánh bù drift).
- **Cập nhật 05/12, 12:00 UTC (I3, C3):** c chọn theo test (quyết định của người dùng). ImageNet-R với c = 0.3, 3 thứ tự lớp: **88.85 ± 0.33 / 84.94 ± 0.25** (10 task), **88.91 ± 0.36 / 84.14 ± 0.24** (20 task), nhỉnh hơn c = 0.1 ở cả hai. Baseline C3Box và DMNSP / MG-CLIP (ImageNet-R, CUB) đang chạy trên server và Kaggle.
- **Cập nhật 05/12, 19:45 UTC (C3):** đã có SimpleCIL × 4, RAPF CIFAR 50 task, BoFA Tiny Inc10, ENGINE / BoFA CUB, DMNSP / MG-CLIP trên ImageNet-R 20 task và CUB (bảng ở mục C3). SPAN-CLIP vượt mọi baseline chạy lại trên mọi ô đã có. Còn chạy: RAPF Tiny × 3 (server, dự kiến xong ~01:00 UTC), ENGINE / BoFA CIFAR và ImageNet-R (Kaggle). Paper VI đã cập nhật.
- **Cập nhật 06/12, 05:00 UTC (C3):** thêm RAPF Tiny × 3, ENGINE / BoFA ImageNet-R, BoFA CIFAR. SPAN-CLIP vẫn hơn mọi baseline chạy lại trên mọi ô (ImageNet-R 10 task hơn ENGINE ~3 Avg / 4.3 Last; Tiny hơn RAPF 7–10 Last). Còn ENGINE CIFAR đang chạy lại trên server. Paper VI đã cập nhật.
- **Cập nhật 06/12, 07:30 UTC (RP1, paper):**
  - Paper VI đã có đủ: bảng regret, hình ν, đoạn Cha & Cho, đóng góp (iii) mới, phụ lục Khả năng tái lập; số trong abstract đã sửa.
  - **RanPAC đóng băng thắng SPAN-CLIP trên CUB** (82.57 so với 81.34 Last) và thắng head đóng băng của ta trên ImageNet-R. SPAN-CLIP vẫn hơn RanPAC 4.0 Last trên ImageNet-R.
  - Đây là điểm yếu thật của head (đặc trưng tầng 8–12 cùng GCV_w): nó ảnh hưởng trực tiếp tới luận điểm "tiêu chí đóng đủ tốt".
  - Đang chạy RanPAC trên CIFAR / Tiny. Sau đó là 2 job chẩn đoán head (RP1), rồi job đo chi phí.
- **Việc kế tiếp:** accuracy trung bình theo lớp trên ImageNet-R; baseline đủ 3 thứ tự lớp; tổng hợp CIFAR 50 task thứ tự seed 0. Bảng phụ TinyImageNet chia đều từ đầu: **bỏ** (người dùng quyết 03/12).

**Bảng trạng thái từng hạng mục (03/12, 12:00):**

| Hạng mục | Trạng thái | Kết quả / ghi chú | Mục REPORT |
|---|---|---|---|
| A3: chạy lại baseline (DMNSP, MG-CLIP) | **Xong** | ImageNet-R và TinyImageNet 3 split; mỗi baseline mới 1 thứ tự lớp | PA.8 |
| S1.1 Text 80 template | **Xong, kết quả âm** | Không thêm gì so với 1 template | S1.a |
| S1.2 LOO chọn dạng ghép (poe / mix / mg) | **Xong, kết quả âm** | Không thêm gì so với PoE | S1.a |
| S1.3 Head Gaussian với hiệp phương sai co; giải thích G > T | **Xong một phần** | Chẩn đoán trên ImageNet-R xong: G > T là do mất cân bằng lớp, dẫn tới `CLS_BAL = 500` (+1 điểm Last). Chưa làm: nhánh không dùng random projection, chọn tham số bộ sinh Gaussian không dùng test. Lượt TinyImageNet `s1t-tinyimagenet-b100i10` đã chạy xong nhưng chưa phân tích | S1.a–S1.f |
| S1.4 λ bằng LOO trên task hiện tại | **Xong, kết quả âm** | Không hơn GCV | S1.a |
| S1.5 Ghép vào h125 + text, chạy lại ImageNet-R 10 / 20 task × 3 thứ tự lớp | **Xong** | 87.87 / 83.57 và 87.92 / 83.08 | S1.f, S1.g |
| S1.6 GCV theo cỡ mẫu hiệu dụng | **Xong, dùng; còn 1 lỗi** | Sửa được λ trên ImageNet-R; TinyImageNet vẫn có task chọn λ = 0.001 | S1.g |
| Mục tiêu S1: ImageNet-R 10 task ≥ 88.5 / 84.5 | **Chưa đạt** | 87.87 / 83.57 | S1.g |
| S2.0 Task đầu, bỏ luật dừng sớm | **Xong, đã quyết** | Cấu hình thống nhất; còn chạy đủ 3 thứ tự lớp trên CIFAR 20 / 50 task | S2.0, S2.0b |
| S2.2 Tự chọn mức cập nhật s_t | **Xong: kết quả âm, bỏ** | Kém s = 0.5 từ 0.26 đến 1.23 Last ở cả 4 job; tiêu chí gần như luôn chọn s = 0 | S2.2 |
| S2.1 LoRA với chiều chiếu xuống từ gradient đã chiếu | **Xong: kết quả âm, bỏ** | ImageNet-R −1.02 Last, CIFAR −6.79 Last; drift tăng mạnh, LOCO mất tác dụng | S2.1 |
| S3 Đánh giá đầy đủ hai giao thức, baseline mới | **Chưa làm** | Giao thức B tạm dừng theo quyết định 02/12 | – |
| Kiểm số § của các bài 2026 | **Chưa làm** | – | – |
| Accuracy trung bình theo lớp trên ImageNet-R | **Chưa làm** | – | – |
| Baseline đủ 3 thứ tự lớp | **Chưa làm** | – | – |
| Bảng phụ TinyImageNet chia đều từ đầu | **Bỏ** | Người dùng quyết 03/12 | – |
