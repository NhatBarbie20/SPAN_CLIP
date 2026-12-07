# PLAN: Continual Learning cho CLIP — từ MG-CLIP & DMNSP tới phương pháp mới

| | |
|---|---|
| **Phiên bản hiện tại** | **v0.31** |
| **Cập nhật lần cuối** | 02/12/2026, 23:00 |
| **Kết quả thí nghiệm** | xem [REPORT.md](REPORT.md) (mục "Tổng kết hiện trạng" ở cuối file) |

## ĐỌC NHANH (luôn đúng với hiện tại; các mục khác là lịch sử và chi tiết)

### A. Mục tiêu hiện tại
- **Một bài hội nghị A/A*.** Mục tiêu chính: ICCV 2027 (hạn khoảng 08/03/2027, dự kiến). Dự phòng: NeurIPS 2027 (khoảng 21/05/2027).
- Chi tiết chiến lược ở **mục 0**.
- **Luận điểm:** "Đừng phạt drift, hãy phạt phần drift không dự đoán được."
- **Luận điểm mới ĐỀ XUẤT (mục 4.13, chờ duyệt):** mọi núm điều chỉnh (λ, trọng số text–visual, mô hình drift, mức cập nhật, độ co hiệp phương sai) chọn bằng tiêu chí ngoài mẫu dạng đóng (GCV / LOO / LOCO), không chỉnh trên test. Lý do: SOTA mới (RELATED_WORK §6) vượt ta trên ImageNet-R, và TAP trùng nhiều khối với ta.
- **G1: KHÔNG ĐẠT, H3 đóng lại** (β = 0.1 / 0.3 / 1 đều làm T giảm nhiều hơn phần ε_trk bớt được). Theo nhánh dự phòng của G1, luận điểm bài báo chuyển sang "phân tích + LOCO + quy tắc chọn mức cập nhật s có cơ sở". Cần đánh giá lại mục 0.
- **Cấu hình nền mới h125 (H2)** vượt frozen ở 10 / 20 / 50 task. Tuy vậy H2 không mới (giống CoMA).
- **Nếu β nhỏ vẫn trượt:** chuyển luận điểm sang "phân tích + LOCO + quy tắc chọn s có cơ sở từ mô hình (a, b, τ_G)". Đánh giá lại khả năng đạt A* ở mục 0.5.

### B. Trạng thái từng hướng

| Hướng | Trạng thái | Kết luận / ghi chú |
|---|---|---|
| Head giải tích frozen (C1, C2) | ✅ Xong | Last 82.81 ở mọi split. Mốc mạnh, nhưng VIS/RanPAC đã có |
| P2a-gap (thích nghi task 1 rồi đóng băng) | ✅ Xong | 10 task 85.01 (tốt nhất); 20 task 82.57; 50 task 81.23 |
| Chiếu mềm (C4) | ✅ Xong | Không chặn được drift; giữ c = 0.01 làm cấu hình nền |
| Bù drift + LOCO (C6–C8) | ✅ Xong | LOCO không bao giờ làm hại; baseline cố định siêu tham số sập ở 50 task. **Đóng góp mới duy nhất đã có bằng chứng** |
| Co cập nhật s (P3) và cổng τ/√t (P4a) | ✅ Xong | 50 task: đỉnh khoảng 81.9 < frozen. Đã giải thích bằng mô hình (a, b, τ_G) ở mục 0.2 |
| H1: giảm τ_G bằng khớp moment / Rao–Blackwell | ❌ Bác bỏ (offline và trong vòng lặp CL: h15 81.27 so với 81.85) | τ_G là độ chệch của mô hình hiệp phương sai, không phải nhiễu MC. Tăng hạng 64 → 512 chỉ giảm 0.5 điểm |
| **H2: co cả task 1 ("h125")** | ✅ **10 / 20 task ĐẠT tiêu chí thống kê** (3 thứ tự lớp: Δ̄ = +2.94 ± 0.07 và +1.84 ± 0.24); ⚠️ **50 task không đạt** | Last: 10 task 85.79; 20 task 84.36; 50 task 83.85 / 83.46 / 82.88 (3 thứ tự lớp), Δ̄ = +0.59 ± 0.40 < ngưỡng. Quét s: đỉnh ở s ≈ 0.5. ⚠️ Không mới (giống CoMA) |
| H5: Σ_c + Ψ_c (bank loco_mu) | ❌ Bác bỏ | loco_mu 83.79 ≈ loco_m 83.85 |
| **H3: phạt LOCO khi train** | ❌ **Đóng lại** (trượt G1 với β ∈ {0.1, 0.3, 1}) | Trên h125, β = 0 / 0.1 / 0.3: T = 85.54 / 84.21 / 83.06; Last = 83.85 / 83.18 / 81.55. Phạt phần drift không dự đoán được làm mất lợi ích thích nghi |
| H4: điểm dò kiểu ADC | Chưa làm | Chỉ làm nếu H3 thất bại |
| Phương án 10/20 task (mục 4.10) | 💤 Dự phòng, chưa kích hoạt | Người dùng quyết định giữ đủ 10/20/50 task |
| **Đa dataset (mục 4.11, 4.12)** | ⏳ **Giao thức A gần xong lượt 1; B tạm dừng** | A (OpenAI): CIFAR dẫn đầu; ImageNet-R h125 + text ngang DMNSP, kém MG-CLIP 0.3 Last; TinyImageNet thắng Inc20, thua Inc10 / Inc5 ở Avg (REPORT PA.5–PA.8). B (LAION): FROZEN xong 4 bộ; h125 không hơn FROZEN trên ImageNet-R / CUB (REPORT PB) |

### C. Hàng đợi server lúc 03/12, 11:30 — GIAO THỨC A (mục 4.12, 4.13); giao thức B tạm dừng
GPU RTX 5000 Ada 32GB. **Baseline (MG-CLIP khoảng 18–20 GB, DMNSP khoảng 18 GB) không chạy song song với h125 trên TinyImageNet / CIFAR.** Job h125 ImageNet-R khoá ở 32% GPU thì ghép được với DMNSP.
- **Xong (của ta):**
  - A0, A1, A2.
  - Ghép text (REPORT PA.3, PA.3b).
  - **h125 + text (LOO) trên ImageNet-R, 10 và 20 task × 3 thứ tự lớp** (REPORT PA.6, PA.7): 86.95 / 82.38 và 87.47 / 82.48.
- **Xong (baseline A3, REPORT PA.8):** DMNSP ImageNet-R 86.93 / 81.45; MG-CLIP ImageNet-R 87.59 / 82.67; DMNSP TinyImageNet 100-10 / 20 / 5 = 82.45 / 78.05, 82.62 / 78.66, 81.87 / 77.32.
- **Đang chạy, BASELINE:** MG-CLIP `epoch.py` trên TinyImageNet 100-10 (chọn số epoch; khoảng 20 GB). Log: `third_party/logs/a3/mg-tiny-epoch.log`.
- **Tiếp theo, BASELINE:** MG-CLIP TinyImageNet `main.py` × 3 split, dùng số epoch do `epoch.py` chọn.
- **Baseline A3: XONG toàn bộ** (REPORT PA.8). MG-CLIP TinyImageNet bản port: 81.68 / 77.55 (Inc20), 79.61 / 75.23 (Inc10), 76.34 / 72.22 (Inc5).
- **Kết quả S1 (REPORT Phần S1):** cân bằng lớp `CLS_BAL = 500` + text: ImageNet-R 10 task **87.80 / 83.32** (3 thứ tự lớp), vượt MG-CLIP và DMNSP.
- **QUYẾT ĐỊNH 03/12 (người dùng duyệt): bỏ hẳn luật dừng sớm ở task đầu.** `GAP_T1` mặc định `None` (lượt cũ tái lập bằng `GAP_T1 = 0.10`).
  - **CẤU HÌNH THỐNG NHẤT, dùng cho mọi bộ dữ liệu:** h125 (LoRA hạng 8, chiếu mềm c = 0.01, co 0.5 ở mọi task, LOCO) + text (a, β bằng LOO) + `CLS_BAL = 500` + `GCV_NEFF`, không luật dừng sớm.
  - Lý do và số liệu: REPORT S2.0, S2.0b. Giới hạn: quyết định có xem test của TinyImageNet; bài phải có ablation.
- **KẾT QUẢ ĐẾN 03/12, 11:30 (Avg / Last):**
  - ImageNet-R, 3 thứ tự lớp: **87.87 / 83.57** (10 task), **87.92 / 83.08** (20 task). Luật chưa từng kích hoạt ở đây nên đây cũng là số của cấu hình thống nhất.
  - TinyImageNet không luật, 3 thứ tự lớp: Inc20 **84.21 / 81.24**, Inc10 **84.22 / 81.16**; Inc5 84.41 / 81.02 (1 thứ tự). DMNSP chạy lại: 82.62 / 78.66, 82.45 / 78.05, 81.87 / 77.32.
  - CIFAR cấu hình thống nhất, thứ tự repo: 90.37 / 85.55 (10), 90.07 / 84.75 (20), 89.16 / 83.09 (50).
- **ĐANG CHẠY / XẾP HÀNG lúc 03/12, 11:30 (toàn bộ là job CỦA TA):**

| Slot | Job theo thứ tự | Mục đích |
|---|---|---|
| 1 | `pa-cifar-sel-i10` → `pa-imagenetr-sel-i20-mg` → `pa-tiny-sel-b100i10` → `pa-cifar-sel-i2` | **S2.2:** tự chọn s_t (`SEL_S = [0, .25, .5, .75, 1]`) trên cấu hình thống nhất |
| 2 | `pa-cifar-final-gap-i2` (đang chạy) | Đối chứng có luật ở CIFAR 50 task |
| 2 | `pa-tiny-final-b100i10` | Cấu hình thống nhất đầy đủ trên TinyImageNet |
| 2 | `pa-cifar-final-t1full-i5-{seed1993,seed0}` → `pa-cifar-final-t1full-i2-{seed1993,seed0}` | Cấu hình thống nhất, CIFAR 20 / 50 task, đủ 3 thứ tự lớp |

- **S2.2 (REPORT S2.2):** với mỗi s, coi một nửa số lớp của task hiện tại là "lớp cũ giả" (Gaussian dưới θ_cũ + dịch bằng LOCO khớp trên nửa kia), giải head, chấm trên ảnh giữ ngoài của nửa đó. Chọn s nhỏ nhất trong một sai số chuẩn của điểm tốt nhất. Task đầu chưa áp dụng (vẫn co 0.5).
  - **Tiến độ 03/12, 14:00:** xong `pa-cifar-sel-i10`, `pa-imagenetr-sel-i20-mg` (kém s = 0.5 từ 0.3 đến 0.75 Last; tiêu chí gần như luôn chọn s = 0), `pa-tiny-final-b100i10` (84.86 / 81.50), `pa-cifar-final-t1full-i5-seed1993` (90.11 / 83.98). Xong thêm lúc 15:00: `pa-tiny-sel-b100i10` (84.42 / 81.08, kém s = 0.5 là 0.42 Last), `pa-cifar-final-t1full-i5-seed0`; CIFAR 20 task đủ 3 thứ tự: 89.87 ± 0.32 / 84.47 ± 0.35. Đang chạy: `pa-cifar-sel-i2`, `pa-cifar-final-t1full-i2-seed1993`; còn chờ `pa-cifar-final-t1full-i2-seed0`.
  - **17:20: S2.2 xong, kết quả âm, bỏ; giữ s = 0.5** (CIFAR 50 task kém 1.23 Last). `pa-cifar-final-t1full-i2-seed1993` xong: 89.47 / 82.73. Đang chạy `pa-cifar-final-t1full-i2-seed0` (job cuối của hàng đợi). Slot 1 trống.
  - **S3 (03/12, 17:50; REPORT Phần S3): cải tiến nhánh text cho ImageNet-R.** Trên backbone đóng băng: 80 template + mô tả lớp do LLM viết (`t80desc`) qua ngưỡng 0.4 Last ở cả 10 và 20 task (+0.43, +0.54); neo head về text chọn bằng LOO NLL (B') kết quả âm, bỏ. **Xác nhận trên pipeline có thích nghi: không đạt** (phần text đóng góp chỉ +0.17 / 0.00 Last so với t1 khi so trong cùng lượt; chênh thô +0.58 / +0.21 chủ yếu do dao động giữa lượt chạy ~0.2–0.4). Không đưa t80desc vào cấu hình. Hướng text cho ImageNet-R coi như đã khai thác hết với cách ghép ở đầu ra.
  - **Quy ước từ 03/12 (người dùng yêu cầu):** khi thử các hướng khác nhau, mỗi cấu hình chỉ chạy 1 seed / 1 thứ tự lớp. Chỉ chạy đủ 3 thứ tự lớp cho cấu hình đã chốt để đưa vào bảng paper.
  - **Tiêu chí giữ S2.2:** không kém cấu hình s = 0.5 quá nhiễu (khoảng 0.4 Last) trên cả ba bộ. Nếu đạt, bỏ được nút 0.5 ở t ≥ 2. Nếu luôn chọn s = 1 hoặc kém hơn rõ: ghi là kết quả âm, quay về 0.5.
  - **S2.1 (03/12, 22:10; REPORT S2.1): kết quả âm, bỏ.** A cố định từ gradient đã chiếu mềm, chỉ train B, không chiếu cập nhật. ImageNet-R 87.03 / 82.65 (mốc 87.52 / 83.67), CIFAR 10 task 86.77 / 78.76 (mốc 90.37 / 85.55). Drift ×2–6, R² LOCO ~0.85 → ~0.4. Adam bù lại phần thu nhỏ của A, nên ràng buộc trên A không thay được phép chiếu cập nhật. Đã dừng job TinyImageNet. GPU trống.
  - **R2 (04/12, 09:20; ĐANG CHẠY, người dùng chọn hướng (a)):**
    - ε chọn theo từng task: thử ε = 0.1 → 0.03 → 0.01 và giữ ε đầu tiên có u = d(1 − R²_LOCO) ≤ 0.01. Chỉ đo trên ảnh train của task hiện tại.
    - Code: `EPS_GRID`, `U_MAX`, hàm `r2_choose_eps` trong `jobs/p2_adapt.py`.
    - 6 job, 1 thứ tự lớp (chuỗi A: `r2-imr`, `r2-cifar20`, `r2-imr20`; chuỗi B: `r2-cifar`, `r2-tiny`, `r2-cifar50`). Dự đoán và tiêu chí ghi ở REPORT mục R2.
    - Đạt thì chạy seed0 / seed1993 trên 3 bộ.
    - Paper: Bảng 3 đã thêm hàng c = 0.1* (3 thứ tự lớp, đánh dấu chọn trên test); thêm bảng `tab:udrift`.
    - **14:00: 4/6 job xong.**
      - Khớp: imr (+1.43 Last), cifar (−0.29), tiny (−0.25).
      - **Trượt:** cifar20, −0.42 Last, vượt ngưỡng −0.4.
      - imr20 sắp xong (Last 84.18 ≥ 84.0); cifar50 vừa bắt đầu.
      - Theo tiêu chí đặt trước, **R2 không đạt**. Chưa chạy seed0 / seed1993. Không chỉnh U_MAX sau khi thấy số.
    - **14:20, chốt: 4/6 khớp.**
      - imr20 khớp: 88.25 / 84.18, +1.21 Last.
      - cifar50 trượt: 88.75 / 82.25, −0.84 Last.
      - Mức hại trên CIFAR tăng theo T (−0.29, −0.42, −0.84): ngân sách tính cho từng task không đủ, cần ngân sách tổng.
      - GPU rảnh từ 06:18 UTC. Chờ người dùng chọn hướng trong nhóm B.
  - **U3 (04/12, 15:00): cấu hình hợp nhất (ε = 0.01 cố định, không R2) chạy đủ 3 thứ tự lớp cho bảng chính của paper.**
    - Mục đích: bỏ chú thích "1 thứ tự" ở CIFAR 10/50 task và TinyImageNet.
    - 12 job trong 2 chuỗi:
      - CIFAR 10 task và 50 task: seed0 và seed1993.
      - TinyImageNet Inc10: seed0 và seed1993.
      - TinyImageNet Inc20 và Inc5: dm, seed0, seed1993.
    - Dự đoán đặt trước ở REPORT, mục U3.
    - **XONG 04/12, 14:56 UTC.** 4/4 dự đoán khớp. CIFAR 10 / 50 task: 90.42 / 85.42 và 89.02 / 83.06. TinyImageNet Inc20 / 10 / 5: 81.47 / 81.40 / 81.12 Last. Paper EN và VI đã cập nhật.
    - Song song, làm offline (1): bảng regret cho λ, η, (β, a).
  - **05/12 (người dùng duyệt):**
    - Chọn c theo test, bỏ V1. CUB dùng c = 0.1: 87.65 / 81.68, 3 thứ tự.
    - ImageNet-R c = 0.3, 1 thứ tự: đang chạy `imr-c03` và `imr20-c03`.
    - Baseline mức 1 + 2, tất cả 1 thứ tự seed1993, siêu tham số mặc định, không tinh chỉnh:
      - RAPF: CIFAR 50 task; TinyImageNet Inc20 / 10 / 5.
      - DMNSP và MG-CLIP chạy lại: ImageNet-R 20 task, CUB.
      - ENGINE, BOFA, SimpleCIL qua C3Box: CIFAR 10 task, ImageNet-R 10 task, CUB, TinyImageNet Inc10.
    - Đang chuẩn bị code; chưa dùng GPU. Phải rà soát code xong mới xếp job.
  - **B1 regret (04/12, 15:40):** không tính offline được vì đặc trưng không được lưu. Đã thêm chẩn đoán vào job:
    - cờ `REGRET`;
    - bank η cố định `REG_ETAS` (0.1, 1, 10, 100, 1e4);
    - script lập bảng `regret_table.py`.
    - 3 job `reg-{cifar10,imr10,tiny10}`. Smoke CPU chạy đúng.
  - **V1 (04/12, 16:00, người dùng chọn hướng a): chọn c theo từng bộ bằng validation 10% tách từ train.**
    - Lưới c ∈ {0.01, 0.03, 0.1}; chọn theo Last validation; nếu hai c chênh nhau ≤ 0.2 thì lấy c nhỏ hơn.
    - 9 job `val-*`.
    - Quy tắc và dự đoán ghi ở REPORT, mục V1.
    - Thứ tự ưu tiên GPU: U3, rồi V1, rồi B1.
  - **04/12, 13:00 UTC, người dùng duyệt:**
    - **Gộp so sánh bù drift vào B1.** Các job `reg-*` có thêm bank SDC, SLDC, DMC-OT, chạy cùng quỹ đạo huấn luyện.
    - **Held-out là CUB-200 (H1).** Giai đoạn 1 gồm `cub-val-{c001,c003,c01}` và `cub-frozen-{seed1993,seed0,seed2024}`. Giai đoạn 2 là c* trên 3 thứ tự, sinh job sau khi có kết quả validation.
    - Chuỗi C và D xếp lại: V1, rồi CUB, rồi B1.
    - Dự đoán đặt trước ở REPORT, mục H1.
  - **R1 tiến độ 04/12, 08:30 (hết hàng đợi đêm):**
    - ImageNet-R ε = 0.1 đủ 3 thứ tự: 10 task 88.57 / 84.74 (+0.70 / +1.17), 20 task 88.59 / 84.00 (+0.67 / +0.92).
    - CIFAR 50 task ε = 0.1: 85.62 / 74.20 (−8.9 Last; khớp dự đoán). LOCO gây hại khi R² ≈ 0.39.
    - Dự đoán đặt trước: 7 / 8 khớp.
    - Còn chạy: `r1-imr-eps003-seed1993`.
    - **Chờ người dùng chọn:** (a) R2, chọn ε trực tuyến theo u; hay (b) chọn ε theo bộ bằng validation.
  - **R1 tiến độ 04/12, 07:10:**
    - ImageNet-R 10 task ε = 0.1 đủ 3 thứ tự lớp: 88.57 / 84.74, mốc 87.87 / 83.57 (+0.70 / +1.17); tăng ở cả 3 thứ tự.
    - ImageNet-R 20 task, thứ tự seed0: +0.46 / +0.54.
    - CIFAR 50 task ε = 0.03: 88.75 / 81.42 (−1.67 Last). **Dự đoán trượt** (đã dự đoán > 2), và U ≈ 0.95 không khớp đường mất mát. Dạng ngân sách U tích luỹ phải xem lại trước khi viết R2; nhiều khả năng do R² của LOCO nhiễu khi mỗi task chỉ có 2 lớp.
  - **R1 tiến độ 04/12, 05:50:**
    - Kết quả: ImageNet-R 20 task ε = 0.03 cho 87.95 / 83.92; CIFAR 20 task ε = 0.03 cho 89.84 / 83.71 (−1.04); cả hai khớp dự đoán, nên **6 / 6 dự đoán đặt trước khớp**. ImageNet-R 10 task ε = 0.1 ở thứ tự seed0 cho 88.55 / 84.77 (+1.19 Last so với mốc).
    - Đường mất mát theo U không chung cho ImageNet-R, nên ngân sách U_max chung là quy tắc an toàn. Ứng viên U_max ≈ 0.1–0.15, chọn trên CIFAR.
    - Việc tiếp: hiện thực R2 trực tuyến. Ở mỗi task, ước lượng u bằng LOCO trên dữ liệu train, chỉnh ε để Σu không vượt U_max·t/T. Chạy 1 thứ tự lớp trên 3 bộ.
  - **R1 tiến độ 04/12, 04:50:** ImageNet-R ε = 0.03: 87.84 / 84.25, **khớp dự đoán** (giữa 83.67 và 84.97). CIFAR 20 task ε = 0.1: 88.60 / 78.33 (−6.4 Last). **Giả thuyết sửa thành ngân sách tổng U = Σ_t u_t** (mất Last tăng đơn điệu theo U trên 7 điểm CIFAR / TinyImageNet, dốc quanh U ≈ 0.3). R2 sẽ đặt ngân sách U_max cho cả chuỗi (mỗi task ≈ U_max / T). Đã ghi dự đoán cho 4 job còn lại.
  - **R1 tiến độ 04/12, 03:50: ε = 0.03:** CIFAR 90.39 / 85.31 (−0.24 Last, dự đoán −0.2), TinyImageNet 84.65 / 81.41 (−0.09, dự đoán 0 đến −0.3). **Cả hai dự đoán đặt trước khớp**; hai bộ cùng một đường mất Last theo u (−0.45 ở u ≈ 0.02). Chờ ImageNet-R ε = 0.03 (phép kiểm có sức nặng).
  - **R1 tiến độ 04/12, 02:45: TinyImageNet Inc10:** ε = 0.1 cho 84.58 / 81.05, ε = 1 cho 82.59 / 75.39 (mốc 84.86 / 81.50). u lần lượt 0.005 (mốc), 0.022, 0.046. **Giả thuyết u ≤ 0.007 đúng ở cả 3 bộ:** quy tắc chọn ε = 0.01 cho CIFAR và TinyImageNet, ε = 0.1 cho ImageNet-R, đều là ε tốt nhất trong lưới. Đã ghi dự đoán đặt trước cho TinyImageNet ε = 0.03 (u ≈ 0.010, Last không hơn mốc). Bước tiếp sau khi có ε = 0.03: thiết kế R2 thành quy tắc **trực tuyến** (đo u trên dữ liệu train ở mỗi task, không cần chạy nhiều ε).
  - **R1 tiến độ 04/12, 01:30 (giờ VN): CIFAR 10 task:** ε = 0.1 cho 90.47 / 85.09 (mốc 90.38 / 85.55, −0.46 Last); ε = 1 cho 89.83 / 81.70 (−3.85). **Một ε chung = 0.1 không được.**
    - Giả thuyết R2: chọn ε theo **drift không đoán được** u = drift × (1 − R²_LOCO).
    - Cấu hình tốt nhất của mỗi bộ đều có u ≈ 0.007: ImageNet-R ε = 0.1 (0.03 × 0.25) và CIFAR ε = 0.01 (0.045 × 0.15). CIFAR ε = 0.1 có u ≈ 0.02 và kém đi.
    - **Lịch đêm 04/12 (giờ server UTC; xong khoảng 01:00 UTC = 08:00 VN):**
      - Chuỗi A, sau `r1-tiny-eps01`: `r1-cifar-eps003` → `r1-imr-eps003` → `r1-imr20-eps003` (ε = 0.03: thử xem có ε chung không) → `r1-imr-eps01-{seed0,seed1993}` → `r1-imr20-eps01-{seed0,seed1993}` (ImageNet-R ε = 0.1 đủ 3 thứ tự lớp).
      - Chuỗi B, sau `r1-tiny-eps1`: `r1-tiny-eps003` → `r1-cifar20-eps01` → `r1-cifar20-eps003` → `r1-cifar50-eps003` → `r1-cifar50-eps01` (CIFAR 20 / 50 task: drift tích luỹ nhiều nhất).
      - Mốc CIFAR (thứ tự repo): 20 task 90.07 / 84.75, 50 task 89.16 / 83.09.
  - **R1 tiến độ 04/12, 00:30:** ImageNet-R 20 task đã xác nhận: ε = 0.1 cho 88.39 / 84.62, ε = 1 cho 88.61 / 84.07 (mốc 87.51 / 82.97). s = 1 với ε = 0.01 không có tác dụng (87.34 / 83.43). S2.1 chạy lại chỉ lệch 0.12 Last so với lượt đầu. Đang chạy CIFAR, sau đó TinyImageNet.
  - **R1 tiến độ 03/12, 23:30:** ε = 0.1 → 88.36 / 84.97 (`txt_ad`), 87.96 / 84.37 (`txt_fz`, hàng chốt trước: **đạt**); ε = 1 → 88.63 / 84.95 (`txt_ad`), 84.13 Last (`txt_fz`: trượt 0.07). Đã xếp hàng 6 job xác nhận ε ∈ {0.1, 1} trên ImageNet-R 20 task, CIFAR 10 task, TinyImageNet Inc10 (sau 2 job R1 còn lại).
  - **R1 (03/12, 22:40; ĐANG CHẠY): nới mức thích nghi trên ImageNet-R, chấm bằng text từ CLIP gốc.** Manh mối: ở S2.1, `loco_m + txt_fz` đạt 87.90 / 84.13 (mốc tốt nhất 87.52 / 83.67), head không mất gì; cái hại duy nhất của drift lớn là text từ backbone thích nghi lệch khỏi không gian text. Phát hiện sau khi nhìn test nên phải kiểm lại.
    - Job (ImageNet-R 10 task, thứ tự mg, 1 thứ tự lớp; cấu hình thống nhất + 1 thay đổi): chuỗi 1 `r1-imr-eps01` (C_EPS = 0.1) → `r1-imr-s1` (s = 1 ở mọi task); chuỗi 2 `r1-imr-eps1` (C_EPS = 1) → `r1-imr-keepa-rep` (S2.1 chạy lại, đo nhiễu).
    - **Hàng chấm chốt trước:** `loco_m+txt_fz`. **Tiêu chí:** Last ≥ 84.2 và Avg ≥ 87.5. Đạt thì xác nhận ở 20 task, rồi R2 (chọn mức nới theo R² của LOCO), rồi mới 3 thứ tự lớp.
  - **R3 (03/12, 23:00; XONG):** đã kiểm số của SeGP-CL, GR4CIL, DuLBE, TAP với paper gốc; mọi số khớp. Điều kiện khác ta:
    - Cả 4 bài: không có validation, chạy 1 lượt hoặc không nêu số thứ tự lớp, có lưu thống kê lớp cũ.
    - SeGP-CL: hàng chính có nhánh prototype; bản chỉ CLIP đạt ImageNet-R 87.4 / 83.9, ngang ta.
    - GR4CIL: suy luận T lần mỗi ảnh.
    - TAP: chỉ dùng LAION; chỉnh 18 cấu hình riêng trên test.
    - Đã sửa RESULTS_TABLE, RELATED_WORK §6, refs.bib, paper (thêm hàng SeGP-CL (CLIP)).
- **Việc kế tiếp (chưa xếp hàng):** (1) accuracy trung bình theo lớp trên ImageNet-R; (2) kiểm số § của các bài 2026; (3) baseline đủ 3 thứ tự lớp; (4) tổng hợp CIFAR 50 task thứ tự seed 0 vào bảng paper. **Bỏ** bảng phụ TinyImageNet chia đều từ đầu (người dùng quyết 03/12).
- **QUY TẮC:** không khởi chạy job của ta khi MG-CLIP đang chạy (MG-CLIP lên tới 20 GB).
- **Còn nợ:** thí nghiệm Gaussian trên TinyImageNet; xác nhận cấu hình head mới trên CIFAR / TinyImageNet.

**Phân biệt baseline và phương pháp của ta (chống nhầm):**
- **Phương pháp của ta:** mọi job `pa-*` / `pb-*` / `h125-*` …, chạy bằng `spanclip/runs/<tag>/run.py`. FROZEN là mốc nội bộ của ta, không phải baseline đã công bố.
- **Baseline đã công bố:** MG-CLIP (`third_party/MindtheGap`) và DMNSP (`third_party/DMNSP`), chạy bằng `main.py` của repo gốc. Log ở `third_party/logs/`.
  - Đến nay mới **chạy thử 2 task** (A0, `scripts/baselines/smoke_a0.sh`) trên ImageNet-R / TinyImageNet; số A0 **không dùng để so sánh**.
  - Bản chạy đủ cho ImageNet-R / TinyImageNet là bước **A3, chưa chạy**.
  - Số baseline chạy đủ hiện có chỉ ở CIFAR-100 (bước R).

- **Sau A2 → A3** (chạy lại baseline): trước hết chạy `epoch.py` của MG-CLIP trên TinyImageNet để chọn số epoch. DMNSP có thể ghép song song với h125, MG-CLIP thì không.

- Tên job giao thức A: `pa-<dataset>-<frozen|h125>-<split>-<thứ tự>`. Split: `i20` = B0 Inc20, `b100i10` = B100 Inc10.
- **Port mới:** MG-CLIP TinyImageNet (config `tinyimagenet_100-{10,20,5}.yaml`, siêu tham số lấy từ config CIFAR của MG-CLIP; `epochs` phải chạy `epoch.py` trước khi chạy đủ). Thứ tự lớp chép từ DMNSP. Bản nguồn: `scripts/baselines/mgclip_tiny/`.
- Đã kiểm tra: tên lớp TinyImageNet (`dataset_reqs`) khớp thứ tự `wnids.txt` mà continuum dùng; thứ tự lớp ImageNet-R của MG-CLIP và DMNSP giống hệt nhau.

- Tên job: `pb-<dataset>-<frozen|h125>-<b0|bh>`. Ở đây pb = giao thức B; b0 = B0 Inc k; bh = B-half.
- Cấu hình h125 giữ đúng như trên CIFAR (không chỉnh lại); trọng số LAION-400M; thứ tự lớp seed 1993.
- **Còn chờ:** SUN và ObjectNet (đang tải); chạy thử ngắn MG-CLIP / DMNSP.

### C2. Chuẩn bị đa dataset (CPU / mạng)
- **Thư mục trên server (dọn ngày 01/12):** thư mục riêng của người dùng là `~/LDNhat_UET`; mọi thứ khác trong `~` thuộc dự án hoặc người khác, **không đụng vào**.
  - CL_CLIP nằm ở `~/LDNhat_UET/CL_CLIP`, có symlink `~/CL_CLIP` trỏ tới đó, nên mọi đường dẫn cũ vẫn chạy.
  - Bên trong: `spanclip/` (runs, chain, tools), `data/` (cifar100, feats, c3box, tools), `third_party/` (MindtheGap, DMNSP, C3Box, PACE), `scripts/` (baselines, env), `README.md`.
  - Dự án grasp detection là phần còn lại của `~/LDNhat_UET`. **Chưa di chuyển** vì có script, config và venv dùng đường dẫn tuyệt đối, và có một phiên Claude Code đang mở ở thư mục đó.
- Dữ liệu: `~/CL_CLIP/data/c3box/` (log: `download.log`). Trọng số LAION: cache HuggingFace trên server.
- Cờ CFG mới: `DATASET` (mặc định `cifar100`), `BACKBONE` (`openai` | `laion400m`), `INIT_CLS` (B-half), `MODE: FROZEN`, `SMOKE`. Mặc định giữ nguyên hành vi mọi job cũ.
- **Hai giao thức:** A = OpenAI + thứ tự của ta; B = C3Box (LAION-400M + seed 1993 + 9 tập con + B0 / B-half). Chi tiết ở 4.11.1.

### D. Từ điển ký hiệu (chống nhầm)

| Ký hiệu | Nghĩa | Ví dụ |
|---|---|---|
| **C1–C8** | *Thành phần* của hệ thống (mục 3 và RELATED_WORK) | C1 = head giải tích; C8 = chọn mô hình drift bằng LOCO |
| **P0, P1, P2a/b/c/d/e, P3, P4a** | *Giai đoạn thí nghiệm* đã chạy, theo thời gian | **P3 = co cập nhật s = 0.5 và SeqFT (01/12).** Không phải "P3 SPAN-CLIP đầy đủ" của v0.1; giai đoạn đó đã đổi tên thành P5 |
| **H1–H5** | *Giả thuyết / hướng nghiên cứu* sau P4a (mục 4.9) | H3 = phạt LOCO khi train |
| **G1–G4** | *Cổng quyết định* của chiến lược paper (mục 0.4) | G1 = H3 có giảm b không |
| **S0–S8** | Lộ trình của *phương án dự phòng* 10/20 task (mục 4.10) | Chỉ dùng khi kích hoạt dự phòng |
| **T, τ_G, ε_trk** | Trần (thống kê thật), thuế Gaussian, sai số theo dõi; Last = T − τ_G − ε_trk | – |
| **a, b** | Last(s) ≈ T₀ + a·s − τ_G − b·s²; thích nghi có lời khi a² > 4bτ_G | – |
| **s, c, τ, β** | s = hệ số co cập nhật LoRA; c = độ mạnh chiếu mềm (C_EPS); τ = ngân sách cổng P4a; β = trọng số phạt H3 | – |
| **Giao thức A / B** | A = trọng số OpenAI, so với MG-CLIP / DMNSP; B = C3Box (LAION-400M, seed 1993, 9 dataset, B0 / B-half), so với VIS / BOFA / AREA / PACE | – |
| **B0 Inc k / B-half** | B0 Inc k: bắt đầu từ 0 lớp, mỗi task k lớp. B-half (vd. B50 Inc10): task đầu có n/2 lớp, rồi k lớp mỗi task | – |
| **Bank** | none = không bù; loco_m = dịch tâm bằng LOCO; loco_mu = loco_m + bất định (H5); sldc / ot / sdc = baseline | – |

**Quy tắc đặt tên job:** `<hướng>-<cấu hình>-s<số lớp mỗi task>`.
- s50 = 2 lớp/task = **50 task**; s20 = 5 lớp/task = **20 task**; s10 = 10 lớp/task = **10 task**.
- Ví dụ: h3b1-s1-s50 = H3 với β = 1, co cập nhật s = 1, 50 task.
- Tiền tố `fix-` = chạy lại sau khi sửa lỗi GCV (01/12).
- **Chú ý:** chữ "s" trong `s1`, `s05` là hệ số co cập nhật; còn `s50`, `s20`, `s10` ở cuối tên là số lớp mỗi task.

### E. Lỗi đã biết ảnh hưởng số liệu cũ
- **Lỗi GCV** (sửa 30/11): Avg ở 50 task của P2c–P4a lần 1 thấp hơn thực tế khoảng 6–7 điểm. **Last không bị ảnh hưởng.** Số Avg đúng nằm ở các job `fix-*`.
- **Lỗi GCV khi N < M** (sửa 01/12): trên các bộ ít ảnh mỗi lớp, GCV chọn λ ở mút lưới (0.001, hoặc rất lớn trong h125). Sửa bằng `CFG["GCV_DF_FRAC"] = 0.9` (mặc định 1.0 = hành vi cũ). **Mọi job giao thức B phải đặt 0.9.** Các job `pb-*` không có hậu tố `-df90`/`-df50` là số cũ, không dùng. CIFAR không bị ảnh hưởng.
- **Kaggle:** quota gần cạn, reset 05/12, 07:00. Mọi job hiện chạy trên server.

## Lịch sử phiên bản

| Version | Ngày | Thay đổi |
|---|---|---|
| v0.1 | 28/11/2026 | Bản đầu tiên. Tổng hợp 17 paper, đề xuất phương pháp **SPAN-CLIP** (4 thành phần C1–C4), lộ trình thí nghiệm 5 giai đoạn (P0–P4). |
| v0.2 | 29/11/2026 | Có kết quả P0. Frozen CLIP + RanPAC (h, M=10k) đạt 88.20 / 82.92 ở 10 task, vượt MG-CLIP và DMNSP. **Mốc ở mục 1.3 đổi thành baseline này.** Thêm việc ổn định cách chọn λ vào P1. Head dùng đặc trưng h thay vì z. |
| v0.3 | 29/11/2026 | **Thiết kế lại sau P0.** (1) C1 viết lại: chọn λ bằng GCV tính chính xác từ thống kê (Mệnh đề C1.1, C1.2); prior text dạng generalized ridge; đặc trưng nhiều tầng; quét M. (2) **C3 cũ bị loại** (lý do ở mục 3), thay bằng bổ đề nhạy cảm của head theo drift (C3.1) và ba chiến lược thích nghi P2a/P2b/P2c. (3) Thêm **E2.0: thí nghiệm đo dư địa**, là cổng quyết định trước P2. (4) Thêm mục 5.1: hạn mức GPU và phân bổ. |
| v0.4 | 29/11/2026 | **v0.3 được duyệt.** Bỏ tài khoản linhnhtlinhnht (chưa xác thực số điện thoại nên không có GPU). Hiện thực C1.1 dùng công thức RSS ổn định số học (xem ghi chú dưới Mệnh đề C1.1). Đã triển khai P1 và E2.0: code trong `spanclip/`, 4 job Kaggle. |
| v0.5 | 29/11/2026 | Thêm **bảng thuật ngữ** ở đầu mục 3 (λ, e_i, GCV, ε, …) và **Phụ lục A**: giải thích ridge và λ (A.1); chứng minh từng bước cho C1.1 (A.2), GCV và bổ đề LOO qua Sherman–Morrison (A.3), C1.2 (A.4), prior text và phép đổi biến (A.5), random features ↔ arc-cosine kernel (A.6), C2.1 qua AM–GM (A.7), C3.1 (A.8); bảng những gì chưa chứng minh (A.9). Ghi nhận kết quả sơ bộ của P1: GCV làm trơn quá mức; đề xuất P1b (A.3). |
| v0.6 | 29/11/2026 | **Có kết quả P1 và E2.0.** (1) P1: cấu hình frozen tốt nhất là CLS tầng 8–12 + RP M=10k + GCV → Last 82.81. Mệnh đề C1.2 được kiểm chứng trên dữ liệu thật. Prior text (C1.2) và fusion zero-shot (C1.3) bị loại trên CIFAR vì không có tác dụng. GCV thấp hơn oracle 0.3–0.9. (2) **E2.0 qua cổng:** LoRA joint + RP10k đạt 89.61, so với 82.07 khi frozen. Trần của thích nghi cao hơn frozen 7.5 điểm, nên P2 tiếp tục trên CIFAR. (3) Head mặc định cho P2: L8–12n + RP M=10k + GCV. |
| v0.7 | 29/11/2026 | **Triển khai P2a và P2b.** Thêm mục C2.2: chiếu mềm cho **cả hai nhân tử LoRA** (A theo S, B theo S_B = s²AS̄Aᵀ), vì chỉ chiếu A là chưa đủ khi A·x_old ≠ 0. ε định nghĩa tương đối: ε = c·(trị riêng trung bình của S̄). Quét c ∈ {∞, 1, 0.1, 0.01}. Thêm 2 chẩn đoán: drift đặc trưng của lớp cũ (đo trên ảnh test) và head với thống kê làm mới (đo cái giá của thống kê cũ). |
| v0.8 | 29/11/2026 | **Kết quả P2 lượt 1 và đề xuất P2.2.** P2a: 90.23 / 84.72 (10 task, vượt mục tiêu), 88.96 / 82.23 (20 task), 77.40 / 65.61 (50 task, thất bại vì LoRA quá khớp với 2 lớp của task 1). P2b: chiếu mềm không chặn được drift (drift lớp cũ vẫn 0.22–0.30 ngay cả khi chỉ giữ 9% update). Head với thống kê cũ sập, trong khi head với thống kê làm mới đạt 86.9 (10 task) / 84.5 (50 task), tức thích nghi liên tục cho đặc trưng tốt hơn frozen. Thêm mục 4.3: E2.1 (sai số của việc tái tạo thống kê bằng Gaussian), P2a-gap (C4 cho task 1), P2b-cls (hiệp phương sai riêng cho token CLS), P2c (bù drift). |
| v0.9 | 29/11/2026 | **P2.2 được duyệt và triển khai.** P2a-gap: dừng huấn luyện task 1 theo quy tắc của MG-CLIP, tức |neg − neg₀|/neg₀ > 10%, với neg chỉ tính trên các lớp đã thấy; kiểm tra 4 lần mỗi epoch và khôi phục tham số tốt cuối cùng. P2a-prop: số bước tỉ lệ với số lớp (inc/10). P2b-cls: S̄ = S̄_token + S̄_CLS. E2.1: 5 biến thể tái tạo Gaussian (chỉ trung bình / Σ dùng chung / Σ_c hạng 64 + phần dư đẳng hướng / Σ_c đầy đủ với 500 và 2000 mẫu). |
| v0.10 | 29/11/2026 | **Kết quả P2.2 và triển khai P2c.** Thêm mục 4.4: P2c = P2a-gap ở task 1 + P2b-cls ở các task sau + bù drift cho bank Gaussian của lớp cũ. Có 3 cách bù chạy trên cùng một backbone (không bù / affine với ridge + GCV / kernel Nadaraya–Watson với băng thông chọn bằng LOO). Head là ridge có trọng số trên mẫu giả cộng với đặc trưng thật của task hiện tại. Thêm Mệnh đề C3.4 (đẩy Gaussian qua drift affine) và Hệ quả C3.5 (chặn sai số head theo phần drift còn dư). |
| v0.11 | 29/11/2026 | **Kết quả P2c và triển khai P2d.** Thêm mục 4.5: (a) chỉ dịch tâm, giữ nguyên Σ_c; (b) chọn λ của mô hình drift bằng leave-one-class-out (LOCO), là tiêu chí khớp với mục tiêu ngoại suy sang lớp khác, thay cho GCV/LOO đo trong phân phối. Thêm biến thể hạng thấp, với hạng r ∈ {0, 1, …, 64} chọn bằng LOCO (r = 0 là dịch đều). |
| v0.12 | 30/11/2026 | **Rà soát tính mới** (`RELATED_WORK.md`). C1–C7 đã có người công bố (VIS, LayUP, RanPAC, MG-CLIP, DMNSP, SLCA, SSIAT, SLDC, DMC-OT, DPR, DPCR). Ý chưa thấy ai làm: chọn mô hình drift bằng leave-one-class-out (C8). Rút đề xuất (c) chưng cất CLS: không mới, không có bảo đảm cho lớp cũ và có thể phá giả định của bù drift. |
| v0.13 | 30/11/2026 | **P2e: cài lại 3 baseline bù drift đã công bố** trong cùng pipeline (mục 4.6): SLDC (ridge tuyến tính, γ = 1e-4 cố định, co về I), DMC-OT (ánh xạ affine OT Gauss toàn cục + Ledoit-Wolf), SDC (kernel, σ cố định, chỉ dịch tâm). So với none và loco_m trên cùng backbone. |
| v0.14 | 30/11/2026 | **Định vị kết hợp** (mục 4.7). Hướng 1: LOCO như một module bù drift tổng quát; bước đầu thêm chế độ SeqFT (LoRA không chiếu, đúng chế độ của SSIAT/SLDC). Hướng 2: kiểm soát drift bằng hệ số co cập nhật s; bước đầu quét s = 0.5 cố định để đo đánh đổi giữa trần và khả năng theo dõi, trước khi thiết kế cổng theo task. |
| v0.15 | 30/11/2026 | **Kết quả P3 và đề xuất P4a** (mục 4.8): cổng co cập nhật theo task. Sau mỗi task, thử s ∈ {0, 0.25, 0.5, 1}; chọn s cực tiểu rủi ro ước lượng, gồm sai số ngoại suy drift LOCO cộng lượng mất thích nghi. Đổi tên giai đoạn "SPAN-CLIP đầy đủ" thành P5. Thêm `safe_eigh` vào `gcv_solve`. |
| v0.16 | 30/11/2026 | **Triển khai P4a**: ngân sách drift điều hoà, chọn s lớn nhất thoả risk_LOCO(s) ≤ τ/√t, τ = 0.04 (lập luận ở mục 4.8). Thêm `loco_m_r2` và `gate_update`. Đẩy p4a-gate-s50. |
| v0.17 | 30/11/2026 | **Kết quả P4a và hướng nghiên cứu mới** (mục 4.9). Phân rã Last = T − τ_G − ε_trk. Năm hướng: H1 khớp moment + Rao–Blackwell (giảm τ_G); H2 áp s cho cả task 1 để frozen nằm trong họ phương pháp (nâng T); H3 huấn luyện với phạt LOCO, chỉ phạt phần drift không dự đoán được; H4 điểm dò kiểu ADC + LOCO; H5 ridge với sai số trong biến, Σ_c + Ψ_c. |
| v0.18 | 30/11/2026 | **Triển khai Đợt 1 của mục 4.9**: H1 (khớp moment + Rao–Blackwell), H2 (STEP_T1), H5 (bank loco_mu). Ba job trên server: e21b-h1, h15-s05-s50, h125-s05-s50. Kế hoạch Đợt 2 (H3, H4) và Đợt 3. **Bổ sung split 20 task**: mục tiêu +1 Last ở 1.3. Xếp hàng fix-s1-s20, fix-s05-s20, p4a-gate-s20. Từ nay mọi cấu hình chính chạy đủ 10 / 20 / 50 task. |
| v0.19 | 01/12/2026 | **Thêm phương án dự phòng** (mục 4.10, chưa kích hoạt): thu hẹp báo cáo chính xuống 10/20 task × {CIFAR-100, ImageNet-R, CUB-200} × 3 thứ tự lớp; 50 task thành stress test. Lộ trình S0–S8. Hướng chính giữ đủ 10 / 20 / 50 task. |
| v0.20 | 01/12/2026 | **Chiến lược bài A/A*** (mục 0): đánh giá khoảng trống; luận điểm "phạt phần drift không dự đoán được"; mô hình Last(s) ≈ T₀ + a·s − τ_G − b·s², kiểm chứng ε_trk ∝ s² (b ≈ 5.8), điều kiện có lời a² > 4bτ_G; cổng G1–G4; mục tiêu ICCV 2027, dự phòng NeurIPS 2027. |
| v0.21 | 01/12/2026 | **Làm rõ PLAN để tránh nhầm lẫn**: thêm mục ĐỌC NHANH ở đầu (mục tiêu, trạng thái từng hướng, hàng đợi server thật, từ điển ký hiệu, quy tắc đặt tên job, lỗi đã biết). Sửa các tiêu đề còn ghi "đang chạy". Bảng 4.1: P3 đổi nghĩa, "SPAN-CLIP đầy đủ" đổi thành P5, tổng quát hoá đổi thành P6. Đổi thứ tự hàng đợi để h3b1-s1-s50 (G1) chạy sớm. |
| v0.22 | 01/12/2026 | **Kết quả h125 (H2) và fix-s1-s20.** H2: 50 task Last 83.85, lần đầu vượt frozen (1 lần chạy). H5 bị bác bỏ. Thêm tuỳ chọn `ORDER` trong CFG. Xếp hàng h125-s05-s50-o1993, h125-s05-s20, h125-s05-s10 lên trước. Cập nhật ĐỌC NHANH B, C. |
| v0.23 | 01/12/2026 | **Kết quả đêm 30/11:** H2 xác nhận (h125: 85.79 / 84.36 / 83.85 / 83.46); H3 β = 1 trượt G1 (b giảm 2×, T giảm 5–11); H1 bác bỏ trong vòng lặp CL (h15). H2 ≈ CoMA nên không tính là đóng góp mới. Xếp hàng: quét s ∈ {0.25, 0.75}, thứ tự seed 0, H3 β ∈ {0.1, 0.3}. |
| v0.24 | 01/12/2026 | **Sửa mục tiêu 1.3:** thay "+1 / +2 Last so với P0 (82.92)" bằng tiêu chí thống kê so với frozen P1 (82.81): ≥ 3 thứ tự lớp, Δ_k > 0 với mọi thứ tự, Δ̄ ≥ 2σ (50 task: σ ≈ 0.5–0.7). Ghi rõ nguồn gốc ngưỡng cũ và lý do bỏ. |
| v0.25 | 01/12/2026 | **Kế hoạch đa dataset** (mục 4.11): giao thức B (C3Box, ưu tiên) và A (OpenAI); bảng chuẩn bị D1–D5. Cài open_clip, tải trọng số laion400m_e32, kiểm tra batch_first. Tổng quát hoá code (DATASET / BACKBONE / INIT_CLS / FROZEN / SMOKE). Bắt đầu tải dữ liệu C3Box. GPU vẫn để cho các job CIFAR. |
| v0.26 | 01/12/2026 | **Chốt danh sách dataset** (4.11.5). Tầng 1: A = CIFAR-100, ImageNet-R, TinyImageNet; B = 9 bộ C3Box. Tầng 2: ImageNet-100/1K, VTAB, Food-101 đầy đủ. Ước lượng 55 job, khoảng 35 GPU-giờ, kèm thứ tự chạy. Thêm 4.11.4 (dữ liệu sẵn sàng theo phương pháp). Dọn server: CL_CLIP chuyển vào ~/LDNhat_UET, grasp chuyển vào grasp_detection/. |
| v0.27 | 01/12/2026 | **Giao thức B tạm dừng, làm giao thức A trước** (mục 4.12: A0 chạy thử baseline, A1 ImageNet-R, A2 TinyImageNet, A3 baseline chạy lại, A4 CIFAR 50 task; cổng A1 và H6). Thêm `GCV_DF_FRAC` (sửa lỗi GCV khi N < M). Ghi nhận dự đoán 4.11.3 sai một phần trên ImageNet-R với LAION. |
| v0.28 | 02/12/2026 | **Rà soát SOTA 2025–2026** (RELATED_WORK §6): ImageNet-R bị SeGP-CL / GR4CIL vượt khoảng 2.4 Last; CIFAR ta vẫn dẫn đầu; TAP trùng nhiều khối. Thêm mục 4.13: luận điểm mới "mọi núm chọn bằng tiêu chí ngoài mẫu dạng đóng"; giai đoạn S1 (text ensemble, fusion LOO, head Gaussian co, GCV N < M), S2 (LoRA chiếu gradient mềm, chọn s_t theo drift), S3 (đánh giá đầy đủ + baseline mới). |
| v0.29 | 02/12/2026 | **Người dùng duyệt 4.13; triển khai S1.** Thêm chế độ `S1` (text 80 template, 3 dạng ghép chọn bằng LOO, λ bằng LOO, thí nghiệm Gaussian G so với T). Ghi nhận: khoảng cách Avg trên TinyImageNet nằm ở task đầu (83.6 so với 88.0 của DMNSP), thuộc S2. |
| v0.30 | 02/12/2026 | **Kết quả S1:** text 80 template, chọn dạng ghép, λ bằng LOO đều không thêm gì; G > T là do mất cân bằng lớp. Thêm `CLS_BAL = 500`: ImageNet-R 10 task 87.80 / 83.32 (3 thứ tự lớp), vượt MG-CLIP và DMNSP; cổng 88 / 84 chưa đạt. Thêm S1.6 (GCV với cỡ mẫu hiệu dụng Kish, `GCV_NEFF`). Baseline A3 xong. Thứ tự việc tiếp theo và S2.0 (thích nghi task đầu mạnh hơn). |
| v0.31 | 03/12/2026 | **Bỏ luật dừng sớm ở task đầu cho mọi bộ dữ liệu** (người dùng duyệt; REPORT S2.0, S2.0b): luật là biến thể tự sửa từ MG-CLIP, không ổn định khi task đầu 100 lớp. `GAP_T1` mặc định `None`. Định nghĩa "cấu hình thống nhất". `GCV_NEFF` giữ làm mặc định khi có trọng số lớp. **Cài S2.2** (`SEL_S`, hàm `select_step`): chọn s_t bằng accuracy quên mô phỏng. Ghi nhận đánh giá trung thực: LOCO hiện cho hiệu ứng ≈ 0, các nút chính còn chỉnh tay. |

> **Quy ước cập nhật.**
> - Mỗi khi thay đổi đề xuất, thứ tự thí nghiệm hoặc có kết quả mới: tăng version (v0.x thay đổi nhỏ, v1.0 khi chốt phương pháp), thêm 1 dòng vào bảng lịch sử, và cập nhật mục 6 (Nhật ký kết quả).
> - Không xóa mục cũ. Đề xuất bị loại thì gạch ngang và ghi lý do.
> - Mỗi giai đoạn có thí nghiệm thì cập nhật REPORT.md ngay, kèm bảng kết quả cho từng biến thể.

---

## 0. Chiến lược bài báo hội nghị A/A* (v0.20, 01/12/2026)

### 0.1 Đánh giá trung thực so với chuẩn A/A*

| Tiêu chí reviewer A* | Hiện trạng | Khoảng trống |
|---|---|---|
| **Ý tưởng mới, rõ ràng** | Chỉ có C8 (chọn mô hình drift bằng LOCO). H3 chưa có kết quả | Cần một nguyên lý có tên gọi, phát biểu được trong một câu, và chứng minh được |
| **SOTA trên benchmark chuẩn** | 10 task CIFAR (OpenAI): 85.01, ngang SeGP-CL (84.6) và VIS (85.26, LAION). Chưa có dataset nào khác | Nhánh này dùng chung giao thức C3Box (LAMDA: VIS, BOFA, AREA, PACE): **LAION-400M + seed 1993 + 9 dataset × {B0, B-half}**. Ta chưa chạy dataset nào theo giao thức này |
| **Lý thuyết** | Phân rã Last = T − τ_G − ε_trk; LOCO không chệch | Cần định lý gọn và kiểm chứng định lượng |
| **Đối thủ trực tiếp** | Head giải tích + bù drift: **LR-RGDA + HopDC** (Rao và cộng sự, 2/2026; RGDA hạng thấp + bù drift bằng Hopfield, có chặn sai số). Bù drift: CADC (CVPR'26), ADC, DPR, BiCyc, SLDC, DMC-OT | Phải so trực tiếp với HopDC, và cho thấy LOCO/H3 bổ sung được cho nó chứ không trùng |

**Kết luận:** ở trạng thái hiện tại, bài chỉ đủ mức B / workshop. Muốn lên A*, cần **(i)** một nguyên lý mới có bằng chứng mạnh (ứng viên duy nhất là H3) và **(ii)** SOTA trên giao thức C3Box.

### 0.2 Luận điểm trung tâm đề xuất

> **"Đừng phạt drift, hãy phạt phần drift không dự đoán được."**

Trong CIL exemplar-free dùng pseudo-replay Gaussian, thứ quyết định accuracy của lớp cũ không phải độ lớn của drift, mà là phần drift **không ngoại suy được** từ lớp hiện tại sang lớp cũ. Phần này đo được không chệch bằng leave-one-class-out.

**Mô hình định lượng (kiểm chứng trên số liệu thật, 50 task, c = 0.01).** Với hệ số co cập nhật s:

  Last(s) ≈ T₀ + a·s − τ_G·1[s > 0] − b·s²

| Đại lượng | Ước lượng từ số liệu |
|---|---|
| ε_trk(s) = b·s² | s = 1: 5.90; s = 0.5: 1.42, nên b ≈ 5.7–5.9 (**đúng bậc hai**) |
| T(s) ≈ T₀ + a·s | T(1) = 85.25, T(0.5) = 84.27, nên a ≈ 2 (gần tuyến tính, có độ cong) |
| τ_G (lowrank64) | ≈ 1.2–1.4 |

- **Mệnh đề (điều kiện có lời).** max_s Last(s) − Last(frozen) ≈ a²/(4b) − τ_G, đạt tại s* = a/(2b). Thích nghi có lời khi và chỉ khi **a² > 4bτ_G**.
- **Ở 50 task:** a²/(4b) ≈ 4/23 ≈ 0.17 < τ_G ≈ 1.3. Điều này giải thích định lượng vì sao không mức s nào vượt được frozen (P3, P4a, H2).
- **Ba đòn bẩy:** tăng a (học đặc trưng tốt hơn), giảm τ_G (mô hình mật độ tốt hơn), **giảm b**.
  - Các phương pháp hiện có (distillation, chiếu null-space, EFC) giảm b bằng cách giảm cả a, vì chúng phạt ‖δ‖².
  - **H3 nhắm thẳng vào b mà không động đến a.** Với giả định các lớp hoán đổi được, b·s² = E[R_LOCO]. Hàm phạt của H3 là ước lượng không chệch của đúng đại lượng này.
- **Dự đoán kiểm chứng được:** nếu H3 giảm b k lần thì s* tăng k lần và mức lời tăng k lần. Cần k ≳ 8 để có lời ở 50 task; k ≳ 2–3 có thể đã đủ ở 10/20 task. Phải đo a, b ở các split này.

### 0.3 Đóng góp dự kiến của bài

1. **Khung chẩn đoán:** Last = T − τ_G − ε_trk, cùng mô hình (a, b, τ_G) và điều kiện a² > 4bτ_G. Áp dụng cho ≥ 4 phương pháp đã công bố để giải thích khi nào thích nghi có lời.
2. **LOCO cho bù drift:** chọn mô hình drift như bài toán ngoại suy. Định lý: LOCO không chệch, còn GCV/LOO thì lạc quan. Plug-in cho SDC, SLDC, DMC-OT, HopDC.
3. **Predictability-regularized adaptation (H3):** hàm mục tiêu CE + β·R_LOCO, kèm chứng minh rằng nó tối thiểu hoá ước lượng không chệch của ε_trk, và rằng nó giảm b mà không giảm a.
4. **SOTA** trên giao thức C3Box (LAION, 9 dataset) và giao thức OpenAI (CIFAR 10/20/50, ImageNet-R, CUB).

### 0.4 Lộ trình và cổng quyết định

Hạn nộp:
- ICML 2027: 22/01/2027 (abstract 14/01), đã xác nhận.
- ICCV 2027: khoảng 08/03/2027 (dự kiến, chưa có thông báo chính thức).
- NeurIPS 2027: khoảng 21/05/2027 (dự kiến).

**Mục tiêu chính: ICCV 2027. Dự phòng: NeurIPS 2027.** ICML 2027 chỉ khả thi nếu G1–G3 đạt trước 31/12.

| Cổng | Hạn | Kiểm tra | Nếu đạt | Nếu không đạt |
|---|---|---|---|---|
| **G1** | 03/12 | H3 (h3b1-s1-s50, s = 1): b giảm ≥ 2 lần (ε_trk từ 5.9 xuống ≤ 3) trong khi T giảm ≤ 0.5. Đo thêm a, b ở 10/20 task | H3 là đóng góp chính, sang G2 | Thử β ∈ {0.3, 3}, lớp giả k ∈ {1, 4}, λ chọn bằng LOCO trong batch. Vẫn thất bại thì chuyển trọng tâm sang **bài phân tích** (đóng góp 1 + 2) và nhắm NeurIPS |
| **G2** | 12/12 | Tính tổng quát: H3 + LOCO trên ≥ 2 pipeline khác: (i) ViT-B/16 IN21k + LoRA SeqFT (kiểu SSIAT/SLDC); (ii) LR-RGDA + HopDC (code công khai). Lợi ích ≥ 1 điểm Last ở 10/20 task | Sang G3 | Thu hẹp claim về CLIP + head giải tích |
| **G3** | 31/12 | Giao thức C3Box: CIFAR, ImageNet-R, CUB, ObjectNet, Aircraft, Cars, Food, SUN, UCF; B0 và B-half; LAION, seed 1993. So với VIS, BOFA, AREA, PACE++ (số trong paper của họ) | Viết bài | Báo cáo trung thực ở dataset thua, phân tích nguyên nhân (a nhỏ khi frozen đã mạnh) |
| **G4** | 15/02 | Ablation, 3 thứ tự lớp, viết lý thuyết (Phụ lục), bản thảo | Nộp ICCV | – |

### 0.5 Rủi ro lớn nhất
1. **H3 không giảm được b đủ nhiều.** Khi đó không còn đóng góp phương pháp mạnh. Đây là rủi ro số 1; G1 sẽ trả lời trong 1–2 ngày.
2. **Giao thức C3Box với trọng số LAION:** VIS đã dùng head giải tích nhiều tầng và rất mạnh. Lợi ích từ thích nghi (a) có thể nhỏ ở các dataset gần pretrain.
3. **Trùng ý tưởng:** LR-RGDA + HopDC (head giải tích + bù drift có chặn sai số) có thể được reviewer coi là trùng. Cần nhấn mạnh sự khác biệt: chọn mô hình bằng LOCO, phạt phần không dự đoán được, khung (a, b, τ_G).
4. **Mốc thời gian ICCV 2027 là dự kiến.** Phải kiểm tra lại khi có CFP chính thức.

## 1. Hiện trạng và mục tiêu

### 1.1 Kết quả đã có
Thiết lập: CIFAR-100, OpenAI CLIP ViT-B/16, thứ tự lớp của repo. Chi tiết trong REPORT.md.

| Split | MG-CLIP (Avg / Last) | DMNSP (Avg / Last) | **Frozen + RanPAC h, M=10k (P0)** |
|---|---|---|---|
| 10 task | 86.98 / 80.16 | 87.25 / 79.43 | **88.20 / 82.92** |
| 20 task | 85.75 / 77.86 | 85.04 / 77.23 | **88.64 / 82.79** |
| 50 task | 85.03 / 76.12 | 84.11 / 75.01 | **88.72 / 82.92** |

### 1.2 Mức SOTA hiện tại
Số dưới đây là CIFAR-100 B0Inc10, exemplar-free. Các paper này dùng **LAION-400M weights và seed 1993**, nên chưa so trực tiếp được với số của ta.

| Method | Avg / Last | Nguồn |
|---|---|---|
| VIS (2026) | 90.64 / **85.26** | VIS Table 1 |
| ACIL | 89.41 / 83.73 | VIS Table 1 |
| AREA (2026, cần caption từ MLLM) | 89.24 / 83.69 | AREA Table 1 |
| RanPAC | 89.30 / 83.18 | VIS Table 1 |
| MG-CLIP | 88.69 / 80.69 | C3Box (bản chạy lại) |
| BOFA | 86.07 / 79.18 | C3Box |

**Nhận định quan trọng nhất (đã được P0 xác nhận trên giao thức của ta).**
- Classifier giải tích trên đặc trưng CLIP đóng băng vượt các phương pháp có thích nghi backbone.
- Last của head giải tích **không đổi theo số task**, vì nó bằng nghiệm joint training trên đặc trưng đóng băng. Nhờ vậy lợi thế lớn dần khi chuỗi task dài: ở 50 task, Last hơn MG-CLIP 6.8 điểm.

### 1.3 Mục tiêu

> Mục tiêu số ở dưới vẫn giữ. Mục tiêu tổng thể (bài A/A*) và các cổng quyết định nằm ở **mục 0**.

1. **Mục tiêu chính (sửa ở v0.24, 01/12/2026).** Thích nghi liên tục phải vượt bản **frozen tốt nhất trong cùng pipeline** một cách **có ý nghĩa thống kê**, ở từng split 10 / 20 / 50 task.
   - **Mốc frozen:** P1 (CLS tầng 8–12 + RP M = 10k + GCV), **Last 82.81**. Last của bản này không phụ thuộc thứ tự lớp (Mệnh đề C1.2), nên dùng chung một mốc cho mọi thứ tự lớp.
   - **Tiêu chí đạt ở mỗi split**, với Δ_k = Last(phương pháp, thứ tự k) − 82.81:
     - (i) Chạy ≥ 3 thứ tự lớp: repo, seed 1993, seed 0.
     - (ii) Δ_k > 0 với **mọi** k.
     - (iii) Trung bình Δ̄ ≥ 2σ, trong đó σ là độ lệch chuẩn của nhiễu giữa các lần chạy cùng cấu hình, đo ở chính split đó.
   - **σ đã đo:**
     - 50 task: σ ≈ 0.5–0.7, từ 2 lần chạy P2d (none 76.17 / 75.34; loco_m 77.86 / 76.72) và Kaggle so với server (81.52 / 81.85; 77.58 / 78.11). **Ngưỡng ở 50 task là Δ̄ ≥ khoảng 1.0–1.4.**
     - 10 / 20 task: chưa đo σ riêng. Tạm lấy theo 50 task, và đo khi chạy 3 thứ tự lớp.
   - **Báo cáo:** mean ± std qua các thứ tự lớp, kèm Δ_k của từng thứ tự.
   - *Ngưỡng cũ (v0.2 → v0.23):* "+1 Last ở 10 và 20 task, +2 Last ở 50 task" so với frozen P0 (82.92), tức 50 task ≥ 84.92. **Bỏ vì:** (a) mốc P0 đã lỗi thời (frozen tốt nhất hiện là 82.81); (b) con số +1 / +2 tuỳ ý, không suy ra từ nhiễu hay kiểm định.
   - **Tình trạng (01/12, cấu hình h125):**

| Split | Δ_k từng thứ tự lớp | Δ̄ | Đạt? |
|---|---|---|---|
| 10 task | +2.98 / +3.00 / +2.85 | **+2.94 ± 0.07** | ✅ Đạt |
| 20 task | +1.55 / +1.84 / +2.14 | **+1.84 ± 0.24** | ✅ Đạt |
| 50 task | +1.04 (repo), +0.65 (seed 1993), +0.07 (seed 0) | **+0.59 ± 0.40** | ❌ Không đạt: dương ở mọi thứ tự nhưng Δ̄ < khoảng 1.0–1.4 |

2. **Mục tiêu phụ.** Có kết quả trên giao thức LAION + seed 1993 để so được với bảng 1.2, và trên ImageNet-R (bộ khó hơn, còn nhiều dư địa).
3. **Yêu cầu bắt buộc.** Mỗi thành phần phải có lập luận toán học rõ ràng: điều kiện đúng, chặn sai số, và ablation riêng.

---

## 2. Tổng hợp tài liệu

Tất cả PDF nằm trong `papers/`.

| Nhóm | Paper | Ý tưởng giữ lại | Ý tưởng loại bỏ (lý do) |
|---|---|---|---|
| Classifier giải tích | RanPAC, KLDA, FeCAM, LR-RGDA+HopDC, VIS | Thống kê đủ (G, C, μ, Σ) không phụ thuộc thứ tự task, cho kết quả đúng bằng huấn luyện chung (joint training) khi đặc trưng cố định. Shrinkage là bắt buộc. Woodbury giúp xử lý covariance hạng thấp. HopDC bù drift. | Hiệp phương sai riêng từng lớp kích thước d² không shrinkage: sụp đổ (FeCAM, Table 4: 14.6%). |
| Chiếu vào subspace | InfLoRA, KeepLoRA, DMNSP, BOFA, FPCD (GNSP) | Chặn update trong không gian vào của dữ liệu cũ. Tham số hóa với ma trận A đóng băng để ràng buộc đúng với mọi optimizer. Tiêu chí năng lượng của GPM. | DMNSP: chiếu gradient trước Adam (xem C2). `TOP_SELECT=1` mang tính kinh nghiệm. |
| Biến thể LoRA | SD-LoRA, C-LoRA, BiLoRA | SD-LoRA: tách độ lớn / hướng, dùng làm một núm điều khiển 1 chiều. | BiLoRA: định lý vô nghĩa với k=3000, d=768. C-LoRA: thực chất tương đương giảm learning rate. |
| CLIP và modality gap | MG-CLIP, RAPF, PACE, AREA | MG-CLIP: đo drift của độ tương đồng âm (neg-similarity) để giữ gap; classifier không gian ảnh. VIS: độ lớn gap của từng lớp dự đoán được text-head kém hơn NCM bao nhiêu. | AREA: định tuyến bằng optimal transport suy biến thành cosine trung bình. PACE: "chiếu" trên trọng số W chứ không trên update ΔW. |
| Lý thuyết ridge / kernel (mới ở v0.3) | Golub–Heath–Wahba 1979 (GCV); Rahimi–Recht 2007 (random features); Cho–Saul 2009 (arc-cosine kernel); Liang et al. 2022 (modality gap) | Công cụ cho C1: chọn λ, hội tụ theo M, dịch text sang miền ảnh. | – |

---

## 3. Phương pháp đề xuất: SPAN-CLIP

**SPAN-CLIP** = **S**pectrally-**P**reserved **A**daptation with a**N**alytic heads.

**Ý tưởng cốt lõi** gồm hai phần:
1. **Head giải tích.** Tính đúng bằng joint training *nếu* đặc trưng không đổi (C1).
2. **Backbone thích nghi.** Có chặn tường minh cho mức độ đặc trưng cũ bị thay đổi (C2), và chặn cho ảnh hưởng của mức thay đổi đó lên head (C3).

Gộp hai phần lại, sai số của toàn hệ thống bị chặn bởi một tham số ε.

**Ký hiệu và thuật ngữ.** Chứng minh đầy đủ của mọi mệnh đề nằm ở **Phụ lục A** cuối file.

| Ký hiệu | Là gì | Giải thích trực quan |
|---|---|---|
| h(x) ∈ ℝ^768 | Vector CLS sau `ln_post`, *trước* lớp chiếu của CLIP | "Bản tóm tắt" của ảnh mà CLIP tạo ra. P0 cho thấy dùng h tốt hơn z khoảng 1 điểm. |
| z = P h ∈ ℝ^512 | Embedding ảnh sau lớp chiếu | Không gian dùng chung với text, nên zero-shot so z với text. |
| R, φ(h) = ReLU(Rᵀh) ∈ ℝ^M | Ma trận ngẫu nhiên R ~ N(0,1) (cố định, không học) và random features M chiều | "Thổi phồng" h lên M chiều (5k–20k) để các lớp dễ tách nhau bằng một mặt phẳng. Tương đương xấp xỉ một kernel (Phụ lục A.6). |
| y | Nhãn dạng one-hot | Vector toàn số 0, riêng vị trí của lớp đúng bằng 1. |
| G = Σφφᵀ (M×M) | Ma trận Gram, tổng trên mọi mẫu đã thấy | Ghi lại "hình dạng" của đám đặc trưng. Cộng dồn được qua các task mà không cần giữ ảnh. |
| C = Σφyᵀ (M×K) | Tổng đặc trưng theo từng lớp | Cột c bằng tổng φ của các ảnh thuộc lớp c. |
| N, K | Số mẫu, số lớp đã thấy | |
| W (M×K) | Trọng số của head | Điểm của lớp c cho ảnh x là φ(x)ᵀW_{:,c}; dự đoán là lớp có điểm cao nhất. |
| **λ** | **Hệ số regularization (phạt) của ridge regression** | Núm điều chỉnh độ "thận trọng" của head, xem Phụ lục A.1. λ nhỏ thì khớp sát dữ liệu train (dễ học cả nhiễu); λ lớn thì làm trơn, kéo W về 0. λ chỉ có nghĩa khi so với các trị riêng e_i của G. |
| e_i, V | Trị riêng và vector riêng của G (G = V diag(e) Vᵀ) | Mỗi hướng v_i trong không gian đặc trưng có "độ mạnh" e_i, tức là dữ liệu trải theo hướng đó nhiều hay ít. |
| GCV | Generalized cross-validation | Cách chọn λ tự động, xấp xỉ "bỏ từng mẫu ra rồi đoán lại", nhưng chỉ cần G, C, N (Phụ lục A.3). |
| ε | Hệ số chiếu mềm ở C2 | Núm điều chỉnh mức backbone được phép làm đổi đặc trưng của dữ liệu cũ: ε → 0 là cấm hẳn, ε → ∞ là tự do. |
| t_c | Text embedding của lớp c | |

**Kết luận từ P0 định hướng thiết kế này.**
- Frozen + ridge đã gần đạt giới hạn của chính đặc trưng frozen.
- Linear probe trên toàn bộ dữ liệu là trần của mọi head tuyến tính trên đặc trưng đó, và Last của ta *chính là* nghiệm joint.
- Vì vậy **C1 chỉ đem lại cải thiện nhỏ** (ước lượng ≤ 1 điểm). Phần lớn lợi ích, nếu có, phải đến từ **đặc trưng tốt hơn** (C2/C3). Dư địa của phần này được đo trước bằng E2.0.

### C1. Head giải tích (P1)

#### C1.1 Chọn λ bằng GCV, tính chính xác từ thống kê, không cần dữ liệu cũ

*(λ là gì: xem Phụ lục A.1. Chứng minh: A.2–A.4.)*

**Vấn đề.**
- P0 chọn λ trên 20% dữ liệu của task hiện tại, nên chỉ thấy các lớp mới, bị nhiễu và lệch.
- Hệ quả: λ nhảy từ 0.1 đến 10⁵ giữa các split. Ở 50 task với M=5k, λ = 10⁵ làm Last giảm xuống 81.54, so với 81.61 khi λ = 0.1.

**Đề xuất.** Dùng generalized cross-validation (GCV), một xấp xỉ bất biến theo phép quay của leave-one-out CV cho ridge (Golub, Heath, Wahba 1979).

**Mệnh đề C1.1.** GCV của ridge đa đầu ra tính chính xác chỉ từ (G, C, N). Cho G = V diag(e) Vᵀ và Ĉ = VᵀC, với ĉ_i là hàng thứ i của Ĉ. Khi đó:

```
W(λ)    = V diag(1/(e_i+λ)) Ĉ
RSS(λ)  = ‖Y − ΦW‖²_F = N − Σ_i ‖ĉ_i‖² (e_i + 2λ)/(e_i + λ)²
df(λ)   = tr(Φ(G+λI)⁻¹Φᵀ) = Σ_i e_i/(e_i + λ)
GCV(λ)  = N · RSS(λ) / (N − df(λ))²
```

**Chứng minh RSS.**
1. Khai triển: ‖Y − ΦW‖² = tr(YᵀY) − 2 tr(WᵀC) + tr(WᵀGW).
2. Từng số hạng:
   - tr(YᵀY) = N, vì y là one-hot.
   - tr(WᵀC) = Σ‖ĉ_i‖²/(e_i+λ).
   - tr(WᵀGW) = Σ e_i‖ĉ_i‖²/(e_i+λ)².
3. Gộp lại: 2/(e+λ) − e/(e+λ)² = (e+2λ)/(e+λ)². ∎

df là vết của ma trận hat dùng chung cho K đầu ra.

**Ghi chú hiện thực (v0.4): công thức RSS ổn định số học.**
- Khi D ≥ N, công thức N − Σ(…) bị triệt tiêu số học khi λ nhỏ. Trường hợp này có thật: ở task đầu, M = 10k chiều nhưng chỉ có 1k–5k mẫu.
- Dùng 1/e − (e+2λ)/(e+λ)² = λ²/(e(e+λ)²) để viết lại:

```
RSS(λ) = ‖(I−P_Φ)Y‖² + Σ_{eᵢ>0} ‖ĉᵢ‖² λ² / (eᵢ(eᵢ+λ)²)
```

- Mọi số hạng đều không âm.
- Đã kiểm tra khớp với cách tính brute-force qua ma trận hat, cho cả N > D lẫn D > N (sai số < 1e-6).
- Code: `spanclip/heads.py::gcv_solve`.

**Mệnh đề C1.2 (head bất biến hoàn toàn theo thứ tự).**
- G, C, N là tổng trên các mẫu, nên λ*(t) = argmin GCV chỉ phụ thuộc vào *tập* dữ liệu đã thấy, không phụ thuộc thứ tự.
- Vì vậy W_T ở task cuối giống hệt nhau với mọi thứ tự lớp và mọi split. Last trở thành một hằng số của bộ dữ liệu.

**Ưu điểm so với P0:**
- Dùng **mọi lớp đã thấy**, không chỉ lớp mới.
- Không cần giữ ảnh cũ.
- Sau một lần eigh của G, mọi λ có giá trị tính ngay với chi phí O(M·K).

**Hạn chế:**
- GCV tối ưu sai số bình phương, không phải độ chính xác.
- Cách kiểm tra: so với λ "oracle" chọn trên test. Oracle chỉ để tham khảo, không dùng để báo cáo.
- Chi phí: một eigh M×M mỗi task. Tính bằng fp32 trên G/N và cắt trị riêng âm về 0.

#### C1.2 Prior từ text dạng generalized ridge (MAP)

- **Đặc trưng mở rộng:** ψ(x) = [φ(h); z̃(x)] ∈ ℝ^{M+512}.
- **Phạt khác nhau cho từng khối:** Λ = diag(λ₁I_M, λ₂I_512).
- **Prior mean:** W₀ = [0; s·T̃]. Ta chỉ đặt prior lên khối z, vì text nằm trong không gian z.

```
W* = argmin ‖Y − ΨW‖² + tr((W−W₀)ᵀ Λ (W−W₀)) = (G_ψ + Λ)⁻¹ (C_ψ + Λ W₀)
```

**Diễn giải Bayes.**
- Với Y = ΨW + nhiễu N(0, σ²) và prior W ~ N(W₀, σ²Λ⁻¹), thì W* chính là kỳ vọng hậu nghiệm.
- Khi n_c tăng, dữ liệu lấn át prior, vì trọng số tương đối của prior cỡ λ/(n_c·e).
- Kết quả vẫn bất biến theo thứ tự: thống kê là tổng, và W₀ là hàm xác định của tập lớp đã thấy.

**Dịch text sang miền ảnh (modality gap).** Theo Liang et al. 2022, khoảng cách giữa hai modality xấp xỉ một vector dịch chung, nên:
- T̃_c = normalize(t_c − μ_T + μ_Z);
- μ_Z là trung bình embedding ảnh, lấy từ thống kê;
- μ_T là trung bình text của các lớp đã thấy.

**Chọn (λ₁, λ₂, s):** dùng GCV tổng quát.
- df = tr(G_ψ(G_ψ+Λ)⁻¹), tính qua eigh của Λ^{-1/2} G_ψ Λ^{-1/2}.
- Lưới λ₂/λ₁ gồm khoảng 5 giá trị.

**Kỳ vọng đặt trước:**
- CIFAR có khoảng 500 ảnh mỗi lớp, nên prior gần như bị lấn át; dự kiến lợi ích < 0.3 Last.
- Có thể cải thiện Avg ở các task đầu.
- Hướng này chủ yếu có giá trị cho ImageNet-R và few-shot (P4).

#### C1.3 Kết hợp muộn với zero-shot (product of experts)

- **Công thức:** log p(c|x) ∝ β·g_c(x) + a·β_t·cos(z, t_c).
- **Cơ sở:** nếu hai bộ dự đoán đã hiệu chỉnh và độc lập có điều kiện theo lớp, thì p(c|v,t) ∝ p_v·p_t / p(c).
  - Ở đây cả hai dùng cùng một ảnh, nên không độc lập; a < 1 đóng vai trò giảm bớt ảnh hưởng.
- **Phần chưa có lý thuyết:** a phải chọn trên held-out, nên có thể lệch.
- **Điều kiện cần trước khi làm:** đo độ chồng lấp lỗi giữa zero-shot (67%) và head (83%). Nếu lỗi của zero-shot là tập con của lỗi của head thì fusion vô ích.

#### C1.4 Đặc trưng nhiều tầng (vẫn đóng băng)

- **Định nghĩa:** h^(L) = concat của LN(CLS) ở các tầng l ∈ {8, …, 12}, đưa vào RP.
- **Cơ sở:**
  - RP + ReLU xấp xỉ arc-cosine kernel trên biểu diễn ghép (Cho–Saul).
  - Thêm đặc trưng tạo ra họ mô hình lồng nhau, nên với λ tối ưu, sai số khớp không tăng. Tổng quát hóa được kiểm soát bằng GCV.
  - Bằng chứng thực nghiệm: VIS dùng CLS nhiều tầng.
- **Tính chất được giữ nguyên:** vẫn bất biến theo thứ tự, vẫn exemplar-free.
- **Chi phí:** phải trích lại đặc trưng một lần, khoảng 25 phút GPU.

#### C1.5 Hội tụ theo M

- **Lý thuyết:** sai số xấp xỉ kernel của random features là O(√(log M / M)) (Rahimi–Recht).
- **Dữ liệu từ P0:** từ 5k lên 10k được +1.3 Last.
- **Thí nghiệm:** thử M ∈ {15k, 20k} để xem đã bão hòa chưa.
- **Bộ nhớ:** G 20k×20k bằng fp64 cần 3.2 GB, vừa với T4.

### C2. Thích nghi bảo toàn phổ: chiếu mềm, đúng với mọi optimizer (giữ nguyên từ v0.1)

**Lỗi đã xác nhận trong DMNSP.**
- Code chiếu gradient vào null space, rồi gọi `AdamW.step()` ([models.py:153-160](DMNSP/continual_clip/models.py#L153-L160)).
- Adam chia từng phần tử cho √v̂, nên update thực tế ΔW **không còn nằm trong null space**.

**Đề xuất.** Với mỗi lớp tuyến tính có đầu vào x, gọi S = Σ_old x xᵀ = U Λ Uᵀ. Giải bài toán sau cho *update cuối cùng* Δ₀ (đầu ra của optimizer):

```
Δ* = argmin_Δ ½‖Δ − Δ₀‖²_F + (1/2ε)·tr(Δ S Δᵀ)  =  Δ₀ U diag(ε/(ε+λ_i)) Uᵀ
```

**Mệnh đề C2.1 (chặn drift tại từng lớp):**

```
‖Δ* X_old‖²_F = Σ_i λ_i ε²/(ε+λ_i)² ‖Δ₀u_i‖² ≤ (ε/4)‖Δ₀‖²_F
```

Bất đẳng thức đúng vì λε²/(ε+λ)² ≤ ε/4 với mọi λ ≥ 0.

**Hệ quả:**
- ε → 0 cho chiếu cứng; ε → ∞ cho fine-tune tự do.
- Đúng với mọi optimizer.

**Mở rộng:**
- **Nhiều lớp mạng:** *còn phải chứng minh*, xem C3.2.
- **Bảo vệ zero-shot:** thêm W_p theo KeepLoRA (tùy chọn).
- **Nhánh text:** S_text tính chính xác từ token của prompt các lớp cũ; dùng bản mềm vì null space cứng sẽ cạn.

### C2.2 Áp dụng C2 cho LoRA (v0.7, dùng trong P2b)

**Thiết lập.**
- Mỗi lớp được thích nghi có dạng W + s·BA, với A ∈ ℝ^{r×d_in}, B ∈ ℝ^{d_out×r}, s = α/r.
- Thay đổi đầu ra trên một đầu vào cũ x, khi A → A + ΔA và B → B + ΔB:

```
Δ(s·BA)x = s·ΔB (A x) + s·B (ΔA x) + s·ΔB (ΔA x)
```

**Vì sao chỉ chiếu A (như InfLoRA) là chưa đủ.** Từ task 2 trở đi, B ≠ 0 và A x_old ≠ 0, nên số hạng s·ΔB(Ax) làm đổi đầu ra cũ dù ΔA = 0.

**Cách làm.** Chiếu mềm *từng nhân tử theo hiệp phương sai của chính đầu vào mà nó nhận*:
- A nhận x, nên ΔA ← ΔA (I + S̄/ε)⁻¹, với S̄ = trung bình của xxᵀ trên **mọi token** của ảnh cũ. MLP xử lý từng token, nên mọi token đều ảnh hưởng tới CLS ở các tầng sau qua attention.
- B nhận s·Ax, nên ΔB ← ΔB (I + S_B/ε_B)⁻¹, với S_B = s²·A S̄ Aᵀ (r×r). S_B tính lại ở mỗi bước vì A thay đổi.
- Theo Mệnh đề C2.1, áp dụng cho từng số hạng: ‖s·B ΔA x‖ bị chặn qua ‖B‖·√(ε/4)‖ΔA₀‖, và ‖s·ΔB A x‖ bị chặn qua √(ε_B/4)‖ΔB₀‖.
- Số hạng bậc hai s·ΔBΔAx là phần dư bậc 2.

**Thang của ε.** Đặt ε = c·tr(S̄)/d_in, tức c lần trị riêng trung bình.
- c không phụ thuộc thang đo của từng lớp, nên một giá trị c dùng chung được cho mọi lớp.
- c = ∞ là fine-tune tuần tự thường (baseline); c → 0 là chiếu cứng.

**Kiểm tra số (local, lớp ngẫu nhiên, 2000 đầu vào cũ):**
- Chặn của C2.1 đúng cho A ở mọi c.
- Drift trung bình ‖ΔWx‖² giảm từ 353 (không chiếu) xuống 28.9 (c=1), 4.3 (c=0.1), 0.94 (c=0.01), 0.004 (c=10⁻⁴).
- Tỉ lệ độ lớn update được giữ lại tương ứng: 1.00 / 0.81 / 0.72 / 0.66 / 0.33.

**Chi phí.** Ở mỗi ranh giới task: 12 eigh 768×768 và 12 eigh 3072×3072. Ở mỗi bước: 24 phép nhân nhỏ và 24 eigh 8×8.

### ~~C3 (v0.1). Cập nhật thống kê chính xác qua các lớp tuyến tính cuối~~

> **Loại ở v0.3.**
> - Lý do: P0 cho thấy head tốt nhất dùng **h (trước lớp chiếu P)**. Sửa P không làm h thay đổi, nên việc "cập nhật chính xác qua P" không giúp gì cho head trên h.
> - Muốn đặc trưng h tốt hơn thì phải sửa các tầng sâu hơn, và khi đó drift của h là không tránh được.
> - Phần C3b (arc-cosine với Gaussian) được giữ lại làm công cụ cho P2c.

### C3. Head giải tích chịu drift của đặc trưng (thay thế, v0.3)

#### C3.1 Bổ đề nhạy cảm của ridge theo drift

Gọi φ_i là đặc trưng đã lưu (cũ) và φ′_i = φ_i + δ_i là đặc trưng thật sau khi backbone đổi. Giả sử ‖φ_i‖ ≤ B và ‖δ_i‖ ≤ δ. Khi đó:

```
ΔG = Σ (φδᵀ + δφᵀ + δδᵀ)   ⇒  ‖ΔG‖₂ ≤ N(2Bδ + δ²)
ΔC = Σ δ yᵀ                 ⇒  ‖ΔC‖_F ≤ Nδ
W′ − W = (G′+λI)⁻¹ (ΔC − ΔG·W)
‖W′ − W‖ ≤ N/(e′_min + λ) · [δ + (2Bδ + δ²)‖W‖]
```

**Ý nghĩa:**
- Sai lệch của head **tuyến tính theo δ** khi δ nhỏ.
- Hằng số là N/(e′_min + λ), đóng vai trò như số điều kiện của bài toán.
- Với random features: δ_φ ≤ ‖R‖₂·δ_h, vì ReLU là 1-Lipschitz, và ‖R‖₂ ≈ √M + √768 với R Gaussian.

**Chuỗi chặn đầy đủ:**

ε  →(C2.1)→  drift từng lớp ≤ √(ε/4)‖Δ₀‖  →(C3.2, còn phải chứng minh)→  δ_h  →(×‖R‖₂)→  δ_φ  →(C3.1)→  ‖W′ − W‖

#### C3.2 Lan truyền qua nhiều tầng (còn phải chứng minh)

Gọi f_l là tầng thứ l, có hằng số Lipschitz L_l, và Δ_l(·) là phần thay đổi của tầng đó. Theo khai triển telescoping:

```
‖h′(x) − h(x)‖ ≤ Σ_l (Π_{k>l} L_k) · ‖Δ_l(a′_{l−1}(x))‖
```

**Chỗ còn hở:**
- Bound C2.1 áp dụng cho đầu vào *cũ* a_{l−1}(x), trong khi ta cần nó tại đầu vào *mới* a′_{l−1}(x).
- Sai khác giữa hai cái này là số hạng bậc 2, cỡ ‖Δ_l‖·‖a′ − a‖.
- Phải chứng minh nó nhỏ, và kiểm chứng bằng cách đo δ_h thực tế (E2.2).

#### C3.3 Ba chiến lược thích nghi được so sánh ở P2

| | Chiến lược | Đảm bảo toán học | Hạn chế |
|---|---|---|---|
| **P2a** | **Thích nghi ở task đầu rồi đóng băng** (RanPAC Phase 1): LoRA/adapter train trên task 1, sau đó freeze, rồi dùng head giải tích | δ = 0 từ task 2 trở đi, nên head **chính xác** bằng joint | Ở split 50 task, task 1 chỉ có 2 lớp nên thích nghi gần như vô ích |
| **P2b** | **Thích nghi liên tục với chiếu mềm (C2) và thống kê cũ giữ nguyên** | Sai lệch của head bị chặn theo ε (C3.1 + C2.1) | Chặn còn lỏng; cần chọn ε (dùng C4) |
| **P2c** | **P2b + bù drift**: lưu (μ_c, Σ_c) của từng lớp trong không gian h (100 × 768² fp32 ≈ 236 MB). Ở mỗi ranh giới task, ước lượng trường drift δ(h) từ dữ liệu hiện tại (có cả h cũ lẫn h mới), dùng hồi quy kernel kiểu HopDC. Sau đó dịch μ_c và Σ_c, rồi tái tạo G, C trong không gian φ bằng lấy mẫu hoặc công thức arc-cosine (C3b) | Sai số bù drift bị chặn bởi L·(min_i‖k_i − z‖ + √(2τ log k)) (HopDC, Corollary 2) | Giả định Gaussian; giả định trường drift Lipschitz |

### C4. Kiểm soát modality gap như một ràng buộc (giữ nguyên từ v0.1)

- **Đề xuất:** chọn ε_t = max{ε : Δ_neg(ε) ≤ τ} bằng chia đôi, ở từng task.
  - Δ_neg tính trên dữ liệu hiện tại và text của mọi lớp đã thấy.
  - Cách này thay quy tắc dừng sớm theo epoch của MG-CLIP.
- **Lưu ý v0.3:** head chính bây giờ là head ảnh giải tích, nên vai trò của gap chủ yếu là giữ khả năng zero-shot và phần kết hợp muộn (C1.3). Ưu tiên của C4 vì vậy giảm xuống P3.

---

## 4. Lộ trình thí nghiệm

Giao thức mặc định: OpenAI ViT-B/16, CIFAR-100 ba split 10/20/50 task, thứ tự lớp của repo, báo cáo Avg / Last / Avg-FR / Last-FR.

### 4.1 Tổng quan

| Giai đoạn | Nội dung | Câu hỏi cần trả lời | GPU ước lượng | Tiêu chí qua |
|---|---|---|---|---|
| **P0** ✅ | Frozen + 5 loại head | Mức sàn? | đã dùng khoảng 2.3 giờ | Xong: 88.20 / 82.92 |
| **P1** ✅ | C1.1–C1.5 trên đặc trưng frozen | Head tốt nhất trên đặc trưng frozen đạt bao nhiêu? | đã dùng khoảng 1.5 giờ | Xong: 82.81 (L8–12n, M=10k, GCV). Last bất biến theo thứ tự (đã kiểm chứng). |
| **E2.0** ✅ | **Cổng quyết định:** fine-tune LoRA *joint* (không CL) trên toàn bộ 100 lớp, rồi đặt head RP lên | Trần của "thích nghi + head giải tích" là bao nhiêu? | đã dùng khoảng 0.9 giờ | **Qua cổng:** 89.61 so với 82.81 (P1), chênh +6.8, vượt xa ngưỡng 1.5 |
| **E0.1** | Đo mức update rò khỏi null space do Adam trong DMNSP | Lỗi Adam nghiêm trọng đến đâu? | khoảng 1 giờ | Có số đo |
| **P2** | P2a / P2b / P2c (C3.3) | Chiến lược nào giữ được lợi ích của thích nghi? | khoảng 18 giờ (3 chiến lược × 3 split × khoảng 2 giờ) | Vượt P1 ≥ +1 Last ở 10 task |
| **P3** ✅ | *(đổi nghĩa từ v0.14)* Co cập nhật s = 0.5 và SeqFT | Kiểm soát mức cập nhật có giúp không? | đã dùng | Xem 4.7 |
| **P4a** ✅ | Cổng co cập nhật τ/√t | Chọn s theo từng task bằng LOCO | đã dùng | Xem 4.8 |
| **H1–H5** | Hướng nghiên cứu sau P4a | Xem 4.9 | server | Xem mục 0, cổng G1 |
| **P5** | *(trước đây là "P3 SPAN-CLIP đầy đủ")* Hệ thống cuối + ablation | Đóng góp của từng thành phần? | – | Mục tiêu ở 1.3 và mục 0 |
| **P6** | 3 thứ tự lớp; giao thức C3Box (LAION + seed 1993, 9 dataset); ImageNet-R, CUB | Có tổng quát hóa không? | – | mean ± std; cổng G3 |

### 4.2 Chi tiết P1 (đã duyệt ở v0.4, xong)

Mọi thí nghiệm của P1 dùng đặc trưng đã trích ở P0. Kernel Kaggle đọc output của kernel P0 thuộc cùng tài khoản, nên không phải trích lại, trừ E1.4.

| ID | Thí nghiệm | Biến thể so sánh | Đo gì |
|---|---|---|---|
| E1.1 | Cách chọn λ | (i) held-out task hiện tại (P0); (ii) **GCV** (C1.1); (iii) oracle trên test (chỉ tham khảo) | Avg / Last; λ* theo task; độ lệch của Last giữa các thứ tự lớp (kỳ vọng bằng 0 với GCV) |
| E1.2 | Prior text MAP (C1.2) | không prior; prior không dịch gap; prior có dịch gap | Avg, Last, Last của 5 task đầu |
| E1.3 | Kết hợp với zero-shot (C1.3) | a ∈ {0, 0.1, 0.25, 0.5} | Avg / Last; độ chồng lấp lỗi giữa zero-shot và head |
| E1.4 | Đặc trưng nhiều tầng (C1.4) | tầng {12}, {10–12}, {8–12} | Avg / Last |
| E1.5 | Hội tụ theo M (C1.5) | 10k, 15k, 20k (dùng λ từ GCV) | Last theo M |

**Sản phẩm của P1:** cấu hình head tốt nhất. Nó vừa là baseline mới, vừa là head dùng trong P2 và P3.

### 4.3 P2.2 (đề xuất ở v0.8, duyệt ở v0.9, xong)

**Bài học từ P2 lượt 1:**
- (i) Thích nghi tốt cho đặc trưng: head với thống kê làm mới đạt 86.9, so với 82.8 khi frozen.
- (ii) Thất bại đến từ hai nguồn:
  - thống kê của lớp cũ bị drift (P2b);
  - quá khớp khi task 1 quá nhỏ (P2a ở 50 task).

| ID | Thí nghiệm | Cơ sở | Chi phí | Câu hỏi |
|---|---|---|---|---|
| **E2.1** | Trên đặc trưng frozen đã lưu (`p1-E14`): so head dùng thống kê chính xác với head dùng thống kê **tái tạo từ Gaussian**. Mỗi lớp lưu μ_c; dùng chung một Σ hoặc Σ_c hạng thấp; sinh mẫu giả rồi tính G, C. | Điều kiện tiên quyết của P2c (C3.3): nếu bản thân việc tái tạo Gaussian đã mất nhiều điểm thì bù drift theo cách này vô ích. | khoảng 0.3 giờ GPU | Giả định Gaussian làm mất bao nhiêu Last? |
| **P2a-gap** | P2a, nhưng số bước huấn luyện ở task 1 chọn theo quy tắc của MG-CLIP: dừng khi Δ_neg > τ = 10% (C4). Thêm một biến thể với số bước tỉ lệ theo số lớp. | Quá khớp ở task 1 nhỏ làm hỏng đặc trưng; MG-CLIP dùng đúng tín hiệu này để dừng sớm. | khoảng 1 giờ | Có cứu được split 50 task không (mục tiêu ≥ frozen 82.8), mà vẫn giữ 84.7 ở 10 task? |
| **P2b-cls** | P2b với S̄ = S̄_token + w·S̄_CLS (w ≈ 196, để token CLS có trọng số ngang tổng các token ảnh), c ∈ {0.1, 0.01} | Giả thuyết (a) ở REPORT P2.4: head dùng token CLS nhưng S̄ bị token ảnh chi phối | khoảng 5 giờ (2 job) | Drift lớp cũ có giảm mạnh không? |
| **P2c** | P2b + bù drift: ở mỗi ranh giới task, ảnh của task hiện tại có cả u_trước lẫn u_sau. Ước lượng trường drift bằng hồi quy kernel (HopDC), dịch μ_c của lớp cũ, rồi tái tạo G, C (theo E2.1). | C3.3. Chặn sai số của HopDC: L·(min‖k_i − z‖ + √(2τ log k)). | khoảng 5 giờ | Thu hẹp được bao nhiêu trong khoảng 25–40 điểm chênh giữa thống kê cũ và thống kê làm mới? |

**Thứ tự đề xuất:** E2.1 và P2a-gap trước (rẻ, trả lời nhanh), song song với P2b-cls. P2c chỉ làm nếu E2.1 cho thấy việc tái tạo Gaussian mất ít (dưới khoảng 1 điểm).

### 4.4 P2c: bù drift cho thống kê của lớp cũ (v0.10, xong)

**Thuật toán** (code: `spanclip/jobs/p2_adapt.py`, MODE `P2c`; hàm trong `spanclip/heads.py`):
1. **Task 1:** huấn luyện LoRA với quy tắc gap (P2a-gap, τ = 10%).
2. **Task t ≥ 2:**
   - Trích U_b = u_{θ_{t−1}}(x) của ảnh task t, *trước* khi huấn luyện.
   - Huấn luyện LoRA với chiếu mềm (C2.2) và hiệp phương sai CLS (P2b-cls).
   - Trích lại U_a = u_{θ_t}(x) trên cùng các ảnh đó.
   - Ta có các cặp (u_b, u_a) với drift δ_i = u_a,i − u_b,i.
3. **Bù drift:**
   - Mỗi lớp cũ được biểu diễn bởi một bank mẫu giả lấy từ N(μ_c, Σ_c^(64)) (E2.1, `lowrank64`).
   - Mỗi mẫu giả z được dịch thành z + δ̂(z), với δ̂ ước lượng từ các cặp (u_b, u_a). Có 3 biến thể, chạy song song trên *cùng một backbone* vì việc huấn luyện không phụ thuộc head:
     - **none:** δ̂ = 0, dùng làm ablation.
     - **lin (affine):** δ̂(u) = [u, 1]·W, W ∈ ℝ^{3841×3840}. W tìm bằng ridge đa đầu ra, λ chọn bằng GCV (C1.1, với ‖Y‖² là tổng bình phương drift). λ lớn thì W → 0, tức không bù; GCV tự quyết định bao nhiêu phần drift dự đoán được.
     - **kern (Nadaraya–Watson, kiểu SDC/HopDC):** δ̂(z) = Σ_i softmax_i(−‖z − u_b,i‖²/2s²)·δ_i, với s² = q·(trung vị khoảng cách bình phương). q ∈ {0.01, …, 1, ∞} chọn bằng sai số leave-one-out trên các cặp hiện tại; q = ∞ nghĩa là dịch đều bằng drift trung bình.
4. **Head ở task t:** ridge trên [mẫu giả của lớp cũ với trọng số w = 500/N_per, N_per = 1000] cộng [đặc trưng thật của task t]. λ chọn bằng GCV với N_eff = Σ trọng số.
   - Lý do chọn w: E[w·Σ_{k=1}^{N_per} φ(z_k)φ(z_k)ᵀ] = 500·E[φφᵀ]. Như vậy mỗi lớp cũ đóng góp vào G, C đúng bằng kỳ vọng của 500 ảnh thật, không lệch cân bằng lớp.
5. **Sau task t:** sinh bank cho các lớp của task t từ U_a.

**Mệnh đề C3.4 (đẩy Gaussian qua drift affine).**
- Phát biểu: nếu drift thật là affine, u ↦ u(I + W_u) + b, và u ~ N(μ, Σ), thì ảnh của u là N(μ(I + W_u) + b, (I + W_u)ᵀΣ(I + W_u)).
- Chứng minh: ảnh affine của một Gaussian là Gaussian, với kỳ vọng và hiệp phương sai biến đổi tuyến tính như trên.
- Hệ quả cho cài đặt: dịch từng mẫu giả bằng cùng ánh xạ affine cho đúng phân phối mới. Vì vậy lin **ngoại suy được** sang vùng của lớp cũ không có dữ liệu hiện tại. Kiểm tra local: drift affine được khôi phục với sai số tương đối 5·10⁻⁸.
- Ngược lại, kern là ước lượng *cục bộ*. Ở các vùng xa dữ liệu hiện tại, nó suy biến thành trung bình drift của các điểm gần nhất. Kiểm tra local trên các cụm cách xa: vẫn còn 54% sai số.
- Đổi lại, kern bắt được drift phi tuyến mà lin bỏ sót. Dự đoán: lin tốt hơn khi drift chủ yếu toàn cục (thay đổi chung do thích nghi miền), kern tốt hơn khi drift cục bộ.

**Hệ quả C3.5 (chặn sai số head).**
- Áp dụng Bổ đề C3.1 với δ thay bằng phần drift **còn dư sau khi bù**, δ_res = sup‖δ − δ̂‖:
  ‖W′ − W‖ ≤ (N/λ)[δ_res + (2Bδ_res + δ_res²)‖W‖].
- Bù drift không cần hoàn hảo; chỉ cần δ_res ≪ δ.
- Hai chẩn đoán đo trực tiếp điều này:
  - `mean_err_old`: ‖μ̂_c − μ_c^thật‖/‖μ_c^thật‖ ở cuối chuỗi;
  - R² của mô hình drift trên dữ liệu hiện tại (`r2_in` cho lin, `r2_loo` cho kern).

**Các mức so sánh** (cùng backbone cuối cùng):

| Mức | Ý nghĩa |
|---|---|
| none | Không bù. Khác P2b-cls ở chỗ dùng Gaussian và có quy tắc gap ở task 1. |
| lin / kern | Phương pháp đề xuất |
| `last_refreshed_gauss` | Gaussian tái tạo từ đặc trưng *thật* của backbone cuối, tức bù drift hoàn hảo. Đây là trần của mọi cách bù dựa trên Gaussian. |
| `last_refreshed_stats` | Thống kê thật, trần tuyệt đối |

**Ràng buộc exemplar-free:**
- Không lưu ảnh hay đặc trưng thật của task cũ, chỉ lưu tham số Gaussian.
- Trong cài đặt, bank mẫu giả (1000 × 3840 fp16 ≈ 7.7 MB mỗi lớp) được giữ như một cách thực hiện phép đẩy phân phối. Với lin, có thể thay bằng (μ_c, V_c, e_c, s²_c) và tích các ánh xạ affine mà kết quả không đổi.

**Job** (mỗi job chạy cả 3 cách bù):

| Job | Tài khoản | c | Split |
|---|---|---|---|
| p2c-c001-s10 | nhatloidinh | 0.01 | 10 task |
| p2c-c001-s50 | loidinhnhat | 0.01 | 50 task |
| p2c-c01-s10 | nhatloiidinhhn3 | 0.1 | 10 task |
| p2c-c01-s50 | loidinhnhat | 0.1 | 50 task |

Ước lượng khoảng 1.5 giờ cho split 10 task và 3.5–4 giờ cho split 50 task, tổng khoảng 11 giờ. Quota còn 46 giờ.

**Tiêu chí:**
- lin hoặc kern đạt ≥ 83.9 Last ở 10 task và ≥ 84.9 Last ở 50 task (mục tiêu 1.3).
- Ít nhất, Last ở 50 task phải vượt P2a-gap (81.23) và frozen (82.81).

### 4.5 P2d: chỉ dịch tâm và chọn mô hình drift bằng leave-one-class-out (v0.11, xong)

**Chẩn đoán từ P2c (50 task):**
- Mô hình drift affine 3841×3840 học từ 2 lớp (1000 ảnh, N < D) với λ chọn bằng GCV đạt R² trong mẫu 0.81, nhưng sai số tâm lớp cũ chỉ giảm từ 0.116 xuống 0.104, còn Last giảm 5.5 điểm.
- Hai nguyên nhân:
  - (i) áp dụng ánh xạ đầy đủ lên từng mẫu giả làm méo Σ_c (co giãn theo các hướng ước lượng kém);
  - (ii) GCV đo sai số *trên các lớp hiện tại*, trong khi cái cần là *ngoại suy sang lớp khác*.

**(a) Chỉ dịch tâm.**
- Cách làm: z ← z + δ̂(μ̂_c) cho mọi mẫu z của lớp c, với μ̂_c là trung bình hiện tại của bank.
- Tính chất: hiệp phương sai của bank giữ nguyên, chỉ tâm di chuyển.
- Lý do:
  - Theo E2.1, μ_c là thành phần quan trọng nhất về bậc độ lớn: chỉ dùng trung bình mất 20 điểm, chỉ dùng Σ chung mất 3.3.
  - Sai số của δ̂ khi ước lượng Σ' = (I + W)ᵀΣ(I + W) bậc hai theo sai số của W; khi chỉ dịch tâm, sai số là bậc một.

**(b) Chọn bằng leave-one-class-out (LOCO).**
- Với mỗi lớp k của task hiện tại: fit ridge trên các lớp còn lại, rồi đo sai số dự đoán drift của lớp k:
  - theo từng mẫu → λ_loco, dùng cho affine đầy đủ;
  - theo trung bình lớp → λ_loco_m, dùng cho dịch tâm.
- Tiêu chí này ước lượng không chệch sai số *ngoại suy sang một lớp chưa thấy*, đúng như việc cần làm khi bù cho lớp cũ, với giả định lớp cũ và lớp hiện tại được lấy từ cùng phân phối lớp.
- Ở split 50 task chỉ có 2 lớp, tức 2 fold: phương sai lớn nhưng không chệch.
- Cài đặt: G_{−k} = G − X_kᵀX_k, phân rã eigen một lần cho mỗi fold, rồi đánh giá toàn bộ lưới λ qua (X_k V) diag(1/(e + λ)) (Vᵀ C_{−k}).

**Biến thể hạng thấp (rr_m).**
- Chiếu drift dự đoán lên r hướng chính của drift đã fit (reduced-rank ridge), r ∈ {0, 1, 2, 4, 8, 16, 32, 64}, chọn bằng LOCO trên trung bình lớp.
- r = 0 nghĩa là dịch đều mọi lớp bằng drift trung bình.
- Lý do: drift do thích nghi miền có thể nằm trong ít hướng. Hạng thấp giảm phương sai khi N nhỏ.

**Các bank** (cùng một backbone):

| Bank | λ | Cách áp dụng |
|---|---|---|
| none | – | không bù |
| lin_m | GCV | dịch tâm |
| loco | LOCO theo mẫu | affine đầy đủ |
| loco_m | LOCO theo trung bình lớp | dịch tâm |
| rr_m | LOCO theo trung bình lớp, hạng r theo LOCO | dịch tâm |

So sánh 2×2: (GCV, LOCO) × (đầy đủ, dịch tâm). Cụ thể: lin (từ P2c) với lin_m, loco với loco_m.

**Kiểm tra local** (D > N, drift gồm phần toàn cục cộng phần phi tuyến):
- Mọi biến thể đều giảm sai số tâm lớp: K = 2 từ 0.42 xuống 0.27–0.28; K = 10 từ 0.28 xuống 0.012–0.025.
- Dịch tâm giữ nguyên phương sai bank.

**Job:**

| Job | Tài khoản | c | Split |
|---|---|---|---|
| p2d-c001-s50 | nhatloidinh | 0.01 | 50 task |
| p2d-c001-s10 | nhatloiidinhhn3 | 0.01 | 10 task |
| p2d-c01-s10 | nhatloiidinhhn3 | 0.1 | 10 task |

**Tiêu chí:** ở 50 task, Last > none (75.89) và tiến gần trần Gaussian (83.76); ở 10 task, Last ≥ lin của P2c (83.73).

### 4.6 P2e: baseline bù drift đã công bố, cài lại trong cùng pipeline (v0.13, xong)

Mục đích: kiểm chứng luận điểm định vị (RELATED_WORK.md mục 4). LOCO phải thắng các phương pháp dùng siêu tham số cố định trên cùng một backbone. Công thức lấy từ bản gốc (arXiv HTML v1).

| Bank | Nguồn | Mô hình drift | Áp dụng | Siêu tham số |
|---|---|---|---|---|
| sldc | α1-SLDC (Rao et al., arXiv 2511.09926, Eq. 6–8) | A = F_t F_{t−1}ᵀ(F_{t−1}F_{t−1}ᵀ + γI)⁻¹ trên đặc trưng chuẩn hóa L2, không bias; co A ← (1−w)A + wI, w = exp(−n_t/(α d)) | μ → Aμ, Σ → AΣAᵀ (biến đổi mọi mẫu giả) | γ = 1e-4, α = 1 (Alg. 1; bài không nêu α cho CIFAR) |
| ot | DMC-OT (Chen et al., arXiv 2511.10974, Eq. 3–4) | T = S₀^{-1/2}(S₀^{1/2}S₁S₀^{1/2})^{1/2}S₀^{-1/2}, b = m̄₁ − T m̄₀; S = hiệp phương sai trong lớp trung bình theo lớp, co Ledoit-Wolf | μ → Tμ + b, Σ → TΣTᵀ | Ledoit-Wolf về (tr S/d)I (bài không nêu đích co) |
| sdc | SDC (Yu et al., CVPR 2020), cũng dùng trong SSIAT, EFC | trung bình drift có trọng số kernel Gauss quanh prototype | chỉ dịch tâm | σ = 0.2 trên vector đơn vị, tương đương s² = 5σ² với u của ta (5 khối chuẩn L2) |

**Điểm cần nói rõ trong bài:**
- Ta dùng các mô hình drift này với backbone, chiếu mềm và head RP-ridge của ta, không chạy lại toàn bộ pipeline gốc. Đây là so sánh *bộ bù drift*, không phải so sánh hệ thống.
- Hai chi tiết bài gốc không nêu (α của SLDC, đích co của DMC) được chọn theo mặc định hợp lý nhất.

**Kiểm tra local** (D > N, 4 khối chuẩn L2, sai số tâm lớp; ban đầu 0.83 / 0.81):
- K = 2: loco_m 0.40, sdc 0.48, ot 0.51, sldc 0.77.
- K = 10: loco_m 0.08, ot 0.28, sdc 0.33, sldc 0.78. SLDC không có bias nên không ngoại suy được phần dịch đều.

**Job:**

| Job | Tài khoản | Split | Bank |
|---|---|---|---|
| p2e-c001-s10 | nhatloiidinhhn3 | 10 task | none, loco_m, sldc, ot, sdc |
| p2e-c001-s50 | loidinhnhat | 50 task | none, loco_m, sldc, ot, sdc |

Bản sao p2d-c001-s50b (loidinhnhat) chạy song song với p2d-c001-s50 (nhatloidinh), cùng cấu hình. Hai bản này dùng để ước lượng nhiễu giữa hai lần chạy.

### 4.7 P3: định vị kết hợp (v0.14, xong)

**Bối cảnh (từ P2d/P2e, 50 task):**
- LOCO là bộ bù duy nhất có lợi (+1.1 đến +2.0 Last so với none, lặp 2 lần). SDC, SLDC, DMC-OT giảm 5–22 điểm.
- Nhưng hệ thống vẫn kém frozen (77.6 so với 82.8), trong khi trần thống kê thật khoảng 85.3–85.5.

**Hướng 1: bộ chọn mô hình drift như một module tổng quát.** Luận điểm: lỗi chọn mô hình (GCV/LOO trong phân phối, hay siêu tham số cố định) là nguyên nhân bù drift thất bại khi mỗi task có ít lớp; LOCO sửa được lỗi này độc lập với backbone và cách train. Kiểm chứng theo các trục:

| Trục | Chế độ | Trạng thái |
|---|---|---|
| Ràng buộc khi train | chiếu mềm c = 0.01 (P2e), c = 0.1 (P2d), **không chiếu (SeqFT, chế độ của SSIAT/SLDC)** | SeqFT: P3 đang chạy |
| Số lớp mỗi task | 10, 2 (đã có); 5 (20 task) | chưa |
| Backbone | CLIP OpenAI (đã có); ViT-B/16 IN21k (chế độ của SSIAT/SLDC) | chưa, cần sửa pipeline |
| Dataset | CIFAR-100; ImageNet-R, CUB (chuẩn của mảng PTM-CL) | chưa |

**Hướng 2: kiểm soát drift bằng hệ số co cập nhật.**
- Sau khi train task t: θ ← θ_{t−1} + s·(θ_t − θ_{t−1}), áp riêng cho các thừa số LoRA.
- Theo xấp xỉ bậc một, drift δ(s) ≈ s·δ, phần dư sau bù r(s) ≈ s²·r(1), trong khi lợi ích thích nghi tăng chậm hơn khi s nhỏ. Vì vậy có thể tồn tại s* < 1 tối ưu.
- **Bước 1 (P3a):** quét s cố định ∈ {0.5} ở 50 task, ghi cả trần thống kê thật và trần Gaussian để thấy đánh đổi. Nếu kết quả hứa hẹn, quét thêm s = 0.25.
- **Bước 2 (sau P3a):** cổng theo task: chọn s_t bằng ước lượng LOCO của phần dư ngoại suy, mỗi s cần trích đặc trưng task hiện tại thêm một lần. Tiêu chí cụ thể sẽ thiết kế sau khi có đường cong của bước 1.

**Job:**

| Job | Tài khoản | Cấu hình | Bank |
|---|---|---|---|
| p3-seqft-s10 | nhatloiidinhhn3 | SeqFT, 10 task | none, loco_m, sldc, ot, sdc |
| p3-seqft-s50 | nhatloidinh | SeqFT, 50 task | none, loco_m, sldc, ot, sdc |
| p3-s05-s50 | loidinhnhat | c = 0.01, s = 0.5, 50 task | none, loco_m |

### 4.8 P4a: cổng co cập nhật theo task (v0.16, xong: không hại ở 10 task, thất bại ở 50 task)

**Bằng chứng từ P3.3** (50 task, c = 0.01):
- s = 0.5 làm trần Gaussian giảm 1.1 điểm, nhưng khoảng cách theo dõi giảm từ 6.7 xuống 1.7.
- Last của loco_m tăng từ 77.58 lên 81.52 (frozen: 82.81).
- Một s cố định cho mọi task là thô: task có drift lớn cần co mạnh, task có drift nhỏ thì không cần.

**Đề xuất.** Sau khi train task t, có hiệu Δθ_t. Với mỗi s ∈ S = {0, 0.25, 0.5, 1}:
1. Đặt θ(s) = θ_{t−1} + sΔθ_t.
2. Trích u_before, u_after(s) trên dữ liệu của task t (không cần dữ liệu cũ).
3. Tính rủi ro ngoại suy LOCO: R_loco(s) = sai số dự đoán drift trung bình lớp, theo leave-one-class-out, tại λ_loco_m tốt nhất. Đây là ước lượng không chệch của sai số tâm còn dư trên lớp cũ, theo giả định lớp cũ và lớp mới cùng phân phối lớp.
4. Đo lợi ích thích nghi: A(s) = độ chính xác (hoặc GCV) của head ridge trên lớp của task t, dùng đặc trưng θ(s). Đây là lợi ích của việc thích nghi trên lớp mới.
5. Chọn s* = argmin_s [ R_loco(s) · K_old/K − β · A(s) ].
   - Phương án đơn giản hơn: s* = s lớn nhất sao cho R_loco(s) ≤ τ, với τ là sai số tâm mà tại đó head chưa đổi quyết định (theo Hệ quả C3.5; τ cố định một lần, ví dụ 0.05).

Khi mọi s > 0 bị loại, cổng chọn s = 0: task đó không cập nhật backbone, và head giải tích trên đặc trưng không đổi vẫn là nghiệm joint. Vì vậy hệ thống **không thể kém hơn bản chỉ thích nghi task 1** về tích luỹ drift.

**Chi phí:** 4 lần trích đặc trưng trên dữ liệu task t (rẻ so với train).

**Job dự kiến:** p4a-gate-s50 và p4a-gate-s10, c = 0.01, banks none / loco_m. Mỗi job ghi s* theo từng task.

**Bản triển khai (v0.16): ngân sách drift điều hoà.** Bản này thay cho tiêu chí "R − βA" ở trên, vì lợi ích thích nghi không đo được tại chỗ: với 2 lớp/task, độ chính xác trên lớp mới luôn gần 100%.

*Quan sát từ log cũ.* Đặt risk = drift_rel · √(1 − R²_loco_m), tức drift còn dư sau khi bù, ước lượng bằng LOCO. Median của risk theo từng task:

| Cấu hình | Median risk mỗi task | Last |
|---|---|---|
| 10 task, s = 1 | 0.032 | tốt hơn frozen |
| 50 task, s = 1 | 0.028 | kém frozen 5 điểm |
| 50 task, s = 0.5 | 0.013 | kém frozen 1.3 điểm |

Một ngưỡng cố định cho mỗi task không phân biệt được hai cấu hình s = 1: risk mỗi task gần như bằng nhau, nhưng kết quả ngược nhau. Thứ quyết định là **drift dư cộng dồn** mà lớp cũ nhất phải chịu.

Theo mô hình bước ngẫu nhiên, drift cộng dồn ≈ √(Σ_t risk_t²):

| Cấu hình | Drift cộng dồn | Sai số tâm cuối đo được |
|---|---|---|
| 10 task, s = 1 | 0.096 | – |
| 50 task, s = 1 | 0.19 | 0.073 |
| 50 task, s = 0.5 | 0.092 | 0.041 |

Tỉ lệ giữa sai số đo được và dự đoán khoảng 0.4 ở cả hai cấu hình 50 task, nên mô hình nhất quán.

*Quy tắc.* Ở task t ≥ 2, thử s ∈ {1, 0.75, 0.5, 0.25} theo thứ tự giảm dần:
- Với mỗi s, trích lại đặc trưng của task t và tính risk(s).
- Chọn s đầu tiên thoả risk(s) ≤ τ/√t. Nếu không s nào thoả, chọn s = 0, tức không cập nhật backbone ở task t.

*Tính chất.*
- Drift cộng dồn ≤ τ·√(Σ 1/t) ≈ τ·√(ln T + 0.58). Không cần biết trước T.
- Chỉ dùng dữ liệu của task hiện tại, không vi phạm ràng buộc exemplar-free.

*Chọn τ = 0.04.* Khi đó drift cộng dồn khoảng 0.085 ở T = 50 (gần mức của s = 0.5) và khoảng 0.068 ở T = 10.
- **Lưu ý trung thực:** τ được hiệu chỉnh từ log của các lần chạy trước trên cùng benchmark. Đây là chọn siêu tham số một lần, phải báo cáo rõ, và cần kiểm tra lại trên dataset khác.

*Rủi ro đã biết.*
- Ở 10 task, cổng có thể co cập nhật nhiều hơn s = 1, nên có thể mất một phần của mức 84.15. Cần job 10 task để kiểm tra (để sau khi quota reset).
- Cổng không chạm vào task 1 (P2a-gap). Vì vậy cận dưới của hệ thống là P2a-gap (81.23 ở 50 task), không phải frozen.

**Job:** p4a-gate-s50 (loidinhnhat), c = 0.01, τ = 0.04, banks none / loco_m. Log ghi risk của mọi s đã thử ở từng task, nên một lần chạy cho được cả đường cong risk(s).

**Tiêu chí:**
- 50 task: Last > 82.81 (vượt frozen).
- 10 task: Last ≥ 84.15 (không thua P2d).

### 4.9 Hướng nghiên cứu sau P4a: H1–H5 (v0.17–v0.18; trạng thái từng hướng xem ĐỌC NHANH, mục B)

**Khung phân tích.** Ở 50 task, mọi lần chạy đều thoả, với sai số làm tròn:

  Last = T(θ_T) − τ_G − ε_trk

- T(θ_T): trần, là Last khi dùng thống kê thật của lớp cũ trên backbone cuối.
- τ_G: thuế Gaussian, = T − trần Gaussian.
- ε_trk: sai số theo dõi, = trần Gaussian − Last.

Đo được:

| Cấu hình | T | τ_G | ε_trk |
|---|---|---|---|
| s = 1 | 85.52 | 1.20 | 6.74 |
| s = 0.5 | 84.45 | 1.23 | 1.70 |
| P4a | 83.24 | 1.26 | 1.20 |

Ngoài ra, T(s → 0) = 81.23 (P2a-gap) < frozen 82.81.

Để vượt frozen, phải đồng thời (i) nâng T, (ii) giảm τ_G, (iii) giảm ε_trk *mà không giảm T*. Mỗi hướng dưới đây nhắm vào đúng một số hạng.

**H1. Giảm τ_G: lấy mẫu giả khớp moment + Rao–Blackwell cho C.** (rẻ, chắc chắn)
- E2.1 cho thấy τ_G chủ yếu là nhiễu Monte-Carlo: Σ_c đầy đủ mất 1.4 điểm với 500 mẫu và 0.7 điểm với 2000 mẫu.
- (a) **Khớp moment.** Sinh ξ rồi chuẩn hoá để (1/n)Σξ_i = 0 và (1/n)Σξ_iξ_iᵀ = I_r trên phần hạng 64. Phần dư đẳng hướng dùng cặp đối xứng ±ξ. Khi đó moment bậc 1–2 của mẫu giả trong không gian u *bằng đúng* (μ_c, Σ_c), không còn sai số lấy mẫu ở bậc 1–2.
- (b) **Rao–Blackwell cho C.** Có a_j = r_jᵀz ~ N(m_j, s_j²), với m_j = r_jᵀμ_c và s_j² = r_jᵀΣ_c r_j. Do đó E[ReLU(a_j)] = m_j Φ(m_j/s_j) + s_j φ(m_j/s_j) có dạng đóng. Thay C_c Monte-Carlo bằng giá trị chính xác này: phương sai của C bằng 0, chỉ G còn ước lượng MC.
- (c) Tăng n lên 4000 cho G; phương sai giảm theo 1/n.
- **Kiểm tra offline trước** (kiểu E2.1, trên đặc trưng frozen, không cần train). Kỳ vọng τ_G từ khoảng 1.2 xuống khoảng 0.5.

**H2. Nâng T: lồng frozen vào họ phương pháp.** (rẻ)
- Hiện tại co cập nhật chỉ áp dụng từ task 2, nên giới hạn khi s → 0 là P2a-gap (81.23), không phải frozen. Lý do: thích nghi task 1 với 2 lớp làm hỏng đặc trưng (−1.6 điểm).
- Đề xuất: áp dụng s cho cả task 1 (θ_1 = θ_0 + s_1Δ_1), hoặc bỏ thích nghi riêng ở task 1.
- Khi đó họ {θ(s)} chứa frozen (s ≡ 0), nên max_s Last(s) ≥ Last(frozen) nếu bộ chọn s tốt. Đây là *bảo đảm theo cấu trúc*.
- Kỳ vọng: cả đường T(s) dịch lên khoảng 1.6 điểm.

**H3. Giảm ε_trk mà không giảm T: huấn luyện để drift *dự đoán được*.** (mới; đóng góp chính tiềm năng)
- Đặt δ_t(x) = u_t(x) − u_{t−1}(x). Ta có ‖δ‖² = ‖P δ‖² + ‖(I − P)δ‖², trong đó P δ là phần dự đoán được từ các lớp khác (ridge/affine) và (I − P)δ là phần dư.
- **Chỉ phần dư gây ε_trk.** Phần dự đoán được sẽ bị bù hết.
- Các phương pháp hiện có (distillation, EFC/EFM, DPR, chiếu null-space) phạt ‖δ‖², tức phạt cả phần vô hại. Đó chính là cơ chế làm T giảm theo s trong P3/P4a.
- **Mục tiêu đề xuất:** L(θ) = CE(θ) + β·R̂_LOCO(θ), với R̂_LOCO = sai số dự đoán drift của trung bình lớp k từ các lớp còn lại.
  - Tính bằng kernel ridge trên batch: giải hệ n×n, khả vi theo θ.
  - u_{t−1} của ảnh task t đã được cache sẵn (Ub).
- **Cơ sở:** với giả định các lớp hoán đổi được (exchangeable), E_c[ε_trk(c)²] = E[R_LOCO], đúng ước lượng không chệch đã dùng cho C8. Vậy ta tối thiểu hoá trực tiếp một ước lượng không chệch của sai số theo dõi, thay cho một đại lượng thay thế (‖δ‖) vốn phạt luôn tính dẻo.
- **Rủi ro:**
  - Task có 2 lớp chỉ cho 2 fold LOCO, nên ước lượng nhiễu. Giảm nhiễu bằng cách chia mỗi lớp thành các cụm k-means làm "lớp giả" (giả định hoán đổi yếu hơn).
  - Chi phí: thêm một bài toán ridge kích thước batch ở mỗi bước.
- **Tính mới:** khi rà tài liệu chưa thấy bài nào phạt phần *không dự đoán được* của drift. Bài gần nhất là CADC (CVPR'26 Findings, drift theo từng lớp) và LDC/DPR (phạt hoặc học drift).

**H4. Giảm ε_trk bằng nội suy thay vì ngoại suy: điểm dò kiểu ADC + LOCO.** (trung bình)
- Với mỗi lớp cũ c, tối ưu nhiễu đầu vào trên ảnh hiện tại x̃ = x + η sao cho u_{t−1}(x̃) ≈ μ_c (PGD vài bước, như ADC CVPR'24 / APR). Sau đó đo trực tiếp δ_t(x̃).
- Nếu δ là L-Lipschitz thì |δ(x̃) − δ(μ_c)| ≤ L·‖u_{t−1}(x̃) − μ_c‖: sai số được chặn bởi khoảng cách tới tâm. Bài toán ngoại suy thành nội suy.
- LOCO chọn giữa ước lượng từ điểm dò, ước lượng hồi quy, hoặc tổ hợp lồi của hai cái.
- ADC đã có, nhưng chưa ai dùng với CLIP + head giải tích + chọn bằng LOCO.
- Chi phí: backprop tới đầu vào cho mỗi lớp cũ, khả thi trên server.

**H5. Head biết bất định: ridge với sai số trong biến (errors-in-variables).** (rẻ, lợi ích nhỏ đến vừa)
- Sau khi bù, μ̂_c = μ_c + e_c, với e_c có hiệp phương sai Ψ_c = Σ_{k > t_c} Ψ̂_k. Mỗi Ψ̂_k lấy từ phần dư LOCO ở task k (đã có sẵn).
- Lấy tích phân theo e_c: E_e[ridge loss trên N(μ̂_c + e_c, Σ_c)] = ridge loss trên N(μ̂_c, Σ_c + Ψ_c), vì hỗn hợp Gaussian theo một tâm Gaussian vẫn là Gaussian.
- Vậy chỉ cần *thổi phồng Σ_c thêm Ψ_c* (hoặc ψ_c·I nếu ước lượng thiếu hạng). Tương đương với "huấn luyện có nhiễu ≡ Tikhonov" (Bishop 1995), áp riêng cho các lớp cũ có drift bất định.
- Không cần thêm siêu tham số: Ψ đến từ LOCO.

**Thứ tự đề xuất trên server:**
- Đợt 1, rẻ, kiểm định ngay:
  - H1 offline;
  - H2 (s áp cả task 1; s = 0.5, 50 task);
  - H5 (thêm vào bank loco_m).
- Đợt 2: H3 (khoảng nửa ngày code + test); H4.
- Kết hợp tốt nhất: chạy đủ 10 / 20 / 50 task × 3 thứ tự lớp, rồi ImageNet-R.

**Kế hoạch cụ thể (v0.18, đã duyệt 30/11).**

*Đợt 1: đang chạy trên server.*

Cài đặt trong code:
- `heads.py`: `gauss_bank(..., mm=True)` khớp moment; `add_bank(..., rb=True)` tính C bằng Rao–Blackwell; `drift_suite` trả thêm `mse_m`.
- `p2_adapt.py`: thêm các cờ `N_PER`, `BANK_MM`, `HEAD_RB`, `STEP_T1` (H2) và bank `loco_m`, `loco_mu` (H5: sau khi dịch tâm bằng loco_m, cộng nhiễu đối xứng N(0, ψ_t I), ψ_t = mse_m/d, cộng dồn qua các task).

Kiểm tra local:
- Mẫu giả khớp moment: trung bình sai 3e-5, hiệp phương sai hạng 64 sai 8e-5 (trị riêng lớn nhất ≈ 4).
- C tính bằng Rao–Blackwell lệch 1.8% so với C Monte-Carlo, đúng bằng mức nhiễu MC.

| Job | Kiểm định | Cấu hình | So với |
|---|---|---|---|
| e21b-h1 | H1 offline (đặc trưng frozen, 2 seed) | iid, mm, rb, mm+rb với n = 1000; iid và mm+rb với n = 4000 | exact 82.81. τ_G hiện tại khoảng 1.2–1.6 |
| h15-s05-s50 | H1 + H5 trong vòng lặp CL | s = 0.5, mm + rb, banks none / loco_m / loco_mu | fix-s05-s50 (cùng s, bank iid) |
| h125-s05-s50 | H1 + H2 + H5 | như trên + STEP_T1 = 0.5 | h15-s05-s50 (tách riêng tác dụng của H2) |

Tiêu chí:
- H1 đạt nếu τ_G ≤ 0.6 offline.
- H2 đạt nếu trần T của h125 > T của h15.
- H5 đạt nếu loco_mu ≥ loco_m.
- Mục tiêu chung: Last 50 task > 82.81.

*Đợt 2:*
- **H3** (phạt LOCO khi train): **đã cài, đang xếp hàng trên server.**
  - Cài đặt:
    - `loco_penalty` trong `p2_adapt.py`. Lớp giả = 2-means trong mỗi lớp. Dùng ridge affine dạng đối ngẫu với λ = 3 (median các λ mà LOCO chọn ở P2d–P4a).
    - Phạt = Σ_k ‖dự đoán − D̄_k‖² / Σ_k ‖D̄_k‖², mẫu số không lấy gradient.
    - u_old lấy từ θ_{t−1} bằng một lượt forward không gradient (cờ `use_old` trong LoRALinear).
  - Kiểm tra local: drift affine cho phạt 0.02; drift ngẫu nhiên theo mẫu cho phạt 1.31; gradient chạy được.
  - Job: h3b1-s1-s50 (s = 1, so với fix-s1-s50) và h3b1-s05-s50 (s = 0.5, so với h15-s05-s50). Cả hai β = 1, mm + rb, banks none / loco_m / loco_mu.
  - Điều cần kiểm: ở s = 1, ε_trk phải giảm mạnh (từ 6.7) trong khi T không giảm nhiều. Nếu đúng, H3 phá được đường chữ U ngược.
- **H4** (điểm dò kiểu ADC). Mỗi lớp cũ 16 điểm dò, PGD 10 bước trên ảnh hiện tại. Bank `adc` và bank tổ hợp chọn bằng LOCO.

*Đợt 3:* cấu hình tốt nhất × {10, 20, 50 task} × 3 thứ tự lớp, sau đó ImageNet-R.

**Ước lượng thô:**
- Nếu H1 và H2 cộng được với nhau: T(0.5) ≈ 84.45 + 1.6 ≈ 86.0, τ_G ≈ 0.5, ε_trk ≈ 1.7, nên Last ≈ 83.8 > 82.81.
- Giả định cộng tính *chưa kiểm chứng*.

### 4.10 PHƯƠNG ÁN DỰ PHÒNG: thu hẹp phạm vi xuống 10 và 20 task (v0.19)

> **Trạng thái: dự phòng, chưa kích hoạt** (người dùng quyết định ngày 01/12/2026).
> - Hướng chính vẫn giữ đủ 10 / 20 / 50 task, và hàng đợi server giữ nguyên.
> - Chỉ kích hoạt phương án này khi hướng chính (H2 / H3 / H5, …) không vượt được frozen ở 50 task.
> - Khi kích hoạt, làm theo lộ trình S0–S8 bên dưới.

**1. Có ổn không? Ổn, nếu viết đúng cách.**

*Thông lệ hiện tại.* Các bài CLIP-CIL gần đây đều chạy tối đa 10–20 task, theo giao thức C3Box (kiểm tra trong `papers/`):
- VIS, BOFA, AREA, PACE: B0 Inc10 / Inc20 / Inc30, B50 Inc10, B100 Inc20, B150 Inc30.
- RanPAC: 5–20 task.

Split 50 task chỉ xuất hiện ở MG-CLIP và DMNSP. Bỏ split này không đi ngược thông lệ.

*Hệ quả với các kết quả đã có:*

| Điều đã chứng minh | Phụ thuộc split 50 task? | Ảnh hưởng khi bỏ |
|---|---|---|
| Head giải tích frozen vượt baseline CLIP OpenAI | Không | Không |
| P2a-gap đạt 85.01 ở 10 task | Không | Không |
| LOCO không bao giờ làm hại, còn baseline cố định siêu tham số thì sụp | **Có** (ở 10 task khoảng cách nhỏ: loco_m 83.78, SDC 83.08) | **Bằng chứng mạnh nhất cho C8 yếu đi.** Giữ 50 task như *stress test* trong phần phân tích |
| SeqFT: LOCO hơn none 13.4 điểm | Không (10 task) | Giữ nguyên |

*Rủi ro:*
- (a) Reviewer hỏi về chuỗi task dài. Trả lời bằng một mục phụ "stress test 50 task", dùng số đã có và ghi đúng là chưa vượt frozen.
- (b) **Ở 20 task, ta cũng chưa vượt frozen:** P2a-gap đạt 82.57, frozen 82.81. Bài toán cần giải chuyển từ 50 task sang 20 task. Mục tiêu 20 task (+1 Last, tức ≥ 83.81) vẫn chưa đạt.

**2. Phạm vi mới**
- **Chính:** split 10 và 20 task trên ≥ 3 dataset, mỗi dataset 3 thứ tự lớp.
- **Phụ:** B50 Inc10 (theo giao thức C3Box), và 50 task CIFAR làm stress test.

| Dataset | 10 task | 20 task | Phụ |
|---|---|---|---|
| CIFAR-100 | B0 Inc10 | B0 Inc5 | B50 Inc10; 50 task (đã có) |
| ImageNet-R (200 lớp) | B0 Inc20 | B0 Inc10 | B100 Inc20 |
| CUB-200 | B0 Inc20 | B0 Inc10 | – |

Trọng số chính là OpenAI ViT-B/16. Thêm một bảng phụ theo giao thức LAION-400M + seed 1993 để so trực tiếp với PACE, VIS, BOFA.

**3. Lộ trình** (server RTX 5000 Ada; CIFAR khoảng 45–60 phút mỗi job)

| Bước | Nội dung | Job | Ước lượng | Cổng quyết định |
|---|---|---|---|---|
| **S0** (đang chạy) | Số 20 task cho các cấu hình đã có: s = 1, s = 0.5, P4a | fix-s1-s20, fix-s05-s20, p4a-gate-s20 | khoảng 3 giờ | Có cấu hình nào ≥ 83.81 (frozen + 1) ở 20 task không |
| **S1** | Đổi hàng đợi: H2 + H5 và H3 chạy ở 10/20 task thay cho 50 task | h125-s{10,20}, h3b1-s1-s{10,20} | khoảng 4 giờ | Chọn cấu hình chính M* = tốt nhất theo Last trung bình 10 + 20 task |
| **S2** | Baseline bù drift ở 20 task: SLDC, DMC-OT, SDC so với loco_m, cùng backbone | p2e-s20 | khoảng 1 giờ | LOCO ≥ mọi baseline ở cả 10 và 20 task |
| **S3** | Độ vững: M* và frozen × 3 thứ tự lớp (repo, seed 1993, seed 0) × {10, 20} | 12 job | khoảng 10 giờ | Báo cáo mean ± std; M* > frozen với p < 0.05 (paired, 3 thứ tự) |
| **S4** | ImageNet-R: nạp dữ liệu, frozen + M* × {10, 20} | 4 job + code nạp dữ liệu (nửa ngày) | khoảng 6 giờ | Lợi ích của thích nghi lớn hơn CIFAR (frozen yếu hơn) |
| **S5** | CUB-200, tương tự S4 | 4 job | khoảng 3 giờ | – |
| **S6** | Baseline chạy lại trên cùng giao thức: MG-CLIP, DMNSP (code gốc) ở ImageNet-R/CUB 10/20; PACE (code công khai) ở CIFAR 10/20 với trọng số OpenAI | khoảng 8 job | khoảng 16 giờ | – |
| **S7** | Ablation của M* ở 10/20 task CIFAR + ImageNet-R: bỏ LOCO (GCV), bỏ chiếu mềm, bỏ co cập nhật, bỏ H3/H5, chỉ dịch tâm so với biến đổi Σ | khoảng 10 job | khoảng 8 giờ | – |
| **S8** | Bảng phụ LAION + seed 1993 (CIFAR B0 Inc10, B50 Inc10) để so với PACE/VIS | 2–4 job | khoảng 3 giờ | – |

**4. Câu chuyện của bài báo theo phạm vi mới**
1. Head giải tích nhiều tầng trên CLIP là mốc rất mạnh. Ghi nhận công VIS/RanPAC; đây không phải đóng góp.
2. Thích nghi backbone chỉ có lời khi theo dõi được thống kê lớp cũ. Phân rã Last = T − τ_G − ε_trk.
3. Đóng góp chính:
   - C8 (LOCO) để chọn mô hình drift;
   - H3 (phạt phần drift không dự đoán được), nếu S1 xác nhận.
4. Kết quả chính ở 10/20 task × 3 dataset × 3 thứ tự lớp. Stress test 50 task là phân tích giới hạn.

**5. Điều chỉnh hàng đợi server (chỉ áp dụng nếu kích hoạt phương án dự phòng):**
- Giữ h125-s05-s50 đang chạy, cho chạy xong.
- Thay h15-s05-s50 và h3b1-s{1,05}-s50 bằng h125-s{10,20} và h3b1-s1-s{10,20}.
- Các job S0 giữ nguyên.

### 4.11 Đa dataset: giao thức B (C3Box, ưu tiên) và giao thức A (OpenAI) (v0.25, 01/12/2026)

**Quyết định của người dùng (01/12):**
- Chạy cả hai giao thức, **ưu tiên B**.
- **GPU dành cho các job CIFAR hiện tại.** Giai đoạn này chỉ chuẩn bị dữ liệu, code và trọng số; mọi việc chạy trên CPU và mạng.

#### 4.11.1 Định nghĩa hai giao thức (chống nhầm)

| | **Giao thức B (C3Box)** — ưu tiên | **Giao thức A (OpenAI)** |
|---|---|---|
| Mục đích | So trực tiếp với các bài CLIP-CIL mới nhất (VIS, BOFA, AREA, PACE, ENGINE, …) bằng số trong bảng của họ | So với MG-CLIP, DMNSP, DMC-OT, SeGP-CL; nối tiếp toàn bộ kết quả CIFAR đã có |
| Trọng số | **LAION-400M**: `open_clip` ViT-B-16, `pretrained='laion400m_e32'`. Đúng file C3Box dùng (`utils/inc_net.py`) | OpenAI CLIP ViT-B/16 (gói `clip`) |
| Dataset | 9 tập con của C3Box: CIFAR-100 (100 lớp), CUB-200 (200), ImageNet-R (200), ObjectNet (200), Aircraft (100), Cars (100), Food (100), SUN (300), UCF (100) | CIFAR-100 (đã có), ImageNet-R (tập con C3Box), TinyImageNet (DMNSP dùng), Food-101 (MG-CLIP dùng) |
| Thứ tự lớp | `np.random.seed(1993); np.random.permutation(n)`, đã kiểm tra trùng `get_order("seed1993", n)` | CIFAR: repo, seed 1993, seed 0. Tập khác: seed 1993, seed 0, seed 1 |
| Split | **B0** Inc{10, 20, 30} (10 task) và **B-half** Inc{10, 20, 30} (base = n/2, rồi 5 task) | 10 / 20 / 50 task (50 task chỉ khi mỗi task có ≥ 2 lớp) |
| Baseline | Lấy số từ bảng paper (cùng giao thức). Không chạy lại | Chạy lại MG-CLIP và DMNSP bằng code gốc trên ImageNet-R (code đã có trên server) |
| Phương pháp của ta | FROZEN (head giải tích nhiều tầng) + h125 (cấu hình nền hiện tại, cố định trước khi chạy) | Như bên B |

Lưu ý: giao thức B **bất lợi cho ta trên CIFAR**, vì mọi lựa chọn trước đây được chỉnh với trọng số OpenAI. Không được chỉnh lại siêu tham số trên tập test của giao thức B; mọi siêu tham số giữ đúng như h125.

#### 4.11.2 Việc chuẩn bị (không dùng GPU)

| # | Việc | Trạng thái |
|---|---|---|
| D1a | Clone C3Box và PACE lên server (`~/CL_CLIP/C3Box`, `~/CL_CLIP/PACE`) để lấy danh sách lớp, template và link dữ liệu | ✅ 01/12 |
| D1b | Tải dữ liệu C3Box về `~/CL_CLIP/data/c3box/<tên>/{train,val}`. Script `~/CL_CLIP/data/dl_c3box.sh`; log ở `~/CL_CLIP/data/c3box/download.log` | ⏳ Đang tải (Google Drive): imagenetr, cub200, aircraft, cars, food101, ucf101. SUN và ObjectNet chỉ có link OneDrive, cần cách tải riêng |
| D1c | Giải nén; kiểm tra số lớp, số ảnh, và thứ tự `labels.json` có khớp thứ tự thư mục ImageFolder (sắp theo tên) không | ✅ imagenetr 200 lớp (24 000 / 6 000 ảnh); cub200 200 (9 430 / 2 358); aircraft 100 (6 535 / 3 269); cars 100 (4 135 / 4 083; `labels.json` có 102 tên nên lấy tên lớp từ thư mục); food101 100 (79 988 / 20 012); ucf101 100 (10 553 / 2 639); tinyimagenet 200 (100 000 / 10 000). ⏳ SUN, ObjectNet đang tải |
| D2a | Cài `open_clip_torch 2.26.1`, `timm 0.9.16`, `safetensors` (dùng `--no-deps`, torch giữ nguyên 2.1.2) và `gdown 5.2.0` | ✅ 01/12 |
| D2b | Tải trọng số `laion400m_e32` (599 MB, cache HuggingFace) và kiểm tra cấu trúc: transformer **batch_first = True** (N, L, D), MLP là `nn.Linear` c_fc/c_proj (LoRA bọc được), đường trích đặc trưng của ta khớp `encode_image` (sai lệch 0.0) | ✅ 01/12 |
| D2c | Tổng quát hoá code (`heads.py`, `p2_adapt.py`): `DATASET`, `BACKBONE`, `INIT_CLS` (B-half), `get_order(name, n)`, `task_bounds`, xử lý layout batch-first (token CLS là `x[:, 0]`), chế độ `MODE: "FROZEN"`, chế độ `SMOKE` cho test trên CPU | ✅ Code xong; kiểm tra local: task_split của CIFAR B0 trùng bản cũ, B-half cho 6 task, thứ tự lớp trùng C3Box |
| D2d | Smoke test trên **CPU** ở server: LAION + ImageNet-R / Cars (B-half), OpenAI + CIFAR | ✅ Lần 2 qua cả 4 bài: FROZEN ImageNet-R B100 Inc20; h125 ImageNet-R B0 Inc20; h125 Cars B50 Inc10; h125 CIFAR OpenAI B0 Inc10. Lần 1 đã phát hiện và sửa 2 lỗi: (i) code còn cứng 100 lớp (`RPStats n_cls`, `remap`); (ii) Cars có 102 tên cho 100 lớp |
| D3 | Kiểm tra tính đúng khi có GPU: zero-shot / frozen trên CIFAR với LAION, so với bảng C3Box (ZS-CLIP B0 Inc10: 81.81 / 71.38; SimpleCIL 84.15 / 76.63) | Chờ GPU rảnh |
| D4 | Chạy FROZEN + h125, giao thức B: ImageNet-R → CUB → Aircraft → Cars → Food → UCF → SUN → ObjectNet; B0 và B-half | Chờ GPU rảnh |
| D5 | Giao thức A: ImageNet-R, TinyImageNet, Food-101 với OpenAI; chạy lại MG-CLIP / DMNSP trên ImageNet-R | Sau D4 |

#### 4.11.4 Dữ liệu sẵn sàng theo từng phương pháp (cập nhật 01/12, 12:50)

Đường dẫn gốc trên server: `~/CL_CLIP/data/` (= `~/LDNhat_UET/CL_CLIP/data/`).

| Dataset | Ta (SPAN-CLIP: FROZEN / h125) | MG-CLIP (code gốc) | DMNSP (code gốc) | Thứ tự lớp chung |
|---|---|---|---|---|
| CIFAR-100 | ✅ `cifar100/` | ✅ (đã chạy R) | ✅ (đã chạy R) | `repo` (giao thức A); `seed1993` (giao thức B) |
| ImageNet-R (200) | ✅ `c3box/imagenetr/{train,test}` (24 000 / 6 000) | ✅ cùng thư mục (`dataset_root`), có sẵn config `imagenet_r_20-20.yaml` | ✅ **port từ MG-CLIP**: class `ImageNet_R`, `dataset_reqs/`, config `imagenet_r_20-20.yaml` lấy từ config CIFAR của DMNSP (DMNSP không công bố config ImageNet-R; **siêu tham số chưa được chỉnh**, phải ghi rõ khi báo cáo) | `mgclip_imagenetr`; cả ba phương pháp đánh số lớp theo wnid đã sắp xếp nên dùng thẳng |
| TinyImageNet (200) | ✅ `c3box/tinyimagenet/{train,val}` (ImageFolder, 100 000 / 10 000) | ✅ `baselines/tinyimagenet/tiny-imagenet-200/` (cấu trúc gốc cho `continuum`) | ✅ cùng thư mục; đã thêm `dataset_reqs/` (trước đây thiếu, sẽ lỗi), có config 100-10/20/5 | `dmnsp_tinyimagenet`: thứ tự của DMNSP (theo `wnids.txt`) **đã ánh xạ** sang nhãn của ta (wnid đã sắp xếp), nên mọi phương pháp thấy cùng một chuỗi lớp thật |
| CUB, Aircraft, Cars, Food, UCF (C3Box) | ✅ giao thức B | – (không thuộc giao thức A) | – | `seed1993` |
| SUN, ObjectNet (C3Box) | ⏳ đang tải (OneDrive) | – | – | `seed1993` |
| Food-101 đầy đủ (MG-CLIP) | ❌ chưa tải (5 GB) | ❌ | – | Ưu tiên thấp |

Thứ tự lớp chung lưu ở `~/CL_CLIP/data/extra_orders.json`. Pipeline của ta đọc bằng `CFG["ORDER"] = "mgclip_imagenetr"` hoặc `"dmnsp_tinyimagenet"`. Script: `data/tools/prep_baselines.py`.

**Lưu ý chia split của baseline:**
- ImageNet-R ở MG-CLIP là 20-20, tức 10 task. Có thể thêm 10-10 (20 task).
- TinyImageNet ở DMNSP là B100 Inc{10, 20, 5}, tức 1 task gốc + 10 / 5 / 20 task.
- Ta chạy đúng các split đó để so trực tiếp.

#### 4.11.5 DANH SÁCH DATASET CHỐT (v0.26, 01/12/2026)

**Nguyên tắc chọn:**
- (i) Phải có **đúng những bộ mà baseline trực tiếp đã báo cáo**, để so được bằng số của họ hoặc chạy lại.
- (ii) Ưu tiên bộ có thể **kiểm chứng dự đoán** ở 4.11.3: frozen yếu thì lợi ích từ thích nghi lớn.
- (iii) Chỉ dùng bộ đã có, hoặc tải được hợp lệ, trên server.

**Tầng 1: BẮT BUỘC (bảng chính của bài)**

| # | Dataset | Số lớp | Train / test | Giao thức | Split | Thứ tự lớp | So với | Vì sao bắt buộc |
|---|---|---|---|---|---|---|---|---|
| 1 | CIFAR-100 | 100 | 50 000 / 10 000 | A | B0 Inc10 / Inc5 / Inc2 (10 / 20 / 50 task) | repo, seed 1993, seed 0 | MG-CLIP, DMNSP (paper + chạy lại), DMC-OT, SeGP-CL, MoE4Adapters | Benchmark chung của mọi bài CLIP-CIL |
| 2 | ImageNet-R | 200 | 24 000 / 6 000 | A | B0 Inc20 (10 task), B0 Inc10 (20 task) | `mgclip_imagenetr`, seed 1993, seed 0 | MG-CLIP và DMNSP chạy lại trên cùng split | Có trong bảng chính của MG-CLIP và DMNSP; khác miền ảnh (tranh, hoạt hình), frozen yếu |
| 3 | TinyImageNet | 200 | 100 000 / 10 000 | A | B100 Inc10 / Inc20 / Inc5 (11 / 6 / 21 task), đúng config DMNSP | `dmnsp_tinyimagenet` (+ seed 1993 cho Inc10) | DMNSP (paper + chạy lại), MG-CLIP chạy lại | Có trong bảng chính của DMNSP |
| 4–12 | **9 bộ C3Box:** CIFAR-100, CUB-200, ImageNet-R, ObjectNet, Aircraft, Cars, Food, SUN, UCF | 100 / 200 / 300 | xem 4.11.4 | B (LAION) | B0 Inc{10, 20, 30} và B-half (B50 Inc10 / B100 Inc20 / B150 Inc30) | seed 1993 (theo giao thức) | VIS, BOFA, AREA, PACE, ENGINE, … (số trong bảng của họ) | Đây là bảng chuẩn của mọi bài CLIP-CIL 2025–2026 nhóm LAMDA. Thiếu bộ nào thì reviewer sẽ hỏi |

**Tầng 2: tuỳ chọn (chỉ làm khi tầng 1 xong và còn thời gian)**

| Dataset | Lý do để sau | Điều kiện |
|---|---|---|
| ImageNet-100 / ImageNet-1K (MG-CLIP) | Cần ILSVRC-2012 (khoảng 150 GB, phải đăng ký tải). Server không có | Nếu tìm được nguồn ImageNet hợp lệ |
| VTAB (MG-CLIP) | Gồm 5 bộ nhỏ, ít bài khác dùng | – |
| Food-101 đầy đủ 101 lớp (MG-CLIP, phần phụ) | Đã có Food (100 lớp) trong C3Box | – |

**Không làm:** Core50, Caltech101, Oxford Pets, ImageNet-A, ImageNet-C. Lý do: không thuộc bảng chính của baseline nào ta so.

**Phương pháp chạy trên mỗi dataset tầng 1:**
- **FROZEN:** head giải tích nhiều tầng.
- **h125:** cấu hình nền hiện tại, gồm s₁ = s = 0.5, LOCO. Cố định trước khi chạy và **không chỉnh trên tập test**.
- **none:** cùng backbone với h125 nhưng không bù drift (có sẵn trong mỗi job). Dùng để đo đóng góp của LOCO.

**Ước lượng GPU** (RTX 5000 Ada; thời gian tỉ lệ với số ảnh train; CIFAR h125 10 task khoảng 50 phút):

| Phần | Số job | GPU-giờ | Thời gian thực (2 job song song) |
|---|---|---|---|
| Giao thức B: 9 bộ × 2 split × (FROZEN + h125) | 36 | khoảng 11 | khoảng 6 giờ |
| Giao thức A, của ta: ImageNet-R 2 split × 3 thứ tự; TinyImageNet 3 split + 2 thứ tự thêm | 11 | khoảng 10 | khoảng 5 giờ |
| Giao thức A, baseline chạy lại: MG-CLIP và DMNSP × {ImageNet-R 20-20, TinyImageNet 100-10 / 20 / 5} | 8 | khoảng 14 | khoảng 7 giờ |
| **Tổng tầng 1** (ngoài các job CIFAR đang chạy) | **55** | **khoảng 35** | **khoảng 18 giờ** |

**Thứ tự chạy khi GPU rảnh:**
- (1) Chạy thử ngắn MG-CLIP và DMNSP trên ImageNet-R / TinyImageNet, để kiểm tra bản port. Mỗi baseline vài phút.
- (2) Giao thức B, theo thứ tự ImageNet-R → CUB → Aircraft → Cars. Đây là các bộ kiểm chứng dự đoán 4.11.3.
- (3) Giao thức B, các bộ còn lại: CIFAR, Food, UCF, SUN, ObjectNet.
- (4) Giao thức A, của ta.
- (5) Baseline chạy lại.

#### 4.11.3 Dự đoán cần kiểm (từ mô hình (a, b, τ_G), mục 0.2)
Ở tập mà frozen yếu (ImageNet-R, Aircraft, Cars, CUB), lợi ích của thích nghi (a) lớn hơn, nên h125 sẽ vượt FROZEN nhiều hơn so với CIFAR. Ở tập gần dữ liệu pretrain (Food, CIFAR với LAION), độ vượt sẽ nhỏ. Ghi lại trước khi chạy để tránh hợp lý hoá sau khi có kết quả.

---

### 4.12 KẾ HOẠCH GIAO THỨC A (v0.27, 01/12/2026): làm xong A trước, B tạm dừng

**Quyết định của người dùng (01/12, 17:30):** giao thức B tạm dừng; ưu tiên làm xong giao thức A.
- Kết quả B đã có (FROZEN 4 bộ; h125 ImageNet-R; 2 job CUB đang chạy nốt) giữ lại ở REPORT Phần PB.
- Các job aircraft / cars `-h125-*-df90` đã huỷ khỏi hàng đợi.

**Bài học từ B, áp dụng cho A:**
- Mọi job trên ImageNet-R / TinyImageNet đặt `GCV_DF_FRAC = 0.9`. ImageNet-R chỉ có khoảng 120 ảnh mỗi lớp, nên ở các task đầu N < M.
- **Dự đoán ở 4.11.3 đã sai một phần** (ImageNet-R với LAION: frozen yếu nhưng h125 không hơn FROZEN). Ghi lại **trước khi chạy A**: với trọng số OpenAI trên ImageNet-R, nếu T − FROZEN < 1 thì h125 sẽ không thắng, vì ε_trk + τ_G ≈ 2–3.

#### A0. Chạy thử bản port baseline (khoảng 1 GPU-giờ) — làm ngay
| Việc | Chi tiết | Đạt khi |
|---|---|---|
| A0.1 MG-CLIP trên ImageNet-R 20-20 | config có sẵn; `dataset_root=~/CL_CLIP/data/c3box/imagenetr`; 1 epoch, chặn ở 2 task | chạy hết, acc task 1 hợp lý (> 80%) |
| A0.2 DMNSP trên ImageNet-R 20-20 | bản port (class `ImageNet_R`, config lấy từ CIFAR) | như trên |
| A0.3 DMNSP trên TinyImageNet 100-10 | config gốc, `dataset_reqs/` đã thêm | như trên |
| A0.4 **MG-CLIP trên TinyImageNet**: phải **port thêm** (MG-CLIP không có config TinyImageNet) | lấy cấu trúc từ config của DMNSP, giữ siêu tham số của MG-CLIP (CIFAR) | như trên |
| A0.5 FROZEN của ta (OpenAI) trên ImageNet-R và TinyImageNet | rất nhanh (vài phút) | Last ổn định; Avg gần oracle |

#### A1. Ta trên ImageNet-R (OpenAI) — khoảng 4 GPU-giờ
- FROZEN: B0 Inc20 (10 task) và B0 Inc10 (20 task). Last không phụ thuộc thứ tự lớp; Avg cần 3 thứ tự.
- h125: {Inc20, Inc10} × 3 thứ tự (`mgclip_imagenetr`, `seed1993`, `seed0`) = 6 job. Cấu hình giữ đúng CIFAR, chỉ thêm `GCV_DF_FRAC = 0.9`.
- Tên job: `pa-imagenetr-<frozen|h125>-i<20|10>-<order>`.
- **Cổng A1 (quyết định hướng):**
  - h125 > FROZEN theo tiêu chí 1.3 (Δ̄ ≥ 2σ, 3 thứ tự) → đi tiếp A2.
  - Ngược lại → mở **H6 (quy tắc tự quyết có thích nghi hay không, mục 4.12.1)** song song với A2.

#### A2. Ta trên TinyImageNet (OpenAI) — khoảng 8–10 GPU-giờ
- Split đúng như DMNSP: B100 Inc10 / Inc20 / Inc5 (11 / 6 / 21 task), thứ tự `dmnsp_tinyimagenet`.
- Thêm `seed1993`, `seed0` cho Inc10 để có 3 thứ tự.
- FROZEN + h125, tổng 5 job h125 (mỗi job khoảng 1.5–2 giờ: 100 000 ảnh train, gấp đôi CIFAR).

#### A3. Chạy lại baseline — khoảng 14 GPU-giờ
- MG-CLIP và DMNSP × {ImageNet-R 20-20, TinyImageNet 100-10 / 20 / 5} = 8 job; ImageNet-R dùng đúng thứ tự `mgclip_imagenetr`.
- Ghi rõ trong bài: DMNSP trên ImageNet-R và MG-CLIP trên TinyImageNet là **bản port, siêu tham số không chỉnh**.

#### A4. CIFAR 50 task (song song, không cần GPU nhiều)
- 50 task vẫn trượt tiêu chí (Δ̄ = +0.59 ± 0.40). Việc còn lại là lý thuyết: sửa mô hình T(s) bão hoà, ε_trk tăng nhanh hơn bậc hai; viết định lý LOCO.
- Nếu H6 thành công, chạy lại 50 task với H6. H6 có thể chọn s nhỏ hơn hoặc dừng thích nghi sớm, nên có cơ hội cải thiện 50 task.

#### Thứ tự chạy và thời gian (2 job song song)
| Bước | GPU-giờ | Thời gian thực |
|---|---|---|
| A0 | khoảng 1 | khoảng 0.5–1 giờ |
| A1 | khoảng 4 | khoảng 2–2.5 giờ |
| A2 | khoảng 9 | khoảng 5 giờ |
| A3 | khoảng 14 | khoảng 7 giờ |
| **Tổng** | **khoảng 28** | **khoảng 15 giờ** |

#### 4.12.1 H6 (chỉ mở nếu trượt cổng A1): quyết định có thích nghi hay không, dựa trên dữ liệu train
- Last = T − τ_G − ε_trk. Thích nghi chỉ có lời khi ΔT = T − FROZEN > τ_G + ε_trk.
- Ước lượng cả ba đại lượng **không dùng test**:
  - ΔT: dùng phần dữ liệu train để riêng (held-out) của task hiện tại.
  - τ_G: so head dựng từ thống kê thật với head dựng từ bank Gaussian, trên chính dữ liệu task hiện tại.
  - ε_trk: dùng sai số LOCO của mô hình drift (đã có).
- Nếu không có lời: giữ backbone cũ ở task đó (s = 0), tức lùi về FROZEN. Như vậy phương pháp **không bao giờ tệ hơn FROZEN quá nhiễu**, và vẫn giữ phần lợi trên CIFAR.
- Đóng góp cho bài: một quy tắc có cơ sở từ phân rã (T, τ_G, ε_trk), kiểm chứng trên nhiều dataset. Nhờ đó luận điểm "khi nào thích nghi có lợi" có thực nghiệm chống lưng.

### 4.13 PHƯƠNG ÁN SAU KHI RÀ SOÁT SOTA (v0.28, 02/12/2026; **người dùng duyệt 02/12, S1 đang triển khai**)

**Vị trí hiện tại (Avg / Last, OpenAI ViT-B/16, 10 task):**
- CIFAR-100: ta 90.45 / 85.75 > SOTA mới nhất (SeGP-CL 89.8 / 84.6). **Vẫn dẫn đầu.**
- ImageNet-R: ta 86.95 / 82.38 < SeGP-CL 88.9 / 84.8, GR4CIL 89.50 / 84.15. **Kém khoảng 2 Avg và 2.4 Last.**
- TinyImageNet: ngang DMNSP; chưa thấy bài mới nào hơn DMNSP.
- LAION (C3Box): mới có FROZEN 82.89 / 75.42 trên ImageNet-R, kém TAP 88.06 / 83.05 rất xa. Chưa có text, h125 thua FROZEN.

**Luận điểm bài báo đề xuất (thay cho luận điểm cũ):**
> "Mọi núm điều chỉnh của một hệ CIL exemplar-free trên CLIP (λ của head, trọng số text–visual, mô hình drift, mức cập nhật backbone, độ co hiệp phương sai) đều chọn được bằng tiêu chí ngoài mẫu dạng đóng (GCV / LOO / LOCO) trên dữ liệu task hiện tại, không cần tập validation, không dữ liệu cũ, không chỉnh trên test."
- Một siêu tham số chung cho 12 dataset × 2 backbone.
- Đánh thẳng vào điểm yếu của TAP, GR4CIL, SeGP-CL, MG-CLIP: họ đặt β, γ cố định, hoặc chọn trên chính benchmark.
- Phần mới: LOO cho fusion, LOCO cho drift, chọn mức cập nhật theo drift dự đoán được. Phần đã có (ridge RP, Gaussian replay, PoE) là khung.

**Giai đoạn S1 (1–2 ngày, rẻ, phần lớn offline trên đặc trưng đã trích): đóng khoảng cách ImageNet-R**

| # | Việc | Nguồn ý tưởng | Kỳ vọng | Mới? |
|---|---|---|---|---|
| S1.1 | Expert text mạnh hơn: ensemble 80 template của CLIP (+ trọng số template theo lớp chọn bằng LOO) | CLIP, TAP, PACE++ | +0.5–1 Avg, ít Last | không (chỉ phần chọn bằng LOO) |
| S1.2 | Mở rộng LOO chọn cả *dạng* fusion: tích (PoE) / tổng xác suất / nhiệt độ text | MG-CLIP β, PACE | ±1 | phần LOO là mới |
| S1.3 | **Head Gaussian cho mọi lớp với hiệp phương sai co** Σ = α₁Σ_c + α₂Σ_pool + α₃I, hạng thấp, (α, r) chọn bằng GCV. Giải thích G > T bằng "replay Gaussian = Tikhonov có cấu trúc". Có thử nghiệm offline 5 nhánh để tách nguyên nhân | LR-RGDA, FeCAM, TAP | Giải thích (a); có thể +1 trên ImageNet-R | phần giải thích + chọn dạng đóng là mới |
| S1.4 | GCV với số mẫu hiệu dụng / LOO dạng đối ngẫu khi N < M | VILA (LOOCV λ), RanPAC (hold-out) | Ổn định các task đầu, tăng Avg | thấp |
| S1.5 | Ghép S1.1–S1.4 vào h125 + text; chạy lại ImageNet-R 10 / 20 task × 3 thứ tự | – | Mục tiêu ≥ 88.5 / 84.5 | – |

**S1 đã cài như thế nào (v0.29, 02/12, 16:30):** chế độ `CFG["MODE"] = "S1"` trong `spanclip/jobs/p2_adapt.py` (hàm `run_s1`), chạy trên backbone đóng băng.

| Mục | Cài đặt | Tên trong file kết quả |
|---|---|---|
| S1.1 | Expert text `t1` (1 template "a good photo of a {}.") và `t80` (80 template chung của CLIP, lấy trung bình embedding). Trọng số template theo lớp: **chưa làm** | `t1_*`, `t80_*`; `*_zs` = chỉ zero-shot |
| S1.2 | 3 dạng ghép: `poe` (tích), `mix` (trộn hai posterior), `mg` (logit text + b · xác suất visual, kiểu MG-CLIP); nhiệt độ text τ ∈ {50, 100}. Tham số từng dạng và dạng tốt nhất (`all`) chọn bằng NLL leave-one-out trên ảnh task hiện tại (`fuse_select`) | `t80_poe`, `t80_mix`, `t80_mg`, `t80_all` |
| S1.4 | λ chọn bằng sai số LOO trên ảnh task hiện tại (`loo_lambda`), so với GCV | `head` (GCV) và `head_lamloo` |
| S1.3 | Thí nghiệm ở bước cuối, mọi lớp: T (thống kê thật), T cân bằng lớp, T + nhiễu đẳng hướng, G của h125 (mm + RB), G với thang phần dư {0, 0.5, 1, 2, 4}, hạng {8, 16, 64}, trộn hiệp phương sai chung {0.5, 0.9}, số mẫu thật, T + G | `study` (part `gauss`) |

- Các mục `*_oracle` (điểm lưới tốt nhất trên test) và toàn bộ thí nghiệm S1.3 là **chẩn đoán**, không phải phương pháp.
- Kiểm tra: LOO dạng đóng khớp tính trực tiếp (sai lệch 8e-9); smoke test trên server đạt.
- **Chưa làm trong lượt này:** nhánh không dùng random projection của S1.3; chọn tham số bộ sinh Gaussian bằng tiêu chí không dùng test; S1.5 (ghép vào h125).
- Job: `s1-imagenetr-i20`, `s1-cifar100-i10`, `s1-tinyimagenet-b100i10` (OpenAI, khoá 30% GPU).

**Ghi nhận thêm về Avg trên TinyImageNet:** ở task đầu (100 lớp), h125 của ta đạt 83.6, còn DMNSP đạt 88.0. Khoảng cách Avg ở bộ này nằm ở **độ mạnh thích nghi của task đầu** (h125 co cập nhật task 1 một nửa và dừng sớm theo luật gap), thuộc phạm vi S2 chứ không phải S1.

**KẾT QUẢ S1 và việc tiếp theo (v0.30, 02/12, 23:00):**

| Mục S1 | Kết quả trên ImageNet-R | Quyết định |
|---|---|---|
| S1.1 text 80 template | +0.05 sau khi ghép | Bỏ (giữ 1 template) |
| S1.2 chọn dạng ghép bằng LOO | PoE đã tốt nhất; "tự chọn dạng" kém hơn | Giữ PoE |
| S1.4 λ bằng LOO task hiện tại | Trùng GCV khi không có trọng số | Giữ GCV |
| S1.3 vì sao G > T | **Do mất cân bằng lớp**, không phải regularization | **Thêm cân bằng lớp `CLS_BAL = 500`** |
| S1.5 h125 + text + cân bằng, 10 task × 3 thứ tự | **87.80 ± 0.36 / 83.32 ± 0.32**; vượt MG-CLIP (87.58 / 82.67) và DMNSP (87.49 / 81.94) | Cổng 88 / 84 **chưa đạt**; còn kém các bài 2026 khoảng 1 điểm |

**S1.6 (đang chờ GPU): GCV với cỡ mẫu hiệu dụng.**
- Vấn đề: với hàng có trọng số, GCV đang dùng N = Σw. Khi w_c = 500/n_c, N lớn hơn nhiều so với lượng thông tin thật, nên GCV chọn λ quá nhỏ (task 2–3 của h125; từ task 5 của FROZEN).
- Lập luận: đòn bẩy của hàng i trong ridge có trọng số là wᵢhᵢᵢ, và Σᵢ wᵢhᵢᵢ = df. Sai số LOO có trọng số là Σ wᵢ rᵢ² / (1 − wᵢhᵢᵢ)² / Σw. GCV thay đòn bẩy từng hàng bằng trung bình có trọng số của nó; nếu hᵢᵢ xấp xỉ đều thì trung bình đó là df · Σw² / (Σw)² = df / n_eff, với **n_eff = (Σw)² / Σw²** (cỡ mẫu hiệu dụng Kish).
- Công thức: GCV(λ) = RSS_w(λ) / (1 − df(λ)/n_eff)², chỉ xét df < 0.9 · n_eff. Khi mọi w = 1 thì n_eff = N, trùng công thức cũ (đã kiểm: chọn cùng λ).
- Cài: `CFG["GCV_NEFF"]`, `RPStats.W2`, `n_eff(st)` trong `heads.py`.
- Job: `s1d-imagenetr-i20` (FROZEN) và `pa-imagenetr-h125txtb5n-i20-{mg,seed1993,seed0}`. So với 87.80 / 83.32; kỳ vọng tăng Avg (bỏ cú tụt ở task 2–3).

**Thứ tự việc sau S1.6:**
1. **Chốt cấu hình head** (cân bằng 500 + text PoE-LOO + GCV n_eff nếu thắng) và chạy lại trên CIFAR (10 / 20 / 50) và TinyImageNet (3 split) để xác nhận không làm hại ở bộ cân bằng sẵn. Kỳ vọng không đổi.
2. **Kiểm giả thuyết "co mạnh ép lớp nhỏ":** recall theo cỡ lớp trước / sau cân bằng; báo thêm accuracy trung bình theo lớp trên ImageNet-R.
3. **Kiểm lại số và split của SeGP-CL, GR4CIL, DuLBE, TAP** từ paper gốc (hiện là số do agent đọc).
4. **Bắt đầu S2**, theo thứ tự ưu tiên mới:
   - S2.0 (mới, rẻ): thích nghi task đầu mạnh hơn (STEP_T1, số bước), vì khoảng cách Avg trên TinyImageNet nằm ở task đầu (83.6 so với 88.0 của DMNSP).
   - S2.2: chọn mức cập nhật s_t theo drift dự đoán được, cho phép s_t = 0.
   - S2.1: chiều chiếu xuống của LoRA từ gradient đã chiếu mềm.
5. Kaggle reset quota 05/12: dùng cho các job FROZEN nhẹ của giao thức B.

**Giai đoạn S2 (3–5 ngày): tăng T và giảm ε_trk của phần thích nghi**

| # | Việc | Nguồn | Kỳ vọng | Mới? |
|---|---|---|---|---|
| S2.1 (**03/12: âm, bỏ**) | **Chiều chiếu xuống của LoRA cố định, lấy từ gradient đã chiếu mềm** (bài toán trị riêng tổng quát max tr(AᵀGGᵀA) s.t. Aᵀ(I + S/ε)A = I), mỗi task một nhánh, chỉ train B, rồi gộp | KeepLoRA, InfLoRA | T tăng mạnh trên LAION / fine-grained (+1–2); drift tuyến tính theo B | dạng mềm là mới |
| S2.2 | **Chọn mức cập nhật s_t theo drift dự đoán được** (cho phép s_t = 0): ước lượng (lợi T) − (ε_trk dự đoán bằng phần dư LOCO) trên dữ liệu task hiện tại | Luận điểm "phạt drift không dự đoán được" | Không bao giờ thua FROZEN (LAION, CIFAR 50 task) | **cao** |
| S2.3 | Loại không gian con chính của trọng số W_p (ε_w = 0.85) khỏi update | KeepLoRA | +0–1, giữ zero-shot cho expert text | thấp |

**Giai đoạn S3: đánh giá đầy đủ**
- Giao thức A: CIFAR 10 / 20 / 50, ImageNet-R 10 / 20, TinyImageNet 5 / 10 / 20 (3 thứ tự lớp).
- Giao thức B: 9 bộ C3Box (LAION).
- Baseline mới phải có trong bảng: TAP, SeGP-CL, GR4CIL, DuLBE, HopDC, VILA (ghi chú khác giao thức).

**Cổng quyết định:**
- Sau S1: ImageNet-R 10 task ≥ 88 / 84.
  - Không đạt → cân nhắc thêm patch top-k (PACE) hoặc mô tả lớp bằng LLM.
- Sau S2.2: LAION ImageNet-R ≥ FROZEN + text.
  - Không đạt → bài chuyển trọng tâm sang "frozen + chọn mô hình dạng đóng", và phần thích nghi chỉ là tuỳ chọn có cổng.

## 5. Hạ tầng và quy ước

### 5.1 Hạn mức GPU Kaggle (kiểm tra 29/11/2026 bằng `kaggle quota`)

| Tài khoản | Đã dùng | Còn lại | Ghi chú |
|---|---|---|---|
| nhatloidinh | 9.92 giờ | **20.08 giờ** | |
| nhatloiidinhhn3 | 11.06 giờ | **18.94 giờ** | |
| loidinhnhat | 0.54 giờ | **29.46 giờ** | |
| ~~linhnhtlinhnht~~ | – | – | **Không dùng được:** chưa xác thực số điện thoại nên không có GPU (người dùng xác nhận 29/11) |
| *Sau P1 + E2.0 (kiểm tra lại 29/11)* | | nhatloidinh 18.04 giờ · nhatloiidinhhn3 18.02 giờ · loidinhnhat 27.96 giờ | **Tổng còn 64.0 giờ** |
| **Tổng** | | **68.5 giờ** | Mỗi tài khoản có 30 giờ/tuần; hạn mức làm mới lúc **05/12/2026 00:00 UTC** (07:00 giờ VN) |

**Phân bổ đề xuất đến 05/12:**
- P1: 3 giờ.
- E2.0: 2 giờ.
- E0.1: 1 giờ.
- P2: khoảng 18 giờ.
- Dự phòng: khoảng 44 giờ, dùng cho P3 hoặc P2 lặp lại.
- P4 để sang tuần sau.
- Mỗi tài khoản chạy tối đa 2 job song song (`queue.sh`).
- Kernel của một tài khoản không đọc được output private của tài khoản khác. Vì vậy job P1 chạy trên chính tài khoản đã có đặc trưng P0:
  - `nhatloiidinhhn3` → `cl-clip-p0-repo`;
  - `loidinhnhat` → `cl-clip-p0-seed1993`;
  - `nhatloidinh` → `cl-clip-p0-analytic-heads`.

### 5.2 Quy ước khác
- **Chạy:** Kaggle T4 qua `kaggle/launch.sh` và `kaggle/queue.sh`. Batch 128 dùng gradient accumulation với micro-batch 64. Server ctuet dùng chung, phải hỏi trước khi dùng.
- **Code mới:** viết trong `spanclip/`. Mỗi thành phần bật/tắt bằng cờ để chạy ablation.
- **Kết quả:** `kaggle/results/<run>/` kèm config. Ghi vào REPORT.md (từng giai đoạn) và vào mục 6.

---

## 6. Nhật ký kết quả

| Ngày | Version | Thí nghiệm | Kết quả chính | Ghi chú |
|---|---|---|---|---|
| 28/11/2026 | v0.1 | Tái hiện MG-CLIP và DMNSP, 3 split | Xem mục 1.1 | DMNSP khớp paper trong ±0.5. MG-CLIP lệch −0.4 ở 10 task, −1.45 ở 20 task. |
| 29/11/2026 | v0.2 | P0: frozen CLIP + 5 loại head, 3 thứ tự lớp | RanPAC h M=10k: 88.20 / 82.92 (10 task), 88.64 / 82.79 (20 task), 88.72 / 82.92 (50 task). Last không đổi theo số task. | Chi tiết trong REPORT.md, phần P0. λ chọn chưa ổn định. |
| 29/11/2026 | v0.3 | Kiểm tra hạn mức GPU; thiết kế lại P1 và P2 | Còn 68.5 giờ GPU chắc chắn dùng được | Chờ duyệt. |
| 29/11/2026 | v0.4 | Khởi chạy P1 (job p1-A1, p1-A2 trên loidinhnhat; p1-E14 trên nhatloidinh) và E2.0 (trên nhatloiidinhhn3) | Đang chạy | Smoke test local đạt: GCV khớp brute-force; Mệnh đề C1.2 đúng trên dữ liệu giả. |
| 29/11/2026 | v0.6 | P1 (E1.1–E1.5) | Frozen tốt nhất: L8–12n + RP10k + GCV → Last 82.81. GCV: Last = 81.41 giống hệt ở 9 tổ hợp thứ tự × split (M=5k). Prior text: +0.0. Fusion zero-shot: +0.07. Tầng 8–12: +0.6–0.8. M từ 10k lên 15k: +0.47. | GCV thấp hơn oracle 0.3–0.9. M=20k hết bộ nhớ GPU. |
| 29/11/2026 | v0.6 | E2.0 (LoRA joint, 3 epoch) | RP10k trên h: 82.07 (frozen) → 87.37 → 88.96 → **89.61**. Text head: 67.22 → 89.14. | **Qua cổng**, tiếp tục P2 trên CIFAR. |
| 29/11/2026 | v0.7 | Khởi chạy P2: p2a (3 split), p2b-seqft (c=∞), p2b-c1, p2b-c01, p2b-c001 (split 10 và 50 task) | Đang chạy | Kiểm tra local phép chiếu LoRA: chặn C2.1 đúng; drift giảm đơn điệu theo c. |
| 29/11/2026 | v0.8 | P2a (3 split) | 10 task: **90.23 / 84.72**; 20 task: 88.96 / 82.23; 50 task: 77.40 / 65.61 | Mục tiêu 10 task đạt (1 thứ tự lớp). 50 task thất bại do quá khớp ở task 1. |
| 29/11/2026 | v0.8 | P2b, c ∈ {∞, 1, 0.1, 0.01} (10 và 50 task) | Last với thống kê cũ: 29.6 / 51.5 / 60.8 / 60.5 (10 task); 2.5 / 29.4 / 42.7 / 53.3 (50 task). Với thống kê làm mới: 84.7–86.9 / 78.5–84.5. | Drift của thống kê là nút thắt; chiếu mềm như hiện tại không đủ. |
| 29/11/2026 | v0.9 | Khởi chạy P2.2: e21-gauss (nhatloidinh), p2a-gap và p2a-prop (loidinhnhat), p2b-cls-c01 và p2b-cls-c001 (nhatloiidinhhn3) | Đang chạy | Kiểm tra local: E2.1 chạy hết trên dữ liệu giả; nhánh hiệp phương sai CLS đếm đúng token, chặn C2.1 vẫn đúng. |
| 29/11/2026 | v0.9 | E2.1, P2a-gap (xong) | E2.1: exact 82.81, mean 62.31, shared 79.56, lowrank64 81.19, full 81.40 (500 mẫu) / 82.09 (2000 mẫu). P2a-gap: 10 task 90.31 / 85.01; 20 task 89.36 / 82.57; 50 task 88.51 / 81.23 (chỉ 6/45 bước). | Cổng P2c đạt (mất 0.7–1.6 điểm, nhỏ so với 25–40 điểm do drift). Quy tắc gap cứu được 50 task (+15.6 Last) và không ảnh hưởng 10/20 task. |
| 29/11/2026 | v0.9 | P2a-prop, P2b-cls (xong) | P2a-prop: 20 task 89.27 / 82.70; 50 task 88.44 / 81.03 (ngang P2a-gap). P2b-cls: c=0.1 cho 10 task 84.24 / 72.45, 50 task 68.91 / 56.66; c=0.01 cho 10 task 88.84 / 78.73, 50 task 77.70 / 66.49. Drift lớp cũ 0.146–0.258 (trước đó 0.22–0.30); thống kê làm mới 83.2–87.0. | Giả thuyết (a) đúng một phần: token CLS cần bảo vệ riêng, nhưng drift tích lũy vẫn lớn, nên cần P2c. P2.2 hoàn tất. |
| 29/11/2026 | v0.10 | Khởi chạy P2c: p2c-c001-s10 (nhatloidinh), p2c-c001-s50 và p2c-c01-s50 (loidinhnhat), p2c-c01-s10 (nhatloiidinhhn3) | Đang chạy | Kiểm tra local: lin khôi phục drift affine (sai số 5e-8); kern ngoại suy kém sang cụm xa (54% sai số); add_weighted với w=1 trùng với add; bank Gaussian giữ đúng moment. |
| 29/11/2026 | v0.10 | P2c, 10 task (c = 0.01 và 0.1) | c=0.01: none 89.04 / 82.27, **lin 89.87 / 83.73**, kern 89.79 / 83.63 (trần Gaussian 84.78, trần thống kê thật 85.85). c=0.1: none 84.25 / 74.84, lin 84.92 / 70.51, kern 85.04 / 71.33. | Bù drift có lợi khi drift nhỏ (c=0.01: +1.5 Last, lấp 58% khoảng cách tới trần) nhưng có hại khi drift lớn (c=0.1, sai số cộng dồn). Chưa vượt P2a-gap (85.01) ở 10 task; chờ kết quả 50 task. |
| 29/11/2026 | v0.10 | P2c, 50 task, c = 0.01 | none 79.80 / 75.89, lin 77.57 / 70.40, kern 77.01 / 68.54. Trần thống kê thật **85.26**, trần Gaussian 83.76. | Bù drift làm hại vì mô hình drift ước lượng từ 2 lớp (N < D) quá khớp và làm méo Σ; sai số cộng dồn qua 49 lần bù. Nhưng backbone thích nghi liên tục đạt mục tiêu (+2.45 so với frozen) nếu theo dõi được thống kê. Đề xuất tiếp: chỉ dịch tâm, chọn λ bằng leave-one-class-out, chưng cất CLS. |
| 29/11/2026 | v0.11 | Khởi chạy P2d: p2d-c001-s50 (nhatloidinh), p2d-c001-s10 và p2d-c01-s10 (nhatloiidinhhn3) | Đang chạy | Kiểm tra local drift_suite: mọi biến thể giảm sai số tâm lớp; dịch tâm giữ nguyên phương sai. |
| 29/11/2026 | v0.11 | P2c c = 0.1 / 50 task; P2d c = 0.01 / 10 task | P2c c=0.1/50: none 72.90 / 65.61, lin 57.06 / 35.19, kern 55.40 / 37.34 (trần thật 85.72, Gaussian 84.71). P2d c=0.01/10: none 82.66, lin_m 84.02, loco 84.02, **loco_m 84.15**, rr_m 83.96 Last (trần Gaussian 85.09). | c=0.1 quá lớn cho bù drift. Ở 10 task các biến thể P2d tương đương nhau (+1.3–1.5 so với none); LOCO chọn λ lớn hơn GCV 3–30×; hạng luôn chọn 64 → drift không hạng thấp. Chờ 50 task. |
| 30/11/2026 | v0.12 | Rà soát tính mới (3 agent, khoảng 30 bài) | Xem RELATED_WORK.md | Đề xuất định vị: chọn mô hình drift như bài toán ngoại suy (LOCO), so với SLDC / DMC-OT / SDC cài lại trong cùng pipeline. Chờ duyệt. |
| 30/11/2026 | v0.13 | Khởi chạy P2e: p2e-c001-s10 (hn3), p2e-c001-s50 (loidinhnhat) | Đang chạy | Kiểm tra local: loco_m có sai số tâm lớp thấp nhất; sldc kém nhất (không có bias). |
| 30/11/2026 | v0.13 | P2d 50 task (c = 0.01) và 10 task (c = 0.1) | 50 task: none 75.34, lin_m 71.28, loco 76.45, loco_m 76.72, **rr_m 77.33**. c = 0.1 / 10 task: none 76.11, lin_m 70.66, **loco_m 76.95**. | LOCO là thành phần quyết định (không bao giờ tệ hơn none; GCV làm hại, có task R² ngoại suy = −2.24); dịch tâm và hạng thấp chỉ đóng góp nhỏ. Vẫn còn xa frozen (82.81) ở 50 task. |
| 30/11/2026 | v0.13 | P2e 10 task (c = 0.01) | none 80.41, **loco_m 83.78**, sdc 83.08, sldc 81.80, ot 79.87 (cùng backbone) | LOCO thắng cả 3 baseline đã công bố. Nhiễu giữa các lần chạy của mức none khoảng 2.3 điểm (80.4–82.7), nên chỉ so sánh trong cùng một lần chạy. |
| 30/11/2026 | v0.13 | P2e 50 task (c = 0.01); lặp P2d 50 task | P2e: none 76.11, **loco_m 77.58**, sdc 71.11, sldc 58.55, ot 53.96. Lặp P2d: Δ của LOCO so với none là +1.1 đến +2.0 ở cả 2 lần; GCV −3 đến −4. | Ở 50 task, mọi baseline siêu tham số cố định đều hại nặng; chỉ LOCO có lợi. Luận điểm định vị được ủng hộ. Hạn chế: vẫn kém frozen khoảng 5 điểm. |
| 30/11/2026 | v0.14 | Khởi chạy P3: p3-seqft-s10 (hn3), p3-seqft-s50 (nhatloidinh), p3-s05-s50 (loidinhnhat) | Đang chạy | – |
| 30/11/2026 | v0.14 | P3 SeqFT 10 task xong | Last: none 31.99, **loco_m 45.41**, sdc 41.95, sldc 30.85, ot 33.97; trần 84.52 | Drift/task 0.42 (gấp 3.3 lần c = 0.01). LOCO thắng rõ nhất khi drift lớn, nhưng SeqFT vẫn kém xa chiếu mềm. |
| 30/11/2026 | v0.15 | P3 50 task: s = 0.5 và SeqFT | s = 0.5: none 80.04, **loco_m 81.52**, trần 84.45 / 83.22. SeqFT 50: lỗi eigh ở task 42, mọi bank < 10% | Co cập nhật có lợi rõ (+3.9). SeqFT 2 lớp/task nằm ngoài phạm vi bù drift. |
| 30/11/2026 | v0.16 | Khởi chạy P4a: p4a-gate-s50 (loidinhnhat), τ = 0.04 | Đang chạy | Kiểm tra local: `loco_m_r2` khớp `r2_loco_m` của drift_suite. |
| 30/11/2026 | v0.16 | P4a lần 1 lỗi ở task 16 | Đến task 15: none 90.40, loco_m 90.73; chuỗi s = 1, 1, .75, .5, .5, .5, .25 ×5, .5, .25, .25, 0 | Bug: s = 0 → drift = 0 → chia cho 0 trong drift_suite. Quan sát: risk(s) tuyến tính theo s (R² không đổi), nên đổi sang s liên tục = min(1, allow/risk(1)), chỉ trích đặc trưng một lần, có ghi risk thực tế tại s đã chọn. Bỏ bù drift khi s = 0. Đẩy lại (version 2). |
| 30/11/2026 | v0.16 | Chuyển P4a sang server GPU: p4a-gate-s50 và p4a-gate-s10 (τ = 0.04, c = 0.01) | Đang chạy | Quota Kaggle gần cạn (`kaggle quota`: 3.24 / 2.22 / 0.22 giờ), 3 kernel Kaggle đã xoá. Script nhận env SPAN_OUT, SPAN_DATA, SPAN_NOPIP để chạy ngoài Kaggle. |
| 30/11/2026 | v0.16 | **Phát hiện và sửa lỗi GCV**: với mẫu giả có trọng số, df > N khi λ → 0 nên GCV chọn λ nhỏ nhất, head ở task 2–5 (50 task) chỉ ngang đoán mò. Sửa: chỉ xét λ có df < N | Kiểm tra: task 2–5 đạt 100 / 99 / 98.5 / 98.4 (trước đây 37 / 18 / 13 / 11) | Avg ở 50 task của P2c–P3 thấp hơn thực tế khoảng 6–7 điểm; Last không đổi. Chạy lại fix-s1-s50 và fix-s05-s50. |
| 30/11/2026 | v0.16 | Kết quả P4a (server, τ = 0.04) | 10 task: none 83.53, **loco_m 84.49** (trần Gaussian 84.62). 50 task: none 78.36, loco_m 80.78 (trần 83.24 / 81.98), s trung bình 0.32 | 10 task không hại. 50 task thất bại: cổng co quá mạnh nên trần giảm. Last theo s có dạng chữ U ngược, đỉnh khoảng 81.5 < frozen. Hướng tiếp theo: P4b, đặc trưng ghép frozen + thích nghi. |
| 01/12/2026 | v0.18 | H1 offline (e21b-h1) và fix-s05-s50 | H1: τ_G ≈ 1.2–1.4 với mọi biến thể (mm, rb, n = 4000), tức **bác bỏ**. fix-s05: 88.69 / 81.85 | τ_G là độ chệch của mô hình hiệp phương sai hạng 64, không phải nhiễu MC. Chạy e21c-rank (hạng 64 → đầy đủ). Last của s = 0.5 khớp bản Kaggle, nên lỗi GCV chỉ ảnh hưởng Avg. |
| 01/12/2026 | v0.19 | e21c-rank; h15-s05-s50 | τ_G: hạng 64 → 512 giảm từ 1.43 xuống 0.89; hạng đầy đủ lỗi NaN (đã sửa). h15 **lỗi OOM ở task 5**, do chạy cùng lúc 3 job (lỗi vận hành) | Đã xếp lại h15 vào cuối hàng đợi. Quy tắc: tối đa 2 job cùng lúc trên GPU 32GB. |

---

## 7. Câu hỏi mở và rủi ro

1. ~~Mức sàn P0 trên OpenAI weights có cao như số LAION không?~~ **Đã trả lời ở P0:** frozen + RanPAC 10k đạt 82.92 Last, ngang mức LAION (83.18).
2. ~~**Rủi ro lớn nhất:** CIFAR-100 có thể quá bão hòa với CLIP.~~ **Đã trả lời ở E2.0 (v0.6):** thích nghi joint cộng thêm 7.5 Last, nên CIFAR còn nhiều dư địa. Rủi ro mới: giữ được bao nhiêu phần trong 7 điểm này khi học tuần tự.
3. Chặn ở C3.1 có thể lỏng vì hằng số N/(e_min + λ) lớn. Cần đo drift thực tế để biết chặn này có dùng được để chọn ε không, hay chỉ có giá trị định tính.
4. C3.2 (lan truyền qua nhiều tầng) chưa được chứng minh.
5. GCV tối ưu sai số bình phương, không phải độ chính xác. E1.1 so với oracle để định lượng phần chênh này.
   - Kết quả sơ bộ của P1: GCV chọn λ ≈ 2–3·10⁵, trong khi λ oracle ≈ 10⁴.
   - GCV thấp hơn oracle 0.3–0.9 Last, tức là GCV làm trơn quá mức. Phân tích ở Phụ lục A.3, mục "Vì sao GCV có thể làm trơn quá mức".
6. MG-CLIP chỉ báo cáo Last (Table 13) cho split 20 task, không có số cho 50 task.

---

## Phụ lục A. Giải thích và chứng minh chi tiết

Quy ước:
- ‖·‖_F là chuẩn Frobenius, ‖·‖₂ là chuẩn phổ, tr là vết.
- Ma trận đặc trưng Φ ∈ ℝ^{N×M} có hàng thứ i là φ_iᵀ; ma trận nhãn Y ∈ ℝ^{N×K} có hàng thứ i là y_iᵀ.
- Khi đó G = ΦᵀΦ và C = ΦᵀY.

### A.1 Ridge regression và λ là gì

**Bài toán.** Tìm W sao cho ΦW ≈ Y. Ta muốn điểm của lớp đúng gần 1, các lớp khác gần 0, đồng thời W không quá lớn:

```
L(W) = ‖Y − ΦW‖²_F  +  λ‖W‖²_F
       └─ sai số khớp ─┘  └─ phạt độ lớn ─┘
```

**Nghiệm.**
- L lồi chặt khi λ > 0. Đặt đạo hàm bằng 0:
  ∇L = −2Φᵀ(Y − ΦW) + 2λW = 0  ⇔  (ΦᵀΦ + λI)W = ΦᵀY.
- Vì G + λI xác định dương (mọi trị riêng ≥ λ > 0) nên khả nghịch, và nghiệm duy nhất là:

```
W(λ) = (G + λI)⁻¹ C
```

**Hệ quả quan trọng cho continual learning.** Nghiệm chỉ phụ thuộc vào G và C, mà G, C là *tổng* trên các mẫu. Vì vậy:
- Học xong task t chỉ cần cộng phần đóng góp của task t vào G và C.
- Không cần lưu ảnh cũ.
- Kết quả giống hệt như khi huấn luyện một lần trên toàn bộ dữ liệu.

**λ làm gì, nhìn theo phổ.** Viết G = V diag(e) Vᵀ và Ĉ = VᵀC. Khi đó:

```
W(λ) = Σ_i  v_i · ĉ_iᵀ / (e_i + λ)        ;    nghiệm không phạt (λ=0) là  Σ_i v_i ĉ_iᵀ / e_i
```

So với nghiệm không phạt, thành phần theo hướng v_i bị nhân thêm **hệ số co** s_i = e_i/(e_i + λ) ∈ (0, 1):
- Hướng có e_i ≫ λ (dữ liệu trải mạnh, đáng tin): s_i ≈ 1, gần như giữ nguyên.
- Hướng có e_i ≪ λ (dữ liệu trải yếu, chủ yếu là nhiễu): s_i ≈ 0, bị triệt tiêu.

Như vậy λ là **ngưỡng mềm**: hướng nào có độ mạnh dưới khoảng λ thì bị bỏ qua.

**"Bậc tự do hiệu dụng"** là df(λ) = Σ_i e_i/(e_i + λ), tức tổng các hệ số co.
- λ = 0 cho df bằng hạng của G.
- λ → ∞ cho df → 0.
- df cho biết head đang dùng "bao nhiêu chiều".

**Vì sao λ ≈ 10⁵ không có nghĩa là "rất lớn".**
- G là tổng của N mẫu, nên mọi e_i tỉ lệ với N (và với bình phương độ lớn của φ).
- Ý nghĩa của λ nằm ở tỉ lệ λ/e_i; tương đương, λ/N là mức phạt trên mỗi mẫu.
- Với N = 50000, λ = 3·10⁵ tương ứng λ/N = 6 trên mỗi mẫu.
- Nếu đổi đơn vị của φ (nhân với hằng số a), thì λ tối ưu đổi theo a². Vì vậy không thể so λ giữa các cấu hình đặc trưng khác nhau.

**Diễn giải Bayes.**
- Giả sử mỗi cột y_k = Φw_k + nhiễu N(0, σ²I) và prior w_k ~ N(0, τ²I).
- Kỳ vọng hậu nghiệm của w_k là (ΦᵀΦ + (σ²/τ²)I)⁻¹Φᵀy_k.
- Vậy **λ = σ²/τ²**, tức tỉ lệ giữa "độ nhiễu của nhãn" và "độ tin vào việc W nhỏ".

### A.2 Chứng minh Mệnh đề C1.1 (RSS và df tính từ G, C, N)

Gọi A = G + λI và ma trận hat H = ΦA⁻¹Φᵀ, nên giá trị dự đoán trên tập train là Ŷ = HY.

**Bước 1: khai triển RSS.**
```
RSS = ‖Y − ΦW‖²_F = tr(YᵀY) − 2 tr(WᵀΦᵀY) + tr(WᵀΦᵀΦW) = tr(YᵀY) − 2 tr(WᵀC) + tr(WᵀGW)
```
- tr(YᵀY) = Σ_i ‖y_i‖² = N, vì mỗi y_i là one-hot.
- Ba số hạng chỉ cần N, C, G và W, mà W = A⁻¹C cũng chỉ cần G, C. **Không cần Φ hay Y, tức không cần dữ liệu cũ.**

**Bước 2: tính theo phổ.** Với W = V diag(1/(e+λ)) Ĉ:
- tr(WᵀC) = tr(Ĉᵀ diag(1/(e+λ)) Ĉ) = Σ_i ‖ĉ_i‖²/(e_i+λ).
- tr(WᵀGW) = Σ_i e_i‖ĉ_i‖²/(e_i+λ)².
- Suy ra RSS = N − Σ_i ‖ĉ_i‖² [2/(e_i+λ) − e_i/(e_i+λ)²] = N − Σ_i ‖ĉ_i‖² (e_i+2λ)/(e_i+λ)².

**Bước 3: df.** Dùng tính chất vòng của vết:
```
df = tr(H) = tr(ΦA⁻¹Φᵀ) = tr(A⁻¹ΦᵀΦ) = tr((G+λI)⁻¹G) = Σ_i e_i/(e_i+λ)
```

**Bước 4: dạng ổn định số học, dùng trong code.**
- Đẳng thức: 1/e − (e+2λ)/(e+λ)² = [(e+λ)² − e(e+2λ)] / [e(e+λ)²] = λ²/[e(e+λ)²].
- Tách N = ‖Y‖² = ‖P_ΦY‖² + ‖(I−P_Φ)Y‖², với P_Φ là phép chiếu lên không gian cột của Φ và ‖P_ΦY‖² = Σ_{e_i>0} ‖ĉ_i‖²/e_i. Khi đó:
```
RSS(λ) = ‖(I−P_Φ)Y‖² + Σ_{e_i>0} ‖ĉ_i‖² λ² / (e_i(e_i+λ)²)
```
- Mọi số hạng ≥ 0, nên không có phép trừ hai số gần bằng nhau. Khi M > N, phần ‖(I−P_Φ)Y‖² ≈ 0 và RSS → 0 trơn tru khi λ → 0. ∎
- Kiểm tra số: khớp với cách tính trực tiếp qua H, sai số < 10⁻⁶, cả với N > D lẫn D > N.

**Mở rộng với prior mean W₀ (dùng cho C1.2).**
- Thay Y bằng Ỹ = Y − ΦW₀, ta có ΦᵀỸ = C − GW₀ và ‖Ỹ‖² = N − 2tr(W₀ᵀC) + tr(W₀ᵀGW₀).
- Cả hai vẫn chỉ cần G, C, N, nên Bước 1–4 áp dụng nguyên vẹn.

### A.3 GCV từ đâu ra, và vì sao chọn GCV thay vì leave-one-out

**Leave-one-out (LOO).** Với mỗi mẫu i, huấn luyện trên N−1 mẫu còn lại rồi đo sai số tại mẫu i.

**Bổ đề LOO cho ridge.**
- Gọi ŷ_{−i} là dự đoán tại mẫu i của mô hình *không* thấy mẫu i, và h_i = H_ii = φ_iᵀA⁻¹φ_i.
- Khi đó:
```
y_i − ŷ_{−i} = (y_i − ŷ_i) / (1 − h_i)
```

**Chứng minh.**
1. Bỏ mẫu i: A_{−i} = A − φ_iφ_iᵀ và C_{−i} = C − φ_iy_iᵀ.
2. Đặt a = A⁻¹φ_i, nên h_i = φ_iᵀa. Công thức Sherman–Morrison cho (A − φφᵀ)⁻¹ = A⁻¹ + aaᵀ/(1 − h_i).
3. Do đó:
```
ŷ_{−i}ᵀ = φ_iᵀ A_{−i}⁻¹ C_{−i} = φ_iᵀ[A⁻¹ + aaᵀ/(1−h_i)](C − φ_iy_iᵀ)
        = ŷ_iᵀ(1 + h_i/(1−h_i)) − y_iᵀ(h_i + h_i²/(1−h_i))
        = (ŷ_iᵀ − h_i y_iᵀ)/(1 − h_i)
```
4. Suy ra y_i − ŷ_{−i} = [y_i(1−h_i) − ŷ_i + h_i y_i]/(1−h_i) = (y_i − ŷ_i)/(1−h_i). ∎

Hệ quả:
```
LOO(λ) = (1/N) Σ_i ‖y_i − ŷ_i‖² / (1 − h_i)²
```

**Vì sao LOO không dùng được mà GCV thì dùng được.**
- LOO cần từng h_i = φ_iᵀA⁻¹φ_i, tức cần φ_i của **từng mẫu cũ**. Trong continual learning exemplar-free, ta không có.
- GCV (Golub, Heath, Wahba 1979) thay mỗi h_i bằng trung bình của chúng, tr(H)/N = df/N:
```
GCV(λ) = (1/N) Σ_i ‖y_i − ŷ_i‖² / (1 − df/N)² = N · RSS(λ) / (N − df(λ))²
```
- Theo A.2, RSS và df tính được chỉ từ G, C, N. Đây chính là lý do chọn GCV.
- GCV còn bất biến khi quay hệ trục (đó là ý nghĩa của chữ "generalized"), và có tính chất tối ưu tiệm cận cho sai số dự đoán bình phương (Li 1986).

**Vì sao GCV có thể làm trơn quá mức cho bài toán phân loại** (giải thích kết quả sơ bộ của P1):
1. GCV tối thiểu sai số **bình phương** với nhãn one-hot. Sai số này phạt cả những dự đoán *đúng nhưng quá tự tin* (điểm lớn hơn 1) lẫn độ lệch của các lớp sai.
2. Độ chính xác chỉ phụ thuộc vào **thứ tự** các điểm (argmax). Giảm λ có thể làm tăng sai số bình phương, nhưng lại làm biên phân lớp sắc hơn và thứ tự điểm đúng hơn.
3. Vì vậy λ tối ưu theo bình phương (≈ 3·10⁵) lớn hơn λ tối ưu theo độ chính xác (≈ 10⁴).

**Hướng sửa, giữ nguyên tính exemplar-free** (đề xuất cho P1b, chưa làm):
- (a) Hiệu chỉnh hệ số co bằng một hằng số c ∈ (0, 1], tức λ = c·λ_GCV, với c chọn một lần trên task 1 bằng held-out.
- (b) Thay GCV bằng một xấp xỉ LOO-accuracy, dùng LOO của **task hiện tại** (có dữ liệu thật) với A tính từ thống kê đầy đủ:
  - ŷ_{−i} = (ŷ_i − h_i y_i)/(1−h_i) chỉ cần φ_i của task hiện tại, mà các mẫu này đang có.
  - Đây là LOO *chính xác* cho các mẫu của task hiện tại, đúng theo bổ đề trên.
  - Nó vẫn lệch về các lớp mới, nhưng tốt hơn held-out 20% vì dùng 100% dữ liệu và không làm thay đổi A.

### A.4 Chứng minh Mệnh đề C1.2 (head bất biến theo thứ tự)

**Mệnh đề.** Cố định R và lưới λ. Với mọi thứ tự lớp và mọi cách chia task, sau task cuối T ta có cùng một W_T. Do đó **Last giống hệt nhau**.

**Chứng minh.**
1. G_T = Σ_{i=1}^{N} φ_iφ_iᵀ là tổng trên *toàn bộ* tập train. Phép cộng giao hoán, nên G_T không phụ thuộc thứ tự cộng.
2. Tương tự, N_T = N và các cột của C_T (đánh chỉ số theo *định danh lớp*, không theo thứ tự xuất hiện) không đổi.
3. λ*_T = argmin_λ GCV(λ; G_T, C_T, N_T) là một hàm xác định của (G_T, C_T, N_T). Nếu có nhiều λ hòa nhau thì chọn λ đầu tiên trong lưới, nên vẫn xác định.
4. Vậy W_T = (G_T + λ*_T I)⁻¹C_T giống hệt nhau, và mọi dự đoán trên tập test đều giống nhau. ∎

**Ghi chú.**
- Phép cộng số thực dấu phẩy động không có tính kết hợp tuyệt đối, nên "giống hệt" ở đây là giống đến sai số làm tròn của fp64. Thực tế argmax không đổi.
- Avg phụ thuộc vào các W_t trung gian, mà W_t phụ thuộc vào tập lớp đã thấy đến task t. Vì vậy Avg vẫn khác nhau giữa các thứ tự lớp, đúng như quan sát ở P0.

### A.5 Chứng minh cho C1.2 (prior từ text): nghiệm, ý nghĩa Bayes, phép đổi biến

**Nghiệm.**
- Bài toán: min_W ‖Y − ΨW‖² + tr((W − W₀)ᵀΛ(W − W₀)), với Λ = diag(λ₁I_M, λ₂I_512) xác định dương.
- Đặt đạo hàm bằng 0: −Ψᵀ(Y − ΨW) + Λ(W − W₀) = 0 ⇔ (G_ψ + Λ)W = C_ψ + ΛW₀. Vậy:
```
W* = (G_ψ + Λ)⁻¹ (C_ψ + ΛW₀)
```

**Ý nghĩa Bayes.**
- Giả sử nhiễu N(0, σ²) và prior w_k ~ N(W₀_{:,k}, σ²Λ⁻¹).
- Log-posterior bằng −(1/2σ²)[‖y_k − Ψw_k‖² + (w_k − W₀_k)ᵀΛ(w_k − W₀_k)] + hằng số. Cực đại của nó chính là W*.
- Như vậy text embedding đóng vai trò "ước đoán ban đầu" cho trọng số của khối z, và λ₂ là độ tin vào ước đoán đó.

**Phép đổi biến dùng trong code** (để dùng lại GCV một-λ).
- Đặt D = diag(I_M, r^{−1/2}I_512) với r = λ₂/λ₁, và ψ′ = Dψ, W′ = D⁻¹W, W₀′ = D⁻¹W₀.
- Khi đó:
  - ψ′ᵀW′ = ψᵀW;
  - (W−W₀)ᵀΛ(W−W₀) = λ₁(W′−W₀′)ᵀ(W′−W₀′), vì D Λ D = λ₁ I.
- Bài toán trở thành ridge thường với λ₁ trên đặc trưng ψ′. Sau khi giải, lấy W = D·W′.
- Đã kiểm tra số: khớp với nghiệm trực tiếp (G + Λ)⁻¹(C + ΛW₀), sai số < 10⁻⁸. ∎

### A.6 Random features xấp xỉ kernel (cơ sở của RanPAC và C1.5)

**Bổ đề (Cho–Saul 2009, arc-cosine kernel bậc 1).**
- Với w ~ N(0, I) và hai vector x, x′ có góc θ giữa chúng:
```
E_w[ReLU(wᵀx)·ReLU(wᵀx′)] = (1/2π)·‖x‖‖x′‖·(sin θ + (π − θ) cos θ) =: k(x, x′)
```
- Do đó (1/M)φ(x)ᵀφ(x′) = (1/M)Σ_{j=1}^{M} ReLU(w_jᵀx)ReLU(w_jᵀx′) là trung bình của M biến ngẫu nhiên độc lập, có kỳ vọng k(x, x′).

**Hệ quả.**
- Ridge trên φ chính là xấp xỉ **kernel ridge regression** với kernel k: kernel trick cho ra cùng nghiệm khi M → ∞, với λ được đổi thang theo M.
- Theo luật số lớn, phương sai của xấp xỉ tại mỗi cặp (x, x′) là O(1/M), nên sai số O(1/√M). Tích ReLU của biến Gaussian có moment bậc 4 hữu hạn, nên chặn Chebyshev áp dụng được.
- **Lưu ý trung thực:** chặn *đều* theo mọi x của Rahimi–Recht 2007 yêu cầu feature bị chặn (như cos). Với ReLU ta chỉ có chặn theo từng điểm.

**Liên hệ với thực nghiệm.** Last tăng theo M: 81.41 (5k) → 82.05 (10k) → 82.52 (15k) với λ theo GCV. Đây là đúng xu hướng hội tụ dự đoán: lợi ích giảm dần khi M tăng.

### A.7 Chứng minh Mệnh đề C2.1 (chiếu mềm và chặn drift)

**Thiết lập.**
- Lớp tuyến tính có trọng số W (out × in).
- Đầu vào của dữ liệu cũ xếp thành cột của X_old, nên S = X_old X_oldᵀ = Σ_old x xᵀ = U diag(λ_i) Uᵀ, với U là một cơ sở trực chuẩn *đầy đủ* (kể cả các hướng có λ_i = 0).
- Δ₀ là update optimizer đề xuất ở một bước. Ở đây λ_i là trị riêng của S, khác với λ của ridge.

**Bài toán.** J(Δ) = ½‖Δ − Δ₀‖²_F + (1/2ε)·tr(ΔSΔᵀ), trong đó:
- số hạng thứ nhất giữ Δ gần với update mà optimizer muốn;
- số hạng thứ hai bằng (1/2ε)‖ΔX_old‖²_F, tức phạt mức làm đổi đầu ra trên dữ liệu cũ.

**Nghiệm.**
- J lồi chặt. Đạo hàm: ∇J = (Δ − Δ₀) + (1/ε)ΔS = 0 ⇔ Δ(I + S/ε) = Δ₀.
- Do đó:
```
Δ* = Δ₀ (I + S/ε)⁻¹ = Δ₀ U diag(ε/(ε + λ_i)) Uᵀ
```
- Hướng mà dữ liệu cũ dùng nhiều (λ_i lớn) bị co mạnh; hướng dữ liệu cũ không dùng (λ_i = 0) được giữ nguyên.

**Chặn drift.**
```
‖Δ*X_old‖²_F = tr(Δ* S Δ*ᵀ) = Σ_i λ_i ‖Δ* u_i‖² = Σ_i λ_i · (ε/(ε+λ_i))² · ‖Δ₀ u_i‖²
```
- Dòng cuối dùng Δ*u_i = Δ₀u_i · ε/(ε+λ_i), vì U trực chuẩn.
- **Bất đẳng thức vô hướng (AM–GM):** (ε + λ)² ≥ 4ελ, nên λε²/(ε+λ)² ≤ λε²/(4ελ) = ε/4. Dấu bằng khi λ = ε.
- Vì U là cơ sở đầy đủ, Σ_i ‖Δ₀u_i‖² = ‖Δ₀‖²_F (Parseval).
- Kết luận:
```
‖Δ* X_old‖²_F ≤ (ε/4) · ‖Δ₀‖²_F        ∎
```

**Mở rộng cho nhiều bước trong một task** (S cố định trong task).
- Update tích lũy Δ_tot = Σ_k Δ*_k.
- Theo bất đẳng thức tam giác: ‖Δ_tot X_old‖_F ≤ Σ_k ‖Δ*_k X_old‖_F ≤ √(ε/4) · Σ_k ‖Δ₀,k‖_F.
- Vậy drift tích lũy bị chặn bởi √ε nhân với tổng độ dài quãng đường optimizer đi.

**Vì sao đúng với Adam.** Phép chiếu áp dụng lên Δ₀, tức *đầu ra cuối cùng* của optimizer, sau khi Adam đã chia cho √v̂. Không còn bước nào sau phép chiếu làm lệch Δ*. Đây chính là chỗ DMNSP gốc sai: nó chiếu *gradient*, rồi Adam biến đổi tiếp.

### A.8 Chứng minh Bổ đề C3.1 (head nhạy theo drift)

**Thiết lập.**
- φ_i là đặc trưng đã lưu; φ′_i = φ_i + δ_i là đặc trưng thật sau khi backbone đổi.
- Giả thiết: ‖φ_i‖ ≤ B và ‖δ_i‖ ≤ δ.
- G, C là thống kê cũ; G′, C′ là thống kê thật.
- W = (G+λI)⁻¹C và W′ = (G′+λI)⁻¹C′.

**Bước 1: sai khác của thống kê.**
```
ΔG = G′ − G = Σ_i [(φ_i+δ_i)(φ_i+δ_i)ᵀ − φ_iφ_iᵀ] = Σ_i (φ_iδ_iᵀ + δ_iφ_iᵀ + δ_iδ_iᵀ)
‖ΔG‖₂ ≤ Σ_i (2‖φ_i‖‖δ_i‖ + ‖δ_i‖²) ≤ N(2Bδ + δ²)
ΔC = Σ_i δ_i y_iᵀ,   ‖ΔC‖_F ≤ Σ_i ‖δ_i‖‖y_i‖ = Nδ      (‖y_i‖ = 1)
```

**Bước 2: sai khác của nghiệm.**
- Ta có W′ − W = (G′+λI)⁻¹[C′ − (G′+λI)W].
- Vì (G+λI)W = C, nên C′ − (G′+λI)W = ΔC − ΔG·W. Do đó:
```
W′ − W = (G′+λI)⁻¹ (ΔC − ΔG W)
```

**Bước 3: lấy chuẩn.**
- G′ nửa xác định dương, nên ‖(G′+λI)⁻¹‖₂ = 1/(e′_min + λ) ≤ 1/λ.
- Kết luận:
```
‖W′ − W‖_F ≤ (1/λ) · [Nδ + N(2Bδ + δ²)‖W‖_F] = (N/λ) · [δ + (2Bδ + δ²)‖W‖_F]       ∎
```

**Ý nghĩa với số thật.**
- λ từ GCV ≈ 3·10⁵ và N = 5·10⁴, nên N/λ ≈ 0.17.
- Hằng số khuếch đại này **nhỏ hơn 1**. Vì vậy chặn có thể dùng được về mặt định lượng, chứ không chỉ định tính như lo ngại ở mục 7.3.
- Cần đo B, ‖W‖ và δ thực tế ở P2 để xác nhận.

**Nối với random features.**
- ReLU là hàm 1-Lipschitz, nên ‖φ(h′) − φ(h)‖ ≤ ‖Rᵀ(h′ − h)‖ ≤ ‖R‖₂‖h′ − h‖.
- Với R Gaussian kích thước 768×M, ‖R‖₂ ≈ √M + √768 với xác suất cao (định lý Bai–Yin / Gordon).

### A.9 Những gì CHƯA được chứng minh

| Mệnh đề | Trạng thái | Cần gì |
|---|---|---|
| C1.1, C1.2, A.3 (bổ đề LOO), A.5, C2.1, C3.1 | ✅ Chứng minh đầy đủ; C1.1, C1.2 và A.5 còn được kiểm tra số | – |
| A.6 (random features) | ✅ Theo từng điểm; ❌ chưa có chặn đều cho ReLU | Chặn đều trên tập compact, dùng tính Lipschitz của k |
| C3.2 (lan truyền qua 12 tầng transformer) | ❌ Chưa | Chặn số hạng bậc 2 ‖Δ_l‖·‖a′_{l−1} − a_{l−1}‖; hằng số Lipschitz của attention không bị chặn toàn cục, nên cần giả thiết về miền đầu vào. Trước mắt sẽ **đo** δ_h thực tế (E2.2). |
| Liên hệ ε ↔ Δ_neg (C4) | ❌ Chỉ là thực nghiệm | – |
