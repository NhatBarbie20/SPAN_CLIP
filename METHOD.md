# SPAN-CLIP: pipeline và phương pháp (trạng thái 04/12/2026, 14:30)

*Tài liệu tổng hợp phương pháp hiện tại. Số liệu chi tiết ở [REPORT.md](REPORT.md), kế hoạch ở [PLAN.md](PLAN.md), bản viết cho paper ở `our_paper/shared/method.tex`. Code: `spanclip/heads.py` + `spanclip/jobs/p2_adapt.py` (mode `P2c`).*

## 0. Tóm tắt một đoạn

Học tăng dần theo lớp, **không lưu ảnh cũ** (exemplar-free), trên CLIP ViT-B/16 (trọng số OpenAI). Mỗi task:
1. thích nghi bộ mã hoá ảnh bằng LoRA, với **phép chiếu mềm** từng bước để hạn chế thay đổi trên các hướng mà dữ liệu cũ dùng nhiều;
2. dời các phân phối Gauss lưu cho lớp cũ theo **drift** của backbone, bằng một mô hình affine chọn siêu tham số bằng **leave-one-class-out (LOCO)**;
3. giải **head ridge dạng đóng** trên đặc trưng thật của task hiện tại và giả-đặc trưng của lớp cũ, λ chọn bằng **GCV có trọng số** (cỡ mẫu hiệu dụng);
4. ghép head với **bộ phân loại zero-shot** của CLIP theo kiểu product-of-experts, trọng số chọn bằng leave-one-out.

Mọi siêu tham số "học từ dữ liệu" (λ, η, a, β) chỉ dùng **ảnh train của task hiện tại**. Không dùng ảnh test, không dùng ảnh cũ. Độ mạnh phép chiếu c (ε = c · tr(S̄)/dim) và hệ số co s vẫn **chỉnh tay**, và đây là hai nút có ảnh hưởng lớn nhất.

**Hướng đang thử, R2 (§9):** chọn ε theo từng task bằng ngân sách **drift không đoán được** u = d · (1 − R²_LOCO). Chốt 04/12 14:20: R2 **không đạt tiêu chí giữ đặt trước** (4/6 khớp; CIFAR 20 / 50 task kém mốc 0.42 / 0.84 Last), nên không thay cấu hình chính.

## 0b. Trạng thái nhanh: ba câu hỏi

### (1) Phương pháp hiện tại là gì?
**"Cấu hình thống nhất"**, chốt ngày 03/12. Một bộ siêu tham số dùng cho mọi bộ dữ liệu; hàng báo cáo là `loco_m+txt_ad`.

| Thành phần | Giá trị |
|---|---|
| Thích nghi | LoRA r8 trên MLP, phép chiếu mềm **c = 0.01** (cố định), co **s = 0.5** ở mọi task kể cả task 1 |
| Bộ nhớ | Gauss hạng 64, khớp moment, Rao–Blackwell cho C |
| Bù drift | LOCO (`loco_m`, chỉ dời trung bình) |
| Head | ridge trên RP 10⁴ chiều từ tầng 8–12, **GCV có trọng số với n_eff** |
| Cân lớp | **κ = 500** |
| Ghép text | PoE với text zero-shot, (β, a) chọn bằng LOO, embedding đã thích nghi (`txt_ad`) |
| Luật dừng sớm task 1 | **không có** (đã bỏ) |

### (2) Các kết quả đã có thuộc phiên bản nào?
Đây là chỗ dễ nhầm nhất; bản review IJCAI đã bắt được hai lỗi gán nhãn ở đây. Các phiên bản theo thời gian:

| Phiên bản | Khác với cấu hình hiện tại | Kết quả đáng chú ý (Avg / Last) | Hiện dùng ở đâu |
|---|---|---|---|
| **h125** (01–02/12) | Có luật dừng sớm task 1; **không** text, **không** κ, GCV cũ (Σw) | CIFAR 3 thứ tự: 10 task 90.45 / 85.75; 20 task 89.90 / 84.65; 50 task 88.98 / 83.40 | Đã **bỏ khỏi bảng chính** của paper. Chỉ còn một câu trong bản ICML và Tab. gap |
| **h125 không luật, chỉ head** (`loco_m`, 03/12) | Như h125 nhưng bỏ luật dừng; vẫn chưa text / κ / n_eff | TinyImageNet 3 thứ tự: Inc20 84.21 / 81.24; Inc10 84.22 / 81.16; Inc5 84.41 / 81.02 (1 thứ tự) | Hàng "**\method{}, head only**" trong bảng TinyImageNet |
| **Cấu hình thống nhất** (03/12) | Là phương pháp hiện tại | CIFAR 10 task 90.37 / 85.55 (1 thứ tự); 20 task 89.87 / 84.47 (3); 50 task 89.16 / 83.09 (1). ImageNet-R 10 task 87.87 / 83.57 (3); 20 task 87.92 / 83.08 (3). TinyImageNet Inc10 84.86 / 81.50 (1) | Hàng "\method{}" trong các bảng chính; abstract (85.6 / 83.6 / 81.5) |
| **c = 0.1** (R1, 04/12) | Như hiện tại nhưng c = 0.1; **chọn sau khi nhìn test ImageNet-R** | ImageNet-R 3 thứ tự: 10 task 88.57 / 84.74; 20 task 88.59 / 84.00 | Hàng có dấu * trong bảng ImageNet-R, **không xếp hạng** |
| **R2** (04/12) | ε chọn theo từng task bằng ngân sách u ≤ 0.01 | ImageNet-R 10 task 88.17 / 85.10 (1 thứ tự); kém mốc 0.25–0.42 Last trên CIFAR và TinyImageNet | Chưa vào paper (chỉ có `\todo`) |

Ghi chú:
- Bảng ablation ImageNet-R (Tab. abl) và bảng LOCO (Tab. loco) dùng các biến thể "chỉ head" hoặc "chưa κ". Caption trong paper đã ghi rõ từng nhóm hàng.
- Cấu hình hiện tại mới có **1 thứ tự lớp** ở CIFAR 10 / 50 task và TinyImageNet. Đây là việc phải chạy trước khi nộp.

### (3) Đang thí nghiệm hướng nào?
- **Không có job nào đang chạy** (GPU rảnh từ 04/12 06:18 UTC). R2 đã chốt: 4/6 khớp, không đạt (CIFAR 20 / 50 task kém −0.42 / −0.84). **Không chạy thêm thứ tự lớp cho R2.**
- **Hướng kế tiếp** (nhóm B của `our_paper/REVIEW_IJCAI2027.md`, chưa chạy, cần người dùng chọn thứ tự):
  1. **Bảng regret:** với λ, η, (β, a), so tiêu chí của ta với giá trị cố định, tiêu chí ngây thơ và oracle trên test. Đây là phép thử trực tiếp cho luận điểm "tiêu chí đóng thay được chỉnh tay".
  2. **Cấu hình hiện tại đủ 3 thứ tự lớp:** CIFAR 10 / 50 task, TinyImageNet Inc20 / 10 / 5.
  3. **Một bộ dữ liệu held-out**, chạy cấu hình đóng băng.
  4. **LOCO so với SDC / SLDC / DMC-OT** trong cùng pipeline.
  5. **Nếu vẫn muốn chọn ε tự động:** dùng ngân sách tổng cho cả chuỗi (U = Σu, mỗi task khoảng U_max/T) thay cho ngân sách u mỗi task. Phải coi là thí nghiệm mới, có dự đoán đặt trước mới.

## 1. Bài toán

- Task t = 1…T đến tuần tự. Task t có tập ảnh D_t của tập lớp C_t, rời với các task trước.
- Sau task t phải phân loại trên mọi lớp đã gặp C_{≤t}.
- Không giữ ảnh nào của task cũ. Chỉ giữ thống kê: trung bình và hiệp phương sai hạng thấp theo lớp, cùng ma trận moment đầu vào của từng layer LoRA.
- Text encoder đóng băng. Mỗi lớp có một embedding text t_c từ prompt "a good photo of a {class}."
- Đo: **Avg** là trung bình accuracy sau mỗi task; **Last** là accuracy sau task cuối. Luôn báo cả hai.

## 2. Pipeline xử lý task t

```
            ┌──────────────────────────── task t: ảnh D_t ────────────────────────────┐
            │                                                                          │
 θ_{t-1} ──►│ (1) u⁻ = đặc trưng D_t dưới θ_{t-1}                                      │
            │ (2) train LoRA trên D_t, chiếu mềm mỗi bước với c = 0.01 (cố định)       │
            │        co cập nhật: θ = θ_{t-1} + s(θ̂ − θ_{t-1}),  s = 0.5               │
            │     [R2, thử nghiệm: lặp (2) với ε ∈ {0.1, 0.03, 0.01}, giữ ε đầu tiên   │
            │      có u = d(1 − R²_LOCO) ≤ U_max; chưa đạt tiêu chí, không dùng]       │
            │ (3) u⁺, z = đặc trưng / embedding D_t dưới θ_t;  cập nhật S̄ (moment cũ)  │
            │ (4) khớp mô hình drift affine trên (u⁻, u⁺), η chọn bằng LOCO;           │
            │     dời trung bình μ_c của mọi lớp cũ                                    │
            │ (5) head ridge: G, C từ hàng thật D_t + giả-đặc trưng lớp cũ (cân lớp)   │
            │     λ* = argmin GCV_w (cỡ mẫu hiệu dụng n_eff)                           │
            │ (6) ghép PoE với zero-shot CLIP; (β, a) chọn bằng LOO likelihood         │
            │ (7) lưu (μ_c, V_c, Λ_c, σ²_c) cho lớp mới                                │
            └──────────────────────────────────────────────────────────────────────────┘
```

Task 1 giống như trên, chỉ khác: không có bước dời drift, không có phép chiếu (chưa có dữ liệu cũ), và vẫn co cập nhật với s = 0.5.

## 3. Đặc trưng

- c_ℓ(x) ∈ R^768 là token CLS sau block ℓ.
- Đặc trưng nhiều tầng: u(x) = [N(LN(c_ℓ(x)))]_{ℓ=8..12} ∈ R^3840. LN là layer norm không tham số, N là chuẩn hoá ℓ2.
- Ánh xạ ngẫu nhiên cố định (kiểu RanPAC): ψ(x) = ReLU(Rᵀ u(x)) ∈ R^M, với R_jk ~ N(0, 1) và M = 10⁴.
- z(x) là embedding ảnh cuối của CLIP (đã chuẩn hoá). Chỉ dùng cho loss khi train LoRA và cho chuyên gia zero-shot.

## 4. Head ridge dạng đóng và GCV có trọng số

Hàng (ψ_i, y_i, w_i), với y_i one-hot:

- W_λ = (G + λI)⁻¹ C, trong đó G = Σ w_i ψ_i ψ_iᵀ và C = Σ w_i ψ_i y_iᵀ.
- Chỉ cần lưu (G, C), nên head không phụ thuộc thứ tự hàng đến. Với một lần phân rã G = V diag(e) Vᵀ, ta có RSS(λ) và df(λ) = Σ e_k/(e_k + λ) cho mọi λ.

**GCV có trọng số.** Leverage h_i = w_i ψ_iᵀ(G + λI)⁻¹ψ_i. Trung bình có trọng số của h_i bằng df/n_eff, với n_eff = (Σw)² / Σw² (cỡ mẫu hiệu dụng Kish). Do đó:

> GCV_w(λ) = RSS(λ) / (1 − df(λ)/n_eff)², λ* = argmin trên tập chấp nhận được {λ : df < ρ · min(n_eff, Σw)}, với ρ = 0.9.

- Code dùng min(Σw, n_rows, n_eff). Vì n_eff ≤ n_rows luôn đúng (Cauchy–Schwarz), biểu thức này bằng min(n_eff, Σw).
- **Lý do chặt chẽ cho n_eff** (đã đưa vào paper): nhân mọi trọng số với k thì W_{kλ} = W_λ, df(kλ) = df(λ) và RSS(kλ) = k·RSS(λ), còn n_eff không đổi. Vậy GCV_w chọn cùng một head ở mọi thang trọng số. Nếu dùng Σw, mẫu số tiến về 1 khi trọng số lớn, GCV trở thành RSS và chọn λ nhỏ nhất của lưới. Lỗi này đã gặp trên ImageNet-R ở task 2–3.
- Lập luận "q_i ≈ q" chỉ là gợi ý, không phải chứng minh.
- Trên TinyImageNet vẫn có vài task đầu chọn λ nhỏ nhất dù đã dùng n_eff; chưa rõ nguyên nhân.

**Cân bằng lớp.** Ảnh thật của lớp c có w_i = κ / n_c. Mỗi lớp cũ (giả-đặc trưng) có tổng trọng số κ, với κ = 500. Quan trọng với ImageNet-R, nơi mỗi lớp có từ 38 đến 349 ảnh.

## 5. Bộ nhớ lớp dạng Gauss

- Với mỗi lớp lưu μ_c và hiệp phương sai hạng thấp Σ_c ≈ V_c Λ_c V_cᵀ + σ²_c (I − V_c V_cᵀ), với r = 64.
- Ở mỗi task sau, mỗi lớp cũ được sinh n_s = 1000 giả-đặc trưng, dùng đối xứng (antithetic) và làm trắng trong span(V_c), nên trung bình và hiệp phương sai mẫu khớp đúng.
- Với C (vế phải), dùng kỳ vọng giải tích thay cho mẫu, để bỏ nhiễu lấy mẫu: E[ReLU(a)] = m Φ(m/s) + s φ(m/s).

## 6. Thích nghi backbone: LoRA + phép chiếu mềm

- LoRA hạng 8 (α = 16) trên cả hai tầng tuyến tính của MLP ở mọi block của image encoder.
- AdamW, lr 10⁻³ (OneCycle), 3 epoch, batch 64.
- Loss là cross-entropy chỉ trên lớp của task hiện tại, logit 100 · zᵀ t_c.

**Phép chiếu mềm (sau mỗi bước optimizer).**
- S̄ = E_cũ[x xᵀ] là moment bậc hai của đầu vào layer trên các task trước. Lấy 1000 ảnh mỗi task, gồm mọi token cộng thêm riêng token CLS với cùng trọng số.
- Cập nhật Δ₀ mà optimizer đề xuất được thay bằng:

> Δ = Δ₀ (I + S̄/ε)⁻¹, ε = c · tr(S̄)/dim(S̄)

- **Mệnh đề:** Δ là nghiệm duy nhất của min ‖Δ − Δ₀‖²_F + ε⁻¹ E_cũ ‖Δx‖². Hướng có năng lượng cũ e bị nhân với ε/(ε + e); chiếu vào không gian null cứng là giới hạn ε → 0.
- Vì chiếu **bước đã thực hiện**, cách này hợp lệ với mọi optimizer. Thí nghiệm S2.1 cho thấy ràng buộc tham số hoá (đóng băng A) bị Adam vô hiệu hoá.
- Với A, đầu vào là x. Với B, đầu vào là (α/r) A x, có moment (α/r)² A S̄ Aᵀ.
- `keep` = ‖Δ‖/‖Δ₀‖ là phần cập nhật được giữ lại (ImageNet-R: 0.07 khi c = 0.01, 0.21 khi c = 0.1).

**Co cập nhật.** Sau khi train: θ_t = θ_{t−1} + s(θ̂_t − θ_{t−1}), với s = 0.5 ở mọi task.

## 7. Bù drift chọn bằng LOCO

- Sau task t, μ_c của lớp cũ còn ở hệ toạ độ của θ_{t−1}. Ảnh D_t cho các cặp (u_i⁻, u_i⁺).
- Mô hình affine ridge: δ_η(u) = B_ηᵀ [u; 1], với B_η = argmin Σ‖u_i⁺ − u_i⁻ − Bᵀũ_i‖² + η‖B‖².
- Áp lên lớp cũ, chỉ dời trung bình: μ_c ← μ_c + δ_η(μ_c), giữ nguyên Σ_c.
- **Chọn η bằng LOCO.** Mô hình khớp trên lớp hiện tại nhưng áp lên lớp *khác*, nên phải đo lỗi ngoại suy sang lớp chưa thấy:

> LOCO(η) = Σ_{k ∈ C_t} ‖δ_η^{(−k)}(μ_k⁻) − (μ_k⁺ − μ_k⁻)‖²

- Mỗi lớp bị bỏ ra cần một lần phân rã riêng; sau đó có cả đường η.
- **R²_LOCO** = 1 − LOCO(η*) / Σ_k ‖μ_k⁺ − μ_k⁻‖² đo mức drift của một lớp chưa thấy đoán được tới đâu. Đại lượng này được dùng lại ở R2.

## 8. Ghép với chuyên gia zero-shot (PoE)

> log p(y|x) = log softmax(β s(x))_y + a · log softmax(100 · Tᵀ z(x))_y + const

- s(x) là điểm của head; T là các embedding text của lớp đã gặp.
- Điểm của head trên ảnh train bị lạc quan, nên dùng điểm leave-one-out dạng đóng s_{−i} = (s_i − h_i y_i)/(1 − h_i).
- β rồi a được chọn trên lưới nhỏ bằng NLL trên tối đa 6000 ảnh của task hiện tại.
- Hai biến thể:
  - `txt_ad`: z từ backbone đã thích nghi. Đây là cấu hình mặc định.
  - `txt_fz`: z từ CLIP gốc. Tốn thêm một lượt forward, nhưng không bị lạc quan.

## 9. Mới: R2, chọn ε theo ngân sách drift không đoán được

**Động cơ (R1, 03–04/12):** c = 0.01 được chỉnh trên CIFAR. Nó làm ImageNet-R gần như không thích nghi (drift 0.006). Đổi sang c = 0.1 thì kết quả trái ngược theo bộ:

| Bộ / split | Tác động lên Last |
|---|---|
| ImageNet-R (3 thứ tự lớp) | +0.9 đến +1.2 |
| CIFAR 10 task | −0.46 |
| TinyImageNet | −0.45 |
| CIFAR 20 task | −6.4 |
| CIFAR 50 task | −8.9 |

Drift thô không giải thích được sự khác biệt này. Phần drift *không đoán được* thì giải thích được:

> u = d · (1 − R²_LOCO), với d = mean_i ‖u_i⁺ − u_i⁻‖ / ‖u_i⁻‖ (đo trên D_t, sau khi co)

- Cấu hình tốt nhất của mỗi bộ có u ≤ 0.007; mọi trường hợp hại vượt mức nhiễu có u ≥ 0.014.
- 7/8 dự đoán đặt trước khớp. Lần trượt là CIFAR 50 task, nơi mỗi task chỉ có 2 lớp nên R² rất nhiễu.

**Thuật toán (mỗi task t ≥ 2):**
```
snapshot θ_{t-1}
for ε in [0.1, 0.03, 0.01]:            # lỏng → chặt
    khôi phục θ_{t-1}; tính lại phép chiếu theo ε
    train LoRA (chiếu mềm mỗi bước); co s = 0.5
    đo d, R²_LOCO trên ảnh train của task t;  u = d(1 − R²)
    if u ≤ U_max (= 0.01): break         # ε = 0.01 là phương án cuối
```
- Chi phí: 1 đến 3 lần train mỗi task. ImageNet-R ×1; CIFAR khoảng ×2.5.
- Code: `EPS_GRID`, `U_MAX`, hàm `r2_choose_eps` trong `p2_adapt.py`.
- **Khác P4a (30/11):** P4a dùng đại lượng gần giống, d · √(1 − R²), để điều khiển **độ lớn** s. Nó thất bại ở 50 task vì co đều mọi hướng. R2 điều khiển **ε**, tức hướng nào được đi; R1 cho thấy đây mới là nút giới hạn.
- **Hạn chế đã biết:** U_max = 0.01 được đặt sau khi xem dữ liệu R1 của cả 3 bộ. Khoảng cách tới ngưỡng hẹp: ImageNet-R ở ε = 0.1 có u lên 0.0095; CIFAR ở ε = 0.03 có u xuống 0.0115. Kiểm thật phải dùng thứ tự lớp chưa dùng (seed0, seed1993).
- **Phản ví dụ có sẵn trong R1:** ImageNet-R ở c = 1 có u = 0.020 mà Last vẫn tăng 1.28. Vậy ngân sách u chỉ là quy tắc *an toàn*, không phải tối ưu.

**Kết quả R2** (1 thứ tự lớp, hàng `loco_m+txt_ad`; cập nhật 04/12, 14:00):

| Job | ε được chọn (task 2…T) | R2 | Mốc c = 0.01 | Dự đoán | Khớp? |
|---|---|---|---|---|---|
| ImageNet-R 10 task | 0.1 ở cả 9 task | **88.17 / 85.10** | 87.52 / 83.67 | Last ≥ 84.5 | khớp (+1.43) |
| CIFAR 10 task | 0.01 ×5, 0.03 ×4 | 90.07 / 85.26 | 90.38 / 85.55 | ±0.3 | khớp, sát biên (−0.29) |
| CIFAR 20 task | 0.01 ×16, 0.03 ×3 | 89.92 / 84.33 | 90.07 / 84.75 | ≥ 84.4 | **trượt (−0.42)** |
| TinyImageNet Inc10 | 0.01 ×5, 0.03 ×5 | 84.72 / 81.25 | 84.86 / 81.50 | ±0.3 | khớp (−0.25) |
| ImageNet-R 20 task | 0.1 ×18, 0.03 ×1 | 88.25 / 84.18 | 87.51 / 82.97 | ≥ 84.0 | khớp (+1.21) |
| CIFAR 50 task | 0.01 ×43, 0.03 ×6 | 88.75 / 82.25 | 89.16 / 83.09 | ≥ 82.7 | **trượt (−0.84)** |

**Kết luận tạm:**
- R2 lấy được phần lợi của ImageNet-R mà không cần nhìn test.
- Trên CIFAR và TinyImageNet, R2 luôn kém mốc 0.25–0.42 Last. Ở chuỗi dài, chỉ cần nới ε ở vài task cũng đủ tích luỹ hại.
- Chốt 04/12, 14:20: 4/6 khớp. Tiêu chí giữ (≥ 5/6 khớp **và** không job nào kém mốc quá 0.4) **không đạt**: CIFAR 20 task kém 0.42, CIFAR 50 task kém 0.84. Mức hại tăng theo độ dài chuỗi (−0.29 / −0.42 / −0.84), đúng như dạng *tổng* U của R1. Không chỉnh U_max sau khi thấy số.

## 10. Siêu tham số

| Tham số | Cách đặt |
|---|---|
| λ (head) | GCV có trọng số, n_eff |
| η (drift) | LOCO |
| a, β (ghép text) | LOO likelihood |
| c = 0.01 (độ mạnh phép chiếu) | **cố định, chỉnh trên CIFAR** (R2 thử chọn theo task: chưa đạt). Hàng ImageNet-R c = 0.1* là ngoại lệ, chọn trên test |
| s = 0.5 (co cập nhật) | cố định, chỉnh trên CIFAR (S2.2 thử chọn tự động: âm) |
| κ = 500 (cân lớp) | cố định; thêm vào sau một chẩn đoán trên test ImageNet-R |
| hạng hiệp phương sai r_Σ = 64, n_s = 1000 | cố định |
| LoRA r = 8, α = 16, 3 epoch, lr 10⁻³, batch 64 | cố định |
| M = 10⁴, tầng 8–12, ρ = 0.9, lưới λ / η / β / a | cố định |

CIFAR-100 là bộ phát triển. Phải nói rõ điều này trong paper.

## 11. Kết quả hiện tại (cấu hình của ta, hàng `loco_m+txt_ad`, Avg / Last)

| Bộ | Split | c = 0.01 (cấu hình chính) | c = 0.1* | R2 (1 thứ tự lớp) |
|---|---|---|---|---|
| CIFAR-100 | 10 task | 90.37 / 85.55 (1 thứ tự) | 90.47 / 85.09 (1 thứ tự) | 90.07 / 85.26 |
| CIFAR-100 | 20 task | 89.87 / 84.47 (3 thứ tự) | 88.60 / 78.33 (1 thứ tự) | 89.92 / 84.33 |
| CIFAR-100 | 50 task | 89.16 / 83.09 (1 thứ tự) | 85.62 / 74.20 (1 thứ tự) | 88.75 / 82.25 |
| ImageNet-R | 10 task | 87.87 / 83.57 (3 thứ tự) | **88.57 / 84.74** (3 thứ tự) | **88.17 / 85.10** (thứ tự mg; mốc cùng thứ tự 87.52 / 83.67) |
| ImageNet-R | 20 task | 87.92 / 83.08 (3 thứ tự) | **88.59 / 84.00** (3 thứ tự) | 88.25 / 84.18 (thứ tự mg; mốc cùng thứ tự 87.51 / 82.97) |
| TinyImageNet | Inc10 | 84.86 / 81.50 (1 thứ tự) | 84.58 / 81.05 (1 thứ tự) | 84.72 / 81.25 |

So với baseline (chạy lại, 1 thứ tự lớp; Last):
- CIFAR 10 / 20 / 50 task: MG-CLIP 80.16 / 77.86 / 76.12, DMNSP 79.43 / 77.23 / 75.01.
- TinyImageNet Inc10: DMNSP 78.05.

Lưu ý: **frozen head** (không thích nghi backbone) đã đạt 82.6–82.8 Last trên CIFAR. Phần lớn lợi thế so với baseline đến từ head, không đến từ thích nghi.

\* c = 0.1 chọn cho ImageNet-R sau khi đã xem test. Paper đánh dấu hàng này là "không phải cấu hình không dùng test".

**So với bài khác trên ImageNet-R:**
- Baseline chạy lại (MG-CLIP) đạt 87.59 / 82.67. Bài đồng thời 2026: SeGP-CL 88.9 / 84.8, DuLBE 88.4 / 84.3, GR4CIL 89.50 / 84.15.
- Các bài này dùng prototype, nhánh riêng cho từng task, hoặc chỉnh siêu tham số theo bộ. Chi tiết ở `RESULTS_TABLE.md`.

## 12. Đã thử và bỏ (để không lặp lại)

| Hướng | Kết quả | Lý do bỏ |
|---|---|---|
| Luật dừng sớm task 1 (kiểu MG-CLIP) | bỏ 03/12 | Kích hoạt hay không tuỳ thứ tự lớp trên TinyImageNet. Quyết định này có nhìn test, đã ghi trong paper |
| S2.2: chọn s bằng quên mô phỏng | âm | Tiêu chí không đủ độ phân giải; kém s = 0.5 ở mọi bộ |
| S2.1: đóng băng A từ gradient đã chiếu | âm | Adam bù lại phần thu nhỏ; drift khó đoán, CIFAR −6.8 Last |
| P4a: co s theo rủi ro LOCO τ/√t | âm ở 50 task | Co đều mọi hướng nên trần giảm |
| S3: 80 template + mô tả lớp do LLM viết | không xác nhận | Có lợi trên backbone đóng băng, mất khi backbone đã thích nghi |
| S3.B': neo head về text | âm | Chọn bằng LOO bị nhiễu |
| 80 template, chọn kiểu ghép, λ bằng LOO | âm | Không hơn mốc |
| R2: ε theo task, ngân sách u ≤ 0.01 mỗi task | không đạt tiêu chí giữ (04/12, 4/6 khớp) | Có lợi trên ImageNet-R (+1.4) nhưng kém mốc 0.25–0.42 trên CIFAR / TinyImageNet. Ngân sách theo từng task quá lỏng cho chuỗi dài |

## 13. Việc đang mở

1. (Xong) R2 đã chốt: không đạt. Nếu thử tiếp thì làm R3 với ngân sách tổng U_max/T mỗi task và dự đoán đặt trước mới.
2. **Bảng regret** cho λ, η, (β, a): tiêu chí so với giá trị cố định, tiêu chí ngây thơ (GCV n_rows / exact LOO / leave-one-sample-out) và oracle trên test, trên 3 bộ. Số đã có không có lợi: GCV kém oracle 0.9 Last (CIFAR, frozen); a bằng LOO kém a = 1 cố định 0.45 Last (ImageNet-R 10 task).
3. Cấu hình hiện tại đủ 3 thứ tự lớp: CIFAR 10 / 50 task, TinyImageNet Inc20 / 10 / 5. Bảng TinyImageNet trong paper đang dùng hàng chỉ head cho các ô này.
4. Kiểm trên một bộ chưa dùng khi phát triển (ví dụ CUB hoặc Aircraft với trọng số OpenAI), cấu hình đóng băng.
5. So LOCO với SDC / SLDC / DMC-OT trong cùng pipeline.
6. Chẩn đoán "out-of-sample trên lớp cũ": η và a do tiêu chí chọn so với giá trị oracle tính trên lớp cũ; accuracy tách theo lớp cũ / lớp mới.
7. Sửa cách đo R² khi mỗi task có ít lớp (CIFAR 50 task). Accuracy trung bình theo lớp trên ImageNet-R. Baseline chạy lại đủ 3 thứ tự lớp.
8. Paper: giải nghĩa tên SPAN-CLIP; đối chiếu số trang / DOI của Adam-NSCL.
