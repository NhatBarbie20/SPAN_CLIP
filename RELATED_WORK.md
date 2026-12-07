# Rà soát tính mới (30/11/2026)

**Phạm vi:**
- Đã đọc phần phương pháp của khoảng 30 bài, chủ yếu qua bản HTML trên arXiv.
- Một số bài chỉ đọc được abstract hoặc đoạn trích, gồm SSIAT (bản PDF của CVPR), DGS, ACIL, HopDC, LCA và DGASA. Các bài này được đánh dấu "(chưa đọc đầy đủ)".
- Tìm kiếm chưa vét hết các preprint sau giữa năm 2026. Trước khi nộp bài cần tìm lại theo cụm "CLIP + drift + Gaussian".

Ký hiệu thành phần của ta:

| Ký hiệu | Thành phần |
|---|---|
| C1 | CLS tầng 8–12, mỗi tầng LayerNorm + L2, ghép thành 3840 chiều |
| C2 | Chiếu ngẫu nhiên ReLU (M = 10k) + ridge từ thống kê đủ, λ chọn bằng GCV |
| C3 | LoRA cho task 1 + quy tắc gap |
| C4 | LoRA liên tục + chiếu mềm theo hiệp phương sai của lớp cũ |
| C5 | Gaussian theo lớp (μ + Σ hạng 64 + phần dư), replay mẫu giả vào head ridge |
| C6 | Mô hình drift học từ các cặp (u_trước, u_sau) trên dữ liệu hiện tại: affine-ridge-GCV hoặc kernel-LOO |
| C7 | Áp dụng drift: biến đổi đầy đủ hoặc chỉ dịch tâm |
| C8 | Chọn λ và hạng của mô hình drift bằng leave-one-class-out (LOCO) |
| T | Lý thuyết: Gaussian qua ánh xạ affine; chặn sai số head bằng drift còn dư; LOCO là ước lượng không chệch của sai số ngoại suy; bậc sai số của dịch tâm so với biến đổi Σ |

## 1. Bảng đối chiếu

S = giống, ~ = tương tự, – = không có.

| Bài | Backbone | C1 | C2 | C3/C4 | C5 | C6 | C7 | C8 | T |
|---|---|---|---|---|---|---|---|---|---|
| SDC (CVPR'20) | ResNet, train từ đầu | – | – | full FT | – | kernel, σ cố định | chỉ dịch tâm | – | – |
| LDC (ECCV'24) | ResNet, train từ đầu | – | – | full FT + LwF | – | linear, SGD | chỉ dịch tâm | – | – |
| ADC (CVPR'24) | ResNet, train từ đầu | – | – | full FT + LwF | – | dịch theo mẫu adversarial | chỉ dịch tâm | – | – |
| AdaGauss (NeurIPS'24) | ResNet | – | – | full FT + KD | ~ (head Bayes) | mạng học được | biến đổi mẫu rồi ước lượng lại μ, Σ | – | – |
| EFC / EFC++ | ResNet | – | – | full FT + EFM | ~ (head SGD) | kernel kiểu SDC | chỉ dịch tâm (thực nghiệm cho thấy μ ≫ Σ) | – | – |
| **DPCR** (ICML'25) | ResNet, train từ đầu | – | ~ (ridge từ moment, không RP) | full FT + LwF | ~ (moment) | LS tuyến tính, ε = 1e-9 | biến đổi μ và moment bậc hai | – | – |
| **DPR** (arXiv 2611.20619) | ResNet | – | – | – | ~ | **affine-ridge, ρ cố định** | μ → Aμ + b, Σ → AΣAᵀ | – | – |
| BiCyc (ICLR'26?) | ResNet | – | – | – | Bayes | MLP hai chiều | AΣAᵀ | – | **Hệ quả về ổn định quyết định** (gần với T) |
| APR (arXiv 2511.17973) | ResNet | – | – | – | Mahalanobis | dịch tâm + W | dịch μ + WΣWᵀ | – | – |
| SSIAT (CVPR'24) | ViT IN21k | – | – | adapter liên tục, không ràng buộc | ~ (cosine + CE) | kernel / cosine | chỉ dịch tâm | – | – |
| MACIL, EKPC (2025) | ViT IN21k | – | – | LoRA / adapter | ~ | SDC | chỉ dịch tâm | – | – |
| SLCA / SLCA++ | ViT | – | – | LR chậm / LoRA | S | – (SLCA++ chỉ co giãn μ theo heuristic) | – | – | – |
| **SLDC** (arXiv 2511.09926, AAAI'26?) | ViT + LoRA liên tục | – | – | LoRA, không chiếu | S | **ridge tuyến tính, γ cố định, co về I theo heuristic** | μ → Aμ, Σ → AΣAᵀ | – | – |
| **DMC-OT** (arXiv 2511.10974) | **CLIP B/16 OpenAI** | – | – | cập nhật vision encoder | S | affine OT toàn cục (Ledoit-Wolf) | μ và Σ | – | – |
| RanPAC (NeurIPS'23) | ViT | – | S (λ chọn bằng hold-out) | adapt task 1 | – | – | – | – | – |
| ACIL / DS-AL / REAL | CNN | ~ (REAL: RP từng block, lấy trung bình) | S | – | – | – | – | – | – |
| LayUP | ViT | ~ (CLS của 6 tầng cuối) | ~ (Gram ridge) | adapt task 1 | – | – | – | – | – |
| **VIS** (arXiv 2609.37888) | CLIP B/16 **LAION** | ~ (CLS tầng {6, 8, 10, 12}, không LN/L2) | ~ (RP 15k + LS-SVM, λ chọn bằng val) | mixer MLP train ở task 1 | – | – | – | – | – |
| MG-CLIP (ICCV'25) | CLIP OpenAI | – | – | **quy tắc gap**, LoRA k,v mọi task | – | – | – | – | – |
| DMNSP (ICCV'25) | CLIP OpenAI | – | – | **chiếu null-space mềm** (động) | – | – | – | – | – |
| InfLoRA, LoRA-DRS | ViT | – | – | chiếu cứng | – | – | – | – | – |
| DGS (CVPR'26, chưa đọc đầy đủ) | ViT LoRA | – | – | chiếu mềm (1 − α)g + αPPᵀg | ~ | SDC | chỉ dịch tâm | – | – |

## 2. Kết luận trung thực

**Đã có người công bố (không được nhận là đóng góp, phải trích dẫn):**
- **C1 + C2:** VIS là gần nhất (đặc trưng CLIP nhiều tầng + RP + LS-SVM). Ngoài ra có LayUP, RanPAC, họ ACIL.
- **C3:** MG-CLIP (quy tắc gap); RanPAC, APER, LayUP (adapt task 1).
- **C4:** DMNSP (chiếu null-space mềm trên CLIP), DGS; bản cứng có InfLoRA, DRS.
- **C5:** SLCA, SSIAT, SLDC, DMC-OT.
- **C6/C7:**
  - Ánh xạ ridge/affine từ các cặp trước–sau, áp cho cả μ và Σ: SLDC, DPR, DMC-OT, DPCR.
  - Kernel chỉ dịch tâm: SDC, SSIAT, EFC.
  - Thống kê đã bù drift đưa vào head ridge đóng: DPCR (train từ đầu).
- **T:**
  - "Gaussian qua ánh xạ affine vẫn Gaussian" đã được dùng ngầm trong DPR, BiCyc, APR.
  - BiCyc đã chặn sự thay đổi quyết định Bayes bằng sai số dịch tâm và sai số hiệp phương sai.

**Chưa thấy ai làm:**

| Ý | Độ tin cậy | Ghi chú |
|---|---|---|
| **C8: chọn mô hình drift (λ, hạng, dạng) bằng leave-one-class-out**, với lập luận rằng đó là ước lượng sai số ngoại suy sang lớp chưa thấy, và rằng GCV/LOO trong phân phối là lạc quan | **Cao** | Mọi bài đều cố định siêu tham số (σ của SDC/EFC, γ của SLDC, ρ của DPR, ε của DPCR) hoặc dò ngay trên setting test. Nguyên lý group-CV đã có trong thống kê, nên phần mới là áp dụng và chứng minh cho bù drift. |
| Mô hình drift hạng thấp có hạng chọn bằng dữ liệu | Trung bình | DPCR có phép chiếu row-space theo lớp, khá gần. P2d cho thấy hạng luôn bằng 64, nên ý này **có thể không có giá trị thực nghiệm**. |
| So sánh chỉ dịch tâm với biến đổi đầy đủ, kèm phân tích bậc sai số | Trung bình | Bằng chứng thực nghiệm trái ngược nhau: EFC++ ủng hộ μ, còn AdaGauss cho thấy μ + Σ tốt hơn khoảng 3 điểm. Muốn nhận là đóng góp phải có lý thuyết rõ ràng *khi nào* mỗi cách thắng (theo N/D và độ lớn drift), cùng thực nghiệm khớp. |
| Chặn sai số riêng cho head ridge dựng từ mẫu giả, kết hợp với ước lượng LOCO | Trung bình–thấp | Phải định vị so với BiCyc (Hệ quả 2). |
| Tổ hợp: CLIP + LoRA liên tục + chiếu mềm + Gaussian hạng thấp + head RP-ridge + bù drift có chọn mô hình | Trung bình | Chỉ là tổ hợp, đóng góp yếu nếu đứng riêng. |

## 3. Vị trí của ta so với các con số mạnh nhất (CIFAR-100, CLIP ViT-B/16, exemplar-free)

| | 10 task (Avg / Last) | 50 task (Last) |
|---|---|---|
| VIS (LAION, frozen + mixer ở task 1) | 90.64 / 85.26 | không báo cáo; head analytic không phụ thuộc thứ tự nên dự kiến gần 10 task |
| DMC-OT (OpenAI) | 86.13 / 82.16 | – |
| MG-CLIP / DMNSP (OpenAI) | 87.00 / 80.57; 87.59 / 79.94 | DMNSP 74.58; MoE4Adapters 75.24 |
| **Ta, frozen (C1 + C2)** | – / 82.81 | **82.81** (head không phụ thuộc thứ tự) |
| **Ta, P2a-gap** | 90.31 / 85.01 | 81.23 |
| **Ta, P2d tốt nhất (đến nay)** | 90.03 / 84.15 | đang chạy |
| Trần với thống kê thật (oracle) | 86.30 | 85.26 |

**Hệ quả:**
1. Nếu chỉ so với các phương pháp CLIP OpenAI (MG-CLIP, DMNSP, DMC-OT) thì ngay bản frozen C1 + C2 của ta đã vượt xa, nhất là ở 50 task (82.81 so với 75.24). Nhưng phần này **không phải của ta**, vì VIS và RanPAC đã có ý tưởng.
2. Thích nghi liên tục (C4–C8) chỉ có giá trị nếu bản *theo dõi thật* (không phải oracle) vượt rõ khoảng 85.3 (mức của VIS/P2a), nhất là ở 50 task, nơi frozen đạt 82.81. Hiện tại chưa đạt.
3. Baseline mà reviewer chắc chắn sẽ đòi, chạy trong cùng pipeline: **SLDC** (ridge cố định γ + AΣAᵀ), **DMC-OT**, **SDC/SSIAT** (kernel cố định σ, chỉ dịch tâm). Cả ba đều cài được như các "bank" mới trong `p2_adapt.py` với chi phí thấp.

## 4. Đề xuất định vị bài báo (cần duyệt)

**Luận điểm chính:** *chọn mô hình drift như một bài toán ngoại suy sang lớp chưa thấy.*
- LOCO là ước lượng không chệch của rủi ro ngoại suy, còn GCV/LOO có độ chệch lạc quan. Kèm phân tích khi nào nên biến đổi Σ và khi nào chỉ dịch tâm.
- Kiểm chứng trên cùng backbone bằng cách so với SLDC, DMC-OT và SDC (siêu tham số cố định).
- Điều kiện thành công: LOCO chọn đúng giữa các cấu hình và **không bao giờ tệ hơn "không bù"**. Ở 50 task, các phương pháp cố định siêu tham số có thể làm hại, như lin của ta trong P2c.

## 5. Ghi chú: các bài khác chạy lại MG-CLIP như thế nào (01/12/2026)

**PACE** ("[CLS] and [EOS] Tokens are not Enough…", arXiv 2611.21440, `papers/PACE_CLS_EOS_2026.pdf`), Table I.

Giao thức:
- CLIP ViT-B/16 với trọng số **LAION-400M**.
- Thứ tự lớp xáo bằng **seed 1993**.
- Code dựa trên toolbox C3Box, lấy theo PROOF.
- Mọi phương pháp dùng cùng trọng số CLIP.

| CIFAR-100 (Avg / Last) | B0 Inc10 (10 task) | B50 Inc10 (base 50 lớp + 5 task) |
|---|---|---|
| MG-CLIP theo PACE chạy lại | 74.95 / 64.33 | 31.59 / 12.72 |
| MG-CLIP paper (OpenAI, trung bình 3 thứ tự lớp) | 87.00 / 80.57 | không báo cáo |
| MG-CLIP ta chạy lại (OpenAI, thứ tự repo) | 86.98 / 80.16 | – |
| PACE / PACE++ (LAION) | 86.92 / 79.22; 87.53 / 79.91 | 83.15 / 78.47; 83.52 / 79.28 |

**Nhận xét:**
- Ở B0 Inc10, con số PACE báo cho MG-CLIP thấp hơn paper gốc 12 điểm Avg và 16.2 điểm Last.
- Ở B50 Inc10, MG-CLIP gần như sụp (Last 12.72), thấp hơn cả ZS-CLIP (71.38).
- MG-CLIP cũng sụp trên các dataset khác trong cùng bảng: Aircraft B50 Last 13.02; ImageNet-R B100 Last 35.37; Food B50 Last 12.51.
- Khả năng cao đây là do cài đặt lại trong C3Box (trọng số LAION, siêu tham số không chỉnh lại, không dùng quy tắc dừng theo gap như MG-CLIP gốc), không phải giới hạn thật của MG-CLIP. Khác biệt trọng số cũng không giải thích được chênh lệch tới 16 điểm: zero-shot CIFAR-100 của LAION (Last 71.38, bảng PACE) còn cao hơn của OpenAI (66.68, bảng MG-CLIP). (Sửa 03/12: bản trước ghi ngược là OpenAI tốt hơn.)
- **Không dùng con số MG-CLIP của PACE làm baseline.** Khi so với PACE phải ghi rõ giao thức là LAION + seed 1993.
- Mốc tham chiếu: ở 10 task, PACE (79.22) và PACE++ (79.91) đều thấp hơn bản frozen của ta (82.81) và P2a-gap (85.01). Tuy nhiên hai bên khác trọng số (LAION / OpenAI) và khác thứ tự lớp, nên muốn so trực tiếp phải chạy lại theo giao thức của họ.



## 6. SOTA mới 2025–2026 (rà soát ngày 02/12/2026)

**Ngày 03/12 đã đối chiếu từng số của SeGP-CL, GR4CIL, DuLBE, TAP với paper gốc; với TAP đối chiếu thêm code phụ lục.** Số trong bảng đều đúng, trừ một chỗ nhầm cột ở TAP (đã sửa ở 6.2). HDSD, HASTEN, VILA, AREA chưa kiểm.

| Bài | Tác giả / nơi đăng | Backbone | Lưu gì cho lớp cũ | Số lượt / thứ tự lớp | Chọn siêu tham số | Ghi chú so sánh |
|---|---|---|---|---|---|---|
| SeGP-CL | He, Qiu, Meng, Zhang, Xu, Wu, Li (UESTC); **IEEE TCSVT 2026** | OpenAI B/16, LoRA r = 32 cho K, V, FFN ở cả hai encoder | prototype ảnh (đã bù drift) + text thô | không nêu, không std | không có validation; bảng độ nhạy chấm trên test | Hàng chính có nhánh prototype; **bản chỉ CLIP: 88.2 / 83.2 (CIFAR), 87.4 / 83.9 (ImageNet-R)**. Chỉ có 10 task |
| GR4CIL | Wang, Guo (PolyU); preprint 04/2026 | OpenAI B/16, LoRA r = 24 cho K, V, 70 epoch | prototype ảnh + text; **1 LoRA + 1 head mỗi task, suy luận T lần** | "3 lượt chạy độc lập", không nói seed hay thứ tự | chỉnh trên test CIFAR; bảng độ nhạy cho 89.77 / 83.24, Bảng 1 lại ghi 89.35 / 83.22 (không giải thích) | 20 task chỉ có Last: CIFAR 79.52, ImageNet-R 81.36 (thua MG-CLIP 82.12) |
| DuLBE | He, Qiu, Meng, Wang, Chen, Xu, Wu, Li (UESTC, cùng nhóm SeGP-CL); preprint 09/2026 | Setting A: OpenAI B/16 (theo RAPF); Setting B: LAION | prototype + độ tin cậy + thống kê tích luỹ ở từng layer | 1 lượt, thứ tự lớp công khai mặc định | không có validation | Chỉ có 10 task. LAION: CIFAR 90.0 / 84.5. ViT-L/14: CIFAR 93.4 / 89.4, ImageNet-R 94.2 / 92.3 |
| TAP | Wang, Zhan, Liu, Chen, Liu, Luo, Xu (Shandong U.); preprint 11/2026 | **chỉ LAION** (`laion400m_e32`), backbone đóng băng | n, μ, ma trận tán xạ 512×512 cho từng lớp | 1 lượt, seed 1993 | **18 bộ cấu hình riêng cho từng dataset × giao thức, không có validation** (γ từ 0 đến 0.65; số template từ 1 đến 48) | Baseline đều tự chạy lại |

### 6.1 Giao thức OpenAI ViT-B/16, 10 task (Avg / Last)

| Phương pháp | CIFAR-100 | ImageNet-R | Cơ chế chính | Rủi ro trùng ý tưởng với ta |
|---|---|---|---|---|
| MG-CLIP (ICCV'25) | 87.00 / 80.57 | 87.58 / 82.67 | Text CE + visual cosine, β = 4 cố định | thấp |
| SeGP-CL (arXiv 2603.12055, có thể là IEEE journal) | 89.8 / 84.6 | **88.9 / 84.8** | Neo đối kháng giữ hình học ngữ nghĩa; chuyển prototype cũ (bù drift, không chọn mô hình); text + prototype, β = 0.5 cố định | trung bình |
| GR4CIL (arXiv 2604.17822) | 89.35 / 83.22 | **89.50 / 84.15** | Route theo task + head bù modality gap; s + 0.2g + 0.2⟨v, p⟩ cố định | thấp–trung bình |
| DuLBE (arXiv 2609.36759) | 89.5 / 84.2 | 88.4 / 84.3 | LoRA 2 chế độ + nội suy geodesic prototype↔text, trọng số theo độ tin cậy trên train | trung bình (trọng số fusion chọn từ dữ liệu, nhưng không phải LOO) |
| HDSD (arXiv 2605.07512) | 87.10 / 80.86 | 88.15 / 82.11 | Gộp tham số thưa + SVD hạng 1 | thấp |
| **Ta (h125 + text LOO)** | **90.45 / 85.75** | 86.95 / 82.38 | | |

### 6.2 Giao thức C3Box (LAION-400M, seed 1993)

| Phương pháp | ImageNet-R B0 Inc20 | CIFAR-100 B0 Inc10 | Ghi chú |
|---|---|---|---|
| **TAP** (arXiv 2611.25478) | **88.06 / 83.05** | **89.84 / 84.15** | Expert Gaussian discriminant dạng đóng (RDA: Σ = 0.9Σ_shared + 0.1Σ_c + λI) + trọng số template theo lớp + **PoE p_v^(1−γ)·p_s^γ. Theo code, γ và α chọn riêng cho từng bộ** (γ = 0.5 chỉ ở ImageNet-R và CUB; CIFAR 0.35; UCF 0). Không bù drift, không LOO/GCV. Đã kiểm 03/12; CUB B0: 88.36 / 82.76 |
| HASTEN (NeurIPS'26) | 85.52 / 80.23 | 88.70 / 82.45 | Cây ngữ nghĩa trong không gian hyperbolic |
| VILA (ICML'26) | T = 20: 89.81 / 85.28 | 95.09 / 91.94 | 2 nhánh (ViT có adapter + OpenCLIP), RanPAC-style ridge, **chọn λ bằng LOOCV**, cộng cosine text cho top-5. Không so được trực tiếp |
| AREA (ICML'26) | 86.36 / 81.15 | 89.24 / 83.69 | Caption GPT-5 cho từng ảnh |
| BOFA (AAAI'26) | 85.39 / 79.73 | 86.41 / 79.48 | Prototype lai (1−λ)t + λz |
| Ta: FROZEN (chưa text) | 82.89 / 75.42 | – | |

### 6.3 Rủi ro trùng ý tưởng (quan trọng cho bài báo)
- **TAP: CAO.** Có cùng các khối: head Gaussian dạng đóng + PoE với text. Khác biệt duy nhất của ta là *chọn trọng số bằng LOO/GCV/LOCO không nhìn test* và *bù drift có chọn mô hình*. TAP chọn γ trên chính benchmark báo cáo: đây là điểm yếu phương pháp luận của họ mà ta có thể nêu. Đã xác nhận bằng code (03/12): 18 cấu hình riêng, loader chỉ có train / test.
- **VILA: TRUNG BÌNH–CAO.** Đã dùng LOOCV cho λ của head ridge, nhưng không dùng cho trọng số fusion hay drift.
- **DuLBE, SeGP-CL: TRUNG BÌNH.** Trọng số fusion chọn từ dữ liệu (không LOO); bù drift prototype không chọn mô hình.
- Chưa thấy bài nào dùng **GCV / LOO dạng đóng để chọn trọng số text–visual** hay **LOCO để chọn mô hình drift**. Đây vẫn là phần mới của ta.

### 6.4 Bài học kỹ thuật từ các paper (tóm tắt)
- Text là đòn bẩy chính trên ImageNet-R. BOFA Tab. 2 (LAION): chỉ text 84.18 / 78.53; chỉ visual 82.96 / 75.68; lai 85.39 / 79.73.
- Không đưa text vào ma trận Gram dưới dạng mẫu giả: VIS App. C.7 cho thấy không có lợi hoặc còn hại. Phải ghép ở mức logit / prior.
- Template ensemble và mô tả lớp sinh bằng LLM (PACE++, AREA, TAP) tăng Avg khoảng +0.6 trên ImageNet-R.
- Trên CLIP, khởi tạo LoRA từ gradient đã chiếu và đóng băng (KeepLoRA, ICLR'26) cho lợi rất lớn về plasticity (+5.9 Last trên MTIL). SD-LoRA (tách độ lớn / hướng) lại kém trên CLIP.
- Hiệp phương sai: co mạnh về hiệp phương sai chung, hạng thấp (r = 4–8 cho đặc trưng frozen) là tối ưu (LR-RGDA, TAP). Rank-64 riêng từng lớp của ta có lẽ quá riêng.
- HopDC (arXiv 2602.00144): bù drift kiểu kernel smoother với τ, k cố định, dùng ảnh ImageNet bên ngoài làm neo. Đối thủ trực tiếp của C6 / C8; phải thêm vào baseline.

## 7. Giao thức đánh giá và cách chọn baseline (06/12/2026, đọc 18 PDF trong `papers/`)

| Họ | Bài | Trọng số | Bộ dữ liệu / chia tập | Thứ tự, số lượt | Baseline lấy từ đâu |
|---|---|---|---|---|---|
| A. CIL CLIP OpenAI ("họ RAPF") | RAPF, MG-CLIP | OpenAI B/16 | CIFAR, ImageNet-100, ImageNet-R, CUB, ImageNet-1K; B0 (RAPF có thêm B50) | trung bình vài thứ tự ngẫu nhiên, không có std | chạy lại bằng code công khai; MG-CLIP chép nguyên số của RAPF. Phương pháp có replay để chung bảng, đánh dấu bằng cột riêng |
| B. C3Box / LAMDA | C3Box, BoFA, PACE, VIS, AREA, TAP | LAION-400M B/16 | 9 bộ con (CIFAR, CUB, ObjectNet, ImageNet-R, Aircraft, Cars, Food, SUN, UCF); B0 và B-half | seed 1993, 1 lượt (thêm 5 seed ở 1 bộ) | chạy lại toàn bộ trong C3Box. BoFA và PACE dùng chung số; AREA loại PROOF vì PROOF lưu mẫu |
| C. Dòng ZSCL / DMNSP | DMNSP | "CLIP B/16" (không ghi rõ trọng số) | TinyImageNet B100 chia 5/10/20 task; CIFAR B0 10/20/50; ImageNet-R theo CPrompt | 5 lượt | chép từ ZSCL hoặc CPrompt, có lẫn phương pháp không dùng CLIP và phương pháp có exemplar |
| D. MTIL / TIL (không phải CIL) | ZSCL, KeepLoRA, GNSP | OpenAI | 11 bộ, mỗi task 1 bộ, Order I/II; có đo Transfer | – | chép số qua lại giữa các bài |
| E. CIL dùng ViT tiền huấn luyện (không CLIP) | RanPAC, FeCAM, InfLoRA, SD-LoRA, BiLoRA, C-LoRA, HopDC | ViT-B/16 IN-21k / IN-1k | CIFAR, ImageNet-R, ImageNet-A, CUB, OmniBenchmark, VTAB, Cars (tách ADaM, seed 1993); các bài LoRA dùng ImageNet-R 5/10/20, DomainNet | RanPAC 1 seed; các bài LoRA 3–5 seed có std | chép hoặc chạy bằng PILOT. Không bài nào so với phương pháp CLIP |

**Ranh giới cứng (không trộn số):**
- Trọng số OpenAI, LAION và IN-21k khác nhau rất lớn. Cùng một phương pháp, số chênh nhiều: MG-CLIP trong C3Box (LAION) 88.69 / 80.69, trong PACE 74.95 / 64.33, trong bài gốc (OpenAI) 87.00 / 80.57.
- CIL khác hẳn MTIL / TIL.

**Ranh giới quy ước (được trộn, nhưng phải đánh dấu):**
- Có exemplar hay không: họ A gắn cờ; họ B loại hẳn.
- B0 hay B-half.
- seed 1993 một lượt hay trung bình nhiều thứ tự.

**RanPAC trong các bài CLIP:**
- RAPF, phụ lục B.4, Bảng 14 (OpenAI, 10 task): RanPAC đạt 87.15 / 80.96 trên CIFAR và 84.15 / 77.66 trên ImageNet-R; RAPF đạt 86.19 / 79.04 và 85.58 / 80.28.
- VIS đưa RanPAC và ACIL vào bảng chính, chạy trên CLIP LAION.
- MG-CLIP, DMNSP, BoFA, PACE và AREA không so với RanPAC.

**Chọn siêu tham số:**
- Chỉ VIS (validation trong phiên đầu), InfLoRA (validation tách từ train), AREA ("by validation") và HopDC (cross-validation) có quy trình rõ ràng.
- RAPF, MG-CLIP, PACE và FeCAM chỉnh dựa trên biểu đồ độ nhạy đo trên test.
- TAP dùng cấu hình riêng cho từng bộ.

**Lỗi số liệu phát hiện được:**
- C3Box ghi số "reported" của RAPF thực ra là kết quả B0 Inc5.
- BiLoRA chép bảng của InfLoRA, có hàng bị lệch.
- DMNSP ghi số RAPF trên ImageNet-R không khớp bài RAPF.
- File `C-LoRA_2025.pdf` là bài của Zhang et al., không phải C-LoRA của Smith et al. mà InfLoRA và BiLoRA so sánh.
