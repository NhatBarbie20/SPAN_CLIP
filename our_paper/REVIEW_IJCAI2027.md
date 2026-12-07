# Review mô phỏng: bản IJCAI 2027 (`ijcai2027/main.pdf`), 04/12/2026

*Quy trình: ARS academic-paper-reviewer, chế độ full, chạy rút gọn.*
- Có 5 người review: Journal-Fit (EIC), Phương pháp thực nghiệm (R1), Lĩnh vực (R2), Thống kê chọn mô hình (R3) và Devil's Advocate (DA).
- Mỗi người chạy trong một subagent riêng, không thấy báo cáo của người khác. Cả 5 đều dùng cùng một họ mô hình (Claude). Vì vậy sai sót của họ có thể tương quan với nhau, không phải 5 ý kiến độc lập thật sự.
- Phần tổng hợp do phiên chính viết. Những phát hiện quan trọng nhất đã được đối chiếu lại với REPORT.md, mã nguồn và file `.tex` (xem cột "Kiểm chứng").
- Không chạy các script checker của bộ công cụ (sprint contract, kiểm tra từ viết tắt, kiểm tra tài liệu được gợi ý, kiểm tra claim của reviewer). Bản này là review nội dung, không phải gói quyết định đã qua checker.

Báo cáo gốc của từng người nằm trong scratchpad của phiên: `review/{eic,r1_method,r2_domain,r3_stats,da}.md`.

## 1. Quyết định

**Major revision. Theo thang của IJCAI, vốn không có vòng sửa: chưa nộp được ở trạng thái hiện tại.**

| Người review | Khuyến nghị | Độ tin cậy |
|---|---|---|
| EIC | Reject, khuyến khích nộp lại | 4/5 |
| R1 Phương pháp | Major revision (≈ Weak Reject) | 4/5 |
| R2 Lĩnh vực | Reject, khuyến khích nộp lại | 4/5 |
| R3 Thống kê | Major revision (≈ Weak Reject) | 4/5 |
| DA | 4 vấn đề CRITICAL (xử lý ở mục 3) | – |

Ba lý do chính, cả 5 người đều đồng ý:
1. **Bản thảo chưa xong.**
   - Còn khoảng 10 `\todo` hiện ra trong PDF.
   - Hàng TinyImageNet không phải cấu hình đang tuyên bố.
   - Cấu hình cuối chỉ có 1 thứ tự lớp ở CIFAR 10 và 50 task.
   - Bài vượt giới hạn trang: các bảng bị đẩy sang trang 7–9, nằm sau References.
2. **Luận điểm trung tâm chưa được kiểm chứng.**
   - Ba knob chọn bằng tiêu chí đóng (λ, η, β/a) chỉ có tác động nhỏ hoặc nằm trong nhiễu.
   - Hai knob có ảnh hưởng lớn nhất (c, s) vẫn chỉnh tay.
   - Không có so sánh tiêu chí với giá trị cố định hoặc với oracle.
3. **Không có dữ liệu held-out sạch.** Cả ba bộ đều đã được nhìn test trong lúc phát triển. Hàng c = 0.1 chọn trên test mà vẫn được in đậm và dùng để nói là kết quả "best reported".

Điểm mạnh được cả 5 người công nhận:
- Bài minh bạch hiếm thấy: Tab. knobs, nói rõ các quyết định đưa ra sau khi xem test, có báo cáo kết quả âm.
- Câu hỏi nghiên cứu đúng chỗ.
- Lập luận cho LOCO (ngoại suy sang lớp chưa thấy) chặt chẽ.
- R3 đã kiểm toán học: RSS, df, h_i = w_i q_i, LOO score và Prop. 1 đều đúng, và khớp với `spanclip/heads.py`.
- Baseline được chạy lại bằng code chính thức.

## 2. Phát hiện đồng thuận và đã kiểm chứng

| # | Mức | Vấn đề | Ai nêu | Kiểm chứng (phiên chính) |
|---|---|---|---|---|
| C1 | Critical | Hàng \method{} của Tab. tiny (84.21/81.24, 84.22/81.16, 84.41/81.02) là dòng `loco_m` **chỉ có head**: chưa có text expert, chưa có class weights, chưa có weighted GCV. Câu trong bài chỉ nhắc thiếu class weights và GCV, không nhắc thiếu text. Số 81.2 trong abstract lấy từ hàng này. | R1, EIC, DA | **Đúng.** REPORT.md:1736–1741 ("dòng `loco_m`"), :1505 ("h125 + text chưa chạy trên TinyImageNet"). Các số này trùng hàng "head only" T Inc10 của Tab. loco. Cấu hình đầy đủ: 84.86 / 81.50, 1 thứ tự lớp (REPORT:1777). |
| C2 | Critical | Tab. cifar: hàng in đậm "with first-task stopping rule" (90.45/85.75 …) là cấu hình **h125 cũ** (không text, không κ, không n_eff), không chỉ khác ở luật dừng. Hàng của cấu hình cuối chỉ có 1 thứ tự lớp ở 10 và 50 task. | R1, EIC, DA | **Đúng.** REPORT.md:1143–1148 (mục H.7/H.8, h125). |
| C3 | Critical | Bài vượt giới hạn trang IJCAI: chữ hết ở trang 6, Tab. 3–9 float sang trang 7–9 xen giữa References. Có nguy cơ bị desk reject. | EIC, R2, DA, R1 | **Đúng.** `pdftotext`: trang 7 bắt đầu bằng Tab. 3, trang 9 bằng Tab. 8. |
| C4 | Critical / Major | Không có bảng so sánh tiêu chí với giá trị cố định, tiêu chí ngây thơ và oracle (regret) cho λ, η, (β, a). Với một bài về model selection thì đây là phép thử chính. | DA, EIC, R2, R3 | **Đúng, bài không có bảng này.** REPORT có số liên quan: GCV 82.05 so với oracle 82.92 (P1.2); a theo LOO 80.85 so với a = 1 cố định 81.30 (PA.3b). Hai số này bất lợi cho luận điểm. |
| C5 | Major | Không có dataset held-out. CIFAR dùng để chỉnh s và c, ImageNet-R để quyết định κ và c = 0.1, TinyImageNet để bỏ luật dừng. Chỉ thử một backbone. | cả 5 | Đúng; bài tự ghi trong Limitations. |
| C6 | Major | Hàng c = 0.1* (chọn trên test) vẫn được in đậm hoặc gạch chân, và văn bản viết "at 20 tasks it is the best reported number". | cả 5 | Đúng (experiments.tex, đoạn ImageNet-R). |
| C7 | Major | Tab. imr, cột 20 task có **hai ô gạch chân** trong cùng một cột (DMNSP bản gốc và \method{} c = 0.01). | R1 | **Đúng**: trong source cả hai đều là `\second`. |
| C8 | Major | Tab. udrift: văn bản nói "7 of 8 predicted", nhưng bảng chỉ có 6 dấu sao. Ngoại lệ C-50 không có hàng u. Chiều ngược của ngưỡng sai ngay trong bảng: ImageNet-R c = 1 có u = 0.020 mà Last vẫn +1.28. Ngưỡng và U_MAX đặt từ chính các run này. | R1, EIC, R3, DA | Đúng theo bảng. |
| C9 | Major | Ở bản IJCAI, `\ifshort` ẩn đoạn VILA/TAP, là hai bài gần nhất với luận điểm "closed-form selection". Bảng vẫn dùng số của SeGP-CL/GR4CIL/DuLBE nhưng không có đoạn giới thiệu chúng. | EIC, R2 | **Đúng** (front.tex:70–76). |
| C10 | Major | So sánh với baseline không cân xứng: baseline chạy lại 1 thứ tự lớp, không có std. Bản port MG-CLIP cho TinyImageNet dùng hyper-parameter của CIFAR. Không có kiểm định thống kê; vài chênh lệch nằm trong nhiễu 0.2–0.4 Last. | R1, R2, DA, EIC | Đúng. |
| C11 | Major | Lợi thế phần lớn đến từ frozen head kiểu RanPAC (CIFAR 82.64 Last, đã hơn mọi baseline). "Chỉ giảm 2.5 điểm từ 10 lên 50 task" chủ yếu là tính chất của frozen head: adaptation chỉ +0.3 ở 50 task. Phép so "2.5 so với 5.4" đặt cạnh nhau 1 thứ tự lớp của ta và số trong paper DMNSP; DMNSP chạy lại chỉ mất 4.4. | DA, R2, R1 | Đúng theo Tab. cifar (79.43 − 75.01 = 4.42). |
| C12 | Major | Ablation (Tab. abl): khối frozen và khối adapted thêm thành phần theo thứ tự khác nhau, và dùng số thứ tự lớp khác nhau (1 so với 3). "Head only" ở Tab. abl (78.77) khác hẳn Tab. loco (81.90). | R1, R2 | Đúng theo bảng. Hai hàng là hai cấu hình khác nhau: Tab. abl không có class weights, Tab. loco là dòng h125 khác. Nhãn hiện gây hiểu nhầm. |
| C13 | Major | Weighted GCV / n_eff (R3, R2): (i) giả định q_i ≈ q có lẽ ngược chiều, vì hàng có trọng số lớn thường có q_i nhỏ; (ii) đối chứng yếu, vì so với Σw thay vì GCV chuẩn với n_rows trên √w-rows hay exact LOO (code đã có `loo_lambda`); (iii) "we show is required" là nói quá, vì TinyImageNet vẫn chọn grid minimum; (iv) lý do tốt hơn mà bài chưa nêu: GCV dùng Σw không bất biến theo thang κ, còn n_eff thì có. | R3, R2, DA | (i) là lập luận, chưa kiểm số. (iii) đúng theo `\todo`. |
| C14 | Major | Tập admissible: min(n_eff, n_rows) luôn bằng n_eff (Cauchy–Schwarz), nên phần min thừa. Code lại dùng `min(N, n_rows, n_eff)`, với N = Σw, lệch với công thức trong bài. ρ = 0.9 là thêm một knob nữa, chưa có trong Tab. knobs. | R3 | **Đúng**: n_eff ≤ n theo Cauchy–Schwarz. heads.py:115, 125 dùng `min(N, n_adm)`. |
| C15 | Major | Các tiêu chí chỉ "out-of-sample" theo hàng của task hiện tại, không theo lớp cũ. LOCO giữ lại một lớp mà backbone đã được train trên nó. (β, a) chọn bằng LOO trên ảnh lớp mới nên không phạt recency bias. Text logits dùng z của backbone vừa train trên chính các ảnh đó. | R3, EIC, DA | Lập luận. Cần một chẩn đoán offline: η và a do tiêu chí chọn so với oracle tính trên lớp cũ, và accuracy tách theo lớp cũ / lớp mới. |
| C16 | Major | Soft projection: Prop. 1 đúng nhưng chỉ là cực tiểu cho từng bước và từng factor, bỏ qua số hạng chéo ΔB·ΔA. "Valid under AdamW" là nói quá. Dạng α(S+αI)⁻¹ trùng với OWM; Adam-NSCL và SGP là các bài gần. Thiếu so sánh với hard projection, EWC/L2 và scale đẳng hướng cùng mức "Kept". | R3, R2 | Lập luận. Phần trích dẫn OWM/Adam-NSCL/SGP **chưa kiểm** (R2 đánh dấu [unverified]). |
| C17 | Major | LAION: bài viết "adaptation did not improve". REPORT PB.3/PB.4 cho thấy bản adapted **thua** frozen (CUB −6.1, ImageNet-R −0.8 Last), với cấu hình cũ. | DA | **Đúng** (REPORT PB.3, PB.4). Lưu ý: PB.3 có lỗi GCV và được đánh dấu "không dùng". PB.4 đã sửa lỗi đó nhưng vẫn thua trên CUB. |
| C18 | Major | LOCO chưa được so với SDC / SLDC / DMC-OT / DPCR (đang là `\todo`). Mô hình drift chỉ dịch mean, giữ nguyên Σ. Ở CIFAR 50 task, mỗi fold LOCO chỉ có 2 lớp. R²_LOCO trong code là uncentered và lấy min theo η, nhưng bài không định nghĩa. | R2, R3 | Đúng theo bài và lời R3 về code. |
| m1 | Minor | Bài không báo chi phí bộ nhớ và thời gian: rank-64 × 3840 cho mỗi lớp, Gram 10⁴×10⁴, S̄. Bài phân biệt mình với các bài concurrent vì chúng "lưu prototype", nhưng chính bài cũng lưu khoảng 250k số thực mỗi lớp. | EIC, R2, DA | – |
| m2 | Minor | Văn bản nói frozen head "82.8 bất kể số task" trong khi bảng ghi 82.64 ở 10 task. Ở CIFAR 50 task text làm giảm Last 0.5 (83.59 → 83.09), bài không nhắc. | R1, R2 | Đúng (REPORT:1734). |
| m3 | Minor | Ô C-50 "with rule" 89.55 / 83.53 trong Tab. gap không tìm thấy trong REPORT.md. | R1 | **Đúng**: chỉ có trong README của paper, cần truy lại log trên server. |
| m4 | Minor | Ký hiệu trùng nghĩa: B, r, s, a, c, d, V, Λ, T, e. Bản IJCAI thiếu các grid và định nghĩa d, R². "SPAN-CLIP" không được giải nghĩa. Bản IJCAI không có câu contributions. | R3, EIC | – |
| m5 | Minor | Abstract viết "improving over MG-CLIP and DMNSP" cho cả ImageNet-R, nhưng chênh Avg ở 10 task nằm trong 1 std. | EIC, DA | Đúng; văn bản có ghi điều này, abstract thì không. |
| m6 | Minor | FeCAM, SLCA, EWC có trong bib mà không được trích. Thiếu RanPAC/RAIL/SimpleCIL/EASE làm baseline cùng họ. | R2 | RAIL và DPCR R2 đã kiểm bằng web search; các mục khác [unverified]. |

## 3. Xử lý các vấn đề CRITICAL của Devil's Advocate

| DA | Nội dung | Kết luận |
|---|---|---|
| DA-1 | Thiếu bảng so sánh tiêu chí với oracle và giá trị cố định | **Xác nhận, CRITICAL.** Ba người khác cùng nêu (C4). |
| DA-2 | Không có benchmark held-out, chỉ một backbone | **Xác nhận.** Hạ xuống Major vì bài đã tự thừa nhận trong Limitations. Tuy vậy, đây vẫn là điều kiện để luận điểm đứng được (C5). |
| DA-3 | Báo cáo chọn lọc về LAION | **Xác nhận một phần, Major.** Bài có nói chiều của kết quả, nhưng diễn đạt nhẹ hơn thực tế ("did not improve" trong khi thực ra thua). Bản IJCAI không nhắc CUB/Aircraft/Cars. Sửa bằng cách viết đúng và đưa số vào; các run là cấu hình cũ (C17). |
| DA-4 | Bài chưa xong, các hàng không cùng cấu hình | **Xác nhận, CRITICAL.** Phiên chính đã kiểm lại (C1, C2). |

## 4. Lộ trình sửa

### A. Sửa được ngay, không cần chạy thêm

> **Trạng thái 04/12, 13:30: đã sửa A1–A10**, chi tiết trong `README.md`, mục 04/12 13:30.
> - Còn lại: giải nghĩa tên SPAN-CLIP; đối chiếu số trang / DOI của Adam-NSCL.
> - Ô 89.55 / 83.53 đã truy được: `pa-cifar-final-gap-i2`, hàng `loco_m`.
> - "7/8" trong REPORT tính thêm dự đoán u của TinyImageNet. Bài giờ liệt kê 7 dự đoán ΔLast, khớp 6.

1. **Tab. tiny / abstract:** ghi đúng hàng này là head-only, chưa có text, κ hay n_eff. Hoặc tạm thay bằng 84.86 / 81.50 (Inc10, 1 thứ tự lớp, đánh dấu ¹) và sửa 81.2 trong abstract. (C1)
2. **Tab. cifar:** chuyển hàng "with stopping rule" sang Tab. gap và gọi đúng tên của nó (cấu hình h125 cũ). Chỉ in đậm / gạch chân trong nhóm so sánh được. (C2, C10)
3. **Tab. imr:** bỏ in đậm / gạch chân ở hàng c = 0.1*, bỏ câu "best reported number", sửa lỗi hai ô gạch chân trong cột 20 task. Nên chuyển hàng này sang Tab. proj. (C6, C7)
4. **Tab. udrift:** liệt kê đủ 8 dự đoán (nội dung, khoảng dự đoán, thời điểm ghi, kết quả), thêm hàng u cho C-50 và cột d. Nêu rõ phản ví dụ R / c = 1. Chuyển ngưỡng thành giả thuyết. (C8)
5. **Abstract / Intro:** thay "2.5 so với 5.4" bằng phép so trên cùng split (DMNSP chạy lại: 4.4). Gán độ bền theo số task cho frozen head. ImageNet-R: "on par or better". (C11, m5)
6. **Related work bản IJCAI:** đưa lại 2–3 câu về VILA/TAP và các bài concurrent; thêm OWM / Adam-NSCL sau khi kiểm nguồn. (C9, C16)
7. **Method:**
   - Bỏ phần min thừa, hoặc sửa công thức cho khớp code. Đưa ρ và các grid vào Tab. knobs. (C14)
   - Viết lại lập luận về n_eff theo hướng bất biến theo thang κ; hạ "we show is required" xuống. (C13)
   - Nói chính xác Prop. 1 là cực tiểu cho từng bước và từng factor. (C16)
   - Định nghĩa d và R²_LOCO.
8. **LAION:** viết đúng là "adapted thua frozen trên CUB/ImageNet-R (cấu hình cũ)". (C17)
9. **Trang:** cắt hoặc gộp Tab. loco, proj, udrift; bỏ LwF-VR/ZSCL khỏi bảng chính; thu gọn §gaprule, sao cho toàn bộ nội dung nằm trong 7 trang. (C3)
10. Ký hiệu, giải nghĩa tên, một câu contributions, sửa câu "82.8 bất kể số task", truy nguồn ô 89.55/83.53. (m2–m4)

### B. Cần chạy thêm (xếp theo mức quan trọng với luận điểm)
1. **Bảng regret** trên 3 bộ dữ liệu, cho λ, η, (β, a): tiêu chí, giá trị cố định, tiêu chí ngây thơ (GCV n_rows / exact LOO / leave-one-sample-out) và oracle. Đây là phép thử trực tiếp cho luận điểm. (C4, C13)
2. **Cấu hình cuối với 3 thứ tự lớp:** CIFAR 10/50, TinyImageNet Inc20/10/5. (C1, C2)
3. **Ít nhất một dataset held-out** với cấu hình đóng băng, ví dụ CUB hoặc Aircraft trên OpenAI weights. (C5)
4. **R2 (c theo từng task):** nếu đạt tiêu chí giữ lại, kiểm thêm trên thứ tự lớp chưa dùng. (C6, C8)
5. **LOCO so với SDC/SLDC/DMC-OT** trong cùng pipeline. (C18)
6. **Chẩn đoán out-of-sample trên lớp cũ:** η và a do tiêu chí chọn so với oracle tính trên lớp cũ; accuracy tách theo lớp cũ / lớp mới. (C15)
7. Baseline 3 thứ tự lớp; bảng bộ nhớ và thời gian. (C10, m1)

## 5. Định vị lại bài (EIC và DA cùng gợi ý)
Nếu R2 và bảng regret không đổi được bức tranh, nên chuyển framing của bài:
- **Từ:** "phương pháp SOTA với tiêu chí đóng".
- **Sang:** "những knob nào trong exemplar-free CIL trên CLIP chọn được bằng tiêu chí đóng, và những knob nào thì không".

Khi đó kết quả âm (s, c), phát hiện về unpredictable drift và bảng regret chính là đóng góp, và tiêu đề / abstract cần đổi theo.
