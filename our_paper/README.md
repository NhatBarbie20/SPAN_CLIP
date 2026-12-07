# our_paper: bản nháp paper SPAN-CLIP

*Tạo ngày 03/12/2026. Số liệu lấy từ REPORT.md và RESULTS_TABLE.md tại thời điểm đó.*

Hai bản dùng chung một nội dung; chỉ khác file `main.tex` và style.

| Thư mục | Nội dung |
|---|---|
| `shared/` | Toàn bộ nội dung: `abstract`, `front` (mở đầu + related work), `method`, `experiments`, `back` (kết luận), `appendix`, `macros`, `refs.bib` |
| `icml2027/` | `main.tex` theo template ICML + `main.pdf` (9 trang: nội dung chính khoảng 6 trang, rồi tài liệu tham khảo và phụ lục) |
| `ijcai2027/` | `main.tex` theo template IJCAI-27 + `main.pdf` (7 trang, gồm cả tài liệu tham khảo) |

## Về template
- **IJCAI-27:** dùng bộ chính thức `ijcai27.sty` + `named.bst` (tải từ ijcai.org ngày 03/12/2026). Giới hạn main track: 7 trang + tối đa 2 trang tài liệu tham khảo.
- **ICML 2027:** style 2027 **chưa phát hành** tại ngày tạo (đường dẫn `ICML2027/Styles/icml2027.zip` trả 404). Bản này dùng bộ **ICML 2026** (`icml2026.sty`, `icml2026.bst`). Khi có `icml2027.sty`: chép vào `icml2027/`, đổi dòng `\usepackage{icml2026}` và `\bibliographystyle{icml2026}` trong `main.tex`.

## Biên dịch
```
cd icml2027   (hoặc ijcai2027)
pdflatex main && bibtex main && pdflatex main && pdflatex main
```
Hoặc `latexmk -pdf main`.

## Hình
- `shared/fig_pipeline.tex`: sơ đồ pipeline (Hình 1), vẽ bằng TikZ ngay trong LaTeX, không cần công cụ ngoài. Màu: xanh dương = học bằng SGD, xanh lá = dạng đóng, xám = đóng băng, cam = siêu tham số chọn từ dữ liệu train. Sửa trực tiếp trong file; hai bản `main.tex` đều đã nạp `tikz`.

## Cơ chế dùng chung
- `\ifshort`: `true` ở bản IJCAI (bỏ đoạn "Contributions" và đoạn về preprint 2026 trong related work; không có phụ lục), `false` ở bản ICML.
- Trích dẫn viết kiểu natbib (`\citep`, `\citet`); bản IJCAI ánh xạ sang `\cite` và `\citeauthor~\shortcite`.
- `\todo{...}` in chữ đỏ những việc phải làm trước khi nộp. Đặt `\draftfalse` trong `shared/macros.tex` để ẩn.
- Tên phương pháp đổi một chỗ: `\method` trong `shared/macros.tex`.

## Ký hiệu nguồn số liệu trong bảng
- † số từ paper gốc; ‡ ta chạy lại code gốc (1 thứ tự lớp); § bài đồng thời 2026 (đã kiểm số 03/12, điều kiện khác ta); ¹ số của ta với 1 thứ tự lớp.

- Ngày 03/12 đã điền thêm baseline in trong bảng của paper DMNSP (Bảng 1, 2, 6) và MG-CLIP (Bảng 1, 13): LwF-VR, MagMax, Adapter + GPM, Adapter + TRGP. Bảng đầy đủ hơn (kể cả phương pháp có replay) nằm trong `RESULTS_TABLE.md`.

## Nhật ký cập nhật
- **03/12, 23:45:**
  - Thêm phụ lục C "Variants That Did Not Help" (`app:negative`, chỉ bản ICML), gồm S2.2, S2.1 và phần text giàu hơn (S3), kèm bảng `tab:negative`.
  - Mục Limitations ghi kết quả âm của việc chọn s tự động.
  - Đoạn ImageNet-R so với các bài 2026 đã kiểm.
  - Đoạn TinyImageNet thêm số của cấu hình đầy đủ (84.86 / 81.50, 1 thứ tự lớp).
  - Kết quả R1 (nới phép chiếu, c = 0.1 hoặc 1) để ở dạng `\todo`, chưa vào bảng cho tới khi xác nhận trên ImageNet-R 20 task, CIFAR và TinyImageNet.
  - ICML 11 trang, IJCAI 8 trang.

- **04/12, 00:45:** thêm bảng `tab:proj` (độ mạnh phép chiếu c ∈ {0.01, 0.1, 1} trên ImageNet-R 10 và 20 task, 1 thứ tự lớp) và đoạn "Projection strength" ở phần Ablations. Bảng chính chưa đổi, vì cần (1) kết quả CIFAR / TinyImageNet để chốt một c chung, (2) 3 thứ tự lớp. ICML 12 trang, IJCAI 8 trang.

- **04/12, 09:30:**
  - Bảng 3 (`tab:imr`) thêm hàng "\method{}, c = 0.1*" (3 thứ tự lớp): 88.57 / 84.74 (10 task), 88.59 / 84.00 (20 task). Dấu * ghi rõ c chọn sau khi xem test của ImageNet-R. Đánh dấu đậm / gạch chân đã chỉnh lại.
  - Thêm bảng `tab:udrift` (drift không đoán được u theo bộ và c, kèm ΔLast; dấu * là dự đoán đặt trước) và đoạn "Unpredictable drift".
  - Limitations ghi rõ hàng c = 0.1 không phải cấu hình không dùng test.
  - ICML 12 trang; **IJCAI 9 trang (vượt giới hạn 7 + 2 tham khảo nếu phần nội dung > 7)**, phải cắt khi chốt.

- **04/12, 11:30 (sửa trích dẫn theo `CITATION_AUDIT.md`):**
  - `refs.bib`: 28 mục sửa hoặc bổ sung theo nguồn đã đối chiếu.
    - SLDC, DMC-OT, VILA thay mục giữ chỗ bằng bài thật.
    - Sửa thứ tự tác giả của KeepLoRA.
    - Thêm DOI, số trang, mã arXiv.
  - Thêm 4 mục mới (LwF-VR, MagMax, GPM, TRGP) và trích dẫn chúng ở đoạn Baselines. Bản sao lưu: `shared/refs.bib.bak-20261204`.
  - Related work: sửa câu về VILA (LOO chỉ ở task đầu), SDC / SSIAT / ADC, SLDC / DMC-OT, KeepLoRA theo nội dung bài gốc.
  - Câu "tất cả đều cố định siêu tham số" sai với SSIAT và DMC-OT. Đã đổi thành "không bài nào chọn regularisation của mô hình drift bằng tiêu chí ngoại suy sang lớp chưa thấy".
  - Build: ICML 12 trang, IJCAI 9 trang; 0 cảnh báo BibTeX, 0 overfull, 0 undefined.

- **04/12, 13:30 (sửa nhóm A theo `REVIEW_IJCAI2027.md`):**
  - **Bảng TinyImageNet:** hàng cũ đổi tên thành "\method{}, head only" (không text, không κ, không n_eff). Thêm hàng cấu hình đầy đủ Inc10 84.86 / 81.50 (1 thứ tự lớp). Abstract đổi 81.2 thành 81.5.
  - **Bảng CIFAR:** bỏ hàng "with stopping rule". Hàng đó là cấu hình h125 cũ; số của nó giờ chỉ còn trong văn bản của bản ICML. Đánh dấu đậm / gạch chân xếp lại.
  - **Bảng ImageNet-R:** hàng c = 0.1* không còn được xếp hạng; bỏ câu "best reported number"; sửa lỗi hai ô gạch chân ở cột 20 task.
  - **Bảng udrift:**
    - Đổi ký hiệu u thành ν, và d thành Δ_rel (u đã dùng cho features).
    - Thêm hàng R 20 task và hàng ν của C 50 task.
    - Văn bản liệt kê đủ **7 dự đoán về ΔLast** (6 khớp, 1 trượt), thay cho "7/8". Con số "7/8" trong REPORT tính thêm dự đoán u của TinyImageNet.
    - Nêu rõ phản ví dụ R c = 1 và nói đây là bằng chứng, chưa phải kiểm chứng.
  - **Abstract / Intro / Conclusion:**
    - Phép so "2.5 so với 5.4" đổi thành so với 4.4 của DMNSP chạy lại trên cùng thứ tự lớp.
    - Gán độ bền theo số task cho frozen head.
    - ImageNet-R ghi là "on par or better".
    - Nói rõ c và s là hai knob lớn nhất và vẫn chỉnh tay.
  - **Related work:** đưa VILA / TAP / các bài concurrent vào cả bản IJCAI. Thêm OWM và Adam-NSCL: projector của soft projection không mới. Hai mục bib này **chưa đối chiếu số trang / DOI của Adam-NSCL**.
  - **Method:**
    - Lập luận cho n_eff đổi sang tính bất biến theo thang trọng số (phần chứng minh chính xác); q_i ≈ q chỉ còn là heuristic.
    - Tập admissible sửa thành min(n_eff, Σw) cho khớp code.
    - Nói rõ Prop. 1 là tối ưu theo từng bước và từng factor.
    - Định nghĩa R²_LOCO (khớp `heads.py:514`) và nói LOCO chỉ là proxy cho lỗi trên lớp cũ.
    - Ký hiệu: hạng hiệp phương sai thành r_Σ, ma trận drift B thành D, pre-activation a_j thành ξ_j.
    - Tab. knobs thêm ρ, các grid, và ghi rõ κ được thêm sau khi xem test ImageNet-R.
  - **Experiments / Limitations:**
    - Caption nói rõ cấu hình của từng nhóm hàng ở Tab. loco, Tab. abl, Tab. gap.
    - Ghi các grid; thêm `\todo` cho bảng regret.
    - Limitations viết gọn lại, thêm mục Cost.
    - LAION: ghi đúng là adapted **thua** frozen (CUB −6.1).
  - **Ô 89.55 / 83.53 (Tab. gap):** đã truy nguồn. Đó là hàng `loco_m` của job `pa-cifar-final-gap-i2` trên server (luật không kích hoạt, 45/45 bước).
  - **Trang IJCAI:**
    - Bỏ LwF-VR / ZSCL, Tab. loco / proj / gap, Algorithm 1 và phần stopping rule dài; chúng chỉ còn ở bản ICML qua `\ifshort`.
    - Thêm `\FloatBarrier` trước References.
    - Khi `\draftfalse`, nội dung **vừa 7 trang**, References ở trang 8–9. Bản xem trước đã ẩn `\todo`: `ijcai2027/main_submission_preview.pdf`.
    - Bản nháp có `\todo` dài 9 trang.
  - **Build:** IJCAI 9 trang, ICML 13 trang; 0 lỗi, 0 overfull, 0 undefined, BibTeX 0 cảnh báo.
  - **Chưa làm:** giải nghĩa tên "SPAN-CLIP" (cần tác giả chọn).

## Việc phải làm trước khi nộp (đều đã đánh dấu `\todo` trong bài)
1. (Xong 03/12) Đã kiểm mọi số § (SeGP-CL, GR4CIL, DuLBE, TAP) với paper gốc; các số đều khớp. Ký hiệu § giờ nghĩa là "bài đồng thời 2026, điều kiện khác"; đã thêm hàng SeGP-CL bản chỉ CLIP và đoạn nói rõ khác biệt. refs.bib đã điền tên bài và tác giả thật cho 4 bài này.
2. Chạy đủ 3 thứ tự lớp cho cấu hình cuối trên CIFAR-100 (10 / 50 task; 20 task đã đủ ngày 03/12) và TinyImageNet Inc5.
3. Chạy lại TinyImageNet với cấu hình cuối đầy đủ (có trọng số lớp và GCV theo cỡ mẫu hiệu dụng).
4. (Xong 03/12) Ô CIFAR 50 task có luật dừng sớm ở Bảng 7 đã điền: 89.55 / 83.53.
5. So sánh LOCO với các bộ bù drift siêu tham số cố định (SDC, SLDC, DMC-OT) trong cùng pipeline, với cấu hình cuối, kể cả ở s = 1.
6. Tìm nguyên nhân GCV vẫn chọn λ nhỏ nhất ở vài task đầu trên TinyImageNet.
7. Thay hệ số co s = 0.5 bằng tiêu chí tự chọn (thí nghiệm S2.2 đang chạy); nếu được thì viết thêm mục phương pháp.
8. Xác nhận cấu hình cuối trên bộ dữ liệu chưa dùng khi phát triển; chạy lại giao thức LAION.
9. Baseline chạy lại đủ 3 thứ tự lớp; accuracy trung bình theo lớp trên ImageNet-R.
10. `shared/refs.bib`: các mục có `note = {VERIFY ...}` chưa đối chiếu tác giả / tên bài với nguồn gốc. Riêng SLDC, DMC-OT, VILA đang để **tên bài và tác giả giữ chỗ**, phải điền thật.
11. Tên tác giả, đơn vị: đang để ẩn danh.

## Điều bản nháp nói thẳng (không nên xoá khi chỉnh sửa)
- Phần lớn điểm số đến từ thành phần đã có (head giải tích, text, cân bằng lớp).
- LOCO chỉ có tác dụng rõ trên CIFAR-100 (khoảng +1 điểm Last) khi đã co cập nhật.
- Các nút s, c, κ, hạng hiệp phương sai vẫn chỉnh tay; CIFAR-100 là bộ phát triển.
- Luật dừng sớm ở task đầu bị bỏ sau khi xem test của TinyImageNet.
