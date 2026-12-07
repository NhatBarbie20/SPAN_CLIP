# Citation Audit Report: bản ICML (`icml2027/main.pdf`), 04/12/2026

*Chế độ citation-check (ARS academic-paper). Nguồn kiểm: `shared/*.tex`, `shared/refs.bib`, log BibTeX/LaTeX của cả hai bản.*

**Về kiểu trích dẫn:**
- Bài dùng natbib author-year với `icml2026.bst`. Đây không phải APA 7, và định dạng mục tham khảo do file `.bst` sinh ra.
- Vì vậy báo cáo này **chỉ liệt kê phát hiện**: không sửa file, không có Corrected Reference List.
- Một số bước kiểm của bộ công cụ viết cho APA 7. Phát hiện nào thuần về định dạng thì phải đối chiếu lại với hướng dẫn của ICML trước khi sửa.

**Về cách tra cứu:**
- Thông tin xuất bản được tra trên arXiv, Crossref/doi.org, proceedings NeurIPS, PMLR, AAAI OJS, iclr.cc / icml.cc, mlanthology.
- Không mở được: trang CVF open access (lỗi 403), IEEE Xplore và OpenReview. Riêng record OpenReview của GPM không đọc trực tiếp được.

> **Trạng thái 04/12, 11:30: ĐÃ SỬA.**
> - Mọi mục A1–A5 và C10–C30 đã áp vào `shared/refs.bib`; mục 5 được trích dẫn ở đoạn Baselines.
> - Các câu B6–B9 đã đối chiếu với toàn văn bài gốc và sửa trong `front.tex`: VILA chỉ chọn λ bằng LOO ở task đầu; ADC không dùng trọng số kernel; SSIAT và DMC-OT lấy regulariser từ thống kê dữ liệu.
> - Build lại sạch.
> - Chưa làm: kiểm tra Retraction Watch; số tập / trang TCSVT của SeGP-CL.

## Tóm tắt

| Chỉ số | Số |
|---|---|
| Lệnh trích dẫn trong văn bản | 38 (34 khoá khác nhau) |
| Mục trong `refs.bib` / được in ra | 40 / 34 |
| Trích dẫn không có mục tham khảo | 0 |
| Mục tham khảo không được trích dẫn | 0 (6 mục thừa trong `.bib` không bị in: goswami2023fecam, zhang2023slca, sun2026pace, rebuffi2017icarl, kirkpatrick2017ewc, wang2022l2p) |
| Lỗi nội dung (tên bài / tác giả sai, mục giữ chỗ) | **4 mục** (sldc2025, dmcot2025, vila2026, luo2026keeplora) |
| Phương pháp có số trong bảng nhưng không có trích dẫn | **4** (LwF-VR, MagMax, GPM, TRGP) |
| Thiếu DOI (dù nguồn có DOI) | 18 |
| Nguồn trong 5 năm gần đây (2022–2026) | 25 / 34 = 74% |
| Tỉ lệ tự trích dẫn | không xác định (bài đang ẩn danh) |
| Kiểm tra rút bài (Retraction Watch) | chưa làm |

Cả hai bản build sạch: BibTeX không cảnh báo, LaTeX không có trích dẫn chưa định nghĩa.

## Items Flagged for Review

### A. Lỗi nội dung: phải sửa trước khi nộp

| # | Vị trí | Vấn đề | Đề xuất (đã đối chiếu nguồn) |
|---|---|---|---|
| 1 | `sldc2025` (front.tex:87, Related work) | Mục giữ chỗ: tên bài và tác giả là chữ tạm "SLDC authors". | Rao, Xu, Li, Zhao, Liu, Ha, Alippi, "Compensating Distribution Drifts in Class-incremental Learning of Pre-trained Vision Transformers", arXiv:2511.09926. Ghi chú arXiv nói đã được nhận ở AAAI 2026; chưa kiểm trong kỷ yếu. **Bài này dùng ViT tiền huấn luyện, không dùng CLIP.** Câu trong bài chỉ xếp SLDC vào nhóm bù drift, nên vẫn đúng. |
| 2 | `dmcot2025` (front.tex:87) | Mục giữ chỗ. | Chen, Xu, Goldblum, Dong, Wu, "Preserving Cross-Modal Consistency for CLIP-based Class-Incremental Learning", arXiv:2511.10974 (2025). Phương pháp chính tên là **DMC**; DMC-OT là biến thể dùng optimal transport. Nếu bài so với DMC-OT thì giữ tên đó và nói rõ đây là một biến thể. |
| 3 | `vila2026` (front.tex:75) | Mục giữ chỗ. | Zhao, Zhang, Yu, Zou, Tsang, "Advancing Analytic Class-Incremental Learning through Vision-Language Calibration", ICML 2026, arXiv:2602.13670 (repo byzhaoAI/VILA). Đây là ứng viên duy nhất tìm được. |
| 4 | `luo2026keeplora` (front.tex:93) | **Sai thứ tự tác giả:** hai tác giả cuối bị đảo. | Luo, Zhou, Zhang, Wan, **Wei, Tong**, **Zhang, Min-Ling** (arXiv:2601.19659; trang poster ICLR 2026). |
| 5 | Bảng `tab:cifar`, `tab:imr`, `tab:tiny` (experiments.tex:52–58, 91–95, 126–130) | Bảng có số của LwF-VR, MagMax, Adapter + GPM, Adapter + TRGP nhưng không trích dẫn bài gốc. | Thêm mục tham khảo và `\citep` ở cột tên phương pháp hoặc ở chú thích bảng. Thông tin: Ding et al. 2022, arXiv:2207.09248 (LwF-VR); Marczak et al., ECCV 2024, doi 10.1007/978-3-031-73013-9_22 (MagMax); Saha, Garg, Roy, ICLR 2021 (GPM); Lin, Yang, Fan, Zhang, ICLR 2022 (TRGP). |

### B. Câu trong bài mô tả nguồn: chưa đối chiếu với nội dung bài gốc

Các câu dưới đây nêu cách làm của bài khác. Đợt kiểm này chỉ xác nhận thông tin xuất bản, **chưa đọc nội dung** các bài đó.

| # | Vị trí | Câu cần kiểm |
|---|---|---|
| 6 | front.tex:75 | "VILA selects the ridge parameter by leave-one-out". Mục tham khảo vừa đổi sang bài thật, nên câu này phải đọc lại theo bài VILA (bài dùng nhánh ViT thích nghi cộng CLIP đóng băng, head giải tích). |
| 7 | front.tex:87–88 | "SLDC and DMC-OT fit a linear or optimal-transport map and transform means and covariances". Câu này viết khi hai mục còn là chỗ giữ, nên phải kiểm theo hai bài thật. |
| 8 | front.tex:93 | "KeepLoRA initialises LoRA from projected gradients". Cần đối chiếu với bài KeepLoRA (residual gradient adaptation). |
| 9 | front.tex:85–87 | "ADC and SSIAT follow the same idea" (như SDC). Nên kiểm nhanh. |

### C. Thiếu thông tin (DOI, trang, mã arXiv)

| # | Mục | Cần thêm |
|---|---|---|
| 10 | huang2025mgclip | pp. 3777–3786; doi 10.1109/ICCV51701.2025.00360; arXiv:2507.09118 |
| 11 | kang2025dmnsp | pp. 2077–2086; doi 10.1109/ICCV51701.2025.00201 |
| 12 | zheng2023zscl | pp. 19068–19079; doi 10.1109/ICCV51070.2023.01752. Bỏ `note={VERIFY…}` vì tác giả đã khớp |
| 13 | yu2024moe | pp. 23219–23230; doi 10.1109/CVPR52733.2024.02191. Bỏ note VERIFY |
| 14 | zhuang2022acil | NeurIPS 35, pp. 11602–11614; doi 10.52202/068431-0843. Bỏ note VERIFY |
| 15 | yu2020sdc | pp. 6980–6989; doi 10.1109/CVPR42600.2020.00701. Bỏ note VERIFY |
| 16 | goswami2024adc | pp. 28525–28534; doi 10.1109/CVPR52733.2024.02695. Bỏ note VERIFY |
| 17 | tan2024ssiat | pp. 23252–23262; doi 10.1109/CVPR52733.2024.02194. Bỏ note VERIFY |
| 18 | zhou2025proof | vol. 47(6), pp. 4489–4504; doi 10.1109/TPAMI.2025.3540889. Tên bài in hoa "Without". Bỏ note VERIFY |
| 19 | huang2024rapf | LNCS, pp. 214–231; doi 10.1007/978-3-031-72949-2_13 |
| 20 | liang2024inflora | pp. 23638–23647; doi 10.1109/CVPR52733.2024.02231 |
| 21 | liang2022gap | NeurIPS 35, pp. 17612–17625; doi 10.52202/068431-1280. Kỷ yếu ghi tác giả đầu là "Liang, Victor Weixin"; tuỳ chọn |
| 22 | mcdonnell2023ranpac | NeurIPS 36, pp. 12022–12053; doi 10.52202/075280-0526. Tên "Parvaneh" trong `.bib` đúng; arXiv viết sai thành "Parveneh" |
| 23 | golub1979gcv / allen1974press / hinton2002poe | doi 10.1080/00401706.1979.10489751 / 10.1080/00401706.1974.10489157 / 10.1162/089976602760128018 |
| 24 | hendrycks2021imagenetr | pp. 8320–8329; doi 10.1109/ICCV48922.2021.00823 |
| 25 | radford2021clip | PMLR vol. 139, pp. 8748–8763 (không có DOI) |
| 26 | li2026bofa | AAAI 40(27), pp. 22967–22975; doi 10.1609/aaai.v40i27.39461 |
| 27 | sun2026c3box | Thiếu mã arXiv: arXiv:2601.20852 |
| 28 | xie2026area / segpcl2026 | arXiv:2605.28809 / arXiv:2603.12055. SeGP-CL chưa có số tập và trang TCSVT |
| 29 | hu2026vis | Tên bài trên arXiv viết "CLIP-based" (b thường). Mã arXiv 2609.37888 là thật |
| 30 | kish1965 | Có thể thêm `address={New York}` |

**Đã khớp nguồn, không cần sửa:** tap2026, gr4cil2026, dulbe2026.
- tap2026: trang abs arXiv ghi "and 7 other authors", nhưng API liệt kê đúng 7 tác giả như trong `.bib`. Nên kiểm lại trên PDF.
- hu2022lora, krizhevsky2009cifar, le2015tiny: không tra online trong đợt này. Thông tin khớp bản ghi quen thuộc của ba bài này.

### D. Không phải lỗi

- 6 mục thừa trong `refs.bib` không gây lỗi vì BibTeX chỉ in mục được trích dẫn. Có thể xoá cho gọn.
- 9 / 34 nguồn cũ hơn 5 năm. Đều là bài nền (GCV, PRESS, Kish, PoE, CLIP, SDC, bộ dữ liệu), nên chấp nhận được.

## Reference List (unchanged; see Items Flagged for Review)

Chưa sửa `shared/refs.bib`. BibTeX đầy đủ đã đối chiếu nguồn cho mọi mục ở A và C nằm trong biên bản tra cứu của phiên làm việc này; sẽ áp vào khi người dùng yêu cầu.
