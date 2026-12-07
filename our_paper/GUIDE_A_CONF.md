# Viết SPAN-CLIP cho đạt tiêu chí hội nghị hạng A (IJCAI 2027)

*06/12/2026. Bản tóm tắt nhanh (ARS deep-research, chế độ quick). Đối chiếu với bản VI hiện tại (`ijcai2027_vi/`) và review mô phỏng ngày 04/12 (`REVIEW_IJCAI2027.md`).*

## 1. Reviewer chấm theo tiêu chí gì

| Tiêu chí | IJCAI (chính sách review) | NeurIPS / ICML (diễn giải thêm) | Câu reviewer sẽ tự hỏi về bài ta |
|---|---|---|---|
| Mới (novelty / originality) | Độ mới, tính nguyên bản của ý tưởng | NeurIPS: một đánh giá mang lại hiểu biết mới về phương pháp có sẵn cũng được tính là nguyên bản | Có khác RanPAC + LoRA + PoE không? |
| Đúng (correctness / soundness) | Tính đúng đắn | ICML: mỗi claim phải có bằng chứng rõ ràng, thuyết phục; soundness chấm tách khỏi mức độ ảnh hưởng | Mỗi câu trong abstract có bảng hay số nào đỡ không? |
| Ý nghĩa (significance / impact) | Ý nghĩa của kết quả, tác động tiềm năng | NeurIPS: ý tưởng đơn giản, dễ áp dụng có thể đặc biệt có giá trị | Người khác có dùng tiêu chí đóng này không? |
| Rõ ràng (clarity / presentation) | Độ rõ, chất lượng trình bày | NeurIPS: chuyên gia đọc xong phải tái lập được kết quả | Tách được phần do tiêu chí chọn và phần chỉnh tay không? |
| Tái lập (reproducibility) | Có checklist riêng: số giá trị đã thử và khoảng thử của mỗi tham số, **tiêu chí chọn giá trị cuối**, cách đặt seed, độ dao động, hạ tầng tính toán | Như IJCAI | Giá trị c nào được chọn bằng test? |

Lưu ý thêm:
- IJCAI review double-blind, mỗi bài ít nhất 3 review. Không bắt buộc nộp code, nhưng reviewer phải tin rằng kết quả tái lập được.
- IJCAI không có vòng sửa bài. Một lỗi nặng là đủ bị loại, nên mọi lỗi hình thức (vượt trang, bảng rơi sau References) phải sạch.

## 2. Bài CIL / CLIP thường bị loại vì đâu

1. **Chỉnh siêu tham số trên test.** Cha & Cho (2024) cho thấy phần lớn bài class-IL chỉnh siêu tham số và báo cáo trên cùng dữ liệu, và không đạt lại số đã công bố khi chỉnh trên một bộ rồi đánh giá trên bộ khác. Đây vừa là **rủi ro lớn nhất** của bài ta (hàng c\* chọn theo test), vừa là **động cơ mạnh nhất** cho luận điểm của bài (chọn tham số không cần tập kiểm định).
2. **So sánh không cùng điều kiện:** khác mô hình tiền huấn luyện (OpenAI hay LAION), khác ngân sách bộ nhớ. Một khảo sát class-IL nêu rằng giao thức thường bỏ qua bộ nhớ, dẫn tới so sánh thiên lệch. Một nghiên cứu khác cho thấy chọn mô hình tiền huấn luyện có thể đổi thứ hạng các phương pháp.
3. **Chỉ 1 thứ tự lớp, không có độ lệch chuẩn**, và chênh lệch nằm trong nhiễu.
4. **"Ghép A + B + C":** đóng góp trông như cộng dồn kỹ thuật. Mức tăng chủ yếu đến từ một thành phần đã biết (ở bài ta: head đóng băng kiểu RanPAC).
5. **Thiếu baseline cùng họ hoặc mới nhất** (RanPAC / RAIL / SimpleCIL, ENGINE, BoFA, các bài 2026).
6. **Luận điểm trong abstract mạnh hơn bằng chứng.**

## 3. Bài hiện tại đứng ở đâu

**Điểm mạnh (giữ và nhấn mạnh):**
- Câu hỏi nghiên cứu đúng chỗ đau của lĩnh vực: không có validation thì chọn tham số thế nào.
- Bài minh bạch: Tab. knobs, ghi rõ quyết định nào đưa ra sau khi xem test, có kết quả âm.
- Đã sửa nhiều điểm trong review 04/12:
  - Cấu hình đầy đủ có 3 thứ tự lớp ở mọi ô của bảng chính.
  - Có CUB-200 làm bộ held-out.
  - Đã chạy bảng regret và so sánh LOCO với SDC / SLDC / DMC-OT (REPORT B1).
  - Đã chạy lại DMNSP / MG-CLIP và 4 baseline bằng C3Box.
- Với cấu hình thống nhất (c = 0.01), ta vượt mọi baseline chạy lại trên mọi ô đã có số.

**Khoảng trống còn lại, xếp theo mức ảnh hưởng tới quyết định accept:**

| # | Khoảng trống | Vì sao reviewer bắt lỗi | Việc cần làm | Cần chạy thêm? |
|---|---|---|---|---|
| G1 | Hàng c\* chọn theo test, lại được in đậm (ImageNet-R Last 84.94 cao nhất bảng) | Mâu thuẫn trực tiếp với luận điểm "không dùng test". Đúng lỗi Cha & Cho chỉ ra | Bản nộp (EN): mọi so sánh và claim dựa trên hàng c = 0.01. Hàng c\* đưa vào một khối riêng tên "oracle c (chọn trên test)" và **không xếp hạng**. Bản VI có thể giữ quy ước in đậm hiện tại để bạn đọc | Không |
| G2 | Bảng regret chỉ được tóm bằng lời (§GCV có trọng số) | Đây là phép thử trực tiếp của luận điểm (review 04/12, C4 Critical) | Đưa bảng regret của REPORT B1 vào bài chính: tiêu chí, phương án ngây thơ, cố định tốt nhất, oracle cho λ, η, (β, a). Nói thẳng điểm yếu: LOO cho (β, a) mất 0.4 Last trên CIFAR / Tiny | Không (số đã có) |
| G3 | Hai tham số mạnh nhất (c, s) vẫn chỉnh tay | Reviewer hỏi "tiêu chí chỉ chọn được những gì không quan trọng?" | Chọn một trong hai cách đóng khung: **(a)** bài đánh giá "tiêu chí đóng đi được tới đâu", với kết quả âm là phát hiện (NeurIPS coi đây là đóng góp hợp lệ); **(b)** biến luật ngân sách ν thành bộ chọn c tự động và báo cáo như phương pháp chính. (a) an toàn và khớp số hiện có | (b) cần thêm 3 thứ tự |
| G4 | Baseline chỉ 1 thứ tự lớp, ta 3 thứ tự | Tiêu chí ICML "claims & evidence"; review 04/12, C10 | Chạy 3 thứ tự cho 2–3 baseline mạnh nhất (MG-CLIP, DMNSP, BoFA) ít nhất ở 10 tác vụ; báo cáo std. Hoặc kiểm định ghép cặp trên thứ tự seed1993 | Có, khoảng 10–15 job |
| G5 | Phần lớn mức lợi đến từ head đóng băng | Rủi ro "A + B + C"; review 04/12, C11 | Gọi tên thẳng: Frozen = head kiểu RanPAC. Thêm RanPAC (hoặc RAIL) làm baseline. Nói rõ đóng góp nằm ở *cách chọn* tham số chứ không ở *độ chính xác* | Có thể (RanPAC chạy nhanh) |
| G6 | Không có bảng chi phí | Tiêu chí công bằng về bộ nhớ | Bảng nhỏ: số thực lưu mỗi lớp, thời gian mỗi tác vụ, GPU; đặt cạnh RAPF / BoFA (chúng cũng lưu thống kê lớp) | Đo thời gian từ log có sẵn |
| G7 | Chỉ một bộ held-out, một backbone | Review 04/12, C5 | Thêm Aircraft hoặc Cars trên trọng số OpenAI với cấu hình đóng băng (dữ liệu đã có từ giao thức B) | Có, khoảng 3–6 job |
| G8 | Giới hạn trang (bản EN đang 9 trang gồm References) | Có thể bị desk reject | Kiểm tra phần nội dung kết thúc ở trang 7. Đưa Tab. udrift, gaprule, các hàng LwF-VR / ZSCL sang phụ lục | Không |
| G9 | Checklist tái lập | IJCAI có checklist bắt buộc | Thêm một đoạn trong phụ lục: lưới mọi tham số, giá trị nào chọn bằng test (c\*, κ, bỏ luật dừng), cách sinh thứ tự lớp, GPU, thời gian, cam kết công bố mã | Không |
| G10 | Intro chưa neo vào vấn đề của cả lĩnh vực | Tăng "significance" | Câu mở đầu: CIL không lưu mẫu không có validation cho tác vụ cũ, nên các bài thường chỉnh trên test (Cha & Cho 2024). Ta hỏi tiêu chí đóng thay được bao nhiêu. Thêm **một hình** minh hoạ luận điểm (ν so với ΔLast, hoặc regret theo từng tham số) | Không |

## 4. Đề xuất thứ tự làm

1. **Không cần GPU:** G1, G2, G8, G9, G10, rồi G3 theo cách (a). Đây là phần tăng điểm soundness và clarity nhiều nhất.
2. **Cần GPU, ưu tiên cao:** G4 (baseline 3 thứ tự), G5 (RanPAC).
3. **Cần GPU, nếu còn thời gian:** G7 (bộ held-out thứ hai), G3 theo cách (b).

## Nguồn
- IJCAI Peer Review Policy: https://ijcai.org/?p=380
- IJCAI Reproducibility: https://www.ijcai.org/reproducibility ; IJCAI 2025 checklist: https://2025.ijcai.org/?p=1154 ; IJCAI 2026: https://2026.ijcai.org/?p=2180
- NeurIPS 2026 Reviewer Guidelines: https://neurips.cc/Conferences/2026/ReviewerGuidelines
- ICML 2025 Reviewer Instructions: https://icml.cc/Conferences/2025/ReviewerInstructions ; ICML 2027 Contribution Types: https://icml.cc/Conferences/2027/ContributionTypes
- Cha & Cho, "Hyperparameters in Continual Learning: A Reality Check": https://arxiv.org/abs/2403.09066
- Class-incremental learning với mô hình tiền huấn luyện (chọn pretrained ảnh hưởng thứ hạng): https://arxiv.org/pdf/2210.15701v2.pdf
- Class-Incremental Learning: A Survey (ngân sách bộ nhớ): https://arxiv.org/html/2302.03648v2

*Hạn chế của bản tóm tắt: các trang IJCAI / NeurIPS / ICML chỉ đọc qua đoạn trích của công cụ tìm kiếm, chưa mở toàn văn. Form chấm điểm cụ thể của IJCAI 2027 chưa công bố. Không tìm được thread OpenReview cụ thể, nên mục 2 dựa trên các bài phương pháp luận, không dựa trên review thật.*
