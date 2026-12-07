# Bảng kết quả tổng hợp (bản nháp theo dạng bảng paper)

*Cập nhật: 03/12/2026, 23:00 (đã đối chiếu số các bài 2026 với paper gốc; trước đó 16:00 điền đủ baseline từ paper DMNSP và MG-CLIP). Nguồn chi tiết: REPORT.md (Phần PA, S1) và RELATED_WORK.md §6.*

**Thiết lập chung:** class-incremental, không lưu ảnh cũ (exemplar-free), CLIP ViT-B/16 trọng số OpenAI. Mỗi split có hai cột riêng: **Avg** và **Last** (%). Avg = trung bình accuracy sau mỗi task; Last = accuracy sau task cuối.

**Quy ước đánh dấu:** trong mỗi cột, tính riêng cho Avg và cho Last: số **cao nhất in đậm**, số <u>cao nhì gạch chân</u>. Xếp hạng trên mọi dòng của bảng, kể cả số chạy lại (‡) và số chưa kiểm (§). Tên phương pháp của ta in đậm ở cột đầu chỉ để dễ nhìn.

**Ký hiệu nguồn:**
- † số lấy từ paper gốc (hoặc từ bảng của paper khác, có ghi).
- †D số in trong bảng của paper DMNSP (ICCV'25, Bảng 1, 2, 6); †M số in trong bảng của paper MG-CLIP (ICCV'25, Bảng 1 và Bảng 13 phụ lục). Đã đối chiếu từng số với ảnh trang PDF trong `papers/` ngày 03/12.
- DMNSP báo trung bình 5 seed; MG-CLIP báo trung bình 3 thứ tự lớp. Số của các phương pháp khác trong bảng của họ là họ chép lại hoặc tự chạy lại.
- ◊ phương pháp có lưu ảnh cũ hoặc sinh đặc trưng lớp cũ để replay (không cùng điều kiện với ta; chỉ để tham khảo).
- ‡ ta chạy lại code gốc trên split của ta (1 thứ tự lớp).
- § bài 2026 (SeGP-CL, GR4CIL, DuLBE, TAP). **Đã đối chiếu với paper gốc ngày 03/12** (bảng in trong paper; TAP kèm cả code phụ lục): mọi số khớp. Nhưng điều kiện **không cùng** với ta, xem "Ghi chú bài 2026" dưới Bảng 2.
- Số của ta: trung bình 3 thứ tự lớp, trừ khi ghi "(1)" = một thứ tự lớp.
- "–" = không có số.

## Bảng 1. CIFAR-100 (B0, 10 / 20 / 50 task)

| Phương pháp | 10 task Avg | 10 task Last | 20 task Avg | 20 task Last | 50 task Avg | 50 task Last |
| --- | --- | --- | --- | --- | --- | --- |
| Continual-CLIP (zero-shot) †M | 75.15 | 66.68 | – | – | – | – |
| CLIP zero-shot †D | 74.47 | 65.92 | 75.20 | 65.74 | 75.67 | 65.94 |
| Fine-tune †D | 65.46 | 53.23 | 59.69 | 43.13 | 39.23 | 18.89 |
| LwF †D | 65.86 | 48.04 | 60.64 | 40.56 | 47.69 | 32.90 |
| LwF-VR †D | 78.81 | 70.75 | 74.54 | 63.54 | 71.02 | 59.45 |
| L2P++ †M | 81.90 | 73.08 | – | – | – | – |
| DualPrompt †M | 81.45 | 72.51 | – | – | – | – |
| CODA-Prompt †M | 76.98 | 62.25 | – | – | – | – |
| Aper-Adapter †M | 75.76 | 65.50 | – | – | – | – |
| CLAP* (bản không replay) †M | 74.19 | 63.45 | – | – | – | – |
| ZSCL (ICCV'23) †D | 82.15 | 73.65 | 80.39 | 69.58 | 79.92 | 67.36 |
| MoE4Adapters (CVPR'24) †D | 85.21 | 77.52 | 83.72 | 76.20 | 83.60 | 75.24 |
| MoE4Adapters †M (số trong bảng MG-CLIP) | 85.36 | 78.37 | – | 76.20 | – | – |
| MagMax †M | 85.63 | 79.00 | – | 76.84 | – | – |
| LGVLM †M | – | – | – | 77.26 | – | – |
| Adapter-CLIP + GPM †D | 86.73 | 79.14 | 85.01 | 76.80 | 82.81 | 73.60 |
| Adapter-CLIP + TRGP †D | 85.69 | 77.82 | 84.80 | 76.14 | 83.70 | 73.67 |
| MoE4Adapters + DMNSP †D | 86.12 | 78.01 | 83.97 | 75.25 | 83.64 | 74.87 |
| DMNSP (ICCV'25) † | 87.59 | 79.94 | 85.29 | 76.96 | 83.66 | 74.58 |
| DMNSP ‡ | 87.25 | 79.43 | 85.04 | 77.23 | 84.11 | 75.01 |
| MG-CLIP (ICCV'25) † | 87.00 | 80.57 | – | 79.31 | – | – |
| MG-CLIP ‡ | 86.98 | 80.16 | 85.75 | 77.86 | 85.03 | 76.12 |
| iCaRL ◊ †D | 79.35 | 70.97 | 73.32 | 64.55 | 71.28 | 59.07 |
| SLCA ◊ †M | 80.53 | 67.58 | – | – | – | – |
| PROOF ◊ †M | 84.88 | 76.29 | – | – | – | – |
| CLAP ◊ †M | 86.13 | 78.21 | – | – | – | – |
| RAPF (ECCV'24) ◊ †M | 86.19 | 79.04 | – | – | – | – |
| GR4CIL (2026) § | 89.35 | 83.22 | – | 79.52 | – | – |
| DuLBE (2026) § | 89.5 | 84.2 | – | – | – | – |
| SeGP-CL (TCSVT'26) § | 89.8 | 84.6 | – | – | – | – |
| SeGP-CL, chỉ nhánh CLIP (không prototype) § | 88.2 | 83.2 | – | – | – | – |
| **Ta: FROZEN** (head giải tích, backbone đóng băng) | 88.56 (1) | 82.64 (1) | – | 82.81 | – | 82.81 |
| **Ta: h125** (bản cũ, còn luật dừng sớm ở task đầu) | **90.45** ± 0.44 | **85.75** ± 0.07 | **89.90** ± 0.42 | **84.65** ± 0.24 | <u>88.98</u> ± 1.0 | **83.40** ± 0.40 |
| **Ta: cấu hình thống nhất** (bỏ luật dừng sớm; có text và cân bằng lớp) | <u>90.37</u> (1) | <u>85.55</u> (1) | <u>89.87</u> ± 0.32 | <u>84.47</u> ± 0.35 | **89.16** (1) | <u>83.09</u> (1) |

Cấu hình thống nhất là cấu hình duy nhất dùng cho cả ba bộ dữ liệu từ 03/12 (REPORT S2.0b). Trên CIFAR, 20 task đã đủ 3 thứ tự lớp (riêng thứ tự `repo`: 90.07 / 84.75); 10 và 50 task mới có thứ tự `repo`, 50 task đang chạy hai thứ tự còn lại. Cùng thứ tự `repo`, bản cũ đạt 90.30 / 85.79, 89.73 / 84.36 và 89.61 / 83.85.

Ghi chú: text và cân bằng lớp không có tác dụng trên CIFAR (FROZEN + text: 88.45 / 82.63), nên chưa chạy h125 + text ở đây.

## Bảng 2. ImageNet-R (B0; 10 task = Inc20, 20 task = Inc10)

| Phương pháp | 10 task Avg | 10 task Last | 20 task Avg | 20 task Last |
| --- | --- | --- | --- | --- |
| Continual-CLIP (zero-shot) †M | 79.12 | 72.00 | – | – |
| L2P++ †M | 81.67 | 75.98 | – | – |
| DualPrompt †M | 82.01 | 75.77 | – | – |
| CODA-Prompt †M | 78.00 | 67.52 | – | – |
| Aper-Adapter †M | 78.65 | 71.35 | – | – |
| CLAP* (bản không replay) †M | 81.22 | 75.80 | – | – |
| MoE4Adapters †M | 85.28 | 80.77 | – | 79.58 |
| MagMax †M | 87.13 | 80.85 | – | 80.18 |
| LGVLM †M | – | – | – | 79.32 |
| Adapter-CLIP + GPM †D | 86.18 | 80.11 | 86.73 | 80.65 |
| Adapter-CLIP + TRGP †D | 86.24 | 81.29 | 86.07 | 81.21 |
| MoE4Adapters + DMNSP †D | 86.45 | 81.87 | 87.06 | 81.61 |
| DMNSP † | 87.49 | 81.94 | 86.81 | 82.72 |
| DMNSP ‡ | 86.93 | 81.45 | – | – |
| MG-CLIP † | 87.58 | 82.67 | – | 82.12 |
| MG-CLIP ‡ | 87.59 | 82.67 | – | – |
| SLCA ◊ †M | 75.92 | 70.37 | – | – |
| PROOF ◊ †M | 82.83 | 77.05 | – | – |
| CLAP ◊ †M | 85.77 | 79.98 | – | – |
| RAPF ◊ †M (10 task), †D (20 task) | 85.58 | 80.28 | 86.28 | 79.62 |
| DuLBE § | 88.4 | <u>84.3</u> | – | – |
| SeGP-CL § | <u>88.9</u> | **84.8** | – | – |
| SeGP-CL, chỉ nhánh CLIP (không prototype) § | 87.4 | 83.9 | – | – |
| GR4CIL § | **89.50** | 84.15 | – | 81.36 |
| **Ta: FROZEN** | 84.10 (1) | 77.90 (1) | 84.53 (1) | 77.90 (1) |
| **Ta: FROZEN + cân bằng lớp + text (LOO)** | 86.56 (1) | 82.07 (1) | 86.91 (1) | 82.13 (1) |
| **Ta: h125** | 83.58 ± 0.66 | 78.77 ± 0.18 | 84.51 ± 0.42 | 79.63 ± 0.51 |
| **Ta: h125 + text (LOO)** | 86.95 ± 0.48 | 82.38 ± 0.09 | 87.47 ± 0.58 | 82.48 ± 0.24 |
| **Ta: h125 + text (LOO) + cân bằng lớp**, GCV cũ ⚠️ | 87.80 ± 0.30 | 83.32 ± 0.26 | <u>87.76</u> ± 0.42 | **83.15** ± 0.43 |
| **Ta: h125 + text (LOO) + cân bằng lớp, GCV theo cỡ mẫu hiệu dụng** | 87.87 ± 0.41 | 83.57 ± 0.09 | **87.92** ± 0.40 | <u>83.08</u> ± 0.09 |

Ghi chú baseline:
- Số MG-CLIP 20 task (82.12) trước đây đánh dấu §, nay đã kiểm trong Bảng 13 phụ lục của paper; bảng đó chỉ báo Last, không có Avg.
- Bảng 6 của DMNSP ghi RAPF 10 task là 85.85 / 79.62, khác số 85.58 / 80.28 trong bảng MG-CLIP. Ta dùng số trong bảng MG-CLIP cho 10 task.
- Các dòng L2P, DualPrompt, ESN, CODA-Prompt, LAE, InfLoRA, EASE, CPrompt, VPT-NSP² trong Bảng 6 của DMNSP **không** đưa vào đây: theo tôi hiểu các số đó chép từ những bài dùng ViT tiền huấn luyện ImageNet-21k chứ không phải CLIP (paper DMNSP không nói rõ; cần kiểm nếu muốn dùng).
- Chưa có dòng ‡ cho 20 task (ta chưa chạy lại DMNSP và MG-CLIP ở 20 task).

**Ghi chú bài 2026 (đã đối chiếu paper gốc 03/12; chi tiết ở RELATED_WORK §6):**
- **Chung cho cả 3 bài OpenAI (SeGP-CL, GR4CIL, DuLBE):**
  - Chỉ có split 10 task, trừ GR4CIL có thêm Last ở 20 task.
  - Không bài nào nói rõ đã chạy bao nhiêu thứ tự lớp. SeGP-CL và DuLBE báo 1 số, không có ± std. GR4CIL ghi "3 lượt chạy độc lập" nhưng không nói đó là 3 seed hay 3 thứ tự lớp.
  - Không bài nào có tập validation. Siêu tham số có dấu hiệu chọn theo test: bảng độ nhạy đều chấm trên test và giá trị mặc định là giá trị tốt nhất trên đó.
  - Cả ba đều lưu thống kê lớp cũ: prototype ảnh, có bài lưu thêm embedding text.
- **SeGP-CL** (He và cs., IEEE TCSVT 2026):
  - Hàng chính dùng thêm nhánh prototype lớp cũ đã bù drift khi suy luận.
  - Hàng chỉ dùng CLIP (cùng loại với ta): 88.2 / 83.2 (CIFAR) và 87.4 / 83.9 (ImageNet-R).
- **GR4CIL** (Wang & Guo, preprint 04/2026):
  - Mỗi task thêm một LoRA ảnh và một head; suy luận chạy backbone **T lần** mỗi ảnh.
  - Thứ tự lớp và split ImageNet-R không nêu.
  - Ở 20 task, MG-CLIP hơn họ trên ImageNet-R (82.12 so với 81.36).
- **DuLBE** (He và cs., preprint 09/2026; cùng nhóm SeGP-CL):
  - 1 lượt chạy với thứ tự lớp công khai mặc định (theo RAPF); split ImageNet-R 24 000 / 6 000 của RAPF.
  - Lưu prototype cùng thống kê tích luỹ ở từng layer.
- **Trên ImageNet-R 10 task:**
  - Ta (87.87 / 83.57, trung bình 3 thứ tự lớp) ngang SeGP-CL chỉ nhánh CLIP (87.4 / 83.9): Avg hơn 0.5, Last kém 0.3.
  - Kém DuLBE 0.5 Avg / 0.7 Last.
  - Kém GR4CIL 1.6 Avg / 0.6 Last. GR4CIL dùng T lần suy luận mỗi ảnh.

⚠️ Dòng "GCV cũ": Avg dính lỗi chọn λ ở task 2–3 khi có trọng số lớp. Dòng dưới là bản đã sửa (REPORT S1.g) và là cấu hình chính.

## Bảng 3. TinyImageNet (task đầu 100 lớp; sau đó mỗi task 20 / 10 / 5 lớp)

| Phương pháp | Inc20 Avg | Inc20 Last | Inc10 Avg | Inc10 Last | Inc5 Avg | Inc5 Last |
| --- | --- | --- | --- | --- | --- | --- |
| CLIP zero-shot †D | 69.62 | 65.30 | 69.55 | 65.59 | 69.49 | 65.30 |
| Fine-tune †D | 61.54 | 46.66 | 57.05 | 41.54 | 54.62 | 44.55 |
| LwF †D | 60.97 | 48.77 | 57.60 | 44.00 | 54.79 | 42.26 |
| LwF-VR †D | 77.56 | 70.89 | 74.12 | 67.05 | 69.94 | 63.89 |
| ZSCL †D | 80.27 | 73.57 | 78.61 | 71.62 | 77.18 | 68.30 |
| MoE4Adapters †D | 81.12 | 76.81 | 80.23 | 76.35 | 79.96 | 75.77 |
| Adapter-CLIP + GPM †D | 82.82 | 78.24 | 81.84 | 76.54 | 81.12 | 75.58 |
| Adapter-CLIP + TRGP †D | 81.91 | 78.34 | 81.69 | 77.94 | 81.49 | <u>77.89</u> |
| MoE4Adapters + DMNSP †D | 81.19 | 77.68 | 80.80 | 76.51 | 80.57 | 76.06 |
| DMNSP † | 83.28 | 79.14 | 82.70 | 77.94 | <u>81.96</u> | 77.10 |
| DMNSP ‡ | 82.62 | 78.66 | 82.45 | 78.05 | 81.87 | 77.32 |
| iCaRL ◊ †D | 77.02 | 70.39 | 73.48 | 65.97 | 69.65 | 64.68 |
| MG-CLIP ‡ (bản port, 2 epoch) | 81.68 | 77.55 | 79.61 | 75.23 | 76.34 | 72.22 |
| **Ta: FROZEN** | 80.35 (1) | 77.21 (1) | 80.38 (1) | 77.21 (1) | 80.36 (1) | 77.21 (1) |
| **Ta: h125** (bản cũ, task đầu bị dừng sớm), cùng thứ tự lớp với DMNSP | 82.74 (1) | 79.67 (1) | 80.39 (1) | 77.48 (1) | 80.18 (1) | 77.19 (1) |
| **Ta: h125** (bản cũ), trung bình 3 thứ tự lớp | – | – | 81.37 | 78.59 ± 2.2 | – | – |
| **Ta: cấu hình thống nhất** (bỏ luật dừng sớm), cùng thứ tự lớp với DMNSP | **84.29** (1) | <u>80.83</u> (1) | **84.45** (1) | <u>81.07</u> (1) | **84.41** (1) | **81.02** (1) |
| **Ta: cấu hình thống nhất**, trung bình 3 thứ tự lớp | <u>84.21</u> ± 0.06 | **81.24** ± 0.37 | <u>84.22</u> ± 0.20 | **81.16** ± 0.07 | – | – |

⚠️ Hai dòng cuối: quyết định bỏ luật dừng sớm được đưa ra sau khi đã xem accuracy test trên TinyImageNet. Từ 03/12 luật được bỏ ở **mọi** bộ dữ liệu (không còn khác cấu hình giữa các bộ), nhưng bài phải ghi rõ điều này và kèm ablation có / không có luật. Các lượt này chưa bật cân bằng lớp và GCV mới (TinyImageNet cân bằng lớp nên dự kiến không đổi); lượt xác nhận `pa-tiny-final-b100i10` đã xong: Inc10 đạt 84.86 / 81.50 (1 thứ tự lớp), cao hơn dòng trong bảng khoảng 0.4 điểm.

Ghi chú baseline: paper MG-CLIP **không có thí nghiệm TinyImageNet** (chỉ CIFAR-100, ImageNet-R, ImageNet-100, ImageNet-1K, VTAB), nên dòng MG-CLIP duy nhất ở đây là bản ta tự port. Tên cột trong paper DMNSP là "5 / 10 / 20 subset", ứng với Inc20 / Inc10 / Inc5.

Ghi chú: text gần như không có tác dụng trên TinyImageNet (FROZEN + text: 80.54 / 77.41 ở Inc10), nên chưa chạy h125 + text.

## Bảng 4. Ablation trên ImageNet-R, 10 task (thứ tự `mgclip`, 1 thứ tự lớp)

| Cấu hình | Avg | Last | Δ Last so với dòng trên |
|---|---|---|---|
| FROZEN (head giải tích) | 84.10 | 77.90 | – |
| + cân bằng lớp | 85.69 | 80.28 | +2.38 |
| + text (PoE, a chọn bằng LOO) | 86.56 | 82.07 | +1.79 |
| h125 (thích nghi), chưa text, chưa cân bằng | 82.82 | 78.63 | – |
| h125 + text (LOO) | 86.51 | 82.35 | +3.72 |
| h125 + text + cân bằng trong task | 86.81 | 82.97 | +0.62 |
| h125 + text + mỗi lớp tổng trọng số 500 | 86.92 ⚠️ | 83.78 | +0.81 |

## Bảng 5. Giao thức B (C3Box: trọng số LAION-400M, seed 1993). Mới có lượt 1, tạm dừng

| Phương pháp | ImageNet-R B0 Inc20 Avg | ImageNet-R B0 Inc20 Last | CUB B0 Inc20 Avg | CUB B0 Inc20 Last | Aircraft B0 Inc10 Avg | Aircraft B0 Inc10 Last | Cars B0 Inc10 Avg | Cars B0 Inc10 Last |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SimpleCIL † (bảng PACE) | 81.06 | 74.48 | – | – | – | – | – | – |
| ZS-CLIP † (bảng PACE) | 83.37 | 77.17 | – | – | – | – | – | – |
| BOFA (AAAI'26) † | 85.39 | 79.73 | <u>87.03</u> | <u>80.75</u> | <u>69.94</u> | <u>59.67</u> | **94.45** | **90.45** |
| PACE † | 85.03 | 79.38 | – | – | – | – | – | – |
| AREA (ICML'26) † | <u>86.36</u> | <u>81.15</u> | – | – | – | – | – | – |
| TAP (2026) § | **88.06** | **83.05** | **88.36** | **82.76** | – | – | – | – |
| **Ta: FROZEN** (chưa text, chưa cân bằng) | 82.89 | 75.42 | 86.44 | 79.94 | **73.19** | **64.96** | <u>93.83</u> | <u>90.01</u> |
| **Ta: h125** (chưa text) | 80.66 | 74.58 | 79.39 ⚠️ | 73.83 | – | – | – | – |

⚠️ Avg dính lỗi GCV khi ít mẫu. Trên LAION, h125 chưa hơn FROZEN.

**TAP (Wang và cs., preprint 11/2026), đã đối chiếu paper và code phụ lục 03/12:**
- Số trong bảng đúng. TAP còn có CIFAR-100 B0 Inc10 trên LAION: 89.84 / 84.15. Ghi chú cũ gán cặp này cho ImageNet-R là nhầm. TAP **không có** số nào với trọng số OpenAI.
- **Chỉnh siêu tham số riêng cho từng bộ và từng giao thức (18 bộ cấu hình), không có tập validation.** Ví dụ γ = 0.5 chỉ dùng cho ImageNet-R và CUB; UCF dùng γ = 0, tức tắt phần text. Số template cũng khác nhau giữa các bộ, từ 1 đến 48.
- Chỉ chạy 1 thứ tự lớp (seed 1993), không có std.
- Lưu ma trận tán xạ 512×512 cho từng lớp.

## Đọc nhanh
- **CIFAR-100:** dẫn đầu ở cả ba split, kể cả so với các bài 2026. Bỏ luật dừng sớm không đổi 10 task, và thay đổi trong nhiễu ở 20 / 50 task (1 thứ tự lớp).
- **ImageNet-R:** hơn MG-CLIP và DMNSP ở cả 10 và 20 task (10 task: 87.87 / 83.57). Số các bài 2026 đã kiểm và đúng. Ta ngang SeGP-CL bản chỉ nhánh CLIP; kém DuLBE 0.7 Last, kém hàng chính của SeGP-CL 1.2 Last (có nhánh prototype), kém GR4CIL 1.6 Avg (dùng T lần suy luận). Cả ba bài chỉ báo 10 task, 1 lượt hoặc không rõ thứ tự lớp, và không có validation.
- **TinyImageNet:** với cấu hình thống nhất (bỏ luật dừng sớm ở mọi bộ dữ liệu): hơn DMNSP 1.7–2.5 điểm Avg và 2.2–3.7 điểm Last ở cả ba split, cùng thứ tự lớp. Cần ghi rõ trong bài rằng quyết định bỏ luật có xem test.
- **LAION:** chưa cạnh tranh.

## Việc phải làm trước khi dùng bảng này trong bài
1. (Xong 03/12) Đã kiểm mọi số § từ paper gốc; các số đều khớp. Điều kiện khác ta ghi dưới Bảng 2 và Bảng 5.
2. Chạy đủ 3 thứ tự lớp cho mọi dòng "(1)".
3. Thống nhất dòng FROZEN trên CIFAR: 82.64 (lượt S1) và 82.81 (lượt P1) là hai lần trích đặc trưng khác nhau.
4. (Xong 03/12) Đã điền mọi baseline có trong paper DMNSP và MG-CLIP. Còn trống vì paper không có: MG-CLIP trên TinyImageNet (chỉ có bản port), MG-CLIP Avg ở 20 task (paper chỉ báo Last), MG-CLIP ở CIFAR 50 task.
5. Báo thêm accuracy trung bình theo lớp trên ImageNet-R (bộ lệch lớp).
