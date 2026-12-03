# Kế hoạch thuyết trình — 1 người, 15 phút

Người trình bày: **Đinh Quang Minh** (nhóm trưởng).

## 1. Phân bổ thời gian

| Phần | Slide | Nội dung | Thời lượng |
|---|---|---|---:|
| Mở đầu | 1 | Bìa, giới thiệu | 0:30 |
| Phần 1 | 2–5 | Bài toán, mục tiêu, pipeline, demo | 3:00 |
| Phần 2 | 6–9 | Dữ liệu, EDA, multi-task, TextCNN, PhoBERT, keyword | 3:30 |
| Phần 3 | 10–16 | Kết quả, 3 seed, kiểm định, distillation, calibration, robustness, kết luận | 7:00 |
| Q&A | 17 | Cảm ơn và trả lời câu hỏi | 1:00 |

Tổng: khoảng **15 phút**.

## 2. Kịch bản chi tiết

### 0:00–0:30 — Slide 1: Bìa

- Chào thầy và các bạn.
- Giới thiệu tên đề tài, nhóm, GVHD.
- Câu dẫn: “Phản hồi sinh viên rất nhiều, nhưng làm sao biến nó thành tín hiệu có thể hành động?”

### 0:30–3:30 — Phần 1: Bài toán & giải pháp

**Slide 2 — Phân đoạn Phần 1**
- Nói: “Phần 1 trả lời hệ thống làm gì và vì sao cần.”

**Slide 3 — Bài toán và mục tiêu**
- Một câu có thể vừa tích cực về giảng viên, vừa tiêu cực về cơ sở vật chất.
- Hai output: sentiment + topic.
- Nêu 4 mục tiêu: so sánh TextCNN/PhoBERT, keyword-aware, 3 seed, distillation.
- Nhấn mạnh: topic là single-label.

**Slide 4 — Pipeline**
- Dữ liệu → tiền xử lý → encoder → hai head.
- Keyword đi vào topic head.
- Demo là sản phẩm của pipeline này.

**Slide 5 — Demo và ý nghĩa**
- Model selector teacher/student.
- Confidence đã calibration, top-2, keyword, latency, cảnh báo multi-topic.
- Bảng triage: negative + lecturer/facility/training.
- Thông điệp: hỗ trợ con người, không thay thế.

Chuyển: “Sang phần dữ liệu và mô hình.”

### 3:30–7:00 — Phần 2: Dữ liệu & mô hình

**Slide 6 — Phân đoạn Phần 2**
- Nói: “Phần 2 đi vào dữ liệu, mô hình và độ tin cậy.”

**Slide 7 — Dữ liệu và EDA**
- 16.175 câu; train/dev/test.
- neutral 4%, lecturer 71.5%, facility 474/497 negative.
- p95 = 33 token → max_len 48.
- Vì sao dùng macro-F1.

**Slide 8 — Multi-task và TextCNN**
- Công thức `L = L_s + λL_t`.
- TextCNN: embedding 100, conv 3/4/5, 0.41M tham số.
- Rủi ro negative transfer.

**Slide 9 — PhoBERT + keyword-aware**
- PhoBERT frozen `[CLS]` 768 → shared 256.
- 12 keyword features; auxiliary loss.
- Kết quả then chốt: topic +0.0205, joint +0.0199 so với frozen.

Chuyển: “Kết quả thực nghiệm.”

### 7:00–14:00 — Phần 3: Kết quả & kết luận

**Slide 10 — Phân đoạn Phần 3**
- Nói: “Phần 3 trả lời kết quả có tốt và bền vững không.”

**Slide 11 — Thực nghiệm và kết quả chính**
- Setup: CPU, 3 seed, chọn model bằng dev, test một lần.
- Đọc 3 dòng quan trọng: TF-IDF, PhoBERT frozen, keyword-aware.
- Keyword-aware: 0.7788 / 0.7633 / 0.8054.

**Slide 12 — Kết quả 3 seed**
- Mean ± std.
- Keyword-aware tốt nhất cả 3 metric; phương sai joint thấp hơn frozen.

**Slide 13 — Kiểm định thống kê**
- McNemar + bootstrap.
- Topic/joint so với frozen nhất quán; joint so với TextCNN nhất quán; sentiment chưa đủ bằng chứng.

**Slide 14 — Distillation**
- Teacher vs hard-label vs distilled.
- 407K tham số, 1.55MB, 2.30ms/câu, nhanh hơn 27.6×.
- Student gần ngang teacher ở topic.

**Slide 15 — Calibration và robustness**
- Student overconfident trước calibration; temperature scaling giảm ECE mạnh.
- Mất dấu là điểm yếu lớn nhất.
- Teacher nhạy với emoji/shuffle; student bền vững hơn.

**Slide 16 — Hạn chế và kết luận**
- Hạn chế: chưa fine-tune, dataset nhỏ, single-label, teencode, chưa có CI/Docker.
- Kết quả chính: keyword-aware 0.7760 / 0.7597 / 0.7989.
- Hướng phát triển: fine-tune/LoRA, multi-label, cross-domain, augmentation, API.

**Slide 17 — Q&A**
- Cảm ơn.
- Mời câu hỏi.

## 3. Câu hỏi dự phòng

**Vì sao không fine-tune PhoBERT?**
> CPU-only, fine-tune toàn bộ rất chậm; nhóm chọn frozen + head để tái lập. Fine-tune 1–2 layer là hướng phát triển.

**Vì sao TextCNN multi-task không tốt hơn single-task?**
> Hai task tương quan nhưng không đồng nhất; hidden 256 nhỏ, có thể negative transfer. Kết quả được báo cáo trung thực.

**Vì sao câu hai chủ đề không ra 50/50?**
> Bài toán là single-label, softmax buộc chọn một. 50/50 cần multi-label annotation và sigmoid head. Demo đã cảnh báo multi-topic + top-2.

**Vì sao test chỉ đánh giá một lần?**
> Để tránh tune trên test. Model chọn bằng dev; test chỉ dùng cho cấu hình cuối.

**Vì sao distillation?**
> Teacher chính xác nhưng nặng; student nhỏ hơn 332×, nhanh hơn 27.6×, phù hợp CPU. Mục tiêu là trade-off, không phải vượt teacher.

**Điểm mạnh nhất của đề tài?**
> Không chỉ train model: có baseline, 3 seed, kiểm định, calibration, robustness, distillation và demo. Biết rõ giới hạn của mình.

## 4. Mẹo giữ 15 phút

- Slide 7 và 15 là hai slide dày nhất; nói ý chính, không đọc bảng.
- Slide 11–14 mỗi slide khoảng 1 phút.
- Nếu chậm tiến độ, bỏ bớt 1–2 bullet ở slide 3 và 16.
- Để dành ít nhất 1 phút cho Q&A.
