# Kế hoạch thuyết trình — 1 người, 15 phút

Người trình bày: **Đinh Quang Minh** (nhóm trưởng).

## 1. Phân bổ thời gian

| Phần | Slide | Nội dung | Thời lượng |
|---|---|---|---:|
| Mở đầu | 1 | Bìa, giới thiệu | 0:30 |
| Phần 1 | 2–7 | Bối cảnh, dữ liệu, bài toán, kiến trúc, kỹ thuật, demo | 3:45 |
| Phần 2 | 8–12 | EDA, TextCNN, PhoBERT, keyword | 3:15 |
| Phần 3 | 13–19 | Kết quả, 3 seed, kiểm định, distillation, calibration, robustness, kết luận | 6:30 |
| Q&A | 20 | Cảm ơn và trả lời câu hỏi | 1:00 |

Tổng: khoảng **15 phút**.

## 2. Kịch bản chi tiết

### 0:00–0:30 — Slide 1: Bìa

- Chào thầy và các bạn.
- Giới thiệu tên đề tài, nhóm, GVHD.
- Câu dẫn: “Phản hồi sinh viên rất nhiều, nhưng làm sao biến nó thành tín hiệu có thể hành động?”

### 0:30–4:15 — Phần 1: Bối cảnh, bài toán & giải pháp

**Slide 2 — Phân đoạn Phần 1**
- Nói: “Phần 1 trả lời hệ thống làm gì và vì sao cần.”

**Slide 3 — Bối cảnh và bộ dữ liệu UIT-VSFC**
- Sinh viên gửi phản hồi về giảng viên, chương trình, cơ sở vật chất.
- UIT-VSFC: 16.175 câu; 11.426 train / 1.583 dev / 3.166 test.
- 3 nhãn cảm xúc; 4 nhãn chủ đề.
- 3 mẫu thật:
  - positive + lecturer.
  - negative + facility.
  - neutral + training_program.
- Vì sao multi-task: mỗi câu có hai nhãn.

**Slide 4 — Bài toán và mục tiêu**
- Đầu vào: một câu phản hồi.
- Đầu ra: sentiment 3 lớp + topic 4 lớp.
- Nêu 4 mục tiêu: so sánh TextCNN/PhoBERT, keyword-aware, 3 seed, distillation.
- Nhấn mạnh: topic là single-label.

**Slide 5 — Kiến trúc mô hình tự xây**
- Chỉ vào sơ đồ: input → tokenizer → hai nhánh encoder.
- TextCNN: `B×48 → B×48×100 → B×300 → B×256`.
- PhoBERT frozen: `B×128 → B×768 → B×256`.
- Shared 256 → hai head `B×3` / `B×4`.
- Keyword `B×12` → concat 268 → topic head; auxiliary loss.
- Nói rõ: phần tự xây là shared projection, hai head, keyword branch, auxiliary loss.

**Slide 6 — Các kỹ thuật cốt lõi**
- Multi-task hard sharing: một encoder, shared 256, hai head.
- Keyword-aware + auxiliary loss: 12 features, concat 268, keyword head, β=0.5.
- Frozen PhoBERT + CLS cache: 12 layer frozen, head 0.20M.
- Distillation + calibration + stats: teacher → student, temperature scaling, McNemar/bootstrap.
- Nói: mỗi kỹ thuật giải quyết một vấn đề khác nhau.

**Slide 7 — Demo và ý nghĩa**
- Model selector teacher/student; confidence đã calibration.
- Top-2, keyword, latency, cảnh báo multi-topic.
- Bảng triage: negative + lecturer/facility/training.
- Thông điệp: hỗ trợ con người, không thay thế.

Chuyển: “Sang phần dữ liệu và mô hình.”

### 4:15–7:30 — Phần 2: Dữ liệu & mô hình

**Slide 8 — Phân đoạn Phần 2**
- Nói: “Phần 2 đi vào dữ liệu và hai nhánh mô hình.”

**Slide 9 — EDA**
- neutral 4%, lecturer 71.5%, facility 474/497 negative.
- p95 = 33 token: TextCNN 48, PhoBERT 128.
- Không trùng lặp giữa train/dev/test; 1 câu trùng nội bộ.
- Vì sao dùng macro-F1.

**Slide 10 — TextCNN**
- Token `B×48` → embedding `B×48×100`.
- Conv 3/4/5 + max-pool → concat `B×300`.
- Linear 300→256 → hai head.
- 0.41M tham số; huấn luyện từ đầu; nhẹ nhưng ngữ cảnh cục bộ.

**Slide 11 — PhoBERT**
- PhoBERT base: RoBERTa, MLM tiếng Việt, 12 layer, 768 hidden, 12 head, khoảng 135M tham số.
- Tokenizer BPE; max_len 128; `[CLS]` 768.
- Encoder đóng băng: không cập nhật trọng số, cache `[CLS]`.
- Head tự xây khoảng 0.20M tham số trainable.
- Vì sao frozen: CPU-only, 11.426 câu train, tránh fine-tune 135M và overfit.

**Slide 12 — Keyword-aware head**
- 12 đặc trưng: presence, density, last-3 cho 4 topic.
- Concat `z` 256 + `k` 12 = 268 → topic head.
- Keyword head `12→4` tạo residual.
- Auxiliary loss β=0.5; kết quả +0.0205 topic, +0.0199 joint.

Chuyển: “Kết quả thực nghiệm.”

### 7:30–14:00 — Phần 3: Kết quả & kết luận

**Slide 13 — Phân đoạn Phần 3**
- Nói: “Phần 3 trả lời kết quả có tốt và bền vững không.”

**Slide 14 — Thực nghiệm và kết quả chính**
- Setup: CPU, 3 seed, chọn model bằng dev, test một lần.
- Đọc 3 dòng quan trọng: TF-IDF, PhoBERT frozen, keyword-aware.
- Keyword-aware: 0.7788 / 0.7633 / 0.8054 ở seed 42.

**Slide 15 — Kết quả 3 seed**
- Mean ± std.
- Keyword-aware tốt nhất cả 3 metric; phương sai joint thấp hơn frozen.

**Slide 16 — Kiểm định thống kê**
- McNemar + bootstrap.
- Topic/joint so với frozen nhất quán; joint so với TextCNN nhất quán; sentiment chưa đủ bằng chứng.

**Slide 17 — Distillation**
- Teacher vs hard-label vs distilled.
- 407K tham số, 1.55MB, 2.30ms/câu, nhanh hơn 27.6×.
- Student gần ngang teacher ở topic.

**Slide 18 — Calibration và robustness**
- Student overconfident trước calibration; temperature scaling giảm ECE mạnh.
- Mất dấu là điểm yếu lớn nhất.
- Teacher nhạy với emoji/shuffle; student bền vững hơn.

**Slide 19 — Hạn chế và kết luận**
- Hạn chế: chưa fine-tune, dataset nhỏ, single-label, teencode, chưa có CI/Docker.
- Kết quả chính: keyword-aware 0.7760 / 0.7597 / 0.7989.
- Hướng phát triển: fine-tune/LoRA, multi-label, cross-domain, augmentation, API.

**Slide 20 — Q&A**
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

- Slide 5, 11, 12 là các slide mô hình mới; nói theo sơ đồ, không đọc từng chữ.
- Slide 9 và 18 là hai slide dày; nói ý chính, không đọc bảng.
- Slide 14–17 mỗi slide khoảng 1 phút.
- Nếu chậm tiến độ, bỏ bớt 1–2 bullet ở slide 4 và 19.
- Để dành ít nhất 1 phút cho Q&A.
