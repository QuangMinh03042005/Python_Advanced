# Kịch bản thuyết trình

**Đề tài:** Multi-task Learning cho Phân loại Cảm xúc và Chủ đề Phản hồi Sinh viên Tiếng Việt: So sánh TextCNN và PhoBERT

**Người trình bày:** Đinh Quang Minh  
**Thời lượng:** 15 phút  
**Số slide:** 20

---

## Cách dùng file này

File gồm 5 phần:

1. **Kịch bản nói theo từng slide** — đọc trước ở nhà, tập nói theo.
2. **Giải thích mô hình chi tiết** — dùng để hiểu sâu và trả lời câu hỏi.
3. **Câu hỏi dự phòng** — chuẩn bị cho phần Q&A.
4. **Checklist trước khi thuyết trình** — ôn nhanh.
5. **Bản nói ngắn nếu bị quá giờ** — dùng khi cần rút gọn.

Khi tập, không cần đọc thuộc từng chữ. Nên nhớ:

- Mỗi slide nói **1 ý chính**.
- Slide mô hình chỉ vào sơ đồ, không đọc lại toàn bộ chữ.
- Nếu bị quên, nhìn **Cue** ở mỗi slide.

---

## 1. Timeline 15 phút

| Thời gian | Slide | Nội dung |
|---|---|---|
| 0:00–0:30 | 1 | Bìa, giới thiệu |
| 0:30–4:15 | 2–7 | Phần 1: bối cảnh, bài toán, mục tiêu, kiến trúc, kỹ thuật, demo |
| 4:15–7:30 | 8–12 | Phần 2: EDA, TextCNN, PhoBERT, keyword |
| 7:30–14:00 | 13–19 | Phần 3: kết quả, kiểm định, distillation, calibration, robustness, kết luận |
| 14:00–15:00 | 20 | Q&A |

---

# PHẦN A — KỊCH BẢN NÓI THEO SLIDE

## Slide 1 — Bìa (0:30)

**Cue:** Chào → giới thiệu đề tài → câu dẫn.

**Lời nói:**

> Kính chào thầy và các bạn. Mình là Đinh Quang Minh, đại diện nhóm trình bày đề tài “Multi-task Learning cho Phân loại Cảm xúc và Chủ đề Phản hồi Sinh viên Tiếng Việt: So sánh TextCNN và PhoBERT”.
>
> Mỗi học kỳ, sinh viên gửi rất nhiều phản hồi. Vấn đề không phải là thiếu dữ liệu, mà là làm sao biến những câu phản hồi đó thành tín hiệu có thể hành động: câu nào tiêu cực, nói về giảng viên hay cơ sở vật chất, và nên ưu tiên xử lý nhóm nào trước.
>
> Trong 15 phút tới, mình sẽ trình bày cách nhóm xây một pipeline multi-task, so sánh TextCNN với PhoBERT, và quan trọng hơn là kiểm tra kết quả có thật sự đáng tin không.

**Chuyển:** “Mình bắt đầu từ phần 1: bài toán và kiến trúc tổng thể.”

---

## Slide 2 — Phần 1: Bài toán & giải pháp (0:15)

**Cue:** Nói ngắn, không đọc slide.

**Lời nói:**

> Phần 1 trả lời hai câu: hệ thống làm gì, và vì sao nhóm chọn kiến trúc multi-task.

---

## Slide 3 — Bối cảnh và bộ dữ liệu UIT-VSFC (0:50)

**Cue:** Bối cảnh → UIT-VSFC → split/nhãn → ví dụ.

**Lời nói:**

> Trước khi vào bài toán, mình giới thiệu bối cảnh và dữ liệu.
>
> Trong trường đại học, sinh viên gửi phản hồi về giảng viên, chương trình đào tạo và cơ sở vật chất. Nhà trường cần biết câu nào tiêu cực và nói về vấn đề gì để ưu tiên xử lý, thay vì đọc thủ công từng câu.
>
> Nhóm dùng UIT-VSFC, bộ dữ liệu phản hồi sinh viên tiếng Việt. Dữ liệu có 16.175 câu: 11.426 train, 1.583 dev và 3.166 test. Mỗi câu có một nhãn cảm xúc gồm negative, neutral, positive; và một nhãn chủ đề gồm lecturer, training_program, facility, others.
>
> Vì mỗi câu có đồng thời hai nhãn, nhóm chọn multi-task: một encoder, hai head, chia sẻ biểu diễn.
>
> Trên slide có ba mẫu để dễ hình dung. Mẫu một: “nhiệt tình giảng dạy, gần gũi với sinh viên” là positive + lecturer. Mẫu hai: “cần nâng cấp hệ thống wifi, vì khi vào phòng thực hành, sinh viên không thể truy cập internet…” là negative + facility. Mẫu ba: “ôn tập đúng theo thầy nhưng không biết cuối kỳ được mấy điểm” là neutral + training_program.
>
> Các mẫu này cho thấy cùng một câu có thể mang hai tín hiệu, và topic là single-label nên câu nhiều chủ đề vẫn chỉ có một nhãn.

**Chuyển:** “Từ bối cảnh đó, mình phát biểu bài toán và mục tiêu cụ thể.”

---

## Slide 4 — Bài toán và mục tiêu (0:50)

**Cue:** Một câu → hai output → bốn mục tiêu → giới hạn single-label.

**Lời nói:**

> Đầu vào là một câu phản hồi tiếng Việt. Đầu ra gồm hai nhãn: cảm xúc gồm tiêu cực, trung tính, tích cực; chủ đề gồm giảng viên, chương trình đào tạo, cơ sở vật chất và khác.
>
> Một câu có thể vừa tích cực về giảng viên, vừa tiêu cực về phòng học. Ví dụ: “Thầy dạy nhiệt tình nhưng phòng học thiếu máy chiếu.” Về cảm xúc, câu này có tín hiệu positive; về chủ đề, có tín hiệu facility.
>
> Mục tiêu của nhóm gồm bốn việc: xây pipeline tái lập được; so sánh TextCNN và PhoBERT; bổ sung keyword-aware cho topic; và kiểm tra bằng 3 seed, kiểm định thống kê, distillation và demo.
>
> Có một giới hạn cần nói rõ: topic là single-label. Nếu câu chứa hai chủ đề, mô hình vẫn chỉ chọn một nhãn. Đây là giới hạn của bài toán, không phải lỗi code.

**Chuyển:** “Vậy mô hình được ghép từ những khối nào?”

---

## Slide 5 — Kiến trúc mô hình tự xây (1:10)

**Cue:** Chỉ vào sơ đồ theo thứ tự: input → tokenizer → hai nhánh → shared → hai head → keyword → loss.

**Lời nói:**

> Đây là kiến trúc tổng thể. Mình muốn nói rõ một điểm: PhoBERT là encoder pretrained, không phải phần nhóm tự xây. Phần tự xây nằm ở shared projection, hai head, keyword branch và auxiliary loss.
>
> Đầu vào là câu phản hồi, đi qua tokenizer. Sau đó có hai nhánh thay thế nhau, không chạy đồng thời trong cùng một thí nghiệm.
>
> Nhánh thứ nhất là TextCNN. Câu được encode thành token id, tối đa 48 token. Embedding cho ra `B×48×100`. Ba lớp convolution với kernel 3, 4, 5 bắt n-gram cục bộ, sau max-pool và concat còn `B×300`. Một lớp linear đưa về shared 256.
>
> Nhánh thứ hai là PhoBERT frozen. Câu được tokenizer BPE thành tối đa 128 token. Qua 12 layer Transformer, lấy vector `[CLS]` 768 chiều. Một lớp LayerNorm và linear đưa về shared 256.
>
> Điểm chung là shared 256. Từ đây có hai head: sentiment cho ra 3 logit, topic cho ra 4 logit. Vì cùng một shared representation, mô hình chỉ cần một lần suy luận để ra cả hai nhãn.
>
> Riêng topic có thêm keyword branch: 12 đặc trưng từ khóa được concat với shared thành 268 chiều, rồi đi vào topic head. Keyword cũng đi qua một keyword head nhỏ để cộng residual vào logit.
>
> Loss tổng là loss sentiment cộng lambda nhân loss topic, cộng beta nhân loss keyword. Với lambda bằng 1 và beta bằng 0.5.

**Chuyển:** “Kiến trúc này được dùng trong demo như thế nào?”

---

## Slide 6 — Các kỹ thuật cốt lõi (0:45)

**Cue:** 4 khối: multi-task → keyword → frozen PhoBERT → distillation/calibration/stats.

**Lời nói:**

> Trước khi đi vào kiến trúc, mình tóm tắt bốn kỹ thuật chính.
>
> Thứ nhất là multi-task hard sharing: một encoder, shared 256, hai head. Loss là sentiment cộng lambda nhân topic. Mục đích là chia sẻ biểu diễn và chỉ cần một lần suy luận.
>
> Thứ hai là keyword-aware: 12 đặc trưng từ khóa, concat với shared thành 268, thêm keyword head và auxiliary loss với beta 0.5. Mục đích là bổ sung bằng chứng từ vựng cho topic.
>
> Thứ ba là PhoBERT frozen: 12 layer đóng băng, cache `[CLS]` 768 chiều, chỉ train head khoảng 0.20 triệu tham số. Mục đích là chạy được trên CPU, dữ liệu nhỏ và dễ tái lập.
>
> Thứ tư là distillation, calibration và kiểm định thống kê: teacher PhoBERT chuyển tri thức sang student TextCNN; temperature scaling làm confidence đáng tin hơn; McNemar và bootstrap kiểm tra kết luận có ý nghĩa không.
>
> Bốn kỹ thuật này giải quyết bốn vấn đề khác nhau: chia sẻ dữ liệu, tín hiệu miền, chi phí CPU, và độ tin cậy.

**Chuyển:** “Bây giờ mình đi vào kiến trúc cụ thể.”

---

## Slide 7 — Demo và ý nghĩa thực tế (0:35)

**Cue:** Demo có gì → bảng triage → thông điệp hỗ trợ con người.

**Lời nói:**

> Demo cho phép chọn teacher hoặc student. Kết quả trả về gồm cảm xúc, chủ đề, confidence đã calibration, top-2 chủ đề, keyword phát hiện được, latency và cảnh báo nếu câu có nhiều chủ đề.
>
> Bảng bên phải là phần có giá trị thực tế nhất: negative đi với lecturer thì xem lại giảng dạy; negative đi với facility thì kiểm tra phòng học, thiết bị; negative đi với training_program thì xem lại chương trình.
>
> Thông điệp của nhóm là: đây là công cụ hỗ trợ đọc và ưu tiên phản hồi, không thay thế đánh giá của con người.

**Chuyển:** “Sang phần 2: dữ liệu và hai nhánh mô hình.”

---

## Slide 8 — Phần 2: Dữ liệu & mô hình (0:15)

**Cue:** Chuyển ý ngắn.

**Lời nói:**

> Phần 2 đi vào dữ liệu, TextCNN, PhoBERT và keyword-aware head.

---

## Slide 9 — Dữ liệu và EDA (0:50)

**Cue:** 16.175 → mất cân bằng → p95 → max_len.

**Lời nói:**

> UIT-VSFC có 16.175 câu: 11.426 train, 1.583 dev và 3.166 test. Sentiment có 3 nhãn, topic có 4 nhãn.
>
> Dữ liệu rất mất cân bằng. Neutral chỉ khoảng 4% train; lecturer chiếm khoảng 71,5%. Facility gần như luôn tiêu cực: 474 trên 497 câu.
>
> Vì vậy nhóm dùng macro-F1 thay vì chỉ accuracy. Macro-F1 cho mỗi lớp trọng số như nhau, nên một lớp hiếm như neutral vẫn ảnh hưởng đến điểm.
>
> Về độ dài, p95 là 33 token. TextCNN dùng max_len 48; PhoBERT dùng max_len 128 vì tokenizer BPE tách từ thành subword.

**Chuyển:** “Nhánh đầu tiên là TextCNN.”

---

## Slide 10 — TextCNN (0:50)

**Cue:** Token → embedding → conv → max-pool → 300 → 256 → head.

**Lời nói:**

> TextCNN là nhánh nhẹ, huấn luyện hoàn toàn từ đầu.
>
> Token id `B×48` đi qua embedding 100 chiều thành `B×48×100`. Ba lớp convolution một chiều với kernel 3, 4, 5 học các cụm 3, 4, 5 token. Mỗi kernel có 100 filter, sau ReLU và max-pool theo thời gian.
>
> Ba vector pooled được concat thành `B×300`. Một lớp linear đưa về shared 256. Từ đây hai head cho ra 3 và 4 logit.
>
> Toàn bộ khoảng 0.41 triệu tham số. Ưu điểm là nhanh, nhẹ, phù hợp CPU. Nhược điểm là chỉ thấy ngữ cảnh cục bộ trong cửa sổ convolution, không thấy phụ thuộc xa như Transformer.

**Chuyển:** “Nhánh thứ hai là PhoBERT, phần mình muốn giải thích kỹ hơn.”

---

## Slide 11 — PhoBERT: kiến trúc và cách dùng (1:20)

**Cue:** PhoBERT là gì → tokenizer → 12 layer → `[CLS]` → frozen → head.

**Lời nói:**

> PhoBERT là mô hình ngôn ngữ tiền huấn luyện cho tiếng Việt, dựa trên kiến trúc RoBERTa. Bản base có 12 transformer layer, hidden size 768, 12 attention head và khoảng 135 triệu tham số.
>
> Tokenizer của PhoBERT là BPE học trên tiếng Việt. Vì vậy một từ có thể bị tách thành nhiều subword. Nhóm dùng max_len 128.
>
> Điểm khác biệt so với TextCNN là mỗi token sau 12 layer là một biểu diễn mang ngữ cảnh. Cùng một từ, nhưng ở câu khác nhau, có thể có vector khác nhau. Điều này giúp mô hình hiểu phủ định, mức độ và trật tự từ tốt hơn.
>
> Nhóm lấy vector `[CLS]` ở vị trí đầu, 768 chiều, làm đại diện cho toàn câu. Sau đó đi qua LayerNorm, linear 768 xuống 256, ReLU và dropout 0.3, rồi hai head.
>
> Điều quan trọng là encoder bị đóng băng. Nghĩa là không cập nhật trọng số, không backprop qua 135 triệu tham số. Nhóm chỉ trích `[CLS]` một lần và cache lại. Chỉ head khoảng 0.20 triệu tham số là được train.
>
> Vì sao frozen? Thứ nhất, môi trường chỉ có CPU. Thứ hai, 11.426 câu train là ít, fine-tune toàn bộ dễ overfit. Thứ ba, cache giúp mọi seed dùng cùng một biểu diễn, dễ tái lập hơn.
>
> Cái mất là mô hình không thích nghi được với miền mới. Hướng phát triển là fine-tune 1–2 layer cuối hoặc LoRA.

**Chuyển:** “Vậy keyword-aware head bổ sung gì cho PhoBERT?”

---

## Slide 12 — Keyword-aware head (0:55)

**Cue:** 12 features → concat 268 → topic head; keyword head → residual → aux loss.

**Lời nói:**

> Phân tích lỗi cho thấy các cụm như “giảng viên”, “cơ sở”, “vật chất”, “chương trình” là tín hiệu miền rất mạnh. Nhóm bổ sung 12 đặc trưng: với mỗi trong 4 topic, có ba loại: keyword có xuất hiện không, mật độ keyword trong câu, và keyword có nằm trong 3 token cuối không.
>
> Shared vector 256 chiều được concat với 12 chiều keyword thành 268, rồi đi vào topic head. Đồng thời keyword đi qua một keyword head 12 xuống 4, tạo residual cộng vào logit topic.
>
> Có thêm auxiliary loss với beta 0.5, buộc keyword head học trực tiếp từ keyword. Cách này giúp topic-F1 tăng khoảng 0.0205 và joint tăng khoảng 0.0199 so với PhoBERT frozen ở seed 42.
>
> Điểm cần cẩn thận: keyword chỉ là tín hiệu bổ sung. Nếu keyword xuất hiện trong ngữ cảnh khác nghĩa, mô hình có thể bị nhiễu. Vì vậy không thay thế hoàn toàn ngữ cảnh PhoBERT.

**Chuyển:** “Sang phần 3: kết quả và kiểm định.”

---

## Slide 13 — Phần 3: Kết quả & kết luận (0:15)

**Cue:** Chuyển ý.

**Lời nói:**

> Phần 3 trả lời ba câu: kết quả có tốt không, có bền vững không, và giới hạn ở đâu.

---

## Slide 14 — Kết quả test (seed 42) (1:00)

**Cue:** Setup → đọc 3 dòng → keyword-aware.

**Lời nói:**

> Nhóm chạy trên CPU, 3 seed, chọn model bằng dev và chỉ đánh giá test một lần cho cấu hình cuối.
>
> Bảng này là kết quả test ở seed 42, gồm 5 mô hình. Cột Sentiment F1 và Topic F1 là macro-F1; cột Joint là tỷ lệ câu mà cả sentiment và topic đều dự đoán đúng. Dòng đáng chú ý nhất là PhoBERT keyword-aware: sentiment 0.7788, topic 0.7633, joint 0.8054.
>
> So với PhoBERT frozen, sentiment gần như giữ nguyên, nhưng topic tăng từ 0.7428 lên 0.7633, joint tăng từ 0.7855 lên 0.8054. Đây là lý do nhóm tập trung vào keyword-aware thay vì chỉ dùng frozen.
>
> TextCNN multi-task đạt joint 0.7552, thấp hơn PhoBERT nhưng nhẹ hơn rất nhiều. Câu hỏi đặt ra là kết quả này có ổn định qua seed khác không.

**Chuyển:** “Đó là lý do nhóm chạy 3 seed.”

---

## Slide 15 — Kết quả 3 seed (0:50)

**Cue:** Mean ± std → keyword-aware tốt nhất → phương sai joint.

**Lời nói:**

> Đây là trung bình trên 3 seed. Keyword-aware đạt 0.7760 sentiment, 0.7597 topic và 0.7989 joint.
>
> TextCNN multi-task đạt 0.7559 / 0.7508 / 0.7654. PhoBERT frozen đạt 0.7679 / 0.7388 / 0.7612.
>
> Keyword-aware tốt nhất cả ba metric trung bình. Điểm đáng chú ý là độ lệch chuẩn joint của keyword-aware chỉ khoảng 0.0059, thấp hơn frozen khoảng 0.0291. Tức là không chỉ tốt hơn, mà còn ổn định hơn.

**Chuyển:** “Nhưng tốt hơn trên trung bình chưa đủ; cần kiểm định thống kê.”

---

## Slide 16 — Kiểm định thống kê (0:50)

**Cue:** McNemar + bootstrap → topic/joint nhất quán → sentiment chưa đủ.

**Lời nói:**

> Nhóm dùng McNemar cho dự đoán đúng/sai theo cặp, và bootstrap để kiểm tra khoảng tin cậy của chênh lệch.
>
> Kết quả chính: keyword-aware so với frozen, topic và joint đều nhất quán qua 3 seed, cả McNemar và CI đều 3/3. Keyword-aware so với TextCNN, joint cũng nhất quán 3/3.
>
> Riêng sentiment, McNemar có 3/3 nhưng CI chỉ 1/3. Vì vậy nhóm không tuyên bố sentiment tốt hơn một cách chắc chắn. Đây là cách báo cáo trung thực: cái gì chắc thì nói chắc, cái gì chưa đủ thì nói chưa đủ.
>
> Lưu ý là p-value chưa hiệu chỉnh; nếu Bonferroni thì alpha khoảng 0.0028.

**Chuyển:** “Một câu hỏi thực tế: làm sao chạy nhanh trên CPU? Đó là distillation.”

---

## Slide 17 — Distillation (1:00)

**Cue:** Teacher → student → thông số → trade-off.

**Lời nói:**

> Teacher là PhoBERT keyword-aware, chính xác nhưng nặng. Student là TextCNN multi-task, nhẹ hơn rất nhiều.
>
> Nhóm dùng soft label của teacher để train student, kết hợp hard label và KL divergence với temperature 2.
>
> Kết quả 3 seed: teacher 0.7760 / 0.7597 / 0.7989; hard-label TextCNN 0.7559 / 0.7508 / 0.7654; distilled 0.7627 / 0.7607 / 0.7766.
>
> Student có topic-F1 0.7607, gần như ngang teacher, nhưng joint thấp hơn. Đổi lại, student chỉ có 407 nghìn tham số, 1.55 MB, 2.30 ms mỗi câu. Teacher 135 triệu tham số, 515 MB, 63.68 ms mỗi câu. Student nhỏ hơn khoảng 332 lần và nhanh hơn khoảng 27.6 lần.
>
> Mục tiêu của distillation không phải vượt teacher, mà là trade-off hợp lý để triển khai trên CPU.

**Chuyển:** “Ngoài độ chính xác, nhóm còn kiểm tra độ tin cậy và độ bền.”

---

## Slide 18 — Calibration và robustness (0:50)

**Cue:** ECE giảm → mất dấu yếu nhất → student bền hơn.

**Lời nói:**

> Calibration đo xem confidence có khớp với độ chính xác không. Trước calibration, student overconfident: ECE sentiment 0.0658, topic 0.0805. Sau temperature scaling, giảm còn 0.0166 và 0.0145. Accuracy không đổi.
>
> Robustness kiểm tra khi input bị nhiễu. Điểm yếu lớn nhất là mất dấu: topic-F1 giảm còn 0.1517 ở teacher và 0.1165 ở student.
>
> Teacher nhạy với emoji và đảo trật tự từ; student bền vững hơn ở hai perturbation này. Hàm ý là cần chuẩn hóa input và bổ sung augmentation trước khi triển khai thực tế.

**Chuyển:** “Tổng kết lại những gì làm được và chưa làm được.”

---

## Slide 19 — Hạn chế và kết luận (0:45)

**Cue:** Hạn chế → kết quả chính → hướng phát triển.

**Lời nói:**

> Hạn chế: PhoBERT chưa fine-tune, dataset nhỏ và chỉ một miền, topic là single-label, teencode và mất dấu còn yếu, chưa có CI/Docker/API.
>
> Kết quả chính: keyword-aware đạt 0.7760 / 0.7597 / 0.7989; topic và joint cải thiện nhất quán so với frozen; distilled student nhỏ hơn 332 lần, nhanh hơn 27.6 lần; demo có calibration và cảnh báo multi-topic.
>
> Hướng phát triển: fine-tune 1–2 layer hoặc LoRA, multi-label annotation, cross-domain test, data augmentation, API/Docker.
>
> Thông điệp cuối: từ một bài toán phân loại, nhóm đã xây một pipeline có thể đo, kiểm định, nén và triển khai trên CPU.

**Chuyển:** “Mình cảm ơn thầy và các bạn, mời câu hỏi.”

---

## Slide 20 — Q&A (1:00)

**Lời nói:**

> Cảm ơn thầy và các bạn đã lắng nghe. Mình sẵn sàng nhận câu hỏi.

---

# PHẦN B — GIẢI THÍCH MÔ HÌNH CHI TIẾT

Phần này không cần đọc trên slide. Dùng để hiểu và trả lời câu hỏi.

## B.1. Bức tranh tổng thể

Mô hình có 4 phần:

1. **Tokenizer**: biến câu thành chuỗi id.
2. **Encoder**: TextCNN hoặc PhoBERT, tạo vector đại diện.
3. **Shared projection**: đưa vector về cùng 256 chiều.
4. **Hai head**: sentiment 3 lớp, topic 4 lớp.

Riêng topic có thêm **keyword branch**:

- 12 đặc trưng từ khóa.
- Concat với shared thành 268 chiều.
- Một keyword head 12 → 4 tạo residual.
- Auxiliary loss buộc keyword head học từ keyword.

Điểm cần nhớ: **encoder PhoBERT là pretrained, nhưng phần đầu phân loại và keyword là do nhóm tự xây**.

## B.2. Input và tokenizer

### TextCNN

- Câu được tách từ bằng `underthesea`.
- Vocabulary chỉ fit trên train.
- Mỗi token thành một id.
- Pad/truncate về 48.
- Tensor: `B×48`.

### PhoBERT

- Câu đã tách từ được đưa vào tokenizer BPE của `vinai/phobert-base`.
- Một từ có thể thành nhiều subword.
- Có `input_ids` và `attention_mask`.
- Pad/truncate về 128.
- Tensor: `B×128`.

Vì sao khác max_len? Vì BPE tạo nhiều token hơn, và PhoBERT được pretrain với độ dài dài hơn. Dùng 48 cho PhoBERT sẽ cắt mất ngữ cảnh.

## B.3. TextCNN từng bước

### B.3.1. Embedding

Mỗi token id được ánh xạ thành vector 100 chiều:

```text
B×48 → B×48×100
```

Embedding được học từ đầu, không dùng pretrained.

### B.3.2. Convolution

Có ba lớp Conv1D:

- kernel 3: bắt cụm 3 token.
- kernel 4: bắt cụm 4 token.
- kernel 5: bắt cụm 5 token.

Mỗi kernel có 100 filter. Với câu dài 48, output theo thời gian là:

```text
kernel 3 → B×100×46
kernel 4 → B×100×45
kernel 5 → B×100×44
```

### B.3.3. ReLU và max-pool

Sau convolution, ReLU tạo phi tuyến. Max-pool theo trục thời gian giữ tín hiệu mạnh nhất của mỗi filter:

```text
B×100×46 → B×100
B×100×45 → B×100
B×100×44 → B×100
```

### B.3.4. Concat

Ba vector 100 chiều được nối:

```text
B×100 + B×100 + B×100 → B×300
```

### B.3.5. Shared projection

Một lớp linear đưa 300 về 256:

```text
B×300 → B×256
```

Sau đó dropout 0.5.

### B.3.6. Hai head

- Sentiment: `256 → 3`.
- Topic: `256 → 4`.

### B.3.7. Vì sao TextCNN nhẹ?

- Không có pretrained encoder.
- Chỉ khoảng 0.41 triệu tham số.
- Convolution rất nhanh trên CPU.

Nhược điểm: chỉ thấy cụm cục bộ, không thấy quan hệ xa.

## B.4. PhoBERT từng bước

### B.4.1. PhoBERT là gì?

PhoBERT là encoder tiếng Việt dựa trên RoBERTa:

- 12 transformer layer.
- Hidden size 768.
- 12 attention head.
- Khoảng 135 triệu tham số.
- Tokenizer BPE tiếng Việt.
- Pretrain bằng masked language modeling.

### B.4.2. Self-attention hiểu đơn giản

Ở mỗi layer, mỗi token nhìn các token khác trong câu để cập nhật biểu diễn của mình. Vì vậy cùng một từ có thể mang nghĩa khác nhau tùy ngữ cảnh.

Ví dụ:

- “giảng viên” trong câu khen và câu chê vẫn là cùng một từ, nhưng vector sau PhoBERT có thể khác nhau vì xung quanh có “nhiệt tình” hoặc “khó tính”.

### B.4.3. `[CLS]` là gì?

`[CLS]` là token đặc biệt ở đầu câu. Sau 12 layer, vector `[CLS]` được dùng làm đại diện mức câu:

```text
B×128×768 → B×768
```

Đây là cách đơn giản, ít tham số. Mean-pooling hoặc attention-pooling là hướng thay thế.

### B.4.4. Frozen nghĩa là gì?

- Trọng số PhoBERT không thay đổi.
- Không có gradient đi qua encoder.
- Chỉ trích `[CLS]` một lần.
- Cache thành file `.npy` cho train/dev/test.

Vì sao?

- CPU-only.
- 11.426 câu train là nhỏ.
- Fine-tune 135M tham số rất chậm và dễ overfit.
- Cache giúp tái lập tốt hơn.

### B.4.5. Head phân loại

```text
[CLS] B×768
→ LayerNorm
→ Linear 768→256
→ ReLU
→ Dropout 0.3
→ Sentiment head 256→3
→ Topic head 256→4
```

Head chỉ khoảng 0.20 triệu tham số trainable.

### B.4.6. Đánh đổi

- Ưu: ngữ cảnh tốt, tiếng Việt, chất lượng cao hơn TextCNN.
- Nhược: 135M tham số, 63.68 ms/câu, không thích nghi miền.
- Hướng phát triển: fine-tune 1–2 layer hoặc LoRA.

## B.5. Multi-task loss

Loss cơ bản:

```text
L = L_s + λ_t · L_t
```

Trong đó:

- `L_s`: cross-entropy cho sentiment.
- `L_t`: cross-entropy cho topic.
- `λ_t`: trọng số topic, nhóm dùng 1.

Khi có keyword:

```text
L = L_s + λ_t · L_t + β · L_kw
```

- `L_kw`: loss của keyword head.
- `β = 0.5`.

Vì sao multi-task?

- Một encoder, hai head.
- Chia sẻ biểu diễn.
- Một lần suy luận cho cả hai output.
- Rủi ro: negative transfer nếu hai task không thật sự bổ trợ.

## B.6. Keyword-aware head

### B.6.1. 12 đặc trưng

Với mỗi trong 4 topic:

1. **Presence**: keyword có xuất hiện không.
2. **Density**: số keyword / số token.
3. **Last-3 presence**: keyword có nằm trong 3 token cuối không.

Tổng: 4 × 3 = 12.

### B.6.2. Luồng dữ liệu

```text
z B×256 + k B×12
concat:
   u B×268 → topic head → logits B×4

k B×12 → keyword head → logits B×4
```

Topic logits cuối:

```text
ℓ_t = W_t · [z; k] + b_t + α · W_k · k
```

### B.6.3. Vì sao giúp?

- Keyword là bằng chứng từ vựng rõ ràng.
- Topic head vẫn học ngữ cảnh.
- Keyword head tạo residual, dễ học tín hiệu trực tiếp.
- Auxiliary loss buộc keyword head không bị “chết”.

### B.6.4. Rủi ro

- Keyword xuất hiện trong ngữ cảnh khác nghĩa.
- Keyword list phụ thuộc train.
- Nếu lạm dụng, mô hình học shortcut.

## B.7. Bảng tensor shape

| Thành phần | Shape |
|---|---|
| TextCNN input | `B×48` |
| TextCNN embedding | `B×48×100` |
| TextCNN sau max-pool | `B×300` |
| PhoBERT input | `B×128` |
| PhoBERT last hidden | `B×128×768` |
| PhoBERT `[CLS]` | `B×768` |
| Shared hidden | `B×256` |
| Keyword features | `B×12` |
| Topic concat | `B×268` |
| Sentiment logits | `B×3` |
| Topic logits | `B×4` |

## B.8. Bảng tham số

| Thành phần | Tham số | Trạng thái |
|---|---:|---|
| PhoBERT encoder | khoảng 135.0M | frozen |
| Head PhoBERT | khoảng 0.20M | trainable |
| TextCNN | khoảng 0.41M | trainable |
| Student distilled | 407.055 | trainable |

## B.9. Vì sao chọn thiết kế này?

- **TextCNN**: baseline nhẹ, train từ đầu, kiểm tra multi-task có giúp không.
- **PhoBERT frozen**: tận dụng pretrained nhưng không fine-tune vì CPU.
- **Keyword-aware**: bổ sung tín hiệu miền mà PhoBERT frozen có thể bỏ qua.
- **Distillation**: giữ chất lượng gần teacher nhưng chạy nhanh trên CPU.
- **Calibration + robustness**: kiểm tra mô hình có đáng tin và bền không, không chỉ accuracy.

---

## B.10. Ví dụ tính toán end-to-end

> **Lưu ý:** đây là ví dụ đồ chơi để tính tay. Kiến trúc thật dùng embedding 100 chiều, 100 filter, kernel 3/4/5, shared 256, PhoBERT `[CLS]` 768 và 12 keyword. Các số dưới đây **không phải output của checkpoint thật**; mục đích là thấy rõ phép tính đi qua từng khối.

### B.10.1. Câu đầu vào và token

Câu ví dụ:

```text
"phòng học thiếu máy"
```

Giả sử tokenizer tách thành 4 token:

```text
["phòng", "học", "thiếu", "máy"]
```

Ánh xạ id:

```text
phòng = 12
học   = 7
thiếu = 21
máy   = 15
```

Tensor đầu vào:

```text
input_ids = [[12, 7, 21, 15]]    shape B×L = 1×4
```

Nhãn thật:

```text
sentiment = negative
topic     = facility
```

### B.10.2. TextCNN: embedding

Giảm embedding còn 3 chiều để tính tay:

| Token | Vector 3 chiều |
|---|---|
| phòng | `[0.2, -0.1, 0.4]` |
| học | `[0.0, 0.3, 0.1]` |
| thiếu | `[-0.3, 0.2, 0.0]` |
| máy | `[0.1, -0.2, 0.5]` |

Ma trận embedding:

```text
E = [[ 0.2, -0.1,  0.4],
     [ 0.0,  0.3,  0.1],
     [-0.3,  0.2,  0.0],
     [ 0.1, -0.2,  0.5]]    shape 4×3
```

### B.10.3. TextCNN: convolution

Giảm còn kernel 2, một filter:

```text
w = [0.5, -0.2, 0.3, 0.5, -0.2, 0.3]
b = 0.1
```

Có 3 cửa sổ:

**Cửa sổ 1: phòng + học**

```text
[0.2, -0.1, 0.4, 0.0, 0.3, 0.1]
```

Tích vô hướng:

```text
0.2·0.5 + (-0.1)·(-0.2) + 0.4·0.3
+ 0.0·0.5 + 0.3·(-0.2) + 0.1·0.3
= 0.10 + 0.02 + 0.12 + 0.00 - 0.06 + 0.03
= 0.21
```

Cộng bias:

```text
0.21 + 0.1 = 0.31
```

ReLU:

```text
ReLU(0.31) = 0.31
```

**Cửa sổ 2: học + thiếu**

```text
0.0·0.5 + 0.3·(-0.2) + 0.1·0.3
+ (-0.3)·0.5 + 0.2·(-0.2) + 0.0·0.3
= 0 - 0.06 + 0.03 - 0.15 - 0.04 + 0
= -0.22
```

Cộng bias:

```text
-0.22 + 0.1 = -0.12
```

ReLU:

```text
ReLU(-0.12) = 0
```

**Cửa sổ 3: thiếu + máy**

```text
(-0.3)·0.5 + 0.2·(-0.2) + 0.0·0.3
+ 0.1·0.5 + (-0.2)·(-0.2) + 0.5·0.3
= -0.15 - 0.04 + 0 + 0.05 + 0.04 + 0.15
= 0.05
```

Cộng bias:

```text
0.05 + 0.1 = 0.15
```

ReLU:

```text
ReLU(0.15) = 0.15
```

Max-pool:

```text
max(0.31, 0, 0.15) = 0.31
```

Vậy vector sau pooling (ví dụ 1 filter):

```text
p = [0.31]
```

Trong mô hình thật, có 3 kernel × 100 filter, nên vector là 300 chiều.

### B.10.4. Shared projection

Giảm shared còn 2 chiều:

```text
W_s = [[ 0.8, -0.5]]
b_s = [0.1, 0.2]
```

Tính:

```text
z1 = 0.31·0.8 + 0.1 = 0.248 + 0.1 = 0.348
z2 = 0.31·(-0.5) + 0.2 = -0.155 + 0.2 = 0.045
```

ReLU:

```text
z = [0.348, 0.045]
```

### B.10.5. Sentiment head và softmax

Giả sử trọng số:

```text
negative: [1.0, -0.2], bias 0.1
neutral:  [-0.1, 0.5], bias 0.0
positive: [0.2, 0.1], bias -0.1
```

Logits:

```text
negative = 1.0·0.348 + (-0.2)·0.045 + 0.1 = 0.439
neutral  = -0.1·0.348 + 0.5·0.045 + 0.0 = -0.0123
positive = 0.2·0.348 + 0.1·0.045 - 0.1 = -0.0259
```

Softmax:

```text
e^0.439   = 1.551
e^-0.0123 = 0.9878
e^-0.0259 = 0.9744
tổng      = 3.5132

P(negative) = 1.551 / 3.5132 = 0.4415
P(neutral)  = 0.9878 / 3.5132 = 0.2812
P(positive) = 0.9744 / 3.5132 = 0.2773
```

Dự đoán: `negative`, confidence `0.4415`.

Loss sentiment:

```text
L_s = -ln(0.4415) = 0.817
```

### B.10.6. Topic head và softmax

Giả sử trọng số:

```text
lecturer:         [0.1, 0.2],  bias 0.0
training_program: [-0.1, 0.1], bias 0.0
facility:         [1.0, -0.2], bias 0.1
others:           [0.0, 0.3],  bias -0.1
```

Logits:

```text
lecturer         = 0.1·0.348 + 0.2·0.045 + 0.0 = 0.0438
training_program = -0.1·0.348 + 0.1·0.045 + 0.0 = -0.0303
facility         = 1.0·0.348 + (-0.2)·0.045 + 0.1 = 0.439
others           = 0.0·0.348 + 0.3·0.045 - 0.1 = -0.0865
```

Softmax:

```text
e^0.0438  = 1.0448
e^-0.0303 = 0.9702
e^0.439   = 1.5510
e^-0.0865 = 0.9171
tổng      = 4.4831

P(lecturer)         = 0.2331
P(training_program) = 0.2164
P(facility)         = 0.3460
P(others)           = 0.2046
```

Dự đoán: `facility`, confidence `0.3460`.

Loss topic:

```text
L_t = -ln(0.3460) = 1.061
```

### B.10.7. Multi-task loss

Với `λ_t = 1`:

```text
L = L_s + 1·L_t
  = 0.817 + 1.061
  = 1.878
```

Đây là loss tại một mẫu. Khi train, loss được lấy trung bình trên batch.

### B.10.8. Keyword-aware: tính residual

Giả sử 3 keyword feature đồ chơi cho facility:

```text
k = [1.0, 0.25, 1.0]
```

Ý nghĩa:

- `1.0`: có keyword facility.
- `0.25`: mật độ keyword.
- `1.0`: keyword nằm trong 3 token cuối.

Keyword head cho facility:

```text
w_fac = [0.6, 0.2, 0.4]
b_fac = 0.05

logit_kw_fac = 0.6·1.0 + 0.2·0.25 + 0.4·1.0 + 0.05
             = 0.6 + 0.05 + 0.4 + 0.05
             = 1.10
```

Giả sử keyword logits cho 3 topic còn lại:

```text
lecturer         = -0.175
training_program = 0.050
facility         = 1.100
others           = -0.275
```

Cộng residual vào topic logits gốc:

```text
lecturer         = 0.0438 - 0.175  = -0.1312
training_program = -0.0303 + 0.050 = 0.0197
facility         = 0.439 + 1.100   = 1.539
others           = -0.0865 - 0.275 = -0.3615
```

Softmax mới:

```text
e^-0.1312 = 0.8771
e^0.0197  = 1.0199
e^1.539   = 4.660
e^-0.3615 = 0.6966
tổng      = 7.2536

P(facility) = 4.660 / 7.2536 = 0.6425
```

Loss topic mới:

```text
L_t' = -ln(0.6425) = 0.442
```

Auxiliary loss cho keyword head:

```text
P_kw(facility) = 0.5313
L_kw = -ln(0.5313) = 0.632
```

Tổng loss với `β = 0.5`:

```text
L = 0.817 + 0.442 + 0.5·0.632
  = 0.817 + 0.442 + 0.316
  = 1.575
```

So với loss multi-task không keyword `1.878`, ví dụ này giảm còn `1.575` vì keyword đẩy facility lên.

### B.10.9. Nhánh PhoBERT: ví dụ head

Không thể tính tay 12 layer × 768 chiều. Giả lập vector `[CLS]` sau encoder còn 4 chiều:

```text
h = [0.5, -0.2, 0.3, 0.1]
```

Giả sử linear 4→2:

```text
W = [[0.6, -0.4, 0.2, 0.1],
     [0.1,  0.5, -0.3, 0.2]]
b = [0.0, 0.1]
```

Tính:

```text
z1 = 0.5·0.6 + (-0.2)·(-0.4) + 0.3·0.2 + 0.1·0.1 + 0.0
   = 0.30 + 0.08 + 0.06 + 0.01
   = 0.45

z2 = 0.5·0.1 + (-0.2)·0.5 + 0.3·(-0.3) + 0.1·0.2 + 0.1
   = 0.05 - 0.10 - 0.09 + 0.02 + 0.10
   = -0.02
```

ReLU:

```text
z = [0.45, 0]
```

Sentiment logits với cùng trọng số:

```text
negative = 1.0·0.45 + (-0.2)·0 + 0.1 = 0.550
neutral  = -0.1·0.45 + 0.5·0 + 0.0 = -0.045
positive = 0.2·0.45 + 0.1·0 - 0.1 = -0.010
```

Softmax:

```text
e^0.550  = 1.7333
e^-0.045 = 0.9560
e^-0.010 = 0.9900
tổng      = 3.6793

P(negative) = 0.4711
```

Kết quả vẫn là negative, nhưng đây chỉ là ví dụ đồ chơi cho phần head; 12 layer thật tạo ra `h` 768 chiều.

### B.10.10. Bảng tóm tắt end-to-end

| Bước | Shape thật | Giá trị ví dụ |
|---|---|---|
| Input ids | `1×48` | `[12, 7, 21, 15]` |
| Embedding | `1×48×100` | `1×4×3` |
| Conv + max-pool | `1×300` | `[0.31]` |
| Shared | `1×256` | `[0.348, 0.045]` |
| Sentiment logits | `1×3` | `[0.439, -0.0123, -0.0259]` |
| Topic logits | `1×4` | `[0.0438, -0.0303, 0.439, -0.0865]` |
| Sentiment softmax | `1×3` | `[0.4415, 0.2812, 0.2773]` |
| Topic softmax | `1×4` | `[0.2331, 0.2164, 0.3460, 0.2046]` |
| Keyword features | `1×12` | `[1.0, 0.25, 1.0]` |
| Keyword logits | `1×4` | `[-0.175, 0.050, 1.100, -0.275]` |
| Final topic softmax | `1×4` | facility `0.6425` |
| Multi-task loss | scalar | `1.878` |
| Loss có keyword | scalar | `1.575` |

**Kết luận của ví dụ:** mô hình đi từ token → embedding → convolution → pooling → shared → hai head → softmax → loss. Keyword branch cộng thêm bằng chứng từ vựng vào topic head. Trong mô hình thật, các con số lớn hơn rất nhiều, nhưng luồng tính toán giữ nguyên.

# PHẦN C — CÂU HỎI DỰ PHÒNG

## C.1. Vì sao không fine-tune PhoBERT?

Vì môi trường CPU-only, fine-tune 135M tham số rất chậm và khó lặp lại. Dữ liệu train 11.426 câu cũng nhỏ, dễ overfit. Nhóm chọn frozen + head để đảm bảo tái lập. Fine-tune 1–2 layer hoặc LoRA là hướng phát triển.

## C.2. Vì sao TextCNN multi-task không tốt hơn single-task?

Hai task có tương quan nhưng không đồng nhất. Hidden 256 nhỏ, có thể xảy ra negative transfer. Kết quả này được báo cáo trung thực, không tô hồng multi-task.

## C.3. Vì sao câu hai chủ đề không ra 50/50?

Vì bài toán là single-label, softmax buộc chọn một. Muốn 50/50 cần multi-label annotation và sigmoid head. Demo đã cảnh báo multi-topic + top-2.

## C.4. Vì sao test chỉ đánh giá một lần?

Để tránh tune trên test. Model chọn bằng dev; test chỉ dùng cho cấu hình cuối.

## C.5. Vì sao distillation?

Teacher chính xác nhưng nặng. Student nhỏ hơn 332 lần, nhanh hơn 27.6 lần, phù hợp CPU. Mục tiêu là trade-off, không phải vượt teacher.

## C.6. Vì sao dùng `[CLS]` thay vì mean-pooling?

`[CLS]` đơn giản, ít tham số, đã được pretraining học. Mean-pooling là hướng thay thế cần thử.

## C.7. Vì sao keyword-aware tăng topic nhưng sentiment gần như không đổi?

Keyword được thiết kế cho topic. Sentiment head không nhận keyword, nên gần như giữ nguyên. Đây là thiết kế có chủ đích.

## C.8. Điểm mạnh nhất của đề tài?

Không chỉ train model: có baseline, 3 seed, kiểm định, calibration, robustness, distillation và demo. Biết rõ giới hạn.

---

# PHẦN D — CHECKLIST TRƯỚC KHI THUYẾT TRÌNH

- [ ] Mở đúng file `slides/main.pdf`, đúng 20 slide.
- [ ] Kiểm tra font Arial/Times New Roman hiển thị đúng.
- [ ] Tập nói slide 5, 11, 12 ít nhất 2 lần.
- [ ] Chuẩn bị sẵn câu trả lời cho “vì sao frozen?” và “vì sao single-label?”.
- [ ] Canh thời gian: hết phần 1 trước 4:15, hết phần 2 trước 7:30.
- [ ] Dành 1 phút cuối cho Q&A.
- [ ] Mang theo bản PDF và một bản in dự phòng.

---

# PHẦN E — BẢN NÓI NGẮN NẾU BỊ QUÁ GIỜ

Nếu đang chậm tiến độ, dùng các câu chốt sau:

- Slide 3: “UIT-VSFC có 16.175 câu, hai nhãn cho mỗi câu.”
- Slide 4: “Bài toán là hai output, bốn mục tiêu, và giới hạn single-label.”
- Slide 5: “Một encoder, shared 256, hai head, keyword bổ sung cho topic.”
- Slide 6: “Bốn kỹ thuật: multi-task, keyword, frozen PhoBERT, distillation/calibration/stats.”
- Slide 9: “Dữ liệu mất cân bằng, nên dùng macro-F1.”
- Slide 10: “TextCNN nhẹ, nhanh, nhưng chỉ thấy ngữ cảnh cục bộ.”
- Slide 11: “PhoBERT frozen cho ngữ cảnh tốt, chỉ train head 0.20M.”
- Slide 12: “Keyword tăng topic và joint, nhưng không thay thế ngữ cảnh.”
- Slide 14: “Keyword-aware đạt 0.7788 / 0.7633 / 0.8054 ở seed 42.”
- Slide 15: “Qua 3 seed, keyword-aware vẫn tốt nhất và ổn định hơn.”
- Slide 16: “Topic và joint nhất quán; sentiment chưa đủ bằng chứng.”
- Slide 17: “Student nhỏ hơn 332 lần, nhanh hơn 27.6 lần.”
- Slide 18: “Calibration giảm ECE mạnh; mất dấu là điểm yếu nhất.”
- Slide 19: “Đã xây pipeline có thể đo, kiểm định, nén và triển khai trên CPU.”
