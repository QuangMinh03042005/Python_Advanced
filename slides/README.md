# Slide thuyết trình

- `main.tex`: nguồn Beamer.
- `main.pdf`: bản đã compile.
- `presentation_plan.md`: kịch bản 1 người trình bày trong 15 phút.

## Compile

Yêu cầu XeLaTeX và font Arial/Times New Roman.

```powershell
cd slides
xelatex -interaction=nonstopmode main.tex
xelatex -interaction=nonstopmode main.tex
```

Chạy hai lần để cập nhật tổng số slide và tham chiếu.

## Nội dung

18 slide, 16:9, một người trình bày:

1. Bìa có khung
2. **Phần 1 — Bài toán & giải pháp**
3. Bài toán và mục tiêu
4. Kiến trúc mô hình tự xây
5. Demo và ý nghĩa thực tế
6. **Phần 2 — Dữ liệu & mô hình**
7. Dữ liệu và EDA
8. TextCNN
9. PhoBERT: kiến trúc và cách dùng
10. Keyword-aware head
11. **Phần 3 — Kết quả & kết luận**
12. Thực nghiệm và kết quả chính
13. Kết quả 3 seed
14. Kiểm định thống kê
15. Distillation
16. Calibration và robustness
17. Hạn chế và kết luận
18. Q&A

## Kịch bản đọc trước

- `presentation_script.md`: bản Markdown đầy đủ.
- `presentation_script.docx`: bản Word để đọc/in.
- `presentation_script.pdf`: bản PDF 12 trang.
