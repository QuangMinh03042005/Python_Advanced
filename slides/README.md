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

19 slide, 16:9, một người trình bày:

1. Bìa có khung
2. **Phần 1 — Bài toán & giải pháp**
3. Bối cảnh và bộ dữ liệu UIT-VSFC
4. Bài toán và mục tiêu
5. Kiến trúc mô hình tự xây
6. Demo và ý nghĩa thực tế
7. **Phần 2 — Dữ liệu & mô hình**
8. EDA: dữ liệu định hướng thiết kế
9. TextCNN
10. PhoBERT: kiến trúc và cách dùng
11. Keyword-aware head
12. **Phần 3 — Kết quả & kết luận**
13. Thực nghiệm và kết quả chính
14. Kết quả 3 seed
15. Kiểm định thống kê
16. Distillation
17. Calibration và robustness
18. Hạn chế và kết luận
19. Q&A

## Kịch bản đọc trước

- `presentation_script.md`: bản Markdown đầy đủ.
- `presentation_script.docx`: bản Word để đọc/in.
- `presentation_script.pdf`: bản PDF 18 trang.
