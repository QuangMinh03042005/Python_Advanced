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

20 slide, 16:9, một người trình bày:

1. Bìa có khung
2. **Phần 1 — Bài toán & giải pháp**
3. Bối cảnh và bộ dữ liệu UIT-VSFC
4. Bài toán và mục tiêu
5. Kiến trúc mô hình tự xây
6. Các kỹ thuật cốt lõi
7. Demo và ý nghĩa thực tế
8. **Phần 2 — Dữ liệu & mô hình**
9. EDA: dữ liệu định hướng thiết kế
10. TextCNN
11. PhoBERT: kiến trúc và cách dùng
12. Keyword-aware head
13. **Phần 3 — Kết quả & kết luận**
14. Thực nghiệm và kết quả chính
15. Kết quả 3 seed
16. Kiểm định thống kê
17. Distillation
18. Calibration và robustness
19. Hạn chế và kết luận
20. Q&A

## Kịch bản đọc trước

- `presentation_script.md`: bản Markdown đầy đủ.
- `presentation_script.docx`: bản Word để đọc/in.
- `presentation_script.pdf`: bản PDF 18 trang.
