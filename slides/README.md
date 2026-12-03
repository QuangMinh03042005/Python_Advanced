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

17 slide, 16:9, một người trình bày:

1. Bìa có khung
2. **Phần 1 — Bài toán & giải pháp**
3. Bài toán và mục tiêu
4. Pipeline tổng quan
5. Demo và ý nghĩa thực tế
6. **Phần 2 — Dữ liệu & mô hình**
7. Dữ liệu và EDA
8. Multi-task và TextCNN
9. PhoBERT + keyword-aware
10. **Phần 3 — Kết quả & kết luận**
11. Thực nghiệm và kết quả chính
12. Kết quả 3 seed
13. Kiểm định thống kê
14. Distillation
15. Calibration và robustness
16. Hạn chế và kết luận
17. Q&A
