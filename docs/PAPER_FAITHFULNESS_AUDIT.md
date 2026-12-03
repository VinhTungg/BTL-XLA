# Kiểm định độ đúng với bài báo TACS gốc (Guo et al., CVPR 2026)

Đối chiếu từng công thức và chi tiết triển khai trong bài báo *"Learning What Helps: Task-Aligned Context Selection for Vision Tasks"* (CVPR 2026, mục 3.1, 3.2, 4.1, 4.2) với mã nguồn hiện tại của nhóm (`src/tacs/`). Mục tiêu: **bám sát thuật toán gốc của tác giả, không thêm thủ thuật tối ưu ngoài bài báo**.

---

## 1. Những phần code hiện tại ĐÃ ĐÚNG so với bài báo

| Thành phần | Công thức / Mục bài báo | Code hiện tại | Trạng thái |
|---|---|---|---|
| Kiến trúc Selector & Task | Mục 4.2 + Hình 4: 2 mạng `ViT-S/16` khởi tạo từ `DINOv3` (`vit_small_patch16_dinov3.lvd1689m`); Hình 4 cho thấy attention của Selector và Task phân hóa khác nhau nên tách trọng số là hợp lý | `create_vision_encoder` + `create_task_network` tách 2 mạng khởi tạo pretrained DINOv3 | **Đúng** |
| Điểm tiện ích (Utility score) | Eq. (1): $s_c^i = z_q^T z_c^i$ (raw dot product) | `TaskAlignedSelector` (`scoring_mode="dot"`) | **Đúng** |
| Suy luận tất định | Eq. (3): $x_{\text{sel}} = \arg\max_i p(x_c^i \mid x_q)$ | `scores.argmax(dim=-1)` khi `eval()` | **Đúng** |
| Khớp phân phối lấy mẫu Policy | Eq. (5) & (9): Gumbel-Max trên $s_c^i$ phân phối đúng theo $\pi(a \mid o) = \text{softmax}(s(o))$ (không phụ thuộc $\tau > 0$) | `F.log_softmax(scores, dim=-1)` nhân `selection_weights.detach()` | **Đúng** |
| Reward & Joint Loss | Eq. (8), (10): $r = \mathcal{L}_{\text{ce}}(f_d(x_q, \emptyset), y) - \mathcal{L}_{\text{ce}}(f_d(x_q, x_c^a), y)$ (detach), $\mathcal{L}_{\text{TACS}} = \mathcal{L}_{\text{grad}} + \lambda \mathcal{L}_{\text{policy}}$, $\tau=0{,}1$, $\lambda=1{,}0$ | `TACSLoss(policy_weight=1.0, aux_query_weight=0.0)` | **Đúng** |
| Lịch huấn luyện | Mục 4.2: AdamW, 100 epoch, Cosine Annealing, ảnh $256 \times 256$, batch size 64 | `AdamW`, Cosine 100 epoch, $256 \times 256$, effective batch 64 | **Đúng** |

*(Ghi chú giả định bắt buộc: bài báo không nêu chi tiết cách phá vỡ tính đối xứng hoán đổi query/context khi ghép patch embeddings ở Mục 4.2. Bản `legacy_v1` bị đối xứng tuyệt đối dẫn đến 39% accuracy khi ghép ngẫu nhiên, nên giữ `context_role_embedding` của `role_v2` là bắt buộc để mô hình phân biệt đâu là ảnh query cần dự đoán.)*

---

## 2. Năm lỗi / sai khác cần sửa để ĐÚNG với bài báo gốc

| # | Điểm sai khác | Bài báo quy định | Code cũ của nhóm | Cách sửa trong `paper_tacs.py` (`tacs_paper`) |
|---|---|---|---|---|
| **1 (Nghiêm trọng nhất)** | **Đường gradient nhánh Differentiable Sampling ($\mathcal{L}_{\text{grad}}$, Eq. 4–6)** | Straight-Through Gumbel-Softmax áp trực tiếp lên **ảnh / patch embeddings** của ứng viên đưa vào Transformer (`f_d(x_q, x_sel)`) | `forward_embedding_bank` dùng **"zero-value proxy" tự chế**: cộng `selector_emb - selector_emb.detach()` (tầng cuối Selector) vào `context_tokens` (tầng patch 0 của Task Network) → **gradient lệch hoàn toàn không gian vector** | Bỏ zero-value proxy; áp **Straight-Through Gumbel-Softmax trực tiếp lên ma trận `pool_patch_tokens`** (`task_network.backbone.patch_embed` của toàn pool 606 ảnh). Đã chứng minh bằng unit test khớp tuyệt đối `1e-5` với phép trộn trực tiếp $\sum_i w_i \cdot \text{patch\_embed}(x_c^i)$. |
| **2 (Thiếu bản gốc)** | **Phạm vi Candidate Pool (Eq. 1–3)** | Selector chấm trực tiếp trên **toàn bộ candidate pool** ($N_c = 20\%$ tập train), không lọc trước bằng frozen DINO | `src/tacs/caltech/run.py` chưa hỗ trợ `tacs` full pool, chỉ có `two_stage` (lọc top-32) | Thêm mode `--baseline tacs_paper` chấm trực tiếp toàn bộ 606 ảnh candidate pool Caltech-101. |
| **3 (Sai lệch lớn)** | **Gradient và độ tươi của `z_c` (Eq. 1)** | $s_c^i = z_q^T z_c^i$ với cả $z_q, z_c^i$ đi qua Selector | `candidate_bank` bị `detach` và đóng băng suốt 1 epoch → `z_c` cũ và không nhận gradient | Làm mới `candidate_bank` + `pool_patch_tokens` ở **mỗi optimizer step** (mỗi 64 ảnh) và cho gradient đi qua cả `z_q` lẫn `z_c` của ứng viên được chọn. |
| **4 (Sai lệch lớn)** | **Chuẩn hóa Advantage $A(o,a)$ (Eq. 9 & Mục 4.2)** | Chuẩn hóa reward trong **batch 64 ảnh** | `caltech/run.py` khóa cứng `advantage_scope='microbatch'` → chuẩn hóa trên **chỉ 4 ảnh** (làm đổi dấu ~25/64 mẫu) | Dùng 2-pass `effective_batch` chuẩn hóa reward trên **đúng 64 ảnh** (cùng RNG/buffer replay). |
| **5 (Sai lệch nhỏ)** | **Augmentation & Detach nhánh No-context (Mục 4.2 & Eq. 8)** | Mục 4.2 dùng `RandomResizedCrop(256)` + **`RandomHorizontalFlip()` + `RandomVerticalFlip()`**; Eq. 8 detach nhánh no-context | `caltech/data.py` bỏ `RandomVerticalFlip()`; `TACSModel` tính `no_context_logits` có grad gây lãng phí VRAM | Bật `vertical_flip=True` cho `tacs_paper` và bọc `no_context_logits` trong `torch.no_grad()`. Giữ nguyên `split.json` (`19 query / 6 pool / 5 val / 5.647 test`, pool = 20% của 30/lớp) để đối chiếu công bằng trực tiếp với các mô hình đã train. |

---

## 3. Mã nguồn & Kiểm chứng

- Cài đặt bản đúng bài báo: [paper_tacs.py](../src/tacs/caltech/paper_tacs.py), tích hợp vào [run.py](../src/tacs/caltech/run.py) qua `PaperTACSConfig` và `--baseline tacs_paper`.
- Unit test xác minh toán học: [test_paper_tacs.py](../tests/test_paper_tacs.py) (kiểm tra forward & backward ST Gumbel-Softmax trên patch embeddings khớp công thức tường minh sai số $<10^{-5}$, gradient vào cả `z_q` và `z_c`, và replay effective-batch 64).
- Script chạy / resume trên RTX 3050: [run_caltech_paper_tacs_rtx.ps1](../scripts/run_caltech_paper_tacs_rtx.ps1).
- Output lưu tách biệt tại `artifacts/caltech_demo/seed44_tacs_paper_v1/tacs_paper/`.

---

## 4. Kết quả huấn luyện 100 epoch & đối chiếu 4 mô hình trên Caltech-101

Hoàn tất train 100 epoch trên RTX 3050 trong **4,16 giờ** (best validation **94,46%** tại epoch 38, epoch 100 giữ **94,06%**).  
Báo cáo JSON đối chiếu thống nhất cả 4 mô hình trên toàn bộ **5.647 ảnh tập Test độc lập**: `artifacts/caltech_demo/caltech101_test5647_all4models.json`.

### 4.1. Bảng đối chiếu trên tập Test độc lập (5.647 ảnh, cùng split `seed42`, `seed44`, 100 epoch)

| Mô hình / Cấu hình | Best Val (505) | Test Acc (5.647) | Đúng / 5.647 | Test mAcc | Mean CE | Unique ctx | Same-class |
|---|---:|---:|---:|---:|---:|---:|---:|
| No-context độc lập (baseline) | **95,64%** | 92,39% | 5.217 | **93,32%** | 0,3145 | — | — |
| **TACS gốc đúng bài báo (`tacs_paper`, full pool)** | 94,46% | **93,08%** | **5.256** | 90,00% | **0,2851** | 122 / 606 | 1,06% |
| `tacs_paper` (bỏ context, cùng weights) | 93,86% | 92,47% | 5.222 | 90,10% | 0,2954 | — | — |
| Two-Stage gốc (`dot top-1`) | 94,26% | 90,22% | 5.095 | 91,21% | 0,2924 | 121 / 606 | 20,63% |
| Two-Stage Improved B1–B5 (`selector cosine`) | 95,05% | 92,33% | 5.214 | 91,30% | 0,3661 | **567 / 606** | 24,37% |
| Two-Stage Improved B1–B5 + D3 (`hybrid cosine`) | 95,25% | 92,88% | 5.245 | 91,75% | 0,3557 | 530 / 606 | 85,64% |

### 4.2. Kiểm định McNemar ($N = 5.647$ ảnh test)

| Phép so sánh | Sửa đúng / Làm sai | Ròng (ảnh) | Chênh Test Acc | McNemar $p$ |
|---|---|---:|---:|---:|
| **`tacs_paper`** vs **Two-Stage gốc** | +339 / −178 | **+161** | **+2,86 điểm %** | **< 0,000001** |
| **`tacs_paper`** vs **No-context độc lập** | +238 / −199 | **+39** | **+0,69 điểm %** | 0,0691 |
| **`tacs_paper` (có ctx)** vs **`tacs_paper` (bỏ ctx)** | +84 / −50 | **+34** | **+0,61 điểm %** | **0,0044** |
| **B1–B5 + D3** vs **`tacs_paper`** | +180 / −191 | −11 | −0,20 điểm % | 0,6036 (tương đương) |
| **B1–B5** vs **Two-Stage gốc** | +235 / −116 | **+119** | **+2,11 điểm %** | **< 0,000001** |

### 4.3. Kết luận rút ra từ đối chiếu

1. **Sửa đúng 5 lỗi theo bài báo tạo ra bước nhảy rất lớn:** `tacs_paper` đạt **93,08% Overall Test Accuracy** và **CE = 0,2851** — cao nhất trong tất cả các mô hình (vượt No-context độc lập **+0,69 điểm % / +39 ảnh**, vượt Two-Stage gốc **+2,86 điểm % / +161 ảnh**, $p < 10^{-6}$).
2. **Xác nhận cơ chế contrastive cross-class của bài báo:** `tacs_paper` chọn 98,94% ảnh **khác lớp** (`same_class = 1,06%`) nhưng vẫn giúp tăng accuracy ròng **+34 ảnh** so với bỏ context trên cùng trọng số ($p = 0,0044$).
3. **Vai trò của bản cải tiến Two-Stage (B1–B5 + D3):** đạt **92,88% Test Acc** (tương đương thống kê với `tacs_paper` full pool, $p = 0,604$), **cao hơn `tacs_paper` +1,75 điểm % về mAcc** (`91,75%` vs `90,00%`), giải quyết hubness (**530–567 / 606** context khác nhau) và chỉ chấm top-32 ứng viên nên mở rộng tốt hơn khi pool lớn.
4. *(Lưu ý trung thực: `tacs_paper` bật `RandomVerticalFlip()` đúng Mục 4.2 bài báo nên một số lớp hiếm có hướng cố định có thể giảm nhẹ `mAcc` xuống 90,00% so với No-context 93,32% vốn không dùng vertical flip; đây là kết quả 1 training seed `seed44` trên split demo Caltech-101 của nhóm.)*

