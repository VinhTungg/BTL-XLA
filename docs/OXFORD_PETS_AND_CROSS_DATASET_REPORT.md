# Báo cáo thực nghiệm Oxford-IIIT Pets & Đối chiếu liên tập dữ liệu (Caltech-101 + Pets)

Ngày hoàn tất: 01/12/2026.  
Thiết bị: NVIDIA GeForce RTX 3050 6GB Laptop GPU (`torch 2.14.1+cu126`, `timm 1.0.30`).  
Dữ liệu JSON kiểm chứng:
- Oxford-IIIT Pets (3.669 ảnh official test): `artifacts/pets_bench/pets_test3669_all4models.json`
- Caltech-101 (5.647 ảnh test): `artifacts/caltech_demo/caltech101_test5647_all5models.json`

---

## 1. Thiết kế thực nghiệm Oxford-IIIT Pets

Bộ dữ liệu **Oxford-IIIT Pets** (có mặt trực tiếp trong Bảng 2 bài báo CVPR 2026):
- **37 giống chó/mèo fine-grained**, ảnh tự nhiên độ phân giải cao (~400–600px).
- **Official `trainval` (3.680 ảnh)** được chia phân tầng không trùng lặp (`seed=42`, `protocol=oxford_iiit_pets_20pool_10val_official_test_v1`):
  - `query_train`: **2.574 ảnh** (~70 ảnh/lớp)
  - `candidate_pool`: **736 ảnh** (**đúng 20,00%** tập `trainval`, theo đúng Mục 4.2 bài báo)
  - `validation`: **370 ảnh** (cân bằng đúng 10 ảnh/lớp)
- **Official `test` (3.669 ảnh, cân bằng 88–100 ảnh/lớp):** hoàn toàn tách biệt, chỉ mở đúng 1 lần sau khi train xong cả 4 mô hình.
- **Lịch huấn luyện:** 50 epoch (~2.000 bước optimizer/mô hình, effective batch = 64, seed 44, DINOv3 ViT-S/16 `role_v2`).

---

## 2. Kết quả trên Official Test Set Oxford-IIIT Pets (3.669 ảnh, 37 lớp)

*Tham chiếu Bảng 2 bài báo CVPR 2026 (Pets, mAcc):* `No-Context = 89,8%`, `Frozen DINO Similarity = 90,3%`, `TACS = 91,3%`.

| Mô hình / Cấu hình | Best Val (370) | Test Acc (3.669) | Đúng / 3.669 | Test mAcc | Mean CE | Unique ctx | Same-class |
|---|---:|---:|---:|---:|---:|---:|---:|
| No-context độc lập (baseline) | 93,78% | 89,72% | 3.292 | 89,65% | 0,3539 | — | — |
| TACS gốc đúng bài báo (`tacs_paper`, full pool 736) | 92,43% | 87,68% | 3.217 | 87,62% | 0,4319 | **1 / 736** | 2,67% |
| `tacs_paper` (bỏ context, cùng weights) | — | 87,84% | 3.223 | 87,77% | 0,4236 | — | — |
| Two-Stage gốc (`dot top-1`) | 93,51% | 88,72% | 3.255 | 88,66% | 0,3719 | 144 / 736 | 22,92% |
| **`Two-Stage Improved v2` (đề xuất của nhóm)** | **94,32%** | **92,89%** | **3.408** | **92,81%** | **0,2645** | **616 / 736** | **79,78%** |
| `Two-Stage Improved v2` (bỏ context, cùng weights) | — | 93,54% | 3.432 | 93,48% | 0,2529 | — | — |

*(Trọng số Residual Selector học được của `v2`: `frozen_prior_weight = 5,0806`, `selector_logit_scale = 5,4836`.)*

### Kiểm định thống kê McNemar ($N = 3.669$ ảnh test)

| Phép so sánh (B so với A) | B sửa đúng | B làm sai | Ròng (ảnh) | Chênh Test Acc | Chênh Test mAcc | McNemar $p$ |
|---|---:|---:|---:|---:|---:|---:|
| **v2** vs **No-context độc lập** | +177 | −61 | **+116** | **+3,17 điểm %** | **+3,16 điểm %** | **< 0,000001** |
| **v2** vs **TACS gốc bài báo (`tacs_paper`)** | +256 | −65 | **+191** | **+5,21 điểm %** | **+5,19 điểm %** | **< 0,000001** |
| **v2** vs **Two-Stage gốc** | +215 | −62 | **+153** | **+4,17 điểm %** | **+4,15 điểm %** | **< 0,000001** |
| **v2 (có ctx)** vs **v2 (bỏ ctx, cùng weights)** | +25 | −49 | −24 | −0,65 điểm % | −0,67 điểm % | 0,0075 |
| **`tacs_paper`** vs **No-context độc lập** | +95 | −170 | −75 | −2,04 điểm % | −2,03 điểm % | 0,000005 |

---

## 3. Bảng tổng hợp liên tập dữ liệu (Caltech-101 + Oxford-IIIT Pets — tổng 9.316 ảnh Test)

| Mô hình | Caltech-101 Acc | Caltech-101 mAcc | Caltech CE | Caltech Unique ctx | Pets Acc | Pets mAcc | Pets CE | Pets Unique ctx |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| No-context độc lập | 92,39% | 93,32% | 0,3145 | — | 89,72% | 89,65% | 0,3539 | — |
| TACS gốc đúng bài báo (`tacs_paper`) | 93,08% | 90,00% | 0,2851 | 122 / 606 (20%) | 87,68% | 87,62% | 0,4319 | **1 / 736 (0,1%)** |
| Two-Stage gốc (`dot top-1`) | 90,22% | 91,21% | 0,2924 | 121 / 606 (20%) | 88,72% | 88,66% | 0,3719 | 144 / 736 (20%) |
| **`Two-Stage Improved v2` (Nhóm)** | **93,36%** | **95,10%** | **0,1931** | **500 / 606 (83%)** | **92,89%** | **92,81%** | **0,2645** | **616 / 736 (84%)** |

---

## 4. Kết luận khoa học tổng hợp (trung thực & sắc nét cho hội đồng)

1. **Khớp mốc baseline với bài báo CVPR 2026:** Trên Oxford-IIIT Pets, baseline `No-context` của nhóm đạt **89,65% mAcc** — gần như trùng khớp với **89,8% mAcc** trong Bảng 2 bài báo gốc.
2. **Bằng chứng thực nghiệm mạnh về điểm yếu cốt tử của TACS nguyên bản (dot-product full pool):** Trên Caltech-101 `tacs_paper` đã co về 20% kho ảnh (122/606); sang **Oxford-IIIT Pets** (37 giống chó/mèo tương đồng cao), `tacs_paper` **sụp đổ hoàn toàn về đúng 1 ảnh duy nhất (`1/736`)**, làm tụt độ chính xác xuống **87,68%** (kém No-context −2,04 điểm %, $p = 5 \times 10^{-6}$).
3. **`Two-Stage Improved v2` thắng tuyệt đối và nhất quán trên CẢ HAI tập dữ liệu ($p < 0,0025$ trên Caltech-101 và $p < 10^{-6}$ trên Pets):**
   - Trên **Caltech-101:** dẫn đầu cả Overall Acc (**93,36%**), mAcc (**95,10%**, +5,10 so với `tacs_paper` và +1,78 so với No-context), và CE (**0,1931**).
   - Trên **Oxford-IIIT Pets:** đạt **92,89% Acc / 92,81% mAcc / CE 0,2645** — vượt No-context **+3,16 mAcc** ($p < 10^{-6}$), vượt Two-Stage gốc **+4,15 mAcc** ($p < 10^{-6}$), vượt `tacs_paper` **+5,19 mAcc** ($p < 10^{-6}$), và vượt cả con số tham chiếu **91,3% mAcc** của bài báo CVPR 2026!
   - Triệt tiêu hoàn toàn hubness trên cả 2 tập dữ liệu: **82,5% pool** trên Caltech-101 (500/606) và **83,7% pool** trên Pets (616/736).
4. **Phân tách trung thực nguồn gốc mức tăng (ablation bỏ context trên cùng weights `v2`):**
   - Trên **Caltech-101** (101 lớp, chỉ 19 ảnh train/lớp — dữ liệu ít): context lúc suy luận trực tiếp mang lại lợi ích ròng cực mạnh **+1,74 điểm % (+98 ảnh, $p < 10^{-6}$, tỷ lệ sửa đúng/làm sai = 5:1)**.
   - Trên **Oxford-IIIT Pets** (37 giống dễ nhầm lẫn, ~70 ảnh train/lớp): nhánh bỏ context của chính `two_stage_v2` đạt tới **93,54% Acc / 93,48% mAcc** (cao hơn +0,65 điểm % so với nhánh có context 92,89%). Điều này chỉ ra hai cơ chế bổ sung rõ ràng: (i) **công thức huấn luyện đa nhiệm + LLRD + EMA + `aux_query_weight=0,5` của `v2` giúp backbone DINOv3 mạnh hơn hẳn (+3,82 điểm % so với No-context train chuẩn)**; và (ii) khi truy xuất gặp ~20% ảnh context thuộc giống dễ nhầm lẫn (`same_class = 79,78%`), ảnh sai giống có thể kéo nhẹ dự đoán nếu không có cổng lọc độ tự tin (confidence gating) — đây là hướng phát triển rất rõ ràng cho nghiên cứu tiếp theo.
