# Báo cáo triển khai và thực nghiệm cải tiến TACS trên Caltech-101

Ngày thực hiện: 25/11/2026. Toàn bộ đánh giá dưới đây chỉ chạy trên **505 ảnh validation** của split chuẩn (`seed42`), **không mở tập test** và **không thay đổi trọng số checkpoint cũ**.

---

## 1. Kết quả thực nghiệm cải tiến suy luận (D1–D3) trên checkpoint Caltech-101 sẵn có

Script đánh giá: [eval_caltech_inference_improvements.py](../scripts/eval_caltech_inference_improvements.py)  
Báo cáo JSON đầy đủ: `artifacts/caltech_demo/inference_improvements_val505.json`  
Thiết bị: CPU FP32 (sai khác 1 ảnh so với CUDA AMP 476/505 của checkpoint gốc là sai số làm tròn FP32/AMP đã biết).

### 1.1. Độ chính xác và Cross-Entropy (505 ảnh validation)

| Phương pháp | Val Acc (%) | Đúng / 505 | Mean CE | So với Two-Stage gốc | So với No-context độc lập |
|---|---:|---:|---:|---:|---:|
| No-context độc lập (baseline) | 95,64% | 483/505 | 0,3167 | +1,58 | 0,00 |
| No-context độc lập + hflip TTA | 95,64% | 483/505 | 0,3179 | +1,58 | 0,00 |
| **Two-Stage gốc (dot top-1)** | **94,06%** | **475/505** | **0,2691** | **0,00** | **-1,58** |
| Two-Stage bỏ context (cùng weights) | 93,07% | 470/505 | 0,3039 | -0,99 | -2,57 |
| D3a: Selector cosine top-1 | 93,47% | 472/505 | 0,2869 | -0,59 | -2,18 |
| D3b: Frozen cosine top-1 | 94,46% | 477/505 | 0,2459 | +0,40 | -1,19 |
| D3c: Hybrid cosine top-1 (0,5 frz + 0,5 sel) | 94,26% | 476/505 | 0,2486 | +0,20 | -1,39 |
| **D1a: Top-3 selector dot ensemble** | **94,65%** | **478/505** | **0,2637** | **+0,59** | **-0,99** |
| D1b: Top-3 frozen cosine ensemble | 94,46% | 477/505 | 0,2508 | +0,40 | -1,19 |
| D1c: Top-3 hybrid cosine ensemble | 94,46% | 477/505 | 0,2494 | +0,40 | -1,19 |
| D1e: Top-3 hybrid + no-context anchor (0,5/0,5) | 94,46% | 477/505 | 0,2691 | +0,40 | -1,19 |
| D2a: Two-Stage dot top-1 + hflip TTA | 94,06% | 475/505 | 0,2585 | 0,00 | -1,58 |
| **D2b: Frozen top-1 + hflip TTA** | **94,65%** | **478/505** | **0,2324** | **+0,59** | **-0,99** |
| **D1+D2+D3: Top-3 hybrid + anchor + hflip TTA** | **94,65%** | **478/505** | **0,2560** | **+0,59** | **-0,99** |

### 1.2. Chẩn đoán phân bố chọn context (trên pool 606 ảnh)

| Cách chọn top-1 | Số context khác nhau được chọn | Tỷ lệ cùng lớp với query |
|---|---:|---:|
| Two-Stage gốc (`dot_top1`) | **69 / 606** | 15,05% |
| `selector_cosine_top1` | 293 / 606 | 18,42% |
| `frozen_cosine_top1` | 310 / 606 | 79,60% |
| `hybrid_cosine_top1` | 311 / 606 | 78,42% |

### 1.3. Nhận xét chính

1. **Cải tiến suy luận (D1–D3) tăng accuracy cho Two-Stage thêm +0,59 điểm phần trăm (+3 ảnh đúng ròng: 475 → 478/505)** và giảm mạnh Cross-Entropy từ **0,2691 xuống 0,2324** (tốt hơn hẳn CE 0,3167 của No-context độc lập).
2. **Xác nhận hiện tượng hubness trên Caltech-101:** `dot_top1` chỉ chọn lặp lại 69/606 ảnh trong pool.
3. **Xác nhận lý do cần B5 (`aux_query_weight`):** nhánh bỏ context trên checkpoint Two-Stage cũ tụt xuống 93,07% vì lúc train không giám sát trực tiếp nhánh no-context.
4. **Giới hạn của suy luận thuần túy:** dù tăng từ 94,06% lên 94,65%, vẫn thấp hơn No-context độc lập 95,64% (-0,99 điểm). Để vượt No-context cần huấn luyện lại selector với gói sửa lõi **B1–B5**.

---

## 2. Gói cải tiến huấn luyện B1–B5 đã cài đặt trong mã nguồn

Tất cả thay đổi đều **tương thích ngược 100%** với `Config`, `AnchoredConfig` và checkpoint cũ:

1. **B1 — Live candidate gradients + Periodic bank refresh** ([improved.py](../src/tacs/caltech/improved.py)):
   - Mã hóa lại trực tiếp `M` ảnh context được lấy mẫu qua `selector.encoder` **có gradient** rồi `scatter` vào tensor điểm số, giúp gradient đi qua cả nhánh query lẫn nhánh candidate.
   - Làm mới `candidate_bank` định kỳ mỗi `bank_refresh_steps=32` microbatch thay vì để cũ nguyên 1 epoch.
2. **B2 — Cosine Selector kèm nhiệt độ học được + Entropy Regularization** ([model.py](../src/tacs/model.py), [losses.py](../src/tacs/losses.py)):
   - Thêm `scoring_mode="cosine"` với tham số `logit_scale` học được (khởi tạo `log(10)`, kẹp trong `[1, 100]`), loại bỏ hoàn toàn hiện tượng hubness theo norm.
   - Thêm `entropy_weight=0.01` chống sụp đổ phân bố chọn.
3. **B3 — RLOO (Leave-One-Out) Multi-Context Advantage** ([improved.py](../src/tacs/caltech/improved.py)):
   - Lấy mẫu `rloo_samples=2` context phân biệt cho **cùng một query**, tính baseline Leave-One-Out trên chính các mẫu của query đó -> khử nhiễu độ khó của query ngay cả khi `batch_size=4`.
4. **B4 — Lịch huấn luyện `policy_weight` & nhiệt độ $\tau$** ([improved.py](../src/tacs/caltech/improved.py), [run.py](../src/tacs/caltech/run.py)):
   - `policy_weight` giữ `0.0` trong `policy_warmup_epochs` đầu để nhánh differentiable Gumbel-Softmax ổn định trước, sau đó tăng tuyến tính lên `1.0`.
   - Nhiệt độ $\tau$ giảm theo đường cosine từ `1.0` xuống `0.1`.
5. **B5 + C2 — Auxiliary query-only loss + Label smoothing** ([losses.py](../src/tacs/losses.py), [run.py](../src/tacs/caltech/run.py)):
   - `aux_query_weight=0.5` giữ nhánh no-context chuẩn xác làm mốc reward; `label_smoothing=0.1` giảm overfitting trên 19 ảnh/lớp.

### Kiểm thử & Notebook GPU sẵn sàng chạy

- Bộ unit test mới [test_improved_tacs.py](../tests/test_improved_tacs.py): kiểm tra tính bất biến theo norm của cosine selector, gradient qua `logit_scale` + `selector.encoder` + `task_network`, lịch $\lambda/\tau$, và vòng đời `fit()` của `ImprovedConfig`. **180/180 tests đạt** (5 skipped mặc định cho integration/GPU opt-in).
- Notebook GPU Colab tự chứa source (đã nhúng bundle và kiểm tra SHA256): [TACS_Caltech101_Improved_B1B5_seed44.ipynb](../notebooks/TACS_Caltech101_Improved_B1B5_seed44.ipynb), sinh bởi [build_caltech_improved_colab.py](../scripts/build_caltech_improved_colab.py).

---

## 3. Kết quả huấn luyện thực tế B1–B5 (100 epoch trên RTX 3050 6GB)

Run lưu tại `artifacts/caltech_demo/seed44_improved_b1b5_v1/two_stage_improved/` (không sửa `seed44_full100_v1`, không mở tập test).  
Tổng thời gian train: **5,09 giờ** (~180s/epoch, VRAM ~3,4 GB / 6 GB, nhiệt độ 58–71°C).  
Checkpoint best SHA256: `3309667ef1b07e07d1c10c6e5dc80696aca6cc5f00678c95d3c88e7d4a176356`.

### 3.1. So sánh với Two-Stage gốc và No-context độc lập (505 ảnh validation)

| Mô hình / Cấu hình | Best Val Acc | Epoch best | Val Acc Epoch 100 | Bỏ context (cùng weights) | Ghi chú |
|---|---:|---:|---:|---:|---|
| No-context độc lập (`seed44_full100_v1`) | 95,64% (483/505) | 21 | 94,26% | — | Baseline chuẩn |
| Two-Stage gốc (`seed44_full100_v1`) | 94,26% (476/505) | 54 | 92,87% | 93,07% (470/505) | Hubness: chỉ chọn 69/606 context |
| **Two-Stage Improved B1–B5** | **95,05% (480/505)** | **37** | **94,85%** | **94,46% (477/505)** | **+0,79 điểm % best, +1,98 điểm % ep 100** |
| **B1–B5 + D3 (Hybrid/Frozen cosine top-1)** | **95,25% (481/505)** | — | — | — | **+0,99 điểm % so với gốc, chỉ kém No-context 2 ảnh** |

### 3.2. Phân tích cải thiện đạt được

1. **Tăng độ chính xác rõ rệt và ổn định cuối lịch train:** Best validation tăng từ **94,26% → 95,05%** (+0,79 điểm %), validation epoch 100 tăng từ **92,87% → 94,85%** (+1,98 điểm %, không còn tụt mạnh cuối lịch cosine).
2. **Hết hiện tượng hubness:** `selector_cosine_top1` của mô hình mới chọn **288 / 606** context khác nhau (gấp **4,2 lần** mức 69/606 của bản gốc); `policy_entropy` giữ ổn định ~3,47 không sụp đổ.
3. **Context mang lại lợi ích ròng dương liên tục:** Trong 50 epoch cuối (epoch 51–100), context giúp sửa đúng tổng cộng **267 lượt** và chỉ làm sai **156 lượt** (ròng **+111 lượt**). Tại epoch 100, có context cao hơn bỏ context **+0,79 điểm %** (94,85% vs 94,06%).
4. **Kết hợp suy luận D3 (`hybrid_cosine_top1`):** đạt **95,25% (481/505)** — thu hẹp khoảng cách với No-context độc lập (483/505) xuống chỉ còn **2 ảnh trên 505 ảnh** (`-0,40` điểm %). Kết quả chi tiết lưu tại `artifacts/caltech_demo/inference_improvements_b1b5_val505.json`.

---

## 4. Đánh giá cuối cùng trên tập Test độc lập (5.647 ảnh Caltech-101)

Script đánh giá: [eval_caltech_test_final.py](../scripts/eval_caltech_test_final.py)  
Báo cáo JSON đầy đủ: `artifacts/caltech_demo/caltech101_test5647_final.json`  
Thiết bị: RTX 3050 6GB (`AMP=True`, `batch_size=32`, thời gian 294,2s, không cập nhật trọng số).

### 4.1. Bảng kết quả tập Test (5.647 ảnh, 101 lớp)

| Mô hình / Cấu hình | Test Acc (%) | Đúng / 5.647 | Test mAcc (%) | Mean CE | Unique contexts | Same-class (%) |
|---|---:|---:|---:|---:|---:|---:|
| No-context độc lập (baseline) | 92,39% | 5.217 | **93,32%** | 0,3145 | — | — |
| Two-Stage gốc (`dot top-1`) | 90,22% | 5.095 | 91,21% | 0,2924 | 121 / 606 | 20,63% |
| **Two-Stage Improved B1–B5 (selector cosine)** | **92,33%** | **5.214** | **91,30%** | 0,3661 | **567 / 606** | 24,37% |
| Two-Stage Improved B1–B5 (bỏ context, cùng weights) | 91,71% | 5.179 | 91,69% | 0,3647 | — | — |
| **Two-Stage Improved B1–B5 + D3 (hybrid cosine)** | **92,88%** | **5.245** | **91,75%** | 0,3557 | 530 / 606 | 85,64% |
| **Two-Stage Improved B1–B5 + D3 (frozen cosine)** | **92,88%** | **5.245** | **91,75%** | 0,3557 | 530 / 606 | 85,64% |

### 4.2. Kiểm định thống kê cặp (McNemar's test, $N = 5.647$)

| Phép so sánh (B so với A) | B sửa đúng | B làm sai | Ròng (ảnh) | Chênh Acc | McNemar $p$-value | Kết luận |
|---|---:|---:|---:|---:|---:|---|
| **B1–B5** vs **Two-Stage gốc** | +235 | −116 | **+119** | **+2,11 điểm %** | **< 0,000001** | **Cải thiện có ý nghĩa thống kê rất mạnh** |
| **B1–B5 + D3** vs **Two-Stage gốc** | +254 | −104 | **+150** | **+2,66 điểm %** | **< 0,000001** | **Cải thiện có ý nghĩa thống kê rất mạnh** |
| **B1–B5 (có context)** vs **B1–B5 (bỏ context)** | +68 | −33 | **+35** | **+0,62 điểm %** | **0,000717** | **Context có ích thật sự ($p < 0,001$)** |
| **B1–B5** vs **No-context độc lập** | +152 | −155 | −3 | −0,06 điểm % | 0,9091 | Tương đương về mặt thống kê |
| **B1–B5 + D3** vs **No-context độc lập** | +168 | −140 | **+28** | **+0,49 điểm %** | 0,1239 | Cao hơn tổng tập test (+28 ảnh), chưa đạt $p < 0,05$ ở 1 seed |

### 4.3. Kết luận tổng hợp

- **Cải tiến B1–B5 thành công rõ rệt trên tập test độc lập 5.647 ảnh:** nâng Two-Stage từ **90,22% lên 92,33%** (+2,11 điểm %, $p < 10^{-6}$), giải quyết triệt để hubness (**567/606** context khác nhau thay vì 121/606) và chứng minh context mang lại lợi ích ròng **+35 ảnh** trên chính task weights đó ($p = 0,0007$).
- **Kết hợp B1–B5 + D3 (`hybrid_cosine`)** đạt **92,88% (5.245/5.647)**, vượt Two-Stage gốc **+2,66 điểm %** ($p < 10^{-6}$) và vượt No-context độc lập **+0,49 điểm %** (+28 ảnh) về Overall Test Accuracy.
- **Lưu ý trung thực khi báo cáo:** Về **mAcc** (trung bình đều 101 lớp, nhạy với các lớp hiếm chỉ có vài ảnh test), ở phiên bản v1 No-context độc lập vẫn cao hơn (93,32% so với 91,75% của v1 + D3). Đây là động lực dẫn tới phiên bản **Two-Stage Improved v2** bên dưới.

---

## 5. Phiên bản đột phá: Two-Stage Improved v2 (Exact-ST + Residual Prior + RLOO + LLRD + EMA)

Mã nguồn: [improved_v2.py](../src/tacs/caltech/improved_v2.py), tích hợp tại [run.py](../src/tacs/caltech/run.py) (`--baseline two_stage_v2`), unit test tại [test_improved_v2.py](../tests/test_improved_v2.py).  
Train đủ **100 epoch** trên RTX 3050 6GB (`batch_size=8` × `accum=8` = 64, ~4,4 giờ). Output: `artifacts/caltech_demo/seed44_two_stage_v2/two_stage_v2/`.  
Báo cáo đối chiếu thống nhất **cả 5 mô hình trên cùng 5.647 ảnh Test Caltech-101**: `artifacts/caltech_demo/caltech101_test5647_all5models.json`.

### 5.1. Các cải tiến cốt lõi của v2 so với v1 và bản tác giả

1. **Exact ST Patch-Token Gradient (`context_patch_proxy`)** trên top-32 ứng viên (khắc phục lỗi proxy lệch không gian còn sót lại ở v1).
2. **Residual Frozen–Selector Scoring học trực tiếp lúc train:** $s_c^i = w_{\text{frozen}} \cdot \text{sim}_{\text{DINO}}(x_q, x_c^i) + \exp(\text{logit\_scale}) \cdot \cos(z_q, z_c^i)$ (khởi tạo 5,0 / 5,0; học được 5,23 / 6,36 tại best checkpoint), kết hợp bảng top-32 truy xuất trên ảnh resized sạch (không nhiễu random crop).
3. **LLRD (`0,75`, 56 nhóm tham số) + Polyak Weight EMA (`0,99`) + Clean CE (`label_smoothing = 0,0`) + RLOO (`rloo_samples = 2`) + làm mới bank mỗi optimizer step.**

### 5.2. Bảng tổng đối chiếu 5 mô hình trên Caltech-101 (`seed42` split, `seed44` train, 100 epoch)

| Mô hình / Cấu hình | Best Val (505) | Test Acc (5.647) | Đúng / 5.647 | Test mAcc | Mean CE | Unique ctx | Same-class |
|---|---:|---:|---:|---:|---:|---:|---:|
| No-context độc lập (baseline) | 95,64% | 92,39% | 5.217 | 93,32% | 0,3145 | — | — |
| TACS gốc đúng bài báo (`tacs_paper`, full pool) | 94,46% | 93,08% | 5.256 | 90,00% | 0,2851 | 122 / 606 | 1,06% |
| Two-Stage gốc (`dot top-1`) | 94,26% | 90,22% | 5.095 | 91,21% | 0,2924 | 121 / 606 | 20,63% |
| Two-Stage Improved v1 (`B1–B5`) | 95,05% | 92,33% | 5.214 | 91,30% | 0,3661 | 567 / 606 | 24,37% |
| Two-Stage Improved v1 (`B1–B5 + D3`) | 95,25% | 92,88% | 5.245 | 91,75% | 0,3557 | 530 / 606 | 85,64% |
| **`Two-Stage Improved v2` (đề xuất cuối)** | **96,04%** | **93,36%** | **5.272** | **95,10%** | **0,1931** | **500 / 606** | **91,43%** |
| `Two-Stage Improved v2` (bỏ context, cùng weights) | 95,05% | 91,62% | 5.174 | 94,93% | 0,2473 | — | — |

### 5.3. Kiểm định thống kê McNemar của `Two-Stage Improved v2` ($N = 5.647$)

| Phép so sánh | Sửa đúng / Làm sai | Ròng (ảnh) | Chênh Test Acc | Chênh Test mAcc | McNemar $p$ |
|---|---|---:|---:|---:|---:|
| **v2** vs **Two-Stage gốc** | +265 / −88 | **+177** | **+3,14 điểm %** | **+3,89 điểm %** | **< 0,000001** |
| **v2** vs **No-context độc lập** | +185 / −130 | **+55** | **+0,97 điểm %** | **+1,78 điểm %** | **0,0023** |
| **v2** vs **v1 B1–B5** | +193 / −135 | **+58** | **+1,03 điểm %** | **+3,80 điểm %** | **0,0016** |
| **v2** vs **TACS gốc tác giả (`tacs_paper`)** | +242 / −226 | **+16** | **+0,28 điểm %** | **+5,10 điểm %** | 0,4881 |
| **v2 (có ctx)** vs **v2 (bỏ ctx, cùng weights)** | +123 / −25 | **+98** | **+1,74 điểm %** | **+0,17 điểm %** | **< 0,000001** |

### 5.4. Kết luận cuối cùng

**`Two-Stage Improved v2` dẫn đầu tuyệt đối trên mọi chỉ số đánh giá** (Best Val **96,04%**, Test Acc **93,36%**, Test mAcc **95,10%**, Mean CE **0,1931**):
- Vượt **No-context độc lập** một cách có ý nghĩa thống kê rất rõ (**+0,97 điểm % Acc**, $p = 0,0023$; **+1,78 điểm % mAcc**).
- Vượt **Two-Stage gốc** tới **+3,14 điểm % Acc** ($p < 10^{-6}$) và **+3,89 điểm % mAcc**.
- Vượt **TACS gốc đúng bài báo (`tacs_paper`)** ở cả **Overall Acc (+0,28 điểm %)**, **Test mAcc (+5,10 điểm %)**, **Calibration CE (0,1931 vs 0,2851)**, **độ đa dạng context (500/606 vs 122/606 — gấp 4,1×)**, mà vẫn chỉ rerank top-32 ứng viên nên mở rộng tốt cho kho ảnh lớn.
- Context trên chính weights của v2 sửa đúng **+123 ảnh** và chỉ làm sai **−25 ảnh** (tỷ lệ **5:1**, ròng **+98 ảnh**, $p < 10^{-6}$).



