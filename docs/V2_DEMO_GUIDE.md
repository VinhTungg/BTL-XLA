# Hướng dẫn chạy & trình chiếu Demo Two-Stage Improved v2

Ứng dụng web cục bộ (offline 100%, không cần Internet, không thay đổi trọng số) hiển thị rõ từng bước trong quy trình suy luận của **Two-Stage Improved v2** (`Exact-ST Patch Grad + Residual Frozen–Selector Cosine + RLOO + LLRD + EMA`), đồng thời chạy đối chứng trực tiếp trên cùng ảnh đầu vào với các checkpoint thật: **No-context độc lập**, **Two-Stage gốc (`dot top-1`)**, và **TACS đúng bài báo (`tacs_paper`)**.

## 1. Cách khởi chạy nhanh (1 lệnh)

Từ thư mục gốc `d:\BTL-XLA`, mở PowerShell:

```powershell
# Mặc định mở Oxford-IIIT Pets (37 giống chó & mèo, ảnh nét cao) tại http://127.0.0.1:7860
.\scripts\run_v2_demo.ps1

# Hoặc khởi động trực tiếp ở bộ Caltech-101 (101 lớp)
.\scripts\run_v2_demo.ps1 -Dataset caltech101
```

Hoặc gọi trực tiếp module Python:

```powershell
.\.venv\Scripts\python.exe -X utf8 -m tacs.v2_demo --dataset oxford_iiit_pets --port 7860
```

> **Lưu ý:** Có thể chuyển đổi qua lại giữa **Oxford-IIIT Pets** và **Caltech-101** ngay trên thanh tiêu đề của giao diện web. Cache kho đặc trưng đã được xác minh lưu tại `artifacts/demo_cache/v2_demo/` nên các lần mở sau chỉ mất ~1–2 giây.

## 2. Quy trình 5 bước trực quan trên giao diện

1. **Bước 1 — Ảnh đầu vào (Query) & Chia Patch 16×16:** Hiển thị ảnh gốc đúng tỷ lệ cùng lưới 16×16 (256 patch tokens), thông tin nhãn thật và kho ứng viên cố định.
2. **Bước 2 — GĐ1 Lọc thô Top-32 (Frozen DINOv3):** Hiển thị phễu quét toàn bộ kho (`736` ảnh Pets hoặc `606` ảnh Caltech-101) bằng cosine của encoder DINOv3 cố định và lưới ảnh Top-32 kèm vị trí ảnh mà GĐ2 v2 sẽ chọn.
3. **Bước 3 — GĐ2 Tái xếp hạng Residual Cosine (Nâng cấp cốt lõi v2):**
   - Hiển thị công thức thật với tham số đã học từ checkpoint (`w_frozen · cos_Frozen + scale · cos_Selector`).
   - Biểu đồ thanh xếp chồng 2 màu (xanh dương = neo Frozen, tím = Selector Cosine chuẩn hóa L2) + huy hiệu đảo hạng (`GĐ1 #k → GĐ2 #1`).
   - **Khối đối chiếu trực quan:** đặt cạnh nhau ảnh Context mà **v2**, **Two-Stage gốc** (bộc lộ thiên lệch norm `‖e_c‖`) và **TACS bài báo** (bộc lộ sụp đổ Hubness — kẹt 1 ảnh `Abyssinian` trên Pets) đã chọn trên cùng ảnh Query!
4. **Bước 4 — GĐ3 Ghép Patch-Token (`role_v2`) & Transformer ViT-S/16 (EMA):**
   - Sơ đồ ghép `5 prefix + 256 Query patches + 256 Context patches (+ role_v2) = 517 tokens` đi qua 12 tầng ViT-S/16 (EMA).
   - **Bản đồ nhiệt 16×16 thật** (độ tương đồng cosine giữa mỗi patch sau Block 12 với token `[CLS]`) phủ lên cả ảnh Query và Context.
   - Kiểm chứng cục bộ trên **cùng trọng số EMA v2**: `Có Context` vs `Bỏ Context` (và `Nếu giữ GĐ1 #1` khi có đảo hạng).
5. **Bước 5 — Dự đoán Top-5 & Đối chứng 5 mô hình thật:** Bảng so sánh trực tiếp từ các checkpoint đã khóa (kèm SHA-256) và bảng tổng hợp Test độc lập (3.669 ảnh Pets / 5.647 ảnh Caltech-101) với kiểm định McNemar.

## 3. Phím tắt khi thuyết trình

- `→` / `←`: Chuyển sang bước tiếp theo / bước trước.
- `Space`: Bật / dừng chế độ **Tự động đi từng bước (Auto-Play)**.
- Nút **Tập trung từng bước (Trình chiếu)** vs **Xem tất cả 5 bước**: linh hoạt khi chiếu slide hoặc phân tích sâu.

## 4. Kịch bản ví dụ thật nên bấm khi trình bày

### Oxford-IIIT Pets (37 giống, ảnh nét)
- **🏆 `Maine Coon #203`** *(ví dụ mạnh nhất)*: GĐ1 #1 là `Ragdoll` (gây sai), `v2 bỏ context` đoán sai `Ragdoll`, cả `No-context`, `Two-Stage gốc` và `TACS bài báo` (kẹt hub `Abyssinian`) đều đoán sai `Ragdoll`. Chỉ **Two-Stage Improved v2** đảo hạng `Maine Coon` từ **#3 → #1** và lật kết quả thành **ĐÚNG `Maine Coon`**!
- **🔄 `American Bulldog #16`**: Kéo đúng ngữ cảnh từ tận hạng **#30/32 → #1**, cứu cả GĐ1 #1 (`Samoyed`) lẫn bỏ context.
- **⚠️ `Persian #230`** *(trung thực khoa học)*: Cho thấy trường hợp context giống tương đồng (`Maine Coon`) gây nhiễu dự đoán.

### Caltech-101 (101 lớp)
- **🏆 `kangaroo #273`**: Đảo hạng **#8 → #1** vượt `beaver`, đoán ĐÚNG `kangaroo` trong khi cả 3 mô hình cũ đều SAI.
- **🔄 `bonsai #63`**: Đảo hạng **#15 → #1** cứu cả GĐ1 #1 (`flamingo_head`) lẫn bỏ context (`wheelchair`).
- **⚡ `flamingo #205`**: Context giúp lật dự đoán đúng so với bỏ context cùng weights và baseline.
