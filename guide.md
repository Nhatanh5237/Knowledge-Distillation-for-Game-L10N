# 🏗️ Tài liệu Kiến trúc Hệ thống & Quy chuẩn Dữ liệu

## 1. Tổng quan Kiến trúc Hệ thống

Hệ thống được thiết kế theo nguyên tắc **Phân tách trách nhiệm (Separation of Concerns)** nhằm giảm thiểu tối đa chi phí gọi API nhưng vẫn duy trì độ chính xác văn phong cao cho các tựa game giàu tính văn học hoặc thuật ngữ chuyên ngành.

```mermaid
flowchart TD
    A[data/input/Project_Name/] -->|CSV + project.json + glossary.json + rules.md| B(UniversalTextPreprocessor)
    B -->|Che thẻ HTML/Biến thành Token [T0], [T1]...| C{MultiGameMemoryLearner}
    C -->|TF-IDF + Cosine Similarity + Length Alignment| D[Top-K Câu Mẫu Tương Đồng]
    C -->|Regex Exact Match| E[Thuật Ngữ Khớp Trong Batch]
    D & E & F[Ngữ Cảnh 2 Dòng Liền Kề] --> G[GeminiTranslatorCore]
    G -->|Gọi API Dịch Batch JSON| H(TextPostprocessor)
    H -->|Khôi phục Tag & Sửa Lỗi| I[File CSV Hoàn Chỉnh]
    H -->|RapidFuzz C++| J[Báo Cáo Đánh Giá UI vs Lore]
```

### Chi tiết các Module trong `src/`

| Module | Vai trò | Công nghệ / Cơ chế | Tiêu thụ API |
| :--- | :--- | :--- | :---: |
| **`config.py`** | Quản lý đường dẫn, tự sinh cấu hình dự án mới (`project.json`) và menu chọn dự án động. | Python `os`, `json`, `glob` | ❌ Không |
| **`preprocessor.py`** | Thay thế các mã định dạng (`<color>`, `{var}`, `\n`) bằng token an toàn `[T0]`, `[T1]` trước khi dịch. | Regular Expressions (`re`) | ❌ Không |
| **`memory_learner.py`** | Gộp từ điển thủ công; lập chỉ mục TF-IDF trên RAM để tìm câu mẫu sát ngữ cảnh và độ dài. | `scikit-learn` (`TfidfVectorizer`) | ❌ Không |
| **`knowledge_distiller.py`** | Thống kê tỷ lệ độ dài, tần suất đại từ, trích xuất thuật ngữ gợi ý và phân tích văn phong. | Python `Counter` + 1 call Gemini | ✅ 1 lần (khi train) |
| **`gemini_core.py`** | Đóng gói prompt động theo từng dự án, gọi API dịch theo lô (`BATCH_SIZE = 20`) có cơ chế retry. | `google-genai` SDK | ✅ Có (Dịch chính) |
| **`postprocessor.py`** | Mở khóa token `[T0]` về thẻ gốc và chấm điểm đối chiếu tách biệt giữa UI ngắn và Lore dài. | `rapidfuzz` (C++) | ❌ Không |

---

## 2. Quy chuẩn Dữ liệu Đầu vào (`data/input/<Project_Name>/`)

Để thêm một dự án game mới, chỉ cần tạo một thư mục con trong `data/input/` (ví dụ `data/input/Hollow_Knight/`). Khi chạy hệ thống lần đầu, các tệp cấu hình sau sẽ tự động được khởi tạo nếu chưa tồn tại:

### 2.1. Tệp dữ liệu nguồn (`*.csv`)
- Định dạng mã hóa bắt buộc: **`UTF-8 with BOM` (`utf-8-sig`)** để hiển thị chuẩn tiếng Việt trên Excel.
- Cấu trúc cột tiêu chuẩn (có thể tùy biến tên cột trong `project.json`):
  - `STT`: Mã định danh duy nhất của dòng.
  - `TIẾNG ANH`: Văn bản gốc cần dịch.
  - `TIẾNG VIỆT`: Bản dịch mẫu do con người thực hiện (dùng để học phong cách hoặc đối chiếu kiểm thử; để trống ở những dòng cần máy dịch).
  - `DỊCH MÁY`: Cột chứa kết quả do hệ thống xuất ra.

### 2.2. Tệp khai báo dự án (`project.json`)
Định nghĩa ngôn ngữ, bối cảnh thể loại và ánh xạ tên cột CSV giúp hệ thống hoạt động độc lập với từng cấu trúc file:
```json
{
  "project_name": "Blasphemous",
  "source_lang": "English",
  "target_lang": "Vietnamese",
  "genre_and_tone": "Dark Fantasy, Religious Gothic - Văn phong cổ điển, trang nghiêm, bi tráng",
  "columns": {
    "id": "STT",
    "source": "TIẾNG ANH",
    "human": "TIẾNG VIỆT",
    "machine": "DỊCH MÁY"
  }
}
```

### 2.3. Tệp từ điển thủ công (`glossary.json`)
Là **nguồn chân lý duy nhất** cho các danh từ riêng, tên nhân vật, địa danh và thuật ngữ cốt lõi. Hệ thống sẽ ép buộc mô hình dịch chính xác theo bảng ánh xạ này:
```json
{
  "Penitent One": "Kẻ Sám Hối",
  "Grievous Miracle": "Phép Màu Thống Khổ",
  "Mother of Mothers": "Đức Mẹ của mọi Đức Mẹ"
}
```

### 2.4. Tệp quy tắc văn phong (`rules.md`)
Chứa các chỉ thị về cách xưng hô, giọng điệu và quy ước trình bày. Tệp này được nạp kết hợp cùng `config/_global/base_rules.md`:
```markdown
# Quy tắc dịch dự án
- Khi nhân vật nói với người chơi: dùng cặp đại từ "con" - "Ngài" hoặc "tôi" - "ngài".
- Không dùng từ ngữ hiện đại; ưu tiên từ Hán-Việt trang trọng.
```

### 2.5. Tệp cấu hình thẻ định dạng (`tags.json`)
Khai báo các biểu thức chính quy (Regex) bổ sung nếu game sử dụng cú pháp biến đặc biệt (ví dụ `{player_name}`, `[ITEM_ID]`):
```json
{
  "custom_regex": [
    "\\{[a-zA-Z0-9_]+\\}",
    "\\[[A-Z0-9_]+\\]"
  ]
}
```

---

## 3. Quy chuẩn Dữ liệu Đầu ra (`data/output/<Project_Name>/`)

1. **Gói tri thức (`knowledge_pack_YYYYMMDD_HHMMSS/`):**
   - `rules.md`: Bản tổng hợp đặc trưng văn phong và các quy tắc hành động rút ra từ dữ liệu mẫu.
   - `glossary_suggested.json`: Danh sách thuật ngữ gợi ý do hệ thống phát hiện (**chỉ dùng để tham khảo**, người dùng tự chọn lọc và sao chép thủ công sang `data/input/<Project_Name>/glossary.json`).
   - `<Project>_knowledge_full.json`: Lưu trữ toàn bộ kho câu mẫu vàng (`golden_few_shot_pairs`) và thống kê định lượng.
2. **Báo cáo kiểm thử (`TEST_RESULT_<Project>_YYYYMMDD_HHMMSS.csv`):**
   - Đánh giá tách bạch hiệu suất trên 2 nhóm văn bản bằng `rapidfuzz`:
     - **Nhóm UI / Câu ngắn (< 5 từ):** Đo độ chính xác tuyệt đối (`Exact Match`) của menu, nút bấm, tên vật phẩm.
     - **Nhóm Hội thoại / Lore ($\ge$ 5 từ):** Đo độ tương đồng văn phong (`Similarity`) của các đoạn hội thoại và cốt truyện dài.
3. **Checkpoint (`checkpoint_latest.csv`):**
   - Tự động ghi đè sau mỗi batch dịch để đảm bảo an toàn dữ liệu, cho phép tiếp tục dịch ngay tại vị trí dừng nếu mất kết nối mạng.