# 🎮 AI Translator — Hệ Thống Đúc Kết Tri Thức & Dịch Máy Việt Hóa Game

**AI Translator** là bộ công cụ bản địa hóa (Game Localization) chuyên dụng từ **Tiếng Anh → Tiếng Việt** (hỗ trợ mở rộng cặp ngôn ngữ qua cấu hình), kết hợp giữa **đúc kết tri thức tự động từ dữ liệu đã dịch tay**, **truy xuất ngữ cảnh cục bộ bằng TF-IDF**, và **dịch máy theo lô bằng Gemini API** kèm trình biên tập bảng tính trực quan trên Web UI.

Hệ thống tương thích với định dạng CSV phổ biến của **Translator++** (`Original Text`, `Initial`, `Machine translation`, `Better translation`, `Best translation`) cũng như các file CSV tùy biến cột (`STT`, `TIẾNG ANH`, `TIẾNG VIỆT`, `DỊCH MÁY`).

```mermaid
flowchart LR
    A["📂 data/input/&lt;Project&gt;/<br/>CSV + glossary.json + rules.md + tags.json"] --> B["1️⃣ TRAIN<br/>Đúc kết tri thức"]
    B --> C["📦 knowledge_packs/<br/>rules.md + pack_config.json + glossary_suggested.json + *_knowledge_full.json"]
    C --> D["2️⃣ MAIN<br/>Dịch máy song song theo phân đoạn"]
    A --> D
    D --> E["📄 latest/ &amp; history/<br/>*_translated_*.csv + checkpoint_latest.csv"]
    E --> F["3️⃣ BENCHMARK<br/>Đánh giá UI/Lore &amp; HTML Report"]
    F --> G["📝 Web Studio UI<br/>Hiệu đính, Diff &amp; Cập nhật Glossary/Rules"]
    G --> B
```

---

## ✨ Tính năng chính

### 1. Đúc kết tri thức tự động (`Train` — [train.ipynb](file:///e:/NLP/AI_Translator/train.ipynb) / `POST /api/run_train`)
- **Lọc nhiễu tập học:** Tự động loại bỏ dòng không có chữ cái, dòng giữ nguyên tiếng Anh (`EN == VI`) và các dòng trùng lặp trước khi học, đồng thời vẫn giữ nguyên kho câu mẫu gốc cho bước tái sử dụng bản dịch ở `Main`.
- **Phân tích thống kê theo 4 thể loại văn bản:** Tách riêng `UI_and_Labels`, `Item_and_Skill_Descriptions`, `Dialogue`, `Lore_and_Narrative` để đo **độ giãn nở từ (`length_expansion_ratio`)**, **tỷ lệ tách/gộp câu (`sentence_split_ratio`)** và **tần suất đại từ xưng hô** trong hội thoại.
- **Khám phá thuật ngữ thông minh:** Kết hợp trích xuất tên riêng và cụm danh từ thông dụng lặp lại `>= 3` dòng khác nhau, loại bỏ mã code viết hoa thuần túy (`EN == VI`) khỏi `glossary_suggested.json` và **chỉ giữ các gợi ý còn xuất hiện ở ít nhất 1 dòng trống (chưa dịch)** (kể cả biến thể số nhiều/sở hữu cách).
- **Tự học cấu hình dự án (`pack_config.json`) & `rules.md` tổng quát:** Tự đo kiểu xuống dòng (`escaped` / `raw`), tỷ lệ viết hoa `<title>` và trích danh từ viết hoa giữa câu của chính game đang train để ghi thành `pack_config.json` riêng cho dự án, đặt chất lượng và độ tự nhiên lên trên độ giãn nở từ.

### 2. Dịch máy theo lô động & Hậu kiểm QA (`Main` — [main.ipynb](file:///e:/NLP/AI_Translator/main.ipynb) / `/api/translate/*`)
- **Bảo toàn thẻ kỹ thuật đa engine & thẻ cấu trúc:** Hỗ trợ sẵn các mẫu tag của Unity, Unreal, RPG Maker, Ren'Py, Godot, định dạng `printf` (`%s`, `%d`, `%.2f`) và `custom_regex` riêng từng game trong `tags.json`. Giữ nguyên thẻ cấu trúc giàu ngữ nghĩa (`<title>`, `<page>`, `<b>`, `<i>`, `\n`) để LLM hiểu đúng mạch văn, đồng thời mask thẻ có thuộc tính/biến thành `[T0]`, `[T1]`... (tránh nuốt nhầm dấu so sánh như `<2nm`).
- **Dịch thuần văn bản cho đoạn dài (`text/plain`):** Các đoạn `Lore`/`Dialogue` dài được tách thành lô 1 dòng và dịch trực tiếp ở chế độ văn bản thuần kèm `thinking_level="MEDIUM"` (tự fallback JSON nếu trả rỗng), giúp văn phong mượt mà tự nhiên.
- **Hậu kiểm QA & Tự sửa (`repair_batch`):** Trên CPU tự động chuẩn hóa `\n`, cắt bỏ thẻ ảo do model sinh thừa (`strip_hallucinated_tags`), bỏ dấu chấm thừa ở nhãn UI ngắn, và kiểm tra tuân thủ glossary (cả số nhiều/sở hữu cách), sót tiếng Anh, thiếu/thừa `\n` hay lỗi phản chiếu viết hoa `<title>` (Title Case ↔ Sentence Case) để kích hoạt `repair_batch` tối đa 1 lượt.
- **Chế độ kiểm thử đối chiếu (`EVAL_FROM_SCRATCH`):** Cho phép tắt dùng lại câu mẫu từ `memory_bank`, ẩn đáp án trùng gốc khỏi `human_style_examples` / `ctx_before` và dịch lại cả các dòng đã có `Best translation` vào cột `Machine translation` để đánh giá công bằng.

### 3. Đánh giá chất lượng & Tự học từ lỗi (`Benchmark` — [benchmark.ipynb](file:///e:/NLP/AI_Translator/benchmark.ipynb) / `POST /api/run_benchmark`)
- Đối chiếu song song cột dịch tay (hoặc tự tra `golden_few_shot_pairs` từ `knowledge_pack` nếu cột dịch tay bị để trống) và dịch máy bằng `RapidFuzz`, tách riêng chỉ số **Exact Match**, **Similarity** và **Clean Similarity (sạch tag)** cho nhóm **UI (`< 5` từ)** và **Lore (`>= 5` từ)**.
- Xuất báo cáo JSON tóm tắt và **Báo cáo HTML tương tác** (Dark/Light theme, thanh phân bổ mức khớp bấm lọc trực tiếp, highlight sai khác từng từ theo thuật toán LCS, tìm kiếm, sắp xếp, phân trang).
- Tùy chọn **Error-Driven Feedback Loop** gửi các câu lệch nhất cho Gemini để đề xuất bản vá bổ sung vào `glossary.json` và `rules.md`.

### 4. Giao diện biên tập Web Studio UI ([app.py](file:///e:/NLP/AI_Translator/app.py) & [ui/index.html](file:///e:/NLP/AI_Translator/ui/index.html))
- Bảng tính ảo (Virtual Scroll) thao tác mượt như Google Sheets / Excel: phím tắt điều hướng, sửa trực tiếp trong ô hoặc trên thanh công thức (`fx`), `Ctrl+Enter` duyệt nhanh bản dịch máy, `Ctrl+Z / Ctrl+Y` hoàn tác/làm lại 50 bước, Copy/Paste TSV nhiều dòng chuẩn Excel/Sheets.
- Nổi bật thẻ tag (`<...>`, `{...}`, `\n`), chế độ **Diff** soi khác biệt theo từ, **Tìm & Thay thế** hỗ trợ Regex, chỉnh sửa trực tiếp `glossary.json` / `rules.md` và bấm **Train / Dịch máy / Benchmark** ngay trên trình duyệt.

---

## 🚀 Ưu điểm nổi bật của hệ thống

1. **Tiết kiệm đáng kể Token & Thời gian chạy:**
   - Truy xuất Few-shot bằng **Hybrid TF-IDF (Word + Char-WB) + Length Alignment** chạy hoàn toàn trên CPU (0 API call), đã loại bỏ thẻ tag trước khi tính độ tương đồng và lọc ngưỡng tối thiểu (`min_sim=0.18`) để tránh nhồi ví dụ nhiễu.
   - Giảm tối đa yêu cầu dư thừa nhờ lọc dòng phi văn bản, tái sử dụng Translation Memory đơn nghĩa, gộp dòng trùng lặp và mặc định `THINKING_LEVEL=low` (chỉ nâng lên `MEDIUM` cho đoạn văn dài).
   - Bộ quy tắc `rules.md` được nén gọn (tránh trùng ý với `base_rules.md`, tối đa 1 ví dụ rút gọn/quy tắc), giảm chi phí lặp lại trên hàng trăm batch.
2. **Độ ổn định cao trước giới hạn API (`429 / 503 / 504`):**
   - Tích hợp điều tiết nhịp gọi đa luồng (`API_MIN_INTERVAL`), retry với jitter + tôn trọng `Retry-After`, tự động cooldown tạm chuyển sang `FALLBACK_MODEL` khi model chính quá tải, và tự động chia đôi batch lỗi (`translate_resilient`) để cô lập dòng sự cố.
   - Ở bước `Train`, nếu API lỗi sau các lần thử lại, hệ thống **không tạo `knowledge_pack` rỗng** đè lên gói tri thức hợp lệ trước đó.
3. **Phân tầng ưu tiên cấu hình chuẩn xác:**
   - Nạp tri thức theo thứ tự: `config/global/` → `knowledge_pack_*` mới nhất → `data/input/<Project>/`, đảm bảo `glossary.json` và `rules.md` do bạn chỉnh tay luôn có mức ưu tiên cao nhất.
4. **An toàn dữ liệu & Bảo mật:**
   - Tự động lưu giữ `latest/` (bản mới nhất) và xoay vòng tối đa 5 bản lịch sử gần nhất trong `history/` và `benchmarks/`.
   - Kiểm tra an toàn đường dẫn qua `resolve_safe_path` chống Path Traversal ở mọi API endpoint và bảo vệ trạng thái job nền bằng `threading.Lock`.

---

## 🛠️ Hướng dẫn cài đặt

### 1. Yêu cầu môi trường
- **Python:** 3.10 trở lên (khuyến nghị **Python 3.12**).
- **Gemini API Key:** Lấy từ [Google AI Studio](https://aistudio.google.com/).

### 2. Cài đặt thư viện
```bash
git clone <url-repo-cua-ban>
cd AI_Translator

# Tạo môi trường ảo (venv hoặc conda)
python -m venv .venv
# Kích hoạt trên Windows:
.venv\Scripts\activate
# Hoặc trên macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Cấu hình biến môi trường (`.env`)
Tạo file `.env` ở thư mục gốc `AI_Translator/` và điền API Key của bạn:

```env
# Bắt buộc
GEMINI_API_KEY=your_gemini_api_key_here

# Tùy chọn cấu hình model & hiệu năng (giá trị dưới đây là mặc định)
PRIMARY_MODEL=gemini-3.6-flash
FALLBACK_MODEL=gemini-3.5-flash-lite
MAX_WORDS_PER_BATCH=400
MAX_LINES_PER_BATCH=30
MAX_WORKERS=3
SEGMENT_MAX_BATCHES=8
CHECKPOINT_EVERY_SECONDS=15.0
API_MIN_INTERVAL=0.25
FALLBACK_COOLDOWN_SECONDS=30.0
THINKING_LEVEL=low
# THINKING_BUDGET=0
# UVICORN_RELOAD=0
```

> **Mẹo khi dùng Free Tier:** Nếu model chính chạm hạn mức request/ngày, bạn có thể đổi tạm `PRIMARY_MODEL=gemini-3.5-flash-lite` hoặc giảm `MAX_WORKERS=2` trong `.env`.

---

## 📖 Hướng dẫn sử dụng

### Bước 1: Chuẩn bị thư mục dự án
Đặt file CSV nguồn vào `data/input/<Ten_Du_An>/` (ví dụ `data/input/Signalis/Signalis.csv`). Khi chạy lần đầu, hệ thống tự khởi tạo:
- `project.json`: Ngôn ngữ nguồn/đích, bối cảnh thể loại game và ánh xạ tên cột.
- `glossary.json`: Từ điển thuật ngữ thủ công `{ "English": "Tiếng Việt" }`.
- `rules.md`: Quy tắc bổ sung viết tay cho riêng dự án.
- `tags.json`: Danh sách `custom_regex` cho thẻ định dạng đặc thù của game.

### Bước 2: Chạy hệ thống

#### Cách A — Qua Web Studio UI (Khuyên dùng cho quy trình trực quan)
```bash
python app.py
```
Mở trình duyệt tại `http://127.0.0.1:8000` để chỉnh sửa file CSV, quản lý Glossary/Rules và chạy trực tiếp **Train → Dịch máy → Benchmark**.

#### Cách B — Qua Jupyter Notebooks
Chạy lần lượt theo thứ tự:
1. **[train.ipynb](file:///e:/NLP/AI_Translator/train.ipynb):** Chọn dự án → đúc kết từ điển gợi ý và `rules.md` vào `data/output/<Project>/knowledge_packs/`.
2. **[main.ipynb](file:///e:/NLP/AI_Translator/main.ipynb):** Chọn dự án (chọn xóa `latest/` nếu muốn dịch lại từ đầu, và bật chế độ kiểm thử đối chiếu nếu muốn AI dịch độc lập 100% không chép câu mẫu) → chạy dịch máy hàng loạt.
3. **[benchmark.ipynb](file:///e:/NLP/AI_Translator/benchmark.ipynb):** Chọn file CSV cần chấm điểm → xem tóm tắt, mở báo cáo HTML trực quan và chạy bước tự học từ lỗi nếu cần.

---

## 📁 Cấu trúc thư mục

```text
AI_Translator/
├── app.py                      # Backend FastAPI phục vụ Web Studio UI
├── ui/index.html               # Giao diện bảng tính biên tập ảo
├── train.ipynb                 # Notebook đúc kết tri thức
├── main.ipynb                  # Notebook dịch máy song song theo lô
├── benchmark.ipynb             # Notebook đánh giá & xuất báo cáo HTML
├── requirements.txt            # Danh sách thư viện Python
├── config/global/base_rules.md # Quy tắc dịch dùng chung cho mọi dự án
├── src/
│   ├── config.py               # Cấu hình, quản lý ProjectConfig, chia lô động
│   ├── preprocessor.py         # Chuẩn hóa & mask/strip tag đa engine
│   ├── postprocessor.py        # Khôi phục tag an toàn & đánh giá RapidFuzz
│   ├── memory_learner.py       # Nạp config phân tầng & truy xuất TF-IDF CPU
│   ├── knowledge_distiller.py  # Đúc kết tri thức, lọc glossary & xuất rules.md
│   ├── gemini_core.py          # Client Gemini đa luồng, thinking, retry/cooldown
│   └── pipeline.py             # Lõi nghiệp vụ dùng chung cho UI & Notebooks
├── tests/
│   └── test_core_and_api.py    # Bộ unit & integration test (mock API)
└── data/
    ├── input/<Project>/        # Dữ liệu nguồn & cấu hình thủ công từng game
    └── output/<Project>/       # Kết quả: latest/, history/, knowledge_packs/, benchmarks/
```

---

## 🧪 Kiểm thử tự động

Chạy bộ kiểm thử đơn vị và tích hợp (không gọi API thật, chạy trên dữ liệu tạm):

```bash
python -m unittest discover -s tests -v
```

---

## 📄 Giấy phép

Dự án được phát hành theo giấy phép **MIT License** — xem chi tiết tại [LICENSE](file:///e:/NLP/AI_Translator/LICENSE).
