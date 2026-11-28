# 🎮 AI Game Localization Pipeline

Hệ thống hỗ trợ bản địa hóa (localization) trò chơi điện tử sang tiếng Việt theo kiến trúc lai (**Hybrid Pipeline**): **tối ưu hóa tài nguyên bằng cách chỉ dùng LLM (Gemini API) cho tác vụ dịch thuật và phân tích văn phong**, trong khi toàn bộ khâu tìm kiếm câu mẫu, đối chiếu từ điển và đánh giá chất lượng chạy 100% cục bộ trên CPU.

## ✨ Tính năng nổi bật

- **Đa dự án không cần sửa code (Plug & Play):** Tự động quét thư mục trong `data/input/`, tự sinh cấu hình độc lập (`project.json`, `glossary.json`, `rules.md`, `tags.json`) cho từng tựa game.
- **Tối ưu chi phí & tốc độ (Zero-Embedding API):**
  - Truy xuất câu mẫu tương đồng bằng **TF-IDF + Cosine Similarity** kết hợp **Length Alignment** (`scikit-learn`) chạy dưới 0.05 giây trên CPU.
  - Chấm điểm đối chiếu bản dịch bằng **RapidFuzz** (C++), nhanh gấp ~50–100 lần so với `difflib`.
- **Bảo toàn định dạng tuyệt đối:** Tự động che (mask) và khôi phục các thẻ HTML (`<color=...>`, `<i>`), biến hệ thống (`{purgepoints}`, `%s`), ký tự ngắt dòng (`\n`, `\r`) sau khi dịch.
- **Tách bạch Từ điển thủ công & Gợi ý:** Tôn trọng 100% từ điển thủ công (`glossary.json`) do người dịch quy định; các thuật ngữ do hệ thống tự rút trích chỉ lưu ở file tham khảo (`glossary_suggested.json`), không tự ý ghi đè.
- **Phân tích văn phong thông minh:** Chỉ gọi API 1 lần duy nhất trong giai đoạn huấn luyện (`train.ipynb`) để đúc kết giọng văn, hệ thống đại từ nhân xưng và quy tắc dịch thành file `rules.md`.

## 📁 Cấu trúc thư mục

```text
AI_Translator/
├── config/
│   └── _global/
│       └── base_rules.md          # Quy tắc bản địa hóa nền tảng áp dụng chung
├── data/
│   ├── input/                     # Thư mục chứa từng dự án game
│   │   └── <Project_Name>/
│   │       ├── source.csv         # Dữ liệu nguồn (CSV)
│   │       ├── project.json       # Khai báo ngôn ngữ, thể loại & tên cột CSV
│   │       ├── glossary.json      # Từ điển thuật ngữ thủ công (Nguồn chân lý)
│   │       ├── rules.md           # Quy tắc & phong cách dịch riêng của game
│   │       └── tags.json          # Regex nhận diện thẻ/biến đặc thù
│   └── output/                    # Kết quả dịch, checkpoint và gói tri thức
│       └── <Project_Name>/
│           ├── knowledge_pack_*/  # Gói tri thức xuất từ train.ipynb
│           └── *_translated_*.csv # File thành phẩm hoàn chỉnh
├── src/
│   ├── config.py                  # Quản lý cấu hình đa dự án & menu chọn động
│   ├── preprocessor.py            # Che (mask) thẻ tag & biến hệ thống
│   ├── memory_learner.py          # Nạp từ điển & truy xuất mẫu TF-IDF cục bộ
│   ├── knowledge_distiller.py     # Trích xuất thống kê & phân tích văn phong AI
│   ├── gemini_core.py             # Lõi gọi Gemini API dịch theo batch & retry
│   └── postprocessor.py           # Khôi phục tag & đánh giá RapidFuzz
├── train.ipynb                    # Notebook đúc kết tri thức từ bản dịch mẫu
├── main.ipynb                     # Notebook chạy dịch chính & kiểm thử (Test)
├── requirements.txt               # Danh sách thư viện Python
└── guide.md                       # Tài liệu kiến trúc & quy chuẩn dữ liệu
```

## 🚀 Quy trình vận hành nhanh

1. **Chuẩn bị dự án:** Tạo thư mục `data/input/<Ten_Game>/`, đặt file `.csv` vào đó và điền các thuật ngữ cố định vào `glossary.json`.
2. **Đúc kết tri thức (Tùy chọn nếu đã có dữ liệu dịch mẫu):** Chạy `train.ipynb` $\rightarrow$ chọn dự án theo số thứ tự $\rightarrow$ hệ thống xuất ra `knowledge_pack_*` gồm `rules.md`, `glossary_suggested.json` và kho câu mẫu vàng.
3. **Dịch & Kiểm thử:** Mở `main.ipynb` $\rightarrow$ chọn dự án $\rightarrow$ chạy dịch theo batch (có tự động lưu `checkpoint_latest.csv` sau mỗi batch) và xuất báo cáo đánh giá tách bạch giữa **UI ngắn** và **Hội thoại/Lore**.

## 🛠️ Công nghệ sử dụng

- **LLM Engine:** Google GenAI SDK (`gemini-3.5-flash-lite` / `gemini-2.5-flash-lite`)
- **Local NLP & Search:** `scikit-learn` (TF-IDF Vectorizer), `rapidfuzz`, `pandas`

# 🛠️ Hướng dẫn Cài đặt & Cấu hình Môi trường

Tài liệu này hướng dẫn thiết lập môi trường chạy dự án **AI Game Localization Pipeline** trên máy tính cục bộ (Windows / macOS / Linux).

## 1. Yêu cầu hệ thống

- **Python:** Phiên bản `3.10` đến `3.12` (Khuyên dùng `3.12`).
- **Trình quản lý gói:** `pip` hoặc `conda`.
- **IDE khuyến nghị:** Visual Studio Code (cài sẵn extension **Python** và **Jupyter**).
- **API Key:** Tài khoản Google AI Studio có `GEMINI_API_KEY`.

## 2. Các bước cài đặt

### Bước 1: Clone repository từ GitHub

```bash
git clone <URL_REPOSITORY_CUA_BAN>
cd AI_Translator
```

### Bước 2: Tạo môi trường ảo (Virtual Environment)

**Trên Windows (PowerShell / CMD):**

```bash
python -m venv venv
venv\Scripts\activate
```

**Trên macOS / Linux:**

```bash
python3 -m venv venv
source venv/bin/activate
```

### Bước 3: Cài đặt các thư viện phụ thuộc

Đảm bảo file `requirements.txt` chứa đầy đủ các gói sau:

```text
google-genai>=1.0.0
python-dotenv>=1.0.0
pandas>=2.0.0
httpx>=0.27.0
scikit-learn>=1.3.0
rapidfuzz>=3.0.0
```

Chạy lệnh cài đặt:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### Bước 4: Cấu hình biến môi trường (`.env`)

Tạo một file có tên `.env` tại thư mục gốc của dự án (`AI_Translator/.env`) và thêm khóa API của bạn:

```env
GEMINI_API_KEY=AIzaSyYourActualGeminiApiKeyHere
```

> ⚠️ **Lưu ý bảo mật:** File `.env` đã được khai báo trong `.gitignore`. Tuyệt đối không đẩy khóa API thật lên GitHub.

## 3. Kiểm tra cài đặt trên Jupyter Notebook

1. Mở thư mục `AI_Translator` bằng **VS Code**.
2. Mở file `main.ipynb` hoặc `train.ipynb`.
3. Ở góc trên bên phải của cửa sổ Notebook, nhấn **Select Kernel** $\rightarrow$ chọn đúng môi trường ảo (`venv` hoặc `hand_env`) vừa cài đặt thư viện.
4. Chạy thử cell đầu tiên:
   - Nếu xuất hiện danh sách `📁 DANH SÁCH DỰ ÁN KHẢ DỤNG TRONG data/input/:`, môi trường đã sẵn sàng.
   - Nếu gặp lỗi `ModuleNotFoundError: No module named 'rapidfuzz'`, chạy lệnh `%pip install rapidfuzz scikit-learn` ngay trong một cell của notebook rồi nhấn **Restart Kernel**.
