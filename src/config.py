import glob
import json
import os
import re
import shutil
from dotenv import load_dotenv

from src.preprocessor import UniversalTextPreprocessor

load_dotenv()

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
PRIMARY_MODEL = os.getenv("PRIMARY_MODEL", "gemini-3.6-flash")
FALLBACK_MODEL = os.getenv("FALLBACK_MODEL", "gemini-3.5-flash-lite")

def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, "").strip() or default)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, "").strip() or default)
    except ValueError:
        return default


# Cấu hình chia lô động (Dynamic Token/Word Budgeting) - mọi giá trị đều ghi đè được qua .env
MAX_WORDS_PER_BATCH = _env_int("MAX_WORDS_PER_BATCH", 400)   # Ngưỡng trọng số từ tối đa trong 1 lô (tránh timeout 504 ở các cụm Lore dài)
MAX_LINES_PER_BATCH = _env_int("MAX_LINES_PER_BATCH", 30)    # Số dòng tối đa trong 1 lô (áp dụng khi gặp nhiều dòng UI ngắn)
SINGLE_LORE_THRESHOLD = _env_int("SINGLE_LORE_THRESHOLD", 120)  # Dòng thực sự dài (>= 120 từ) mới tách thành lô riêng 1 dòng để tiết kiệm Free Tier RPM/RPD
BATCH_SIZE = MAX_LINES_PER_BATCH  # Giữ tương thích ngược nếu module khác gọi tới
SLEEP_BETWEEN_BATCHES = _env_float("SLEEP_BETWEEN_BATCHES", 0.0)  # Giữ tương thích; pipeline song song không còn nghỉ cố định giữa các lô
MAX_HISTORY_FILES = 5       # Số lượng bản lịch sử tối đa giữ lại trong history/ và benchmarks/

# Chạy song song: các lô được gom thành "phân đoạn" liên tục, mỗi phân đoạn dịch tuần tự trong 1 luồng
# để dòng đầu lô sau vẫn thấy bản dịch của lô trước (ngữ cảnh ctx_before).
MAX_WORKERS = max(1, _env_int("MAX_WORKERS", 2))             # Mặc định 2 luồng cho Free Tier để giảm đụng độ 429 RPM (tăng qua .env nếu dùng Paid Tier)
SEGMENT_MAX_BATCHES = max(1, _env_int("SEGMENT_MAX_BATCHES", 8))  # Số lô tối đa trong 1 phân đoạn (nhỏ hơn = cân tải tốt hơn)
CHECKPOINT_EVERY_SECONDS = _env_float("CHECKPOINT_EVERY_SECONDS", 15.0)
API_MIN_INTERVAL = max(0.0, _env_float("API_MIN_INTERVAL", 0.5))  # Giãn nhịp tối thiểu giữa các call API (tự nới rộng khi gặp 429)
FALLBACK_COOLDOWN_SECONDS = max(0.0, _env_float("FALLBACK_COOLDOWN_SECONDS", 30.0))  # Thời gian tạm ưu tiên fallback_model sau khi model chính gặp 429/503 liên tiếp

# Mức "suy nghĩ" của model khi dịch. Dịch sát nghĩa không cần suy nghĩ sâu -> bật mức thấp để giảm độ trễ.
# THINKING_LEVEL: minimal | low | medium | high (để trống = dùng mặc định của model)
# THINKING_BUDGET: số nguyên (vd 0 để tắt, dành cho dòng model dùng ngân sách token); nếu đặt thì ưu tiên hơn THINKING_LEVEL
# Nếu model từ chối cấu hình này, gemini_core sẽ tự hạ xuống cấu hình khác rồi cuối cùng là mặc định.
THINKING_LEVEL = os.getenv("THINKING_LEVEL", "low").strip().lower()
THINKING_BUDGET = os.getenv("THINKING_BUDGET", "").strip()


def resolve_safe_path(target_path: str, base_dir: str = BASE_DIR) -> str:
    """Chuẩn hóa đường dẫn và ngăn chặn Path Traversal ra ngoài base_dir."""
    base_abs = os.path.abspath(base_dir)
    candidate = target_path if os.path.isabs(target_path) else os.path.join(base_abs, target_path)
    target_abs = os.path.abspath(candidate)
    if os.path.commonpath([base_abs, target_abs]) != base_abs:
        raise ValueError(f"Đường dẫn nằm ngoài phạm vi cho phép: {target_path}")
    return target_abs


class ProjectConfig:
    def __init__(self, input_folder: str):
        if os.path.isabs(input_folder) or os.path.exists(input_folder):
            self.input_dir = os.path.abspath(input_folder)
            self.project_name = os.path.basename(self.input_dir)
        else:
            self.project_name = os.path.basename(input_folder.strip("/\\"))
            self.input_dir = os.path.join(BASE_DIR, "data", "input", self.project_name)

        self.global_config_dir = os.path.join(BASE_DIR, "config", "global")
        self.output_dir = os.path.join(BASE_DIR, "data", "output", self.project_name)

        # Phân tách thư mục con giúp output của mọi dự án luôn gọn gàng
        self.latest_dir = os.path.join(self.output_dir, "latest")
        self.history_dir = os.path.join(self.output_dir, "history")
        self.packs_dir = os.path.join(self.output_dir, "knowledge_packs")
        self.benchmarks_dir = os.path.join(self.output_dir, "benchmarks")

        for folder in [
            self.input_dir,
            self.output_dir,
            self.latest_dir,
            self.history_dir,
            self.packs_dir,
            self.benchmarks_dir,
            self.global_config_dir,
        ]:
            os.makedirs(folder, exist_ok=True)

        self.input_csv_path = self._detect_source_csv()
        self.project_meta_path = os.path.join(self.input_dir, "project.json")
        self.glossary_path = os.path.join(self.input_dir, "glossary.json")
        self.rules_path = os.path.join(self.input_dir, "rules.md")
        self.tags_path = os.path.join(self.input_dir, "tags.json")

        self.meta = self._init_and_load_meta()
        self.columns = self.meta.get("columns", {
            "id": "STT",
            "source": "TIẾNG ANH",
            "human": "TIẾNG VIỆT",
            "machine": "DỊCH MÁY"
        })

    def _detect_source_csv(self) -> str:
        csv_files = sorted(glob.glob(os.path.join(self.input_dir, "*.csv")))
        return csv_files[0] if csv_files else os.path.join(self.input_dir, "source.csv")

    def _init_and_load_meta(self) -> dict:
        default_meta = {
            "project_name": self.project_name,
            "source_lang": "English",
            "target_lang": "Vietnamese",
            "genre_and_tone": "Game localization - giữ đúng bối cảnh và sắc thái nguyên tác",
            "columns": {
                "id": "STT",
                "source": "TIẾNG ANH",
                "human": "TIẾNG VIỆT",
                "machine": "DỊCH MÁY"
            }
        }
        if not os.path.exists(self.project_meta_path):
            with open(self.project_meta_path, "w", encoding="utf-8") as f:
                json.dump(default_meta, f, ensure_ascii=False, indent=2)
        else:
            with open(self.project_meta_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
                if isinstance(loaded, dict):
                    default_meta.update(loaded)

        if not os.path.exists(self.glossary_path):
            with open(self.glossary_path, "w", encoding="utf-8") as f:
                json.dump({}, f, ensure_ascii=False, indent=2)
        if not os.path.exists(self.rules_path):
            with open(self.rules_path, "w", encoding="utf-8") as f:
                f.write(f"# Quy tắc dịch cho dự án: {self.project_name}\n")
        if not os.path.exists(self.tags_path):
            with open(self.tags_path, "w", encoding="utf-8") as f:
                json.dump({"custom_regex": []}, f, ensure_ascii=False, indent=2)

        return default_meta


def build_dynamic_batches(
    df,
    target_indices: list,
    src_col: str,
    max_words: int = MAX_WORDS_PER_BATCH,
    max_lines: int = MAX_LINES_PER_BATCH,
    preprocessor: UniversalTextPreprocessor = None,
    single_lore_threshold: int = SINGLE_LORE_THRESHOLD,
) -> list:
    """
    Gom nhóm các dòng liên tiếp theo ngưỡng trọng số từ và số dòng tối đa.
    - Giữ nguyên thứ tự gốc của file CSV để bảo toàn mạch hội thoại.
    - Cô lập riêng các đoạn Lore dài (>= single_lore_threshold từ) thành lô 1 dòng để tránh timeout 504.
    """
    prep = preprocessor or UniversalTextPreprocessor()
    batches = []
    current_batch = []
    current_weight = 0

    for idx in target_indices:
        raw_text = str(df.at[idx, src_col])
        word_count = max(1, prep.count_words(raw_text))
        tag_count = len(prep.tag_pattern.findall(raw_text))
        line_weight = word_count + tag_count * 2

        # Cô lập đoạn Lore dài thành lô 1 dòng riêng biệt
        if word_count >= single_lore_threshold:
            if current_batch:
                batches.append(current_batch)
                current_batch = []
                current_weight = 0
            batches.append([idx])
            continue

        if current_batch and (current_weight + line_weight > max_words or len(current_batch) >= max_lines):
            batches.append(current_batch)
            current_batch = [idx]
            current_weight = line_weight
        else:
            current_batch.append(idx)
            current_weight += line_weight

    if current_batch:
        batches.append(current_batch)

    return batches


def save_latest_and_history_csv(df, proj: ProjectConfig, timestamp: str, keep_last_n: int = MAX_HISTORY_FILES):
    """Lưu file CSV thành phẩm có gắn timestamp vào latest/ (chỉ giữ 1 bản mới nhất) và history/ (giữ N bản)."""
    pattern = f"{proj.project_name}_translated_*.csv"
    for old_latest in glob.glob(os.path.join(proj.latest_dir, pattern)):
        os.remove(old_latest)

    filename = f"{proj.project_name}_translated_{timestamp}.csv"
    latest_path = os.path.join(proj.latest_dir, filename)
    df.to_csv(latest_path, index=False, encoding="utf-8-sig")

    history_path = os.path.join(proj.history_dir, filename)
    shutil.copy2(latest_path, history_path)

    history_files = sorted(glob.glob(os.path.join(proj.history_dir, pattern)))
    if len(history_files) > keep_last_n:
        for old_file in history_files[:-keep_last_n]:
            os.remove(old_file)

    return latest_path, history_path


def save_latest_and_benchmark_text(content: str, proj: ProjectConfig, prefix: str, ext: str, timestamp: str, keep_last_n: int = MAX_HISTORY_FILES):
    """Lưu báo cáo/patch (HTML, JSON) có gắn timestamp vào latest/ (1 bản mới nhất) và benchmarks/ (giữ N bản)."""
    pattern = f"{prefix}_{proj.project_name}_*.{ext}"
    for old_latest in glob.glob(os.path.join(proj.latest_dir, pattern)):
        os.remove(old_latest)

    filename = f"{prefix}_{proj.project_name}_{timestamp}.{ext}"
    latest_path = os.path.join(proj.latest_dir, filename)
    with open(latest_path, "w", encoding="utf-8") as f:
        f.write(content)

    bench_path = os.path.join(proj.benchmarks_dir, filename)
    shutil.copy2(latest_path, bench_path)

    bench_files = sorted(glob.glob(os.path.join(proj.benchmarks_dir, pattern)))
    if len(bench_files) > keep_last_n:
        for old_file in bench_files[:-keep_last_n]:
            os.remove(old_file)

    return latest_path, bench_path


def list_available_projects(base_input_dir: str = None) -> list:
    """Quét toàn bộ thư mục dự án hợp lệ nằm trong data/input/."""
    root = base_input_dir or os.path.join(BASE_DIR, "data", "input")
    if not os.path.exists(root):
        return []
    projects = [
        d for d in sorted(os.listdir(root))
        if os.path.isdir(os.path.join(root, d)) and not d.startswith((".", "_"))
    ]
    return projects


def select_project_dir(default_name: str = None) -> str:
    """Hiển thị danh sách thư mục dự án trong data/input/ để chọn bằng số thứ tự."""
    projects = list_available_projects()
    if not projects:
        raise FileNotFoundError("Không tìm thấy thư mục dự án nào trong data/input/!")

    print("📁 DANH SÁCH DỰ ÁN KHẢ DỤNG TRONG data/input/:")
    for idx, name in enumerate(projects, start=1):
        marker = " (mặc định)" if default_name and name.lower() == default_name.lower() else ""
        print(f"   [{idx}] {name}{marker}")

    choice = input(f"\n👉 Nhập số thứ tự dự án (1-{len(projects)}) hoặc Enter để chọn mặc định: ").strip()
    if not choice:
        if default_name:
            for p in projects:
                if p.lower() == default_name.lower():
                    return os.path.join("data", "input", p)
        return os.path.join("data", "input", projects[0])

    if choice.isdigit() and 1 <= int(choice) <= len(projects):
        selected = projects[int(choice) - 1]
        return os.path.join("data", "input", selected)

    if choice in projects:
        return os.path.join("data", "input", choice)

    raise ValueError(f"Lựa chọn không hợp lệ: '{choice}'")