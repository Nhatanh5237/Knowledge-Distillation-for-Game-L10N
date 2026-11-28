import os
import glob
import json
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
PRIMARY_MODEL = "gemini-3.5-flash-lite"
FALLBACK_MODEL = "gemini-2.5-flash-lite"

BATCH_SIZE = 20
SLEEP_BETWEEN_BATCHES = 2.0


class ProjectConfig:
    def __init__(self, input_folder: str):
        if os.path.isabs(input_folder) or os.path.exists(input_folder):
            self.input_dir = os.path.abspath(input_folder)
            self.project_name = os.path.basename(self.input_dir)
        else:
            self.project_name = os.path.basename(input_folder.strip("/\\"))
            self.input_dir = os.path.join(BASE_DIR, "data", "input", self.project_name)

        self.global_config_dir = os.path.join(BASE_DIR, "config", "_global")
        self.output_dir = os.path.join(BASE_DIR, "data", "output", self.project_name)

        os.makedirs(self.input_dir, exist_ok=True)
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.global_config_dir, exist_ok=True)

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

    # Cho phép nhập trực tiếp tên thư mục
    if choice in projects:
        return os.path.join("data", "input", choice)

    raise ValueError(f"Lựa chọn không hợp lệ: '{choice}'")