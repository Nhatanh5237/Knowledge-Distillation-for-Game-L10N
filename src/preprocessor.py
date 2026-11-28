import re
import json
import os
from typing import Tuple, Dict, List

class UniversalTextPreprocessor:
    # Các mẫu thẻ/biến phổ biến trên Unity, Unreal, RPG Maker, Ren'Py, Godot
    DEFAULT_PATTERNS = [
        r'<[^>]+>',                          # Thẻ XML/HTML/RichText: <color=...>, <mspace=1.5em>, </color>
        r'\{\{[^}]+\}\}',                    # Biến ngoặc kép: {{player}}
        r'\{[^}]+\}',                        # Biến Unity/Unreal/Ren'Py: {0}, {name}, {w=0.5}
        r'\[[a-zA-Z0-9_]+\]',                # Biến Ren'Py/BBCode: [player], [b], [/b]
        r'\\[nrt]',                          # Ký tự điều khiển literal: \n, \r, \t
        r'\\[vVcCnNiIgGpP]\[\d+\]',          # Mã RPG Maker: \v[1], \c[2], \n[1]
        r'%[-+0 #]*\d*(?:\.\d+)?[sdifuxX%]', # Định dạng printf: %s, %d, %.2f, %%
        r'\n'                                # Xuống dòng thực tế
    ]

    def __init__(self, tags_config_path: str = None):
        patterns = list(self.DEFAULT_PATTERNS)
        if tags_config_path and os.path.exists(tags_config_path):
            with open(tags_config_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                custom = data.get("custom_regex", [])
                if isinstance(custom, list):
                    patterns = custom + patterns  # Ưu tiên regex riêng của game trước

        self.tag_pattern = re.compile('(' + '|'.join(patterns) + ')')

    def mask_tags(self, text: str) -> Tuple[str, Dict[str, str]]:
        if not isinstance(text, str):
            text = "" if text is None else str(text)
        mapping: Dict[str, str] = {}

        def _replacer(match):
            token = f"[T{len(mapping)}]"
            mapping[token] = match.group(0)
            return token

        masked_text = self.tag_pattern.sub(_replacer, text.strip())
        return masked_text, mapping