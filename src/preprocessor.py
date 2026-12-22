import json
import os
import re
from typing import Dict, List, Tuple


class UniversalTextPreprocessor:
    # Các mẫu thẻ/biến phổ biến trên Unity, Unreal, RPG Maker, Ren'Py, Godot
    DEFAULT_PATTERNS = [
        r'</?[a-zA-Z](?:(?!\\n)[^>\n])*>',   # Thẻ XML/HTML/RichText: <color=...>, <mspace=1.5em>, </color> (tránh nuốt nhầm dấu < như <2nm)
        r'\{\{[^}]+\}\}',                    # Biến ngoặc kép: {{player}}
        r'\{[^}]+\}',                        # Biến Unity/Unreal/Ren'Py: {0}, {name}, {w=0.5}
        r'\[[a-zA-Z0-9_]+\]',                # Biến Ren'Py/BBCode: [player], [b], [/b]
        r'\\[nrt]',                          # Ký tự điều khiển literal: \n, \r, \t
        r'\\[vVcCnNiIgGpP]\[\d+\]',          # Mã RPG Maker: \v[1], \c[2], \n[1]
        r'%[-+0 #]*\d*(?:\.\d+)?[sdifuxX%]', # Định dạng printf: %s, %d, %.2f, %%
        r'\n'                                # Xuống dòng thực tế
    ]

    _SEMANTIC_STRUCTURAL_RE = re.compile(
        r'^(?:\\n|\\r|\\t|\n|<title>|</title>|<page>|</page>|<b>|</b>|<i>|</i>|<br\s*/?>)$',
        re.IGNORECASE,
    )

    def __init__(self, tags_config_path: str = None):
        patterns = list(self.DEFAULT_PATTERNS)
        if tags_config_path and os.path.exists(tags_config_path):
            with open(tags_config_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                custom = data.get("custom_regex", [])
                if isinstance(custom, list):
                    valid_custom = [p for p in custom if isinstance(p, str) and p.strip()]
                    patterns = valid_custom + patterns  # Ưu tiên regex riêng của game trước

        self.tag_pattern = re.compile('(' + '|'.join(patterns) + ')')

    def mask_tags(self, text: str, preserve_semantic: bool = False) -> Tuple[str, Dict[str, str]]:
        if not isinstance(text, str):
            text = "" if text is None else str(text)
        mapping: Dict[str, str] = {}

        def _replacer(match):
            raw_tag = match.group(0)
            if preserve_semantic and self._SEMANTIC_STRUCTURAL_RE.match(raw_tag):
                return raw_tag
            token = f"[T{len(mapping)}]"
            mapping[token] = raw_tag
            return token

        masked_text = self.tag_pattern.sub(_replacer, text.strip())
        return masked_text, mapping

    def strip_tags(self, text: str) -> str:
        """Loại bỏ toàn bộ thẻ định dạng/biến số theo cấu hình regex thống nhất."""
        if not isinstance(text, str):
            text = "" if text is None else str(text)
        stripped = self.tag_pattern.sub(' ', text)
        return re.sub(r'\s+', ' ', stripped).strip()

    def has_translatable_text(self, text: str) -> bool:
        """Kiểm tra dòng có chứa chữ cái thực sự để dịch hay chỉ là tag/số/ký tự đặc biệt."""
        cleaned = self.strip_tags(text)
        return any(ch.isalpha() for ch in cleaned)

    def count_words(self, text: str) -> int:
        """Đếm số từ thực tế sau khi đã bỏ toàn bộ thẻ tag."""
        cleaned = self.strip_tags(text)
        return len(cleaned.split()) if cleaned else 0

    def classify_category(self, raw_text: str) -> str:
        """Phân loại nhanh thể loại văn bản (UI | Item/Skill | Dialogue | Lore) trên CPU."""
        raw_str = "" if raw_text is None else str(raw_text)
        cleaned = self.strip_tags(raw_str)
        wc = len(cleaned.split()) if cleaned else 0
        if wc <= 4:
            return "UI"
        if '"' in raw_str or "“" in raw_str or cleaned.endswith("?") or cleaned.endswith("!"):
            return "Dialogue"
        if wc >= 22 or "\\n" in raw_str or "\n" in raw_str:
            return "Lore"
        return "Item/Skill"

    def mask_example_pair(
        self,
        en_text: str,
        vi_text: str,
        preserve_semantic: bool = False,
    ) -> Tuple[str, str]:
        """
        Mask đồng bộ một cặp câu mẫu (EN, VI) theo đúng mapping [T0], [T1]... của EN
        khi hai phía có cùng tập thẻ tag cần mask; nếu lệch thẻ thì giữ nguyên bản gốc để tránh nhiễu.
        """
        masked_en, mapping = self.mask_tags(en_text, preserve_semantic=preserve_semantic)
        if not mapping:
            return masked_en, vi_text.strip()

        en_tags = sorted(mapping.values())
        vi_str = vi_text.strip()
        vi_tags_all = self.tag_pattern.findall(vi_str)
        vi_tags = (
            sorted(t for t in vi_tags_all if not self._SEMANTIC_STRUCTURAL_RE.match(t))
            if preserve_semantic
            else sorted(vi_tags_all)
        )
        if en_tags != vi_tags:
            return en_text.strip(), vi_str

        # Ánh xạ từng tag trong VI theo thứ tự token tương ứng từ EN
        remaining_tokens: Dict[str, List[str]] = {}
        for token, raw_tag in mapping.items():
            remaining_tokens.setdefault(raw_tag, []).append(token)

        def _vi_replacer(match):
            raw_tag = match.group(0)
            if preserve_semantic and self._SEMANTIC_STRUCTURAL_RE.match(raw_tag):
                return raw_tag
            queue = remaining_tokens.get(raw_tag)
            if queue:
                return queue.pop(0)
            return raw_tag

        masked_vi = self.tag_pattern.sub(_vi_replacer, vi_str)
        return masked_en, masked_vi
