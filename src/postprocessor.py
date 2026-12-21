import re
from collections import Counter
from typing import Dict, List, Optional, Tuple
import pandas as pd
from rapidfuzz import fuzz

from src.preprocessor import UniversalTextPreprocessor


class TextPostprocessor:
    _TOKEN_RE = re.compile(r'\[T\d+\]')
    _HTML_TAG_RE = re.compile(r'<(/?)([a-zA-Z0-9_-]+)(?:=[^>]*)?>')
    _EN_FUNCTION_WORDS = {
        "the", "and", "that", "this", "with", "from", "your", "you", "are", "was", "were",
        "have", "has", "had", "not", "but", "for", "will", "would", "should", "could",
        "into", "about", "there", "here", "their", "they", "she", "his", "him", "her",
        "please", "press", "hold", "continue", "cannot", "never", "always", "something",
    }

    def unmask_and_repair_checked(
        self,
        translated_text: str,
        mapping: Dict[str, str]
    ) -> Tuple[str, List[str]]:
        """
        Khôi phục các thẻ [T0], [T1]... trong một lần quét (tránh xung đột chuỗi sau replace).
        Trả về (chuỗi đã khôi phục, danh sách thẻ gốc bị model làm mất).
        Nếu translated_text rỗng, trả về ("", []) để không đánh dấu nhầm là đã dịch.
        """
        restored = "" if translated_text is None else str(translated_text).strip()
        if not restored:
            return "", []

        if not mapping:
            return restored, []

        seen_tokens = set()

        def _replacer(match):
            token = match.group(0)
            if token in mapping:
                seen_tokens.add(token)
                return mapping[token]
            return token

        restored = self._TOKEN_RE.sub(_replacer, restored)
        missing = [val for token, val in mapping.items() if token not in seen_tokens]
        if missing:
            restored = f"{restored} {' '.join(missing)}".strip()
        return restored, missing

    def unmask_and_repair(self, translated_text: str, mapping: Dict[str, str]) -> str:
        restored, _ = self.unmask_and_repair_checked(translated_text, mapping)
        return restored

    @staticmethod
    def strip_hallucinated_tags(source_text: str, translated_text: str) -> str:
        """
        Loại bỏ các thẻ định dạng <...> hoặc token [T*] do LLM tự ý sinh thêm
        không tồn tại (hoặc vượt quá số lượng) trong câu nguồn (vd: <i></i>, <page> thừa).
        """
        if not translated_text:
            return translated_text
        src = "" if source_text is None else str(source_text)
        tgt = str(translated_text)

        src_tag_counts = Counter(
            (is_close, name.lower()) for is_close, name in TextPostprocessor._HTML_TAG_RE.findall(src)
        )
        seen_tag_counts: Counter = Counter()
        out_parts: List[str] = []
        last_end = 0
        for m in TextPostprocessor._HTML_TAG_RE.finditer(tgt):
            key = (m.group(1), m.group(2).lower())
            if seen_tag_counts[key] < src_tag_counts[key]:
                seen_tag_counts[key] += 1
                continue
            out_parts.append(tgt[last_end:m.start()])
            # Tránh tạo 2 khoảng trắng liên tiếp khi xóa một thẻ đứng giữa hai khoảng trắng
            prev_ch = tgt[m.start() - 1] if m.start() > 0 else ""
            next_ch = tgt[m.end()] if m.end() < len(tgt) else ""
            last_end = m.end() + (1 if prev_ch == " " and next_ch == " " else 0)
        if last_end > 0:
            out_parts.append(tgt[last_end:])
            tgt = "".join(out_parts)

        # Xóa token [T0], [T1]... ảo nếu câu nguồn gốc không chứa nguyên văn token đó
        src_literal_tokens = set(TextPostprocessor._TOKEN_RE.findall(src))
        tgt = TextPostprocessor._TOKEN_RE.sub(
            lambda m: m.group(0) if m.group(0) in src_literal_tokens else "",
            tgt,
        )
        return tgt.strip()

    @staticmethod
    def sanitize_short_ui_period(
        source_text: str,
        translated_text: str,
        category: str,
        preprocessor: Optional[UniversalTextPreprocessor] = None,
    ) -> str:
        """Loại bỏ dấu chấm thừa ở cuối câu dịch UI ngắn khi câu gốc không kết thúc bằng dấu kết câu."""
        if category != "UI" or not translated_text:
            return translated_text
        prep = preprocessor or UniversalTextPreprocessor()
        src_clean = prep.strip_tags(source_text).strip()
        tgt = translated_text.strip()
        if not src_clean or prep.count_words(source_text) > 4:
            return translated_text
        if src_clean[-1] not in ".!?:" and tgt.endswith(".") and not tgt.endswith("..."):
            return tgt[:-1].rstrip()
        return translated_text

    def validate_translation(
        self,
        source_text: str,
        translated_text: str,
        matched_glossary: Optional[Dict[str, str]] = None,
        missing_tags: Optional[List[str]] = None,
        category: str = "Item/Skill",
        preprocessor: Optional[UniversalTextPreprocessor] = None,
        allowed_unchanged: Optional[set] = None,
    ) -> List[str]:
        """
        Kiểm tra nhanh lỗi chất lượng trên CPU (0 API call):
        1) Mất tag [T*] hoặc lệch cặp thẻ mở/đóng HTML/RichText
        2) Không tuân thủ cặp thuật ngữ trong matched_glossary
        3) Sót cụm tiếng Anh chưa dịch
        4) Giãn nở câu quá dài ở nhóm UI (> x2.2)
        """
        issues: List[str] = []
        prep = preprocessor or UniversalTextPreprocessor()
        src = "" if source_text is None else str(source_text).strip()
        tgt = "" if translated_text is None else str(translated_text).strip()
        if not tgt:
            return ["Bản dịch rỗng"]

        if missing_tags:
            issues.append(f"Thiếu thẻ tag gốc: {', '.join(missing_tags)}")

        # Kiểm tra cân bằng thẻ HTML/RichText giữa nguồn và đích
        src_tags = Counter((is_close, name.lower()) for is_close, name in self._HTML_TAG_RE.findall(src))
        tgt_tags = Counter((is_close, name.lower()) for is_close, name in self._HTML_TAG_RE.findall(tgt))
        if src_tags != tgt_tags:
            issues.append("Lệch số lượng hoặc cặp thẻ định dạng <...>")

        # Kiểm tra tuân thủ glossary cho từng dòng
        tgt_clean = prep.strip_tags(tgt)
        tgt_clean_low = tgt_clean.lower()
        for en_t, vi_t in (matched_glossary or {}).items():
            vi_clean = str(vi_t).strip()
            if not vi_clean:
                continue
            if not re.search(r'(?<!\w)' + re.escape(vi_clean.lower()) + r'(?!\w)', tgt_clean_low):
                issues.append(f"Chưa dùng đúng glossary '{en_t}' -> '{vi_clean}'")

        # Kiểm tra sót tiếng Anh chưa dịch (bỏ qua từ trong glossary / unchanged / chữ viết hoa toàn bộ)
        allowed_low = {str(w).strip().lower() for w in (allowed_unchanged or set()) if str(w).strip()}
        for en_t, vi_t in (matched_glossary or {}).items():
            for tok in re.findall(r'[a-zA-Z]{2,}', f"{en_t} {vi_t}"):
                allowed_low.add(tok.lower())

        src_wc = prep.count_words(src)
        tgt_wc = prep.count_words(tgt)
        if src_wc >= 2 and prep.has_translatable_text(src):
            # Nếu câu nguồn và câu dịch giống nhau gần như hoàn toàn ở chữ cái ASCII
            src_alpha = re.sub(r'[^a-zA-Z]+', ' ', prep.strip_tags(src)).strip().lower()
            tgt_alpha = re.sub(r'[^a-zA-Z]+', ' ', tgt_clean).strip().lower()
            if src_alpha and src_alpha == tgt_alpha and src_alpha not in allowed_low:
                issues.append("Bản dịch vẫn giữ nguyên tiếng Anh")
            else:
                ascii_tokens = re.findall(r"\b[a-zA-Z]{2,}\b", tgt_clean)
                non_allowed = [
                    w.lower() for w in ascii_tokens
                    if not w.isupper() and w.lower() not in allowed_low
                ]
                func_hits = [w for w in non_allowed if w in self._EN_FUNCTION_WORDS]
                if len(func_hits) >= 2:
                    issues.append(f"Sót cụm tiếng Anh chưa dịch ({', '.join(func_hits[:3])})")

        # Kiểm tra độ giãn nở quá mức ở nhãn UI ngắn
        if category == "UI" and src_wc >= 2 and tgt_wc > max(7, int(src_wc * 2.2)):
            issues.append(f"Nhãn UI quá dài ({tgt_wc}/{src_wc} từ), cần rút gọn súc tích hơn")

        return issues

    def evaluate_alignment(
        self,
        df: pd.DataFrame,
        human_col: str = "TIẾNG VIỆT",
        machine_col: str = "DỊCH MÁY",
        preprocessor: UniversalTextPreprocessor = None
    ) -> Dict[str, float]:
        """So sánh nhanh bằng RapidFuzz (C++), tách riêng nhóm UI ngắn (<5 từ) và Lore dài (>=5 từ), kèm điểm sạch tag."""
        if machine_col not in df.columns or human_col not in df.columns:
            return {}

        prep = preprocessor or UniversalTextPreprocessor()
        compared, exact_matches, total_similarity, total_clean_sim = 0, 0, 0.0, 0.0
        ui_compared, ui_exact, ui_sim = 0, 0, 0.0
        lore_compared, lore_exact, lore_sim = 0, 0, 0.0

        for hu_raw, ma_raw in zip(df[human_col].tolist(), df[machine_col].tolist()):
            vi_human = str(hu_raw).strip()
            vi_machine = str(ma_raw).strip()

            if vi_human and vi_human.lower() != "nan" and vi_machine and vi_machine.lower() != "nan":
                sim = fuzz.ratio(vi_human, vi_machine) / 100.0
                clean_sim = fuzz.ratio(prep.strip_tags(vi_human), prep.strip_tags(vi_machine)) / 100.0
                is_exact = (vi_human == vi_machine)

                compared += 1
                total_similarity += sim
                total_clean_sim += clean_sim
                if is_exact:
                    exact_matches += 1

                if prep.count_words(vi_human) < 5:
                    ui_compared += 1
                    ui_sim += sim
                    if is_exact:
                        ui_exact += 1
                else:
                    lore_compared += 1
                    lore_sim += sim
                    if is_exact:
                        lore_exact += 1

        if compared == 0:
            return {
                "compared_lines": 0, "exact_matches": 0, "exact_match_rate": 0.0,
                "avg_similarity": 0.0, "clean_avg_similarity": 0.0,
                "ui_lines": 0, "ui_exact_rate": 0.0, "ui_similarity": 0.0,
                "lore_lines": 0, "lore_exact_rate": 0.0, "lore_similarity": 0.0
            }

        return {
            "compared_lines": compared,
            "exact_matches": exact_matches,
            "exact_match_rate": round((exact_matches / compared) * 100, 2),
            "avg_similarity": round((total_similarity / compared) * 100, 2),
            "clean_avg_similarity": round((total_clean_sim / compared) * 100, 2),
            "ui_lines": ui_compared,
            "ui_exact_rate": round((ui_exact / ui_compared) * 100, 2) if ui_compared else 0.0,
            "ui_similarity": round((ui_sim / ui_compared) * 100, 2) if ui_compared else 0.0,
            "lore_lines": lore_compared,
            "lore_exact_rate": round((lore_exact / lore_compared) * 100, 2) if lore_compared else 0.0,
            "lore_similarity": round((lore_sim / lore_compared) * 100, 2) if lore_compared else 0.0
        }
