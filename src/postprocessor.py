import re
from collections import Counter
from typing import Dict, List, Optional, Tuple
import pandas as pd
from rapidfuzz import fuzz

from src.preprocessor import UniversalTextPreprocessor


class TextPostprocessor:
    _TOKEN_RE = re.compile(r'\[T\d+\]')
    _HTML_TAG_RE = re.compile(r'<(/?)([a-zA-Z][a-zA-Z0-9_-]*)(?:=[^>\n]*)?>')
    _VI_TITLE_CONNECTORS = {
        "của", "và", "về", "cho", "trong", "với", "từ", "ở", "tại", "đến", "là", "một",
        "các", "những", "như", "hay", "hoặc", "để", "khi", "nếu", "theo", "qua", "bằng",
        "trên", "dưới", "sau", "trước", "vì", "do", "nên", "mà", "ml", "mg", "cm", "mm", "km", "kg", "nm",
    }
    _EN_TITLE_CONNECTORS = {
        "a", "an", "the", "of", "in", "on", "at", "to", "for", "and", "or",
        "over", "from", "with", "as", "by", "its", "it", "is", "are", "into", "vs",
    }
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
    def normalize_newlines(source_text: str, translated_text: str) -> str:
        """
        Chuẩn hóa định dạng xuống dòng của bản dịch khớp với kiểu nguồn:
        - Nếu nguồn dùng tag literal \\n (không có newline thật): khôi phục mọi newline thật \\n về \\n,
          gộp cặp trùng \\n\\n phát sinh do dư newline và bù \\n cuối nếu nguồn kết thúc bằng \\n.
        - Nếu nguồn dùng newline thật: chuyển literal \\n bị thoát nhầm về newline thật.
        """
        if not translated_text:
            return translated_text
        src = "" if source_text is None else str(source_text)
        tgt = str(translated_text).replace("\r\n", "\n")

        src_has_escaped = "\\n" in src
        src_has_raw = "\n" in src
        if src_has_escaped and not src_has_raw:
            tgt = re.sub(r'\\n[ \t]*\n', lambda _: "\\n", tgt)
            tgt = tgt.replace("\n", "\\n")
            if re.search(r'\\n[ \t]*$', src) and not re.search(r'\\n[ \t]*$', tgt):
                if tgt.count("\\n") < src.count("\\n"):
                    tgt = f"{tgt.rstrip()} \\n"
        elif src_has_raw and not src_has_escaped:
            tgt = tgt.replace("\\n", "\n")
        return tgt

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

    def validate_translation_tiered(
        self,
        source_text: str,
        translated_text: str,
        matched_glossary: Optional[Dict[str, str]] = None,
        missing_tags: Optional[List[str]] = None,
        category: str = "Item/Skill",
        preprocessor: Optional[UniversalTextPreprocessor] = None,
        allowed_unchanged: Optional[set] = None,
        qa_config: Optional[Dict[str, bool]] = None,
    ) -> Tuple[List[str], List[str]]:
        """
        Kiểm tra nhanh lỗi chất lượng trên CPU (0 API call), phân tách 2 mức độ:
        - critical_issues: mất/lệch tag, lệch \\n, sai glossary, giữ nguyên/sót EN, sai hoa mã định danh (cần repair_batch).
        - soft_warnings: cảnh báo mềm như nhãn UI hơi dài hoặc lệch Title/Sentence Case trong <title> (chỉ ghi nhận, tiết kiệm API Free Tier).
        """
        qa_cfg = qa_config or {}
        check_newlines = bool(qa_cfg.get("strict_newline_count", True))
        check_title_case = bool(qa_cfg.get("strict_title_case", True))
        check_special_id = bool(qa_cfg.get("strict_special_id_case", True))
        check_ui_exp = bool(qa_cfg.get("strict_ui_expansion", True))

        critical_issues: List[str] = []
        soft_warnings: List[str] = []
        prep = preprocessor or UniversalTextPreprocessor()
        src = "" if source_text is None else str(source_text).strip()
        tgt = "" if translated_text is None else str(translated_text).strip()
        if not tgt:
            return ["Bản dịch rỗng"], []

        if missing_tags:
            critical_issues.append(f"Thiếu thẻ tag gốc: {', '.join(missing_tags)}")

        # Kiểm tra cân bằng thẻ HTML/RichText giữa nguồn và đích
        src_tags = Counter((is_close, name.lower()) for is_close, name in self._HTML_TAG_RE.findall(src))
        tgt_tags = Counter((is_close, name.lower()) for is_close, name in self._HTML_TAG_RE.findall(tgt))
        if src_tags != tgt_tags:
            critical_issues.append("Lệch số lượng hoặc cặp thẻ định dạng <...>")

        # Kiểm tra số lượng thẻ/dấu xuống dòng (\n)
        if check_newlines:
            src_nl = src.count("\\n") + src.count("\n")
            tgt_nl = tgt.count("\\n") + tgt.count("\n")
            if src_nl > 0 and tgt_nl != src_nl:
                critical_issues.append(f"Lệch số lượng thẻ xuống dòng (\\n): bản dịch có {tgt_nl}/{src_nl}")

        tgt_clean = prep.strip_tags(tgt)
        tgt_clean_low = tgt_clean.lower()
        allowed_low = {str(w).strip().lower() for w in (allowed_unchanged or set()) if str(w).strip()}
        for en_t, vi_t in (matched_glossary or {}).items():
            for tok in re.findall(r'[a-zA-Z]{2,}', f"{en_t} {vi_t}"):
                allowed_low.add(tok.lower())

        # Kiểm tra chưa dịch (critical) hoặc phản chiếu kiểu viết hoa bên trong thẻ <title>...</title> (soft)
        src_titles = re.findall(r'<title>(.*?)</title>', src, flags=re.IGNORECASE | re.DOTALL)
        tgt_titles = re.findall(r'<title>(.*?)</title>', tgt, flags=re.IGNORECASE | re.DOTALL)
        if src_titles and len(src_titles) == len(tgt_titles):
            for st_raw, tt_raw in zip(src_titles, tgt_titles):
                st_clean_title = prep.strip_tags(st_raw).strip()
                tt_clean_title = prep.strip_tags(tt_raw).strip()
                if st_clean_title and st_clean_title.lower() == tt_clean_title.lower():
                    alpha_words = re.findall(r'[a-zA-Z]{2,}', st_clean_title)
                    translatable = [
                        w for w in alpha_words
                        if not w.isupper() and w.lower() not in allowed_low
                    ]
                    if len(alpha_words) >= 2 and len(translatable) >= 1:
                        critical_issues.append(
                            f"Nội dung bên trong thẻ <title>...</title> chưa được dịch sang tiếng Việt ('{st_clean_title}'); hãy dịch nội dung bên trong và chỉ giữ nguyên cặp thẻ <title></title>"
                        )
                        continue

                if not check_title_case:
                    continue
                st_words = re.findall(r"[A-Za-z0-9'-]+", st_clean_title)
                en_content = [
                    w for w in st_words
                    if sum(c.isalpha() for c in w) >= 2 and w.lower() not in self._EN_TITLE_CONNECTORS
                ]
                lower_en = [w for w in en_content if w[0].islower()]
                is_sentence_case = (
                    (len(lower_en) >= 2)
                    or (len(lower_en) == 1 and len(en_content) <= 4 and any(w[0].islower() for w in en_content[1:3]))
                )
                tt_tokens_all = re.findall(r"[A-Za-zÀ-ỹ0-9'-]+", tt_clean_title)

                if is_sentence_case and not st_raw.isupper() and len(tt_tokens_all) >= 2:
                    upper_en_toks = {w.lower() for w in st_words if w and w[0].isupper()}
                    extra_caps = [
                        w for w in tt_tokens_all[1:]
                        if any(c.isalpha() for c in w) and w[0].isupper() and w.lower() not in upper_en_toks
                    ]
                    if len(extra_caps) >= 3 or (len(tt_tokens_all) <= 5 and len(extra_caps) >= 2):
                        soft_warnings.append(
                            "Tiêu đề trong <title>...</title> bị viết hoa từng từ dù bản gốc viết kiểu câu thường (Sentence Case); hãy bỏ viết hoa thừa trừ chữ đầu và tên riêng"
                        )
                        break

                if not is_sentence_case:
                    long_en = [w for w in st_words if sum(c.isalpha() for c in w) >= 4]
                    is_strict_title_case = len(long_en) >= 2 and all(w[0].isupper() for w in long_en)
                    if not is_strict_title_case:
                        continue
                    tt_words = re.findall(r"[A-Za-zÀ-ỹ]+", tt_clean_title)
                    non_conn = [w for w in tt_words if w.lower() not in self._VI_TITLE_CONNECTORS]
                    streak, max_streak = 0, 0
                    for w in non_conn:
                        if w[0].islower():
                            streak += 1
                            max_streak = max(max_streak, streak)
                        else:
                            streak = 0
                    if max_streak >= 3 or (len(non_conn) >= 3 and max_streak >= 2 and non_conn[1][0].islower()):
                        soft_warnings.append("Tiêu đề trong <title>...</title> chưa viết hoa chuẩn Title Case theo bản gốc")
                        break

        # Kiểm tra giữ đúng chữ hoa của mã định danh / tên riêng đặc thù có gạch nối hoặc chữ số
        if check_special_id:
            src_clean_plain = prep.strip_tags(src)
            tgt_clean_all = prep.strip_tags(tgt)
            special_ids = re.findall(r'\b[A-Z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)+\b', src_clean_plain)
            for sid in special_ids:
                if any(c.isdigit() for c in sid) or sum(c.isupper() for c in sid) >= 2:
                    if sid not in tgt_clean_all and sid.lower() in tgt_clean_all.lower():
                        critical_issues.append(f"Sai viết hoa tên riêng/mã '{sid}'")
                        break

        # Kiểm tra tuân thủ glossary cho từng dòng
        for en_t, vi_t in (matched_glossary or {}).items():
            vi_clean = str(vi_t).strip()
            if not vi_clean:
                continue
            if not re.search(r'(?<!\w)' + re.escape(vi_clean.lower()) + r'(?!\w)', tgt_clean_low):
                critical_issues.append(f"Chưa dùng đúng glossary '{en_t}' -> '{vi_clean}'")

        # Kiểm tra sót tiếng Anh chưa dịch (bỏ qua từ trong glossary / unchanged / chữ viết hoa toàn bộ)
        src_wc = prep.count_words(src)
        tgt_wc = prep.count_words(tgt)
        if src_wc >= 2 and prep.has_translatable_text(src):
            src_alpha = re.sub(r'[^a-zA-Z]+', ' ', prep.strip_tags(src)).strip().lower()
            tgt_alpha = re.sub(r'[^a-zA-Z]+', ' ', tgt_clean).strip().lower()
            if src_alpha and src_alpha == tgt_alpha and src_alpha not in allowed_low:
                critical_issues.append("Bản dịch vẫn giữ nguyên tiếng Anh")
            else:
                ascii_tokens = re.findall(r"\b[a-zA-Z]{2,}\b", tgt_clean)
                non_allowed = [
                    w.lower() for w in ascii_tokens
                    if not w.isupper() and w.lower() not in allowed_low
                ]
                func_hits = [w for w in non_allowed if w in self._EN_FUNCTION_WORDS]
                if len(func_hits) >= 2:
                    critical_issues.append(f"Sót cụm tiếng Anh chưa dịch ({', '.join(func_hits[:3])})")

        # Kiểm tra độ giãn nở quá mức ở nhãn UI ngắn (cảnh báo mềm)
        if check_ui_exp and category == "UI" and src_wc >= 2 and tgt_wc > max(7, int(src_wc * 2.2)):
            soft_warnings.append(f"Nhãn UI quá dài ({tgt_wc}/{src_wc} từ), cần rút gọn súc tích hơn")

        return critical_issues, soft_warnings

    def validate_translation(
        self,
        source_text: str,
        translated_text: str,
        matched_glossary: Optional[Dict[str, str]] = None,
        missing_tags: Optional[List[str]] = None,
        category: str = "Item/Skill",
        preprocessor: Optional[UniversalTextPreprocessor] = None,
        allowed_unchanged: Optional[set] = None,
        qa_config: Optional[Dict[str, bool]] = None,
    ) -> List[str]:
        """Trả về danh sách hợp nhất (critical + soft) để giữ tương thích ngược với caller và test cũ."""
        critical, soft = self.validate_translation_tiered(
            source_text=source_text,
            translated_text=translated_text,
            matched_glossary=matched_glossary,
            missing_tags=missing_tags,
            category=category,
            preprocessor=preprocessor,
            allowed_unchanged=allowed_unchanged,
            qa_config=qa_config,
        )
        return critical + soft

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
