import re
from collections import Counter
from typing import Dict, List, Optional, Tuple

from src.preprocessor import UniversalTextPreprocessor


EN_STOP_WORDS = {
    "The", "This", "That", "There", "These", "Those", "When", "Where", "Why", "How",
    "What", "Who", "Which", "From", "Into", "With", "Without", "And", "But", "For",
    "You", "Your", "Yours", "They", "Them", "Their", "She", "Her", "His", "Him",
    "One", "Two", "Three", "Four", "Five", "Now", "Let", "Yes", "No", "Not", "All",
    "Any", "Some", "Each", "Every", "More", "Most", "Other", "Such", "Only", "Own",
    "Same", "Than", "Too", "Very", "Can", "Will", "Just", "Should", "Could", "Would",
    "Name", "Note", "Notes", "Description", "Lore", "Text", "Title", "Info", "Information",
    "Press", "Hold", "Select", "Continue", "Back", "Exit", "Quit", "Save", "Load",
    "Map", "East", "West", "North", "South", "Left", "Right", "Up", "Down",
    "Short", "Long", "Used", "Sets", "Fires", "File", "Interact", "Confirm", "Cancel",
    "Chapter", "Part", "Page", "Item", "Items", "Weapon", "Weapons", "Skill", "Skills",
}

COMMON_EN_STOP_WORDS = {
    # Từ 2 ký tự & mạo từ/giới từ/đại từ/trợ động từ phổ biến
    "a", "an", "as", "at", "be", "by", "do", "go", "he", "if", "in", "is", "it",
    "me", "my", "no", "of", "oh", "ok", "on", "or", "so", "to", "up", "us", "we",
    "am", "re", "ll", "ve", "ah", "ha",
    # Từ nối, đại từ, động từ/phó từ chung chung
    "the", "and", "for", "that", "this", "with", "from", "into", "your", "you", "are",
    "was", "were", "have", "has", "had", "not", "but", "what", "when", "where", "why",
    "how", "who", "which", "their", "them", "they", "she", "her", "his", "him", "its",
    "our", "out", "about", "there", "here", "then", "than", "too", "very", "can", "will",
    "just", "should", "could", "would", "all", "any", "some", "each", "every", "more",
    "most", "other", "such", "only", "own", "same", "been", "being", "does", "did",
    "doing", "done", "get", "got", "use", "used", "using", "make", "made", "take", "took",
    "look", "looks", "see", "saw", "seen", "find", "found", "need", "want", "like", "know",
    "think", "still", "even", "also", "back", "over", "under", "after", "before", "through",
    "between", "while", "again", "off", "down", "one", "two", "three", "much", "many",
    "few", "way", "sort", "kind", "bit", "lot", "due", "something", "anything", "nothing",
    "everything", "someone", "anyone", "don", "didn", "doesn", "isn", "aren", "wasn",
    "weren", "won", "can't", "cannot", "may", "might", "must", "shall", "these", "those",
    "because", "though", "until", "since", "both", "right", "well", "good", "bad", "yes",
    "say", "said", "tell", "told", "ask", "asked", "seem", "seems", "come", "came",
    "going", "give", "keep", "put", "let", "help", "try", "call", "feel", "turn", "move",
    "work", "wait", "really", "actually", "maybe", "probably", "already", "always", "never",
    "thing", "things", "stuff", "else", "enough", "away", "around", "near", "far",
}

VI_INVALID_TARGETS = {
    "được", "là", "có", "không", "và", "nhưng", "hoặc", "nếu", "khi", "tại", "trong",
    "trên", "dưới", "từ", "đến", "với", "cho", "của", "các", "những", "một", "hai",
    "này", "đó", "kia", "ấy", "đây", "đã", "đang", "sẽ", "vẫn", "cũng", "chỉ", "rất",
    "quá", "lắm", "chú", "dịch", "ghi", "xem", "hãy", "đừng", "xin", "cảm", "vâng",
}


class CorpusTermExtractor:
    """Bộ phân tích & lọc dữ liệu thuần CPU: lọc nhiễu, rút trích thuật ngữ, thống kê độ giãn nở và định dạng."""

    def __init__(self, preprocessor: Optional[UniversalTextPreprocessor] = None):
        self.preprocessor = preprocessor or UniversalTextPreprocessor()
        self.en_stop_words = set(EN_STOP_WORDS)
        self.common_en_stop_words = set(COMMON_EN_STOP_WORDS)
        self.vi_invalid_targets = set(VI_INVALID_TARGETS)

    def clean_text(self, text: str) -> str:
        return self.preprocessor.strip_tags(text)

    @staticmethod
    def normalize_ws(text: str) -> str:
        return re.sub(r'\s+', ' ', str(text)).strip()

    @staticmethod
    def truncate_example(text: str, max_chars: int = 220) -> str:
        """Rút gọn ví dụ dài ở ranh giới từ để tiết kiệm token khi nạp rules.md vào mọi batch."""
        norm = re.sub(r'\s+', ' ', str(text)).strip()
        if len(norm) <= max_chars:
            return norm
        cut = norm[:max_chars].rsplit(' ', 1)[0].strip()
        if not cut:
            cut = norm[:max_chars].strip()
        return cut.rstrip('.,;:') + "..."

    @staticmethod
    def classify_text_category(raw_en: str, clean_en: str) -> str:
        """Phân loại thể loại văn bản trên CPU dựa trên đặc trưng hình thức và độ dài."""
        words = clean_en.split()
        wc = len(words)
        if wc <= 4:
            return "UI_and_Labels"
        if '"' in raw_en or "“" in raw_en or clean_en.endswith("?") or clean_en.endswith("!"):
            return "Dialogue"
        if wc >= 22 or "\\n" in raw_en:
            return "Lore_and_Narrative"
        return "Item_and_Skill_Descriptions"

    def is_within_few_shot_limits(
        self,
        en: str,
        vi: str,
        max_words: int = 400,
        max_chars: int = 2000,
    ) -> bool:
        """Kiểm tra cặp câu ví dụ không vượt quá ngưỡng từ hoặc ký tự."""
        en_s = "" if en is None else str(en)
        vi_s = "" if vi is None else str(vi)
        if len(en_s) > max_chars or len(vi_s) > max_chars:
            return False
        en_wc = len(self.clean_text(en_s).split())
        vi_wc = len(self.clean_text(vi_s).split())
        return en_wc <= max_words and vi_wc <= max_words

    def is_unchanged_term(self, en_term: str, vi_term: str) -> bool:
        """Kiểm tra cặp thuật ngữ có giữ nguyên nghĩa/hình thức (không thay đổi khi dịch) hay không."""
        en_norm = self.normalize_ws(en_term).lower()
        vi_norm = self.normalize_ws(vi_term).lower()
        if not en_norm or not vi_norm:
            return True
        if en_norm == vi_norm:
            return True
        en_alnum = re.sub(r'\W+', '', en_norm)
        vi_alnum = re.sub(r'\W+', '', vi_norm)
        return bool(en_alnum) and en_alnum == vi_alnum

    @staticmethod
    def is_code_like_term(term: str) -> bool:
        """Nhận diện mã hiệu viết hoa toàn bộ, ký hiệu viết tắt có dấu chấm hoặc chứa chữ số."""
        clean = term.strip()
        if len(clean) <= 2:
            return True
        if clean.isupper():
            return True
        if "." in clean or any(ch.isdigit() for ch in clean):
            return True
        return False

    def prepare_few_shot_pairs(
        self,
        memory_bank: List[Tuple[str, str, set]],
        max_words: int = 400,
        max_chars: int = 2000,
    ) -> Tuple[List[Dict[str, str]], Dict[str, int]]:
        """
        Lọc kho câu mẫu (golden_few_shot_pairs) cho Translation Memory & Benchmark:
        - Bỏ dòng chỉ có tag/số/ký tự đặc biệt (không có chữ cái).
        - Bỏ các cặp (en, vi) trùng lặp hoàn toàn để giảm phình file JSON, nhưng vẫn giữ bản khác tag/EN==VI.
        - Bỏ các cặp quá dài vượt ngưỡng max_words / max_chars.
        """
        pairs: List[Dict[str, str]] = []
        seen_raw_pairs = set()
        skipped_non_translatable = 0
        skipped_duplicates = 0
        skipped_long = 0

        for en, vi, _ in memory_bank:
            en_s = str(en).strip()
            vi_s = str(vi).strip()
            if not en_s or not vi_s or not self.preprocessor.has_translatable_text(en_s):
                skipped_non_translatable += 1
                continue
            pair_key = (en_s, vi_s)
            if pair_key in seen_raw_pairs:
                skipped_duplicates += 1
                continue
            seen_raw_pairs.add(pair_key)
            if not self.is_within_few_shot_limits(en_s, vi_s, max_words=max_words, max_chars=max_chars):
                skipped_long += 1
                continue
            pairs.append({"en": en_s, "vi": vi_s})

        return pairs, {
            "skipped_few_shot_non_translatable": skipped_non_translatable,
            "skipped_few_shot_duplicate_lines": skipped_duplicates,
            "skipped_long_few_shot_pairs": skipped_long,
        }

    def prepare_learning_bank(
        self,
        memory_bank: List[Tuple[str, str, set]],
    ) -> Tuple[List[Tuple[str, str, set]], Dict[str, int]]:
        """
        Lọc tập học cho Train:
        - Loại bỏ các dòng chỉ có tag/số hoặc giữ nguyên tiếng Anh (EN == VI).
        - Loại bỏ các dòng trùng lặp để tránh câu UI lặp lại nhiều lần làm lệch tần suất và mẫu học.
        """
        learning_bank: List[Tuple[str, str, set]] = []
        seen_pairs = set()
        skipped_unchanged = 0
        skipped_duplicates = 0
        skipped_non_translatable = 0

        for en, vi, tokens in memory_bank:
            clean_en = self.clean_text(en)
            clean_vi = self.clean_text(vi)
            if not clean_en or not clean_vi or not self.preprocessor.has_translatable_text(en):
                skipped_non_translatable += 1
                continue
            if self.is_unchanged_term(clean_en, clean_vi):
                skipped_unchanged += 1
                continue
            pair_key = (clean_en.lower(), clean_vi.lower())
            if pair_key in seen_pairs:
                skipped_duplicates += 1
                continue
            seen_pairs.add(pair_key)
            learning_bank.append((en, vi, tokens))

        stats = {
            "learning_pairs_used": len(learning_bank),
            "skipped_unchanged_lines": skipped_unchanged,
            "skipped_duplicate_lines": skipped_duplicates,
            "skipped_non_translatable": skipped_non_translatable,
        }
        return learning_bank, stats

    def unique_cleaned_en_lines(self, memory_bank: List[Tuple[str, str, set]]) -> List[str]:
        """Trả về danh sách các câu tiếng Anh duy nhất (đã bỏ tag) để đếm số dòng xuất hiện chính xác."""
        seen = set()
        lines: List[str] = []
        for en, _, _ in memory_bank:
            clean_en = self.clean_text(en)
            key = clean_en.lower()
            if clean_en and key not in seen:
                seen.add(key)
                lines.append(clean_en)
        return lines

    def count_term_lines(self, term: str, cleaned_en_lines: List[str]) -> int:
        """Đếm chính xác số dòng nguồn khác nhau có chứa thuật ngữ."""
        clean_term = self.normalize_ws(term)
        if not clean_term:
            return 0
        pattern = re.compile(r'(?<!\w)' + re.escape(clean_term) + r'(?!\w)', re.IGNORECASE)
        return sum(1 for line in cleaned_en_lines if pattern.search(line))

    def term_appears_in_lines(self, term: str, cleaned_en_lines: List[str]) -> bool:
        """Kiểm tra thuật ngữ (hoặc dạng số nhiều/sở hữu cách cơ bản) có xuất hiện trong danh sách dòng còn trống."""
        clean_term = self.normalize_ws(term)
        if not clean_term or not cleaned_en_lines:
            return False
        variants = [clean_term]
        if len(clean_term) >= 3 and clean_term.isascii() and clean_term[-1].isalpha():
            low = clean_term.lower()
            variants.extend([f"{clean_term}'s", f"{clean_term}’s"])
            if low.endswith(("s", "x", "z", "ch", "sh")):
                variants.append(f"{clean_term}es")
            elif len(clean_term) >= 4 and low.endswith("y") and clean_term[-2].lower() not in "aeiou":
                variants.extend([f"{clean_term[:-1]}ies", f"{clean_term}s"])
            else:
                variants.append(f"{clean_term}s")
        alt = "|".join(re.escape(v) for v in variants)
        pattern = re.compile(rf'(?<!\w)(?:{alt})(?!\w)', re.IGNORECASE)
        return any(pattern.search(line) for line in cleaned_en_lines)

    def filter_glossary_suggestions(
        self,
        raw_suggestions: Dict[str, str],
        memory_bank: List[Tuple[str, str, set]],
        existing_lower_set: set,
        min_line_freq: int = 3,
        allow_selective_unchanged: bool = False,
    ) -> Dict[str, str]:
        """Lọc glossary: giữ thuật ngữ >= min_line_freq dòng và chặn mã code/stop-word."""
        if not isinstance(raw_suggestions, dict) or not raw_suggestions:
            return {}

        cleaned_en_lines = self.unique_cleaned_en_lines(memory_bank)
        filtered: Dict[str, str] = {}
        seen_lower = set(existing_lower_set)

        for k, v in raw_suggestions.items():
            k_clean = self.normalize_ws(k)
            v_clean = self.normalize_ws(v)
            if not k_clean or not v_clean:
                continue
            k_low = k_clean.lower()
            if (
                k_low in seen_lower
                or k_clean in self.en_stop_words
                or k_low in self.common_en_stop_words
                or v_clean.lower() in self.vi_invalid_targets
            ):
                continue

            if self.is_unchanged_term(k_clean, v_clean):
                if not allow_selective_unchanged or self.is_code_like_term(k_clean):
                    continue

            if self.count_term_lines(k_clean, cleaned_en_lines) < min_line_freq:
                continue

            filtered[k_clean] = v_clean
            seen_lower.add(k_low)

        return filtered

    def extract_mid_sentence_entities(self, text: str, pattern: re.Pattern) -> List[str]:
        clauses = re.split(r'(?:[.!?:;\n\r]+|^\s*["\'\-\•\*\(\[]+\s*)', text)
        entities = []
        for clause in clauses:
            words = clause.strip().split()
            if len(words) <= 1:
                continue
            mid_text = " ".join(words[1:])
            for m in pattern.findall(mid_text):
                clean_m = m.strip()
                if (
                    len(clean_m) >= 3
                    and clean_m not in self.en_stop_words
                    and "'" not in clean_m
                    and not clean_m.isdigit()
                ):
                    entities.append(clean_m)
        return entities

    def extract_high_precision_candidates(
        self,
        memory_bank: List[Tuple[str, str, set]],
        existing_lower_set: set,
        min_freq: int = 3,
        include_unchanged: bool = False,
    ) -> Tuple[Dict[str, str], List[str]]:
        en_proper_re = re.compile(
            r'\b([A-Z][a-zA-Z0-9-]+(?:\s+(?:of|the|and|in|on|to|from)\s+[A-Z][a-zA-Z0-9-]+|\s+[A-Z][a-zA-Z0-9-]+)*)\b'
        )
        vi_upper = "A-ZÀÁÂÃÈÉÊÌÍÒÓÔÕÙÚĂĐĨŨƠƯẠẢẤẦẨẪẬẮẰẲẴẶẸẺẼẾỀỂỄỆỈỊỌỎỐỒỔỖỘỚỜỞỠỢỤỦỨỪỬỮỰỲỴÝỶỸ"
        vi_all = vi_upper + vi_upper.lower() + "0-9-"
        vi_proper_re = re.compile(
            rf'\b([{vi_upper}][{vi_all}]+(?:\s+(?:của|và|trong|trên|từ)\s+[{vi_upper}][{vi_all}]+|\s+[{vi_upper}][{vi_all}]+)*)\b'
        )

        term_freq = Counter()
        kept_as_is_count = Counter()
        vi_candidates: Dict[str, Counter] = {}
        seen_en_lines = set()

        for en, vi, _ in memory_bank:
            clean_en = self.clean_text(en)
            clean_vi = self.clean_text(vi)
            if not clean_en or not clean_vi:
                continue
            en_key = clean_en.lower()
            if en_key in seen_en_lines:
                continue
            seen_en_lines.add(en_key)

            en_terms = self.extract_mid_sentence_entities(clean_en, en_proper_re)
            vi_terms = self.extract_mid_sentence_entities(clean_vi, vi_proper_re)

            for et in set(en_terms):
                if et.lower() in existing_lower_set:
                    continue

                term_freq[et] += 1
                if et not in vi_candidates:
                    vi_candidates[et] = Counter()

                if re.search(r'(?<!\w)' + re.escape(et) + r'(?!\w)', clean_vi):
                    kept_as_is_count[et] += 1
                    if include_unchanged:
                        vi_candidates[et][et] += 1
                else:
                    if len(clean_en.split()) <= 28:
                        en_wc = len(et.split())
                        for vt in set(vi_terms):
                            vt_low = vt.lower()
                            if vt_low in self.vi_invalid_targets or len(vt) < 3:
                                continue
                            if abs(en_wc - len(vt.split())) <= 2:
                                vi_candidates[et][vt] += 1

        suggested = {}
        unchanged_entities: List[str] = []
        for et, freq in term_freq.most_common():
            if freq < min_freq:
                continue
            if kept_as_is_count[et] >= max(2, int(freq * 0.6)):
                unchanged_entities.append(et)
                if include_unchanged:
                    suggested[et] = et
                continue
            if et in vi_candidates and vi_candidates[et]:
                best_vi, count = vi_candidates[et].most_common(1)[0]
                if best_vi.lower() in self.vi_invalid_targets:
                    continue
                if not include_unchanged and self.is_unchanged_term(et, best_vi):
                    continue
                non_kept_freq = max(1, freq - kept_as_is_count[et])
                if count >= max(min_freq, int(non_kept_freq * 0.6)):
                    suggested[et] = best_vi

        return suggested, unchanged_entities[:40]

    def extract_common_noun_candidates(
        self,
        memory_bank: List[Tuple[str, str, set]],
        existing_lower_set: set,
        stat_keys_lower: set,
        min_freq: int = 3,
        max_candidates: int = 35,
    ) -> List[Dict[str, int]]:
        """Tìm các cụm từ 1–3 từ lặp lại >= min_freq dòng và khử n-gram chồng lấn."""
        unique_lines = self.unique_cleaned_en_lines(memory_bank)
        phrase_lines: Dict[str, set] = {}

        for line_idx, line in enumerate(unique_lines):
            tokens = re.findall(r"[a-z][a-z0-9'-]*", line.lower())
            if not tokens:
                continue
            line_phrases = set()
            n_tok = len(tokens)
            for i in range(n_tok):
                w1 = tokens[i]
                if len(w1) >= 3 and w1 not in self.common_en_stop_words and "'" not in w1:
                    line_phrases.add(w1)
                for span in (2, 3):
                    if i + span > n_tok:
                        continue
                    chunk = tokens[i:i + span]
                    if chunk[0] in self.common_en_stop_words or chunk[-1] in self.common_en_stop_words:
                        continue
                    if all(w in self.common_en_stop_words for w in chunk):
                        continue
                    if any("'" in w or len(w) < 2 for w in chunk):
                        continue
                    line_phrases.add(" ".join(chunk))

            for ph in line_phrases:
                if ph in existing_lower_set or ph in stat_keys_lower:
                    continue
                phrase_lines.setdefault(ph, set()).add(line_idx)

        qualifying = {ph: lines for ph, lines in phrase_lines.items() if len(lines) >= min_freq}
        ordered = sorted(
            qualifying.keys(),
            key=lambda p: (len(p.split()), len(qualifying[p])),
            reverse=True,
        )

        kept_phrases: List[str] = []
        for ph in ordered:
            ph_lines = qualifying[ph]
            ph_words = ph.split()
            is_redundant = False

            for kept in kept_phrases:
                kept_lines = qualifying[kept]
                overlap = len(ph_lines & kept_lines)
                if overlap < 0.85 * len(ph_lines):
                    continue
                if len(ph_words) < len(kept.split()) and re.search(r'(?<!\w)' + re.escape(ph) + r'(?!\w)', kept):
                    is_redundant = True
                    break
                kept_words = kept.split()
                if len(ph_words) >= 2 and len(kept_words) >= 2:
                    if ph_words[1:] == kept_words[:-1] or ph_words[:-1] == kept_words[1:]:
                        is_redundant = True
                        break

            if not is_redundant:
                kept_phrases.append(ph)

        kept_phrases.sort(key=lambda p: (len(p.split()) > 1, len(qualifying[p])), reverse=True)
        return [{"term": ph, "lines": len(qualifying[ph])} for ph in kept_phrases[:max_candidates]]

    def analyze_granular_statistics(self, memory_bank: List[Tuple[str, str, set]]) -> Dict:
        """Thống kê độ giãn nở từ, tỷ lệ tách câu theo từng thể loại, và tần suất đại từ xưng hô."""
        pronoun_candidates = [
            "tôi", "ta", "con", "em", "anh", "chị", "ngài", "ngươi", "bạn", "cậu", "mình",
            "chúng ta", "chúng tôi", "họ", "hắn", "nàng", "cô ấy", "anh ấy",
        ]
        dialogue_pronoun_counts = Counter()
        narrative_pronoun_counts = Counter()
        category_stats = {
            "UI_and_Labels": {"count": 0, "en_words": [], "vi_words": [], "split_ratios": []},
            "Item_and_Skill_Descriptions": {"count": 0, "en_words": [], "vi_words": [], "split_ratios": []},
            "Dialogue": {"count": 0, "en_words": [], "vi_words": [], "split_ratios": []},
            "Lore_and_Narrative": {"count": 0, "en_words": [], "vi_words": [], "split_ratios": []},
        }

        for en, vi, _ in memory_bank:
            clean_en = self.clean_text(en)
            clean_vi = self.clean_text(vi)
            if not clean_en or not clean_vi:
                continue

            cat = self.classify_text_category(en, clean_en)
            en_wc = max(1, len(clean_en.split()))
            vi_wc = max(1, len(clean_vi.split()))

            en_sents = max(1, len([s for s in re.split(r'[.!?]+', clean_en) if s.strip()]))
            vi_sents = max(1, len([s for s in re.split(r'[.!?]+', clean_vi) if s.strip()]))

            category_stats[cat]["count"] += 1
            category_stats[cat]["en_words"].append(en_wc)
            category_stats[cat]["vi_words"].append(vi_wc)
            category_stats[cat]["split_ratios"].append(vi_sents / en_sents)

            if cat in ("Dialogue", "Lore_and_Narrative"):
                vi_low = f" {clean_vi.lower()} "
                target_counter = dialogue_pronoun_counts if cat == "Dialogue" else narrative_pronoun_counts
                for p in pronoun_candidates:
                    matches = len(re.findall(r'\b' + re.escape(p) + r'\b', vi_low))
                    if matches:
                        target_counter[p] += matches

        by_category_summary = {}
        for cat, data in category_stats.items():
            c = data["count"]
            if c == 0:
                continue
            avg_en = round(sum(data["en_words"]) / c, 1)
            avg_vi = round(sum(data["vi_words"]) / c, 1)
            expansion = round(avg_vi / max(0.1, avg_en), 2)
            split_ratio = round(sum(data["split_ratios"]) / c, 2)
            by_category_summary[cat] = {
                "total_lines": c,
                "avg_en_words": avg_en,
                "avg_vi_words": avg_vi,
                "length_expansion_ratio": expansion,
                "sentence_split_ratio": split_ratio,
            }

        combined_pronouns = (
            dialogue_pronoun_counts
            if sum(dialogue_pronoun_counts.values()) >= 15
            else (dialogue_pronoun_counts + narrative_pronoun_counts)
        )
        top_pronouns = {k: v for k, v in combined_pronouns.most_common(12)}
        return {
            "by_category": by_category_summary,
            "top_pronouns_frequency": top_pronouns,
        }

    def extract_capitalization_profile(self, memory_bank: List[Tuple[str, str, set]]) -> Dict:
        """Tự động học thói quen định dạng & viết hoa đặc thù của chính dự án đang train."""
        vi_connectors = {
            "của", "và", "về", "cho", "trong", "với", "từ", "ở", "tại", "đến", "là", "một",
            "các", "những", "như", "hay", "hoặc", "để", "khi", "nếu", "theo", "qua", "bằng",
            "trên", "dưới", "sau", "trước", "vì", "do", "nên", "mà", "ml", "mg", "cm", "mm", "km", "kg", "nm",
        }
        escaped_count = 0
        raw_nl_count = 0
        multiline_total = 0
        multiline_exact = 0
        strict_en_titles = 0
        vi_title_case_ok = 0

        mid_cap_lines: Dict[str, set] = {}
        mid_cap_examples: Dict[str, str] = {}
        sentence_starts_to_skip = {
            "the", "a", "an", "this", "that", "these", "those", "it", "he", "she", "they", "we", "you", "i",
            "if", "when", "while", "after", "before", "in", "on", "at", "for", "from", "to", "by", "with",
            "no", "yes", "all", "always", "never", "please", "warning", "note", "error", "status",
        }

        for line_idx, (en, vi, _) in enumerate(memory_bank):
            en_s = "" if en is None else str(en)
            vi_s = "" if vi is None else str(vi)
            if "\\n" in en_s:
                escaped_count += 1
            if "\n" in en_s:
                raw_nl_count += 1
            src_nl = en_s.count("\\n") + en_s.count("\n")
            tgt_nl = vi_s.count("\\n") + vi_s.count("\n")
            if src_nl > 0:
                multiline_total += 1
                if src_nl == tgt_nl:
                    multiline_exact += 1

            en_titles = re.findall(r'<title>(.*?)</title>', en_s, flags=re.IGNORECASE | re.DOTALL)
            vi_titles = re.findall(r'<title>(.*?)</title>', vi_s, flags=re.IGNORECASE | re.DOTALL)
            if en_titles and len(en_titles) == len(vi_titles):
                for st_raw, tt_raw in zip(en_titles, vi_titles):
                    st_words = re.findall(r"[A-Za-zÀ-ỹ0-9'-]+", self.clean_text(st_raw))
                    long_en = [w for w in st_words if sum(c.isalpha() for c in w) >= 4]
                    if len(long_en) >= 2 and all(w[0].isupper() for w in long_en):
                        strict_en_titles += 1
                        tt_words = re.findall(r"[A-Za-zÀ-ỹ]+", self.clean_text(tt_raw))
                        non_conn = [w for w in tt_words if w.lower() not in vi_connectors]
                        streak, max_streak = 0, 0
                        for w in non_conn:
                            if w[0].islower():
                                streak += 1
                                max_streak = max(max_streak, streak)
                            else:
                                streak = 0
                        if not (max_streak >= 3 or (len(non_conn) >= 3 and max_streak >= 2 and non_conn[1][0].islower())):
                            vi_title_case_ok += 1

            body_raw = re.sub(r'<title>.*?</title>', ' ', en_s, flags=re.IGNORECASE | re.DOTALL)
            for line_part in re.split(r'(?:\\n|\n)+', body_raw):
                clean_part = self.clean_text(line_part)
                for sent in re.split(r'(?<=[.!?])\s+', clean_part):
                    words = sent.strip().split()
                    if len(words) < 3:
                        continue
                    for m in re.finditer(r'(?<=[a-z,;:\"\'\(\s])\b([A-Z][a-z]{2,}(?:\s+(?:of\s+|the\s+)?[A-Z][a-z]{2,}){0,2})\b', sent[len(words[0]):]):
                        term = m.group(1).strip()
                        low = term.lower()
                        if low in sentence_starts_to_skip or low in self.common_en_stop_words or self.is_code_like_term(term):
                            continue
                        mid_cap_lines.setdefault(term, set()).add(line_idx)
                        if term not in mid_cap_examples:
                            mid_cap_examples[term] = self.truncate_example(self.clean_text(vi_s), max_chars=90)

        newline_style = "escaped" if escaped_count >= raw_nl_count and escaped_count > 0 else ("raw" if raw_nl_count > 0 else "none")
        exact_nl_ratio = round(multiline_exact / multiline_total, 3) if multiline_total else 1.0
        title_case_ratio = round(vi_title_case_ok / strict_en_titles, 3) if strict_en_titles else 1.0

        frequent_mid_caps = [
            {"term": t, "lines": len(lines), "sample_vi": mid_cap_examples.get(t, "")}
            for t, lines in sorted(mid_cap_lines.items(), key=lambda x: (len(x[1]), len(x[0].split())), reverse=True)
            if len(lines) >= 2
        ][:12]

        return {
            "newline_style": newline_style,
            "multiline_pairs": multiline_total,
            "exact_newline_ratio": exact_nl_ratio,
            "strict_newline_count": True if multiline_total < 3 else (exact_nl_ratio >= 0.85),
            "strict_en_titles": strict_en_titles,
            "vi_title_case_ok": vi_title_case_ok,
            "title_case_ratio": title_case_ratio,
            "strict_title_case": True if strict_en_titles < 3 else (title_case_ratio >= 0.60),
            "mid_sentence_capitalized_terms": frequent_mid_caps,
        }

    def validate_pronoun_claim(
        self,
        claim_text: str,
        memory_bank: List[Tuple[str, str, set]],
    ) -> str:
        """Kiểm chứng từng câu trong pronoun_matrix trên toàn bộ tập học."""
        if not claim_text:
            return ""
        all_vi = " ".join(self.clean_text(vi).lower() for _, vi, _ in memory_bank)
        negation_re = re.compile(r'(tránh|cấm|không dùng|không được dùng|thay vì|tuyệt đối không)')

        sentences = re.split(r'(?<=[.!?])\s+', claim_text.strip())
        kept_sentences: List[str] = []

        for sent in sentences:
            sent_clean = sent.strip()
            if not sent_clean:
                continue
            valid = True
            for m in re.finditer(r"['\"]([a-zà-ỹ\s/-]+)['\"]", sent_clean.lower()):
                prefix = sent_clean[:m.start()].lower()
                local_prefix = prefix.split(",")[-1].split(";")[-1]
                if negation_re.search(local_prefix):
                    continue
                qp = m.group(1)
                tokens = [t.strip() for t in re.split(r'[-–/]', qp) if len(t.strip()) >= 2]
                if tokens and not all(re.search(r'\b' + re.escape(t) + r'\b', all_vi) for t in tokens):
                    valid = False
                    break
            if valid:
                kept_sentences.append(sent_clean)

        return " ".join(kept_sentences).strip()
