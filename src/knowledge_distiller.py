import glob
import json
import os
import random
import re
import time
from collections import Counter
from typing import Dict, List, Optional, Tuple
import httpx
from google import genai
from google.genai import types
from google.genai.errors import APIError
from src.config import BASE_DIR, FALLBACK_MODEL, GEMINI_API_KEY, PRIMARY_MODEL
from src.preprocessor import UniversalTextPreprocessor


class KnowledgeDistiller:
    def __init__(
        self,
        api_key: str = GEMINI_API_KEY,
        model: str = PRIMARY_MODEL,
        fallback_model: str = FALLBACK_MODEL,
        use_ai_style: bool = True,
        preprocessor: Optional[UniversalTextPreprocessor] = None,
        global_rules_text: Optional[str] = None,
    ):
        self.client = (
            genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=120000))
            if api_key else None
        )
        self.model = model
        self.fallback_model = fallback_model
        self.use_ai_style = use_ai_style
        self.preprocessor = preprocessor or UniversalTextPreprocessor()
        self.tag_regex = self.preprocessor.tag_pattern
        self.global_rules_text = (
            self._load_global_rules() if global_rules_text is None else str(global_rules_text).strip()
        )
        self.last_ai_error: Optional[str] = None

        self.en_stop_words = {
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
            "Chapter", "Part", "Page", "Item", "Items", "Weapon", "Weapons", "Skill", "Skills"
        }

        self.common_en_stop_words = {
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

        self.vi_invalid_targets = {
            "được", "là", "có", "không", "và", "nhưng", "hoặc", "nếu", "khi", "tại", "trong",
            "trên", "dưới", "từ", "đến", "với", "cho", "của", "các", "những", "một", "hai",
            "này", "đó", "kia", "ấy", "đây", "đã", "đang", "sẽ", "vẫn", "cũng", "chỉ", "rất",
            "quá", "lắm", "chú", "dịch", "ghi", "xem", "hãy", "đừng", "xin", "cảm", "vâng"
        }

    @staticmethod
    def _load_global_rules() -> str:
        """Đọc các quy tắc dùng chung trong config/global/ để tránh sinh trùng lặp vào rules.md dự án."""
        global_dir = os.path.join(BASE_DIR, "config", "global")
        if not os.path.isdir(global_dir):
            return ""
        parts = []
        for path in sorted(glob.glob(os.path.join(global_dir, "*.md")) + glob.glob(os.path.join(global_dir, "*.txt"))):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    txt = f.read().strip()
                    if txt:
                        parts.append(txt)
            except OSError:
                continue
        return "\n".join(parts)

    def _clean_text(self, text: str) -> str:
        return self.preprocessor.strip_tags(text)

    def _normalize_ws(self, text: str) -> str:
        return re.sub(r'\s+', ' ', str(text)).strip()

    @staticmethod
    def _truncate_example(text: str, max_chars: int = 220) -> str:
        """Rút gọn ví dụ dài ở ranh giới từ để tiết kiệm token khi nạp rules.md vào mọi batch."""
        norm = re.sub(r'\s+', ' ', str(text)).strip()
        if len(norm) <= max_chars:
            return norm
        cut = norm[:max_chars].rsplit(' ', 1)[0].strip()
        if not cut:
            cut = norm[:max_chars].strip()
        return cut.rstrip('.,;:') + "..."

    def _safe_parse_json(self, raw_text: Optional[str]) -> Dict:
        if not raw_text:
            raise json.JSONDecodeError("Phản hồi rỗng từ Gemini API", "", 0)
        cleaned = re.sub(r'^```(?:json)?\s*|\s*```$', '', raw_text.strip())
        start_idx = cleaned.find('{')
        if start_idx == -1:
            raise json.JSONDecodeError("Không tìm thấy JSON object hợp lệ", cleaned, 0)
        parsed, _ = json.JSONDecoder().raw_decode(cleaned, start_idx)
        return parsed if isinstance(parsed, dict) else {}

    @staticmethod
    def _is_daily_quota_error(exc: BaseException) -> bool:
        msg = str(exc)
        return getattr(exc, "code", None) == 429 and (
            "PerDay" in msg or "FreeTier" in msg or "per day" in msg.lower()
        )

    @staticmethod
    def _format_api_error(exc: BaseException, model_name: str = "") -> str:
        """Tóm tắt lỗi Gemini API ngắn gọn, dễ đọc thay vì in nguyên JSON thô dài."""
        code = getattr(exc, "code", None)
        raw_msg = str(exc)
        tag = f"[{model_name}] " if model_name else ""

        if code == 429:
            retry_match = re.search(r"Please retry in ([^\s.'\"]+)", raw_msg)
            retry_hint = f", thử lại sau {retry_match.group(1)}" if retry_match else ""
            if "PerDay" in raw_msg or "FreeTier" in raw_msg or "per day" in raw_msg.lower():
                limit_m = re.search(r"limit:\s*(\d+)", raw_msg)
                lim = f" (giới hạn {limit_m.group(1)} req/ngày)" if limit_m else ""
                return f"Hết hạn mức ngày của model {tag}(HTTP 429{lim}{retry_hint})"
            return f"Vượt giới hạn tốc độ gọi API {tag}(HTTP 429{retry_hint})"
        if code == 503:
            return f"Model {tag}đang quá tải tạm thời (HTTP 503 UNAVAILABLE)"
        if code == 504:
            return f"Model {tag}phản hồi quá thời gian chờ (HTTP 504)"
        if code in (401, 403):
            return f"Lỗi xác thực/quyền truy cập API key (HTTP {code})"
        if code:
            return f"Lỗi Gemini API {tag}(HTTP {code})"
        return f"{type(exc).__name__}: {raw_msg[:180]}"

    def _call_with_retry(self, request_builder, max_retries: int = 5):
        delay = 5.0
        current_model = self.model
        exhausted_models = set()
        last_model = current_model
        for attempt in range(max_retries):
            last_model = current_model
            try:
                return request_builder(current_model)
            except (
                APIError,
                httpx.TransportError,   # gồm timeout, lỗi kết nối, lỗi giao thức
                json.JSONDecodeError,
            ) as e:
                code = getattr(e, "code", None)
                # Lỗi do key/tham số sai thì thử lại cũng vô ích
                if code in (400, 401, 403, 404):
                    raise
                if self._is_daily_quota_error(e):
                    exhausted_models.add(current_model)
                if attempt >= max_retries - 1:
                    self._last_failed_model = last_model
                    raise

                # Chọn model cho lần thử tiếp: tránh quay lại model đã hết quota ngày
                other_model = self.fallback_model if current_model == self.model else self.model
                if other_model and other_model not in exhausted_models:
                    current_model = other_model
                elif current_model in exhausted_models and other_model:
                    current_model = other_model

                if current_model in exhausted_models and all(
                    m in exhausted_models for m in (self.model, self.fallback_model) if m
                ):
                    self._last_failed_model = last_model
                    raise

                wait = delay * (0.5 + random.random())
                headers = getattr(getattr(e, "response", None), "headers", None)
                if headers is not None:
                    try:
                        wait = max(wait, min(float(headers.get("retry-after")), 60.0))
                    except (TypeError, ValueError):
                        pass

                err_label = f"HTTP {code}" if code else type(e).__name__
                print(f"⚠️ Gemini Train API bận ({err_label}), thử lại lần {attempt + 2}/{max_retries} sau {wait:.0f}s với [{current_model}]...")
                time.sleep(wait)
                delay = min(delay * 2, 35.0)

    def _classify_text_category(self, raw_en: str, clean_en: str) -> str:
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

    def _extract_mid_sentence_entities(self, text: str, pattern: re.Pattern) -> List[str]:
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

    def _is_unchanged_term(self, en_term: str, vi_term: str) -> bool:
        """Kiểm tra cặp thuật ngữ có giữ nguyên nghĩa/hình thức (không thay đổi khi dịch) hay không."""
        en_norm = self._normalize_ws(en_term).lower()
        vi_norm = self._normalize_ws(vi_term).lower()
        if not en_norm or not vi_norm:
            return True
        if en_norm == vi_norm:
            return True
        en_alnum = re.sub(r'\W+', '', en_norm)
        vi_alnum = re.sub(r'\W+', '', vi_norm)
        return bool(en_alnum) and en_alnum == vi_alnum

    @staticmethod
    def _is_code_like_term(term: str) -> bool:
        """Nhận diện mã hiệu viết hoa toàn bộ, ký hiệu viết tắt có dấu chấm hoặc chứa chữ số (vd mã đơn vị, ký hiệu kỹ thuật)."""
        clean = term.strip()
        if len(clean) <= 2:
            return True
        if clean.isupper():
            return True
        if "." in clean or any(ch.isdigit() for ch in clean):
            return True
        return False

    def _prepare_few_shot_pairs(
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
            if not self._is_within_few_shot_limits(en_s, vi_s, max_words=max_words, max_chars=max_chars):
                skipped_long += 1
                continue
            pairs.append({"en": en_s, "vi": vi_s})

        return pairs, {
            "skipped_few_shot_non_translatable": skipped_non_translatable,
            "skipped_few_shot_duplicate_lines": skipped_duplicates,
            "skipped_long_few_shot_pairs": skipped_long,
        }

    def _prepare_learning_bank(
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
            clean_en = self._clean_text(en)
            clean_vi = self._clean_text(vi)
            if not clean_en or not clean_vi or not self.preprocessor.has_translatable_text(en):
                skipped_non_translatable += 1
                continue
            if self._is_unchanged_term(clean_en, clean_vi):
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

    def _unique_cleaned_en_lines(self, memory_bank: List[Tuple[str, str, set]]) -> List[str]:
        """Trả về danh sách các câu tiếng Anh duy nhất (đã bỏ tag) để đếm số dòng xuất hiện chính xác."""
        seen = set()
        lines: List[str] = []
        for en, _, _ in memory_bank:
            clean_en = self._clean_text(en)
            key = clean_en.lower()
            if clean_en and key not in seen:
                seen.add(key)
                lines.append(clean_en)
        return lines

    def _count_term_lines(
        self,
        term: str,
        cleaned_en_lines: List[str]
    ) -> int:
        """Đếm chính xác số dòng nguồn khác nhau có chứa thuật ngữ."""
        clean_term = self._normalize_ws(term)
        if not clean_term:
            return 0
        pattern = re.compile(r'(?<!\w)' + re.escape(clean_term) + r'(?!\w)', re.IGNORECASE)
        return sum(1 for line in cleaned_en_lines if pattern.search(line))

    def _term_appears_in_lines(
        self,
        term: str,
        cleaned_en_lines: List[str],
    ) -> bool:
        """Kiểm tra thuật ngữ (hoặc dạng số nhiều/sở hữu cách cơ bản) có xuất hiện trong danh sách dòng còn trống hay không."""
        clean_term = self._normalize_ws(term)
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

    def _filter_glossary_suggestions(
        self,
        raw_suggestions: Dict[str, str],
        memory_bank: List[Tuple[str, str, set]],
        existing_lower_set: set,
        min_line_freq: int = 3,
        allow_selective_unchanged: bool = False,
    ) -> Dict[str, str]:
        """
        Lọc glossary:
        - Chỉ giữ thuật ngữ xuất hiện >= min_line_freq dòng nguồn khác nhau.
        - Bỏ cặp EN == VI nếu là mã viết hoa/ký hiệu kỹ thuật hoặc khi không bật chế độ chọn lọc.
        """
        if not isinstance(raw_suggestions, dict) or not raw_suggestions:
            return {}

        cleaned_en_lines = self._unique_cleaned_en_lines(memory_bank)
        filtered: Dict[str, str] = {}
        seen_lower = set(existing_lower_set)

        for k, v in raw_suggestions.items():
            k_clean = self._normalize_ws(k)
            v_clean = self._normalize_ws(v)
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

            if self._is_unchanged_term(k_clean, v_clean):
                if not allow_selective_unchanged or self._is_code_like_term(k_clean):
                    continue

            if self._count_term_lines(k_clean, cleaned_en_lines) < min_line_freq:
                continue

            filtered[k_clean] = v_clean
            seen_lower.add(k_low)

        return filtered

    def _extract_high_precision_candidates(
        self,
        memory_bank: List[Tuple[str, str, set]],
        existing_lower_set: set,
        min_freq: int = 3,
        include_unchanged: bool = False,
    ) -> Tuple[Dict[str, str], List[str]]:
        en_proper_re = re.compile(
            r'\b([A-Z][a-zA-Z0-9-]+(?:\s+(?:of|the|and|in|on|to|from)\s+[A-Z][a-zA-Z0-9-]+|\s+[A-Z][a-zA-Z0-9-]+)*)\b'
        )
        # Liệt kê tường minh bảng chữ cái hoa tiếng Việt để tránh dải Unicode [À-Ỹ] khớp nhầm chữ thường (đ, ă, ể...)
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
            clean_en = self._clean_text(en)
            clean_vi = self._clean_text(vi)
            if not clean_en or not clean_vi:
                continue
            en_key = clean_en.lower()
            if en_key in seen_en_lines:
                continue
            seen_en_lines.add(en_key)

            en_terms = self._extract_mid_sentence_entities(clean_en, en_proper_re)
            vi_terms = self._extract_mid_sentence_entities(clean_vi, vi_proper_re)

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
                if not include_unchanged and self._is_unchanged_term(et, best_vi):
                    continue
                non_kept_freq = max(1, freq - kept_as_is_count[et])
                if count >= max(min_freq, int(non_kept_freq * 0.6)):
                    suggested[et] = best_vi

        return suggested, unchanged_entities[:40]

    def _extract_common_noun_candidates(
        self,
        memory_bank: List[Tuple[str, str, set]],
        existing_lower_set: set,
        stat_keys_lower: set,
        min_freq: int = 3,
        max_candidates: int = 35,
    ) -> List[Dict[str, int]]:
        """
        Tìm các từ/cụm từ tiếng Anh (1–3 từ, loại bỏ stop-word kể cả 2 ký tự) lặp lại >= min_freq dòng
        khác nhau và khử các mảnh n-gram cắt chồng lấn trên cùng tập dòng (như biểu mẫu lặp).
        """
        unique_lines = self._unique_cleaned_en_lines(memory_bank)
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
                    # Không chấp nhận 2-gram mà cả 2 từ đều là stop-word hoặc từ quá ngắn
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
        # Sắp xếp ưu tiên cụm nhiều từ trước, rồi theo số dòng giảm dần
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
                # 1) Cụm ngắn bị chứa trọn trong cụm dài hơn trên gần như cùng tập dòng
                if len(ph_words) < len(kept.split()) and re.search(r'(?<!\w)' + re.escape(ph) + r'(?!\w)', kept):
                    is_redundant = True
                    break
                # 2) Hai n-gram cùng độ dài cắt chồng lấn (trượt cửa sổ trên cùng 1 template lặp)
                kept_words = kept.split()
                if len(ph_words) >= 2 and len(kept_words) >= 2:
                    if ph_words[1:] == kept_words[:-1] or ph_words[:-1] == kept_words[1:]:
                        is_redundant = True
                        break

            if not is_redundant:
                kept_phrases.append(ph)

        kept_phrases.sort(key=lambda p: (len(p.split()) > 1, len(qualifying[p])), reverse=True)
        return [{"term": ph, "lines": len(qualifying[ph])} for ph in kept_phrases[:max_candidates]]

    @staticmethod
    def _even_pick(items: list, k: int) -> list:
        """Chọn k phần tử rải đều trên toàn danh sách (không dồn về đầu danh sách như cách chia step nguyên)."""
        n = len(items)
        if k <= 0 or n == 0:
            return []
        if n <= k:
            return list(items)
        return [items[i * n // k] for i in range(k)]

    def _is_within_few_shot_limits(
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
        en_wc = len(self._clean_text(en_s).split())
        vi_wc = len(self._clean_text(vi_s).split())
        return en_wc <= max_words and vi_wc <= max_words

    def _collect_stratified_pairs_for_llm(
        self,
        memory_bank: List[Tuple[str, str, set]],
        candidate_terms: List[str],
        max_pairs: int = 260,
        max_words: int = 400,
        max_chars: int = 2000,
    ) -> List[Dict[str, str]]:
        """Lấy mẫu phân tầng giàu độ bao phủ: thuật ngữ, câu có tag, UI, Item/Skill, Dialogue, Lore (bỏ dòng >400 từ / >2000 ký tự)."""
        selected = []
        seen_en = set()

        # 1. Lấy mẫu chứa thuật ngữ ứng viên (cả tên riêng và cụm từ thông dụng lặp lại)
        term_sample_limit = min(55, max(1, int(max_pairs * 0.22)))
        for term in candidate_terms[:60]:
            term_re = re.compile(r'(?<!\w)' + re.escape(term) + r'(?!\w)', re.IGNORECASE)
            for en, vi, _ in memory_bank:
                if en not in seen_en and term_re.search(self._clean_text(en)):
                    if not self._is_within_few_shot_limits(en, vi, max_words=max_words, max_chars=max_chars):
                        continue
                    clean_en = self._clean_text(en)
                    clean_vi = self._clean_text(vi)
                    if 2 <= len(clean_en.split()) <= 55:
                        selected.append({
                            "category": self._classify_text_category(en, clean_en),
                            "en": clean_en,
                            "vi": clean_vi
                        })
                        seen_en.add(en)
                        break
            if len(selected) >= term_sample_limit or len(selected) >= max_pairs:
                break

        # 2. Lấy thêm mẫu chứa thẻ định dạng/biến số (rải đều trên toàn bộ memory_bank)
        tagged_items = [
            (en, vi) for en, vi, _ in memory_bank
            if en not in seen_en
            and self.tag_regex.search(en)
            and len(self._clean_text(en).split()) >= 3
            and self._is_within_few_shot_limits(en, vi, max_words=max_words, max_chars=max_chars)
        ]
        tagged_limit = min(20, max(1, int(max_pairs * 0.08)))
        for en, vi in self._even_pick(tagged_items, tagged_limit):
            if len(selected) >= max_pairs:
                break
            selected.append({
                "category": "Tagged_Technical",
                "en": self._normalize_ws(en),
                "vi": self._normalize_ws(vi)
            })
            seen_en.add(en)

        # 3. Phân bổ đều ngân sách còn lại cho 4 thể loại chính (ưu tiên Lore, Dialogue, Item/Skill)
        buckets: Dict[str, List[Tuple[str, str]]] = {
            "UI_and_Labels": [],
            "Item_and_Skill_Descriptions": [],
            "Dialogue": [],
            "Lore_and_Narrative": []
        }
        for en, vi, _ in memory_bank:
            if en in seen_en:
                continue
            if not self._is_within_few_shot_limits(en, vi, max_words=max_words, max_chars=max_chars):
                continue
            clean_en = self._clean_text(en)
            clean_vi = self._clean_text(vi)
            if clean_en and clean_vi:
                cat = self._classify_text_category(en, clean_en)
                buckets[cat].append((clean_en, clean_vi))

        remaining = max(0, max_pairs - len(selected))
        quotas = {
            "UI_and_Labels": max(1, int(remaining * 0.12)),
            "Item_and_Skill_Descriptions": max(1, int(remaining * 0.28)),
            "Dialogue": max(1, int(remaining * 0.30)),
            "Lore_and_Narrative": max(1, int(remaining * 0.30))
        }
        for cat, q in quotas.items():
            for en_s, vi_s in self._even_pick(buckets[cat], q):
                if len(selected) >= max_pairs:
                    break
                selected.append({"category": cat, "en": en_s, "vi": vi_s})

        return selected[:max_pairs]

    def _analyze_granular_statistics(self, memory_bank: List[Tuple[str, str, set]]) -> Dict:
        """
        Thống kê độ giãn nở từ, tỷ lệ tách câu theo từng thể loại, và tần suất đại từ xưng hô.
        Ưu tiên đếm đại từ trên nhóm Dialogue (và Lore khi Dialogue ít) để tránh nhiễu từ UI/Item.
        """
        pronoun_candidates = [
            "tôi", "ta", "con", "em", "anh", "chị", "ngài", "ngươi", "bạn", "cậu", "mình",
            "chúng ta", "chúng tôi", "họ", "hắn", "nàng", "cô ấy", "anh ấy"
        ]
        dialogue_pronoun_counts = Counter()
        narrative_pronoun_counts = Counter()
        category_stats = {
            "UI_and_Labels": {"count": 0, "en_words": [], "vi_words": [], "split_ratios": []},
            "Item_and_Skill_Descriptions": {"count": 0, "en_words": [], "vi_words": [], "split_ratios": []},
            "Dialogue": {"count": 0, "en_words": [], "vi_words": [], "split_ratios": []},
            "Lore_and_Narrative": {"count": 0, "en_words": [], "vi_words": [], "split_ratios": []}
        }

        for en, vi, _ in memory_bank:
            clean_en = self._clean_text(en)
            clean_vi = self._clean_text(vi)
            if not clean_en or not clean_vi:
                continue

            cat = self._classify_text_category(en, clean_en)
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
                "sentence_split_ratio": split_ratio
            }

        combined_pronouns = (
            dialogue_pronoun_counts
            if sum(dialogue_pronoun_counts.values()) >= 15
            else (dialogue_pronoun_counts + narrative_pronoun_counts)
        )
        top_pronouns = {k: v for k, v in combined_pronouns.most_common(12)}
        return {
            "by_category": by_category_summary,
            "top_pronouns_frequency": top_pronouns
        }

    def _extract_capitalization_profile(self, memory_bank: List[Tuple[str, str, set]]) -> Dict:
        """
        Tự động học thói quen định dạng & viết hoa đặc thù của chính dự án đang train:
        - Kiểu xuống dòng chủ đạo (escaped \\n vs raw newline) & tỷ lệ khớp chính xác số lượng \\n.
        - Tỷ lệ phản chiếu Title Case trong thẻ <title>...</title>.
        - Các cụm danh từ / thuật ngữ viết hoa giữa câu thường gặp trong dự án kèm cách dịch phổ biến nhất.
        """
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
                    st_words = re.findall(r"[A-Za-zÀ-ỹ0-9'-]+", self._clean_text(st_raw))
                    long_en = [w for w in st_words if sum(c.isalpha() for c in w) >= 4]
                    if len(long_en) >= 2 and all(w[0].isupper() for w in long_en):
                        strict_en_titles += 1
                        tt_words = re.findall(r"[A-Za-zÀ-ỹ]+", self._clean_text(tt_raw))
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

            # Trích cụm danh từ viết hoa nằm giữa câu (tách dòng trước để không ghép nhầm từ qua ranh giới \n)
            body_raw = re.sub(r'<title>.*?</title>', ' ', en_s, flags=re.IGNORECASE | re.DOTALL)
            for line_part in re.split(r'(?:\\n|\n)+', body_raw):
                clean_part = self._clean_text(line_part)
                for sent in re.split(r'(?<=[.!?])\s+', clean_part):
                    words = sent.strip().split()
                    if len(words) < 3:
                        continue
                    for m in re.finditer(r'(?<=[a-z,;:\"\'\(\s])\b([A-Z][a-z]{2,}(?:\s+(?:of\s+|the\s+)?[A-Z][a-z]{2,}){0,2})\b', sent[len(words[0]):]):
                        term = m.group(1).strip()
                        low = term.lower()
                        if low in sentence_starts_to_skip or low in self.common_en_stop_words or self._is_code_like_term(term):
                            continue
                        mid_cap_lines.setdefault(term, set()).add(line_idx)
                        if term not in mid_cap_examples:
                            mid_cap_examples[term] = self._truncate_example(self._clean_text(vi_s), max_chars=90)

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

    def _validate_pronoun_claim(
        self,
        claim_text: str,
        memory_bank: List[Tuple[str, str, set]],
    ) -> str:
        """
        Kiểm chứng từng câu trong pronoun_matrix trên toàn bộ tập học:
        - Bỏ qua các đại từ nằm trong mệnh đề phủ định/cấm (tránh, cấm, không dùng...).
        - Chỉ loại bỏ câu có đại từ thực sự không xuất hiện, không xóa trắng oan toàn bộ mục.
        """
        if not claim_text:
            return ""
        all_vi = " ".join(self._clean_text(vi).lower() for _, vi, _ in memory_bank)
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
                # Lấy phần ngữ cảnh gần nhất trước dấu nháy để nhận diện câu cấm/ví dụ sai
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

    @staticmethod
    def _format_anti_pattern(item) -> str:
        """Chuẩn hóa anti_pattern dù LLM trả về chuỗi hay dict {'pattern', 'correction'}."""
        if isinstance(item, dict):
            pat = str(item.get("pattern") or item.get("mistake") or item.get("avoid") or "").strip()
            cor = str(item.get("correction") or item.get("fix") or item.get("instead") or "").strip()
            if pat and cor:
                return f"{pat} → {cor}"
            if pat or cor:
                return pat or cor
            return " ".join(f"{k}: {v}" for k, v in item.items() if str(v).strip()).strip()
        return re.sub(r'\s+', ' ', str(item)).strip()

    def _analyze_with_llm(
        self,
        memory_bank: List[Tuple[str, str, set]],
        existing_glossary: Dict[str, str],
        stat_candidates: Dict[str, str],
        common_candidates: Optional[List[Dict[str, int]]] = None,
        unchanged_entities: Optional[List[str]] = None,
        granular_stats: Optional[Dict] = None,
        cap_profile: Optional[Dict] = None,
        max_samples: int = 260
    ) -> Tuple[Dict[str, str], Dict, Dict, List[Dict], List[str], bool]:
        """Trả về (glossary_dict, deep_profile, cat_style, evidence_rules, anti_patterns, from_llm)."""
        self.last_ai_error = None
        if not self.client:
            print("⚠️ Không tìm thấy GEMINI_API_KEY, bỏ qua bước phân tích AI.")
            return stat_candidates, {}, {}, [], [], False

        existing_lower = {k.lower() for k in existing_glossary}
        common_terms = [c["term"] for c in (common_candidates or [])]
        sample_pairs = self._collect_stratified_pairs_for_llm(
            memory_bank,
            list(stat_candidates.keys()) + common_terms,
            max_pairs=max_samples,
        )
        if not sample_pairs:
            print("⚠️ Không có sample_pairs hợp lệ để gửi cho Gemini.")
            return stat_candidates, {}, {}, [], [], False

        system_prompt = (
            "Bạn là kỹ sư trưởng về bản địa hóa game Anh–Việt. Nhiệm vụ của bạn là biên soạn tài liệu hướng dẫn "
            "dịch thuật (Translation Style Guide) cô đọng, không trùng lặp và từ điển chuẩn hóa có tính thực thi cao, "
            "dựa trên bằng chứng xác thực từ sample_pairs và số liệu thống kê trong granular_statistics.\n\n"
            "4 NGUYÊN TẮC BẮT BUỘC:\n"
            "1. ĐỘ CHÍNH XÁC (ZERO HALLUCINATION): Tuyệt đối không suy diễn quan hệ nhân vật, tôn giáo hay đại từ nếu "
            "không xuất hiện rõ trong sample_pairs/granular_statistics. Mọi quy tắc đều phải có ít nhất 1 cặp câu trích NGUYÊN VĂN từ sample_pairs.\n"
            "2. KHẢ NĂNG ÁP DỤNG (ACTIONABLE DIRECTIVES): Không viết mô tả văn chương chung chung. Mọi hướng dẫn viết dưới dạng "
            "MỆNH LỆNH DỊCH CỤ THỂ: 'Khi gặp [X] -> dịch thành [Y] / giữ nguyên [Z]'.\n"
            "3. KHÔNG LẶP LẠI Ý: Không lặp lại các quy tắc đã có trong already_covered_global_rules. Mỗi quy tắc chỉ xuất hiện ở MỘT mục phù hợp nhất "
            "(không viết lại cùng một ý ở cả lexicon_and_register, evidence_based_rules và anti_patterns). Không biến tên địa danh/vật phẩm đơn lẻ "
            "thành một rule trong evidence_based_rules (hãy đưa chúng vào verified_glossary_suggestions).\n"
            "4. ĐỘ GIÃN NỞ TỪ LINH HOẠT: Coi các chỉ số length_expansion_ratio trong granular_statistics là ngưỡng tham khảo trên thay vì mục tiêu bắt buộc; "
            "ưu tiên bản dịch cô đọng, tự nhiên và đặt chất lượng dịch lên trên độ giãn nở từ (tuyệt đối không kéo dài câu không cần thiết).\n\n"
            "Trả về DUY NHẤT một JSON object gồm 5 trường:\n"
            "1. verified_glossary_suggestions: object {EN: VI}, tối đa 45 mục quan trọng xuất hiện lặp lại trong sample_pairs "
            "(ưu tiên các từ/cụm trong recurring_common_phrases và statistical_candidates_to_verify, xuất hiện >= 3 dòng, không lặp existing_glossary_keys).\n"
            "   BAO GỒM CẢ 2 NHÓM SAU:\n"
            "   - (a) Thuật ngữ đặc thù của game (vũ khí, kỹ năng, vật phẩm, cơ chế, chỉ số, tổ chức, địa danh) đã được dịch sang tiếng Việt.\n"
            "   - (b) Từ/cụm danh từ thông dụng nhưng được lặp lại nhiều lần với một cách dịch cố định đặc thù trong chính dự án này.\n"
            "   QUY TẮC CHỌN LỌC EN == VI: TUYỆT ĐỐI KHÔNG đưa mã hiệu viết hoa toàn bộ/có chữ số/dấu chấm hay tên nhân vật/địa danh thuần túy "
            "(trong danh sách unchanged_proper_nouns_context) vào verified_glossary_suggestions dưới dạng giữ nguyên; "
            "hãy tóm tắt chúng vào lexicon_and_register. Chỉ giữ EN == VI khi đó là từ tiếng Anh có nghĩa từ điển thông dụng nhưng dự án cố tình giữ nguyên "
            "và mô hình dịch rất dễ dịch nhầm sang tiếng Việt.\n"
            "2. deep_stylistic_profile: object gồm 4 trường viết gọn, dạng chỉ thị hành động:\n"
            "   - tone_and_mood: Quy định sắc thái từ vựng dựa trên sample_pairs (VD: Hán-Việt trang nghiêm cho lore hay bình dân gần gũi cho hội thoại).\n"
            "   - pronoun_matrix: Quy định cặp đại từ nhân xưng cụ thể theo từng kiểu đối thoại quan sát được trong sample_pairs và top_pronouns_frequency.\n"
            "   - lexicon_and_register: Quy tắc chọn lớp từ (liệt kê các mã hiệu/tên riêng cần giữ nguyên của chính dự án, quy tắc viết hoa danh từ/vật phẩm giữa câu; nhấn mạnh CHỈ dùng Title Case cho `<title>` ở những câu tiêu đề gốc viết hoa Title Case, còn tiêu đề gốc viết kiểu câu thường Sentence Case thì giữ kiểu câu thường không viết hoa tràn lan).\n"
            "   - syntax_and_rhythm: Quy tắc cấu trúc câu, giữ/ngắt mệnh đề và nhịp giãn nở từ.\n"
            "3. style_by_category: object gồm 4 khóa, mỗi giá trị là 1-2 MỆNH LỆNH DỊCH CỤ THỂ cho thể loại đó (trả về chuỗi rỗng nếu thiếu mẫu):\n"
            "   - UI_and_Labels: Quy tắc viết hoa, dùng danh từ/động từ mệnh lệnh, giữ gọn theo độ giãn nở thực tế.\n"
            "   - Item_and_Skill_Descriptions: Quy tắc trình bày hiệu ứng cơ chế, chỉ số, trạng thái kích hoạt và phần mô tả đi kèm.\n"
            "   - Dialogue: Quy tắc giữ giọng điệu nhân vật, khẩu khí, cảm thán và sự nhất quán đại từ.\n"
            "   - Lore_and_Narrative: Quy tắc hành văn tự sự, cách dịch ẩn dụ, danh hiệu và giữ nhịp trang trọng.\n"
            "4. evidence_based_rules: danh sách tối đa 8 quy tắc CẤU TRÚC/MẪU CÂU thực thi quan trọng nhất (không đưa từ đơn lẻ của glossary vào đây). "
            "Mỗi phần tử là một object gồm:\n"
            "   - rule_name (string): tên quy tắc ngắn gọn\n"
            "   - scope (string): Lore | Dialogue | Item/Skill | UI | Technical | All\n"
            "   - actionable_instruction (string): chỉ thị cụ thể dạng 'Khi gặp X -> thực hiện Y'\n"
            "   - evidence (array of objects): 1 object {\"en\": \"...\", \"vi\": \"...\"} trích NGUYÊN VĂN từ sample_pairs (ưu tiên câu ngắn gọn tiêu biểu)\n"
            "   - exceptions (string): điều kiện ngoại lệ rõ ràng, hoặc chuỗi rỗng\n"
            "5. anti_patterns: danh sách tối đa 6 chuỗi (STRING đơn, KHÔNG trả về object) nêu lỗi dịch cụ thể cần cấm tuyệt đối chưa nêu ở mục trên."
        )

        payload: Dict = {
            "existing_glossary_keys": list(existing_glossary.keys()),
            "statistical_candidates_to_verify": stat_candidates,
            "recurring_common_phrases": common_candidates or [],
            "unchanged_proper_nouns_context": unchanged_entities or [],
            "granular_statistics": granular_stats or {},
            "capitalization_profile": cap_profile or {},
            "sample_pairs": sample_pairs,
        }
        if self.global_rules_text:
            payload["already_covered_global_rules"] = self.global_rules_text

        payload_json = json.dumps(payload, ensure_ascii=False)

        def _req(m: str):
            res = self.client.models.generate_content(
                model=m,
                contents=payload_json,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=0.1,
                    response_mime_type="application/json"
                )
            )
            return self._safe_parse_json(res.text)

        try:
            parsed = self._call_with_retry(_req)

            raw_ai_glossary = parsed.get("verified_glossary_suggestions", {})
            clean_glossary = {}
            if isinstance(raw_ai_glossary, dict):
                for k, v in raw_ai_glossary.items():
                    k_clean = str(k).strip()
                    v_clean = str(v).strip()
                    if (
                        k_clean
                        and v_clean
                        and k_clean.lower() not in existing_lower
                        and k_clean not in self.en_stop_words
                        and v_clean.lower() not in self.vi_invalid_targets
                    ):
                        clean_glossary[k_clean] = v_clean

            raw_deep_profile = parsed.get("deep_stylistic_profile", {})
            clean_deep_profile = {}
            if isinstance(raw_deep_profile, dict):
                for k, v in raw_deep_profile.items():
                    if isinstance(v, (str, int, float)) and str(v).strip():
                        val = str(v).strip()
                        if str(k) == "pronoun_matrix":
                            val = self._validate_pronoun_claim(val, memory_bank)
                        if val:
                            clean_deep_profile[str(k)] = val

            raw_cat_style = parsed.get("style_by_category", {})
            clean_cat_style = (
                {
                    str(k): str(v).strip()
                    for k, v in raw_cat_style.items()
                    if isinstance(v, (str, int, float)) and str(v).strip()
                }
                if isinstance(raw_cat_style, dict) else {}
            )

            sample_lookup = {
                (
                    self._normalize_ws(pair.get("en", "")),
                    self._normalize_ws(pair.get("vi", ""))
                )
                for pair in sample_pairs
            }

            evidence_rules = []
            raw_rules = parsed.get("evidence_based_rules", [])
            if isinstance(raw_rules, list):
                seen_rules = set()
                for rule in raw_rules:
                    if not isinstance(rule, dict):
                        continue
                    name = str(rule.get("rule_name", "")).strip()
                    scope = str(rule.get("scope", "All")).strip()
                    instruction = str(rule.get("actionable_instruction", "")).strip()
                    exceptions = str(rule.get("exceptions", "")).strip()
                    if not name or not instruction:
                        continue

                    dedupe_key = re.sub(r"\W+", " ", f"{name} {instruction}".lower()).strip()
                    if dedupe_key in seen_rules:
                        continue

                    raw_evidence = rule.get("evidence", [])
                    if isinstance(raw_evidence, dict):
                        raw_evidence = [raw_evidence]

                    valid_evidence = []
                    if isinstance(raw_evidence, list):
                        for pair in raw_evidence:
                            if not isinstance(pair, dict):
                                continue
                            en_ex = self._normalize_ws(pair.get("en", ""))
                            vi_ex = self._normalize_ws(pair.get("vi", ""))
                            if (en_ex, vi_ex) in sample_lookup:
                                if not any(e["en"] == en_ex for e in valid_evidence):
                                    valid_evidence.append({"en": en_ex, "vi": vi_ex})
                                if len(valid_evidence) >= 1:
                                    break

                    if not valid_evidence:
                        continue

                    evidence_rules.append({
                        "rule_name": name,
                        "scope": scope,
                        "actionable_instruction": instruction,
                        "evidence": valid_evidence,
                        "exceptions": exceptions
                    })
                    seen_rules.add(dedupe_key)
                    if len(evidence_rules) >= 8:
                        break

            raw_anti = parsed.get("anti_patterns", [])
            anti_patterns = []
            if isinstance(raw_anti, list):
                seen_anti = set()
                for item in raw_anti:
                    value = self._format_anti_pattern(item)
                    key = re.sub(r"\W+", " ", value.lower()).strip()
                    if value and key not in seen_anti:
                        anti_patterns.append(value)
                        seen_anti.add(key)
                    if len(anti_patterns) >= 6:
                        break

            print(
                f"🤖 Gemini phân tích xong: {len(clean_glossary)} thuật ngữ | "
                f"{len(evidence_rules)} quy tắc xác thực | {len(anti_patterns)} lỗi cần tránh."
            )
            return clean_glossary, clean_deep_profile, clean_cat_style, evidence_rules, anti_patterns, True
        except Exception as e:
            failed_m = getattr(self, "_last_failed_model", self.model)
            self.last_ai_error = self._format_api_error(e, failed_m)
            print(f"⚠️ Không thể phân tích qua Gemini API: {self.last_ai_error}")
            return stat_candidates, {}, {}, [], [], False

    def render_markdown_rules(self, project_name: str, knowledge_pack: Dict) -> str:
        """Tạo rules.md cô đọng: chỉ thị cốt lõi, định mức giãn nở từ, quy tắc có bằng chứng (tối đa 1 ví dụ rút gọn) và tránh lỗi."""
        lines = [f"# TRANSLATION STYLE & RULES: {project_name.upper()} (EN -> VI)", ""]

        deep_profile = knowledge_pack.get("deep_stylistic_profile", {})
        profile_labels = {
            "tone_and_mood": "Tone & Mood",
            "pronoun_matrix": "Pronoun System",
            "lexicon_and_register": "Lexicon & Register",
            "syntax_and_rhythm": "Syntax & Rhythm"
        }
        profile_lines = []
        for key, label in profile_labels.items():
            value = str(deep_profile.get(key, "")).strip()
            if value:
                profile_lines.append(f"- **{label}:** {value}")
        cap_profile = knowledge_pack.get("capitalization_profile", {})
        if isinstance(cap_profile, dict) and cap_profile:
            cap_notes = []
            if cap_profile.get("strict_en_titles"):
                if cap_profile.get("strict_title_case", True):
                    cap_notes.append(
                        f"thẻ `<title>` phản chiếu đúng kiểu chữ của từng câu gốc "
                        f"({int(cap_profile.get('title_case_ratio', 1.0)*100)}% câu tiêu đề viết hoa Title Case thì giữ Title Case, "
                        f"nhưng TUYỆT ĐỐI giữ viết thường dạng Sentence Case nếu tiêu đề gốc viết kiểu câu thường)"
                    )
                else:
                    cap_notes.append("thẻ `<title>` ưu tiên viết tự nhiên/Sentence Case theo tiêu đề gốc")
            if cap_profile.get("multiline_pairs"):
                nl_desc = "giữ đúng số lượng `\\n`" if cap_profile.get("strict_newline_count", True) else "linh hoạt ngắt dòng"
                cap_notes.append(f"ngắt dòng `{cap_profile.get('newline_style', 'escaped')}` ({nl_desc})")
            mid_terms = [str(x.get("term", "")).strip() for x in cap_profile.get("mid_sentence_capitalized_terms", [])[:8] if isinstance(x, dict) and x.get("term")]
            if mid_terms:
                cap_notes.append(f"giữ viết hoa Title Case cho cụm danh từ viết hoa giữa câu tiêu biểu của dự án ({', '.join(mid_terms)})")
            if cap_notes:
                profile_lines.append(f"- **Capitalization & Formatting:** {'; '.join(cap_notes)}.")
        if profile_lines:
            lines.extend(["## 1. CORE STYLE DIRECTIVES", "", *profile_lines, ""])

        # Định mức độ giãn nở từ & tỷ lệ tách câu theo thể loại (từ granular_statistics)
        granular = knowledge_pack.get("granular_statistics", {})
        by_cat = granular.get("by_category", {}) if isinstance(granular, dict) else {}
        cat_labels = {
            "UI_and_Labels": "UI & Labels",
            "Item_and_Skill_Descriptions": "Item & Skill Descriptions",
            "Dialogue": "Dialogue",
            "Lore_and_Narrative": "Lore & Narrative"
        }
        budget_lines = [
            "- **Nguyên tắc ưu tiên:** Chất lượng, độ chính xác và sự tự nhiên quan trọng hơn độ giãn nở từ. "
            "Không ép kéo dài câu để đạt tỷ lệ giãn nở trung bình; nếu bản dịch ngắn hơn vẫn đầy đủ nghĩa và tự nhiên thì luôn ưu tiên phương án gọn hơn."
        ]
        for key, label in cat_labels.items():
            st = by_cat.get(key)
            if not isinstance(st, dict) or not st.get("total_lines"):
                continue
            exp = st.get("length_expansion_ratio", 1.0)
            avg_en = st.get("avg_en_words", 0)
            avg_vi = st.get("avg_vi_words", 0)
            split_r = st.get("sentence_split_ratio", 1.0)
            extra = " (ưu tiên ngắn gọn, tránh tràn khung UI)" if key == "UI_and_Labels" else ""
            budget_lines.append(
                f"- **{label}:** giữ gọn tự nhiên, tránh vượt quá mức tham khảo ~{exp}x (TB {avg_en} → {avg_vi} từ; tách câu {split_r}x){extra}."
            )
        if len(budget_lines) > 1:
            lines.extend(["## 2. LENGTH & RHYTHM BUDGET", "", *budget_lines, ""])

        cat_style = knowledge_pack.get("style_by_category", {})
        category_lines = []
        for key, label in cat_labels.items():
            value = str(cat_style.get(key, "")).strip()
            if value:
                category_lines.append(f"- **{label}:** {value}")
        if category_lines:
            lines.extend(["## 3. CATEGORY DIRECTIVES", "", *category_lines, ""])

        ev_rules = knowledge_pack.get("evidence_based_rules", [])
        if ev_rules:
            lines.extend(["## 4. EVIDENCE-BASED TRANSLATION RULES", ""])
            for idx, rule in enumerate(ev_rules[:8], 1):
                if not isinstance(rule, dict):
                    continue
                name = str(rule.get("rule_name", f"Rule {idx}")).strip()
                scope = str(rule.get("scope", "All")).strip()
                instruction = str(rule.get("actionable_instruction", "")).strip()
                exceptions = str(rule.get("exceptions", "")).strip()
                evidence = rule.get("evidence", [])
                if not isinstance(evidence, list) or not any(
                    isinstance(pair, dict)
                    and str(pair.get("en", "")).strip()
                    and str(pair.get("vi", "")).strip()
                    for pair in evidence
                ):
                    continue

                lines.append(f"### {idx}. {name} ({scope})")
                if instruction:
                    lines.append(f"- **Instruction:** {instruction}")
                if exceptions and exceptions.lower() not in {"không", "không có", "none", "n/a"}:
                    lines.append(f"- **Exception:** {exceptions}")
                for pair in evidence[:1]:
                    if isinstance(pair, dict):
                        en_ex = self._truncate_example(pair.get("en", ""), max_chars=220)
                        vi_ex = self._truncate_example(pair.get("vi", ""), max_chars=220)
                        if en_ex and vi_ex:
                            lines.append(f"- **Example:** `{en_ex}` → `{vi_ex}`")
                lines.append("")

        anti = knowledge_pack.get("anti_patterns", [])
        if anti:
            lines.extend(["## 5. AVOID", ""])
            seen = set()
            count = 0
            for item in anti:
                value = self._format_anti_pattern(item)
                key = re.sub(r"\W+", " ", value.lower()).strip()
                if not value or key in seen:
                    continue
                lines.append(f"- {value}")
                seen.add(key)
                count += 1
                if count >= 6:
                    break
            lines.append("")

        return "\n".join(lines).strip() + "\n"

    def distill_learned_knowledge(
        self,
        project_name: str,
        memory_bank: List[Tuple[str, str, set]],
        existing_glossary: Dict[str, str],
        alignment_metrics: Dict[str, float] = None,
        max_samples: Optional[int] = 260,
        use_ai_style: Optional[bool] = None,
        min_term_lines: int = 3,
        untranslated_lines: Optional[List[str]] = None,
        max_few_shot_words: int = 400,
        max_few_shot_chars: int = 2000,
    ) -> Dict:
        all_valid_pairs, few_shot_stats = self._prepare_few_shot_pairs(
            memory_bank,
            max_words=max_few_shot_words,
            max_chars=max_few_shot_chars,
        )
        learning_bank, filter_stats = self._prepare_learning_bank(memory_bank)
        filter_stats.update(few_shot_stats)

        if not learning_bank:
            return {
                "project": project_name,
                "status": "Không tìm thấy cặp câu đã dịch tiếng Việt (khác gốc, không trùng lặp) để học.",
                "total_pairs_in_bank": len(all_valid_pairs),
                "learning_stats": filter_stats,
                "manual_glossary": existing_glossary,
                "suggested_glossary_for_review": {},
                "unchanged_entities_for_review": [],
                "granular_statistics": {},
                "deep_stylistic_profile": {},
                "style_by_category": {},
                "evidence_based_rules": [],
                "anti_patterns": [],
                "golden_few_shot_pairs": all_valid_pairs,
            }

        existing_lower_set = {k.strip().lower() for k in existing_glossary.keys()}

        stat_candidates, unchanged_entities = self._extract_high_precision_candidates(
            learning_bank, existing_lower_set=existing_lower_set, min_freq=min_term_lines
        )
        common_candidates = self._extract_common_noun_candidates(
            learning_bank,
            existing_lower_set=existing_lower_set,
            stat_keys_lower={k.lower() for k in stat_candidates},
            min_freq=min_term_lines,
        )
        granular_stats = self._analyze_granular_statistics(learning_bank)
        cap_profile = self._extract_capitalization_profile(learning_bank)

        should_use_ai = self.use_ai_style if use_ai_style is None else use_ai_style
        if should_use_ai:
            sample_limit = max_samples if max_samples is not None else 260
            verified_suggestions, deep_profile, cat_style, ev_rules, anti_patterns, from_llm = self._analyze_with_llm(
                learning_bank,
                existing_glossary,
                stat_candidates,
                common_candidates=common_candidates,
                unchanged_entities=unchanged_entities,
                granular_stats=granular_stats,
                cap_profile=cap_profile,
                max_samples=sample_limit,
            )
        else:
            verified_suggestions, deep_profile, cat_style, ev_rules, anti_patterns, from_llm = (
                stat_candidates, {}, {}, [], [], False
            )

        # Chỉ cho phép EN == VI có chọn lọc khi đã qua AI phân tích (và vẫn chặn mã code/tên viết hoa toàn bộ).
        final_suggested = self._filter_glossary_suggestions(
            verified_suggestions,
            learning_bank,
            existing_lower_set,
            min_line_freq=min_term_lines,
            allow_selective_unchanged=from_llm,
        )

        # Chỉ giữ gợi ý glossary còn xuất hiện ở ít nhất 1 dòng chưa dịch (dòng trống) nếu được truyền vào
        if untranslated_lines is not None:
            cleaned_untranslated = [self._clean_text(u) for u in untranslated_lines if self._clean_text(u)]
            before_cnt = len(final_suggested)
            if not cleaned_untranslated:
                final_suggested = {}
            else:
                final_suggested = {
                    k: v
                    for k, v in final_suggested.items()
                    if self._term_appears_in_lines(k, cleaned_untranslated)
                }
            filter_stats["untranslated_lines_checked"] = len(cleaned_untranslated)
            filter_stats["glossary_dropped_no_empty_lines"] = before_cnt - len(final_suggested)

        ai_error = self.last_ai_error if (should_use_ai and not from_llm and self.client is not None) else None

        return {
            "project": project_name,
            "total_pairs_in_bank": len(all_valid_pairs),
            "learning_stats": filter_stats,
            "ai_analysis_used": from_llm,
            "ai_error": ai_error,
            "alignment_metrics": alignment_metrics or {},
            "manual_glossary": existing_glossary,
            "suggested_glossary_for_review": final_suggested,
            "common_phrase_candidates": common_candidates,
            "unchanged_entities_for_review": unchanged_entities,
            "capitalization_profile": cap_profile,
            "granular_statistics": granular_stats,
            "deep_stylistic_profile": deep_profile,
            "style_by_category": cat_style,
            "evidence_based_rules": ev_rules,
            "anti_patterns": anti_patterns,
            "golden_few_shot_pairs": all_valid_pairs,
        }

    def build_pack_config(self, project_name: str, knowledge_pack: Dict) -> Dict:
        """Tạo cấu hình QA & tinh chỉnh dịch riêng cho từng dự án (xuất ra pack_config.json trong knowledge_packs/)."""
        cap = knowledge_pack.get("capitalization_profile", {}) if isinstance(knowledge_pack, dict) else {}
        return {
            "project": project_name,
            "newline_style": cap.get("newline_style", "escaped"),
            "qa_checks": {
                "strict_title_case": bool(cap.get("strict_title_case", True)),
                "strict_newline_count": bool(cap.get("strict_newline_count", True)),
                "strict_special_id_case": True,
                "strict_ui_expansion": True,
                "strip_hallucinated_tags": True,
            },
            "translation_tuning": {
                "single_long_prose_min_words": 38,
                "example_top_k": 5,
                "example_min_sim": 0.18,
                "max_example_words": 400,
                "max_example_chars": 2000,
            },
            "capitalization_summary": {
                "title_case_ratio": cap.get("title_case_ratio", 1.0),
                "exact_newline_ratio": cap.get("exact_newline_ratio", 1.0),
                "mid_sentence_capitalized_terms": [
                    x.get("term", "") for x in cap.get("mid_sentence_capitalized_terms", [])
                    if isinstance(x, dict) and x.get("term")
                ],
            },
        }
