import json
import random
import re
import time
from collections import Counter
from typing import Dict, List, Optional, Tuple
import httpx
from google import genai
from google.genai import types
from google.genai.errors import APIError
from src.config import FALLBACK_MODEL, GEMINI_API_KEY, PRIMARY_MODEL
from src.preprocessor import UniversalTextPreprocessor


class KnowledgeDistiller:
    def __init__(
        self,
        api_key: str = GEMINI_API_KEY,
        model: str = PRIMARY_MODEL,
        fallback_model: str = FALLBACK_MODEL,
        use_ai_style: bool = True,
        preprocessor: Optional[UniversalTextPreprocessor] = None,
    ):
        self.client = (
            genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=90000))
            if api_key else None
        )
        self.model = model
        self.fallback_model = fallback_model
        self.use_ai_style = use_ai_style
        self.preprocessor = preprocessor or UniversalTextPreprocessor()
        self.tag_regex = self.preprocessor.tag_pattern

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

        self.vi_invalid_targets = {
            "được", "là", "có", "không", "và", "nhưng", "hoặc", "nếu", "khi", "tại", "trong",
            "trên", "dưới", "từ", "đến", "với", "cho", "của", "các", "những", "một", "hai",
            "này", "đó", "kia", "ấy", "đây", "đã", "đang", "sẽ", "vẫn", "cũng", "chỉ", "rất",
            "quá", "lắm", "chú", "dịch", "ghi", "xem", "hãy", "đừng", "xin", "cảm", "vâng"
        }

    def _clean_text(self, text: str) -> str:
        return self.preprocessor.strip_tags(text)

    def _normalize_ws(self, text: str) -> str:
        return re.sub(r'\s+', ' ', str(text)).strip()

    def _safe_parse_json(self, raw_text: Optional[str]) -> Dict:
        if not raw_text:
            raise json.JSONDecodeError("Phản hồi rỗng từ Gemini API", "", 0)
        cleaned = re.sub(r'^```(?:json)?\s*|\s*```$', '', raw_text.strip())
        start_idx = cleaned.find('{')
        if start_idx == -1:
            raise json.JSONDecodeError("Không tìm thấy JSON object hợp lệ", cleaned, 0)
        parsed, _ = json.JSONDecoder().raw_decode(cleaned, start_idx)
        return parsed if isinstance(parsed, dict) else {}

    def _call_with_retry(self, request_builder, max_retries: int = 3):
        delay = 3.0
        current_model = self.model
        for attempt in range(max_retries):
            try:
                return request_builder(current_model)
            except (
                APIError,
                httpx.TransportError,   # gồm timeout, lỗi kết nối, lỗi giao thức
                json.JSONDecodeError,
            ) as e:
                # Lỗi do key/tham số sai thì thử lại cũng vô ích
                if getattr(e, "code", None) in (400, 401, 403, 404):
                    raise
                if attempt >= max_retries - 1:
                    raise
                if attempt >= 1 and self.fallback_model:
                    current_model = self.fallback_model
                time.sleep(delay * (0.5 + random.random()))
                delay *= 2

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

    def _count_term_lines(
        self,
        term: str,
        cleaned_en_lines: List[str]
    ) -> int:
        """Đếm chính xác số dòng khác nhau trong memory_bank có chứa thuật ngữ."""
        clean_term = self._normalize_ws(term)
        if not clean_term:
            return 0
        pattern = re.compile(r'(?<!\w)' + re.escape(clean_term) + r'(?!\w)', re.IGNORECASE)
        return sum(1 for line in cleaned_en_lines if pattern.search(line))

    def _filter_glossary_suggestions(
        self,
        raw_suggestions: Dict[str, str],
        memory_bank: List[Tuple[str, str, set]],
        existing_lower_set: set,
        min_line_freq: int = 3,
        allow_unchanged: bool = False,
    ) -> Dict[str, str]:
        """Lọc glossary: chỉ giữ thuật ngữ xuất hiện > 2 dòng và có nghĩa dịch thay đổi so với gốc."""
        if not isinstance(raw_suggestions, dict) or not raw_suggestions:
            return {}

        cleaned_en_lines = [self._clean_text(en) for en, _, _ in memory_bank]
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
                or v_clean.lower() in self.vi_invalid_targets
            ):
                continue
            if not allow_unchanged and self._is_unchanged_term(k_clean, v_clean):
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

        for en, vi, _ in memory_bank:
            clean_en = self._clean_text(en)
            clean_vi = self._clean_text(vi)
            if not clean_en or not clean_vi:
                continue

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

    @staticmethod
    def _even_pick(items: list, k: int) -> list:
        """Chọn k phần tử rải đều trên toàn danh sách (không dồn về đầu danh sách như cách chia step nguyên)."""
        n = len(items)
        if k <= 0 or n == 0:
            return []
        if n <= k:
            return list(items)
        return [items[i * n // k] for i in range(k)]

    def _collect_stratified_pairs_for_llm(
        self,
        memory_bank: List[Tuple[str, str, set]],
        candidate_terms: List[str],
        max_pairs: int = 260
    ) -> List[Dict[str, str]]:
        """Lấy mẫu phân tầng giàu độ bao phủ: thuật ngữ, câu có tag, UI, Item/Skill, Dialogue, Lore."""
        selected = []
        seen_en = set()

        # 1. Lấy mẫu chứa thuật ngữ ứng viên để kiểm chứng cách dịch thực tế
        term_sample_limit = min(45, max(1, int(max_pairs * 0.18)))
        for term in candidate_terms[:50]:
            term_re = re.compile(r'\b' + re.escape(term) + r'\b')
            for en, vi, _ in memory_bank:
                if en not in seen_en and term_re.search(en):
                    clean_en = self._clean_text(en)
                    clean_vi = self._clean_text(vi)
                    if 3 <= len(clean_en.split()) <= 55:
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
            if en not in seen_en and self.tag_regex.search(en) and len(self._clean_text(en).split()) >= 3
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
        """Thống kê ngôn ngữ tách biệt theo từng thể loại văn bản trên CPU."""
        pronoun_candidates = [
            "tôi", "ta", "con", "em", "anh", "chị", "ngài", "ngươi", "bạn", "cậu", "mình",
            "chúng ta", "chúng tôi", "họ", "hắn", "nàng", "cô ấy", "anh ấy", "người"
        ]
        pronoun_counts = Counter()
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

            vi_low = f" {clean_vi.lower()} "
            for p in pronoun_candidates:
                matches = len(re.findall(r'\b' + re.escape(p) + r'\b', vi_low))
                if matches:
                    pronoun_counts[p] += matches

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

        top_pronouns = {k: v for k, v in pronoun_counts.most_common(12)}
        return {
            "by_category": by_category_summary,
            "top_pronouns_frequency": top_pronouns
        }

    def _validate_pronoun_claim(self, claim_text: str, sample_pairs: List[Dict[str, str]]) -> str:
        """Loại bỏ nhận định đại từ nếu các đại từ được nêu không thực sự xuất hiện trong sample_pairs."""
        if not claim_text:
            return ""
        all_vi = " ".join(p.get("vi", "").lower() for p in sample_pairs)
        quoted_pronouns = re.findall(r"['\"]([a-zà-ỹ\s-]+)['\"]", claim_text.lower())
        for qp in quoted_pronouns:
            tokens = [t.strip() for t in re.split(r'[-–/]', qp) if len(t.strip()) >= 2]
            if tokens and not all(re.search(r'\b' + re.escape(t) + r'\b', all_vi) for t in tokens):
                return ""
        return claim_text

    def _analyze_with_llm(
        self,
        memory_bank: List[Tuple[str, str, set]],
        existing_glossary: Dict[str, str],
        stat_candidates: Dict[str, str],
        max_samples: int = 260
    ) -> Tuple[Dict[str, str], Dict, Dict, List[Dict], List[str]]:
        if not self.client:
            print("⚠️ Không tìm thấy GEMINI_API_KEY, bỏ qua bước phân tích AI.")
            return stat_candidates, {}, {}, [], []

        existing_lower = {k.lower() for k in existing_glossary}
        sample_pairs = self._collect_stratified_pairs_for_llm(
            memory_bank, list(stat_candidates.keys()), max_pairs=max_samples
        )
        if not sample_pairs:
            print("⚠️ Không có sample_pairs hợp lệ để gửi cho Gemini.")
            return stat_candidates, {}, {}, [], []

        system_prompt = (
            "Bạn là kỹ sư trưởng về bản địa hóa game Anh–Việt. Nhiệm vụ của bạn là biên soạn tài liệu hướng dẫn "
            "dịch thuật (Translation Style Guide) có tính thực thi cao, chỉ dựa trên bằng chứng xác thực từ sample_pairs.\n\n"
            "3 NGUYÊN TẮC BẮT BUỘC:\n"
            "1. ĐỘ CHÍNH XÁC (ZERO HALLUCINATION): Tuyệt đối không suy diễn quan hệ nhân vật, tôn giáo hay đại từ nếu "
            "không xuất hiện rõ trong sample_pairs. Mọi quy tắc đều phải có ít nhất 1-2 cặp câu trích NGUYÊN VĂN từ sample_pairs.\n"
            "2. KHẢ NĂNG ÁP DỤNG (ACTIONABLE DIRECTIVES): Không viết mô tả văn chương chung chung (cấm các câu như 'ngắn gọn, rõ nghĩa', "
            "'giàu hình ảnh'). Mọi hướng dẫn phải viết dưới dạng MỆNH LỆNH DỊCH CỤ THỂ: 'Khi gặp [X] -> dịch thành [Y] / giữ nguyên [Z]'.\n"
            "3. ĐỘ BAO PHỦ TOÀN DIỆN: Phải phân tích đủ 4 mảng từ sample_pairs: "
            "(a) Lore & Tự sự, (b) Hội thoại & Xưng hô, (c) Mô tả Vật phẩm/Kỹ năng/Chỉ số, (d) Thuật ngữ & Thẻ kỹ thuật.\n\n"
            "Trả về DUY NHẤT một JSON object gồm 5 trường:\n"
            "1. verified_glossary_suggestions: object {EN: VI}, tối đa 45 thuật ngữ riêng/đặc thù (vũ khí, kỹ năng, "
            "địa danh, tổ chức, chỉ số) xuất hiện trong sample_pairs; không lặp existing_glossary_keys.\n"
            "2. deep_stylistic_profile: object gồm 4 trường viết dưới dạng chỉ thị hành động:\n"
            "   - tone_and_mood: Quy định sắc thái từ vựng (VD: ưu tiên từ Hán-Việt trang nghiêm cho khái niệm cốt truyện, tránh từ khẩu ngữ hiện đại).\n"
            "   - pronoun_matrix: Quy định cặp đại từ nhân xưng cụ thể theo từng kiểu đối thoại quan sát được trong sample_pairs (nếu không đủ bằng chứng, trả về chuỗi rỗng).\n"
            "   - lexicon_and_register: Quy tắc chọn lớp từ (khi nào giữ nguyên tiếng Anh/Latin, khi nào Việt hóa).\n"
            "   - syntax_and_rhythm: Quy tắc cấu trúc câu (cách ngắt mệnh đề, giữ hay gộp câu ghép, xử lý câu bị động).\n"
            "3. style_by_category: object gồm 4 khóa, mỗi giá trị là 1-2 MỆNH LỆNH DỊCH CỤ THỂ cho thể loại đó (trả về chuỗi rỗng nếu thiếu mẫu):\n"
            "   - UI_and_Labels: Quy tắc viết hoa, dùng danh từ/động từ mệnh lệnh, bỏ dấu chấm cuối câu.\n"
            "   - Item_and_Skill_Descriptions: Quy tắc trình bày hiệu ứng cơ chế, chỉ số, trạng thái kích hoạt và phần mô tả cốt truyện đi kèm.\n"
            "   - Dialogue: Quy tắc giữ giọng điệu nhân vật, khẩu khí, cảm thán và sự nhất quán đại từ.\n"
            "   - Lore_and_Narrative: Quy tắc hành văn tự sự, cách dịch ẩn dụ, danh hiệu và giữ nhịp trang trọng.\n"
            "4. evidence_based_rules: danh sách tối đa 10 quy tắc thực thi quan trọng nhất (ưu tiên bao phủ cả Lore, Dialogue, Item/Skill, UI và Tagged_Technical). "
            "Mỗi phần tử là một object gồm:\n"
            "   - rule_name (string): tên quy tắc ngắn gọn\n"
            "   - scope (string): Lore | Dialogue | Item/Skill | UI | Technical | All\n"
            "   - actionable_instruction (string): chỉ thị cụ thể dạng 'Khi gặp X -> thực hiện Y' (nêu rõ từ khóa/cấu trúc cụ thể)\n"
            "   - evidence (array of objects): mảng gồm 1 đến 2 object {\"en\": \"...\", \"vi\": \"...\"} trích NGUYÊN VĂN từ sample_pairs minh họa trực tiếp quy tắc\n"
            "   - exceptions (string): điều kiện ngoại lệ rõ ràng, hoặc chuỗi rỗng\n"
            "5. anti_patterns: danh sách tối đa 7 lỗi dịch cụ thể cần cấm tuyệt đối, suy ra trực tiếp từ dữ liệu mẫu (không dùng từ mơ hồ).\n\n"
            "Lưu ý: Không lặp lại ý giữa các phần. Mỗi quy tắc phải thực sự giúp người dịch hoặc LLM dịch chính xác hơn ngay lập tức."
        )

        payload = {
            "existing_glossary_keys": list(existing_glossary.keys()),
            "statistical_candidates_to_verify": stat_candidates,
            "sample_pairs": sample_pairs
        }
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
                            val = self._validate_pronoun_claim(val, sample_pairs)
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
                                if len(valid_evidence) >= 2:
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
                    if len(evidence_rules) >= 10:
                        break

            raw_anti = parsed.get("anti_patterns", [])
            anti_patterns = []
            if isinstance(raw_anti, list):
                seen_anti = set()
                for item in raw_anti:
                    value = str(item).strip()
                    key = re.sub(r"\W+", " ", value.lower()).strip()
                    if value and key not in seen_anti:
                        anti_patterns.append(value)
                        seen_anti.add(key)
                    if len(anti_patterns) >= 7:
                        break

            print(
                f"🤖 Gemini phân tích xong: {len(clean_glossary)} thuật ngữ | "
                f"{len(evidence_rules)} quy tắc xác thực | {len(anti_patterns)} lỗi cần tránh."
            )
            return clean_glossary, clean_deep_profile, clean_cat_style, evidence_rules, anti_patterns
        except Exception as e:
            print(f"⚠️ Không thể phân tích qua Gemini API ({type(e).__name__}: {e}), chuyển sang chế độ thống kê cục bộ.")
            return stat_candidates, {}, {}, [], []

    def render_markdown_rules(self, project_name: str, knowledge_pack: Dict) -> str:
        """Tạo rules.md ngắn gọn, tập trung vào chỉ thị dịch có thể áp dụng trực tiếp."""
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
        if profile_lines:
            lines.extend(["## 1. CORE STYLE DIRECTIVES", "", *profile_lines, ""])

        cat_style = knowledge_pack.get("style_by_category", {})
        cat_labels = {
            "UI_and_Labels": "UI & Labels",
            "Item_and_Skill_Descriptions": "Item & Skill Descriptions",
            "Dialogue": "Dialogue",
            "Lore_and_Narrative": "Lore & Narrative"
        }
        category_lines = []
        for key, label in cat_labels.items():
            value = str(cat_style.get(key, "")).strip()
            if value:
                category_lines.append(f"- **{label}:** {value}")
        if category_lines:
            lines.extend(["## 2. CATEGORY DIRECTIVES", "", *category_lines, ""])

        ev_rules = knowledge_pack.get("evidence_based_rules", [])
        if ev_rules:
            lines.extend(["## 3. EVIDENCE-BASED TRANSLATION RULES", ""])
            for idx, rule in enumerate(ev_rules[:10], 1):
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
                for pair in evidence[:2]:
                    if isinstance(pair, dict):
                        en_ex = str(pair.get("en", "")).strip()
                        vi_ex = str(pair.get("vi", "")).strip()
                        if en_ex and vi_ex:
                            lines.append(f"- **Example:** `{en_ex}` → `{vi_ex}`")
                lines.append("")

        anti = knowledge_pack.get("anti_patterns", [])
        if anti:
            lines.extend(["## 4. AVOID", ""])
            seen = set()
            count = 0
            for item in anti:
                value = str(item).strip()
                key = re.sub(r"\W+", " ", value.lower()).strip()
                if not value or key in seen:
                    continue
                lines.append(f"- {value}")
                seen.add(key)
                count += 1
                if count >= 7:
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
    ) -> Dict:
        if not memory_bank:
            return {
                "project": project_name,
                "status": "Không tìm thấy cặp câu đã dịch hợp lệ.",
                "manual_glossary": existing_glossary,
                "suggested_glossary_for_review": {},
                "unchanged_entities_for_review": [],
                "granular_statistics": {},
                "deep_stylistic_profile": {},
                "style_by_category": {},
                "evidence_based_rules": [],
                "anti_patterns": [],
                "golden_few_shot_pairs": []
            }

        existing_lower_set = {k.strip().lower() for k in existing_glossary.keys()}

        stat_candidates, unchanged_entities = self._extract_high_precision_candidates(
            memory_bank, existing_lower_set=existing_lower_set, min_freq=3
        )
        granular_stats = self._analyze_granular_statistics(memory_bank)

        should_use_ai = self.use_ai_style if use_ai_style is None else use_ai_style
        if should_use_ai:
            sample_limit = max_samples if max_samples is not None else 260
            verified_suggestions, deep_profile, cat_style, ev_rules, anti_patterns = self._analyze_with_llm(
                memory_bank, existing_glossary, stat_candidates, max_samples=sample_limit
            )
        else:
            verified_suggestions, deep_profile, cat_style, ev_rules, anti_patterns = stat_candidates, {}, {}, [], []

        # Lọc lần cuối cho cả đường AI lẫn đường thống kê: bỏ từ đã có trong glossary, từ dừng, cặp EN == VI
        # và thuật ngữ xuất hiện ít hơn min_term_lines dòng trong kho câu đã dịch.
        final_suggested = self._filter_glossary_suggestions(
            verified_suggestions,
            memory_bank,
            existing_lower_set,
            min_line_freq=min_term_lines,
        )

        all_valid_pairs = [{"en": en, "vi": vi} for en, vi, _ in memory_bank]

        return {
            "project": project_name,
            "total_pairs_in_bank": len(all_valid_pairs),
            "alignment_metrics": alignment_metrics or {},
            "manual_glossary": existing_glossary,
            "suggested_glossary_for_review": final_suggested,
            "unchanged_entities_for_review": unchanged_entities,
            "granular_statistics": granular_stats,
            "deep_stylistic_profile": deep_profile,
            "style_by_category": cat_style,
            "evidence_based_rules": ev_rules,
            "anti_patterns": anti_patterns,
            "golden_few_shot_pairs": all_valid_pairs
        }
