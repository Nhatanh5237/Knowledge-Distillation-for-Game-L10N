import glob
import json
import os
import re
import time
from typing import Dict, List, Optional, Tuple

from google.genai import types

from src.config import BASE_DIR, FALLBACK_MODEL, GEMINI_API_KEY, PRIMARY_MODEL
from src.gemini_core import GeminiTranslatorCore
from src.preprocessor import UniversalTextPreprocessor
from src.term_extractor import CorpusTermExtractor


class KnowledgeDistiller:
    """
    Điều phối đúc kết tri thức từ dữ liệu đã dịch tay:
    - Tách xử lý CPU thuần (lọc nhiễu, thống kê, rút trích ứng viên thuật ngữ) sang CorpusTermExtractor.
    - Dùng chung hạ tầng Gemini (retry, cooldown, xử lý quota ngày, format lỗi) từ GeminiTranslatorCore.
    - Lấy mẫu phân tầng, gọi LLM sinh style guide (rules.md) và đóng gói pack_config.json.
    """

    def __init__(
        self,
        api_key: str = GEMINI_API_KEY,
        model: str = PRIMARY_MODEL,
        fallback_model: str = FALLBACK_MODEL,
        use_ai_style: bool = True,
        preprocessor: Optional[UniversalTextPreprocessor] = None,
        global_rules_text: Optional[str] = None,
    ):
        self.model = model
        self.fallback_model = fallback_model
        self.use_ai_style = use_ai_style
        self.preprocessor = preprocessor or UniversalTextPreprocessor()
        self.extractor = CorpusTermExtractor(preprocessor=self.preprocessor)
        self.tag_regex = self.preprocessor.tag_pattern
        self.global_rules_text = (
            self._load_global_rules() if global_rules_text is None else str(global_rules_text).strip()
        )
        self.last_ai_error: Optional[str] = None
        self._last_failed_model: str = model

        self._core = (
            GeminiTranslatorCore(
                api_key=api_key,
                model=model,
                fallback_model=fallback_model,
                min_call_interval=0.0,
            )
            if api_key else None
        )
        self.client = self._core.client if self._core else None

        self.en_stop_words = self.extractor.en_stop_words
        self.common_en_stop_words = self.extractor.common_en_stop_words
        self.vi_invalid_targets = self.extractor.vi_invalid_targets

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

    # ------------------------------------------------------------------ delegating helpers
    def _clean_text(self, text: str) -> str:
        return self.extractor.clean_text(text)

    def _normalize_ws(self, text: str) -> str:
        return self.extractor.normalize_ws(text)

    @staticmethod
    def _truncate_example(text: str, max_chars: int = 220) -> str:
        return CorpusTermExtractor.truncate_example(text, max_chars=max_chars)

    @staticmethod
    def _format_api_error(exc: BaseException, model_name: str = "") -> str:
        return GeminiTranslatorCore.format_api_error(exc, model_name=model_name)

    def _call_with_retry(self, request_builder, max_retries: int = 5):
        if self._core is None:
            raise ValueError("Thiếu GEMINI_API_KEY để gọi Gemini API.")
        try:
            return self._core._call_with_retry(
                request_builder,
                max_retries=max_retries,
                alternate_models=True,
                log_all_retries=True,
                sleep_fn=time.sleep,
            )
        finally:
            self._last_failed_model = getattr(self._core, "_last_failed_model", self.model)

    def _prepare_few_shot_pairs(
        self,
        memory_bank: List[Tuple[str, str, set]],
        max_words: int = 400,
        max_chars: int = 2000,
    ) -> Tuple[List[Dict[str, str]], Dict[str, int]]:
        return self.extractor.prepare_few_shot_pairs(memory_bank, max_words=max_words, max_chars=max_chars)

    def _prepare_learning_bank(
        self,
        memory_bank: List[Tuple[str, str, set]],
    ) -> Tuple[List[Tuple[str, str, set]], Dict[str, int]]:
        return self.extractor.prepare_learning_bank(memory_bank)

    def _filter_glossary_suggestions(
        self,
        raw_suggestions: Dict[str, str],
        memory_bank: List[Tuple[str, str, set]],
        existing_lower_set: set,
        min_line_freq: int = 3,
        allow_selective_unchanged: bool = False,
    ) -> Dict[str, str]:
        return self.extractor.filter_glossary_suggestions(
            raw_suggestions,
            memory_bank,
            existing_lower_set=existing_lower_set,
            min_line_freq=min_line_freq,
            allow_selective_unchanged=allow_selective_unchanged,
        )

    def _extract_high_precision_candidates(
        self,
        memory_bank: List[Tuple[str, str, set]],
        existing_lower_set: set,
        min_freq: int = 3,
        include_unchanged: bool = False,
    ) -> Tuple[Dict[str, str], List[str]]:
        return self.extractor.extract_high_precision_candidates(
            memory_bank, existing_lower_set=existing_lower_set, min_freq=min_freq, include_unchanged=include_unchanged
        )

    def _extract_common_noun_candidates(
        self,
        memory_bank: List[Tuple[str, str, set]],
        existing_lower_set: set,
        stat_keys_lower: set,
        min_freq: int = 3,
        max_candidates: int = 35,
    ) -> List[Dict[str, int]]:
        return self.extractor.extract_common_noun_candidates(
            memory_bank,
            existing_lower_set=existing_lower_set,
            stat_keys_lower=stat_keys_lower,
            min_freq=min_freq,
            max_candidates=max_candidates,
        )

    def _analyze_granular_statistics(self, memory_bank: List[Tuple[str, str, set]]) -> Dict:
        return self.extractor.analyze_granular_statistics(memory_bank)

    def _extract_capitalization_profile(self, memory_bank: List[Tuple[str, str, set]]) -> Dict:
        return self.extractor.extract_capitalization_profile(memory_bank)

    def _validate_pronoun_claim(
        self,
        claim_text: str,
        memory_bank: List[Tuple[str, str, set]],
    ) -> str:
        return self.extractor.validate_pronoun_claim(claim_text, memory_bank)

    def _is_within_few_shot_limits(
        self,
        en: str,
        vi: str,
        max_words: int = 400,
        max_chars: int = 2000,
    ) -> bool:
        return self.extractor.is_within_few_shot_limits(en, vi, max_words=max_words, max_chars=max_chars)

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
                            "category": self.extractor.classify_text_category(en, clean_en),
                            "en": clean_en,
                            "vi": clean_vi,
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
                "vi": self._normalize_ws(vi),
            })
            seen_en.add(en)

        # 3. Phân bổ đều ngân sách còn lại cho 4 thể loại chính (ưu tiên Lore, Dialogue, Item/Skill)
        buckets: Dict[str, List[Tuple[str, str]]] = {
            "UI_and_Labels": [],
            "Item_and_Skill_Descriptions": [],
            "Dialogue": [],
            "Lore_and_Narrative": [],
        }
        for en, vi, _ in memory_bank:
            if en in seen_en:
                continue
            if not self._is_within_few_shot_limits(en, vi, max_words=max_words, max_chars=max_chars):
                continue
            clean_en = self._clean_text(en)
            clean_vi = self._clean_text(vi)
            if clean_en and clean_vi:
                cat = self.extractor.classify_text_category(en, clean_en)
                buckets[cat].append((clean_en, clean_vi))

        remaining = max(0, max_pairs - len(selected))
        quotas = {
            "UI_and_Labels": max(1, int(remaining * 0.12)),
            "Item_and_Skill_Descriptions": max(1, int(remaining * 0.28)),
            "Dialogue": max(1, int(remaining * 0.30)),
            "Lore_and_Narrative": max(1, int(remaining * 0.30)),
        }
        for cat, q in quotas.items():
            for en_s, vi_s in self._even_pick(buckets[cat], q):
                if len(selected) >= max_pairs:
                    break
                selected.append({"category": cat, "en": en_s, "vi": vi_s})

        return selected[:max_pairs]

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
        max_samples: int = 260,
    ) -> Tuple[Dict[str, str], Dict, Dict, List[Dict], List[str], bool]:
        """Trả về (glossary_dict, deep_profile, cat_style, evidence_rules, anti_patterns, from_llm)."""
        self.last_ai_error = None
        if not self.client or not self._core:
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
                    response_mime_type="application/json",
                ),
            )
            parsed_obj = self._core._safe_parse_json(res.text)
            return parsed_obj if isinstance(parsed_obj, dict) else {}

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
                    self._normalize_ws(pair.get("vi", "")),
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
                        "exceptions": exceptions,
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
            "syntax_and_rhythm": "Syntax & Rhythm",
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
            mid_terms = [
                str(x.get("term", "")).strip()
                for x in cap_profile.get("mid_sentence_capitalized_terms", [])[:8]
                if isinstance(x, dict) and x.get("term")
            ]
            if mid_terms:
                cap_notes.append(f"giữ viết hoa Title Case cho cụm danh từ viết hoa giữa câu tiêu biểu của dự án ({', '.join(mid_terms)})")
            if cap_notes:
                profile_lines.append(f"- **Capitalization & Formatting:** {'; '.join(cap_notes)}.")
        if profile_lines:
            lines.extend(["## 1. CORE STYLE DIRECTIVES", "", *profile_lines, ""])

        granular = knowledge_pack.get("granular_statistics", {})
        by_cat = granular.get("by_category", {}) if isinstance(granular, dict) else {}
        cat_labels = {
            "UI_and_Labels": "UI & Labels",
            "Item_and_Skill_Descriptions": "Item & Skill Descriptions",
            "Dialogue": "Dialogue",
            "Lore_and_Narrative": "Lore & Narrative",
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
                    if self.extractor.term_appears_in_lines(k, cleaned_untranslated)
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
                "repair_soft_warnings": False,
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
