import json
import re
from collections import Counter
from typing import Dict, List, Tuple, Optional
from google import genai
from google.genai import types
from src.config import GEMINI_API_KEY, PRIMARY_MODEL


class KnowledgeDistiller:
    def __init__(self, api_key: str = GEMINI_API_KEY, model: str = PRIMARY_MODEL, use_ai_style: bool = True):
        self.use_ai_style = use_ai_style and bool(api_key)
        self.model = model
        self.client = (
            genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=60000))
            if self.use_ai_style else None
        )
        self.stop_words = {
            "The", "This", "That", "There", "These", "Those", "When", "Where", "Why", "How",
            "What", "Who", "Which", "From", "Into", "With", "Without", "And", "But", "For",
            "You", "Your", "Yours", "They", "Them", "Their", "She", "Her", "His", "Him",
            "One", "Two", "Three", "Now", "Let", "Yes", "No", "Not", "All", "Any", "Some", "Each",
            "Name", "Press", "Hold", "Select", "Continue", "Map", "East", "West", "North", "South",
            "Short", "Long", "Used", "Sets", "Fires", "File", "Interact"
        }

    def _safe_parse_json(self, raw_text: str) -> Dict:
        cleaned = re.sub(r'^```(?:json)?\s*|\s*```$', '', raw_text.strip())
        start_idx = cleaned.find('{')
        if start_idx == -1:
            return {}
        parsed, _ = json.JSONDecoder().raw_decode(cleaned, start_idx)
        return parsed

    def _extract_mid_sentence_entities(self, text: str, pattern: re.Pattern) -> List[str]:
        """Chỉ trích xuất cụm từ viết hoa nằm GIỮA câu (loại bỏ từ viết hoa do đứng đầu câu)."""
        clauses = re.split(r'(?:[.!?\n]+|^\s*["\'-]?\s*)', text)
        entities = []
        for clause in clauses:
            words = clause.strip().split()
            if len(words) <= 1:
                continue
            mid_text = " ".join(words[1:])
            for m in pattern.findall(mid_text):
                clean_m = m.strip()
                if len(clean_m) > 2 and clean_m not in self.stop_words and "'" not in clean_m:
                    entities.append(clean_m)
        return entities

    def _extract_candidate_terms(self, memory_bank: List[Tuple[str, str, set]], min_freq: int = 2) -> Dict[str, str]:
        """Trích xuất thuật ngữ gợi ý cục bộ (chỉ dùng để tham khảo)."""
        en_proper_re = re.compile(
            r'\b([A-Z][a-zA-Z0-9-]+(?:\s+(?:of|the|and|in|on|to|from)\s+[A-Z][a-zA-Z0-9-]+|\s+[A-Z][a-zA-Z0-9-]+)*)\b'
        )
        vi_proper_re = re.compile(
            r'\b([A-ZÀ-Ỹ][a-zà-ỹA-ZÀ-Ỹ0-9-]+(?:\s+(?:của|và|trong|trên|từ)\s+[A-ZÀ-Ỹ][a-zà-ỹA-ZÀ-Ỹ0-9-]+|\s+[A-ZÀ-Ỹ][a-zà-ỹA-ZÀ-Ỹ0-9-]+)*)\b'
        )

        term_freq = Counter()
        co_occurrence: Dict[str, Counter] = {}

        for en, vi, _ in memory_bank:
            clean_en = re.sub(r'(<[^>]+>|\{[^}]+\}|\[[^\]]+\]|\\[nrt])', ' ', en)
            clean_vi = re.sub(r'(<[^>]+>|\{[^}]+\}|\[[^\]]+\]|\\[nrt])', ' ', vi)

            en_terms = self._extract_mid_sentence_entities(clean_en, en_proper_re)
            vi_terms = self._extract_mid_sentence_entities(clean_vi, vi_proper_re)

            for et in set(en_terms):
                term_freq[et] += 1
                if et not in co_occurrence:
                    co_occurrence[et] = Counter()

                if re.search(r'\b' + re.escape(et) + r'\b', clean_vi):
                    co_occurrence[et][et] += 5
                else:
                    en_wc = len(et.split())
                    for vt in set(vi_terms):
                        if abs(en_wc - len(vt.split())) <= 2:
                            co_occurrence[et][vt] += 1

        suggested = {}
        for et, freq in term_freq.most_common():
            if freq < min_freq:
                continue
            if et in co_occurrence and co_occurrence[et]:
                best_vi, count = co_occurrence[et].most_common(1)[0]
                if count >= max(2, int(freq * 0.6)):
                    suggested[et] = best_vi

        return suggested

    def _analyze_style_statistics(self, memory_bank: List[Tuple[str, str, set]]) -> Dict:
        """Thống kê định lượng văn phong & đại từ bằng Python thuần."""
        pronoun_candidates = [
            "tôi", "ta", "con", "em", "anh", "chị", "ngài", "ngươi", "bạn", "cậu", "mình",
            "chúng ta", "chúng tôi", "họ", "hắn", "nàng", "cô ấy", "anh ấy", "người"
        ]
        pronoun_counts = Counter()
        len_ratios = []

        for en, vi, _ in memory_bank:
            vi_low = f" {vi.lower()} "
            for p in pronoun_candidates:
                matches = len(re.findall(r'\b' + re.escape(p) + r'\b', vi_low))
                if matches:
                    pronoun_counts[p] += matches
            len_ratios.append(max(1, len(vi.split())) / max(1, len(en.split())))

        avg_expansion = round(sum(len_ratios) / max(1, len(len_ratios)), 2)
        top_pronouns = [f"{k} ({v} lần)" for k, v in pronoun_counts.most_common(8)]

        return {
            "dominant_pronouns": top_pronouns,
            "avg_length_expansion_ratio": avg_expansion
        }

    def _select_representative_samples(self, memory_bank: List[Tuple[str, str, set]], max_samples: int = 120) -> List[Dict[str, str]]:
        """Chọn tối đa max_samples câu giàu nội dung (ưu tiên câu thoại/lore dài >= 5 từ) trải đều toàn bộ file."""
        rich_pairs = [
            (en, vi) for en, vi, _ in memory_bank
            if len(re.sub(r'(<[^>]+>|\{[^}]+\}|\[[^\]]+\]|\\[nrt])', '', en).split()) >= 5
        ]
        pool = rich_pairs if len(rich_pairs) >= 20 else [(en, vi) for en, vi, _ in memory_bank]

        if len(pool) <= max_samples:
            return [{"en": en, "vi": vi} for en, vi in pool]

        step = len(pool) / max_samples
        return [{"en": pool[int(i * step)][0], "vi": pool[int(i * step)][1]} for i in range(max_samples)]

    def _analyze_style_with_ai(
        self,
        project_name: str,
        memory_bank: List[Tuple[str, str, set]],
        existing_glossary: Dict[str, str],
        max_samples: int = 120
    ) -> Dict:
        """Gọi Gemini API 1 lần duy nhất để phân tích sâu văn phong, đại từ và sinh quy tắc cho rules.md."""
        samples = self._select_representative_samples(memory_bank, max_samples=max_samples)
        sys_prompt = (
            "Bạn là chuyên gia phân tích phong cách bản địa hóa (Game Localization Analyst).\n"
            "Nhiệm vụ: Đọc các cặp câu đã dịch chuẩn của người dịch ('sample_pairs') để đúc kết bản sắc văn phong của dự án.\n"
            "Trả về DUY NHẤT một JSON object gồm 3 trường:\n"
            "1. 'style_profile': Object mô tả chi tiết:\n"
            "   - 'tone_and_mood': Giọng văn, bầu không khí và sắc thái cảm xúc chủ đạo (VD: cổ điển trang nghiêm, lạnh lùng kỹ thuật, đời thường hài hước...).\n"
            "   - 'pronoun_system': Hệ thống đại từ nhân xưng cụ thể giữa các tuyến nhân vật / người chơi / hệ thống.\n"
            "   - 'sentence_rhythm_and_lexicon': Nhịp điệu ngắt câu, xu hướng dùng từ Hán-Việt hay thuần Việt, mức độ cô đọng.\n"
            "   - 'proper_nouns_and_ui_convention': Quy tắc giữ nguyên hay dịch tên riêng, chức danh, thuật ngữ hệ thống.\n"
            "2. 'training_recommendations': Mảng 6-10 quy tắc cụ thể, viết dạng mệnh lệnh rõ ràng để đưa thẳng vào file rules.md.\n"
            "3. 'ai_suggested_glossary': Object {thuật_ngữ_Anh: bản_dịch_Việt} cho các danh từ riêng/thuật ngữ nổi bật nhất (chỉ để người dùng tham khảo)."
        )

        payload = {
            "project_name": project_name,
            "manual_glossary": existing_glossary,
            "sample_pairs": samples
        }

        res = self.client.models.generate_content(
            model=self.model,
            contents=json.dumps(payload, ensure_ascii=False),
            config=types.GenerateContentConfig(
                system_instruction=sys_prompt,
                temperature=0.15,
                response_mime_type="application/json"
            )
        )
        return self._safe_parse_json(res.text)

    def distill_learned_knowledge(
        self,
        project_name: str,
        memory_bank: List[Tuple[str, str, set]],
        existing_glossary: Dict[str, str],
        alignment_metrics: Dict[str, float] = None,
        max_samples: Optional[int] = 120
    ) -> Dict:
        """
        Đúc kết tri thức kết hợp:
        - Phân tích văn phong bằng AI (1 lần gọi duy nhất) + thống kê định lượng cục bộ.
        - Giữ nguyên 100% manual_glossary; từ điển tự động chỉ xuất ra suggested_glossary_for_review để tham khảo.
        """
        if not memory_bank:
            return {
                "project": project_name,
                "status": "Không tìm thấy cặp câu đã dịch hợp lệ.",
                "manual_glossary": existing_glossary,
                "suggested_glossary_for_review": {},
                "learned_style_profile": {},
                "training_recommendations": [],
                "golden_few_shot_pairs": []
            }

        # 1. Thống kê cục bộ (0 API)
        stat_glossary = self._extract_candidate_terms(memory_bank, min_freq=2)
        style_stats = self._analyze_style_statistics(memory_bank)

        ai_style = {}
        ai_recs = []
        ai_glossary = {}

        # 2. Phân tích văn phong chuyên sâu bằng Gemini API (1 request duy nhất)
        if self.use_ai_style and self.client is not None:
            try:
                ai_result = self._analyze_style_with_ai(
                    project_name=project_name,
                    memory_bank=memory_bank,
                    existing_glossary=existing_glossary,
                    max_samples=max_samples or 120
                )
                ai_style = ai_result.get("style_profile", {})
                ai_recs = ai_result.get("training_recommendations", [])
                ai_glossary = ai_result.get("ai_suggested_glossary", {})
            except Exception as e:
                ai_style = {"ai_analysis_warning": f"Không thể gọi API phân tích văn phong ({e}), dùng thống kê cục bộ."}

        # Gộp gợi ý từ điển (AI + thống kê) chỉ để tham khảo, lọc bỏ từ đã có trong từ điển thủ công
        existing_lower = {ek.lower() for ek in existing_glossary}
        combined_suggested = {**stat_glossary, **ai_glossary}
        suggested_only = {
            k: v for k, v in combined_suggested.items()
            if k.lower() not in existing_lower
        }

        learned_style_profile = {
            **ai_style,
            "quantitative_stats": style_stats
        }

        recommendations = ai_recs if ai_recs else [
            f"Ưu tiên sử dụng bộ đại từ chủ đạo: {', '.join(style_stats['dominant_pronouns'][:4])}." if style_stats['dominant_pronouns'] else "Duy trì đại từ nhân xưng nhất quán theo ngữ cảnh.",
            f"Giữ độ dài bản dịch tiếng Việt cân đối ở mức ~{style_stats['avg_length_expansion_ratio']}x so với bản gốc."
        ]

        all_valid_pairs = [{"en": en, "vi": vi} for en, vi, _ in memory_bank]

        return {
            "project": project_name,
            "total_pairs_in_bank": len(all_valid_pairs),
            "alignment_metrics": alignment_metrics or {},
            "manual_glossary": existing_glossary,
            "suggested_glossary_for_review": suggested_only,
            "learned_style_profile": learned_style_profile,
            "training_recommendations": recommendations,
            "golden_few_shot_pairs": all_valid_pairs
        }