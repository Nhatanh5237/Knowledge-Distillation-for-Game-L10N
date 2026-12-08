import json
import re
import time
import httpx
from typing import Dict, List, Optional
from google import genai
from google.genai import types
from google.genai.errors import APIError
from src.config import GEMINI_API_KEY, PRIMARY_MODEL, FALLBACK_MODEL


class GeminiTranslatorCore:
    def __init__(self, api_key: str = GEMINI_API_KEY, model: str = PRIMARY_MODEL):
        if not api_key:
            raise ValueError("Thiếu GEMINI_API_KEY trong file .env!")
        self.client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=60000)
        )
        self.model = model
        self.fallback_model = FALLBACK_MODEL

    def _safe_parse_json(self, raw_text: str):
        cleaned = raw_text.strip()
        cleaned = re.sub(r'^```(?:json)?\s*', '', cleaned)
        cleaned = re.sub(r'\s*```$', '', cleaned)

        start_obj = cleaned.find('{')
        start_arr = cleaned.find('[')
        starts = [i for i in (start_obj, start_arr) if i != -1]
        if not starts:
            raise json.JSONDecodeError("Không tìm thấy JSON hợp lệ", cleaned, 0)

        start_idx = min(starts)
        parsed, _ = json.JSONDecoder().raw_decode(cleaned, start_idx)
        return parsed

    def _call_with_retry(self, request_builder, max_retries: int = 3):
        delay = 3
        current_model = self.model
        for attempt in range(max_retries):
            try:
                return request_builder(current_model)
            except (
                APIError,
                httpx.RemoteProtocolError,
                httpx.ReadTimeout,
                httpx.ConnectError,
                json.JSONDecodeError
            ):
                if attempt < max_retries - 1:
                    if attempt >= 1 and self.fallback_model:
                        current_model = self.fallback_model
                    time.sleep(delay)
                    delay *= 2
                else:
                    raise

    def translate_batch(
        self,
        batch_items: List[Dict],
        style_examples: List[Dict[str, str]],
        matched_glossary: Dict[str, str],
        rules_text: str,
        neighbor_context: List[str],
        project_meta: Optional[Dict] = None
    ) -> Dict[str, str]:
        if not batch_items:
            return {}

        meta = project_meta or {}
        src_lang = meta.get("source_lang", "English")
        tgt_lang = meta.get("target_lang", "Vietnamese")
        genre_tone = meta.get("genre_and_tone", "Game localization")
        rules_block = rules_text.strip() if rules_text and rules_text.strip() else "Tuân thủ chuẩn xác ngữ nghĩa và văn phong tự nhiên."

        sys_prompt = (
            f"Bạn là hệ thống dịch máy thần kinh (NMT) kết hợp hiệu đính bản địa hóa chuyên nghiệp từ {src_lang} sang {tgt_lang}.\n"
            f"BỐI CẢNH DỰ ÁN: {genre_tone}\n\n"
            "QUY TRÌNH DỊCH 2 BƯỚC BẮT BUỘC:\n"
            "1. NỀN TẢNG CHÍNH XÁC (NHƯ GOOGLE DỊCH): Dịch sát nghĩa, đúng ngữ pháp, giữ nguyên trật tự mệnh đề, "
            "cách ngắt câu và dấu câu của văn bản gốc. Tuyệt đối KHÔNG tự ý viết lại câu theo hướng văn hoa, "
            "không đảo ngữ hay thêm từ nối giải thích dư thừa khi bản gốc không có.\n"
            "2. ĐỒNG BỘ VĂN PHONG & THUẬT NGỮ DỰ ÁN: Dựa trên nền bản dịch chuẩn ở Bước 1, điều chỉnh đại từ nhân xưng, "
            "sắc thái từ vựng và cách dùng từ cho khớp nhất với 'human_style_examples', 'surrounding_lines' và quy tắc dự án bên dưới.\n\n"
            f"QUY TẮC & HƯỚNG DẪN DỰ ÁN:\n{rules_block}\n\n"
            "RÀNG BUỘC KỸ THUẬT:\n"
            "- TỪ ĐIỂN (GLOSSARY): Bắt buộc áp dụng chính xác 100% các cặp thuật ngữ trong 'glossary'.\n"
            "- KHỚP MẪU TUYỆT ĐỐI: Nếu câu trong 'items' trùng khớp với 'source' trong 'human_style_examples', dùng nguyên 'human_translation' đó.\n"
            "- BẢO TOÀN MÃ NGUỒN: Giữ nguyên vẹn vị trí và ký tự của mọi token [T0], [T1]..., không thêm bớt hay dịch nội dung bên trong token.\n"
            "- ĐỊNH DẠNG ĐẦU RA: Chỉ trả về DUY NHẤT một JSON object hợp lệ dạng {\"ID\": \"bản dịch\"}, không kèm markdown hay giải thích."
        )

        # Chỉ đóng gói các trường thực sự có dữ liệu để tối ưu token và giảm nhiễu
        payload: Dict = {}
        if matched_glossary:
            payload["glossary"] = matched_glossary
        if style_examples:
            payload["human_style_examples"] = style_examples
        if neighbor_context:
            payload["surrounding_lines"] = neighbor_context
        payload["items"] = batch_items

        def _req(m: str):
            res = self.client.models.generate_content(
                model=m,
                contents=json.dumps(payload, ensure_ascii=False),
                config=types.GenerateContentConfig(
                    system_instruction=sys_prompt,
                    temperature=0.15,
                    response_mime_type="application/json"
                )
            )
            return self._safe_parse_json(res.text)

        raw = self._call_with_retry(_req)
        if isinstance(raw, list):
            return {str(x["id"]): str(x["text"]) for x in raw if "id" in x and "text" in x}
        return {str(k): str(v) for k, v in raw.items()}