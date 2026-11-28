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
        meta = project_meta or {}
        src_lang = meta.get("source_lang", "English")
        tgt_lang = meta.get("target_lang", "Vietnamese")
        genre_tone = meta.get("genre_and_tone", "Game localization")

        sys_prompt = (
            f"Bạn là chuyên gia bản địa hóa (localization) game từ {src_lang} sang {tgt_lang}.\n"
            f"BỐI CẢNH & THỂ LOẠI DỰ ÁN: {genre_tone}\n"
            "NHIỆM VỤ: Dịch danh sách 'items' sang ngôn ngữ đích sao cho đồng nhất về thuật ngữ, "
            "nhịp điệu câu và văn phong với các câu mẫu trong 'human_style_examples'.\n"
            f"QUY TẮC DỰ ÁN:\n{rules_text}\n"
            "- TUÂN THỦ TỪ ĐIỂN: Bắt buộc dùng đúng các cụm từ đã định nghĩa trong 'glossary'.\n"
            "- NHẤT QUÁN XƯNG HÔ & SẮC THÁI: Giữ nguyên đại từ nhân xưng và giọng văn xuyên suốt ngữ cảnh đoạn thoại, không thêm từ nối giải thích dư thừa.\n"
            "- BẢO TOÀN MÃ NGUỒN: Giữ nguyên tuyệt đối các token [T0], [T1]... đúng vị trí.\n"
            "- Nếu câu nào trùng khớp hoàn toàn với mẫu trong 'human_style_examples', hãy dùng đúng bản dịch mẫu đó.\n"
            "- Chỉ trả về DUY NHẤT một JSON object dạng {\"ID\": \"bản dịch\"}, không thêm văn bản ngoài JSON."
        )

        payload = {
            "glossary": matched_glossary,
            "human_style_examples": style_examples,
            "surrounding_lines": neighbor_context,
            "items": batch_items
        }

        def _req(m: str):
            res = self.client.models.generate_content(
                model=m,
                contents=json.dumps(payload, ensure_ascii=False),
                config=types.GenerateContentConfig(
                    system_instruction=sys_prompt,
                    temperature=0.1,
                    response_mime_type="application/json"
                )
            )
            return self._safe_parse_json(res.text)

        raw = self._call_with_retry(_req)
        if isinstance(raw, list):
            return {str(x["id"]): x["text"] for x in raw if "id" in x and "text" in x}
        return {str(k): str(v) for k, v in raw.items()}