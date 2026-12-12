import json
import random
import re
import threading
import time
import httpx
from typing import Dict, List, Optional
from google import genai
from google.genai import types
from google.genai.errors import APIError
from src.config import (
    FALLBACK_MODEL,
    GEMINI_API_KEY,
    PRIMARY_MODEL,
    THINKING_BUDGET,
    THINKING_LEVEL,
)

# Lỗi do key/tham số sai: thử lại cũng vô ích nên bỏ qua vòng retry
NON_RETRYABLE_CODES = (400, 401, 403, 404)
# Lỗi xác thực/phân quyền: toàn bộ lần chạy sẽ hỏng, pipeline nên dừng ngay
AUTH_ERROR_CODES = (401, 403)


def is_auth_error(exc: BaseException) -> bool:
    return getattr(exc, "code", None) in AUTH_ERROR_CODES


class GeminiTranslatorCore:
    """Có thể dùng chung 1 instance giữa nhiều luồng (client của SDK và các bộ đếm đều an toàn)."""

    def __init__(self, api_key: str = GEMINI_API_KEY, model: str = PRIMARY_MODEL):
        if not api_key:
            raise ValueError("Thiếu GEMINI_API_KEY trong file .env!")
        self.client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=120000)
        )
        self.model = model
        self.fallback_model = FALLBACK_MODEL

        self._lock = threading.Lock()
        self._thinking_cands = self._build_thinking_candidates()
        self._thinking_idx = 0
        self._stats = {
            "calls": 0,
            "seconds": 0.0,
            "prompt_tokens": 0,
            "output_tokens": 0,
            "thought_tokens": 0,
            "retries": 0,
        }

    # ------------------------------------------------------------------ thinking
    @staticmethod
    def _build_thinking_candidates() -> list:
        """Danh sách cấu hình thinking theo thứ tự ưu tiên; phần tử cuối luôn là None (mặc định của model)."""
        cands: list = []

        def _add(**kwargs):
            try:
                cands.append(types.ThinkingConfig(**kwargs))
            except Exception:
                pass  # phiên bản SDK không hỗ trợ tham số này -> bỏ qua ứng viên

        if THINKING_BUDGET != "":
            try:
                _add(thinking_budget=int(THINKING_BUDGET))
            except ValueError:
                pass
        elif THINKING_LEVEL:
            _add(thinking_level=THINKING_LEVEL.upper())
            _add(thinking_budget=0)
        cands.append(None)
        return cands

    def _current_thinking(self):
        with self._lock:
            return self._thinking_cands[self._thinking_idx]

    def _drop_thinking(self, failed_cfg) -> bool:
        """Chuyển sang cấu hình thinking kế tiếp khi API từ chối. Trả về True nếu còn thứ để thử."""
        with self._lock:
            cur = self._thinking_cands[self._thinking_idx]
            if cur is not failed_cfg:
                return True  # luồng khác đã hạ cấp rồi, chỉ cần thử lại với cấu hình mới
            if self._thinking_idx >= len(self._thinking_cands) - 1:
                return False
            self._thinking_idx += 1
            nxt = self._thinking_cands[self._thinking_idx]
        print(f"⚠️ Model không nhận cấu hình thinking, chuyển sang: {nxt if nxt is not None else 'mặc định của model'}")
        return True

    # ------------------------------------------------------------------ thống kê
    def _record(self, seconds: float, usage) -> None:
        with self._lock:
            self._stats["calls"] += 1
            self._stats["seconds"] += seconds
            if usage is not None:
                self._stats["prompt_tokens"] += int(getattr(usage, "prompt_token_count", 0) or 0)
                self._stats["output_tokens"] += int(getattr(usage, "candidates_token_count", 0) or 0)
                self._stats["thought_tokens"] += int(getattr(usage, "thoughts_token_count", 0) or 0)

    def get_stats(self) -> Dict:
        with self._lock:
            s = dict(self._stats)
        s["seconds"] = round(s["seconds"], 1)
        s["avg_seconds_per_call"] = round(s["seconds"] / s["calls"], 2) if s["calls"] else 0.0
        return s

    # ------------------------------------------------------------------ parse & retry
    def _safe_parse_json(self, raw_text: Optional[str]):
        if not raw_text:
            raise json.JSONDecodeError("Phản hồi rỗng từ Gemini API", "", 0)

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

    @staticmethod
    def _retry_wait(exc: BaseException, delay: float) -> float:
        """Thời gian chờ có jitter (tránh các luồng cùng thử lại một lúc); tôn trọng Retry-After nếu server gửi."""
        wait = delay * (0.5 + random.random())
        headers = getattr(getattr(exc, "response", None), "headers", None)
        if headers is not None:
            try:
                retry_after = float(headers.get("retry-after"))
                wait = max(wait, min(retry_after, 60.0))
            except (TypeError, ValueError):
                pass
        return wait

    def _call_with_retry(self, request_builder, max_retries: int = 5):
        delay = 5.0
        current_model = self.model
        for attempt in range(max_retries):
            try:
                return request_builder(current_model)
            except (
                APIError,
                httpx.TransportError,   # gồm cả timeout, lỗi kết nối, lỗi giao thức
                json.JSONDecodeError,
            ) as e:
                code = getattr(e, "code", None)
                # Không thử lại nếu lỗi do API key hoặc tham số sai (400, 401, 403, 404)
                if code in NON_RETRYABLE_CODES:
                    raise
                if attempt >= max_retries - 1:
                    raise

                if attempt >= 1 and self.fallback_model and current_model != self.fallback_model:
                    current_model = self.fallback_model
                err_label = f"HTTP {code}" if code else type(e).__name__
                wait = self._retry_wait(e, delay)
                # Ẩn bớt log retry ở 2 lần thử đầu để tập trung hiển thị tiến độ lô; chỉ cảnh báo từ lần 3
                if attempt >= 2:
                    print(f"\n⚠️ API bận ({err_label}), đang thử lại lần {attempt + 2}/{max_retries} sau {wait:.0f}s với [{current_model}]...")
                with self._lock:
                    self._stats["retries"] += 1
                time.sleep(wait)
                delay = min(delay * 2, 40)

    # ------------------------------------------------------------------ dịch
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
            "1. NỀN TẢNG CHÍNH XÁC: Dịch sát nghĩa, đúng ngữ pháp, giữ nguyên trật tự mệnh đề, "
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
        payload_json = json.dumps(payload, ensure_ascii=False)

        def _req(m: str):
            while True:
                think = self._current_thinking()
                cfg_kwargs = dict(
                    system_instruction=sys_prompt,
                    temperature=0.15,
                    response_mime_type="application/json",
                )
                if think is not None:
                    cfg_kwargs["thinking_config"] = think
                t0 = time.perf_counter()
                try:
                    res = self.client.models.generate_content(
                        model=m,
                        contents=payload_json,
                        config=types.GenerateContentConfig(**cfg_kwargs),
                    )
                except APIError as e:
                    # Model không hỗ trợ cấu hình thinking này -> hạ cấp rồi gọi lại ngay, không tính vào số lần retry
                    if (
                        think is not None
                        and getattr(e, "code", None) == 400
                        and "think" in str(e).lower()
                        and self._drop_thinking(think)
                    ):
                        continue
                    raise
                self._record(time.perf_counter() - t0, getattr(res, "usage_metadata", None))
                return self._safe_parse_json(res.text)

        raw = self._call_with_retry(_req)
        if isinstance(raw, list):
            return {str(x["id"]): str(x["text"]) for x in raw if isinstance(x, dict) and "id" in x and "text" in x}
        if isinstance(raw, dict):
            return {str(k): str(v) for k, v in raw.items() if v is not None}
        return {}