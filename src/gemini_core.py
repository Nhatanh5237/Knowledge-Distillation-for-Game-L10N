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
    API_MIN_INTERVAL,
    FALLBACK_COOLDOWN_SECONDS,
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
# Lỗi quá tải/giới hạn tốc độ: kích hoạt cooldown tạm chuyển sang fallback_model
OVERLOAD_CODES = (429, 503)


def is_auth_error(exc: BaseException) -> bool:
    return getattr(exc, "code", None) in AUTH_ERROR_CODES


class GeminiTranslatorCore:
    """Có thể dùng chung 1 instance giữa nhiều luồng (client của SDK và các bộ đếm đều an toàn)."""

    def __init__(
        self,
        api_key: str = GEMINI_API_KEY,
        model: str = PRIMARY_MODEL,
        fallback_model: str = FALLBACK_MODEL,
        min_call_interval: float = API_MIN_INTERVAL,
        fallback_cooldown_seconds: float = FALLBACK_COOLDOWN_SECONDS,
    ):
        if not api_key:
            raise ValueError("Thiếu GEMINI_API_KEY trong file .env!")
        self.client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=120000)
        )
        self.model = model
        self.fallback_model = fallback_model
        self.min_call_interval = max(0.0, float(min_call_interval))
        self.fallback_cooldown_seconds = max(0.0, float(fallback_cooldown_seconds))

        self._lock = threading.Lock()
        self._thinking_cands = self._build_thinking_candidates()
        self._thinking_idx = 0
        self._next_pace_at = 0.0
        self._adaptive_interval = self.min_call_interval
        self._success_streak = 0
        self._primary_overload_streak = 0
        self._fallback_until = 0.0
        self._exhausted_daily_models: set = set()
        self._last_failed_model: str = model
        self._stats = {
            "calls": 0,
            "seconds": 0.0,
            "prompt_tokens": 0,
            "output_tokens": 0,
            "thought_tokens": 0,
            "retries": 0,
            "cooldown_switches": 0,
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

    # ------------------------------------------------------------------ pacing & cooldown
    @staticmethod
    def is_daily_quota_error(exc: BaseException) -> bool:
        msg = str(exc)
        return getattr(exc, "code", None) == 429 and (
            "PerDay" in msg or "FreeTier" in msg or "per day" in msg.lower()
        )

    @staticmethod
    def format_api_error(exc: BaseException, model_name: str = "") -> str:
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

    def _acquire_pace_slot(self) -> None:
        """Giãn nhịp động giữa các request từ nhiều luồng để hạn chế nổ 429 cùng lúc."""
        with self._lock:
            interval = self._adaptive_interval
            if interval <= 0 and self._next_pace_at <= time.monotonic():
                return
            now = time.monotonic()
            scheduled = max(now, self._next_pace_at)
            self._next_pace_at = scheduled + interval
            wait = scheduled - now
        if wait > 0:
            time.sleep(wait)

    def _choose_initial_model(self) -> str:
        with self._lock:
            if (
                self.model in self._exhausted_daily_models
                and self.fallback_model
                and self.fallback_model not in self._exhausted_daily_models
            ):
                return self.fallback_model
            if (
                self.fallback_model
                and self.fallback_model != self.model
                and time.monotonic() < self._fallback_until
            ):
                return self.fallback_model
            return self.model

    def _note_overload(self, used_model: str, code: Optional[int], exc: Optional[BaseException] = None) -> None:
        now = time.monotonic()
        with self._lock:
            if code == 429:
                if exc is not None and self.is_daily_quota_error(exc):
                    self._exhausted_daily_models.add(used_model)
                else:
                    # Adaptive RPM pacing: nới giãn nhịp khi dính 429 và đẩy lùi slot chung nếu có Retry-After
                    self._success_streak = 0
                    self._adaptive_interval = min(10.0, max(self.min_call_interval * 2.0, self._adaptive_interval * 1.5 + 0.5))
                    headers = getattr(getattr(exc, "response", None), "headers", None) if exc is not None else None
                    if headers is not None:
                        try:
                            ra = float(headers.get("retry-after"))
                            self._next_pace_at = max(self._next_pace_at, now + min(ra, 30.0))
                        except (TypeError, ValueError):
                            pass

            if code not in OVERLOAD_CODES or not self.fallback_model or self.fallback_model == self.model:
                return
            if used_model != self.model or self.fallback_cooldown_seconds <= 0:
                return
            self._primary_overload_streak += 1
            if self._primary_overload_streak >= 2:
                if now >= self._fallback_until:
                    self._stats["cooldown_switches"] += 1
                self._fallback_until = now + self.fallback_cooldown_seconds

    def _note_success(self, used_model: str) -> None:
        with self._lock:
            if self._adaptive_interval > self.min_call_interval:
                self._success_streak += 1
                if self._success_streak >= 4:
                    self._adaptive_interval = max(self.min_call_interval, round(self._adaptive_interval * 0.8, 3))
                    self._success_streak = 0
            if used_model == self.model:
                self._primary_overload_streak = 0
                self._fallback_until = 0.0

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

    def _call_with_retry(
        self,
        request_builder,
        max_retries: int = 5,
        alternate_models: bool = False,
        log_all_retries: bool = False,
        sleep_fn=None,
    ):
        delay = 5.0
        current_model = self._choose_initial_model()
        exhausted_models = set()
        _sleep = sleep_fn or time.sleep
        for attempt in range(max_retries):
            self._acquire_pace_slot()
            last_model = current_model
            try:
                result = request_builder(current_model)
                self._note_success(current_model)
                return result
            except (
                APIError,
                httpx.TransportError,   # gồm cả timeout, lỗi kết nối, lỗi giao thức
                json.JSONDecodeError,
            ) as e:
                code = getattr(e, "code", None)
                # Không thử lại nếu lỗi do API key hoặc tham số sai (400, 401, 403, 404)
                if code in NON_RETRYABLE_CODES:
                    raise
                if self.is_daily_quota_error(e):
                    exhausted_models.add(current_model)
                self._note_overload(current_model, code, e)
                if attempt >= max_retries - 1:
                    self._last_failed_model = last_model
                    raise

                other_model = self.fallback_model if current_model == self.model else self.model
                if alternate_models:
                    if other_model and other_model not in exhausted_models:
                        current_model = other_model
                    elif current_model in exhausted_models and other_model:
                        current_model = other_model
                elif self.fallback_model and current_model != self.fallback_model:
                    if code in OVERLOAD_CODES or attempt >= 1:
                        current_model = self.fallback_model

                if current_model in exhausted_models and all(
                    m in exhausted_models for m in (self.model, self.fallback_model) if m
                ):
                    self._last_failed_model = last_model
                    raise

                err_label = f"HTTP {code}" if code else type(e).__name__
                wait = self._retry_wait(e, delay)
                if log_all_retries or attempt >= 2:
                    prefix = "⚠️ Gemini API bận" if log_all_retries else "\n⚠️ API bận"
                    print(f"{prefix} ({err_label}), đang thử lại lần {attempt + 2}/{max_retries} sau {wait:.0f}s với [{current_model}]...")
                with self._lock:
                    self._stats["retries"] += 1
                _sleep(wait)
                delay = min(delay * 2, 40)

    def generate_json(
        self,
        contents: str,
        system_instruction: str,
        temperature: float = 0.1,
        max_retries: int = 4,
    ):
        """Gọi Gemini trả về JSON có retry, pacing và fallback model (dùng cho cả phân tích/benchmark)."""
        def _req(m: str):
            t0 = time.perf_counter()
            res = self.client.models.generate_content(
                model=m,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=temperature,
                    response_mime_type="application/json",
                ),
            )
            self._record(time.perf_counter() - t0, getattr(res, "usage_metadata", None))
            return self._safe_parse_json(res.text)

        return self._call_with_retry(_req, max_retries=max_retries)

    # ------------------------------------------------------------------ dịch
    def translate_batch(
        self,
        batch_items: List[Dict],
        style_examples: List[Dict[str, str]],
        matched_glossary: Dict[str, str],
        rules_text: str,
        neighbor_context: Optional[List[str]] = None,
        project_meta: Optional[Dict] = None,
        previous_translated: Optional[List[str]] = None,
        next_sources: Optional[List[str]] = None,
    ) -> Dict[str, str]:
        if not batch_items:
            return {}

        meta = project_meta or {}
        src_lang = meta.get("source_lang", "English")
        tgt_lang = meta.get("target_lang", "Vietnamese")
        genre_tone = meta.get("genre_and_tone", "Game localization")
        rules_block = rules_text.strip() if rules_text and rules_text.strip() else "Tuân thủ chuẩn xác ngữ nghĩa và văn phong tự nhiên."

        tuning = meta.get("_translation_tuning") if isinstance(meta.get("_translation_tuning"), dict) else {}
        long_prose_min_words = max(20, int(tuning.get("single_long_prose_min_words", 38)))

        if (
            len(batch_items) == 1
            and batch_items[0].get("cat") in {"Lore", "Dialogue"}
            and len(str(batch_items[0].get("text", "")).split()) >= long_prose_min_words
        ):
            return self._translate_single_long_prose(
                item=batch_items[0],
                style_examples=style_examples,
                matched_glossary=matched_glossary,
                rules_text=rules_block,
                src_lang=src_lang,
                tgt_lang=tgt_lang,
                genre_tone=genre_tone,
                previous_translated=previous_translated,
                next_sources=next_sources,
            )

        has_long_prose = any(
            it.get("cat") in {"Lore", "Dialogue"} and len(str(it.get("text", "")).split()) >= long_prose_min_words
            for it in batch_items
        )

        sys_prompt = (
            f"Bạn là chuyên gia bản địa hóa game cao cấp từ {src_lang} sang {tgt_lang}.\n"
            f"BỐI CẢNH DỰ ÁN: {genre_tone}\n\n"
            "QUY TRÌNH DỊCH 2 BƯỚC NỘI TẠI:\n"
            "1. ĐỌC HIỂU TOÀN MẠCH ĐOẠN VĂN: Nắm trọn ngữ nghĩa chuyên môn, cấu trúc ngữ cảnh, ý định người nói và sắc thái "
            "của từng câu/đoạn trước khi dịch; tuyệt đối KHÔNG bỏ sót ý, đảo ngược phủ định hay bịa thêm chi tiết không có trong bản gốc.\n"
            "2. DIỄN ĐẠT TIẾNG VIỆT SÁNG RÕ & CHỐNG DỊCH THÔ: Viết lại hoàn toàn tự nhiên theo tư duy tiếng Việt bản ngữ, "
            "ưu tiên cách diễn đạt mượt mà tương đương bản dịch LLM chất lượng cao:\n"
            "   - Chuyển cụm danh từ ghép dài, cấu trúc bị động hoặc điều kiện kỹ thuật thành mệnh đề tiếng Việt mạch lạc, tự nhiên (tránh ghép từ máy móc kiểu word-by-word).\n"
            "   - QUY TẮC VIẾT HOA THEO TỪNG DÒNG BẢN GỐC (CASE-MIRRORING): "
            "(1) Tiêu đề bên trong <title>...</title> BẮT BUỘC phải dịch sang tiếng Việt (chỉ giữ nguyên cặp thẻ vỏ <title></title> và tên riêng/mã hiệu bên trong nếu có; KHÔNG bao giờ bỏ nguyên cả cụm tiêu đề tiếng Anh), đồng thời phản chiếu đúng kiểu viết hoa của CHÍNH dòng tiếng Anh đó: "
            "nếu tiếng Anh viết hoa từng từ chính (Title Case) -> dịch Title Case tiếng Việt (chỉ từ nối ngắn như 'của', 'về', 'cho' viết thường); "
            "ngược lại, nếu tiếng Anh viết kiểu câu thường (Sentence Case, các danh từ/động từ chung phía sau viết thường) -> dịch kiểu câu bình thường (chỉ viết hoa chữ cái đầu tiên và tên riêng, TUYỆT ĐỐI KHÔNG tự ý viết hoa từng từ trong <title>); "
            "nếu tiếng Anh IN HOA TOÀN BỘ -> giữ IN HOA TOÀN BỘ; "
            "(2) Danh từ riêng, mã định danh/thương hiệu giữ nguyên chữ hoa gốc; các tên vật phẩm, kỹ năng, màn hình/hệ thống được VIẾT HOA chữ cái đầu giữa câu tiếng Anh khi dịch PHẢI viết hoa Title Case cả cụm danh từ tương ứng; "
            "(3) Các cụm mô tả/tính từ viết thường trong bản gốc thì viết thường tự nhiên giữa câu tiếng Việt.\n"
            "   - Nhất quán thuật ngữ nội đoạn: cùng một khái niệm trong cùng đoạn/tài liệu phải giữ thống nhất một cách dịch xuyên suốt.\n\n"
            f"QUY TẮC & HƯỚNG DẪN DỰ ÁN:\n{rules_block}\n\n"
            "RÀNG BUỘC KỸ THUẬT:\n"
            "- TỪ ĐIỂN (GLOSSARY): Nếu có 'glossary', bắt buộc dùng đúng 100% các cặp thuật ngữ đã quy định.\n"
            "- MẪU THAM KHẢO: Nếu có 'human_style_examples', tham khảo giọng văn (dùng nguyên bản nếu trùng khớp câu gốc); nếu không có hoặc câu mang ý mới, tự do diễn đạt tự nhiên nhất.\n"
            "- ĐỘ DÀI TỰ NHIÊN: Chất lượng, đúng nghĩa và sự tự nhiên quan trọng hơn độ giãn nở từ; dịch gọn gàng, đúng trọng tâm, không kéo dài hay cắt xén làm sai nghĩa.\n"
            "- BẢO TOÀN ĐỊNH DẠNG TUYỆT ĐỐI: Giữ nguyên vẹn mọi token [T0], [T1]..., thẻ cấu trúc (<title>, </title>, <page>, <b>, <i>) và ĐÚNG SỐ LƯỢNG + VỊ TRÍ các thẻ xuống dòng \\n; "
            "TUYỆT ĐỐI KHÔNG tự ý xóa bớt \\n, không biến \\n thành xuống dòng thật khác với gốc, và không tự thêm bất kỳ thẻ <...> mới nào.\n"
            "- ĐỊNH DẠNG ĐẦU RA: Chỉ trả về DUY NHẤT một JSON object hợp lệ dạng {\"ID\": \"bản dịch\"}, không kèm markdown hay giải thích."
        )

        # Chỉ đóng gói các trường thực sự có dữ liệu để tối ưu token và giảm nhiễu
        payload: Dict = {}
        if matched_glossary:
            payload["glossary"] = matched_glossary
        if style_examples:
            payload["human_style_examples"] = style_examples
        if previous_translated:
            payload["previous_translated_lines"] = previous_translated
        if next_sources:
            payload["next_source_lines"] = next_sources
        if neighbor_context and not (previous_translated or next_sources):
            payload["surrounding_lines"] = neighbor_context
        payload["items"] = batch_items
        payload_json = json.dumps(payload, ensure_ascii=False)

        prose_think = None
        if has_long_prose and THINKING_BUDGET == "" and THINKING_LEVEL in {"minimal", "low"}:
            try:
                prose_think = types.ThinkingConfig(thinking_level="MEDIUM")
            except Exception:
                prose_think = None

        def _req(m: str):
            use_prose_think = prose_think is not None
            while True:
                think = prose_think if use_prose_think else self._current_thinking()
                cfg_kwargs = dict(
                    system_instruction=sys_prompt,
                    temperature=0.25,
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
                    if (
                        use_prose_think
                        and getattr(e, "code", None) == 400
                        and "think" in str(e).lower()
                    ):
                        use_prose_think = False
                        continue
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

    def _translate_single_long_prose(
        self,
        item: Dict,
        style_examples: List[Dict[str, str]],
        matched_glossary: Dict[str, str],
        rules_text: str,
        src_lang: str,
        tgt_lang: str,
        genre_tone: str,
        previous_translated: Optional[List[str]] = None,
        next_sources: Optional[List[str]] = None,
    ) -> Dict[str, str]:
        """Dịch thuần văn bản (không bọc JSON) cho đoạn Lore/Dialogue dài để đạt độ mượt tương đương Google Dịch Nâng cao."""
        item_id = str(item["id"])
        src_raw = str(item.get("text", "")).strip()
        if not src_raw:
            return {}

        uses_escaped_nl = ("\\n" in src_raw and "\n" not in src_raw)
        has_trailing_nl = bool(re.search(r'(?:\\n|\n)[ \t]*$', str(item.get("text", ""))))
        clean_src = src_raw.replace("\\n", "\n") if uses_escaped_nl else src_raw

        ctx_sections = []
        if matched_glossary:
            g_lines = ", ".join(f"{k} = {v}" for k, v in matched_glossary.items())
            ctx_sections.append(f"TỪ ĐIỂN BẮT BUỘC: {g_lines}")
        if style_examples:
            ex_lines = "\n".join(
                f"- {ex.get('source', '')} => {ex.get('human_translation', '')}"
                for ex in style_examples[:3]
            )
            ctx_sections.append(f"MẪU GIỌNG VĂN THAM KHẢO:\n{ex_lines}")
        if previous_translated:
            ctx_sections.append("CÂU TRƯỚC ĐÓ:\n" + "\n".join(previous_translated[-2:]))
        if next_sources:
            ctx_sections.append("CÂU TIẾP THEO:\n" + "\n".join(next_sources[:1]))
        extra_ctx = ("\n\n" + "\n\n".join(ctx_sections)) if ctx_sections else ""

        sys_prompt = (
            f"Bạn là mô hình dịch thuật ngôn ngữ tự nhiên chuyên nghiệp từ {src_lang} sang {tgt_lang} (Bối cảnh: {genre_tone}).\n"
            "Hãy đọc toàn bộ đoạn văn trước khi dịch để hiểu đúng ngữ cảnh chuyên môn, cấu trúc kỹ thuật và giọng văn.\n"
            "NGUYÊN TẮC DỊCH:\n"
            "1. Hiểu chính xác nghĩa chuyên ngành theo ngữ cảnh toàn bài và giữ nhất quán một thuật ngữ xuyên suốt cả đoạn văn (không đổi qua lại giữa hai nghĩa khác nhau cho cùng một khái niệm).\n"
            "2. Diễn đạt tiếng Việt mượt mà, sáng rõ theo tư duy bản ngữ (tránh dịch thụ động hay cụm danh từ cứng nhắc; chuyển thông số/điều kiện thành mệnh đề tự nhiên).\n"
            "3. QUY TẮC VIẾT HOA THEO TỪNG DÒNG BẢN GỐC (CASE-MIRRORING): "
            "(a) Bên trong <title>...</title>, BẮT BUỘC phải dịch phần văn bản tiêu đề sang tiếng Việt (chỉ giữ nguyên cặp thẻ <title></title> và tên riêng/mã hiệu bên trong nếu có; TUYỆT ĐỐI KHÔNG giữ nguyên cả tiêu đề tiếng Anh), đồng thời phản chiếu đúng kiểu chữ của chính dòng tiếng Anh đó: chỉ viết hoa Title Case khi tiêu đề gốc viết Title Case; nếu tiêu đề gốc viết kiểu câu thường (Sentence Case, các danh từ/động từ phía sau viết thường) thì chỉ viết hoa chữ cái đầu tiên và tên riêng, TUYỆT ĐỐI KHÔNG tự ý viết hoa từng chữ giữa tiêu đề; "
            "(b) Nếu tên vật phẩm, kỹ năng, màn hình hay định danh riêng trong bản gốc được VIẾT HOA giữa câu thì giữ nguyên mã/tên riêng gốc hoặc dịch sang cụm Title Case tương ứng; từ viết thường trong tiếng Anh thì viết thường giữa câu.\n"
            "4. Giữ nguyên vẹn mọi token [T0], [T1]..., thẻ cấu trúc (<title>, </title>, <page>, <b>, <i>) và giữ CHÍNH XÁC số lượng + vị trí các dòng xuống dòng (\\n); "
            "TUYỆT ĐỐI KHÔNG gộp dòng làm mất ngắt dòng và KHÔNG tự ý thêm bất kỳ thẻ <...> mới nào.\n"
            "5. Chỉ trả về DUY NHẤT văn bản tiếng Việt đã dịch, không bọc JSON, không markdown block, không giải thích.\n\n"
            f"HƯỚNG DẪN VĂN PHONG DỰ ÁN:\n{rules_text}{extra_ctx}"
        )

        prose_think = None
        if THINKING_BUDGET == "" and THINKING_LEVEL in {"minimal", "low"}:
            try:
                prose_think = types.ThinkingConfig(thinking_level="MEDIUM")
            except Exception:
                prose_think = None

        def _req(m: str):
            use_prose_think = prose_think is not None
            while True:
                think = prose_think if use_prose_think else self._current_thinking()
                cfg_kwargs = dict(
                    system_instruction=sys_prompt,
                    temperature=0.2,
                    response_mime_type="text/plain",
                )
                if think is not None:
                    cfg_kwargs["thinking_config"] = think
                t0 = time.perf_counter()
                try:
                    res = self.client.models.generate_content(
                        model=m,
                        contents=clean_src,
                        config=types.GenerateContentConfig(**cfg_kwargs),
                    )
                except APIError as e:
                    if use_prose_think and getattr(e, "code", None) == 400 and "think" in str(e).lower():
                        use_prose_think = False
                        continue
                    if (
                        think is not None
                        and getattr(e, "code", None) == 400
                        and "think" in str(e).lower()
                        and self._drop_thinking(think)
                    ):
                        continue
                    raise
                self._record(time.perf_counter() - t0, getattr(res, "usage_metadata", None))
                return (res.text or "").strip()

        translated = self._call_with_retry(_req)
        if translated.startswith("```"):
            translated = re.sub(r'^```[a-zA-Z0-9_-]*\s*', '', translated)
            translated = re.sub(r'\s*```$', '', translated).strip()
        if uses_escaped_nl:
            translated = translated.replace("\r\n", "\n").replace("\n", "\\n")
            if has_trailing_nl and not re.search(r'\\n[ \t]*$', translated):
                translated = f"{translated.rstrip()} \\n"
        elif has_trailing_nl and not translated.endswith("\n"):
            translated = f"{translated.rstrip()}\n"
        return {item_id: translated} if translated else {}

    def repair_batch(
        self,
        repair_items: List[Dict],
        matched_glossary: Dict[str, str],
        rules_text: str,
        project_meta: Optional[Dict] = None,
    ) -> Dict[str, str]:
        """Hiệu đính lại các dòng bị gắn cờ lỗi QA (sai glossary, sót tiếng Anh, rớt tag, UI dài dòng)."""
        if not repair_items:
            return {}

        meta = project_meta or {}
        src_lang = meta.get("source_lang", "English")
        tgt_lang = meta.get("target_lang", "Vietnamese")
        rules_block = rules_text.strip() if rules_text and rules_text.strip() else ""

        sys_prompt = (
            f"Bạn là chuyên gia hiệu đính bản địa hóa game {src_lang} → {tgt_lang}.\n"
            "Các câu dưới đây đã có bản dịch nháp ('draft') nhưng bị phát hiện lỗi cụ thể trong 'issues'.\n"
            "NHIỆM VỤ: Sửa triệt để các lỗi trong 'issues' để tạo bản dịch tự nhiên, chuẩn xác và súc tích:\n"
            "- Nếu thiếu glossary -> bắt buộc dùng đúng cặp thuật ngữ trong 'glossary'.\n"
            "- Nếu sót tiếng Anh hoặc chưa dịch nội dung bên trong <title>...</title> -> BẮT BUỘC dịch phần chữ bên trong sang tiếng Việt tự nhiên (chỉ giữ cặp thẻ <title></title> và mã/tên riêng đặc thù).\n"
            "- Nếu lỗi viết hoa <title> hoặc tên riêng -> phản chiếu đúng kiểu của 'source': Title Case nếu 'source' trong <title> viết hoa từng từ; ngược lại hạ về Sentence Case (chỉ viết hoa chữ đầu và tên riêng) nếu <title> trong 'source' viết kiểu câu thường.\n"
            "- Nếu UI quá dài -> rút gọn súc tích, vừa khung hiển thị, không thêm dấu chấm cuối nhãn UI.\n"
            "- Nếu lệch số lượng thẻ \\n hoặc <...> -> khôi phục ĐÚNG số lượng + vị trí \\n và các thẻ gốc theo 'source'; xóa sạch mọi thẻ <...> dư thừa.\n"
            "Chỉ trả về DUY NHẤT JSON object {\"ID\": \"bản dịch đã sửa\"}."
        )
        if rules_block:
            sys_prompt += f"\n\nQUY TẮC DỰ ÁN:\n{rules_block}"

        payload: Dict = {"items_to_repair": repair_items}
        if matched_glossary:
            payload["glossary"] = matched_glossary

        def _req(m: str):
            while True:
                think = self._current_thinking()
                cfg_kwargs = dict(
                    system_instruction=sys_prompt,
                    temperature=0.1,
                    response_mime_type="application/json",
                )
                if think is not None:
                    cfg_kwargs["thinking_config"] = think
                t0 = time.perf_counter()
                try:
                    res = self.client.models.generate_content(
                        model=m,
                        contents=json.dumps(payload, ensure_ascii=False),
                        config=types.GenerateContentConfig(**cfg_kwargs),
                    )
                except APIError as e:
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

        raw = self._call_with_retry(_req, max_retries=3)
        if isinstance(raw, list):
            return {str(x["id"]): str(x["text"]) for x in raw if isinstance(x, dict) and "id" in x and "text" in x}
        if isinstance(raw, dict):
            return {str(k): str(v) for k, v in raw.items() if v is not None}
        return {}
