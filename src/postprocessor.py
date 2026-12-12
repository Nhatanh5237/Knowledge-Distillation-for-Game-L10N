import re
import pandas as pd
from typing import Dict, List, Tuple
from rapidfuzz import fuzz

from src.preprocessor import UniversalTextPreprocessor


class TextPostprocessor:
    _TOKEN_RE = re.compile(r'\[T\d+\]')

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

    def evaluate_alignment(
        self,
        df: pd.DataFrame,
        human_col: str = "TIẾNG VIỆT",
        machine_col: str = "DỊCH MÁY",
        preprocessor: UniversalTextPreprocessor = None
    ) -> Dict[str, float]:
        """So sánh nhanh bằng RapidFuzz (C++), tách riêng nhóm UI ngắn (<5 từ) và Lore dài (>=5 từ)."""
        if machine_col not in df.columns or human_col not in df.columns:
            return {}

        prep = preprocessor or UniversalTextPreprocessor()
        compared, exact_matches, total_similarity = 0, 0, 0.0
        ui_compared, ui_exact, ui_sim = 0, 0, 0.0
        lore_compared, lore_exact, lore_sim = 0, 0, 0.0

        for _, row in df.iterrows():
            vi_human = str(row.get(human_col, "")).strip()
            vi_machine = str(row.get(machine_col, "")).strip()

            if vi_human and vi_human.lower() != "nan" and vi_machine and vi_machine.lower() != "nan":
                sim = fuzz.ratio(vi_human, vi_machine) / 100.0
                is_exact = (vi_human == vi_machine)

                compared += 1
                total_similarity += sim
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
                "compared_lines": 0, "exact_matches": 0, "exact_match_rate": 0.0, "avg_similarity": 0.0,
                "ui_lines": 0, "ui_exact_rate": 0.0, "ui_similarity": 0.0,
                "lore_lines": 0, "lore_exact_rate": 0.0, "lore_similarity": 0.0
            }

        return {
            "compared_lines": compared,
            "exact_matches": exact_matches,
            "exact_match_rate": round((exact_matches / compared) * 100, 2),
            "avg_similarity": round((total_similarity / compared) * 100, 2),
            "ui_lines": ui_compared,
            "ui_exact_rate": round((ui_exact / ui_compared) * 100, 2) if ui_compared else 0.0,
            "ui_similarity": round((ui_sim / ui_compared) * 100, 2) if ui_compared else 0.0,
            "lore_lines": lore_compared,
            "lore_exact_rate": round((lore_exact / lore_compared) * 100, 2) if lore_compared else 0.0,
            "lore_similarity": round((lore_sim / lore_compared) * 100, 2) if lore_compared else 0.0
        }
