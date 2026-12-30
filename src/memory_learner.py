import glob
import hashlib
import json
import os
import re
import threading
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.preprocessor import UniversalTextPreprocessor


class MultiGameMemoryLearner:
    _DEFAULT_RULE_STUB_RE = re.compile(r'^#\s*Quy tắc dịch cho dự án:[^\n]*$')

    def __init__(
        self,
        global_config_dir: str,
        game_config_dir: str,
        pack_config_dir: Optional[str] = None,
        preprocessor: Optional[UniversalTextPreprocessor] = None,
    ):
        self.global_config_dir = global_config_dir
        self.game_config_dir = game_config_dir
        self.pack_config_dir = pack_config_dir
        self.preprocessor = preprocessor or UniversalTextPreprocessor()
        self.glossary: Dict[str, str] = {}
        self.rules_text: str = ""
        self.glossary_pattern = None
        self.glossary_lower_map = {}

        # Cache TF-IDF Vectorizer (Word + Char-WB) trên RAM để truy xuất tức thì (0 API call)
        self._cached_hash: Optional[str] = None
        self._vectorizer: Optional[TfidfVectorizer] = None
        self._char_vectorizer: Optional[TfidfVectorizer] = None
        self._tfidf_matrix = None
        self._char_matrix = None
        self._bank_lengths: List[int] = []
        self._bank_size_stats: List[Tuple[int, int, int, int]] = []
        self._cached_bank: Optional[list] = None
        self._cached_len: int = -1
        self._index_lock = threading.Lock()

        self.reload_configs()

    def _ordered_config_dirs(self) -> List[str]:
        """Thứ tự ưu tiên: global -> knowledge_pack (nếu có) -> game_config_dir (thủ công thắng sau cùng)."""
        dirs: List[str] = []
        seen = set()
        for folder in [self.global_config_dir, self.pack_config_dir, self.game_config_dir]:
            if not folder:
                continue
            norm = os.path.abspath(folder)
            if norm not in seen and os.path.isdir(norm):
                seen.add(norm)
                dirs.append(norm)
        return dirs

    @staticmethod
    def _plural_possessive_aliases(term: str) -> List[str]:
        """Sinh biến thể số nhiều / sở hữu cách cơ bản cho thuật ngữ ASCII (dạng -s, -es, -ies, 's)."""
        clean = term.strip()
        if len(clean) < 3 or not clean.isascii() or not clean[-1].isalpha():
            return []
        low = clean.lower()
        aliases = [f"{low}'s", f"{low}’s"]
        if low.endswith(("s", "x", "z", "ch", "sh")):
            aliases.append(f"{low}es")
        elif len(low) >= 4 and low.endswith("y") and low[-2] not in "aeiou":
            aliases.append(f"{low[:-1]}ies")
            aliases.append(f"{low}s")
        else:
            aliases.append(f"{low}s")
        return aliases

    def reload_configs(self):
        self.glossary = {}
        config_dirs = self._ordered_config_dirs()

        for folder in config_dirs:
            for json_file in sorted(glob.glob(os.path.join(folder, "*.json"))):
                fname = os.path.basename(json_file)
                # Bỏ qua mọi file cấu hình/gợi ý tự động, chỉ nạp từ điển thủ công (glossary.json)
                if (
                    fname in {"tags.json", "project.json", "glossary_suggested.json", "pack_config.json"}
                    or fname.endswith("_knowledge_full.json")
                ):
                    continue
                with open(json_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    if isinstance(data, dict):
                        for k, v in data.items():
                            k_str = str(k).strip()
                            v_str = str(v).strip()
                            if k_str and v_str:
                                self.glossary[k_str] = v_str

        rules_parts = []
        for folder in config_dirs:
            for rule_file in sorted(
                glob.glob(os.path.join(folder, "*.md")) +
                glob.glob(os.path.join(folder, "*.txt"))
            ):
                with open(rule_file, "r", encoding="utf-8") as f:
                    content = f.read().strip()
                    if not content or self._DEFAULT_RULE_STUB_RE.match(content):
                        continue
                    rules_parts.append(content)
        self.rules_text = "\n\n".join(rules_parts)

        self.glossary_lower_map = {k.lower(): (k, v) for k, v in self.glossary.items()}
        if self.glossary:
            for orig_en, orig_vi in list(self.glossary.items()):
                for alias in self._plural_possessive_aliases(orig_en):
                    self.glossary_lower_map.setdefault(alias, (orig_en, orig_vi))

            sorted_terms = sorted(self.glossary_lower_map.keys(), key=len, reverse=True)
            escaped = [re.escape(t) for t in sorted_terms]
            self.glossary_pattern = re.compile(r'(?<!\w)(' + '|'.join(escaped) + r')(?!\w)', re.IGNORECASE)
        else:
            self.glossary_pattern = None

    def get_matched_glossary(self, texts: List[str]) -> Dict[str, str]:
        if not self.glossary_pattern:
            return {}
        matched = {}
        combined = " ".join(str(t) for t in texts if t)
        for match in self.glossary_pattern.finditer(combined):
            k_low = match.group(0).lower()
            if k_low in self.glossary_lower_map:
                orig_en, orig_vi = self.glossary_lower_map[k_low]
                matched[orig_en] = orig_vi
        return matched

    def build_memory_bank(self, df: pd.DataFrame, src_col: str, tgt_col: str) -> List[Tuple[str, str, set]]:
        bank = []
        if src_col not in df.columns or tgt_col not in df.columns:
            return bank
        for en_raw, vi_raw in zip(df[src_col].tolist(), df[tgt_col].tolist()):
            en = str(en_raw).strip()
            vi = str(vi_raw).strip()
            if en and en.lower() != "nan" and vi and vi.lower() != "nan":
                tokens = set(re.findall(r'\w+', en.lower()))
                bank.append((en, vi, tokens))
        return bank

    def _clean_for_tfidf(self, text: str) -> str:
        """Loại bỏ thẻ tag trước khi tính TF-IDF để không bị khớp nhầm theo tên thẻ định dạng."""
        stripped = self.preprocessor.strip_tags(text)
        return stripped if stripped else str(text).strip()

    def _ensure_tfidf_index(self, memory_bank: List[Tuple[str, str, set]]):
        if not memory_bank:
            return
        if self._cached_bank is memory_bank and self._cached_len == len(memory_bank) and self._tfidf_matrix is not None:
            return

        with self._index_lock:
            if self._cached_bank is memory_bank and self._cached_len == len(memory_bank) and self._tfidf_matrix is not None:
                return

            mem_texts = [self._clean_for_tfidf(m[0]) for m in memory_bank]
            bank_hash = hashlib.md5("\n".join(mem_texts).encode("utf-8")).hexdigest()[:12]

            if not (self._cached_hash == bank_hash and self._tfidf_matrix is not None):
                word_vec = TfidfVectorizer(
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                    lowercase=True,
                )
                char_vec = TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    sublinear_tf=True,
                    lowercase=True,
                )
                try:
                    self._tfidf_matrix = word_vec.fit_transform(mem_texts)
                    self._char_matrix = char_vec.fit_transform(mem_texts)
                    self._vectorizer = word_vec
                    self._char_vectorizer = char_vec
                except ValueError:
                    self._tfidf_matrix = None
                    self._char_matrix = None
                    self._vectorizer = None
                    self._char_vectorizer = None
                self._bank_lengths = [max(1, len(t.split())) for t in mem_texts]
                self._bank_size_stats = [
                    (
                        len(str(m[0])),
                        len(str(m[1])),
                        self.preprocessor.count_words(str(m[0])),
                        self.preprocessor.count_words(str(m[1])),
                    )
                    for m in memory_bank
                ]
                self._cached_hash = bank_hash

            self._cached_bank = memory_bank
            self._cached_len = len(memory_bank)

    def retrieve_style_examples(
        self,
        batch_en_texts: List[str],
        memory_bank: List[Tuple[str, str, set]],
        top_k: int = 5,
        min_sim: float = 0.18,
        exclude_sources: Optional[set] = None,
        max_example_words: int = 400,
        max_example_chars: int = 2000,
        client=None  # Giữ tham số tương thích ngược, không gọi API
    ) -> List[Dict[str, str]]:
        """
        Truy xuất tối đa Top-K câu mẫu thực sự liên quan bằng Hybrid TF-IDF (Word 1-2 gram + Char 3-5 gram),
        loại bỏ câu vượt quá max_example_words (400 từ) hoặc max_example_chars (2000 ký tự),
        và tôn trọng ngưỡng min_sim + exclude_sources.
        """
        if not memory_bank or not batch_en_texts or top_k <= 0:
            return []

        excluded_set = {str(s).strip() for s in (exclude_sources or set()) if str(s).strip()}

        unique_queries = list(dict.fromkeys(
            self._clean_for_tfidf(t) for t in batch_en_texts if str(t).strip()
        ))
        unique_queries = [q for q in unique_queries if q]
        if not unique_queries:
            return []

        self._ensure_tfidf_index(memory_bank)
        if self._tfidf_matrix is None or self._vectorizer is None or self._char_vectorizer is None:
            return []
        q_word = self._vectorizer.transform(unique_queries)
        q_char = self._char_vectorizer.transform(unique_queries)
        word_sim_mat = cosine_similarity(q_word, self._tfidf_matrix)
        char_sim_mat = cosine_similarity(q_char, self._char_matrix)
        sim_matrix = 0.70 * word_sim_mat + 0.30 * char_sim_mat

        per_query_ranked: List[List[Tuple[float, int]]] = []
        best_global_scores: Dict[int, float] = {}

        for q_idx, q_text in enumerate(unique_queries):
            q_len = max(1, len(q_text.split()))
            sims = sim_matrix[q_idx]
            cand_indices = np.flatnonzero(sims >= min_sim)
            if cand_indices.size == 0:
                per_query_ranked.append([])
                continue
            max_scan = max(800, top_k * 20 + len(excluded_set))
            if cand_indices.size > max_scan:
                top_part = np.argpartition(sims[cand_indices], -max_scan)[-max_scan:]
                cand_indices = cand_indices[top_part]

            candidates = []
            for mem_idx_np in cand_indices:
                mem_idx = int(mem_idx_np)
                if excluded_set and str(memory_bank[mem_idx][0]).strip() in excluded_set:
                    continue
                if mem_idx < len(self._bank_size_stats):
                    en_c, vi_c, en_w, vi_w = self._bank_size_stats[mem_idx]
                    if (max_example_words > 0 and (en_w > max_example_words or vi_w > max_example_words)) or (
                        max_example_chars > 0 and (en_c > max_example_chars or vi_c > max_example_chars)
                    ):
                        continue
                sim_val = float(sims[mem_idx])
                mem_len = self._bank_lengths[mem_idx]
                # Tránh kéo các nhãn UI ngắn làm nhiễu câu văn bản/hội thoại dài
                if q_len >= 15 and mem_len <= 5 and sim_val < 0.70:
                    continue
                len_ratio = min(q_len, mem_len) / max(q_len, mem_len)
                score = 0.80 * sim_val + 0.20 * len_ratio
                candidates.append((score, mem_idx))
                if mem_idx not in best_global_scores or score > best_global_scores[mem_idx]:
                    best_global_scores[mem_idx] = score
            candidates.sort(key=lambda x: x[0], reverse=True)
            per_query_ranked.append(candidates)

        selected_indices: List[int] = []
        seen_en = set()

        depth = 0
        while len(selected_indices) < top_k:
            progressed = False
            for ranked in per_query_ranked:
                while depth < len(ranked):
                    _, mem_idx = ranked[depth]
                    en_val = memory_bank[mem_idx][0]
                    if en_val not in seen_en:
                        seen_en.add(en_val)
                        selected_indices.append(mem_idx)
                        progressed = True
                        break
                    depth += 1
                if len(selected_indices) >= top_k:
                    break
            if not progressed:
                break
            depth += 1

        if len(selected_indices) < top_k and best_global_scores:
            for mem_idx, _ in sorted(best_global_scores.items(), key=lambda x: x[1], reverse=True):
                en_val = memory_bank[mem_idx][0]
                if en_val not in seen_en:
                    seen_en.add(en_val)
                    selected_indices.append(mem_idx)
                    if len(selected_indices) >= top_k:
                        break

        return [
            {"source": memory_bank[idx][0], "human_translation": memory_bank[idx][1]}
            for idx in selected_indices[:top_k]
        ]
