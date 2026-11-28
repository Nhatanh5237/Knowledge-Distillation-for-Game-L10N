import os
import re
import json
import glob
import hashlib
import pandas as pd
from typing import Dict, List, Tuple, Optional
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class MultiGameMemoryLearner:
    def __init__(self, global_config_dir: str, game_config_dir: str):
        self.global_config_dir = global_config_dir
        self.game_config_dir = game_config_dir
        self.glossary: Dict[str, str] = {}
        self.rules_text: str = ""
        self.glossary_pattern = None
        self.glossary_lower_map = {}

        # Cache TF-IDF Vectorizer trên RAM để truy xuất tức thì (0 API call)
        self._cached_hash: Optional[str] = None
        self._vectorizer: Optional[TfidfVectorizer] = None
        self._tfidf_matrix = None
        self._bank_lengths: List[int] = []

        self.reload_configs()

    def reload_configs(self):
        self.glossary = {}
        for folder in [self.global_config_dir, self.game_config_dir]:
            for json_file in sorted(glob.glob(os.path.join(folder, "*.json"))):
                fname = os.path.basename(json_file)
                # Bỏ qua mọi file gợi ý tự động, chỉ nạp từ điển thủ công (glossary.json)
                if (
                    fname in {"tags.json", "project.json", "glossary_suggested.json"}
                    or fname.endswith("_knowledge_full.json")
                ):
                    continue
                with open(json_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    if isinstance(data, dict):
                        self.glossary.update(data)

        rules_parts = []
        for folder in [self.global_config_dir, self.game_config_dir]:
            for rule_file in sorted(
                glob.glob(os.path.join(folder, "*.md")) +
                glob.glob(os.path.join(folder, "*.txt"))
            ):
                with open(rule_file, "r", encoding="utf-8") as f:
                    content = f.read().strip()
                    if content:
                        rules_parts.append(content)
        self.rules_text = "\n\n".join(rules_parts)

        self.glossary_lower_map = {k.lower(): (k, v) for k, v in self.glossary.items()}
        if self.glossary:
            sorted_terms = sorted(self.glossary.keys(), key=len, reverse=True)
            escaped = [re.escape(t) for t in sorted_terms]
            self.glossary_pattern = re.compile(r'\b(' + '|'.join(escaped) + r')\b', re.IGNORECASE)
        else:
            self.glossary_pattern = None

    def get_matched_glossary(self, texts: List[str]) -> Dict[str, str]:
        if not self.glossary_pattern:
            return {}
        matched = {}
        combined = " ".join(texts)
        for match in self.glossary_pattern.finditer(combined):
            k_low = match.group(0).lower()
            if k_low in self.glossary_lower_map:
                orig_en, orig_vi = self.glossary_lower_map[k_low]
                matched[orig_en] = orig_vi
        return matched

    def build_memory_bank(self, df: pd.DataFrame, src_col: str, tgt_col: str) -> List[Tuple[str, str, set]]:
        bank = []
        for _, row in df.iterrows():
            en = str(row.get(src_col, "")).strip()
            vi = str(row.get(tgt_col, "")).strip()
            if en and vi and vi.lower() != "nan":
                tokens = set(re.findall(r'\w+', en.lower()))
                bank.append((en, vi, tokens))
        return bank

    def _ensure_tfidf_index(self, memory_bank: List[Tuple[str, str, set]]):
        mem_texts = [m[0] for m in memory_bank]
        bank_hash = hashlib.md5("\n".join(mem_texts).encode("utf-8")).hexdigest()[:12]

        if self._cached_hash == bank_hash and self._tfidf_matrix is not None:
            return

        self._vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            lowercase=True
        )
        self._tfidf_matrix = self._vectorizer.fit_transform(mem_texts)
        self._bank_lengths = [max(1, len(t.split())) for t in mem_texts]
        self._cached_hash = bank_hash

    def retrieve_style_examples(
        self,
        batch_en_texts: List[str],
        memory_bank: List[Tuple[str, str, set]],
        top_k: int = 12,
        client=None  # Giữ tham số tương thích ngược, không gọi API
    ) -> List[Dict[str, str]]:
        """Truy xuất Top-K câu mẫu bằng TF-IDF Cosine Similarity + Length Alignment trên CPU."""
        if not memory_bank:
            return []

        self._ensure_tfidf_index(memory_bank)
        query_text = " ".join(batch_en_texts)
        avg_query_len = max(1.0, sum(len(t.split()) for t in batch_en_texts) / len(batch_en_texts))

        q_vec = self._vectorizer.transform([query_text])
        sims = cosine_similarity(q_vec, self._tfidf_matrix).flatten()

        scored = []
        for idx, sim in enumerate(sims):
            if sim <= 0.05:
                continue
            mem_len = self._bank_lengths[idx]
            len_ratio = min(avg_query_len, mem_len) / max(avg_query_len, mem_len)
            final_score = 0.80 * float(sim) + 0.20 * len_ratio
            scored.append((final_score, memory_bank[idx][0], memory_bank[idx][1]))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [{"source": en, "human_translation": vi} for _, en, vi in scored[:top_k]]