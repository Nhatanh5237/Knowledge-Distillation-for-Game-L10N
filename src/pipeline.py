import glob
import json
import os
import queue
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional

import pandas as pd
from rapidfuzz import fuzz

from src.config import (
    BASE_DIR,
    CHECKPOINT_EVERY_SECONDS,
    MAX_LINES_PER_BATCH,
    MAX_WORDS_PER_BATCH,
    MAX_WORKERS,
    SEGMENT_MAX_BATCHES,
    ProjectConfig,
    build_dynamic_batches,
    resolve_safe_path,
    save_latest_and_benchmark_text,
    save_latest_and_history_csv,
)
from src.gemini_core import GeminiTranslatorCore, is_auth_error
from src.knowledge_distiller import KnowledgeDistiller
from src.memory_learner import MultiGameMemoryLearner
from src.postprocessor import TextPostprocessor
from src.preprocessor import UniversalTextPreprocessor


def resolve_latest_pack_dir(proj: ProjectConfig) -> Optional[str]:
    """Tìm gói tri thức mới nhất trong knowledge_packs/ (hỗ trợ cả output_dir cũ)."""
    pack_dirs = sorted(glob.glob(os.path.join(proj.packs_dir, "knowledge_pack_*")))
    if not pack_dirs:
        pack_dirs = sorted(glob.glob(os.path.join(proj.output_dir, "knowledge_pack_*")))
    return pack_dirs[-1] if pack_dirs else None


def normalize_dataframe_columns(df: pd.DataFrame, proj: ProjectConfig) -> pd.DataFrame:
    """
    Đồng bộ hai chiều giữa cột cấu hình dự án (TIẾNG ANH / TIẾNG VIỆT / DỊCH MÁY)
    và cột chuẩn Translator++ (Original Text / Best translation / Machine translation).
    """
    src_col = proj.columns["source"]
    hum_col = proj.columns["human"]
    mac_col = proj.columns["machine"]

    df = df.astype("object").fillna("")
    pairs = [
        ("Original Text", src_col),
        ("Best translation", hum_col),
        ("Machine translation", mac_col),
    ]
    for tpp_col, proj_col in pairs:
        if tpp_col in df.columns:
            df[proj_col] = df[tpp_col]
        elif proj_col not in df.columns:
            df[proj_col] = ""
        df[proj_col] = df[proj_col].astype(str)

    return df


def _resolve_csv_path(proj: ProjectConfig, file_rel_path: Optional[str]) -> str:
    if not file_rel_path:
        return proj.input_csv_path
    abs_path = resolve_safe_path(file_rel_path, BASE_DIR)
    if not os.path.exists(abs_path):
        raise FileNotFoundError(f"Không tìm thấy file CSV: {file_rel_path}")
    return abs_path


def run_train_pipeline(
    proj: ProjectConfig,
    file_rel_path: Optional[str] = None,
    use_ai_style: bool = True,
) -> Dict[str, Any]:
    """Chạy quy trình đúc kết tri thức từ các dòng đã dịch tay và xuất knowledge_pack."""
    src_col = proj.columns["source"]
    target_col = proj.columns["human"]
    machine_col = proj.columns["machine"]

    target_csv = _resolve_csv_path(proj, file_rel_path)
    df_done = pd.read_csv(target_csv, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    df_done = normalize_dataframe_columns(df_done, proj)

    preprocessor = UniversalTextPreprocessor(proj.tags_path)
    learner = MultiGameMemoryLearner(proj.global_config_dir, proj.input_dir, preprocessor=preprocessor)
    postprocessor = TextPostprocessor()
    distiller = KnowledgeDistiller(use_ai_style=use_ai_style, preprocessor=preprocessor)

    completed_memory = learner.build_memory_bank(df_done, src_col, target_col)
    if not completed_memory:
        raise ValueError("Chưa có cặp câu dịch tay nào ở cột Best translation (TIẾNG VIỆT) để huấn luyện!")

    untranslated_lines = [
        str(df_done.at[idx, src_col])
        for idx in df_done.index
        if str(df_done.at[idx, target_col]).strip() == ""
        and preprocessor.has_translatable_text(str(df_done.at[idx, src_col]))
    ]

    metrics = postprocessor.evaluate_alignment(
        df_done,
        human_col=target_col,
        machine_col=machine_col,
        preprocessor=preprocessor,
    )
    knowledge_pack = distiller.distill_learned_knowledge(
        project_name=proj.project_name,
        memory_bank=completed_memory,
        existing_glossary=learner.glossary,
        alignment_metrics=metrics,
        use_ai_style=use_ai_style,
        untranslated_lines=untranslated_lines,
    )

    if use_ai_style and knowledge_pack.get("ai_error"):
        raise RuntimeError(
            f"Không thể phân tích style qua Gemini API ({knowledge_pack['ai_error']}). "
            "Không tạo knowledge_pack mới để tránh ghi đè rules.md hợp lệ trước đó. "
            "Hãy thử lại sau ít phút hoặc chạy với use_ai_style=False."
        )

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    export_dir = os.path.join(proj.packs_dir, f"knowledge_pack_{ts}")
    os.makedirs(export_dir, exist_ok=True)

    full_json_path = os.path.join(export_dir, f"{proj.project_name}_knowledge_full.json")
    with open(full_json_path, "w", encoding="utf-8") as f:
        json.dump(knowledge_pack, f, ensure_ascii=False, indent=2)

    suggested = knowledge_pack.get("suggested_glossary_for_review", {})
    with open(os.path.join(export_dir, "glossary_suggested.json"), "w", encoding="utf-8") as f:
        json.dump(suggested, f, ensure_ascii=False, indent=2)

    rules_path = os.path.join(export_dir, "rules.md")
    rules_md = distiller.render_markdown_rules(proj.project_name, knowledge_pack)
    with open(rules_path, "w", encoding="utf-8") as f:
        f.write(rules_md)

    pack_cfg_path = os.path.join(export_dir, "pack_config.json")
    pack_cfg = distiller.build_pack_config(proj.project_name, knowledge_pack)
    with open(pack_cfg_path, "w", encoding="utf-8") as f:
        json.dump(pack_cfg, f, ensure_ascii=False, indent=2)

    return {
        "status": "ok",
        "pack_dir": os.path.relpath(export_dir, BASE_DIR),
        "pack_abs_dir": export_dir,
        "rules_path": rules_path,
        "pack_config_path": pack_cfg_path,
        "source_csv": os.path.basename(target_csv),
        "sample_count": len(completed_memory),
        "few_shot_count": len(knowledge_pack.get("golden_few_shot_pairs", [])),
        "learning_stats": knowledge_pack.get("learning_stats", {}),
        "manual_glossary_count": len(knowledge_pack.get("manual_glossary", {})),
        "suggested_glossary": suggested,
        "rules_preview": rules_md,
        "pack_config": pack_cfg,
        "knowledge_pack": knowledge_pack,
    }


def _clear_latest_dir(proj: ProjectConfig) -> int:
    """Xóa các file trong thư mục latest/ (và checkpoint cũ) để dịch mới từ đầu, giữ nguyên history/."""
    removed = 0
    if os.path.isdir(proj.latest_dir):
        for entry in os.listdir(proj.latest_dir):
            full_p = os.path.join(proj.latest_dir, entry)
            if os.path.isfile(full_p):
                os.remove(full_p)
                removed += 1
    legacy_ckpt = os.path.join(proj.output_dir, "checkpoint_latest.csv")
    if os.path.isfile(legacy_ckpt):
        os.remove(legacy_ckpt)
        removed += 1
    return removed


def run_translate_pipeline(
    proj: ProjectConfig,
    file_rel_path: Optional[str] = None,
    progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    stop_check: Optional[Callable[[], bool]] = None,
    max_workers: Optional[int] = None,
    reuse_exact_matches: bool = True,
    dedupe_identical_lines: bool = True,
    reset_latest: bool = False,
    auto_repair_qa: bool = True,
    include_human_rows: bool = False,
) -> Dict[str, Any]:
    """
    Chạy quy trình dịch máy theo lô động, song song theo phân đoạn, có checkpoint và khôi phục tag đồng nhất.

    - Các lô liên tiếp được gom thành phân đoạn; mỗi phân đoạn dịch tuần tự trong 1 luồng (dòng đầu lô sau vẫn
      thấy bản dịch của lô trước), các phân đoạn chạy song song.
    - reuse_exact_matches: dòng có nguồn trùng khớp tuyệt đối với cặp đã dịch tay nhất quán trong kho tri thức
      được điền thẳng, không gọi API. Khi đặt False (chế độ kiểm thử), hệ thống cũng tự ẩn các cặp trùng gốc
      khỏi human_style_examples & ngữ cảnh trước đó để AI dịch độc lập hoàn toàn.
    - include_human_rows: khi True, dịch cả những dòng vốn đã có sẵn bản dịch tay (ghi vào cột DỊCH MÁY, giữ nguyên
      cột TIẾNG VIỆT để tiện đối chiếu chất lượng).
    - dedupe_identical_lines: các dòng nguồn giống hệt nhau chỉ dịch 1 lần rồi chép sang các dòng còn lại.
    - reset_latest: xóa sạch file trong latest/ (trước khi chọn nguồn) để dịch lại từ đầu từ file nguồn gốc.
    - auto_repair_qa: tự động gọi 1 lượt hiệu đính có mục tiêu cho các dòng vi phạm QA (sai glossary, sót EN,
      rớt tag, UI quá dài).
    """
    src_col = proj.columns["source"]
    human_col = proj.columns["human"]
    machine_col = proj.columns["machine"]

    latest_pack_dir = resolve_latest_pack_dir(proj)
    knowledge_source_dir = latest_pack_dir or proj.input_dir

    preprocessor = UniversalTextPreprocessor(proj.tags_path)
    # Luôn nạp game_config_dir (glossary.json & rules.md thủ công) sau knowledge_pack để không bị mất cấu hình tay
    learner = MultiGameMemoryLearner(
        global_config_dir=proj.global_config_dir,
        game_config_dir=proj.input_dir,
        pack_config_dir=latest_pack_dir,
        preprocessor=preprocessor,
    )
    postprocessor = TextPostprocessor()

    os.makedirs(proj.latest_dir, exist_ok=True)
    cleared_latest_count = _clear_latest_dir(proj) if (reset_latest and not file_rel_path) else 0
    checkpoint_path = os.path.join(proj.latest_dir, "checkpoint_latest.csv")
    legacy_checkpoint_path = os.path.join(proj.output_dir, "checkpoint_latest.csv")

    if file_rel_path:
        source_csv = _resolve_csv_path(proj, file_rel_path)
    elif os.path.exists(checkpoint_path):
        source_csv = checkpoint_path
    elif os.path.exists(legacy_checkpoint_path):
        source_csv = legacy_checkpoint_path
    else:
        source_csv = proj.input_csv_path

    df = pd.read_csv(source_csv, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    df = normalize_dataframe_columns(df, proj)

    memory_bank = learner.build_memory_bank(df, src_col, human_col)
    existing_en = {item[0] for item in memory_bank}
    unchanged_allowed = set()
    qa_cfg: Dict[str, Any] = {}
    translation_tuning: Dict[str, Any] = {}

    pack_cfg_path = os.path.join(knowledge_source_dir, "pack_config.json")
    if os.path.isfile(pack_cfg_path):
        with open(pack_cfg_path, "r", encoding="utf-8") as f:
            loaded_cfg = json.load(f)
            if isinstance(loaded_cfg, dict):
                if isinstance(loaded_cfg.get("qa_checks"), dict):
                    qa_cfg = loaded_cfg["qa_checks"]
                if isinstance(loaded_cfg.get("translation_tuning"), dict):
                    translation_tuning = loaded_cfg["translation_tuning"]

    full_json_files = glob.glob(os.path.join(knowledge_source_dir, "*_knowledge_full.json"))
    if full_json_files:
        with open(full_json_files[0], "r", encoding="utf-8") as f:
            pack_data = json.load(f)
            # Hỗ trợ đọc cấu hình dự án từ knowledge_full.json nếu chưa có pack_config.json
            if not qa_cfg and isinstance(pack_data.get("capitalization_profile"), dict):
                cap = pack_data["capitalization_profile"]
                qa_cfg = {
                    "strict_title_case": bool(cap.get("strict_title_case", True)),
                    "strict_newline_count": bool(cap.get("strict_newline_count", True)),
                }
            for ent in pack_data.get("unchanged_entities_for_review", []):
                for tok in re.findall(r'[a-zA-Z]{2,}', str(ent)):
                    unchanged_allowed.add(tok.lower())
            for pair in pack_data.get("golden_few_shot_pairs", []):
                en = str(pair.get("en", "")).strip()
                vi = str(pair.get("vi", "")).strip()
                if en and vi and en not in existing_en:
                    tokens = set(re.findall(r'\w+', en.lower()))
                    memory_bank.append((en, vi, tokens))
                    existing_en.add(en)

    has_machine_tpp = "Machine translation" in df.columns

    def _set_machine(idx: int, value: str) -> None:
        df.at[idx, machine_col] = value
        if has_machine_tpp:
            df.at[idx, "Machine translation"] = value

    eval_blind_mode = not reuse_exact_matches

    # Giữ nguyên các dòng chỉ có tag, số hoặc ký tự đặc biệt (không gọi API)
    for idx in df.index:
        en_val = str(df.at[idx, src_col])
        hum_empty = str(df.at[idx, human_col]).strip() == ""
        if (include_human_rows or hum_empty) and str(df.at[idx, machine_col]).strip() == "":
            if not preprocessor.has_translatable_text(en_val):
                _set_machine(idx, en_val)

    if include_human_rows:
        target_indices = df[df[machine_col].str.strip() == ""].index.tolist()
    else:
        target_indices = df[
            (df[human_col].str.strip() == "") &
            (df[machine_col].str.strip() == "")
        ].index.tolist()

    # Dùng lại bản dịch tay khớp tuyệt đối (chỉ khi câu đó có đúng 1 nghĩa nhất quán trong kho mẫu).
    reused_from_memory = 0
    if reuse_exact_matches and target_indices:
        tm_variants: Dict[str, set] = {}
        tm_first: Dict[str, str] = {}
        for en_m, vi_m, _ in memory_bank:
            tm_variants.setdefault(en_m, set()).add(vi_m)
            tm_first.setdefault(en_m, vi_m)
        remaining = []
        for idx in target_indices:
            en_val = str(df.at[idx, src_col])
            vi_hit = (
                tm_first.get(en_val)
                if en_val == en_val.strip() and len(tm_variants.get(en_val, ())) == 1
                else None
            )
            if vi_hit:
                _set_machine(idx, vi_hit)
                reused_from_memory += 1
            else:
                remaining.append(idx)
        target_indices = remaining
        if reused_from_memory:
            df.to_csv(checkpoint_path, index=False, encoding="utf-8-sig")

    # Gộp các dòng nguồn giống hệt nhau: chỉ dịch dòng đầu tiên ("leader"), các dòng sau chép kết quả.
    followers: Dict[int, List[int]] = {}
    leader_of: Dict[int, int] = {}
    leaders = list(target_indices)
    if dedupe_identical_lines and target_indices:
        groups: Dict[str, List[int]] = {}
        for idx in target_indices:
            groups.setdefault(str(df.at[idx, src_col]), []).append(idx)
        leaders = [ids[0] for ids in groups.values()]          # giữ thứ tự xuất hiện đầu tiên (tăng dần)
        followers = {ids[0]: ids[1:] for ids in groups.values() if len(ids) > 1}
        for leader_idx, dup_ids in followers.items():
            for dup_idx in dup_ids:
                leader_of[dup_idx] = leader_idx
    duplicate_lines_merged = len(target_indices) - len(leaders)

    dynamic_batches = build_dynamic_batches(
        df=df,
        target_indices=leaders,
        src_col=src_col,
        max_words=MAX_WORDS_PER_BATCH,
        max_lines=MAX_LINES_PER_BATCH,
        preprocessor=preprocessor,
    )

    workers = max(1, min(max_workers or MAX_WORKERS, len(dynamic_batches) or 1))

    def _emit(event: Dict[str, Any]):
        if progress_callback:
            progress_callback(event)

    _emit({
        "phase": "init",
        "pack_used": os.path.basename(knowledge_source_dir),
        "source_csv": os.path.basename(source_csv),
        "memory_count": len(memory_bank),
        "glossary_count": len(learner.glossary),
        "total_df_rows": len(df),
        "total_lines": len(target_indices),
        "total_batches": len(dynamic_batches),
        "completed_lines": 0,
        "current_batch": 0,
        "reused_from_memory": reused_from_memory,
        "duplicate_lines_merged": duplicate_lines_merged,
        "cleared_latest_count": cleared_latest_count,
        "eval_blind_mode": eval_blind_mode,
        "include_human_rows": include_human_rows,
        "workers": workers,
    })

    if not dynamic_batches and not reused_from_memory:
        return {
            "status": "done",
            "completed_lines": 0,
            "total_lines": 0,
            "total_batches": 0,
            "tag_warnings": 0,
            "empty_responses": 0,
            "reused_from_memory": 0,
            "output_path": "",
            "output_rel_path": "",
            "history_path": "",
            "pack_used": os.path.basename(knowledge_source_dir),
            "message": "Tất cả các dòng đều đã có bản dịch!",
        }

    completed = 0
    tag_warnings = 0
    qa_warnings = 0
    qa_repaired = 0
    empty_responses = 0
    done_batches = 0
    api_stats: Dict[str, Any] = {}
    stopped_by_user = False
    fatal_errors: List[BaseException] = []

    if dynamic_batches:
        core = GeminiTranslatorCore()

        # Ảnh chụp dạng list để luồng worker chỉ đọc; chỉ luồng chính ghi vào DataFrame.
        src_l = df[src_col].tolist()
        hum_l = df[human_col].tolist()
        mac_l = df[machine_col].tolist()
        overlay: Dict[int, str] = {}      # idx -> bản dịch mới, để ctx_before thấy kết quả lô trước trong cùng phân đoạn
        stop_evt = threading.Event()
        cpu_lock = threading.RLock()
        if memory_bank:
            learner._ensure_tfidf_index(memory_bank)

        def _ref(i: int) -> str:
            if i in overlay:
                return overlay[i]
            lid = leader_of.get(i)
            if lid is not None and lid in overlay:
                return overlay[lid]
            if eval_blind_mode:
                return str(mac_l[i]).strip()
            return str(hum_l[i]).strip() or str(mac_l[i]).strip()

        ex_top_k = max(1, int(translation_tuning.get("example_top_k", 5)))
        ex_min_sim = float(translation_tuning.get("example_min_sim", 0.18))
        ex_max_words = max(1, int(translation_tuning.get("max_example_words", 400)))
        ex_max_chars = max(1, int(translation_tuning.get("max_example_chars", 2000)))
        strip_halluc_tags = bool(qa_cfg.get("strip_hallucinated_tags", True))
        repair_soft_warnings = bool(qa_cfg.get("repair_soft_warnings", False))
        runtime_meta = dict(proj.meta or {})
        if translation_tuning:
            runtime_meta["_translation_tuning"] = translation_tuning

        def translate_one(batch_indices: List[int]) -> Dict[int, Any]:
            batch_payload = []
            batch_en_raw = []
            tag_maps: Dict[str, Dict[str, str]] = {}
            item_cats: Dict[str, str] = {}
            masked_sources: Dict[str, str] = {}
            line_glossaries: Dict[str, Dict[str, str]] = {}
            for idx in batch_indices:
                item_key = str(idx)
                en_raw = str(src_l[idx])
                cat = preprocessor.classify_category(en_raw)
                masked_en, t_map = preprocessor.mask_tags(en_raw, preserve_semantic=True)
                tag_maps[item_key] = t_map
                item_cats[item_key] = cat
                masked_sources[item_key] = masked_en
                line_glossaries[item_key] = learner.get_matched_glossary([en_raw])
                batch_en_raw.append(en_raw)
                batch_payload.append({"id": item_key, "cat": cat, "text": masked_en})

            # Truy xuất TF-IDF chạy song song bên ngoài cpu_lock (chỉ đọc ma trận cache)
            raw_style_examples = learner.retrieve_style_examples(
                batch_en_raw,
                memory_bank,
                top_k=ex_top_k,
                min_sim=ex_min_sim,
                exclude_sources=set(batch_en_raw) if eval_blind_mode else None,
                max_example_words=ex_max_words,
                max_example_chars=ex_max_chars,
            )
            style_examples = []
            for ex in raw_style_examples:
                m_en, m_vi = preprocessor.mask_example_pair(
                    ex["source"], ex["human_translation"], preserve_semantic=True
                )
                style_examples.append({"source": m_en, "human_translation": m_vi})

            matched_glossary = learner.get_matched_glossary(batch_en_raw)

            first_idx, last_idx = batch_indices[0], batch_indices[-1]
            with cpu_lock:
                ctx_before = []
                for i in range(max(0, first_idx - 3), first_idx):
                    ref_vi = _ref(i)
                    if ref_vi:
                        m_src, m_ref = preprocessor.mask_example_pair(str(src_l[i]), ref_vi, preserve_semantic=True)
                        ctx_before.append(f"{m_src} => {m_ref}")

            ctx_after = []
            for i in range(last_idx + 1, min(len(src_l), last_idx + 3)):
                m_next, _ = preprocessor.mask_tags(str(src_l[i]), preserve_semantic=True)
                ctx_after.append(m_next)

            def _call(items, meta_override=None):
                return core.translate_batch(
                    batch_items=items,
                    style_examples=style_examples,
                    matched_glossary=matched_glossary,
                    rules_text=learner.rules_text,
                    project_meta=meta_override or runtime_meta,
                    previous_translated=ctx_before,
                    next_sources=ctx_after,
                )

            translated_map = _call(batch_payload)
            missing_items = [it for it in batch_payload if not translated_map.get(it["id"])]
            if missing_items and not stop_evt.is_set():
                try:
                    retry_meta = runtime_meta
                    if len(missing_items) == 1 and missing_items[0].get("cat") in {"Lore", "Dialogue"}:
                        # Hạ dự phòng từ text/plain về JSON mode nếu dòng văn bản dài bị rỗng
                        retry_meta = {
                            **runtime_meta,
                            "_translation_tuning": {**translation_tuning, "single_long_prose_min_words": 10**9},
                        }
                    translated_map.update(_call(missing_items, meta_override=retry_meta))
                except Exception as e:
                    if is_auth_error(e):
                        raise

            # Hậu kiểm QA 2 mức trên CPU: chỉ kích hoạt repair_batch cho lỗi nghiêm trọng (hoặc khi bật repair_soft_warnings)
            draft_state: Dict[int, Tuple[str, bool, List[str], List[str]]] = {}
            repair_candidates: List[Dict[str, Any]] = []
            for idx in batch_indices:
                item_key = str(idx)
                raw_draft = str(translated_map.get(item_key, "") or "").strip()
                final_vi, missing_tags = postprocessor.unmask_and_repair_checked(raw_draft, tag_maps[item_key])
                if not final_vi:
                    continue
                final_vi = postprocessor.normalize_newlines(str(src_l[idx]), final_vi)
                if strip_halluc_tags:
                    final_vi = postprocessor.strip_hallucinated_tags(str(src_l[idx]), final_vi)
                final_vi = postprocessor.sanitize_short_ui_period(
                    str(src_l[idx]), final_vi, item_cats[item_key], preprocessor
                )
                critical_issues, soft_warnings = postprocessor.validate_translation_tiered(
                    source_text=str(src_l[idx]),
                    translated_text=final_vi,
                    matched_glossary=line_glossaries[item_key],
                    missing_tags=missing_tags,
                    category=item_cats[item_key],
                    preprocessor=preprocessor,
                    allowed_unchanged=unchanged_allowed,
                    qa_config=qa_cfg,
                )
                all_issues = critical_issues + soft_warnings
                draft_state[idx] = (final_vi, bool(missing_tags), critical_issues, all_issues)
                needs_repair = bool(critical_issues) or (repair_soft_warnings and bool(soft_warnings))
                if needs_repair and auto_repair_qa:
                    repair_candidates.append({
                        "id": item_key,
                        "cat": item_cats[item_key],
                        "source": masked_sources[item_key],
                        "draft": raw_draft,
                        "issues": critical_issues if not repair_soft_warnings else all_issues,
                    })

            repaired_map: Dict[str, str] = {}
            if repair_candidates and auto_repair_qa and not stop_evt.is_set():
                try:
                    repaired_map = core.repair_batch(
                        repair_items=repair_candidates,
                        matched_glossary=matched_glossary,
                        rules_text=learner.rules_text,
                        project_meta=runtime_meta,
                    )
                except Exception as e:
                    if is_auth_error(e):
                        raise

            results: Dict[int, Any] = {}
            for idx, (final_vi, warn_tag, old_critical, old_all) in draft_state.items():
                item_key = str(idx)
                was_repaired = False
                if item_key in repaired_map and repaired_map[item_key]:
                    cand_vi, cand_missing = postprocessor.unmask_and_repair_checked(
                        repaired_map[item_key], tag_maps[item_key]
                    )
                    if cand_vi:
                        cand_vi = postprocessor.normalize_newlines(str(src_l[idx]), cand_vi)
                        if strip_halluc_tags:
                            cand_vi = postprocessor.strip_hallucinated_tags(str(src_l[idx]), cand_vi)
                        cand_vi = postprocessor.sanitize_short_ui_period(
                            str(src_l[idx]), cand_vi, item_cats[item_key], preprocessor
                        )
                        new_critical, new_soft = postprocessor.validate_translation_tiered(
                            source_text=str(src_l[idx]),
                            translated_text=cand_vi,
                            matched_glossary=line_glossaries[item_key],
                            missing_tags=cand_missing,
                            category=item_cats[item_key],
                            preprocessor=preprocessor,
                            allowed_unchanged=unchanged_allowed,
                            qa_config=qa_cfg,
                        )
                        new_all = new_critical + new_soft
                        if (len(new_critical), len(new_all)) < (len(old_critical), len(old_all)):
                            final_vi = cand_vi
                            warn_tag = bool(cand_missing)
                            old_all = new_all
                            was_repaired = True

                with cpu_lock:
                    overlay[idx] = final_vi
                results[idx] = (final_vi, warn_tag, len(old_all) > 0, was_repaired)
            return results

        def translate_resilient(batch_indices: List[int]):
            """Lô lỗi (timeout, JSON hỏng...) được chia đôi và dịch lại; chỉ dòng đơn lẻ vẫn lỗi mới bị bỏ."""
            try:
                return translate_one(batch_indices), None
            except Exception as e:
                if is_auth_error(e):
                    raise
                if len(batch_indices) > 1 and not stop_evt.is_set():
                    mid = len(batch_indices) // 2
                    res_a, err_a = translate_resilient(batch_indices[:mid])
                    res_b, err_b = translate_resilient(batch_indices[mid:])
                    res_a.update(res_b)
                    return res_a, err_a or err_b
                return {}, e

        result_q: "queue.Queue" = queue.Queue()

        def worker(segment: List[List[int]]):
            try:
                for b in segment:
                    if stop_evt.is_set():
                        break
                    try:
                        res, err = translate_resilient(b)
                        result_q.put((b, res, err))
                    except Exception as e:   # lỗi xác thực hoặc lỗi không lường trước: dừng cả lần chạy
                        fatal_errors.append(e)
                        stop_evt.set()
                        result_q.put((b, {}, e))
            finally:
                result_q.put(None)

        seg_size = max(1, min(-(-len(dynamic_batches) // workers), SEGMENT_MAX_BATCHES))
        segments = [dynamic_batches[i:i + seg_size] for i in range(0, len(dynamic_batches), seg_size)]

        def apply_item(item) -> None:
            nonlocal completed, tag_warnings, qa_warnings, qa_repaired, empty_responses, done_batches
            batch, results, err = item
            done_batches += 1
            batch_filled = 0
            for idx in batch:
                dup_ids = followers.get(idx, [])
                if idx in results:
                    final_vi, warn_tag, warn_qa, was_rep = results[idx]
                    count_grp = 1 + len(dup_ids)
                    for tgt in [idx, *dup_ids]:
                        _set_machine(tgt, final_vi)
                    batch_filled += count_grp
                    tag_warnings += count_grp if warn_tag else 0
                    qa_warnings += count_grp if warn_qa else 0
                    qa_repaired += count_grp if was_rep else 0
                else:
                    empty_responses += 1 + len(dup_ids)
            completed += batch_filled
            _emit({
                "phase": "batch_done",
                "current_batch": done_batches,
                "total_batches": len(dynamic_batches),
                "completed_lines": completed,
                "total_lines": len(target_indices),
                "batch_size": len(batch),
                "tag_warnings": tag_warnings,
                "qa_warnings": qa_warnings,
                "qa_repaired": qa_repaired,
                "empty_responses": empty_responses,
            })

        last_save = time.time()
        alive = len(segments)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for seg in segments:
                pool.submit(worker, seg)
            try:
                while alive:
                    if stop_check and not stop_evt.is_set() and stop_check():
                        stopped_by_user = True
                        stop_evt.set()
                    try:
                        item = result_q.get(timeout=0.5)
                    except queue.Empty:
                        continue
                    if item is None:
                        alive -= 1
                        continue
                    apply_item(item)
                    if time.time() - last_save >= CHECKPOINT_EVERY_SECONDS:
                        df.to_csv(checkpoint_path, index=False, encoding="utf-8-sig")
                        last_save = time.time()
            except KeyboardInterrupt:
                stopped_by_user = True
                stop_evt.set()

        # Gom nốt các kết quả còn nằm trong hàng đợi (các lô đã dịch xong trước khi dừng)
        while True:
            try:
                item = result_q.get_nowait()
            except queue.Empty:
                break
            if item is not None:
                apply_item(item)

        df.to_csv(checkpoint_path, index=False, encoding="utf-8-sig")
        api_stats = core.get_stats()

        if fatal_errors:
            raise fatal_errors[0]

        if stopped_by_user:
            return {
                "status": "stopped",
                "completed_lines": completed,
                "total_lines": len(target_indices),
                "total_batches": len(dynamic_batches),
                "current_batch": done_batches,
                "tag_warnings": tag_warnings,
                "qa_warnings": qa_warnings,
                "qa_repaired": qa_repaired,
                "empty_responses": empty_responses,
                "reused_from_memory": reused_from_memory,
                "api_stats": api_stats,
                "output_path": checkpoint_path,
                "output_rel_path": os.path.relpath(checkpoint_path, BASE_DIR),
                "message": f"Đã tạm dừng an toàn sau {done_batches}/{len(dynamic_batches)} lô ({completed}/{len(target_indices)} dòng).",
            }

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    latest_path, history_path = save_latest_and_history_csv(df, proj, ts)
    rel_out = os.path.relpath(latest_path, BASE_DIR)
    msg = f"Hoàn tất dịch {completed}/{len(target_indices)} dòng! Đã lưu: {rel_out}"
    if reused_from_memory:
        msg += f" (+{reused_from_memory} dòng dùng lại từ kho dịch tay, không gọi API)"
    if qa_repaired:
        msg += f" (QA tự sửa {qa_repaired} dòng)"
    if empty_responses or tag_warnings or qa_warnings:
        msg += f" (Cảnh báo: {tag_warnings} tag, {qa_warnings} QA, {empty_responses} rỗng)"

    return {
        "status": "done",
        "completed_lines": completed,
        "total_lines": len(target_indices),
        "total_batches": len(dynamic_batches),
        "tag_warnings": tag_warnings,
        "qa_warnings": qa_warnings,
        "qa_repaired": qa_repaired,
        "empty_responses": empty_responses,
        "reused_from_memory": reused_from_memory,
        "duplicate_lines_merged": duplicate_lines_merged,
        "api_stats": api_stats,
        "output_path": latest_path,
        "output_rel_path": rel_out,
        "history_path": history_path,
        "pack_used": os.path.basename(knowledge_source_dir),
        "message": msg,
    }


def run_benchmark_pipeline(
    proj: ProjectConfig,
    file_rel_path: Optional[str] = None,
    include_all_rows: bool = False,
) -> Dict[str, Any]:
    """Đánh giá đối chiếu giữa bản dịch tay và bản dịch máy, lưu tóm tắt vào benchmarks/ & latest/."""
    id_col = proj.columns["id"]
    src_col = proj.columns["source"]
    hum_col = proj.columns["human"]
    mac_col = proj.columns["machine"]

    target_csv = _resolve_csv_path(proj, file_rel_path)
    df_raw = pd.read_csv(target_csv, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    df_raw = normalize_dataframe_columns(df_raw, proj)

    for col in [src_col, hum_col, mac_col]:
        df_raw[col] = df_raw[col].astype(str).str.strip()

    preprocessor = UniversalTextPreprocessor(proj.tags_path)

    # Nạp tham chiếu từ knowledge_pack nếu cột Dịch Tay trong CSV bị để trống khi kiểm thử từ đầu
    pack_human_map: Dict[str, str] = {}
    latest_pack_dir = resolve_latest_pack_dir(proj)
    if latest_pack_dir:
        full_jsons = glob.glob(os.path.join(latest_pack_dir, "*_knowledge_full.json"))
        if full_jsons:
            with open(full_jsons[0], "r", encoding="utf-8") as f:
                pdata = json.load(f)
                variants: Dict[str, set] = {}
                first_vi: Dict[str, str] = {}
                for pair in pdata.get("golden_few_shot_pairs", []):
                    en_p = str(pair.get("en", "")).strip()
                    vi_p = str(pair.get("vi", "")).strip()
                    if en_p and vi_p:
                        variants.setdefault(en_p, set()).add(vi_p)
                        first_vi.setdefault(en_p, vi_p)
                pack_human_map = {k: first_vi[k] for k, vs in variants.items() if len(vs) == 1}

    paired_rows = []
    pack_reference_used = 0
    for idx, row in df_raw.iterrows():
        hu_txt = row[hum_col]
        ma_txt = row[mac_col]
        hu_valid = bool(hu_txt and hu_txt.lower() != "nan")
        ma_valid = bool(ma_txt and ma_txt.lower() != "nan")
        if not hu_valid and ma_valid and row[src_col] in pack_human_map:
            hu_txt = pack_human_map[row[src_col]]
            hu_valid = True
            pack_reference_used += 1
        if hu_valid and ma_valid:
            sim = round(fuzz.ratio(hu_txt, ma_txt), 2)
            clean_sim = round(fuzz.ratio(preprocessor.strip_tags(hu_txt), preprocessor.strip_tags(ma_txt)), 2)
            wc = preprocessor.count_words(hu_txt)
            paired_rows.append({
                "row_index": int(idx),
                "id": str(row[id_col]) if id_col in df_raw.columns and str(row[id_col]).strip() else str(idx + 1),
                "category": "UI" if wc < 5 else "Lore",
                "is_exact": hu_txt == ma_txt,
                "similarity": sim,
                "clean_similarity": clean_sim,
                "source": row[src_col],
                "human": hu_txt,
                "machine": ma_txt,
            })

    total_rows = len(df_raw)
    paired_count = len(paired_rows)
    if paired_count == 0:
        return {
            "status": "empty",
            "analyzed_file": os.path.basename(target_csv),
            "total_rows": total_rows,
            "paired_count": 0,
            "message": "Chưa có dòng nào có đồng thời cả Best translation và Machine translation để đối chiếu.",
        }

    df_eval = pd.DataFrame(paired_rows)
    exact_count = int(df_eval["is_exact"].sum())
    exact_rate = round(exact_count / paired_count * 100, 2)
    avg_sim = round(float(df_eval["similarity"].mean()), 2)
    clean_avg_sim = round(float(df_eval["clean_similarity"].mean()), 2)

    ui_df = df_eval[df_eval["category"] == "UI"]
    lore_df = df_eval[df_eval["category"] == "Lore"]

    ui_stats = {
        "count": int(len(ui_df)),
        "exact_rate": round(float(ui_df["is_exact"].mean() * 100), 2) if not ui_df.empty else 0.0,
        "avg_sim": round(float(ui_df["similarity"].mean()), 2) if not ui_df.empty else 0.0,
    }
    lore_stats = {
        "count": int(len(lore_df)),
        "exact_rate": round(float(lore_df["is_exact"].mean() * 100), 2) if not lore_df.empty else 0.0,
        "avg_sim": round(float(lore_df["similarity"].mean()), 2) if not lore_df.empty else 0.0,
    }

    worst_cases = df_eval.sort_values("similarity", ascending=True).head(25).to_dict(orient="records")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    summary_payload = {
        "project": proj.project_name,
        "analyzed_file": os.path.basename(target_csv),
        "timestamp": ts,
        "total_rows": total_rows,
        "paired_count": paired_count,
        "pack_reference_used": pack_reference_used,
        "exact_count": exact_count,
        "exact_rate": exact_rate,
        "avg_sim": avg_sim,
        "clean_avg_sim": clean_avg_sim,
        "ui_stats": ui_stats,
        "lore_stats": lore_stats,
    }
    _, bench_path = save_latest_and_benchmark_text(
        content=json.dumps(summary_payload, ensure_ascii=False, indent=2),
        proj=proj,
        prefix="BENCHMARK_SUMMARY",
        ext="json",
        timestamp=ts,
    )

    result = {
        "status": "ok",
        **summary_payload,
        "worst_cases": worst_cases,
        "saved_report": os.path.relpath(bench_path, BASE_DIR),
    }
    if include_all_rows:
        result["all_rows"] = paired_rows
    return result
