import os
import re
import glob
import json
import time
import threading
from datetime import datetime
from typing import List, Dict, Any, Optional
import pandas as pd
from rapidfuzz import fuzz
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.config import (
    BASE_DIR,
    ProjectConfig,
    list_available_projects,
    build_dynamic_batches,
    save_latest_and_history_csv,
    save_latest_and_benchmark_text,
    MAX_WORDS_PER_BATCH,
    MAX_LINES_PER_BATCH,
    SLEEP_BETWEEN_BATCHES,
)
from src.preprocessor import UniversalTextPreprocessor
from src.memory_learner import MultiGameMemoryLearner
from src.gemini_core import GeminiTranslatorCore
from src.postprocessor import TextPostprocessor
from src.knowledge_distiller import KnowledgeDistiller

app = FastAPI(title="AI Translator Full Suite UI")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

UI_HTML_PATH = os.path.join(BASE_DIR, "ui", "index.html")

# Trạng thái tiến trình chạy dịch máy nền (Main)
TRANSLATION_JOBS: Dict[str, Dict[str, Any]] = {}


class SaveCsvRequest(BaseModel):
    project: str
    file_rel_path: str
    columns: List[str]
    rows: List[Dict[str, Any]]
    save_as_new_version: bool = False


class SaveConfigRequest(BaseModel):
    project: str
    glossary: Dict[str, str]
    rules: str


class RunPipelineRequest(BaseModel):
    project: str
    file_rel_path: Optional[str] = None
    use_ai_style: bool = True


def _resolve_project(project_name: str) -> ProjectConfig:
    proj_dir = os.path.join(BASE_DIR, "data", "input", project_name)
    if not os.path.isdir(proj_dir):
        raise HTTPException(status_code=404, detail=f"Không tìm thấy dự án: {project_name}")
    return ProjectConfig(proj_dir)


def _list_project_csvs(proj: ProjectConfig) -> List[Dict[str, str]]:
    files = []
    if os.path.exists(proj.input_csv_path):
        files.append({
            "label": f"[INPUT] {os.path.basename(proj.input_csv_path)}",
            "rel_path": os.path.relpath(proj.input_csv_path, BASE_DIR),
            "mtime": os.path.getmtime(proj.input_csv_path),
        })

    search_dirs = [
        ("LATEST", getattr(proj, "latest_dir", os.path.join(proj.output_dir, "latest"))),
        ("HISTORY", getattr(proj, "history_dir", os.path.join(proj.output_dir, "history"))),
        ("OUTPUT", proj.output_dir),
    ]
    seen = set()
    for tag, folder in search_dirs:
        if os.path.isdir(folder):
            for fpath in sorted(glob.glob(os.path.join(folder, "*.csv")), key=os.path.getmtime, reverse=True):
                norm = os.path.abspath(fpath)
                if norm in seen:
                    continue
                seen.add(norm)
                files.append({
                    "label": f"[{tag}] {os.path.basename(fpath)}",
                    "rel_path": os.path.relpath(fpath, BASE_DIR),
                    "mtime": os.path.getmtime(fpath),
                })
    return files


def _has_translatable_text(text: str) -> bool:
    stripped_tags = re.sub(r'(<[^>]+>|\{[^}]+\}|\[[^\]]+\]|\\[nrt])', '', str(text))
    return bool(re.search(r'[a-zA-Z]', stripped_tags))


@app.get("/", response_class=HTMLResponse)
def serve_ui():
    if not os.path.exists(UI_HTML_PATH):
        return HTMLResponse("<h3>Thiếu file ui/index.html</h3>", status_code=404)
    return FileResponse(UI_HTML_PATH)


@app.get("/api/projects")
def get_projects():
    return {"projects": list_available_projects()}


@app.get("/api/project/{project_name}/files")
def get_project_files(project_name: str):
    proj = _resolve_project(project_name)
    files = _list_project_csvs(proj)
    return {
        "project": project_name,
        "columns_map": proj.columns,
        "files": files,
    }


@app.get("/api/load_csv")
def load_csv(project: str, file_rel_path: Optional[str] = None):
    proj = _resolve_project(project)
    files = _list_project_csvs(proj)
    if not files:
        raise HTTPException(status_code=404, detail="Dự án chưa có file CSV nào.")

    target_rel = file_rel_path or files[0]["rel_path"]
    abs_path = os.path.abspath(os.path.join(BASE_DIR, target_rel))
    if not abs_path.startswith(os.path.abspath(BASE_DIR)) or not os.path.exists(abs_path):
        raise HTTPException(status_code=400, detail="Đường dẫn file không hợp lệ.")

    df = pd.read_csv(abs_path, encoding="utf-8-sig").fillna("")

    src_col = proj.columns.get("source", "TIẾNG ANH")
    mac_col = proj.columns.get("machine", "DỊCH MÁY")
    hum_col = proj.columns.get("human", "TIẾNG VIỆT")
    id_col = proj.columns.get("id", "STT")

    if "Original Text" not in df.columns:
        df["Original Text"] = df[src_col] if src_col in df.columns else ""
    if "Initial" not in df.columns:
        df["Initial"] = ""
    if "Machine translation" not in df.columns:
        df["Machine translation"] = df[mac_col] if mac_col in df.columns else ""
    if "Better translation" not in df.columns:
        df["Better translation"] = ""
    if "Best translation" not in df.columns:
        df["Best translation"] = df[hum_col] if hum_col in df.columns else ""

    tpp_cols = [
        "Original Text",
        "Initial",
        "Machine translation",
        "Better translation",
        "Best translation",
    ]
    legacy_hidden = {id_col, src_col, mac_col, hum_col}
    extra_cols = [c for c in df.columns if c not in tpp_cols and c not in legacy_hidden]
    display_columns = tpp_cols + extra_cols

    glossary = {}
    if os.path.exists(proj.glossary_path):
        with open(proj.glossary_path, "r", encoding="utf-8") as f:
            glossary = json.load(f)

    rules = ""
    if os.path.exists(proj.rules_path):
        with open(proj.rules_path, "r", encoding="utf-8") as f:
            rules = f.read()

    return {
        "file_rel_path": target_rel,
        "columns": display_columns,
        "columns_map": {
            "id": id_col,
            "source": "Original Text",
            "initial": "Initial",
            "machine": "Machine translation",
            "better": "Better translation",
            "human": "Best translation",
        },
        "rows": df.to_dict(orient="records"),
        "glossary": glossary,
        "rules": rules,
    }


@app.post("/api/save_csv")
def save_csv(req: SaveCsvRequest):
    proj = _resolve_project(req.project)
    df = pd.DataFrame(req.rows)

    src_col = proj.columns.get("source", "TIẾNG ANH")
    mac_col = proj.columns.get("machine", "DỊCH MÁY")
    hum_col = proj.columns.get("human", "TIẾNG VIỆT")
    id_col = proj.columns.get("id", "STT")

    if "Original Text" in df.columns:
        df[src_col] = df["Original Text"]
    if "Machine translation" in df.columns:
        df[mac_col] = df["Machine translation"]
    if "Best translation" in df.columns:
        df[hum_col] = df["Best translation"]

    ordered_cols = []
    for c in [id_col, src_col, hum_col, mac_col] + req.columns:
        if c in df.columns and c not in ordered_cols:
            ordered_cols.append(c)
    df = df[ordered_cols]

    if req.save_as_new_version:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = getattr(proj, "latest_dir", proj.output_dir)
        os.makedirs(out_dir, exist_ok=True)
        target_abs = os.path.join(out_dir, f"{proj.project_name}_edited_{ts}.csv")
    else:
        target_abs = os.path.abspath(os.path.join(BASE_DIR, req.file_rel_path))
        if not target_abs.startswith(os.path.abspath(BASE_DIR)):
            raise HTTPException(status_code=400, detail="Đường dẫn lưu không hợp lệ.")

    df.to_csv(target_abs, index=False, encoding="utf-8-sig")
    return {
        "status": "ok",
        "saved_path": os.path.relpath(target_abs, BASE_DIR),
        "row_count": len(df),
    }


@app.post("/api/save_config")
def save_config(req: SaveConfigRequest):
    proj = _resolve_project(req.project)
    with open(proj.glossary_path, "w", encoding="utf-8") as f:
        json.dump(req.glossary, f, ensure_ascii=False, indent=2)
    with open(proj.rules_path, "w", encoding="utf-8") as f:
        f.write(req.rules)
    return {"status": "ok"}


# =========================================================================
# 1. API TRAIN (Tương đương train.ipynb)
# =========================================================================
@app.post("/api/run_train")
def run_train(req: RunPipelineRequest):
    proj = _resolve_project(req.project)
    src_col = proj.columns["source"]
    target_col = proj.columns["human"]
    machine_col = proj.columns["machine"]

    target_csv = (
        os.path.abspath(os.path.join(BASE_DIR, req.file_rel_path))
        if req.file_rel_path
        else proj.input_csv_path
    )
    if not os.path.exists(target_csv):
        target_csv = proj.input_csv_path

    df_done = pd.read_csv(target_csv, encoding="utf-8-sig").fillna("")
    if "Original Text" in df_done.columns and src_col in df_done.columns:
        df_done[src_col] = df_done["Original Text"]
    if "Best translation" in df_done.columns and target_col in df_done.columns:
        df_done[target_col] = df_done["Best translation"]
    if "Machine translation" in df_done.columns and machine_col in df_done.columns:
        df_done[machine_col] = df_done["Machine translation"]

    learner = MultiGameMemoryLearner(proj.global_config_dir, proj.input_dir)
    postprocessor = TextPostprocessor()
    distiller = KnowledgeDistiller(use_ai_style=req.use_ai_style)

    completed_memory = learner.build_memory_bank(df_done, src_col, target_col)
    if not completed_memory:
        raise HTTPException(
            status_code=400,
            detail="Chưa có cặp câu dịch tay nào ở cột Best translation (TIẾNG VIỆT) để huấn luyện!"
        )

    metrics = postprocessor.evaluate_alignment(df_done, human_col=target_col, machine_col=machine_col)
    knowledge_pack = distiller.distill_learned_knowledge(
        project_name=proj.project_name,
        memory_bank=completed_memory,
        existing_glossary=learner.glossary,
        alignment_metrics=metrics,
    )

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    packs_root = getattr(proj, "packs_dir", proj.output_dir)
    export_dir = os.path.join(packs_root, f"knowledge_pack_{ts}")
    os.makedirs(export_dir, exist_ok=True)

    full_json_path = os.path.join(export_dir, f"{proj.project_name}_knowledge_full.json")
    with open(full_json_path, "w", encoding="utf-8") as f:
        json.dump(knowledge_pack, f, ensure_ascii=False, indent=2)

    suggested = knowledge_pack.get("suggested_glossary_for_review", {})
    with open(os.path.join(export_dir, "glossary_suggested.json"), "w", encoding="utf-8") as f:
        json.dump(suggested, f, ensure_ascii=False, indent=2)

    rules_md = distiller.render_markdown_rules(proj.project_name, knowledge_pack)
    with open(os.path.join(export_dir, "rules.md"), "w", encoding="utf-8") as f:
        f.write(rules_md)

    return {
        "status": "ok",
        "pack_dir": os.path.relpath(export_dir, BASE_DIR),
        "sample_count": len(completed_memory),
        "manual_glossary_count": len(knowledge_pack.get("manual_glossary", {})),
        "suggested_glossary": suggested,
        "rules_preview": rules_md,
    }


# =========================================================================
# 2. API MAIN TRANSLATION (Tương đương main.ipynb — chạy nền & theo dõi tiến độ)
# =========================================================================
def _translation_worker(project_name: str, file_rel_path: Optional[str]):
    job = TRANSLATION_JOBS[project_name]
    try:
        proj = _resolve_project(project_name)
        id_col = proj.columns["id"]
        src_col = proj.columns["source"]
        human_col = proj.columns["human"]
        machine_col = proj.columns["machine"]

        packs_dir = getattr(proj, "packs_dir", proj.output_dir)
        pack_dirs = sorted(glob.glob(os.path.join(packs_dir, "knowledge_pack_*")))
        if not pack_dirs:
            pack_dirs = sorted(glob.glob(os.path.join(proj.output_dir, "knowledge_pack_*")))
        knowledge_source_dir = pack_dirs[-1] if pack_dirs else proj.input_dir

        preprocessor = UniversalTextPreprocessor(proj.tags_path)
        learner = MultiGameMemoryLearner(proj.global_config_dir, knowledge_source_dir)
        core = GeminiTranslatorCore()
        postprocessor = TextPostprocessor()

        latest_dir = getattr(proj, "latest_dir", proj.output_dir)
        os.makedirs(latest_dir, exist_ok=True)
        checkpoint_path = os.path.join(latest_dir, "checkpoint_latest.csv")

        if file_rel_path and os.path.exists(os.path.join(BASE_DIR, file_rel_path)):
            source_csv = os.path.join(BASE_DIR, file_rel_path)
        elif os.path.exists(checkpoint_path):
            source_csv = checkpoint_path
        else:
            source_csv = proj.input_csv_path

        df = pd.read_csv(source_csv, encoding="utf-8-sig").fillna("")
        if "Original Text" in df.columns:
            df[src_col] = df["Original Text"]
        if "Best translation" in df.columns:
            df[human_col] = df["Best translation"]
        if "Machine translation" in df.columns:
            df[machine_col] = df["Machine translation"]

        if machine_col not in df.columns:
            df[machine_col] = ""

        memory_bank = learner.build_memory_bank(df, src_col, human_col)
        existing_en = {item[0] for item in memory_bank}

        full_json_files = glob.glob(os.path.join(knowledge_source_dir, "*_knowledge_full.json"))
        if full_json_files:
            with open(full_json_files[0], "r", encoding="utf-8") as f:
                pack_data = json.load(f)
                for pair in pack_data.get("golden_few_shot_pairs", []):
                    en = str(pair.get("en", "")).strip()
                    vi = str(pair.get("vi", "")).strip()
                    if en and vi and en not in existing_en:
                        tokens = set(re.findall(r'\w+', en.lower()))
                        memory_bank.append((en, vi, tokens))
                        existing_en.add(en)

        for idx in df.index:
            en_val = str(df.at[idx, src_col])
            if str(df.at[idx, human_col]).strip() == "" and str(df.at[idx, machine_col]).strip() == "":
                if not _has_translatable_text(en_val):
                    df.at[idx, machine_col] = en_val

        target_indices = df[
            (df[human_col].str.strip() == "") &
            (df[machine_col].str.strip() == "")
        ].index.tolist()

        dynamic_batches = build_dynamic_batches(
            df=df,
            target_indices=target_indices,
            src_col=src_col,
            max_words=MAX_WORDS_PER_BATCH,
            max_lines=MAX_LINES_PER_BATCH,
        )

        job["total_lines"] = len(target_indices)
        job["total_batches"] = len(dynamic_batches)
        job["pack_used"] = os.path.basename(knowledge_source_dir)

        if not dynamic_batches:
            job["status"] = "done"
            job["message"] = "Tất cả các dòng đều đã có bản dịch!"
            return

        completed = 0
        for batch_num, batch_indices in enumerate(dynamic_batches, start=1):
            if job.get("stop_requested"):
                job["status"] = "stopped"
                job["message"] = f"Đã tạm dừng an toàn tại lô {batch_num - 1}/{len(dynamic_batches)} ({completed}/{len(target_indices)} dòng)."
                return

            job["current_batch"] = batch_num
            job["message"] = f"Đang dịch lô {batch_num}/{len(dynamic_batches)} ({completed}/{len(target_indices)} dòng)..."

            batch_payload = []
            batch_en_raw = []
            tag_maps = {}

            for idx in batch_indices:
                row_id = str(df.at[idx, id_col]) if id_col in df.columns else str(idx)
                en_raw = str(df.at[idx, src_col])
                masked_en, t_map = preprocessor.mask_tags(en_raw)
                tag_maps[row_id] = t_map
                batch_en_raw.append(en_raw)
                batch_payload.append({"id": row_id, "text": masked_en})

            style_examples = learner.retrieve_style_examples(batch_en_raw, memory_bank, top_k=12)
            matched_glossary = learner.get_matched_glossary(batch_en_raw)

            first_idx, last_idx = batch_indices[0], batch_indices[-1]
            ctx_before = []
            for i in range(max(0, first_idx - 2), first_idx):
                ref_vi = str(df.at[i, human_col]).strip() or str(df.at[i, machine_col]).strip()
                if ref_vi:
                    ctx_before.append(f"{df.at[i, src_col]} => {ref_vi}")
            ctx_after = [str(df.at[i, src_col]) for i in range(last_idx + 1, min(len(df), last_idx + 3))]

            translated_map = core.translate_batch(
                batch_items=batch_payload,
                style_examples=style_examples,
                matched_glossary=matched_glossary,
                rules_text=learner.rules_text,
                neighbor_context=ctx_before + ctx_after,
                project_meta=proj.meta,
            )

            for idx in batch_indices:
                row_id = str(df.at[idx, id_col]) if id_col in df.columns else str(idx)
                raw_vi = translated_map.get(row_id, "")
                final_vi = postprocessor.unmask_and_repair(raw_vi, tag_maps[row_id])
                df.at[idx, machine_col] = final_vi
                if "Machine translation" in df.columns:
                    df.at[idx, "Machine translation"] = final_vi

            df.to_csv(checkpoint_path, index=False, encoding="utf-8-sig")
            completed += len(batch_indices)
            job["completed_lines"] = completed

            if batch_num < len(dynamic_batches) and not job.get("stop_requested"):
                time.sleep(SLEEP_BETWEEN_BATCHES)

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        latest_path, _ = save_latest_and_history_csv(df, proj, ts)
        job["status"] = "done"
        job["output_rel_path"] = os.path.relpath(latest_path, BASE_DIR)
        job["message"] = f"Hoàn tất dịch {completed} dòng! Đã lưu: {job['output_rel_path']}"
    except Exception as e:
        job["status"] = "error"
        job["message"] = f"Lỗi khi dịch: {str(e)}"


@app.post("/api/translate/start")
def start_translation(req: RunPipelineRequest):
    existing = TRANSLATION_JOBS.get(req.project)
    if existing and existing.get("status") == "running":
        return {"status": "already_running", "job": existing}

    TRANSLATION_JOBS[req.project] = {
        "status": "running",
        "stop_requested": False,
        "completed_lines": 0,
        "total_lines": 0,
        "current_batch": 0,
        "total_batches": 0,
        "message": "Đang khởi tạo bộ nhớ tri thức và chia lô động...",
        "output_rel_path": "",
    }
    t = threading.Thread(target=_translation_worker, args=(req.project, req.file_rel_path), daemon=True)
    t.start()
    return {"status": "started", "job": TRANSLATION_JOBS[req.project]}


@app.get("/api/translate/status")
def get_translation_status(project: str):
    job = TRANSLATION_JOBS.get(project)
    if not job:
        return {"status": "idle"}
    return job


@app.post("/api/translate/stop")
def stop_translation(req: RunPipelineRequest):
    job = TRANSLATION_JOBS.get(req.project)
    if job and job.get("status") == "running":
        job["stop_requested"] = True
        return {"status": "stopping"}
    return {"status": "idle"}


# =========================================================================
# 3. API BENCHMARK (Tương đương benchmark.ipynb)
# =========================================================================
@app.post("/api/run_benchmark")
def run_benchmark(req: RunPipelineRequest):
    proj = _resolve_project(req.project)
    id_col = proj.columns["id"]
    src_col = proj.columns["source"]
    hum_col = proj.columns["human"]
    mac_col = proj.columns["machine"]

    target_csv = (
        os.path.abspath(os.path.join(BASE_DIR, req.file_rel_path))
        if req.file_rel_path
        else proj.input_csv_path
    )
    df_raw = pd.read_csv(target_csv, encoding="utf-8-sig").fillna("")

    if "Original Text" in df_raw.columns:
        df_raw[src_col] = df_raw["Original Text"]
    if "Best translation" in df_raw.columns:
        df_raw[hum_col] = df_raw["Best translation"]
    if "Machine translation" in df_raw.columns:
        df_raw[mac_col] = df_raw["Machine translation"]

    for col in [src_col, hum_col, mac_col]:
        if col not in df_raw.columns:
            df_raw[col] = ""
        df_raw[col] = df_raw[col].astype(str).str.strip()

    def _strip_tags(t: str) -> str:
        return re.sub(r'(<[^>]+>|\{[^}]+\}|\[[^\]]+\]|\\[nrt])', '', str(t)).strip()

    paired_rows = []
    for idx, row in df_raw.iterrows():
        hu_txt = row[hum_col]
        ma_txt = row[mac_col]
        if hu_txt and hu_txt.lower() != "nan" and ma_txt and ma_txt.lower() != "nan":
            sim = round(fuzz.ratio(hu_txt, ma_txt), 2)
            wc = len(_strip_tags(hu_txt).split())
            paired_rows.append({
                "row_index": int(idx),
                "id": str(row[id_col]) if id_col in df_raw.columns else str(idx + 1),
                "category": "UI" if wc < 5 else "Lore",
                "is_exact": hu_txt == ma_txt,
                "similarity": sim,
                "source": row[src_col],
                "human": hu_txt,
                "machine": ma_txt,
            })

    total_rows = len(df_raw)
    paired_count = len(paired_rows)
    if paired_count == 0:
        return {
            "status": "empty",
            "total_rows": total_rows,
            "paired_count": 0,
            "message": "Chưa có dòng nào có đồng thời cả Best translation và Machine translation để đối chiếu.",
        }

    df_eval = pd.DataFrame(paired_rows)
    exact_count = int(df_eval["is_exact"].sum())
    exact_rate = round(exact_count / paired_count * 100, 2)
    avg_sim = round(float(df_eval["similarity"].mean()), 2)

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

    # Sắp xếp Top 25 câu lệch nhiều nhất để hiển thị ngay trên modal
    worst_cases = df_eval.sort_values("similarity", ascending=True).head(25).to_dict(orient="records")

    # Lưu bản tóm tắt JSON vào benchmarks/ & latest/
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    summary_payload = {
        "project": proj.project_name,
        "analyzed_file": os.path.basename(target_csv),
        "timestamp": ts,
        "total_rows": total_rows,
        "paired_count": paired_count,
        "exact_count": exact_count,
        "exact_rate": exact_rate,
        "avg_sim": avg_sim,
        "ui_stats": ui_stats,
        "lore_stats": lore_stats,
    }
    latest_path, bench_path = save_latest_and_benchmark_text(
        content=json.dumps(summary_payload, ensure_ascii=False, indent=2),
        proj=proj,
        prefix="BENCHMARK_SUMMARY",
        ext="json",
        timestamp=ts,
    )

    return {
        "status": "ok",
        **summary_payload,
        "worst_cases": worst_cases,
        "saved_report": os.path.relpath(bench_path, BASE_DIR),
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)