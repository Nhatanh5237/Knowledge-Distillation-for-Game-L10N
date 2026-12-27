import glob
import json
import os
import threading
from datetime import datetime
from typing import Any, Dict, List, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from src.config import (
    BASE_DIR,
    ProjectConfig,
    list_available_projects,
    resolve_safe_path,
)
from src.pipeline import (
    resolve_latest_pack_dir,
    run_benchmark_pipeline,
    run_train_pipeline,
    run_translate_pipeline,
)

app = FastAPI(title="AI Translator Full Suite UI")

app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_methods=["*"],
    allow_headers=["*"],
)

UI_HTML_PATH = os.path.join(BASE_DIR, "ui", "index.html")
INPUT_ROOT_DIR = os.path.join(BASE_DIR, "data", "input")

# Trạng thái tiến trình chạy dịch máy nền (bảo vệ bằng Lock giữa request threads & worker)
JOBS_LOCK = threading.Lock()
TRANSLATION_JOBS: Dict[str, Dict[str, Any]] = {}


class SaveCsvRequest(BaseModel):
    project: str
    file_rel_path: str
    columns: List[str]
    rows: List[Dict[str, Any]]
    columns_map: Optional[Dict[str, str]] = None
    save_as_new_version: bool = False


class SaveConfigRequest(BaseModel):
    project: str
    glossary: Dict[str, str]
    rules: str
    pack_config: Optional[Dict[str, Any]] = None


class RunPipelineRequest(BaseModel):
    project: str
    file_rel_path: Optional[str] = None
    use_ai_style: bool = True
    reset_latest: bool = False
    reuse_exact_matches: bool = True
    include_human_rows: bool = False
    auto_repair_qa: bool = True


def _resolve_project(project_name: str) -> ProjectConfig:
    if not project_name or any(sep in project_name for sep in ("/", "\\", "..")):
        raise HTTPException(status_code=400, detail="Tên dự án không hợp lệ.")
    try:
        proj_dir = resolve_safe_path(project_name, INPUT_ROOT_DIR)
    except ValueError:
        raise HTTPException(status_code=400, detail="Tên dự án không hợp lệ.")
    if not os.path.isdir(proj_dir):
        raise HTTPException(status_code=404, detail=f"Không tìm thấy dự án: {project_name}")
    return ProjectConfig(proj_dir)


def _validate_rel_path(file_rel_path: Optional[str]) -> Optional[str]:
    if not file_rel_path:
        return None
    try:
        abs_path = resolve_safe_path(file_rel_path, BASE_DIR)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Đường dẫn file không hợp lệ.") from exc
    if not os.path.exists(abs_path):
        raise HTTPException(status_code=404, detail=f"Không tìm thấy file: {file_rel_path}")
    return abs_path


def _list_project_csvs(proj: ProjectConfig) -> List[Dict[str, Any]]:
    files: List[Dict[str, Any]] = []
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
    abs_path = _validate_rel_path(target_rel)

    df = pd.read_csv(abs_path, encoding="utf-8-sig", dtype=str, keep_default_na=False).fillna("")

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

    pack_dir = resolve_latest_pack_dir(proj)
    pack_config: Dict[str, Any] = {}
    if pack_dir:
        pack_cfg_path = os.path.join(pack_dir, "pack_config.json")
        if os.path.isfile(pack_cfg_path):
            with open(pack_cfg_path, "r", encoding="utf-8") as f:
                loaded_pcfg = json.load(f)
                if isinstance(loaded_pcfg, dict):
                    pack_config = loaded_pcfg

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
        "pack_config": pack_config,
        "pack_dir": os.path.relpath(pack_dir, BASE_DIR) if pack_dir else "",
    }


@app.post("/api/save_csv")
def save_csv(req: SaveCsvRequest):
    proj = _resolve_project(req.project)
    if req.rows:
        df = pd.DataFrame(req.rows)
    else:
        df = pd.DataFrame(columns=req.columns)

    src_col = proj.columns.get("source", "TIẾNG ANH")
    mac_col = proj.columns.get("machine", "DỊCH MÁY")
    hum_col = proj.columns.get("human", "TIẾNG VIỆT")
    id_col = proj.columns.get("id", "STT")

    cmap = req.columns_map or {}
    ui_src_col = cmap.get("source", "Original Text")
    ui_mac_col = cmap.get("machine", "Machine translation")
    ui_hum_col = cmap.get("human", "Best translation")

    if ui_src_col in df.columns:
        df[src_col] = df[ui_src_col]
        if ui_src_col != "Original Text":
            df["Original Text"] = df[ui_src_col]
    if ui_mac_col in df.columns:
        df[mac_col] = df[ui_mac_col]
        if ui_mac_col != "Machine translation":
            df["Machine translation"] = df[ui_mac_col]
    if ui_hum_col in df.columns:
        df[hum_col] = df[ui_hum_col]
        if ui_hum_col != "Best translation":
            df["Best translation"] = df[ui_hum_col]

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
        try:
            target_abs = resolve_safe_path(req.file_rel_path, BASE_DIR)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Đường dẫn lưu không hợp lệ.") from exc
        os.makedirs(os.path.dirname(target_abs), exist_ok=True)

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

    pack_config_saved = False
    if req.pack_config is not None:
        pack_dir = resolve_latest_pack_dir(proj)
        if pack_dir and os.path.isdir(pack_dir):
            with open(os.path.join(pack_dir, "pack_config.json"), "w", encoding="utf-8") as f:
                json.dump(req.pack_config, f, ensure_ascii=False, indent=2)
            pack_config_saved = True
    return {"status": "ok", "pack_config_saved": pack_config_saved}


# =========================================================================
# 1. API TRAIN (Dùng chung src.pipeline.run_train_pipeline)
# =========================================================================
@app.post("/api/run_train")
def run_train(req: RunPipelineRequest):
    proj = _resolve_project(req.project)
    if req.file_rel_path:
        _validate_rel_path(req.file_rel_path)

    try:
        result = run_train_pipeline(
            proj=proj,
            file_rel_path=req.file_rel_path,
            use_ai_style=req.use_ai_style,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return {
        "status": result["status"],
        "pack_dir": result["pack_dir"],
        "sample_count": result["sample_count"],
        "few_shot_count": result.get("few_shot_count", result["sample_count"]),
        "learning_stats": result.get("learning_stats", {}),
        "manual_glossary_count": result["manual_glossary_count"],
        "suggested_glossary": result["suggested_glossary"],
        "rules_preview": result["rules_preview"],
    }


# =========================================================================
# 2. API MAIN TRANSLATION (Chạy nền & theo dõi tiến độ thread-safe)
# =========================================================================
def _update_job(project_name: str, **updates):
    with JOBS_LOCK:
        job = TRANSLATION_JOBS.get(project_name)
        if job is not None:
            job.update(updates)


def _translation_worker(
    project_name: str,
    file_rel_path: Optional[str],
    reset_latest: bool = False,
    reuse_exact_matches: bool = True,
    include_human_rows: bool = False,
    auto_repair_qa: bool = True,
):
    try:
        proj = _resolve_project(project_name)

        def _on_progress(event: Dict[str, Any]):
            phase = event.get("phase")
            if phase == "init":
                _update_job(
                    project_name,
                    total_lines=event["total_lines"],
                    total_batches=event["total_batches"],
                    pack_used=event["pack_used"],
                    reused_from_memory=event.get("reused_from_memory", 0),
                )
            elif phase == "batch_start":
                _update_job(
                    project_name,
                    current_batch=event["current_batch"],
                    message=event["message"],
                )
            elif phase == "batch_done":
                _update_job(
                    project_name,
                    completed_lines=event["completed_lines"],
                    tag_warnings=event["tag_warnings"],
                    qa_warnings=event.get("qa_warnings", 0),
                    qa_repaired=event.get("qa_repaired", 0),
                    empty_responses=event["empty_responses"],
                )

        def _should_stop() -> bool:
            with JOBS_LOCK:
                job = TRANSLATION_JOBS.get(project_name)
                return bool(job and job.get("stop_requested"))

        result = run_translate_pipeline(
            proj=proj,
            file_rel_path=file_rel_path,
            progress_callback=_on_progress,
            stop_check=_should_stop,
            reset_latest=reset_latest,
            reuse_exact_matches=reuse_exact_matches,
            include_human_rows=include_human_rows,
            auto_repair_qa=auto_repair_qa,
        )
        _update_job(
            project_name,
            status=result["status"],
            completed_lines=result["completed_lines"],
            total_lines=result["total_lines"],
            total_batches=result["total_batches"],
            tag_warnings=result.get("tag_warnings", 0),
            qa_warnings=result.get("qa_warnings", 0),
            qa_repaired=result.get("qa_repaired", 0),
            reused_from_memory=result.get("reused_from_memory", 0),
            empty_responses=result.get("empty_responses", 0),
            output_rel_path=result.get("output_rel_path", ""),
            message=result["message"],
        )
    except Exception as exc:
        _update_job(
            project_name,
            status="error",
            message=f"Lỗi khi dịch: {str(exc)}",
        )


@app.post("/api/translate/start")
def start_translation(req: RunPipelineRequest):
    _resolve_project(req.project)
    if req.file_rel_path:
        _validate_rel_path(req.file_rel_path)

    with JOBS_LOCK:
        existing = TRANSLATION_JOBS.get(req.project)
        if existing and existing.get("status") == "running":
            return {"status": "already_running", "job": dict(existing)}

        TRANSLATION_JOBS[req.project] = {
            "status": "running",
            "stop_requested": False,
            "completed_lines": 0,
            "total_lines": 0,
            "current_batch": 0,
            "total_batches": 0,
            "tag_warnings": 0,
            "qa_warnings": 0,
            "qa_repaired": 0,
            "reused_from_memory": 0,
            "empty_responses": 0,
            "message": "Đang khởi tạo bộ nhớ tri thức và chia lô động...",
            "output_rel_path": "",
        }
        job_snapshot = dict(TRANSLATION_JOBS[req.project])

    t = threading.Thread(
        target=_translation_worker,
        args=(
            req.project,
            req.file_rel_path,
            req.reset_latest,
            req.reuse_exact_matches,
            req.include_human_rows,
            req.auto_repair_qa,
        ),
        daemon=True,
    )
    t.start()
    return {"status": "started", "job": job_snapshot}


@app.get("/api/translate/status")
def get_translation_status(project: str):
    with JOBS_LOCK:
        job = TRANSLATION_JOBS.get(project)
        if not job:
            return {"status": "idle"}
        return dict(job)


@app.post("/api/translate/stop")
def stop_translation(req: RunPipelineRequest):
    with JOBS_LOCK:
        job = TRANSLATION_JOBS.get(req.project)
        if job and job.get("status") == "running":
            job["stop_requested"] = True
            return {"status": "stopping"}
    return {"status": "idle"}


# =========================================================================
# 3. API BENCHMARK (Dùng chung src.pipeline.run_benchmark_pipeline)
# =========================================================================
@app.post("/api/run_benchmark")
def run_benchmark(req: RunPipelineRequest):
    proj = _resolve_project(req.project)
    if req.file_rel_path:
        _validate_rel_path(req.file_rel_path)

    try:
        return run_benchmark_pipeline(proj=proj, file_rel_path=req.file_rel_path)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


if __name__ == "__main__":
    import uvicorn

    enable_reload = os.getenv("UVICORN_RELOAD", "0") == "1"
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=enable_reload)
