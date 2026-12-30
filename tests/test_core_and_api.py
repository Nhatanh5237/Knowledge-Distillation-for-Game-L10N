import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
from fastapi.testclient import TestClient
from google.genai.errors import APIError

import app as app_mod
from src.benchmark_report import export_benchmark_html, run_feedback_patch
from src.config import ProjectConfig, build_dynamic_batches, resolve_safe_path
from src.gemini_core import GeminiTranslatorCore
from src.knowledge_distiller import KnowledgeDistiller
from src.memory_learner import MultiGameMemoryLearner
from src.pipeline import resolve_latest_pack_dir, run_benchmark_pipeline, run_train_pipeline, run_translate_pipeline
from src.postprocessor import TextPostprocessor
from src.preprocessor import UniversalTextPreprocessor


class TestCoreModules(unittest.TestCase):
    def test_preprocessor_tags_and_examples(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tags_path = os.path.join(tmpdir, "tags.json")
            with open(tags_path, "w", encoding="utf-8") as f:
                json.dump({"custom_regex": [r"\[\[[^\]]+\]\]"]}, f)

            prep = UniversalTextPreprocessor(tags_path)
            masked, mapping = prep.mask_tags("[[Hero]] <color=red>HP</color>: %d\\n")
            self.assertEqual(masked, "[T0] [T1]HP[T2]: [T3][T4]")
            self.assertEqual(mapping["[T0]"], "[[Hero]]")
            self.assertEqual(prep.strip_tags("[[Hero]] <color=red>HP</color>: %d\\n"), "HP :")
            self.assertTrue(prep.has_translatable_text("<color=red>Attack</color>"))
            self.assertFalse(prep.has_translatable_text("<color=red>100%</color>\\n"))
            self.assertEqual(prep.count_words("<i>New Game</i>"), 2)

            m_en, m_vi = prep.mask_example_pair("<color=red>Fire</color>", "<color=red>Lửa</color>")
            self.assertEqual(m_en, "[T0]Fire[T1]")
            self.assertEqual(m_vi, "[T0]Lửa[T1]")

            raw_en, raw_vi = prep.mask_example_pair("<color=red>Fire</color>", "Lửa")
            self.assertEqual(raw_en, "<color=red>Fire</color>")
            self.assertEqual(raw_vi, "Lửa")

    def test_postprocessor_unmask_and_empty_guard(self):
        post = TextPostprocessor()
        restored, missing = post.unmask_and_repair_checked("", {"[T0]": "<color=red>"})
        self.assertEqual(restored, "")
        self.assertEqual(missing, [])

        restored, missing = post.unmask_and_repair_checked(
            "Xin chào [T0] và [T1]",
            {"[T0]": "[T1]", "[T1]": "<b>thế giới</b>"},
        )
        self.assertEqual(restored, "Xin chào [T1] và <b>thế giới</b>")
        self.assertEqual(missing, [])

        restored, missing = post.unmask_and_repair_checked("Tấn công", {"[T0]": "<b>", "[T1]": "</b>"})
        self.assertEqual(missing, ["<b>", "</b>"])
        self.assertIn("<b>", restored)

    def test_memory_learner_priority_and_tag_stripped_tfidf(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            g_dir = os.path.join(tmpdir, "global")
            p_dir = os.path.join(tmpdir, "pack")
            game_dir = os.path.join(tmpdir, "game")
            for d in (g_dir, p_dir, game_dir):
                os.makedirs(d)

            with open(os.path.join(g_dir, "glossary.json"), "w", encoding="utf-8") as f:
                json.dump({"Mana": "Năng lượng", "HP+": "Máu+"}, f)
            with open(os.path.join(p_dir, "glossary_suggested.json"), "w", encoding="utf-8") as f:
                json.dump({"Mana": "SHOULD_IGNORE"}, f)
            with open(os.path.join(p_dir, "rules.md"), "w", encoding="utf-8") as f:
                f.write("- Pack rule 1")
            with open(os.path.join(game_dir, "glossary.json"), "w", encoding="utf-8") as f:
                json.dump({"Mana": "Ma lực"}, f)
            with open(os.path.join(game_dir, "rules.md"), "w", encoding="utf-8") as f:
                f.write("- Game manual rule")

            learner = MultiGameMemoryLearner(g_dir, game_dir, pack_config_dir=p_dir)
            self.assertEqual(learner.glossary["Mana"], "Ma lực")
            self.assertIn("- Pack rule 1", learner.rules_text)
            self.assertIn("- Game manual rule", learner.rules_text)

            matched = learner.get_matched_glossary(["Restore Mana and HP+ now"])
            self.assertEqual(matched, {"Mana": "Ma lực", "HP+": "Máu+"})

            # Câu dùng thẻ tag giống hệt không được kéo nhầm điểm TF-IDF hơn câu có từ vựng giống
            df = pd.DataFrame({
                "EN": [
                    "<color=#ff0000><mspace=1.5em>Unrelated alpha</mspace></color>",
                    "Open the rusted iron gate",
                    "Save Game",
                ],
                "VI": [
                    "<color=#ff0000><mspace=1.5em>Không liên quan</mspace></color>",
                    "Mở cánh cổng sắt gỉ sét",
                    "Lưu trò chơi",
                ],
            })
            bank = learner.build_memory_bank(df, "EN", "VI")
            examples = learner.retrieve_style_examples(
                ["<color=#ff0000><mspace=1.5em>Close the iron gate</mspace></color>"],
                bank,
                top_k=1,
            )
            self.assertEqual(examples[0]["source"], "Open the rusted iron gate")

    def test_distiller_dedupe_english_skip_common_nouns_and_selective_en_vi(self):
        distiller = KnowledgeDistiller(api_key="", use_ai_style=False)
        bank = [
            # Dòng giữ nguyên tiếng Anh (EN == VI) -> phải bị loại khỏi tập học
            ("Save", "Save", set()),
            ("ARAR", "ARAR", set()),
            # Dòng trùng lặp 4 lần -> chỉ tính là 1 dòng khi học, không thổi phồng tần suất từ "Once"
            ("Use Once Key here", "Dùng Chìa Một Lần ở đây", set()),
            ("Use Once Key here", "Dùng Chìa Một Lần ở đây", set()),
            ("Use Once Key here", "Dùng Chìa Một Lần ở đây", set()),
            ("Use Once Key here", "Dùng Chìa Một Lần ở đây", set()),
            # Từ thông dụng lặp >= 3 dòng khác nhau (bamboo, identification card)
            ("Cut the green bamboo slowly", "Cắt cây tre xanh từ từ", set()),
            ("Dry bamboo makes good fuel", "Cây tre khô làm củi rất tốt", set()),
            ("Bring three bamboo stalks", "Mang ba khúc cây tre về", set()),
            ("Show your identification card", "Xuất trình thẻ ID của bạn", set()),
            ("Lost my identification card", "Làm mất thẻ ID rồi", set()),
            ("Scan the identification card", "Quét thẻ ID tại cửa", set()),
            # Tên riêng dịch sang tiếng Việt lặp >= 3 dòng
            ("Use Blood Vial to heal", "Dùng Bình Máu để hồi", set()),
            ("Drink Blood Vial now", "Uống Bình Máu ngay", set()),
            ("Found a Blood Vial", "Tìm thấy Bình Máu", set()),
            # Từ tiếng Anh giữ nguyên dễ bị dịch nhầm (Hunter) lặp >= 3 dòng
            ("A brave Hunter arrived", "Một Hunter dũng cảm đã đến", set()),
            ("Ask the Hunter for help", "Nhờ Hunter giúp đỡ", set()),
            ("Beware of that Hunter", "Cẩn thận với Hunter đó", set()),
        ]

        learning_bank, lstats = distiller._prepare_learning_bank(bank)
        self.assertEqual(lstats["skipped_unchanged_lines"], 2)
        self.assertEqual(lstats["skipped_duplicate_lines"], 3)

        # Offline mode khử trùng lặp y hệt cho golden_few_shot_pairs nhưng vẫn giữ EN==VI cho Main/Benchmark, đồng thời không lấy Once Key hay Save vào glossary học
        pack = distiller.distill_learned_knowledge("Demo", bank, existing_glossary={}, use_ai_style=False)
        self.assertEqual(len(pack["golden_few_shot_pairs"]), len(bank) - 3)
        self.assertEqual(pack["learning_stats"]["skipped_few_shot_duplicate_lines"], 3)
        self.assertTrue(any(p["en"] == "Save" for p in pack["golden_few_shot_pairs"]))
        self.assertIn("Blood Vial", pack["suggested_glossary_for_review"])
        self.assertNotIn("Once Key", pack["suggested_glossary_for_review"])
        self.assertNotIn("Save", pack["suggested_glossary_for_review"])

        common_terms = {c["term"] for c in pack["common_phrase_candidates"]}
        self.assertIn("bamboo", common_terms)
        self.assertIn("identification card", common_terms)

        # Kiểm tra bộ lọc hậu kiểm cho đầu ra từ LLM:
        llm_raw = {
            "bamboo": "cây tre",                 # giữ: từ thường >= 3 dòng
            "identification card": "thẻ ID",     # giữ: cụm thường >= 3 dòng
            "Hunter": "Hunter",                  # giữ chọn lọc: từ tiếng Anh có nghĩa, >= 3 dòng
            "ARAR": "ARAR",                      # loại: mã viết hoa toàn bộ & < 3 dòng
            "Once Key": "Chìa Một Lần",          # loại: thực tế chỉ xuất hiện ở 1 dòng nguồn duy nhất
        }
        filtered = distiller._filter_glossary_suggestions(
            llm_raw,
            learning_bank,
            existing_lower_set=set(),
            min_line_freq=3,
            allow_selective_unchanged=True,
        )
        self.assertEqual(filtered, {
            "bamboo": "cây tre",
            "identification card": "thẻ ID",
            "Hunter": "Hunter",
        })

    def test_distiller_stopwords_pronouns_budget_and_compact_rules(self):
        distiller = KnowledgeDistiller(api_key="", use_ai_style=False)
        self.assertIn("Giữ nguyên tuyệt đối", distiller.global_rules_text)

        bank = [
            ("It is going to be a Date of Birth: 01", "Đây sẽ là Ngày sinh: 01", set()),
            ("It is going to be a Date of Birth: 02", "Đây sẽ là Ngày sinh: 02", set()),
            ("It is going to be a Date of Birth: 03", "Đây sẽ là Ngày sinh: 03", set()),
            ("Pick up the magnetic keycard", "Lấy thẻ từ", set()),
            ("Use the magnetic keycard here", "Dùng thẻ từ ở đây", set()),
            ("Drop the magnetic keycard now", "Thả thẻ từ ngay", set()),
            ('"I need to find my sister!"', '"Mình cần tìm em gái của tôi!"', set()),
            ('"Please help me right now!"', '"Làm ơn giúp tôi ngay!"', set()),
            ("Con người đang ngủ.", "Con người đang ngủ.", set()),  # EN==VI -> skipped
            ("A wooden doll for a child.", "Con rối gỗ cho trẻ con.", set()),  # Lore -> không đếm nhầm "con" vào Dialogue
        ]
        learning_bank, _ = distiller._prepare_learning_bank(bank)
        common = distiller._extract_common_noun_candidates(learning_bank, set(), set(), min_freq=3)
        common_terms = {c["term"] for c in common}
        self.assertIn("magnetic keycard", common_terms)
        self.assertIn("date of birth", common_terms)
        # Không lọt stop-word 2 ký tự hay mảnh cắt chồng lấn
        self.assertNotIn("to be", common_terms)
        self.assertNotIn("it is", common_terms)
        self.assertNotIn("of birth", common_terms)

        # Kiểm tra _validate_pronoun_claim: không bị xóa trắng khi có mệnh đề phủ định 'tao - mày'
        claim = "Dùng 'Tôi - Mình' trong hội thoại và tránh dùng 'tao - mày'. Không dùng 'huynh - đệ'."
        validated = distiller._validate_pronoun_claim(claim, learning_bank)
        self.assertIn("Tôi - Mình", validated)

        # Nếu có câu bịa đại từ không có trong dữ liệu, chỉ bỏ câu sai và giữ câu đúng
        mixed_claim = "Dùng 'Mình' khi tự sự. Dùng 'Trẫm - Khanh' trong triều đình."
        validated_mixed = distiller._validate_pronoun_claim(mixed_claim, learning_bank)
        self.assertEqual(validated_mixed, "Dùng 'Mình' khi tự sự.")

        # Kiểm tra render_markdown_rules: có LENGTH & RHYTHM BUDGET, 1 Example cắt gọn, format dict AVOID sạch
        pack = {
            "granular_statistics": distiller._analyze_granular_statistics(learning_bank),
            "deep_stylistic_profile": {"tone_and_mood": "Trang nghiêm", "pronoun_matrix": validated},
            "style_by_category": {"UI_and_Labels": "Ngắn gọn"},
            "evidence_based_rules": [
                {
                    "rule_name": "Long Form",
                    "scope": "Lore",
                    "actionable_instruction": "Dịch đúng biểu mẫu",
                    "evidence": [
                        {"en": "A " * 140, "vi": "B " * 140},
                        {"en": "Second ex", "vi": "Ví dụ 2"},
                    ],
                    "exceptions": "",
                }
            ],
            "anti_patterns": [
                {"pattern": "Dịch 'Lord' thành 'Chúa tể'", "correction": "Phải dịch là 'Đức Chúa'"},
            ],
        }
        md = distiller.render_markdown_rules("Demo", pack)
        self.assertIn("## 2. LENGTH & RHYTHM BUDGET", md)
        self.assertIn("tránh vượt quá mức tham khảo ~", md)
        self.assertIn("Chất lượng, độ chính xác và sự tự nhiên quan trọng hơn độ giãn nở từ", md)
        self.assertIn("Dịch 'Lord' thành 'Chúa tể' → Phải dịch là 'Đức Chúa'", md)
        self.assertNotIn("{'pattern'", md)
        self.assertNotIn("Second ex", md)
        self.assertIn("...", md)

    def test_distiller_503_retry_alternates_and_pack_protection(self):
        distiller = KnowledgeDistiller(api_key="dummy-key", model="m-primary", fallback_model="m-fallback")
        tried = []

        def fake_req(m):
            tried.append(m)
            if len(tried) < 4:
                raise APIError(503, {"error": {"message": "Overloaded"}}, None)
            return {"ok": True}

        with patch("src.knowledge_distiller.time.sleep", return_value=None):
            res = distiller._call_with_retry(fake_req)
        self.assertEqual(res, {"ok": True})
        self.assertEqual(tried, ["m-primary", "m-fallback", "m-primary", "m-fallback"])

        # Kiểm tra tóm tắt lỗi ngắn gọn khi hết quota ngày & không quay lại model đã hết quota
        err_429 = APIError(
            429,
            {"error": {"code": 429, "message": "Quota exceeded... FreeTier limit: 20 ... Please retry in 20h17m."}},
            None,
        )
        msg = distiller._format_api_error(err_429, "gemini-3.6-flash")
        self.assertIn("Hết hạn mức ngày", msg)
        self.assertIn("gemini-3.6-flash", msg)
        self.assertIn("20h17m", msg)
        self.assertNotIn("QuotaFailure", msg)

        # Khi API vẫn 503 sau 5 lần thử với use_ai_style=True -> không được tạo knowledge_pack rỗng đè bản cũ
        with tempfile.TemporaryDirectory() as tmpdir:
            input_dir = os.path.join(tmpdir, "data", "input", "Demo")
            os.makedirs(input_dir, exist_ok=True)
            pd.DataFrame([
                {"STT": 1, "TIẾNG ANH": "Start Game", "TIẾNG VIỆT": "Bắt Đầu", "DỊCH MÁY": ""},
            ]).to_csv(os.path.join(input_dir, "Demo.csv"), index=False, encoding="utf-8-sig")

            with patch("src.config.BASE_DIR", tmpdir), patch("src.pipeline.BASE_DIR", tmpdir):
                proj = ProjectConfig(input_dir)
                old_pack = os.path.join(proj.packs_dir, "knowledge_pack_20261201_000000")
                os.makedirs(old_pack, exist_ok=True)
                with open(os.path.join(old_pack, "rules.md"), "w", encoding="utf-8") as f:
                    f.write("# Valid rules")

                class Always503Distiller(KnowledgeDistiller):
                    def __init__(self, *args, **kwargs):
                        super().__init__(api_key="dummy-key", *args, **kwargs)

                    def _call_with_retry(self, request_builder, max_retries: int = 5):
                        raise APIError(503, {"error": {"message": "Overloaded"}}, None)

                with patch("src.pipeline.KnowledgeDistiller", Always503Distiller):
                    with self.assertRaises(RuntimeError):
                        run_train_pipeline(proj, use_ai_style=True)

                # Bản pack cũ vẫn là bản mới nhất, không bị gói rỗng đè lên
                self.assertEqual(resolve_latest_pack_dir(proj), old_pack)

    def test_gemini_core_cooldown_on_overload(self):
        core = GeminiTranslatorCore(
            api_key="dummy-key",
            model="primary-m",
            fallback_model="fallback-m",
            min_call_interval=0.0,
            fallback_cooldown_seconds=60.0,
        )
        seen_models = []

        def fake_generate(model, contents, config):
            seen_models.append(model)
            if model == "primary-m":
                raise APIError(429, {"error": {"message": "Rate limit"}}, None)
            return SimpleNamespace(text='{"0": "OK"}', usage_metadata=None)

        with patch.object(core.client.models, "generate_content", side_effect=fake_generate):
            with patch("src.gemini_core.time.sleep", return_value=None):
                # Lần 1: primary gặp 429 -> fallback thành công (streak=1)
                core.translate_batch([{"id": "0", "text": "Hi"}], [], {}, "", [])
                # Lần 2: primary gặp 429 lần 2 -> kích hoạt cooldown (streak=2)
                core.translate_batch([{"id": "0", "text": "Hi"}], [], {}, "", [])
                # Lần 3: phải đi thẳng vào fallback-m ngay từ đầu không gọi primary-m nữa
                before_len = len(seen_models)
                core.translate_batch([{"id": "0", "text": "Hi"}], [], {}, "", [])
                self.assertEqual(seen_models[before_len:], ["fallback-m"])
                self.assertGreaterEqual(core.get_stats()["cooldown_switches"], 1)

    def test_gemini_core_single_long_prose_plain_text_mode(self):
        core = GeminiTranslatorCore(
            api_key="dummy-key",
            model="primary-m",
            fallback_model="fallback-m",
            min_call_interval=0.0,
        )
        seen_req = {}

        def fake_generate(model, contents, config):
            seen_req["contents"] = contents
            seen_req["mime"] = config.response_mime_type
            return SimpleNamespace(
                text="<title>Bảo trì buồng phản ứng</title>\nĐoạn dịch thuần văn bản mượt mà.",
                usage_metadata=None,
            )

        long_lore = (
            "<title>Reactor Cell Maintenance</title>\\n"
            "All onboard electronics on Penrose-type vessels are powered by the ship primary thermal nuclear power plant "
            "with five adjustable sealed reactor cells cooled by liquid coolant. Raising a fuel rod increases power output "
            "and temperature, so the control computer restricts fuel rod positions below a maximum average reactor temperature "
            "to prevent severe heat damage after every landing."
        )
        with patch.object(core.client.models, "generate_content", side_effect=fake_generate):
            out = core.translate_batch(
                [{"id": "1912", "cat": "Lore", "text": long_lore}],
                style_examples=[],
                matched_glossary={},
                rules_text="Tone trang nghiêm",
            )

        self.assertEqual(seen_req["mime"], "text/plain")
        self.assertNotIn('"items"', seen_req["contents"])
        self.assertIn("\nAll onboard", seen_req["contents"])
        self.assertEqual(
            out["1912"],
            "<title>Bảo trì buồng phản ứng</title>\\nĐoạn dịch thuần văn bản mượt mà.",
        )

    def test_resolve_safe_path(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ok = resolve_safe_path("sub/file.csv", tmpdir)
            self.assertTrue(ok.startswith(os.path.abspath(tmpdir)))
            with self.assertRaises(ValueError):
                resolve_safe_path("../outside.csv", tmpdir)


class TestApiAndPipeline(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base_dir = self.tmp.name
        self.input_root = os.path.join(self.base_dir, "data", "input")
        self.proj_dir = os.path.join(self.input_root, "DemoGame")
        os.makedirs(self.proj_dir, exist_ok=True)
        os.makedirs(os.path.join(self.base_dir, "config", "global"), exist_ok=True)

        csv_path = os.path.join(self.proj_dir, "DemoGame.csv")
        df = pd.DataFrame([
            {"STT": 1, "TIẾNG ANH": "Start Game", "TIẾNG VIỆT": "Bắt đầu", "DỊCH MÁY": "Bắt đầu"},
            {"STT": 1, "TIẾNG ANH": "Use Iron Sword", "TIẾNG VIỆT": "Dùng Kiếm Sắt", "DỊCH MÁY": "Sử dụng Kiếm Sắt"},
            {"STT": 2, "TIẾNG ANH": "Open <color=red>Door</color>", "TIẾNG VIỆT": "", "DỊCH MÁY": ""},
            {"STT": 2, "TIẾNG ANH": "Open <color=red>Door</color>", "TIẾNG VIỆT": "", "DỊCH MÁY": ""},
            {"STT": 3, "TIẾNG ANH": "Close Door", "TIẾNG VIỆT": "", "DỊCH MÁY": ""},
            {"STT": 4, "TIẾNG ANH": "100%", "TIẾNG VIỆT": "", "DỊCH MÁY": ""},
        ])
        df.to_csv(csv_path, index=False, encoding="utf-8-sig")
        with open(os.path.join(self.proj_dir, "glossary.json"), "w", encoding="utf-8") as f:
            json.dump({"Door": "Cánh cửa"}, f)

        self.patchers = [
            patch("src.config.BASE_DIR", self.base_dir),
            patch("src.pipeline.BASE_DIR", self.base_dir),
            patch("app.BASE_DIR", self.base_dir),
            patch("app.INPUT_ROOT_DIR", self.input_root),
            patch("src.config.SLEEP_BETWEEN_BATCHES", 0),
        ]
        for p in self.patchers:
            p.start()

    def tearDown(self):
        for p in reversed(self.patchers):
            p.stop()
        self.tmp.cleanup()

    def test_api_train_benchmark_save_and_security(self):
        client = TestClient(app_mod.app)

        res_bad = client.get("/api/load_csv", params={"project": "DemoGame", "file_rel_path": "../../etc/passwd"})
        self.assertEqual(res_bad.status_code, 400)

        res_bad_train = client.post("/api/run_train", json={"project": "DemoGame", "file_rel_path": "../secret.csv"})
        self.assertEqual(res_bad_train.status_code, 400)

        res_train = client.post("/api/run_train", json={"project": "DemoGame", "use_ai_style": False})
        self.assertEqual(res_train.status_code, 200, res_train.text)
        data_train = res_train.json()
        self.assertEqual(data_train["sample_count"], 2)
        self.assertEqual(data_train["manual_glossary_count"], 1)
        self.assertIn("untranslated_lines_checked", data_train["learning_stats"])

        # Kiểm tra /api/load_csv trả pack_config và /api/save_config lưu pack_config.json
        res_load = client.get("/api/load_csv", params={"project": "DemoGame"})
        self.assertEqual(res_load.status_code, 200, res_load.text)
        loaded_data = res_load.json()
        self.assertIn("pack_config", loaded_data)
        self.assertFalse(loaded_data["pack_config"]["qa_checks"]["strict_title_case"] is False)

        updated_pcfg = dict(loaded_data["pack_config"])
        updated_pcfg["qa_checks"] = {**updated_pcfg["qa_checks"], "strict_title_case": False}
        res_save_cfg = client.post("/api/save_config", json={
            "project": "DemoGame",
            "glossary": {"Door": "Cánh cửa"},
            "rules": "- Custom rule",
            "pack_config": updated_pcfg,
        })
        self.assertEqual(res_save_cfg.status_code, 200, res_save_cfg.text)
        self.assertTrue(res_save_cfg.json()["pack_config_saved"])
        self.assertFalse(client.get("/api/load_csv", params={"project": "DemoGame"}).json()["pack_config"]["qa_checks"]["strict_title_case"])

        res_bench = client.post("/api/run_benchmark", json={"project": "DemoGame"})
        self.assertEqual(res_bench.status_code, 200, res_bench.text)
        data_bench = res_bench.json()
        self.assertEqual(data_bench["paired_count"], 2)
        self.assertEqual(data_bench["exact_count"], 1)

        res_empty = client.post("/api/save_csv", json={
            "project": "DemoGame",
            "file_rel_path": "data/input/DemoGame/empty_out.csv",
            "columns": ["Original Text", "Best translation"],
            "rows": [],
        })
        self.assertEqual(res_empty.status_code, 200, res_empty.text)
        self.assertEqual(res_empty.json()["row_count"], 0)

    def test_translate_pipeline_reset_latest_and_dedupe(self):
        proj = ProjectConfig(self.proj_dir)
        pack_dir = os.path.join(proj.packs_dir, "knowledge_pack_20261201_000000")
        os.makedirs(pack_dir, exist_ok=True)
        with open(os.path.join(pack_dir, "rules.md"), "w", encoding="utf-8") as f:
            f.write("- Rule from pack")

        # Tạo file cũ trong latest/ và history/ để kiểm tra reset_latest chỉ xóa latest/
        stale_ckpt = os.path.join(proj.latest_dir, "checkpoint_latest.csv")
        with open(stale_ckpt, "w", encoding="utf-8") as f:
            f.write("stale")
        stale_old_csv = os.path.join(proj.latest_dir, "DemoGame_translated_old.csv")
        with open(stale_old_csv, "w", encoding="utf-8") as f:
            f.write("old")
        history_keep = os.path.join(proj.history_dir, "DemoGame_translated_keep.csv")
        with open(history_keep, "w", encoding="utf-8") as f:
            f.write("keep")

        captured = {}

        class FakeCore:
            def translate_batch(
                self,
                batch_items,
                style_examples,
                matched_glossary,
                rules_text,
                neighbor_context=None,
                project_meta=None,
                previous_translated=None,
                next_sources=None,
            ):
                if "items" not in captured:
                    captured["items"] = batch_items
                    captured["glossary"] = matched_glossary
                    captured["rules"] = rules_text
                    captured["prev"] = previous_translated
                    captured["next"] = next_sources
                # Chỉ trả kết quả cho dòng "2" (Open <color=red>Door</color>), cố tình bỏ sót dòng "4" (Close Door)
                return {it["id"]: "Mở [T0]Cánh cửa[T1]" for it in batch_items if it["id"] == "2"}

            def repair_batch(self, repair_items, matched_glossary, rules_text, project_meta=None):
                return {}

            def get_stats(self):
                return {"calls": 1, "avg_seconds_per_call": 0.1, "retries": 0, "prompt_tokens": 10, "output_tokens": 5, "thought_tokens": 0}

        with patch("src.pipeline.GeminiTranslatorCore", return_value=FakeCore()):
            result = run_translate_pipeline(proj, reset_latest=True)

        self.assertEqual(result["status"], "done")
        self.assertFalse(os.path.exists(stale_old_csv))
        self.assertTrue(os.path.exists(history_keep))
        self.assertEqual(captured["glossary"], {"Door": "Cánh cửa"})
        self.assertIn("- Rule from pack", captured["rules"])
        # 2 dòng trùng "Open <color=red>Door</color>" đều được điền
        self.assertEqual(result["completed_lines"], 2)
        self.assertEqual(result["empty_responses"], 1)

        df_out = pd.read_csv(result["output_path"], encoding="utf-8-sig").fillna("")
        self.assertEqual(df_out.at[2, "DỊCH MÁY"], "Mở <color=red>Cánh cửa</color>")
        self.assertEqual(df_out.at[3, "DỊCH MÁY"], "Mở <color=red>Cánh cửa</color>")
        self.assertEqual(df_out.at[4, "DỊCH MÁY"], "")
        self.assertEqual(df_out.at[5, "DỊCH MÁY"], "100%")

    def test_quality_upgrades_cpu_modules_and_rules_budget(self):
        prep = UniversalTextPreprocessor()
        self.assertEqual(prep.classify_category("Save"), "UI")
        self.assertEqual(prep.classify_category("Stun Prod: Releases high-voltage shock."), "Item/Skill")
        self.assertEqual(prep.classify_category('"Wait, don\'t open that door!"'), "Dialogue")

        post = TextPostprocessor()
        self.assertEqual(post.sanitize_short_ui_period("Save Game", "Lưu trò chơi.", "UI", prep), "Lưu trò chơi")
        self.assertEqual(post.sanitize_short_ui_period("Wait...", "Chờ đã...", "UI", prep), "Chờ đã...")
        cleaned_tags = post.strip_hallucinated_tags(
            "<title>Overview</title>\\n<page>Text",
            "<title>Tổng quan</title>\\n<page>Điều <i></i>hành <page>thêm [T9]",
        )
        self.assertEqual(cleaned_tags, "<title>Tổng quan</title>\\n<page>Điều hành thêm")

        # Dấu < trong biểu thức (<2nm) không được nuốt nhầm phần sau làm tag [T*]
        mono_masked, mono_map = prep.mask_tags(
            "<title>Monofilament Fiber</title>\\n<align=center>Diameter: <2nm average \\n<style=red>WARN</style>",
            preserve_semantic=True,
        )
        self.assertIn("Diameter: <2nm average \\n", mono_masked)
        self.assertEqual(mono_map, {"[T0]": "<align=center>", "[T1]": "<style=red>", "[T2]": "</style>"})

        # Chuẩn hóa raw newline thành \n literal và giữ trailing \n khớp nguồn
        self.assertEqual(
            post.normalize_newlines("Line 1\\nLine 2 \\n", "Dòng 1\\n\nDòng 2"),
            "Dòng 1\\nDòng 2 \\n",
        )

        # Kiểm tra QA bắt: tiêu đề <title> không viết hoa Title Case, sai hoa tên riêng mã hiệu, và thiếu \n
        case_nl_issues = post.validate_translation(
            source_text="<title>REPLIKA-KLStim-N Soforthilfe 2.0 ml Package Insert</title>\\nTake REPLIKA-KLStim-N now.",
            translated_text="<title>Tờ hướng dẫn sử dụng replika-klstim-n Soforthilfe 2.0 ml</title> Dùng replika-klstim-n ngay.",
            category="Lore",
            preprocessor=prep,
        )
        self.assertTrue(any("Title Case" in i for i in case_nl_issues))
        self.assertTrue(any("REPLIKA-KLStim-N" in i for i in case_nl_issues))
        self.assertTrue(any("thẻ xuống dòng" in i for i in case_nl_issues))

        # Kiểm tra QA phát hiện ngược lại: <title> bản gốc viết Sentence Case nhưng bản dịch lại viết hoa tràn lan Title Case
        over_cap_issues = post.validate_translation(
            source_text="<title>Mondfest celebrations canceled over safety concerns</title>\\nDetails follow.",
            translated_text="<title>Hủy Bỏ Lễ Hội Mondfest Do Quan Ngại Về An Toàn</title>\\nChi tiết bên dưới.",
            category="Lore",
            preprocessor=prep,
        )
        self.assertTrue(any("Sentence Case" in i for i in over_cap_issues))
        self.assertEqual(
            post.validate_translation(
                source_text="<title>Penrose emergency procedures appendix H</title>\\nRead carefully.",
                translated_text="<title>Phụ lục quy trình khẩn cấp Penrose H</title>\\nĐọc kỹ.",
                category="Lore",
                preprocessor=prep,
            ),
            [],
        )

        # Kiểm tra QA bắt lỗi bỏ sót không dịch phần chữ bên trong <title>...</title>
        untranslated_title_issues = post.validate_translation(
            source_text="<title>Replika Overview: ADLR</title>\\nDetails here.",
            translated_text="<title>Replika Overview: ADLR</title>\\nChi tiết ở đây.",
            category="Lore",
            preprocessor=prep,
            allowed_unchanged={"replika"},
        )
        self.assertTrue(any("chưa được dịch" in i for i in untranslated_title_issues))
        # Riêng <title> chỉ gồm 1 tên riêng/mã hiệu (vd <title>Prometheus</title>, <title>STAR S-2313</title>) được phép giữ nguyên
        self.assertEqual(
            post.validate_translation(
                source_text="<title>Prometheus</title>",
                translated_text="<title>Prometheus</title>",
                category="UI",
                preprocessor=prep,
            ),
            [],
        )

        issues = post.validate_translation(
            source_text="<b>Open Door</b>",
            translated_text="Please press Open something",
            matched_glossary={"Door": "Cánh cửa"},
            missing_tags=[],
            category="UI",
            preprocessor=prep,
        )
        self.assertTrue(any("Lệch số lượng" in i for i in issues))
        self.assertTrue(any("glossary" in i for i in issues))
        self.assertTrue(any("Sót cụm tiếng Anh" in i for i in issues))

        ui_long_issues = post.validate_translation(
            source_text="Load Game",
            translated_text="Nạp lại toàn bộ dữ liệu trò chơi đã lưu",
            category="UI",
            preprocessor=prep,
        )
        self.assertTrue(any("Nhãn UI quá dài" in i for i in ui_long_issues))

        df_eval = pd.DataFrame({
            "TIẾNG VIỆT": ["<b>Mở cửa</b>", "Hết đạn"],
            "DỊCH MÁY": ["<i>Mở cửa</i>", "Hết đạn"],
        })
        metrics = post.evaluate_alignment(df_eval, preprocessor=prep)
        self.assertIn("clean_avg_similarity", metrics)
        self.assertEqual(metrics["clean_avg_similarity"], 100.0)
        self.assertLess(metrics["avg_similarity"], 100.0)

        with tempfile.TemporaryDirectory() as tmpdir:
            gdir = os.path.join(tmpdir, "global")
            jdir = os.path.join(tmpdir, "game")
            os.makedirs(gdir, exist_ok=True)
            os.makedirs(jdir, exist_ok=True)
            with open(os.path.join(jdir, "glossary.json"), "w", encoding="utf-8") as f:
                json.dump({"Stun Prod": "Dùi cui điện"}, f, ensure_ascii=False)

            learner = MultiGameMemoryLearner(gdir, jdir, preprocessor=prep)
            matched = learner.get_matched_glossary(["Take both Stun Prods now."])
            self.assertEqual(matched, {"Stun Prod": "Dùi cui điện"})

            # Kiểm tra preserve_semantic=True: giữ nguyên <title>, \n, <page> nhưng vẫn mask <color=red>
            sem_masked, sem_map = prep.mask_tags(
                "<title>Reactor Cell</title>\\n<color=red>Warning</color> <page>Next",
                preserve_semantic=True,
            )
            self.assertEqual(sem_masked, "<title>Reactor Cell</title>\\n[T0]Warning[T1] <page>Next")
            self.assertEqual(sem_map, {"[T0]": "<color=red>", "[T1]": "</color>"})
            sem_ex_en, sem_ex_vi = prep.mask_example_pair(
                "<title>Reactor</title>\\n<style=red>Core</style>",
                "<title>Lò phản ứng</title>\\n<style=red>Lõi</style>",
                preserve_semantic=True,
            )
            self.assertEqual(sem_ex_en, "<title>Reactor</title>\\n[T0]Core[T1]")
            self.assertEqual(sem_ex_vi, "<title>Lò phản ứng</title>\\n[T0]Lõi[T1]")

            bank = [
                ("Use the keycard to unlock the elevator.", "Dùng thẻ từ để mở thang máy."),
                ("Pick up the flashlight on the desk.", "Nhặt đèn pin trên bàn."),
            ]
            examples = learner.retrieve_style_examples(["Use keycard for elevator door"], bank, top_k=5)
            self.assertEqual(len(examples), 1)
            self.assertIn("elevator", examples[0]["source"])
            # Khi câu nguồn mới hoàn toàn không đạt ngưỡng min_sim -> trả về [] để giảm nhiễu
            unrelated_examples = learner.retrieve_style_examples(["Reactor thermal coolant maintenance"], bank, top_k=5)
            self.assertEqual(unrelated_examples, [])

            # Câu Lore dài (>= 15 từ) không được kéo nhãn UI ngắn (<= 5 từ) làm nhiễu
            long_bank = [
                ("Select Fuel Cell", "Chọn Pin Nhiên Liệu"),
                (
                    "Penrose vessels rely on a nuclear reactor power system with liquid coolant and fuel cells.",
                    "Tàu Penrose vận hành bằng hệ thống lò phản ứng hạt nhân với chất làm mát lỏng và các buồng phản ứng.",
                ),
            ]
            long_ex = learner.retrieve_style_examples(
                [
                    "Reactor cell maintenance manual for Penrose vessels powered by thermal nuclear power plant coolant and fuel rods."
                ],
                long_bank,
                top_k=5,
            )
            self.assertEqual(len(long_ex), 1)
            self.assertIn("Penrose vessels", long_ex[0]["source"])

            distiller = KnowledgeDistiller(api_key="")
            md = distiller.render_markdown_rules("Signalis", {
                "granular_statistics": {
                    "by_category": {
                        "UI_and_Labels": {"total_lines": 10, "length_expansion_ratio": 1.9, "avg_en_words": 2.0, "avg_vi_words": 3.8, "sentence_split_ratio": 1.0},
                        "Dialogue": {"total_lines": 10, "length_expansion_ratio": 1.5, "avg_en_words": 10.0, "avg_vi_words": 15.0, "sentence_split_ratio": 1.0},
                    }
                }
            })
            self.assertIn("Chất lượng, độ chính xác và sự tự nhiên quan trọng hơn độ giãn nở từ", md)
            self.assertIn("tránh vượt quá mức tham khảo ~1.9x", md)
            self.assertIn("tránh vượt quá mức tham khảo ~1.5x", md)

    def test_translate_pipeline_qa_repair_context_and_unambiguous_tm(self):
        in_dir = os.path.join(self.input_root, "DemoQA")
        os.makedirs(in_dir, exist_ok=True)
        with open(os.path.join(in_dir, "glossary.json"), "w", encoding="utf-8") as f:
            json.dump({"Door": "Cánh cửa"}, f, ensure_ascii=False)

        df_in = pd.DataFrame({
            "TIẾNG ANH": ["Door", "Door", "Open Door", "<title>Report</title>\\n<color=red>Close</color> <page>End"],
            "TIẾNG VIỆT": ["Cánh cửa", "Cửa", "", ""],
        })
        df_in.to_csv(os.path.join(in_dir, "DemoQA.csv"), index=False, encoding="utf-8-sig")

        proj = ProjectConfig(in_dir)
        calls = {"repair": 0, "prev": None, "next": None, "cats": [], "texts": []}

        class FakeRepairCore:
            def translate_batch(
                self,
                batch_items,
                style_examples,
                matched_glossary,
                rules_text,
                neighbor_context=None,
                project_meta=None,
                previous_translated=None,
                next_sources=None,
            ):
                calls["prev"] = previous_translated
                calls["next"] = next_sources
                calls["cats"] = [it.get("cat") for it in batch_items]
                calls["texts"] = [it.get("text") for it in batch_items]
                # Cố tình trả về bản dịch thiếu glossary ở dòng 2 và tự ý chèn <i></i>, <page> thừa ở dòng 3
                return {
                    "2": "Mở lối vào",
                    "3": "<title>Báo cáo</title>\\n[T0]Đóng[T1] <page>Điều <i></i>hành <page>Kết thúc",
                }

            def repair_batch(self, repair_items, matched_glossary, rules_text, project_meta=None):
                calls["repair"] += 1
                return {it["id"]: "Mở Cánh cửa" for it in repair_items}

            def get_stats(self):
                return {"calls": 2, "avg_seconds_per_call": 0.1, "retries": 0, "prompt_tokens": 10, "output_tokens": 5, "thought_tokens": 0}

        with patch("src.pipeline.GeminiTranslatorCore", return_value=FakeRepairCore()):
            result = run_translate_pipeline(proj, reset_latest=True, reuse_exact_matches=True, auto_repair_qa=True)

        self.assertEqual(result["status"], "done")
        self.assertEqual(calls["repair"], 1)
        self.assertEqual(result["qa_repaired"], 1)
        self.assertEqual(result["qa_warnings"], 0)
        self.assertTrue(all(c in {"UI", "Item/Skill", "Dialogue", "Lore"} for c in calls["cats"]))
        # <title>, \n, <page> phải được giữ nguyên để model hiểu ngữ cảnh; <color=red> được mask [T0]
        self.assertIn("<title>Report</title>\\n[T0]Close[T1] <page>End", calls["texts"])
        self.assertIsInstance(calls["prev"], list)
        df_out = pd.read_csv(result["output_path"], encoding="utf-8-sig").fillna("")
        self.assertEqual(list(df_out.columns), ["TIẾNG ANH", "TIẾNG VIỆT", "DỊCH MÁY"])
        self.assertEqual(df_out.at[2, "DỊCH MÁY"], "Mở Cánh cửa")
        self.assertEqual(df_out.at[3, "DỊCH MÁY"], "<title>Báo cáo</title>\\n<color=red>Đóng</color> <page>Điều hành Kết thúc")
        # TM "Door" có 2 nghĩa ("Cánh cửa" và "Cửa") nên không tự động copy sang DỊCH MÁY
        self.assertEqual(df_out.at[0, "DỊCH MÁY"], "")

    def test_project_agnostic_pack_config_train_and_qa_override(self):
        in_dir = os.path.join(self.input_root, "FantasyRPG")
        os.makedirs(in_dir, exist_ok=True)
        df_in = pd.DataFrame({
            "TIẾNG ANH": [
                "<title>Arcane Guild</title>\\nVisit the Silver Spire today.",
                "<title>Iron Forge</title>\\nBuy from the Silver Spire merchant.",
                "<title>Moon Shrine</title>\\nRest at the Ancient Altar now.",
                "<title>Crystal Cavern Entrance</title>\\nEnter the dark cavern very carefully now.",
            ],
            "TIẾNG VIỆT": [
                "<title>hội pháp sư</title>\\nGhé thăm Tháp Bạc hôm nay.",
                "<title>lò rèn sắt</title>\\nMua từ thương nhân Tháp Bạc.",
                "<title>điện mặt trăng</title>\\nNghỉ tại Bàn Thờ Cổ ngay.",
                "",
            ],
        })
        df_in.to_csv(os.path.join(in_dir, "FantasyRPG.csv"), index=False, encoding="utf-8-sig")

        proj = ProjectConfig(in_dir)
        train_res = run_train_pipeline(proj, use_ai_style=False)
        self.assertEqual(train_res["status"], "ok")
        pack_cfg_path = train_res["pack_config_path"]
        self.assertTrue(os.path.isfile(pack_cfg_path))

        with open(pack_cfg_path, "r", encoding="utf-8") as f:
            pack_cfg = json.load(f)
        self.assertEqual(pack_cfg["project"], "FantasyRPG")
        self.assertEqual(pack_cfg["newline_style"], "escaped")
        # Cả 3 mẫu <title> đều viết thường -> pack_config tự học strict_title_case=False
        self.assertFalse(pack_cfg["qa_checks"]["strict_title_case"])
        self.assertTrue(pack_cfg["qa_checks"]["strict_newline_count"])
        self.assertIn("Silver Spire", pack_cfg["capitalization_summary"]["mid_sentence_capitalized_terms"])

        # MultiGameMemoryLearner phải bỏ qua pack_config.json (không nạp nhầm thành glossary)
        learner = MultiGameMemoryLearner(proj.global_config_dir, in_dir, pack_config_dir=train_res["pack_abs_dir"])
        self.assertEqual(learner.glossary, {})
        self.assertIn("Capitalization & Formatting", train_res["rules_preview"])
        self.assertIn("Silver Spire", train_res["rules_preview"])

        # Khi dịch với pack_config (strict_title_case=False), tiêu đề viết thường sẽ không bị gắn cờ QA sửa lại
        calls = {"repair": 0}

        class FakePackCore:
            def translate_batch(
                self,
                batch_items,
                style_examples,
                matched_glossary,
                rules_text,
                neighbor_context=None,
                project_meta=None,
                previous_translated=None,
                next_sources=None,
            ):
                return {"3": "<title>lối vào hang pha lê</title>\\nHãy bước vào hang tối thật cẩn thận."}

            def repair_batch(self, repair_items, matched_glossary, rules_text, project_meta=None):
                calls["repair"] += 1
                return {}

            def get_stats(self):
                return {"calls": 1, "avg_seconds_per_call": 0.1, "retries": 0, "prompt_tokens": 10, "output_tokens": 5, "thought_tokens": 0}

        with patch("src.pipeline.GeminiTranslatorCore", return_value=FakePackCore()):
            tr_res = run_translate_pipeline(proj, reset_latest=True, auto_repair_qa=True)

        self.assertEqual(tr_res["status"], "done")
        self.assertEqual(calls["repair"], 0)
        self.assertEqual(tr_res["qa_warnings"], 0)

    def test_blind_eval_mode_retranslates_without_leakage_and_pack_benchmark(self):
        in_dir = os.path.join(self.input_root, "BlindEvalGame")
        os.makedirs(in_dir, exist_ok=True)
        # Tạo bản dịch tay ban đầu rồi train thành knowledge_pack
        df_train = pd.DataFrame({
            "TIẾNG ANH": [
                "Open the rusted iron gate now",
                "Close the heavy wooden door",
                "Pick up the rusted iron key",
            ],
            "TIẾNG VIỆT": [
                "Mở cổng sắt gỉ ngay",
                "Đóng cánh cửa gỗ nặng",
                "Nhặt chìa khóa sắt gỉ lên",
            ],
        })
        df_train.to_csv(os.path.join(in_dir, "BlindEvalGame.csv"), index=False, encoding="utf-8-sig")
        proj = ProjectConfig(in_dir)
        run_train_pipeline(proj, use_ai_style=False)

        # Trường hợp 1: người dùng giữ nguyên cột TIẾNG VIỆT và bật kiểm thử (reuse_exact_matches=False, include_human_rows=True)
        # -> phải dịch lại cả 3 dòng, KHÔNG copy kho mẫu, và KHÔNG lộ đáp án trùng gốc trong style_examples
        seen_examples = []
        seen_prev = []

        class FakeBlindCore:
            def translate_batch(
                self,
                batch_items,
                style_examples,
                matched_glossary,
                rules_text,
                neighbor_context=None,
                project_meta=None,
                previous_translated=None,
                next_sources=None,
            ):
                seen_examples.extend(style_examples)
                seen_prev.extend(previous_translated or [])
                return {it["id"]: f"AI dịch {it['id']}" for it in batch_items}

            def repair_batch(self, repair_items, matched_glossary, rules_text, project_meta=None):
                return {}

            def get_stats(self):
                return {"calls": 1, "avg_seconds_per_call": 0.1, "retries": 0, "prompt_tokens": 10, "output_tokens": 5, "thought_tokens": 0}

        with patch("src.pipeline.GeminiTranslatorCore", return_value=FakeBlindCore()):
            tr_res = run_translate_pipeline(
                proj,
                reset_latest=True,
                reuse_exact_matches=False,
                include_human_rows=True,
                auto_repair_qa=False,
            )

        self.assertEqual(tr_res["reused_from_memory"], 0)
        self.assertEqual(tr_res["completed_lines"], 3)
        # Không câu nào trong batch_en_raw được phép lọt vào human_style_examples hoặc ctx_before từ hum_l
        batch_sources = set(df_train["TIẾNG ANH"].tolist())
        self.assertFalse(any(ex["source"] in batch_sources for ex in seen_examples))
        self.assertEqual(seen_prev, [])

        # Trường hợp 2: người dùng đã xóa cột TIẾNG VIỆT trong file nguồn nhưng vẫn muốn benchmark với 3 câu trong knowledge_pack
        df_cleared = df_train.copy()
        df_cleared["TIẾNG VIỆT"] = ""
        df_cleared["DỊCH MÁY"] = ["Mở cổng sắt gỉ ngay", "Đóng cửa gỗ nặng", "Nhặt chìa sắt gỉ"]
        cleared_rel = "data/input/BlindEvalGame/cleared_eval.csv"
        df_cleared.to_csv(os.path.join(self.base_dir, cleared_rel), index=False, encoding="utf-8-sig")

        bench = run_benchmark_pipeline(proj, file_rel_path=cleared_rel)
        self.assertEqual(bench["status"], "ok")
        self.assertEqual(bench["paired_count"], 3)
        self.assertEqual(bench["pack_reference_used"], 3)
        self.assertEqual(bench["exact_count"], 1)

    def test_suggested_glossary_requires_remaining_untranslated_lines(self):
        in_dir = os.path.join(self.input_root, "GlossaryFilterGame")
        os.makedirs(in_dir, exist_ok=True)
        # Blood Vial & Soul Shard đều xuất hiện >= 3 dòng đã dịch; nhưng chỉ còn 1 dòng trống chứa 'Blood Vials' (số nhiều)
        df = pd.DataFrame({
            "TIẾNG ANH": [
                "Use Blood Vial to heal",
                "Drink Blood Vial now",
                "Found a Blood Vial",
                "Collect Soul Shard here",
                "Break Soul Shard now",
                "Craft a Soul Shard",
                "Take both Blood Vials inside",   # dòng trống duy nhất
            ],
            "TIẾNG VIỆT": [
                "Dùng Bình Máu để hồi",
                "Uống Bình Máu ngay",
                "Tìm thấy Bình Máu",
                "Thu thập Mảnh Linh Hồn tại đây",
                "Phá Mảnh Linh Hồn ngay",
                "Chế tạo Mảnh Linh Hồn",
                "",
            ],
        })
        df.to_csv(os.path.join(in_dir, "GlossaryFilterGame.csv"), index=False, encoding="utf-8-sig")

        proj = ProjectConfig(in_dir)
        res = run_train_pipeline(proj, use_ai_style=False)
        self.assertIn("Blood Vial", res["suggested_glossary"])
        self.assertNotIn("Soul Shard", res["suggested_glossary"])
        with open(os.path.join(res["pack_abs_dir"], "glossary_suggested.json"), "r", encoding="utf-8") as f:
            exported = json.load(f)
        self.assertEqual(list(exported.keys()), ["Blood Vial"])

        # Khi không còn bất kỳ dòng trống nào -> gợi ý glossary phải là rỗng
        df_full = df.copy()
        df_full.at[6, "TIẾNG VIỆT"] = "Lấy cả hai Bình Máu bên trong"
        df_full.to_csv(os.path.join(in_dir, "GlossaryFilterGame.csv"), index=False, encoding="utf-8-sig")
        res_full = run_train_pipeline(proj, use_ai_style=False)
        self.assertEqual(res_full["suggested_glossary"], {})

    def test_long_prose_empty_response_falls_back_to_json_mode(self):
        in_dir = os.path.join(self.input_root, "FallbackProseGame")
        os.makedirs(in_dir, exist_ok=True)
        long_text = (
            "<title>Emergency Manual</title>\\n"
            + " ".join(["Important technical procedure sentence for testing fallback."] * 9)
        )
        pd.DataFrame({
            "TIẾNG ANH": [long_text],
            "TIẾNG VIỆT": [""],
        }).to_csv(os.path.join(in_dir, "FallbackProseGame.csv"), index=False, encoding="utf-8-sig")

        proj = ProjectConfig(in_dir)
        call_tunings = []

        class FakeProseFallbackCore:
            def translate_batch(
                self,
                batch_items,
                style_examples,
                matched_glossary,
                rules_text,
                neighbor_context=None,
                project_meta=None,
                previous_translated=None,
                next_sources=None,
            ):
                tuning = (project_meta or {}).get("_translation_tuning") or {}
                call_tunings.append(tuning.get("single_long_prose_min_words", 38))
                # Lần đầu (plain text) trả rỗng; lần 2 (JSON fallback với min_words=10**9) trả kết quả hợp lệ
                if len(call_tunings) == 1:
                    return {}
                return {"0": "<title>Sổ Tay Khẩn Cấp</title>\\nBản dịch dự phòng."}

            def repair_batch(self, repair_items, matched_glossary, rules_text, project_meta=None):
                return {}

            def get_stats(self):
                return {"calls": 2, "avg_seconds_per_call": 0.1, "retries": 0, "prompt_tokens": 10, "output_tokens": 5, "thought_tokens": 0}

        with patch("src.pipeline.GeminiTranslatorCore", return_value=FakeProseFallbackCore()):
            res = run_translate_pipeline(proj, reset_latest=True, auto_repair_qa=False)

        self.assertEqual(res["completed_lines"], 1)
        self.assertEqual(call_tunings, [38, 10**9])

    def test_few_shot_excludes_overly_long_lines(self):
        prep = UniversalTextPreprocessor()
        distiller = KnowledgeDistiller(api_key="", use_ai_style=False, preprocessor=prep)

        short_en = "Open the reactor door gently."
        short_vi = "Mở nhẹ cánh cửa lò phản ứng."
        over_400_words_en = " ".join(["word"] * 405)
        over_400_words_vi = " ".join(["từ"] * 405)
        over_2000_chars_en = "longtoken " * 210  # ~2100 ký tự nhưng chỉ 210 từ

        bank = [
            (short_en, short_vi, set(short_en.lower().split())),
            (short_en, short_vi, set(short_en.lower().split())),  # trùng y hệt -> loại khỏi JSON mẫu
            ("<color=red>100%</color>", "<color=red>100%</color>", {"100"}),  # chỉ tag/số -> loại
            (over_400_words_en, over_400_words_vi, {"word"}),
            (over_2000_chars_en.strip(), "Bản dịch ngắn vừa", {"longtoken"}),
        ]

        pack = distiller.distill_learned_knowledge("CapDemo", bank, existing_glossary={}, use_ai_style=False)
        self.assertEqual(len(pack["golden_few_shot_pairs"]), 1)
        self.assertEqual(pack["golden_few_shot_pairs"][0]["en"], short_en)
        self.assertEqual(pack["learning_stats"]["skipped_few_shot_duplicate_lines"], 1)
        self.assertEqual(pack["learning_stats"]["skipped_few_shot_non_translatable"], 1)
        self.assertEqual(pack["learning_stats"]["skipped_long_few_shot_pairs"], 2)

        pcfg = distiller.build_pack_config("CapDemo", pack)
        self.assertEqual(pcfg["translation_tuning"]["max_example_words"], 400)
        self.assertEqual(pcfg["translation_tuning"]["max_example_chars"], 2000)

        with tempfile.TemporaryDirectory() as tmpdir:
            learner = MultiGameMemoryLearner(tmpdir, tmpdir, preprocessor=prep)
            res_ex = learner.retrieve_style_examples(
                ["Open the reactor door carefully", "longtoken word"],
                bank,
                top_k=5,
                min_sim=0.10,
            )
            sources = [x["source"] for x in res_ex]
            self.assertIn(short_en, sources)
            self.assertNotIn(over_400_words_en, sources)
            self.assertNotIn(over_2000_chars_en.strip(), sources)

    def test_adaptive_rpm_batch_threshold_tiered_qa_and_benchmark_report(self):
        # 1. Adaptive RPM pacing: nới giãn nhịp khi gặp 429 và giảm dần sau chuỗi thành công
        core = GeminiTranslatorCore(
            api_key="dummy-key",
            model="m-main",
            fallback_model="m-fb",
            min_call_interval=0.5,
        )
        core._note_overload("m-main", 429)
        bumped = core._adaptive_interval
        self.assertGreater(bumped, 0.5)
        for _ in range(4):
            core._note_success("m-main")
        self.assertLess(core._adaptive_interval, bumped)

        # 2. Dynamic batching với SINGLE_LORE_THRESHOLD=120: 2 đoạn 70 từ gom chung lô, đoạn 130 từ tách riêng
        prep = UniversalTextPreprocessor()
        df_b = pd.DataFrame({
            "TIẾNG ANH": [
                " ".join(["alpha"] * 70),
                " ".join(["beta"] * 70),
                " ".join(["gamma"] * 130),
            ]
        })
        batches = build_dynamic_batches(
            df_b,
            [0, 1, 2],
            "TIẾNG ANH",
            max_words=400,
            max_lines=30,
            preprocessor=prep,
            single_lore_threshold=120,
        )
        self.assertEqual(batches, [[0, 1], [2]])

        # 3. QA 2 mức: cảnh báo mềm (UI dài) chỉ ghi nhận cảnh báo, KHÔNG đốt thêm API call repair_batch
        post = TextPostprocessor()
        crit, soft = post.validate_translation_tiered(
            source_text="Load Game",
            translated_text="Nạp lại toàn bộ dữ liệu trò chơi đã lưu",
            category="UI",
            preprocessor=prep,
        )
        self.assertEqual(crit, [])
        self.assertEqual(len(soft), 1)

        in_dir = os.path.join(self.input_root, "TieredQAGame")
        os.makedirs(in_dir, exist_ok=True)
        pd.DataFrame({
            "TIẾNG ANH": ["Load Game"],
            "TIẾNG VIỆT": [""],
        }).to_csv(os.path.join(in_dir, "TieredQAGame.csv"), index=False, encoding="utf-8-sig")
        proj = ProjectConfig(in_dir)
        repair_calls = {"n": 0}

        class SoftOnlyCore:
            def translate_batch(self, batch_items, *args, **kwargs):
                return {"0": "Nạp lại toàn bộ dữ liệu trò chơi đã lưu"}

            def repair_batch(self, *args, **kwargs):
                repair_calls["n"] += 1
                return {}

            def get_stats(self):
                return {"calls": 1, "avg_seconds_per_call": 0.1, "retries": 0, "prompt_tokens": 5, "output_tokens": 5, "thought_tokens": 0}

        with patch("src.pipeline.GeminiTranslatorCore", return_value=SoftOnlyCore()):
            tr_res = run_translate_pipeline(proj, reset_latest=True, auto_repair_qa=True)
        self.assertEqual(repair_calls["n"], 0)
        self.assertEqual(tr_res["qa_warnings"], 1)

        # 4. Module src.benchmark_report: xuất HTML sạch (không lỗi escape) và patch tự học
        df_bench = pd.DataFrame({
            "TIẾNG ANH": ["Save Game", "Exit Game"],
            "TIẾNG VIỆT": ["Lưu Trò Chơi", "Thoát Game"],
            "DỊCH MÁY": ["Lưu Trò Chơi", "Rời Trò Chơi"],
        })
        df_bench.to_csv(proj.input_csv_path, index=False, encoding="utf-8-sig")
        bench_res = run_benchmark_pipeline(proj, include_all_rows=True)
        latest_html, bench_html = export_benchmark_html(proj, bench_res)
        self.assertTrue(os.path.isfile(latest_html))
        self.assertTrue(os.path.isfile(bench_html))
        with open(latest_html, "r", encoding="utf-8") as f:
            html_txt = f.read()
        self.assertIn("TieredQAGame", html_txt)
        self.assertNotIn("__ALL_ROWS_JSON__", html_txt)

        class FakeFeedbackCore:
            def generate_json(self, *args, **kwargs):
                return {
                    "summary": "Lệch động từ thoát",
                    "new_glossary_terms": {"Exit Game": "Thoát Game"},
                    "new_rules_to_append": ["Dịch 'Exit Game' là 'Thoát Game'"],
                }

        patch_res = run_feedback_patch(proj, bench_res, auto_apply=True, api_key="dummy", core=FakeFeedbackCore())
        self.assertEqual(patch_res["status"], "ok")
        self.assertTrue(patch_res["applied"])
        with open(proj.glossary_path, "r", encoding="utf-8") as f:
            self.assertEqual(json.load(f).get("Exit Game"), "Thoát Game")


if __name__ == "__main__":
    unittest.main(verbosity=2)
