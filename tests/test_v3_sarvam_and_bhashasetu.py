"""Comprehensive tests for ROADGUARD AI 3.0: Sarvam AI, BhashaSetu, Voice-to-Action & RBAC."""

from __future__ import annotations

import json
import unittest
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from backend.main import app
from backend.services import road_service
from database.init_db import init_database
from geospatial.geometry_features import filter_segments_by_bounds
from geospatial.hotspots import cluster_complaints_dbscan
from integrations.sarvam_ai import SarvamClient
from intelligence.complaint_workflow import VoiceToActionComplaintEngine
from intelligence.copilot_rag import RoadSafetyCopilotRAG
from intelligence.multilingual import MultilingualService, detect_script_language


class TestV3SarvamAndBhashaSetu(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        init_database()
        cls.client = TestClient(app)

    def test_language_script_detection_and_term_preservation(self):
        self.assertEqual(detect_script_language("मेरे गाँव की सड़क पर गड्ढे हैं।"), "hi-IN")
        self.assertEqual(detect_script_language("আমাদের এলাকার রাস্তা খুব খারাপ।"), "bn-IN")
        self.assertEqual(detect_script_language("Highway par streetlights nahi hain."), "hinglish")

        protected, mapping = SarvamClient._protect_road_terms("Pothole on NH-48 near RG-NH48-001 at 60 km/h")
        restored = SarvamClient._restore_road_terms(protected, mapping)
        self.assertIn("NH-48", restored)
        self.assertIn("RG-NH48-001", restored)
        self.assertIn("60 km/h", restored)

    def test_sarvam_offline_fallback_and_unsupported_tts(self):
        client = SarvamClient(api_key="")
        stt = client.speech_to_text(b"RIFF....WAVEfmt ", "sample.wav")
        self.assertFalse(stt["available"])
        self.assertEqual(stt["provider_mode"], "offline_fallback")

        tts_unsup = client.text_to_speech("Test", target_language_code="as-IN")
        self.assertFalse(tts_unsup["tts_supported"])
        self.assertEqual(tts_unsup["provider_mode"], "text_only_fallback")

        with self.assertRaises(ValueError):
            client.speech_to_text(b"", "empty.wav")
        with self.assertRaises(ValueError):
            client.speech_to_text(b"123", "bad.txt")

    def test_sarvam_live_mocked_stt_translate_tts_and_quota_429(self):
        client = SarvamClient(api_key="test-key-not-real")

        mock_resp_stt = MagicMock(status_code=200)
        mock_resp_stt.json.return_value = {
            "request_id": "req-1",
            "transcript": "मेरे गाँव की सड़क पर गड्ढे हैं।",
            "language_code": "hi-IN",
        }
        with patch("integrations.sarvam_ai.requests.request", return_value=mock_resp_stt):
            res = client.speech_to_text(b"RIFF0000", "hi.wav", mode="transcribe")
            self.assertTrue(res["available"])
            self.assertEqual(res["language_code"], "hi-IN")

        # Quota 429 graceful error fallback
        mock_resp_429 = MagicMock(status_code=429, text="rate limit")
        with patch("integrations.sarvam_ai.requests.request", return_value=mock_resp_429):
            res_q = client.text_to_speech("नमस्ते", target_language_code="hi-IN")
            self.assertFalse(res_q["available"])
            self.assertEqual(res_q["provider_mode"], "error_fallback")
            self.assertEqual(client.get_usage_stats()["counters"]["quota_hits"], 1)

    def test_end_to_end_bhashasetu_complaint_privacy_and_duplicates(self):
        engine = VoiceToActionComplaintEngine(ml_service=MultilingualService(SarvamClient(api_key="")))
        # Missing GPS consent must NOT store coordinates
        reg1 = engine.register_complaint(
            original_text="NH-66 par bahut gaddhe aur paani bhara hai.",
            language_code="hinglish",
            segment_id="RG-MH66-009",
            latitude=17.9125,
            longitude=73.4712,
            location_consent=False,
            generate_voice_confirmation=True,
        )
        cmp1 = reg1["complaint"]
        self.assertEqual(cmp1["status"], "Submitted")  # Never auto-verified
        self.assertEqual(cmp1["voice_retained_seconds"], 0)
        self.assertIsNone(cmp1["latitude"])
        self.assertEqual(cmp1["location_consent"], 0)

        # Duplicate check on same segment & category
        reg2 = engine.register_complaint(
            original_text="NH-66 Kashedi ghat has deep potholes again.",
            language_code="en-IN",
            category_override=cmp1["category"],
            segment_id="RG-MH66-009",
            location_consent=True,
            latitude=17.9125,
            longitude=73.4712,
            generate_voice_confirmation=False,
        )
        self.assertIsNotNone(reg2["duplicate_warning"])
        self.assertEqual(reg2["complaint"]["duplicate_of_id"], cmp1["id"])

    def test_india_state_district_filter_and_complaint_clustering(self):
        segments = road_service.list_road_segments_enriched()
        mh = filter_segments_by_bounds(segments, state="Maharashtra")
        self.assertTrue(all(s["state"] == "Maharashtra" for s in mh))
        self.assertGreaterEqual(len(mh), 1)

        complaints = road_service.list_complaints()
        cl = cluster_complaints_dbscan(complaints, eps_km=5.0, min_samples=1)
        self.assertGreater(cl["clusters_count"], 0)

    def test_multilingual_copilot_hindi_query(self):
        segments = road_service.list_road_segments_enriched()
        hazards = road_service.list_hazard_reports()
        complaints = road_service.list_complaints()
        copilot = RoadSafetyCopilotRAG(segments=segments, hazards=hazards, complaints=complaints)

        ans_hi = copilot.answer("मेरे जिले की सबसे खतरनाक सड़कें कौन सी हैं?")
        self.assertEqual(ans_hi["detected_language"], "hi-IN")
        self.assertGreater(len(ans_hi["evidence"]), 0)

        ans_cmp = copilot.answer("कौन से road segments पर सबसे ज्यादा verified complaints हैं?")
        self.assertGreater(len(ans_cmp["evidence"]), 0)

    def test_v3_api_routes_and_admin_rbac(self):
        r_status = self.client.get("/api/v1/multilingual/status")
        self.assertEqual(r_status.status_code, 200)
        self.assertEqual(r_status.json()["voice_retention_seconds"], 0)

        r_cmp = self.client.get("/api/v1/complaints")
        self.assertEqual(r_cmp.status_code, 200)
        self.assertGreater(r_cmp.json()["count"], 0)

        # Citizen cannot list all users (RBAC 403)
        cit_login = self.client.post("/api/v1/auth/login", json={"username": "citizen", "password": "Citizen@RoadGuard1!"})
        cit_tok = cit_login.json()["access_token"]
        r_users_forbidden = self.client.get("/api/v1/users", headers={"Authorization": f"Bearer {cit_tok}"})
        self.assertEqual(r_users_forbidden.status_code, 403)

        # Admin can list users without password_hash
        adm_login = self.client.post("/api/v1/auth/login", json={"username": "admin", "password": "Admin@RoadGuard1!"})
        adm_tok = adm_login.json()["access_token"]
        r_users_ok = self.client.get("/api/v1/users", headers={"Authorization": f"Bearer {adm_tok}"})
        self.assertEqual(r_users_ok.status_code, 200)
        self.assertNotIn("password_hash", json.dumps(r_users_ok.json()))


if __name__ == "__main__":
    unittest.main()
