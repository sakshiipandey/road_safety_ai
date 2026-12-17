"""
ROADGUARD AI 3.0 — Phase 3 & 4: BhashaSetu Voice-to-Action Complaint Workflow.

End-to-end multilingual citizen registration:
1. Optional ephemeral voice audio -> Saaras v4 STT (0s audio retention).
2. Language identification + Sarvam 105B / deterministic NLP understanding.
3. Missing-info check & explicit GPS consent validation.
4. Optional photo attachment -> EXIF stripping + CV hazard triage.
5. Spatial + category duplicate detection.
6. Complaint ID generation (`RG-CMP-YYYY-XXXX`), DB persistence (status=`Submitted`),
   and Bulbul v4 Flash spoken confirmation.
"""

from __future__ import annotations

import html
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from computer_vision.inference import inspect_road_image
from computer_vision.preprocessing import validate_and_sanitize_image
from database.connection import get_db
from geospatial.geometry_features import haversine_km
from intelligence.multilingual import MultilingualService

COMPLAINT_STATUSES: List[str] = [
    "Submitted",
    "Under Review",
    "Verified",
    "Assigned",
    "In Progress",
    "Resolved",
    "Rejected",
]


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class VoiceToActionComplaintEngine:
    """Orchestrates multilingual citizen complaint intake, deduplication, and TTS confirmation."""

    def __init__(self, ml_service: Optional[MultilingualService] = None) -> None:
        self.ml_service = ml_service or MultilingualService()

    def preview_complaint(
        self,
        *,
        text: Optional[str] = None,
        audio_bytes: Optional[bytes] = None,
        audio_filename: str = "voice.wav",
        language_code: str = "auto",
        stt_mode: str = "transcribe",
    ) -> Dict[str, Any]:
        """Step 1–7: Transcribe voice (if supplied) and parse structured complaint preview."""
        stt_result = None
        final_text = (text or "").strip()

        if audio_bytes:
            stt_result = self.ml_service.transcribe_citizen_audio(
                audio_bytes=audio_bytes,
                filename=audio_filename,
                lang_code=language_code,
                mode=stt_mode,
            )
            if stt_result.get("transcript"):
                final_text = stt_result["transcript"]
            if stt_result.get("language_code") and language_code == "auto":
                language_code = stt_result["language_code"]

        if not final_text:
            return {
                "ready": False,
                "stt_result": stt_result,
                "error": (
                    stt_result.get("message")
                    if stt_result and stt_result.get("message")
                    else "No speech transcript or complaint text provided."
                ),
            }

        understood = self.ml_service.understand_complaint(
            final_text, language_hint=language_code
        )
        return {
            "ready": True,
            "stt_result": stt_result,
            "voice_retained_seconds": 0,  # Audio discarded immediately after transcription
            "understanding": understood,
        }

    def check_duplicate(
        self,
        *,
        category: str,
        segment_id: Optional[str],
        latitude: Optional[float],
        longitude: Optional[float],
    ) -> Optional[Dict[str, Any]]:
        """Identify active non-rejected/resolved duplicate complaints near same location & category."""
        with get_db() as conn:
            rows = conn.execute(
                """
                SELECT id, complaint_code, segment_id, latitude, longitude, category, status, created_at
                FROM complaints
                WHERE category = ? AND status NOT IN ('Resolved', 'Rejected')
                ORDER BY id DESC
                """,
                (category,),
            ).fetchall()

        for row in rows:
            rec = dict(row)
            if segment_id and rec.get("segment_id") == segment_id:
                return rec
            if (
                latitude is not None
                and longitude is not None
                and rec.get("latitude") is not None
                and rec.get("longitude") is not None
            ):
                if (
                    haversine_km(
                        float(latitude),
                        float(longitude),
                        float(rec["latitude"]),
                        float(rec["longitude"]),
                    )
                    <= 1.0
                ):
                    return rec
        return None

    def register_complaint(
        self,
        *,
        original_text: str,
        language_code: str = "auto",
        category_override: Optional[str] = None,
        severity_override: Optional[str] = None,
        segment_id: Optional[str] = None,
        state: str = "Karnataka",
        district: str = "Unspecified District",
        city: str = "Rural Corridor",
        latitude: Optional[float] = None,
        longitude: Optional[float] = None,
        location_consent: bool = False,
        photo_bytes: Optional[bytes] = None,
        photo_filename: str = "road.jpg",
        speaker: str = "shubh",
        user_id: Optional[int] = None,
        generate_voice_confirmation: bool = True,
    ) -> Dict[str, Any]:
        """Execute full Voice-to-Action complaint persistence and spoken confirmation."""
        cleaned_text = html.escape((original_text or "").strip(), quote=True)
        if len(cleaned_text) < 4:
            raise ValueError("Complaint text must be at least 4 characters.")

        parsed = self.ml_service.understand_complaint(cleaned_text, language_hint=language_code)
        detected_lang = parsed["detected_language"]
        category = category_override or parsed["primary_category"]
        severity = severity_override or parsed["estimated_severity"]
        english_summary = html.escape(parsed["english_summary"], quote=True)

        # Privacy enforcement: only store precise GPS when user explicitly consents
        stored_lat = float(latitude) if (location_consent and latitude is not None) else None
        stored_lon = float(longitude) if (location_consent and longitude is not None) else None

        # Optional road image EXIF stripping + CV triage
        cv_result = None
        image_id = None
        if photo_bytes:
            from backend.services.road_service import save_analyzed_road_image

            cv_result = inspect_road_image(photo_bytes, photo_filename, include_base64_overlay=False)
            _, clean_png = validate_and_sanitize_image(photo_bytes, photo_filename)
            image_id = save_analyzed_road_image(
                filename=photo_filename,
                sanitized_bytes=clean_png,
                analysis_result=cv_result,
                segment_id=segment_id,
                user_id=user_id,
                confirmed_class=category,
            )

        duplicate = self.check_duplicate(
            category=category,
            segment_id=segment_id,
            latitude=stored_lat,
            longitude=stored_lon,
        )

        now_dt = datetime.now(timezone.utc)
        now_iso = now_dt.isoformat()

        with get_db() as conn:
            valid_seg = None
            if segment_id:
                seg_row = conn.execute(
                    "SELECT segment_id, state, district, city FROM road_segments WHERE segment_id = ?",
                    (segment_id,),
                ).fetchone()
                if seg_row:
                    valid_seg = seg_row["segment_id"]
                    state = seg_row["state"]
                    district = seg_row["district"]
                    city = seg_row["city"]

            next_seq = conn.execute("SELECT COALESCE(MAX(id), 0) + 1 FROM complaints").fetchone()[0]
            complaint_code = f"RG-CMP-{now_dt.year}-{int(next_seq):04d}"

            cur = conn.execute(
                """
                INSERT INTO complaints (
                    complaint_code, segment_id, state, district, city,
                    latitude, longitude, location_consent, language_code,
                    original_text, english_summary, category, severity_hint,
                    status, duplicate_of_id, image_id, before_image_id,
                    voice_retained_seconds, reported_by_user_id, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'Submitted', ?, ?, ?, 0, ?, ?, ?)
                """,
                (
                    complaint_code,
                    valid_seg,
                    state,
                    district,
                    city,
                    stored_lat,
                    stored_lon,
                    1 if location_consent else 0,
                    detected_lang,
                    cleaned_text,
                    english_summary,
                    category,
                    severity,
                    duplicate["id"] if duplicate else None,
                    image_id,
                    image_id,
                    user_id,
                    now_iso,
                    now_iso,
                ),
            )
            saved = dict(
                conn.execute("SELECT * FROM complaints WHERE id = ?", (cur.lastrowid,)).fetchone()
            )

        # Generate spoken confirmation via Bulbul v4 Flash (never auto-marks verified!)
        confirm_en = (
            f"Your road safety complaint {complaint_code} for {category} has been submitted "
            f"for authority review. Current status is Submitted."
        )
        tts_confirmation = None
        if generate_voice_confirmation:
            tts_confirmation = self.ml_service.synthesize_voice_response(
                text=confirm_en,
                lang_code=detected_lang,
                speaker=speaker,
            )

        return {
            "complaint": saved,
            "understanding": parsed,
            "duplicate_warning": (
                f"Similar active complaint `{duplicate['complaint_code']}` already exists ({duplicate['status']}). Linked as potential duplicate."
                if duplicate
                else None
            ),
            "cv_inspection": cv_result,
            "tts_confirmation": tts_confirmation,
            "privacy_note": "Raw voice audio retained for 0 seconds (processed in-memory only). Image EXIF stripped.",
        }
