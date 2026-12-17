"""
ROADGUARD AI 2.0 — FastAPI REST Endpoints (v1 + v2.0 Capabilities).
"""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Response, UploadFile, status

from backend.authentication.auth import (
    create_access_token,
    get_current_user,
    get_optional_user,
    require_roles,
)
from backend.schemas.models import (
    ComplaintRegisterRequest,
    ComplaintStatusUpdateRequest,
    CopilotMultilingualQueryRequest,
    CopilotQueryRequest,
    HazardReportCreateRequest,
    HazardVerifyRequest,
    InspectionTaskCreateRequest,
    InspectionTaskUpdateRequest,
    InterventionSimulationRequest,
    RiskAssessmentRequest,
    RoadSegmentCreateRequest,
    SafeRouteRequest,
    SeverityPredictionRequest,
    SpeedAdvisoryRequest,
    TranslateRequest,
    TTSRequest,
    UserLoginRequest,
    UserRegisterRequest,
    UserRoleUpdateRequest,
)
from backend.services import road_service
from backend.services.rate_limiter import enforce_rate_limit
from computer_vision.inference import inspect_road_image, inspect_road_video
from computer_vision.preprocessing import ImageValidationError, validate_and_sanitize_image
from computer_vision.video_processor import VideoValidationError
from integrations.open_meteo import fetch_weather_for_location
from integrations.sarvam_ai import BULBUL_SPEAKERS, SarvamClient
from intelligence.complaint_workflow import VoiceToActionComplaintEngine
from intelligence.multilingual import SUPPORTED_LANGUAGES, MultilingualService
from ml.explainability.explainer import RiskExplainer
from ml.inference.predictor import MLRiskPredictor
from ml.inference.severity_predictor import SeverityPredictor

router = APIRouter(prefix="/api/v1", dependencies=[Depends(enforce_rate_limit)])


@router.post("/auth/register", status_code=status.HTTP_201_CREATED, tags=["Authentication"])
def register(payload: UserRegisterRequest):
    try:
        user = road_service.register_user(
            username=payload.username,
            email=payload.email,
            full_name=payload.full_name,
            password=payload.password,
        )
        token = create_access_token(user["id"], user["username"], user["role"])
        return {"user": user, "access_token": token, "token_type": "bearer"}
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.post("/auth/login", tags=["Authentication"])
def login(payload: UserLoginRequest):
    user = road_service.authenticate_user(payload.username, payload.password)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password.",
        )
    token = create_access_token(user["id"], user["username"], user["role"])
    return {"user": user, "access_token": token, "token_type": "bearer"}


@router.get("/auth/me", tags=["Authentication"])
def read_me(current_user: dict = Depends(get_current_user)):
    return {"user": current_user}


@router.get("/segments", tags=["Geospatial Digital Twin"])
def get_segments(
    state: Optional[str] = Query(None),
    district: Optional[str] = Query(None),
    city: Optional[str] = Query(None),
    region: Optional[str] = Query(None),
    road_category: Optional[str] = Query(None),
    risk_tier: Optional[str] = Query(None),
):
    segments = road_service.list_road_segments_enriched()
    if state and state != "All":
        segments = [s for s in segments if s.get("state") == state]
    if district and district != "All":
        segments = [s for s in segments if s.get("district") == district]
    if city and city != "All":
        segments = [s for s in segments if s.get("city") == city]
    if region and region != "All":
        segments = [s for s in segments if s.get("region") == region]
    if road_category and road_category != "All":
        segments = [s for s in segments if s.get("road_category") == road_category]
    if risk_tier and risk_tier != "All":
        segments = [s for s in segments if s.get("risk_tier") == risk_tier]
    return {"count": len(segments), "segments": segments}


@router.get("/segments/{segment_id}", tags=["Geospatial Digital Twin"])
def get_segment(segment_id: str):
    seg = road_service.get_segment_detail(segment_id)
    if not seg:
        raise HTTPException(status_code=404, detail="Road segment not found.")
    return seg


@router.post("/segments", status_code=status.HTTP_201_CREATED, tags=["Geospatial Digital Twin"])
def create_segment(
    payload: RoadSegmentCreateRequest,
    current_user: dict = Depends(require_roles("analyst", "admin")),
):
    try:
        return road_service.create_road_segment(payload.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/segments/sync-osm", tags=["Geospatial Digital Twin"])
def sync_osm(
    lat: float = Query(..., ge=-90.0, le=90.0),
    lon: float = Query(..., ge=-180.0, le=180.0),
    radius_m: int = Query(2500, ge=200, le=10000),
    current_user: dict = Depends(require_roles("analyst", "admin")),
):
    return road_service.sync_osm_segments(lat=lat, lon=lon, radius_m=radius_m)


@router.get("/hotspots", tags=["Geospatial Hotspots"])
def get_hotspots(
    eps_km: float = Query(1.5, ge=0.2, le=20.0),
    min_samples: int = Query(2, ge=2, le=10),
):
    return road_service.get_geospatial_hotspots(eps_km=eps_km, min_samples=min_samples)


@router.get("/accidents", tags=["Geospatial Hotspots"])
def list_accidents(severity: Optional[str] = Query(None)):
    records = road_service.list_accident_records(severity_filter=severity)
    return {"count": len(records), "records": records}


@router.post("/assess-risk", tags=["Intelligence Engines"])
def assess_risk(payload: RiskAssessmentRequest):
    return road_service.run_risk_assessment(payload.model_dump(), persist=True)


@router.post("/predict-severity", tags=["Intelligence Engines"])
def predict_severity(payload: SeverityPredictionRequest):
    return road_service.run_severity_prediction(payload.model_dump())


@router.post("/speed-advisory", tags=["Intelligence Engines"])
def speed_advisory(payload: SpeedAdvisoryRequest):
    return road_service.run_speed_advisory(payload.model_dump())


@router.get("/weather/risk/{segment_id}", tags=["Weather Intelligence"])
def weather_risk(segment_id: str):
    try:
        return road_service.run_weather_risk_assessment(segment_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/saferoute", tags=["SafeRoute AI"])
def saferoute(payload: SafeRouteRequest):
    try:
        return road_service.recommend_safe_routes(
            origin=payload.origin,
            destination=payload.destination,
            travel_mode=payload.travel_mode,
            risk_weights=payload.risk_weights,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/copilot/query", tags=["AI Safety Copilot"])
def copilot_query(payload: CopilotMultilingualQueryRequest):
    return road_service.query_safety_copilot(
        query=payload.query,
        response_language=payload.response_language,
        include_voice=payload.include_voice,
        speaker=payload.speaker,
    )


# ------------------------------------------------------------------
# Sarvam AI Multilingual & BhashaSetu Endpoints (v3.0)
# ------------------------------------------------------------------
@router.get("/multilingual/status", tags=["Sarvam Multilingual AI"])
def multilingual_status():
    client = SarvamClient()
    return {
        "usage": client.get_usage_stats(),
        "supported_languages": SUPPORTED_LANGUAGES,
        "bulbul_speakers": BULBUL_SPEAKERS,
        "voice_retention_seconds": 0,
    }


@router.post("/multilingual/stt", tags=["Sarvam Multilingual AI"])
async def speech_to_text(
    file: UploadFile = File(...),
    language_code: str = Form("auto"),
    mode: str = Form("transcribe"),
):
    audio_bytes = await file.read()
    try:
        svc = MultilingualService()
        res = svc.transcribe_citizen_audio(
            audio_bytes=audio_bytes,
            filename=file.filename or "voice.wav",
            lang_code=language_code,
            mode=mode,
        )
        res["voice_retained_seconds"] = 0
        return res
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/multilingual/translate", tags=["Sarvam Multilingual AI"])
def translate_text(payload: TranslateRequest):
    client = SarvamClient()
    return client.translate_text(
        text=payload.text,
        source_language_code=payload.source_language_code,
        target_language_code=payload.target_language_code,
        colloquial=payload.colloquial,
    )


@router.post("/multilingual/tts", tags=["Sarvam Multilingual AI"])
def text_to_speech(payload: TTSRequest):
    try:
        svc = MultilingualService()
        return svc.synthesize_voice_response(
            text=payload.text,
            lang_code=payload.target_language_code,
            speaker=payload.speaker,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/multilingual/parse-doc", tags=["Sarvam Multilingual AI"])
async def parse_inspection_doc(
    file: UploadFile = File(...),
    language_code: str = Form("en-IN"),
    current_user: dict = Depends(require_roles("analyst", "admin")),
):
    doc_bytes = await file.read()
    try:
        client = SarvamClient()
        return client.parse_inspection_document(
            file_bytes=doc_bytes,
            filename=file.filename or "report.pdf",
            language_code=language_code,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/complaints/preview", tags=["BhashaSetu Complaints"])
async def preview_complaint(
    text: Optional[str] = Form(None),
    language_code: str = Form("auto"),
    stt_mode: str = Form("transcribe"),
    audio_file: Optional[UploadFile] = File(None),
):
    audio_bytes = await audio_file.read() if audio_file else None
    engine = VoiceToActionComplaintEngine()
    try:
        return engine.preview_complaint(
            text=text,
            audio_bytes=audio_bytes,
            audio_filename=audio_file.filename if audio_file else "voice.wav",
            language_code=language_code,
            stt_mode=stt_mode,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/complaints", status_code=status.HTTP_201_CREATED, tags=["BhashaSetu Complaints"])
def create_complaint(
    payload: ComplaintRegisterRequest,
    current_user: Optional[dict] = Depends(get_optional_user),
):
    engine = VoiceToActionComplaintEngine()
    try:
        return engine.register_complaint(
            original_text=payload.original_text,
            language_code=payload.language_code,
            category_override=payload.category_override,
            severity_override=payload.severity_override,
            segment_id=payload.segment_id,
            state=payload.state,
            district=payload.district,
            city=payload.city,
            latitude=payload.latitude,
            longitude=payload.longitude,
            location_consent=payload.location_consent,
            speaker=payload.speaker,
            user_id=current_user["id"] if current_user else None,
            generate_voice_confirmation=payload.generate_voice_confirmation,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/complaints", tags=["BhashaSetu Complaints"])
def list_complaints_endpoint(
    state: Optional[str] = Query(None),
    district: Optional[str] = Query(None),
    category: Optional[str] = Query(None),
    status_filter: Optional[str] = Query(None),
):
    items = road_service.list_complaints(
        state=state,
        district=district,
        category=category,
        status_filter=status_filter,
    )
    return {"count": len(items), "complaints": items}


@router.get("/complaints/{complaint_code}", tags=["BhashaSetu Complaints"])
def track_complaint(complaint_code: str):
    item = road_service.get_complaint_by_code(complaint_code)
    if not item:
        raise HTTPException(status_code=404, detail="Complaint code not found.")
    return item


@router.patch("/complaints/{complaint_id}/status", tags=["BhashaSetu Complaints"])
def update_complaint_status_endpoint(
    complaint_id: int,
    payload: ComplaintStatusUpdateRequest,
    current_user: dict = Depends(require_roles("analyst", "admin")),
):
    updated = road_service.update_complaint_status(
        complaint_id=complaint_id,
        new_status=payload.status,
        verifier_user_id=current_user["id"],
        assigned_to=payload.assigned_to,
        verification_notes=payload.verification_notes,
    )
    if not updated:
        raise HTTPException(status_code=404, detail="Complaint not found.")
    return updated


@router.get("/users", tags=["User Management"])
def list_users_endpoint(current_user: dict = Depends(require_roles("admin"))):
    return {"users": road_service.list_users_safe()}


@router.patch("/users/{user_id}", tags=["User Management"])
def update_user_endpoint(
    user_id: int,
    payload: UserRoleUpdateRequest,
    current_user: dict = Depends(require_roles("admin")),
):
    updated = road_service.update_user_role(
        user_id=user_id, role=payload.role, is_active=payload.is_active
    )
    if not updated:
        raise HTTPException(status_code=404, detail="User not found.")
    return updated


@router.post("/simulate-intervention", tags=["Intelligence Engines"])
def simulate_intervention(
    payload: InterventionSimulationRequest,
    current_user: Optional[dict] = Depends(get_optional_user),
):
    if payload.save_scenario and current_user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Sign in to save intervention scenarios.",
        )
    if payload.save_scenario and current_user["role"] not in ("analyst", "admin"):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only analysts or administrators may persist intervention scenarios.",
        )
    return road_service.run_intervention_simulation(
        baseline_features=payload.baseline_features,
        selected_interventions=payload.selected_interventions,
        segment_id=payload.segment_id,
        save_scenario=payload.save_scenario,
        user_id=current_user["id"] if current_user else None,
    )


@router.get("/prioritization", tags=["Intelligence Engines"])
def prioritization():
    ranked = road_service.get_prioritized_actions()
    return {"count": len(ranked), "ranked_segments": ranked}


@router.get("/tasks", tags=["Authority Action Center"])
def list_tasks(status_filter: Optional[str] = Query(None)):
    tasks = road_service.list_inspection_tasks(status_filter=status_filter)
    return {"count": len(tasks), "tasks": tasks}


@router.post("/tasks", status_code=status.HTTP_201_CREATED, tags=["Authority Action Center"])
def create_task(
    payload: InspectionTaskCreateRequest,
    current_user: dict = Depends(require_roles("analyst", "admin")),
):
    try:
        return road_service.create_inspection_task(
            payload.model_dump(),
            assigned_by_user_id=current_user["id"],
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.patch("/tasks/{task_id}", tags=["Authority Action Center"])
def update_task(
    task_id: int,
    payload: InspectionTaskUpdateRequest,
    current_user: dict = Depends(require_roles("analyst", "admin")),
):
    updated = road_service.update_inspection_task(
        task_id=task_id,
        status=payload.status,
        assigned_to=payload.assigned_to,
        notes=payload.notes,
    )
    if not updated:
        raise HTTPException(status_code=404, detail="Inspection task not found.")
    return updated


@router.get("/reports/export", tags=["Reports & Analytics"])
def export_report(fmt: str = Query("markdown", pattern="^(markdown|csv|json)$")):
    content = road_service.export_reports_bundle(fmt=fmt)
    media = {"csv": "text/csv", "json": "application/json", "markdown": "text/markdown"}[fmt]
    return Response(content=content, media_type=media)


@router.get("/hazards", tags=["Hazard Reporting"])
def list_hazards(verification_status: Optional[str] = Query(None)):
    hazards = road_service.list_hazard_reports(status_filter=verification_status)
    return {"count": len(hazards), "hazards": hazards}


@router.post("/hazards", status_code=status.HTTP_201_CREATED, tags=["Hazard Reporting"])
def create_hazard(
    payload: HazardReportCreateRequest,
    current_user: Optional[dict] = Depends(get_optional_user),
):
    return road_service.create_hazard_report(
        payload.model_dump(),
        user_id=current_user["id"] if current_user else None,
    )


@router.patch("/hazards/{hazard_id}/verify", tags=["Hazard Reporting"])
def verify_hazard(
    hazard_id: int,
    payload: HazardVerifyRequest,
    current_user: dict = Depends(require_roles("analyst", "admin")),
):
    updated = road_service.verify_hazard_report(
        hazard_id=hazard_id,
        new_status=payload.verification_status,
        verifier_user_id=current_user["id"],
        notes=payload.verification_notes,
    )
    if not updated:
        raise HTTPException(status_code=404, detail="Hazard report not found.")
    return updated


@router.post("/vision/analyze", tags=["Computer Vision Lab"])
async def analyze_road_image(
    file: UploadFile = File(...),
    segment_id: Optional[str] = Form(None),
    confirmed_class: Optional[str] = Form(None),
    save_image: bool = Form(False),
    current_user: Optional[dict] = Depends(get_optional_user),
):
    raw_bytes = await file.read()
    try:
        result = inspect_road_image(
            file_bytes=raw_bytes,
            filename=file.filename or "upload.png",
            include_base64_overlay=True,
        )
        if save_image:
            _, clean_png = validate_and_sanitize_image(
                raw_bytes, file.filename or "upload.png"
            )
            image_id = road_service.save_analyzed_road_image(
                filename=file.filename or "upload.png",
                sanitized_bytes=clean_png,
                analysis_result=result,
                segment_id=segment_id,
                user_id=current_user["id"] if current_user else None,
                confirmed_class=confirmed_class,
            )
            result["saved_image_id"] = image_id
        return result
    except ImageValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/vision/analyze-video", tags=["Computer Vision Lab"])
async def analyze_road_video_endpoint(
    file: UploadFile = File(...),
    max_frames: int = Form(6),
):
    raw_bytes = await file.read()
    try:
        return inspect_road_video(
            file_bytes=raw_bytes,
            filename=file.filename or "survey.mp4",
            max_frames=max(1, min(12, max_frames)),
        )
    except VideoValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/weather", tags=["External Data"])
def get_weather(
    lat: float = Query(..., ge=-90.0, le=90.0),
    lon: float = Query(..., ge=-180.0, le=180.0),
):
    return fetch_weather_for_location(lat=lat, lon=lon)


@router.get("/ml/status", tags=["Machine Learning & XAI"])
def ml_status():
    predictor = MLRiskPredictor()
    explainer = RiskExplainer()
    sev_predictor = SeverityPredictor()
    return {
        "ml_ready": predictor.is_ready,
        "metadata": predictor.get_metadata(),
        "evaluation": predictor.get_evaluation_results(),
        "global_importance": explainer.get_global_feature_importance(top_k=10),
        "severity_ready": sev_predictor.is_ready,
        "severity_metadata": sev_predictor.get_metadata(),
        "severity_evaluation": sev_predictor.get_evaluation(),
    }
