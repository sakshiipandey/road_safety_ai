"""
ROADGUARD AI (Version 1.0) — FastAPI REST Endpoints.
"""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status

from backend.authentication.auth import (
    create_access_token,
    get_current_user,
    get_optional_user,
    require_roles,
)
from backend.schemas.models import (
    HazardReportCreateRequest,
    HazardVerifyRequest,
    InterventionSimulationRequest,
    RiskAssessmentRequest,
    RoadSegmentCreateRequest,
    SpeedAdvisoryRequest,
    UserLoginRequest,
    UserRegisterRequest,
)
from backend.services import road_service
from backend.services.rate_limiter import enforce_rate_limit
from computer_vision.inference import inspect_road_image
from computer_vision.preprocessing import ImageValidationError, validate_and_sanitize_image
from integrations.open_meteo import fetch_weather_for_location
from ml.explainability.explainer import RiskExplainer
from ml.inference.predictor import MLRiskPredictor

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
    region: Optional[str] = Query(None),
    road_category: Optional[str] = Query(None),
    risk_tier: Optional[str] = Query(None),
):
    segments = road_service.list_road_segments_enriched()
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


@router.post("/assess-risk", tags=["Intelligence Engines"])
def assess_risk(payload: RiskAssessmentRequest):
    return road_service.run_risk_assessment(payload.model_dump(), persist=True)


@router.post("/speed-advisory", tags=["Intelligence Engines"])
def speed_advisory(payload: SpeedAdvisoryRequest):
    return road_service.run_speed_advisory(payload.model_dump())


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
    return {
        "ml_ready": predictor.is_ready,
        "metadata": predictor.get_metadata(),
        "evaluation": predictor.get_evaluation_results(),
        "global_importance": explainer.get_global_feature_importance(top_k=10),
    }
