"""
ROADGUARD AI 2.0 — Pydantic Input/Output Validation Schemas.
"""

from __future__ import annotations

import html
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator


def _sanitize_text(val: str) -> str:
    return html.escape(val.strip(), quote=True)


class UserRegisterRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=40, pattern=r"^[a-zA-Z0-9_.-]+$")
    email: str = Field(..., min_length=5, max_length=120)
    full_name: str = Field(..., min_length=2, max_length=80)
    password: str = Field(..., min_length=8, max_length=128)

    @field_validator("full_name")
    @classmethod
    def clean_name(cls, v: str) -> str:
        return _sanitize_text(v)


class UserLoginRequest(BaseModel):
    username: str = Field(..., min_length=2, max_length=80)
    password: str = Field(..., min_length=4, max_length=128)


class RoadSegmentCreateRequest(BaseModel):
    segment_id: str = Field(..., min_length=3, max_length=50)
    name: str = Field(..., min_length=3, max_length=140)
    region: str = Field("Unspecified Corridor", max_length=120)
    road_category: Literal[
        "National Highway", "State Highway", "Major District Road", "Village Road"
    ] = "State Highway"
    surface_condition: Literal["Good", "Fair", "Poor", "Damaged"] = "Fair"
    road_width_m: Optional[float] = Field(None, ge=2.0, le=30.0)
    curvature_index: float = Field(0.25, ge=0.0, le=1.0)
    intersection_density: float = Field(1.5, ge=0.0, le=30.0)
    gradient_pct: Optional[float] = Field(None, ge=0.0, le=35.0)
    lighting_status: Literal["Adequate", "Partial", "None"] = "Partial"
    signage_quality: Literal["Good", "Fair", "Inadequate", "Missing"] = "Fair"
    drainage_quality: Literal["Good", "Fair", "Poor"] = "Fair"
    safety_barrier_status: Literal["Adequate", "Partial", "None"] = "Partial"
    posted_speed_kmh: int = Field(60, ge=20, le=130)
    traffic_density_level: Literal["Low", "Moderate", "High"] = "Moderate"
    historical_incident_count: int = Field(0, ge=0, le=500)
    latitude: float = Field(..., ge=-90.0, le=90.0)
    longitude: float = Field(..., ge=-180.0, le=180.0)
    geometry: List[List[float]] = Field(..., min_length=2)

    @field_validator("name", "region")
    @classmethod
    def sanitize_strings(cls, v: str) -> str:
        return _sanitize_text(v)


class RiskAssessmentRequest(BaseModel):
    segment_id: Optional[str] = None
    road_category: Literal[
        "National Highway", "State Highway", "Major District Road", "Village Road"
    ] = "State Highway"
    surface_condition: Literal["Good", "Fair", "Poor", "Damaged"] = "Fair"
    road_width_m: Optional[float] = Field(None, ge=2.0, le=30.0)
    curvature_index: float = Field(0.3, ge=0.0, le=1.0)
    intersection_density: float = Field(1.5, ge=0.0, le=30.0)
    gradient_pct: Optional[float] = Field(None, ge=0.0, le=35.0)
    lighting_status: Literal["Adequate", "Partial", "None"] = "Partial"
    signage_quality: Literal["Good", "Fair", "Inadequate", "Missing"] = "Fair"
    rainfall_mm_hr: float = Field(0.0, ge=0.0, le=200.0)
    temperature_c: float = Field(26.0, ge=-30.0, le=60.0)
    humidity_pct: float = Field(60.0, ge=0.0, le=100.0)
    wind_speed_kmh: float = Field(12.0, ge=0.0, le=180.0)
    visibility_m: Optional[float] = Field(5000.0, ge=10.0, le=50000.0)
    weather_condition: Literal["Clear", "Cloudy", "Light Rain", "Heavy Rain", "Fog"] = "Clear"
    posted_speed_kmh: int = Field(60, ge=20, le=130)
    traffic_density_level: Literal["Low", "Moderate", "High"] = "Moderate"
    nearby_hazards_count: int = Field(0, ge=0, le=100)
    historical_incident_count: int = Field(0, ge=0, le=500)


class SeverityPredictionRequest(BaseModel):
    road_category: Literal[
        "National Highway", "State Highway", "Major District Road", "Village Road"
    ] = "State Highway"
    weather_condition: Literal["Clear", "Cloudy", "Light Rain", "Heavy Rain", "Fog"] = "Clear"
    lighting_condition: Literal["Daylight", "Dawn/Dusk", "Dark - Lit", "Dark - Unlit"] = "Daylight"
    road_surface: Literal["Dry", "Wet", "Damaged", "Flooded"] = "Dry"
    posted_speed_kmh: int = Field(60, ge=20, le=130)
    vehicle_speed_kmh: float = Field(70.0, ge=10.0, le=160.0)
    curvature_index: float = Field(0.3, ge=0.0, le=1.0)
    visibility_m: float = Field(3000.0, ge=20.0, le=50000.0)
    vehicles_involved: int = Field(2, ge=1, le=20)
    heavy_vehicle_involved: int = Field(0, ge=0, le=1)
    vulnerable_road_user_involved: int = Field(0, ge=0, le=1)
    junction_proximity: int = Field(0, ge=0, le=1)
    emergency_response_delay_min: float = Field(15.0, ge=1.0, le=180.0)


class SpeedAdvisoryRequest(BaseModel):
    posted_speed_kmh: int = Field(..., ge=20, le=130)
    road_category: str = "State Highway"
    surface_condition: Literal["Good", "Fair", "Poor", "Damaged"] = "Fair"
    weather_condition: Literal["Clear", "Cloudy", "Light Rain", "Heavy Rain", "Fog"] = "Clear"
    rainfall_mm_hr: float = Field(0.0, ge=0.0, le=200.0)
    visibility_m: Optional[float] = Field(5000.0, ge=10.0, le=50000.0)
    curvature_index: float = Field(0.25, ge=0.0, le=1.0)
    traffic_density_level: Literal["Low", "Moderate", "High"] = "Moderate"


class InterventionSimulationRequest(BaseModel):
    segment_id: Optional[str] = None
    baseline_features: Dict[str, Any]
    selected_interventions: List[str] = Field(default_factory=list)
    save_scenario: bool = False


class HazardReportCreateRequest(BaseModel):
    segment_id: Optional[str] = None
    latitude: float = Field(..., ge=-90.0, le=90.0)
    longitude: float = Field(..., ge=-180.0, le=180.0)
    hazard_type: str = Field(..., min_length=2, max_length=80)
    severity_hint: Literal["Low", "Medium", "High"] = "Medium"
    description: str = Field(..., min_length=5, max_length=1000)
    image_id: Optional[int] = None

    @field_validator("hazard_type", "description")
    @classmethod
    def sanitize_fields(cls, v: str) -> str:
        return _sanitize_text(v)


class HazardVerifyRequest(BaseModel):
    verification_status: Literal["pending", "verified", "rejected", "resolved"]
    verification_notes: Optional[str] = Field(None, max_length=500)

    @field_validator("verification_notes")
    @classmethod
    def sanitize_notes(cls, v: Optional[str]) -> Optional[str]:
        return _sanitize_text(v) if v else None


class SafeRouteRequest(BaseModel):
    origin: str = Field(..., min_length=2, max_length=120)
    destination: str = Field(..., min_length=2, max_length=120)
    travel_mode: Literal[
        "Car / SUV", "Two-Wheeler", "Heavy Commercial Vehicle", "Emergency / Ambulance"
    ] = "Car / SUV"
    risk_weights: Optional[Dict[str, float]] = None


class CopilotQueryRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=500)

    @field_validator("query")
    @classmethod
    def clean_query(cls, v: str) -> str:
        return _sanitize_text(v)


class InspectionTaskCreateRequest(BaseModel):
    segment_id: str = Field(..., min_length=3, max_length=50)
    title: str = Field(..., min_length=4, max_length=160)
    priority_category: Literal["Critical", "High", "Medium", "Low"] = "High"
    assigned_to: str = Field("District Safety Unit", min_length=2, max_length=100)
    due_date: Optional[str] = Field(None, max_length=30)
    notes: Optional[str] = Field(None, max_length=500)

    @field_validator("title", "assigned_to", "notes")
    @classmethod
    def clean_strings(cls, v: Optional[str]) -> Optional[str]:
        return _sanitize_text(v) if v else None


class InspectionTaskUpdateRequest(BaseModel):
    status: Literal["open", "in_progress", "completed", "deferred"]
    assigned_to: Optional[str] = Field(None, max_length=100)
    notes: Optional[str] = Field(None, max_length=500)
