"""
ROADGUARD AI 2.0 — Backend Domain & Persistence Service Layer.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from config import settings
from database.connection import get_db
from database.init_db import hash_password, verify_password
from geospatial.hotspots import (
    cluster_complaints_dbscan,
    detect_accident_hotspots_dbscan,
    export_corridor_geojson,
    identify_high_risk_junctions,
)
from geospatial.road_network import build_digital_twin_records
from integrations.open_meteo import fetch_weather_for_location
from integrations.openstreetmap import fetch_osm_road_segments
from intelligence.complaint_workflow import VoiceToActionComplaintEngine
from intelligence.copilot_rag import RoadSafetyCopilotRAG
from intelligence.intervention_simulator import InterventionSimulator
from intelligence.multilingual import MultilingualService
from intelligence.prioritization import ActionPrioritizationEngine
from intelligence.risk_engine import HybridRiskEngine
from intelligence.saferoute import SafeRouteEngine
from intelligence.speed_advisory import SpeedAdvisoryEngine
from intelligence.weather_risk import WeatherRiskEngine
from ml.inference.severity_predictor import SeverityPredictor


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def register_user(username: str, email: str, full_name: str, password: str) -> Dict[str, Any]:
    with get_db() as conn:
        existing = conn.execute(
            "SELECT id FROM users WHERE username = ? OR email = ?",
            (username, email),
        ).fetchone()
        if existing:
            raise ValueError("Username or email already registered.")
        now = _now_iso()
        cur = conn.execute(
            """
            INSERT INTO users (username, email, full_name, role, password_hash, is_active, created_at)
            VALUES (?, ?, ?, 'public', ?, 1, ?)
            """,
            (username, email, full_name, hash_password(password), now),
        )
        row = conn.execute(
            "SELECT id, username, email, full_name, role, is_active, created_at FROM users WHERE id = ?",
            (cur.lastrowid,),
        ).fetchone()
    return dict(row)


def authenticate_user(username: str, password: str) -> Optional[Dict[str, Any]]:
    with get_db() as conn:
        row = conn.execute(
            "SELECT * FROM users WHERE (username = ? OR email = ?) AND is_active = 1",
            (username, username),
        ).fetchone()
    if not row or not verify_password(password, row["password_hash"]):
        return None
    user = dict(row)
    user.pop("password_hash", None)
    return user


def list_road_segments_enriched() -> List[Dict[str, Any]]:
    with get_db() as conn:
        seg_rows = [dict(r) for r in conn.execute("SELECT * FROM road_segments ORDER BY id").fetchall()]
        haz_rows = [dict(r) for r in conn.execute("SELECT * FROM hazard_reports ORDER BY id DESC").fetchall()]
        weather_rows = [
            dict(r)
            for r in conn.execute(
                """
                SELECT w.* FROM weather_observations w
                INNER JOIN (
                    SELECT segment_id, MAX(id) AS max_id
                    FROM weather_observations
                    WHERE segment_id IS NOT NULL
                    GROUP BY segment_id
                ) latest ON w.id = latest.max_id
                """
            ).fetchall()
        ]

    weather_by_seg = {w["segment_id"]: w for w in weather_rows}
    for seg in seg_rows:
        w = weather_by_seg.get(seg["segment_id"])
        if w:
            seg["rainfall_mm_hr"] = w["rainfall_mm_hr"]
            seg["temperature_c"] = w["temperature_c"]
            seg["humidity_pct"] = w["humidity_pct"]
            seg["wind_speed_kmh"] = w["wind_speed_kmh"]
            seg["visibility_m"] = w["visibility_m"]
            seg["weather_condition"] = w["weather_condition"]
        else:
            seg.setdefault("rainfall_mm_hr", 0.0)
            seg.setdefault("temperature_c", 26.0)
            seg.setdefault("humidity_pct", 60.0)
            seg.setdefault("wind_speed_kmh", 10.0)
            seg.setdefault("visibility_m", 5000.0)
            seg.setdefault("weather_condition", "Clear")

    return build_digital_twin_records(seg_rows, hazards=haz_rows)


def get_segment_detail(segment_id: str) -> Optional[Dict[str, Any]]:
    segments = list_road_segments_enriched()
    return next((s for s in segments if s["segment_id"] == segment_id), None)


def create_road_segment(data: Dict[str, Any]) -> Dict[str, Any]:
    now = _now_iso()
    with get_db() as conn:
        existing = conn.execute(
            "SELECT id FROM road_segments WHERE segment_id = ?",
            (data["segment_id"],),
        ).fetchone()
        if existing:
            raise ValueError(f"Segment '{data['segment_id']}' already exists.")
        conn.execute(
            """
            INSERT INTO road_segments (
                segment_id, name, state, district, city, region, road_category, surface_condition,
                road_width_m, curvature_index, intersection_density, gradient_pct,
                lighting_status, signage_quality, drainage_quality, safety_barrier_status,
                posted_speed_kmh, traffic_density_level, historical_incident_count,
                latitude, longitude, geometry_json, data_source, collected_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'api_submission', ?)
            """,
            (
                data["segment_id"],
                data["name"],
                data.get("state", "Karnataka"),
                data.get("district", "Unspecified District"),
                data.get("city", "Rural Corridor"),
                data.get("region", "Unspecified Corridor"),
                data["road_category"],
                data["surface_condition"],
                data.get("road_width_m"),
                data["curvature_index"],
                data["intersection_density"],
                data.get("gradient_pct"),
                data["lighting_status"],
                data["signage_quality"],
                data.get("drainage_quality", "Fair"),
                data.get("safety_barrier_status", "Partial"),
                data["posted_speed_kmh"],
                data["traffic_density_level"],
                data["historical_incident_count"],
                data["latitude"],
                data["longitude"],
                json.dumps(data["geometry"]),
                now,
            ),
        )
    return get_segment_detail(data["segment_id"]) or data


def sync_osm_segments(lat: float, lon: float, radius_m: int = 2500) -> Dict[str, Any]:
    osm_res = fetch_osm_road_segments(lat=lat, lon=lon, radius_m=radius_m)
    weather = fetch_weather_for_location(lat=lat, lon=lon)
    inserted = 0
    now = _now_iso()
    with get_db() as conn:
        for seg in osm_res.get("segments", []):
            exists = conn.execute(
                "SELECT id FROM road_segments WHERE segment_id = ?",
                (seg["segment_id"],),
            ).fetchone()
            if exists:
                continue
            conn.execute(
                """
                INSERT INTO road_segments (
                    segment_id, name, region, road_category, surface_condition,
                    road_width_m, curvature_index, intersection_density, gradient_pct,
                    lighting_status, signage_quality, posted_speed_kmh,
                    traffic_density_level, historical_incident_count,
                    latitude, longitude, geometry_json, data_source, collected_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    seg["segment_id"],
                    seg["name"],
                    seg["region"],
                    seg["road_category"],
                    seg["surface_condition"],
                    seg.get("road_width_m"),
                    seg["curvature_index"],
                    seg.get("intersection_density", 1.5),
                    seg.get("gradient_pct"),
                    seg["lighting_status"],
                    seg["signage_quality"],
                    seg["posted_speed_kmh"],
                    "Moderate",
                    0,
                    seg["latitude"],
                    seg["longitude"],
                    json.dumps(seg["geometry"]),
                    seg["data_source"],
                    now,
                ),
            )
            conn.execute(
                """
                INSERT INTO weather_observations (
                    segment_id, latitude, longitude, rainfall_mm_hr, temperature_c,
                    humidity_pct, wind_speed_kmh, visibility_m, weather_condition, source, observed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    seg["segment_id"],
                    seg["latitude"],
                    seg["longitude"],
                    weather["rainfall_mm_hr"],
                    weather["temperature_c"],
                    weather["humidity_pct"],
                    weather["wind_speed_kmh"],
                    weather.get("visibility_m"),
                    weather["weather_condition"],
                    weather["source"],
                    now,
                ),
            )
            inserted += 1
    return {
        "status": osm_res["status"],
        "source": osm_res["source"],
        "inserted_count": inserted,
        "total_fetched": len(osm_res.get("segments", [])),
        "disclaimer": osm_res.get("disclaimer"),
    }


def run_risk_assessment(payload: Dict[str, Any], persist: bool = True) -> Dict[str, Any]:
    engine = HybridRiskEngine()
    seg_id = payload.get("segment_id")
    result = engine.assess(payload, segment_id=seg_id)
    if persist and seg_id:
        with get_db() as conn:
            seg_exists = conn.execute(
                "SELECT 1 FROM road_segments WHERE segment_id = ?", (seg_id,)
            ).fetchone()
            if seg_exists:
                rb = result["rule_based"]
                ml = result["ml_supervised"]
                conn.execute(
                    """
                    INSERT INTO risk_assessments (
                        segment_id, assessment_mode, risk_tier, risk_score,
                        data_completeness_pct, confidence_score,
                        contributing_factors_json, missing_factors_json,
                        recommended_actions_json, model_version, created_at
                    ) VALUES (?, 'hybrid', ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        seg_id,
                        rb["risk_tier"],
                        rb["assessment_score"],
                        rb["data_completeness_pct"],
                        rb["confidence_score"],
                        json.dumps(rb["contributing_factors"]),
                        json.dumps(rb["missing_factors"]),
                        json.dumps(rb["recommended_actions"]),
                        ml.get("model_version") if ml.get("available") else None,
                        _now_iso(),
                    ),
                )
    return result


def run_severity_prediction(payload: Dict[str, Any]) -> Dict[str, Any]:
    return SeverityPredictor().predict(payload)


def run_speed_advisory(payload: Dict[str, Any]) -> Dict[str, Any]:
    return SpeedAdvisoryEngine().generate_advisory(**payload)


def run_weather_risk_assessment(segment_id: str) -> Dict[str, Any]:
    seg = get_segment_detail(segment_id)
    if not seg:
        raise ValueError(f"Segment '{segment_id}' not found.")
    weather = fetch_weather_for_location(lat=seg["latitude"], lon=seg["longitude"])
    exposure = WeatherRiskEngine().assess_weather_exposure(seg, weather)
    return {"weather": weather, "weather_risk": exposure}


def run_intervention_simulation(
    baseline_features: Dict[str, Any],
    selected_interventions: List[str],
    segment_id: Optional[str] = None,
    save_scenario: bool = False,
    user_id: Optional[int] = None,
) -> Dict[str, Any]:
    simulator = InterventionSimulator()
    res = simulator.simulate(
        baseline_features=baseline_features,
        selected_interventions=selected_interventions,
        segment_id=segment_id,
    )
    if save_scenario and segment_id:
        with get_db() as conn:
            seg_exists = conn.execute(
                "SELECT 1 FROM road_segments WHERE segment_id = ?", (segment_id,)
            ).fetchone()
            if seg_exists:
                conn.execute(
                    """
                    INSERT INTO intervention_scenarios (
                        segment_id, created_by_user_id, baseline_score, baseline_tier,
                        simulated_score, simulated_tier, interventions_json,
                        cost_category, feasibility, assumptions_text, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        segment_id,
                        user_id,
                        res["baseline_assessment"]["assessment_score"],
                        res["baseline_assessment"]["risk_tier"],
                        res["simulated_assessment"]["assessment_score"],
                        res["simulated_assessment"]["risk_tier"],
                        json.dumps(selected_interventions),
                        res["estimated_cost_category"],
                        res["implementation_feasibility"],
                        res["disclaimer"],
                        _now_iso(),
                    ),
                )
    return res


def get_prioritized_actions() -> List[Dict[str, Any]]:
    segments = list_road_segments_enriched()
    return ActionPrioritizationEngine().rank_segments(segments)


def recommend_safe_routes(
    origin: str,
    destination: str,
    travel_mode: str = "Car / SUV",
    risk_weights: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    segments = list_road_segments_enriched()
    hazards = list_hazard_reports()
    engine = SafeRouteEngine(segments=segments, hazards=hazards)
    return engine.recommend_routes(
        origin=origin,
        destination=destination,
        travel_mode=travel_mode,
        risk_weights=risk_weights,
    )


def query_safety_copilot(
    query: str,
    response_language: str = "auto",
    include_voice: bool = False,
    speaker: str = "shubh",
) -> Dict[str, Any]:
    segments = list_road_segments_enriched()
    hazards = list_hazard_reports()
    tasks = list_inspection_tasks()
    accidents = list_accident_records()
    complaints = list_complaints()
    copilot = RoadSafetyCopilotRAG(
        segments=segments,
        hazards=hazards,
        inspection_tasks=tasks,
        accident_records=accidents,
        complaints=complaints,
    )
    return copilot.answer(
        query,
        response_language=response_language,
        include_voice=include_voice,
        speaker=speaker,
    )


def list_accident_records(severity_filter: Optional[str] = None) -> List[Dict[str, Any]]:
    with get_db() as conn:
        if severity_filter and severity_filter != "All":
            rows = conn.execute(
                "SELECT * FROM accident_records WHERE severity = ? ORDER BY occurred_at DESC",
                (severity_filter,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM accident_records ORDER BY occurred_at DESC"
            ).fetchall()
    return [dict(r) for r in rows]


def get_geospatial_hotspots(eps_km: float = 1.5, min_samples: int = 2) -> Dict[str, Any]:
    segments = list_road_segments_enriched()
    hazards = list_hazard_reports()
    accidents = list_accident_records()
    complaints = list_complaints()
    cluster_res = detect_accident_hotspots_dbscan(accidents, eps_km=eps_km, min_samples=min_samples)
    complaint_clusters = cluster_complaints_dbscan(complaints, eps_km=max(2.0, eps_km), min_samples=1)
    junctions = identify_high_risk_junctions(segments, hazards=hazards)
    geojson = export_corridor_geojson(segments, hazards=hazards, hotspots=cluster_res["hotspots"])
    return {
        "dbscan": cluster_res,
        "complaint_clusters": complaint_clusters,
        "high_risk_junctions": junctions,
        "geojson": geojson,
    }


def list_complaints(
    state: Optional[str] = None,
    district: Optional[str] = None,
    category: Optional[str] = None,
    status_filter: Optional[str] = None,
) -> List[Dict[str, Any]]:
    clauses: List[str] = []
    params: List[Any] = []
    if state and state != "All":
        clauses.append("state = ?")
        params.append(state)
    if district and district != "All":
        clauses.append("district = ?")
        params.append(district)
    if category and category != "All":
        clauses.append("category = ?")
        params.append(category)
    if status_filter and status_filter != "All":
        clauses.append("status = ?")
        params.append(status_filter)

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    with get_db() as conn:
        rows = conn.execute(
            f"SELECT * FROM complaints {where_sql} ORDER BY id DESC",
            tuple(params),
        ).fetchall()
    return [dict(r) for r in rows]


def get_complaint_by_code(complaint_code: str) -> Optional[Dict[str, Any]]:
    with get_db() as conn:
        row = conn.execute(
            "SELECT * FROM complaints WHERE complaint_code = ?",
            (complaint_code.strip().upper(),),
        ).fetchone()
    return dict(row) if row else None


def update_complaint_status(
    complaint_id: int,
    new_status: str,
    verifier_user_id: int,
    assigned_to: Optional[str] = None,
    verification_notes: Optional[str] = None,
    after_image_id: Optional[int] = None,
) -> Optional[Dict[str, Any]]:
    now = _now_iso()
    with get_db() as conn:
        existing = conn.execute("SELECT * FROM complaints WHERE id = ?", (complaint_id,)).fetchone()
        if not existing:
            return None
        new_assignee = assigned_to if assigned_to is not None else existing["assigned_to"]
        new_notes = verification_notes if verification_notes is not None else existing["verification_notes"]
        new_after_img = after_image_id if after_image_id is not None else existing["after_image_id"]
        conn.execute(
            """
            UPDATE complaints
            SET status = ?, assigned_to = ?, verification_notes = ?,
                verified_by_user_id = ?, after_image_id = ?, updated_at = ?
            WHERE id = ?
            """,
            (new_status, new_assignee, new_notes, verifier_user_id, new_after_img, now, complaint_id),
        )
        row = conn.execute("SELECT * FROM complaints WHERE id = ?", (complaint_id,)).fetchone()
    return dict(row)


def list_users_safe() -> List[Dict[str, Any]]:
    with get_db() as conn:
        rows = conn.execute(
            "SELECT id, username, email, full_name, role, is_active, created_at FROM users ORDER BY id"
        ).fetchall()
    return [dict(r) for r in rows]


def update_user_role(user_id: int, role: str, is_active: bool) -> Optional[Dict[str, Any]]:
    with get_db() as conn:
        existing = conn.execute("SELECT id FROM users WHERE id = ?", (user_id,)).fetchone()
        if not existing:
            return None
        conn.execute(
            "UPDATE users SET role = ?, is_active = ? WHERE id = ?",
            (role, 1 if is_active else 0, user_id),
        )
        row = conn.execute(
            "SELECT id, username, email, full_name, role, is_active, created_at FROM users WHERE id = ?",
            (user_id,),
        ).fetchone()
    return dict(row)


def list_inspection_tasks(status_filter: Optional[str] = None) -> List[Dict[str, Any]]:
    with get_db() as conn:
        if status_filter and status_filter != "All":
            rows = conn.execute(
                "SELECT * FROM inspection_tasks WHERE status = ? ORDER BY id DESC",
                (status_filter,),
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM inspection_tasks ORDER BY id DESC").fetchall()
    return [dict(r) for r in rows]


def create_inspection_task(
    payload: Dict[str, Any],
    assigned_by_user_id: Optional[int] = None,
) -> Dict[str, Any]:
    now = _now_iso()
    with get_db() as conn:
        seg_ok = conn.execute(
            "SELECT 1 FROM road_segments WHERE segment_id = ?",
            (payload["segment_id"],),
        ).fetchone()
        if not seg_ok:
            raise ValueError(f"Road segment '{payload['segment_id']}' not found.")
        cur = conn.execute(
            """
            INSERT INTO inspection_tasks (
                segment_id, title, priority_category, assigned_to,
                assigned_by_user_id, status, due_date, notes, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, 'open', ?, ?, ?, ?)
            """,
            (
                payload["segment_id"],
                payload["title"],
                payload["priority_category"],
                payload.get("assigned_to", "District Safety Unit"),
                assigned_by_user_id,
                payload.get("due_date"),
                payload.get("notes"),
                now,
                now,
            ),
        )
        row = conn.execute("SELECT * FROM inspection_tasks WHERE id = ?", (cur.lastrowid,)).fetchone()
    return dict(row)


def update_inspection_task(
    task_id: int,
    status: str,
    assigned_to: Optional[str] = None,
    notes: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    now = _now_iso()
    with get_db() as conn:
        existing = conn.execute("SELECT * FROM inspection_tasks WHERE id = ?", (task_id,)).fetchone()
        if not existing:
            return None
        new_assignee = assigned_to if assigned_to is not None else existing["assigned_to"]
        new_notes = notes if notes is not None else existing["notes"]
        conn.execute(
            """
            UPDATE inspection_tasks
            SET status = ?, assigned_to = ?, notes = ?, updated_at = ?
            WHERE id = ?
            """,
            (status, new_assignee, new_notes, now, task_id),
        )
        row = conn.execute("SELECT * FROM inspection_tasks WHERE id = ?", (task_id,)).fetchone()
    return dict(row)


def export_reports_bundle(fmt: str = "markdown") -> str:
    ranked = get_prioritized_actions()
    hazards = list_hazard_reports()
    tasks = list_inspection_tasks()
    if fmt == "csv":
        return ActionPrioritizationEngine.export_priority_csv(ranked)
    if fmt == "json":
        return json.dumps(
            {
                "generated_at_utc": _now_iso(),
                "priority_queue": ranked,
                "hazards": hazards,
                "inspection_tasks": tasks,
            },
            indent=2,
        )
    return ActionPrioritizationEngine.export_executive_markdown(ranked, hazards, tasks)


def list_hazard_reports(status_filter: Optional[str] = None) -> List[Dict[str, Any]]:
    with get_db() as conn:
        if status_filter and status_filter != "All":
            rows = conn.execute(
                """
                SELECT id, segment_id, latitude, longitude, hazard_type, severity_hint,
                       description, image_id, verification_status, verification_notes,
                       created_at, updated_at
                FROM hazard_reports
                WHERE verification_status = ?
                ORDER BY id DESC
                """,
                (status_filter,),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT id, segment_id, latitude, longitude, hazard_type, severity_hint,
                       description, image_id, verification_status, verification_notes,
                       created_at, updated_at
                FROM hazard_reports
                ORDER BY id DESC
                """
            ).fetchall()
    return [dict(r) for r in rows]


def create_hazard_report(
    payload: Dict[str, Any],
    user_id: Optional[int] = None,
) -> Dict[str, Any]:
    now = _now_iso()
    with get_db() as conn:
        seg_id = payload.get("segment_id")
        if seg_id:
            exists = conn.execute(
                "SELECT 1 FROM road_segments WHERE segment_id = ?", (seg_id,)
            ).fetchone()
            if not exists:
                seg_id = None
        cur = conn.execute(
            """
            INSERT INTO hazard_reports (
                segment_id, reported_by_user_id, latitude, longitude,
                hazard_type, severity_hint, description, image_id,
                verification_status, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?, ?)
            """,
            (
                seg_id,
                user_id,
                payload["latitude"],
                payload["longitude"],
                payload["hazard_type"],
                payload["severity_hint"],
                payload["description"],
                payload.get("image_id"),
                now,
                now,
            ),
        )
        row = conn.execute(
            """
            SELECT id, segment_id, latitude, longitude, hazard_type, severity_hint,
                   description, image_id, verification_status, verification_notes,
                   created_at, updated_at
            FROM hazard_reports WHERE id = ?
            """,
            (cur.lastrowid,),
        ).fetchone()
    return dict(row)


def verify_hazard_report(
    hazard_id: int,
    new_status: str,
    verifier_user_id: int,
    notes: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    now = _now_iso()
    with get_db() as conn:
        existing = conn.execute(
            "SELECT id FROM hazard_reports WHERE id = ?", (hazard_id,)
        ).fetchone()
        if not existing:
            return None
        conn.execute(
            """
            UPDATE hazard_reports
            SET verification_status = ?, verified_by_user_id = ?, verification_notes = ?, updated_at = ?
            WHERE id = ?
            """,
            (new_status, verifier_user_id, notes, now, hazard_id),
        )
        row = conn.execute(
            """
            SELECT id, segment_id, latitude, longitude, hazard_type, severity_hint,
                   description, image_id, verification_status, verification_notes,
                   created_at, updated_at
            FROM hazard_reports WHERE id = ?
            """,
            (hazard_id,),
        ).fetchone()
    return dict(row)


def save_analyzed_road_image(
    filename: str,
    sanitized_bytes: bytes,
    analysis_result: Dict[str, Any],
    segment_id: Optional[str] = None,
    user_id: Optional[int] = None,
    confirmed_class: Optional[str] = None,
) -> int:
    settings.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = f"{uuid.uuid4().hex}_{Path(filename).stem[:32]}.png"
    target_path = settings.UPLOAD_DIR / safe_name
    target_path.write_bytes(sanitized_bytes)

    with get_db() as conn:
        valid_seg = None
        if segment_id:
            if conn.execute(
                "SELECT 1 FROM road_segments WHERE segment_id = ?", (segment_id,)
            ).fetchone():
                valid_seg = segment_id
        cur = conn.execute(
            """
            INSERT INTO road_images (
                segment_id, uploaded_by_user_id, filename, stored_path,
                content_type, file_size_bytes, analysis_mode,
                detected_classes_json, confidence_scores_json,
                user_confirmed_class, created_at
            ) VALUES (?, ?, ?, ?, 'image/png', ?, ?, ?, ?, ?, ?)
            """,
            (
                valid_seg,
                user_id,
                Path(filename).name,
                str(target_path),
                len(sanitized_bytes),
                analysis_result["analysis_mode"],
                json.dumps(analysis_result["detected_classes"]),
                json.dumps(analysis_result["triage_scores"]),
                confirmed_class,
                _now_iso(),
            ),
        )
        return int(cur.lastrowid)
