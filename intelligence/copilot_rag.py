"""
ROADGUARD AI 3.0 — Multilingual AI Road Safety Copilot (Sarvam 105B + RAG + Tools).

Supports Hindi, English, Hinglish, and regional Indian languages via Sarvam AI:
- Transcribes voice queries via Saaras v4 (optional)
- Understands intent in Hindi & English
- Retrieves actual SQLite records (segments, verified hazards, multilingual complaints,
  inspection tasks, ML explanations, weather, and simulations)
- Synthesizes answers via Sarvam 105B (when key configured) or grounded offline synthesizer
- Generates spoken responses via Bulbul v4 Flash (optional)
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from config import settings
from intelligence.intervention_simulator import InterventionSimulator
from intelligence.multilingual import MultilingualService, detect_script_language
from intelligence.prioritization import ActionPrioritizationEngine


class RoadSafetyCopilotRAG:
    """Multilingual Grounded RAG Road Safety Copilot powered by Sarvam 105B."""

    def __init__(
        self,
        segments: List[Dict[str, Any]],
        hazards: List[Dict[str, Any]],
        inspection_tasks: List[Dict[str, Any]] | None = None,
        accident_records: List[Dict[str, Any]] | None = None,
        complaints: List[Dict[str, Any]] | None = None,
        ml_service: Optional[MultilingualService] = None,
    ) -> None:
        self.segments = segments
        self.hazards = hazards
        self.inspection_tasks = inspection_tasks or []
        self.accident_records = accident_records or []
        self.complaints = complaints or []
        self.ml_service = ml_service or MultilingualService()
        self.prioritizer = ActionPrioritizationEngine()
        self.ranked = self.prioritizer.rank_segments(segments) if segments else []
        self.corpus = self._build_knowledge_corpus()

    def _build_knowledge_corpus(self) -> List[Dict[str, str]]:
        docs: List[Dict[str, str]] = []

        for r in self.ranked:
            seg = next((s for s in self.segments if s["segment_id"] == r["segment_id"]), {})
            ver_cmp = sum(
                1
                for c in self.complaints
                if c.get("segment_id") == r["segment_id"] and c.get("status") in ("Verified", "Assigned", "In Progress")
            )
            text = (
                f"Segment {r['segment_id']} ({r['name']}) | State: {seg.get('state', 'Karnataka')}, "
                f"District: {seg.get('district', r['region'])}, City: {seg.get('city', '-')}. "
                f"Category: {r['road_category']} | Risk Tier: {r['risk_tier']} ({r['risk_score']}/100) | "
                f"Priority Rank #{r['rank']} ({r['priority_category']}, {r['priority_score']}/100). "
                f"Surface: {seg.get('surface_condition')}, Lighting: {seg.get('lighting_status')}, "
                f"Signage: {seg.get('signage_quality')}, Curvature: {seg.get('curvature_index')}, "
                f"Weather: {seg.get('weather_condition')} ({seg.get('rainfall_mm_hr', 0)} mm/hr). "
                f"Verified Complaints: {ver_cmp}. Drivers: {', '.join(r['main_contributing_factors'])}. "
                f"Recommended: {r['recommended_inspection']}"
            )
            docs.append({"source_id": f"segment:{r['segment_id']}", "source_type": "Road Segment", "text": text})

        for c in self.complaints:
            docs.append(
                {
                    "source_id": f"complaint:{c['complaint_code']}",
                    "source_type": "Citizen Complaint",
                    "text": (
                        f"Complaint {c['complaint_code']} ({c['status']}) on {c.get('segment_id') or 'Geo'} "
                        f"in {c.get('district')}, {c.get('state')} | Category: {c['category']} | "
                        f"Lang: {c['language_code']} | Summary: {c['english_summary']}"
                    ),
                }
            )

        for h in self.hazards:
            docs.append(
                {
                    "source_id": f"hazard:{h['id']}",
                    "source_type": "Hazard Report",
                    "text": (
                        f"Hazard #{h['id']} on {h.get('segment_id') or 'Geo'} | {h['hazard_type']} | "
                        f"Status: {h['verification_status']} | {h['description']}"
                    ),
                }
            )

        for t in self.inspection_tasks:
            docs.append(
                {
                    "source_id": f"task:{t['id']}",
                    "source_type": "Inspection Task",
                    "text": f"Task #{t['id']} for {t['segment_id']} ({t['status']}): {t['title']} -> {t['assigned_to']}",
                }
            )

        return docs

    def _retrieve(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        if not self.corpus:
            return []
        texts = [d["text"] for d in self.corpus]
        vec = TfidfVectorizer(stop_words="english")
        mat = vec.fit_transform(texts + [query])
        sims = cosine_similarity(mat[-1], mat[:-1]).flatten()
        top_idx = np.argsort(sims)[::-1][:top_k]
        results = []
        for idx in top_idx:
            if sims[idx] > 0.01 or len(results) < 2:
                results.append(
                    {
                        "source_id": self.corpus[idx]["source_id"],
                        "source_type": self.corpus[idx]["source_type"],
                        "relevance": round(float(sims[idx]), 3),
                        "excerpt": self.corpus[idx]["text"],
                    }
                )
        return results

    def answer(
        self,
        query: str,
        response_language: str = "auto",
        include_voice: bool = False,
        speaker: str = "shubh",
    ) -> Dict[str, Any]:
        """Answer Hindi, English, or regional authority query strictly from live DB records."""
        detected_lang = (
            detect_script_language(query)
            if response_language in ("auto", "", None)
            else response_language
        )

        # Translate Hindi/regional query to English for deterministic SQL/TF-IDF retrieval
        retrieval_query = query
        if detected_lang != "en-IN":
            tr_q = self.ml_service.translate_preserving_terms(query, detected_lang, "en-IN")
            if tr_q.get("translated_text"):
                retrieval_query = tr_q["translated_text"]

        q_lower = f"{query} {retrieval_query}".lower()
        retrieved = self._retrieve(retrieval_query, top_k=5)

        evidence_bullets: List[str] = []
        recommendations: List[str] = []
        tool_sources: List[str] = []

        # Intent A: Verified complaints per road segment
        if any(k in q_lower for k in ("complaint", "complaints", "शिकायत", "bhashasetu")):
            counts: Dict[str, int] = {}
            for c in self.complaints:
                if c.get("status") in ("Verified", "Assigned", "In Progress"):
                    sid = c.get("segment_id") or "Geo-Pin"
                    counts[sid] = counts.get(sid, 0) + 1
            for sid, cnt in sorted(counts.items(), key=lambda x: x[1], reverse=True)[:5]:
                seg = next((s for s in self.segments if s["segment_id"] == sid), {})
                evidence_bullets.append(
                    f"`{sid}` ({seg.get('name', sid)}, {seg.get('district', '-')}, {seg.get('state', '-')}) "
                    f"has **{cnt}** verified/active citizen complaint(s)."
                )
                tool_sources.append(f"complaints:{sid}")
            if not evidence_bullets and self.complaints:
                for c in self.complaints[:4]:
                    evidence_bullets.append(
                        f"`{c['complaint_code']}` ({c['status']}): {c['category']} in {c.get('district')} — {c['english_summary']}"
                    )
                    tool_sources.append(f"complaint:{c['complaint_code']}")
            recommendations.append("Prioritize verification and field inspection on corridors with multiple corroborated citizen complaints.")

        # Intent B: Intervention simulation ("before and after", "streetlight")
        elif any(k in q_lower for k in ("before and after", "streetlight", "lighting", "simulate", "स्ट्रीटलाइट")):
            target_seg = self._match_segment_in_query(retrieval_query) or (
                next((s for s in self.segments if s.get("lighting_status") in ("None", "Partial")), self.segments[0])
                if self.segments
                else None
            )
            if target_seg:
                res = InterventionSimulator().simulate(
                    target_seg, ["improve_lighting"], segment_id=target_seg["segment_id"], include_ml_sensitivity=False
                )
                b, a = res["baseline_assessment"], res["simulated_assessment"]
                evidence_bullets.append(
                    f"Hypothetical streetlight simulation on `{target_seg['segment_id']}` ({target_seg['name']}): "
                    f"Baseline heuristic risk **{b['assessment_score']}/100 ({b['risk_tier']})** -> "
                    f"Simulated **{a['assessment_score']}/100 ({a['risk_tier']})** (`{res['score_delta']:+.1f}` pts)."
                )
                evidence_bullets.append(f"Estimated cost: **{res['estimated_cost_range']}** ({res['implementation_feasibility']}).")
                recommendations.append("Validate pole spacing and solar irradiance on-site; treat score shift as hypothetical sensitivity only.")
                tool_sources.append(f"simulator:{target_seg['segment_id']}")

        # Intent C: Most dangerous / critical / immediate inspection / district filter
        elif any(k in q_lower for k in ("critical", "dangerous", "top", "immediate", "priorit", "maintenance", "खतरनाक", "निरीक्षण", "प्राथमिकता")):
            matched_district = next(
                (s.get("district") for s in self.segments if s.get("district") and s["district"].lower() in q_lower),
                None,
            )
            matched_state = next(
                (s.get("state") for s in self.segments if s.get("state") and s["state"].lower() in q_lower),
                None,
            )
            pool = [
                r
                for r in self.ranked
                if (not matched_district or next((s.get("district") for s in self.segments if s["segment_id"] == r["segment_id"]), None) == matched_district)
                and (not matched_state or next((s.get("state") for s in self.segments if s["segment_id"] == r["segment_id"]), None) == matched_state)
            ] or self.ranked

            match_n = re.search(r"\b(\d+)\b", q_lower)
            limit = min(int(match_n.group(1)), len(pool)) if match_n else min(5, len(pool))
            for r in pool[:limit]:
                evidence_bullets.append(
                    f"**#{r['rank']} {r['segment_id']}** ({r['name']}): Priority **{r['priority_category']}** ({r['priority_score']}/100), "
                    f"Risk **{r['risk_tier']}** ({r['risk_score']}/100). Drivers: {', '.join(r['main_contributing_factors']) or 'Routine'}."
                )
                tool_sources.append(f"priority:{r['segment_id']}")
            if pool:
                recommendations.append(f"Dispatch immediate field audit to `{pool[0]['segment_id']}`: {pool[0]['recommended_inspection']}")

        # Intent D: Why is segment high risk?
        elif self._match_segment_in_query(retrieval_query) is not None or any(k in q_lower for k in ("why", "क्यों", "high risk")):
            seg = self._match_segment_in_query(retrieval_query) or (
                next((s for s in self.segments if s.get("risk_tier") == "High"), self.segments[0])
                if self.segments
                else None
            )
            if seg:
                r_item = next((r for r in self.ranked if r["segment_id"] == seg["segment_id"]), None)
                drivers = r_item["main_contributing_factors"] if r_item else []
                evidence_bullets.append(
                    f"`{seg['segment_id']}` ({seg['name']}, {seg.get('district')}, {seg.get('state')}) is rated "
                    f"**{seg.get('risk_tier')} Risk** ({seg.get('risk_score')}/100, completeness {seg.get('data_completeness_pct')}%)."
                )
                evidence_bullets.append(
                    f"Factors: Surface={seg.get('surface_condition')}, Curvature={seg.get('curvature_index')}, "
                    f"Lighting={seg.get('lighting_status')}, Signage={seg.get('signage_quality')}, "
                    f"Weather={seg.get('weather_condition')} ({seg.get('rainfall_mm_hr', 0)} mm/hr). Drivers: {', '.join(drivers)}."
                )
                for act in seg.get("recommended_actions", [])[:3]:
                    recommendations.append(act)
                tool_sources.append(f"segment:{seg['segment_id']}")

        if not evidence_bullets:
            for item in retrieved[:4]:
                evidence_bullets.append(f"[{item['source_id']}] {item['excerpt']}")
            recommendations.append("Inspect retrieved corridors in the Priority Center or run a What-If simulation.")

        # Synthesize response via Sarvam 105B (when key available) or grounded offline synthesizer
        synth = self._synthesize_multilingual_answer(query, detected_lang, evidence_bullets, recommendations)
        all_sources = sorted(set(tool_sources + [r["source_id"] for r in retrieved]))

        tts_audio = None
        if include_voice and synth["text"]:
            tts_audio = self.ml_service.synthesize_voice_response(
                text=synth["text"][:1000],
                lang_code=detected_lang,
                speaker=speaker,
            )

        return {
            "query": query,
            "detected_language": detected_lang,
            "mode": synth["mode"],
            "answer_summary": synth["text"],
            "evidence": evidence_bullets,
            "recommendations": recommendations,
            "sources": all_sources,
            "retrieved_context": retrieved,
            "tts_audio": tts_audio,
            "disclaimer": (
                "All statistics are retrieved strictly from live ROADGUARD AI 3.0 records. "
                "Verified facts are separated from engineering recommendations."
            ),
        }

    def _match_segment_in_query(self, query: str) -> Dict[str, Any] | None:
        q_upper = query.upper()
        for seg in self.segments:
            if seg["segment_id"].upper() in q_upper:
                return seg
        q_lower = query.lower()
        for seg in self.segments:
            tokens = [t for t in seg.get("name", "").lower().split() if len(t) > 4]
            if any(tok in q_lower for tok in tokens):
                return seg
        return None

    def _synthesize_multilingual_answer(
        self,
        query: str,
        target_lang: str,
        evidence: List[str],
        recommendations: List[str],
    ) -> Dict[str, str]:
        ev_block = "\n".join(f"- {e}" for e in evidence)
        rec_block = "\n".join(f"- {r}" for r in recommendations)

        if self.ml_service.client.is_configured:
            lang_hint = "Hindi (Devanagari)" if target_lang == "hi-IN" else f"language code {target_lang}"
            sys_prompt = (
                "You are ROADGUARD AI 3.0 Authority Copilot. Respond strictly using ONLY the retrieved verified evidence below. "
                "Never invent road names, accident counts, or statistics. Separate 'Verified Evidence' and 'Recommendations'. "
                f"Reply clearly in {lang_hint}, keeping road codes like RG-NH48-001 intact."
            )
            res = self.ml_service.client.chat_completion(
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": f"Question: {query}\n\nVerified Evidence:\n{ev_block}\n\nRecommendations:\n{rec_block}"},
                ],
                temperature=0.1,
                max_tokens=500,
            )
            if res.get("available") and res.get("content"):
                return {"mode": f"Sarvam 105B Grounded RAG ({target_lang})", "text": res["content"]}

        text_en = f"**Verified Evidence:**\n{ev_block}\n\n**Recommendations:**\n{rec_block}"
        if target_lang not in ("en-IN", "hinglish") and self.ml_service.client.is_configured:
            tr = self.ml_service.translate_preserving_terms(text_en, "en-IN", target_lang)
            if tr.get("available") and tr.get("translated_text"):
                return {"mode": f"Grounded RAG + Sarvam Translate ({target_lang})", "text": tr["translated_text"]}

        return {"mode": f"Grounded Offline RAG Synthesizer ({target_lang})", "text": text_en}
