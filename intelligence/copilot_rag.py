"""
ROADGUARD AI 2.0 — Phase 4: Grounded AI Road Safety Copilot (RAG).

Retrieves real database records, prioritization queues, XAI drivers, ML evaluation
reports, and dataset documentation using TF-IDF vector retrieval (+ optional
ChromaDB/LLM synthesis if API keys are provided).

STRICT GROUNDING POLICY:
- Never invents statistics or road segments not retrieved from the live system.
- Always includes source references and separates **Evidence** from **Recommendations**.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from config import settings
from intelligence.intervention_simulator import InterventionSimulator
from intelligence.prioritization import ActionPrioritizationEngine


class RoadSafetyCopilotRAG:
    """Retrieval-Augmented Road Safety Copilot grounded in live application state."""

    def __init__(
        self,
        segments: List[Dict[str, Any]],
        hazards: List[Dict[str, Any]],
        inspection_tasks: List[Dict[str, Any]] | None = None,
        accident_records: List[Dict[str, Any]] | None = None,
    ) -> None:
        self.segments = segments
        self.hazards = hazards
        self.inspection_tasks = inspection_tasks or []
        self.accident_records = accident_records or []
        self.prioritizer = ActionPrioritizationEngine()
        self.ranked = self.prioritizer.rank_segments(segments) if segments else []
        self.corpus = self._build_knowledge_corpus()

    def _build_knowledge_corpus(self) -> List[Dict[str, str]]:
        docs: List[Dict[str, str]] = []

        for r in self.ranked:
            seg = next((s for s in self.segments if s["segment_id"] == r["segment_id"]), {})
            text = (
                f"Segment {r['segment_id']} ({r['name']}) in {r['region']} | Category: {r['road_category']} | "
                f"Risk Tier: {r['risk_tier']} ({r['risk_score']}/100) | Priority Rank #{r['rank']} "
                f"({r['priority_category']}, score {r['priority_score']}/100). "
                f"Surface: {seg.get('surface_condition')}, Lighting: {seg.get('lighting_status')}, "
                f"Signage: {seg.get('signage_quality')}, Curvature: {seg.get('curvature_index')}, "
                f"Posted Speed: {seg.get('posted_speed_kmh')} km/h, Weather: {seg.get('weather_condition')} "
                f"(rain {seg.get('rainfall_mm_hr', 0)} mm/hr, visibility {seg.get('visibility_m', 'N/A')} m). "
                f"Drivers: {', '.join(r['main_contributing_factors'])}. "
                f"Reason: {r['reason_for_prioritization']} Recommended: {r['recommended_inspection']}"
            )
            docs.append(
                {
                    "source_id": f"segment:{r['segment_id']}",
                    "source_type": "Road Segment & Priority Record",
                    "text": text,
                }
            )

        for h in self.hazards:
            text = (
                f"Hazard Report #{h['id']} on {h.get('segment_id') or 'Geo Pin'} | Type: {h['hazard_type']} | "
                f"Severity: {h['severity_hint']} | Status: {h['verification_status']} | "
                f"Description: {h['description']}"
            )
            docs.append(
                {
                    "source_id": f"hazard:{h['id']}",
                    "source_type": "Hazard Report",
                    "text": text,
                }
            )

        for t in self.inspection_tasks:
            text = (
                f"Inspection Task #{t['id']} for {t['segment_id']} | Priority: {t['priority_category']} | "
                f"Status: {t['status']} | Assigned To: {t['assigned_to']} | Title: {t['title']}"
            )
            docs.append(
                {
                    "source_id": f"task:{t['id']}",
                    "source_type": "Inspection Task",
                    "text": text,
                }
            )

        eval_path = settings.ML_MODELS_DIR / "evaluation_results.json"
        if eval_path.exists():
            ev = json.loads(eval_path.read_text(encoding="utf-8"))
            sel = ev.get("selected_model", "Unknown")
            tm = ev.get("models", {}).get(sel, {}).get("test_metrics", {})
            docs.append(
                {
                    "source_id": "ml:evaluation_results",
                    "source_type": "ML Evaluation Report",
                    "text": (
                        f"Active Risk ML Model: {sel} ({ev.get('model_version')}). "
                        f"Synthetic benchmark hold-out F1-macro={tm.get('f1_macro')}, "
                        f"ROC-AUC={tm.get('roc_auc_ovr_macro')}, PR-AUC={tm.get('pr_auc_macro')}."
                    ),
                }
            )

        doc_path = settings.METADATA_DIR / "dataset_documentation.md"
        if doc_path.exists():
            snippet = doc_path.read_text(encoding="utf-8")[:1500]
            docs.append(
                {
                    "source_id": "doc:dataset_documentation",
                    "source_type": "Dataset Documentation",
                    "text": snippet,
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

    def answer(self, query: str) -> Dict[str, Any]:
        """Answer authority question using live DB tools + RAG retrieval (+ optional LLM)."""
        q_lower = query.lower().strip()
        retrieved = self._retrieve(query, top_k=5)

        evidence_bullets: List[str] = []
        recommendations: List[str] = []
        tool_sources: List[str] = []

        # Intent 1: Compare before/after intervention (e.g., streetlights)
        if any(k in q_lower for k in ("before and after", "streetlight", "lighting", "simulate", "intervention")):
            target_seg = self._match_segment_in_query(query) or (
                next((s for s in self.segments if s.get("lighting_status") in ("None", "Partial")), self.segments[0])
                if self.segments
                else None
            )
            if target_seg:
                sim = InterventionSimulator()
                interventions = ["improve_lighting"]
                if "sign" in q_lower:
                    interventions.append("install_signs")
                if "pothole" in q_lower or "surface" in q_lower:
                    interventions.append("improve_surface")
                res = sim.simulate(target_seg, interventions, segment_id=target_seg["segment_id"], include_ml_sensitivity=False)
                b = res["baseline_assessment"]
                a = res["simulated_assessment"]
                evidence_bullets.append(
                    f"Simulated intervention on `{target_seg['segment_id']}` ({target_seg['name']}): "
                    f"Baseline heuristic risk score = **{b['assessment_score']}/100 ({b['risk_tier']})**; "
                    f"Hypothetical post-intervention score = **{a['assessment_score']}/100 ({a['risk_tier']})** "
                    f"(delta `{res['score_delta']:+.1f}` pts)."
                )
                evidence_bullets.append(
                    f"Estimated cost range: **{res['estimated_cost_range']}** | Feasibility: {res['implementation_feasibility']}."
                )
                recommendations.append(
                    "Treat this delta as hypothetical scenario sensitivity; verify power/solar feasibility and sightlines on-site before work-order issuance."
                )
                tool_sources.append(f"simulator:{target_seg['segment_id']}")

        # Intent 2: Top N critical / maintenance / prioritized segments
        elif any(k in q_lower for k in ("most critical", "top", "priorit", "maintenance", "immediate", "queue")):
            match_n = re.search(r"\b(\d+)\b", q_lower)
            limit = min(int(match_n.group(1)), len(self.ranked)) if match_n else min(5, len(self.ranked))
            for r in self.ranked[:limit]:
                evidence_bullets.append(
                    f"**#{r['rank']} {r['segment_id']}** ({r['name']}): Priority **{r['priority_category']}** "
                    f"({r['priority_score']}/100), Risk **{r['risk_tier']}** ({r['risk_score']}/100). "
                    f"Drivers: {', '.join(r['main_contributing_factors']) or 'Routine'}."
                )
                tool_sources.append(f"priority:{r['segment_id']}")
            if self.ranked:
                top1 = self.ranked[0]
                recommendations.append(
                    f"Dispatch immediate field inspection to `{top1['segment_id']}`: {top1['recommended_inspection']}"
                )

        # Intent 3: Specific segment explanation ("Why is RG-NH48-001 high risk?")
        elif self._match_segment_in_query(query) is not None or "why" in q_lower:
            seg = self._match_segment_in_query(query) or (
                next((s for s in self.segments if s.get("risk_tier") == "High"), self.segments[0])
                if self.segments
                else None
            )
            if seg:
                r_item = next((r for r in self.ranked if r["segment_id"] == seg["segment_id"]), None)
                drivers = r_item["main_contributing_factors"] if r_item else []
                evidence_bullets.append(
                    f"Corridor `{seg['segment_id']}` ({seg['name']}) is rated **{seg.get('risk_tier')} Risk** "
                    f"({seg.get('risk_score')}/100, completeness {seg.get('data_completeness_pct')}%)."
                )
                evidence_bullets.append(
                    f"Observed infrastructure & weather: Surface={seg.get('surface_condition')}, "
                    f"Curvature={seg.get('curvature_index')}, Lighting={seg.get('lighting_status')}, "
                    f"Signage={seg.get('signage_quality')}, Weather={seg.get('weather_condition')} "
                    f"({seg.get('rainfall_mm_hr', 0)} mm/hr)."
                )
                if drivers:
                    evidence_bullets.append(f"Primary contributing factors: **{', '.join(drivers)}**.")
                for act in seg.get("recommended_actions", [])[:3]:
                    recommendations.append(act)
                tool_sources.append(f"segment:{seg['segment_id']}")

        # Fallback: Summarize top retrieved RAG evidence
        if not evidence_bullets:
            for item in retrieved[:4]:
                evidence_bullets.append(f"[{item['source_id']}] {item['excerpt']}")
            recommendations.append(
                "Review the retrieved records above in the Authority Action Center or run a What-If Simulation for targeted interventions."
            )

        # Optional LLM synthesis ONLY over retrieved facts when API key is configured
        llm_summary = self._optional_llm_synthesis(query, evidence_bullets, recommendations)
        all_sources = sorted(set(tool_sources + [r["source_id"] for r in retrieved]))

        return {
            "query": query,
            "mode": llm_summary["mode"],
            "answer_summary": llm_summary["text"],
            "evidence": evidence_bullets,
            "recommendations": recommendations,
            "sources": all_sources,
            "retrieved_context": retrieved,
            "disclaimer": (
                "All figures are retrieved strictly from the ROADGUARD AI 2.0 database and engines. "
                "Simulated reductions and heuristic scores are decision-support estimates, not empirical crash guarantees."
            ),
        }

    def _match_segment_in_query(self, query: str) -> Dict[str, Any] | None:
        q_upper = query.upper()
        for seg in self.segments:
            if seg["segment_id"].upper() in q_upper:
                return seg
        q_lower = query.lower()
        for seg in self.segments:
            name_tokens = [t for t in seg.get("name", "").lower().split() if len(t) > 4]
            if any(tok in q_lower for tok in name_tokens):
                return seg
        return None

    def _optional_llm_synthesis(
        self,
        query: str,
        evidence: List[str],
        recommendations: List[str],
    ) -> Dict[str, str]:
        context_block = "\n".join(f"- {e}" for e in evidence)
        rec_block = "\n".join(f"- {r}" for r in recommendations)

        if settings.GROQ_API_KEY:
            try:
                from groq import Groq  # type: ignore

                client = Groq(api_key=settings.GROQ_API_KEY)
                prompt = (
                    "You are the ROADGUARD AI 2.0 Safety Copilot. Answer strictly using ONLY the retrieved evidence below. "
                    "Do not invent any numbers or road segments.\n\n"
                    f"User Question: {query}\n\nRetrieved Evidence:\n{context_block}\n\n"
                    f"System Recommendations:\n{rec_block}"
                )
                resp = client.chat.completions.create(
                    model=settings.COPILOT_LLM_MODEL,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.1,
                    max_tokens=320,
                )
                return {"mode": f"Groq RAG ({settings.COPILOT_LLM_MODEL})", "text": resp.choices[0].message.content or ""}
            except Exception:
                pass

        if settings.OPENAI_API_KEY:
            try:
                from openai import OpenAI  # type: ignore

                client = OpenAI(api_key=settings.OPENAI_API_KEY)
                prompt = (
                    "You are the ROADGUARD AI 2.0 Safety Copilot. Answer strictly using ONLY the retrieved evidence below.\n\n"
                    f"User Question: {query}\n\nRetrieved Evidence:\n{context_block}\n\nRecommendations:\n{rec_block}"
                )
                resp = client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.1,
                    max_tokens=320,
                )
                return {"mode": "OpenAI RAG (gpt-4o-mini)", "text": resp.choices[0].message.content or ""}
            except Exception:
                pass

        # Grounded offline deterministic synthesis
        summary = (
            f"Based on **{len(evidence)}** retrieved record(s) from the live ROADGUARD AI 2.0 database:\n\n"
            "**Evidence:**\n" + context_block + "\n\n**Recommendations:**\n" + rec_block
        )
        return {"mode": "Grounded Offline RAG Synthesizer (TF-IDF + Live DB Tools)", "text": summary}
