import json
import logging
import math
import re
from typing import Any, Dict, List, Optional, Set, Tuple, Union

logger = logging.getLogger(__name__)


# Canonical 13 cataract surgical phases matching dataset glossary (P01..P13).
PHASE_ID_TO_NAME: Dict[str, str] = {
    "P01": "Incision",
    "P02": "Viscoelastic",
    "P03": "Capsulorhexis",
    "P04": "Hydrodissection",
    "P05": "Phacoemulsification",
    "P06": "Irrigation-Aspiration",
    "P07": "Capsule Polishing",
    "P08": "Lens Implantation",
    "P09": "Lens Positioning",
    "P10": "Viscoelastic Suction",
    "P11": "Anterior Chamber Flushing",
    "P12": "Tonifying-Antibiotics",
    "P13": "Idle",
}


def _canonicalize_name(name: str) -> str:
    """Normalize a phase name for exact dictionary comparison (punctuation/space/case insensitive)."""
    s = re.sub(r"[^a-z0-9]+", " ", str(name or "").strip().lower()).strip()
    return s


# Exact normalized full phase names -> canonical phase_id (NO substring matching).
PHASE_NAME_TO_ID: Dict[str, str] = {
    _canonicalize_name(name): pid for pid, name in PHASE_ID_TO_NAME.items()
}
# Safe exact clinical spelling equivalents (full phase names only).
PHASE_NAME_TO_ID.update(
    {
        "main incision": "P01",
        "corneal incision": "P01",
        "viscoelastic injection": "P02",
        "ovd injection": "P02",
        "continuous curvilinear capsulorhexis": "P03",
        "hydrodissection and hydrodelineation": "P04",
        "phaco": "P05",
        "irrigation and aspiration": "P06",
        "cortex removal": "P06",
        "polishing": "P07",
        "iol implantation": "P08",
        "intraocular lens implantation": "P08",
        "iol positioning": "P09",
        "intraocular lens positioning": "P09",
        "viscoelastic removal": "P10",
        "ovd removal": "P10",
        "ovd suction": "P10",
        "ac flushing": "P11",
        "tonifying and antibiotics": "P12",
        "stromal hydration and antibiotics": "P12",
        "inactive": "P13",
        "idle time": "P13",
    }
)


# Symmetric immediate clinical transition adjacency DAG for phacoemulsification cataract surgery.
# P02 (Viscoelastic) hub shortcut edges (P02<->P07/P08) removed to prevent reward hacking.
# P13 (Idle) intentionally has no active adjacent phase so predicting Idle never gains free partial credit.
CATARACT_PHASE_DAG: Dict[str, Set[str]] = {
    "P01": {"P02"},
    "P02": {"P01", "P03"},
    "P03": {"P02", "P04"},
    "P04": {"P03", "P05"},
    "P05": {"P04", "P06"},
    "P06": {"P05", "P07", "P08"},
    "P07": {"P06", "P08"},
    "P08": {"P06", "P07", "P09"},
    "P09": {"P08", "P10"},
    "P10": {"P09", "P11", "P12"},
    "P11": {"P10", "P12"},
    "P12": {"P10", "P11"},
    "P13": set(),
}


_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff]")


def _has_cjk_or_non_english(text: str) -> bool:
    """Detect CJK script drift in completions/reasoning."""
    return bool(text and _CJK_RE.search(str(text)))


# Domain keywords used solely for lightweight coherence verification on already-correct responses.
PHASE_COHERENCE_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "P01": ("incision", "keratome", "blade", "cornea", "paracentesis", "slit", "p01"),
    "P02": ("viscoelastic", "ovd", "cannula", "inject", "gel", "anterior chamber", "p02"),
    "P03": ("capsulorhexis", "capsule", "forceps", "cystotome", "flap", "circular", "tear", "p03"),
    "P04": ("hydrodissection", "fluid", "wave", "cannula", "mobiliz", "rotate", "nucleus", "p04"),
    "P05": ("phaco", "ultrasonic", "nucleus", "chopper", "fragment", "emulsif", "sculpt", "p05"),
    "P06": ("irrigation", "aspiration", "cortex", "cortical", "i/a", "ia", "residual", "p06"),
    "P07": ("polish", "posterior capsule", "capsule", "clean", "scrape", "p07"),
    "P08": ("implant", "iol", "injector", "cartridge", "insert", "unfold", "lens", "p08"),
    "P09": ("position", "dial", "hook", "sinsky", "center", "haptic", "optic", "lens", "p09"),
    "P10": ("viscoelastic", "suction", "ovd", "aspirat", "remov", "behind", "iol", "p10"),
    "P11": ("flush", "irrigat", "anterior chamber", "bss", "rinse", "wash", "p11"),
    "P12": ("tonif", "antibiotic", "hydrat", "stromal", "wound", "seal", "cefuroxime", "intracameral", "p12"),
    "P13": ("idle", "inactive", "no instrument", "no active", "pause", "empty", "outside", "p13"),
}

MCQ_TASK_TYPES = {"step_identification", "visual_observation", "instrument_identification"}
PHASE_TASK_TYPES = {"timestamp_to_phase", "contextual_phase_recognition"}
TEMPORAL_TASK_TYPES = {"boundary_detection", "temporal_localization"}


def extract_json_object(text: str) -> Optional[dict]:
    """
    Extracts the first valid JSON object from model completion text.
    Handles raw JSON, markdown-wrapped JSON (```json ... ```),
    and JSON embedded inside surrounding text.
    """
    if not isinstance(text, str):
        return None
    text = text.strip()
    if not text:
        return None

    # Fast path: entire text is valid JSON
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            return data
    except Exception:
        pass

    # Markdown code blocks ```json { ... } ``` or ``` { ... } ```
    code_block_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if code_block_match:
        try:
            data = json.loads(code_block_match.group(1))
            if isinstance(data, dict):
                return data
        except Exception:
            pass

    # Find outermost matching curly braces
    first_brace = text.find("{")
    last_brace = text.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        json_str = text[first_brace : last_brace + 1]
        try:
            data = json.loads(json_str)
            if isinstance(data, dict):
                return data
        except Exception:
            pass

    return None


def normalize_phase(val: Any) -> Optional[str]:
    """
    Normalizes a phase identifier strictly to canonical 'P01'..'P13'.
    Returns None if no valid P01..P13 code is present.
    """
    if val is None:
        return None
    val_str = str(val).strip().upper()
    if not val_str:
        return None
    # Strict match for P1..P13 or P01..P13
    m = re.search(r"\bP0?([1-9]|1[0-3])\b", val_str)
    if m:
        num = int(m.group(1))
        return f"P{num:02d}"
    return None


def normalize_phase_name(val: Any) -> Optional[str]:
    """
    Maps an exact normalized canonical phase name (e.g. 'Phacoemulsification') to 'P01'..'P13'.
    Strictly NO substring matching (fixes P0-6 exploit where 'a' matched 'Capsulorhexis').
    """
    if not isinstance(val, str):
        return None
    canon = _canonicalize_name(val)
    if not canon:
        return None
    return PHASE_NAME_TO_ID.get(canon)


def _extract_reasoning_text(parsed: Optional[dict]) -> Tuple[bool, str, bool]:
    """
    Validates reasoning fields for BOTH:
      - New schema: {"observation": "...", "reasoning": "...", "answer": ...}
      - Legacy schema: {"explanation": "...", "answer": ...}

    Returns:
      (is_valid_reasoning, combined_reasoning_text, has_structured_obs_reasoning)
    """
    if not isinstance(parsed, dict) or "answer" not in parsed:
        return False, "", False

    has_new = ("observation" in parsed) or ("reasoning" in parsed)
    has_legacy = "explanation" in parsed

    if has_new:
        obs = parsed.get("observation")
        reas = parsed.get("reasoning")
        # Prefer both observation & reasoning non-empty strings in new schema
        if isinstance(obs, str) and isinstance(reas, str):
            obs_s = obs.strip()
            reas_s = reas.strip()
            combined = f"{obs_s} {reas_s}".strip()
            if len(obs_s) >= 5 and len(reas_s) >= 5 and len(combined) >= 15:
                return True, combined, True
        # Graceful fallback if only one of observation/reasoning is present alongside >=15 chars
        parts = [p.strip() for p in (obs, reas) if isinstance(p, str) and p.strip()]
        combined = " ".join(parts).strip()
        if len(combined) >= 15:
            return True, combined, isinstance(obs, str) and bool(obs.strip())

    if has_legacy:
        expl = parsed.get("explanation")
        if isinstance(expl, str):
            expl_s = expl.strip()
            if len(expl_s) >= 15:
                return True, expl_s, False

    return False, "", False


def _compute_overlong_penalty(
    comp_tokens: Optional[int],
    max_comp_tokens: Optional[int],
    overlong_buffer_tokens: int = 100,
    overlong_penalty_max: float = 0.5,
) -> float:
    """
    DAPO Soft Overlong Reward Shaping:
      - 0.0 when comp_tokens <= max_comp_tokens - overlong_buffer_tokens
      - Linearly ramps from 0.0 down to -overlong_penalty_max inside buffer zone
      - -overlong_penalty_max when comp_tokens > max_comp_tokens
    """
    if (
        comp_tokens is None
        or max_comp_tokens is None
        or overlong_buffer_tokens <= 0
        or overlong_penalty_max <= 0.0
    ):
        return 0.0

    max_len = int(max_comp_tokens)
    buf = min(int(overlong_buffer_tokens), max(1, max_len))
    thresh = max_len - buf
    n_tok = int(comp_tokens)

    if n_tok <= thresh:
        return 0.0
    if n_tok >= max_len:
        return -float(overlong_penalty_max)
    frac = (n_tok - thresh) / float(buf)
    return -float(overlong_penalty_max) * frac


def _is_valid_number(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def _parse_float(val: Any) -> Optional[float]:
    if isinstance(val, bool):
        return None
    try:
        v = float(val)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _check_reasoning_timestamps(reasoning_text: str, targets: List[float], tol: float = 2.5) -> bool:
    """Checks whether reasoning cites a numeric timestamp reasonably consistent with predicted timestamps."""
    if not reasoning_text:
        return False
    nums = re.findall(r"\b(\d+(?:\.\d+)?)\s*(?:s|sec|second|seconds)?\b", reasoning_text.lower())
    parsed_nums = []
    for n in nums:
        try:
            parsed_nums.append(float(n))
        except ValueError:
            pass
    if not parsed_nums:
        return False
    for t in targets:
        if any(abs(v - t) <= tol for v in parsed_nums):
            return True
    return False


def _infer_task_type(ground_truth: Any) -> str:
    if isinstance(ground_truth, dict):
        if "timestamp" in ground_truth:
            return "boundary_detection"
        if "start" in ground_truth and "end" in ground_truth:
            return "temporal_localization"
        if "phase_id" in ground_truth or "phase" in ground_truth or "phase_name" in ground_truth:
            return "contextual_phase_recognition"
    elif isinstance(ground_truth, str):
        if normalize_phase(ground_truth) is not None:
            return "contextual_phase_recognition"
        return "step_identification"
    return "unknown"


def compute_reward(
    prediction: str,
    task_type: str,
    ground_truth: Any,
    duration_sec: Optional[float] = None,
    invalid_format_penalty: float = -0.2,
    comp_tokens: Optional[int] = None,
    max_comp_tokens: Optional[int] = None,
    overlong_buffer_tokens: int = 100,
    overlong_penalty_max: float = 0.5,
    phase_dag_partial_credit: float = 0.0,
) -> Dict[str, Any]:
    """
    Hardened deterministic surgical video reward function (Interface Contract #14).

    Key guarantees:
      - P0-5 fix: invalid JSON / missing required keys / reasoning < 15 chars receives explicit
        negative `format_reward = -abs(invalid_format_penalty)` (default -0.2), while valid schema
        receives `format_reward = 0.0` so wrong valid-JSON responses never gain positive reward.
      - P0-6 fix: phase matching uses canonical phase_id (P01..P13) or exact normalized full
        phase_name only (no substring matching) and penalizes phase_id/phase_name contradictions.
      - v2.1 fix: phase partial credit defaults to 0.0 (`phase_dag_partial_credit=0.0`) to eliminate
        P02 hub reward hacking; CJK language drift triggers -0.1 format penalty (clamped at
        neg_penalty) and suppresses coherence bonuses; coherence bonuses require exact correctness
        and real clinical keywords on MCQ.
      - P1-10 fix: supports both {"observation", "reasoning", "answer"} and legacy {"explanation", "answer"},
        enforces non-empty reasoning (>= 15 chars) across all tasks, rejects reversed (start >= end),
        negative, and out-of-bounds (> duration_sec + 1.0) timestamps.
      - DAPO soft overlong reward shaping in (max_comp_tokens - overlong_buffer_tokens, max_comp_tokens].
    """
    neg_penalty = -abs(float(invalid_format_penalty))
    has_cjk = _has_cjk_or_non_english(prediction)
    overlong_penalty = _compute_overlong_penalty(
        comp_tokens=comp_tokens,
        max_comp_tokens=max_comp_tokens,
        overlong_buffer_tokens=overlong_buffer_tokens,
        overlong_penalty_max=overlong_penalty_max,
    )

    qtype = (task_type or "").strip().lower()
    if qtype not in (MCQ_TASK_TYPES | PHASE_TASK_TYPES | TEMPORAL_TASK_TYPES):
        inferred = _infer_task_type(ground_truth)
        if not hasattr(compute_reward, "_warned_qtypes"):
            compute_reward._warned_qtypes = set()
        if qtype not in compute_reward._warned_qtypes:
            logger.warning(
                "compute_reward: unknown task_type='%s' -> inferred '%s' from ground_truth",
                task_type,
                inferred,
            )
            compute_reward._warned_qtypes.add(qtype)
        qtype = inferred

    parsed = extract_json_object(prediction)
    json_valid = parsed is not None
    reasoning_ok, reasoning_text, has_structured_obs = _extract_reasoning_text(parsed)

    default_metric_name = (
        "mcq_accuracy"
        if qtype in MCQ_TASK_TYPES
        else "phase_dag_score"
        if qtype in PHASE_TASK_TYPES
        else "boundary_exp_reward"
        if qtype == "boundary_detection"
        else "tiou"
        if qtype == "temporal_localization"
        else "task_reward"
    )

    if not json_valid or not reasoning_ok:
        total_r = neg_penalty + overlong_penalty
        return {
            "total_reward": float(total_r),
            "task_reward": 0.0,
            "format_reward": float(neg_penalty),
            "coherence_bonus": 0.0,
            "overlong_penalty": float(overlong_penalty),
            "is_correct": False,
            "json_valid": bool(json_valid),
            "parsed": parsed,
            "metric_name": default_metric_name,
            "metric_value": 0.0,
        }

    ans_obj = parsed.get("answer")
    reasoning_lower = reasoning_text.lower()
    task_reward = 0.0
    format_reward = 0.0
    coherence_bonus = 0.0
    is_correct = False
    metric_name = default_metric_name
    metric_value = 0.0

    # ── 1. MCQ Tasks ──────────────────────────────────────────────────────────
    if qtype in MCQ_TASK_TYPES:
        gold_letter = str(ground_truth).strip().upper()
        m_gold = re.match(r"^([A-D])(?:\b|\)|\.|$)", gold_letter)
        if m_gold:
            gold_letter = m_gold.group(1)

        if not isinstance(ans_obj, str):
            format_reward = neg_penalty
        else:
            raw_ans = ans_obj.strip().upper()
            m_pred = re.match(r"^([A-D])(?:\b|\)|\.|$)", raw_ans)
            if not m_pred:
                format_reward = neg_penalty
            else:
                pred_letter = m_pred.group(1)
                if pred_letter == gold_letter:
                    task_reward = 1.0
                    is_correct = True
                    # Award coherence bonus strictly when reasoning contains real clinical keywords and no CJK drift
                    has_visual_cue = any(
                        kw in reasoning_lower
                        for kw in (
                            "cornea", "incision", "blade", "keratome", "forceps", "phaco",
                            "cannula", "lens", "iol", "capsule", "cortex", "viscoelastic",
                            "pupil", "iris", "anterior chamber", "instrument", "tip", "fluid",
                            "hook", "chopper", "aspirat", "irrigat", "visible", "observe",
                        )
                    )
                    if len(reasoning_text) >= 30 and has_visual_cue and not has_cjk and not _has_cjk_or_non_english(reasoning_text):
                        coherence_bonus = 0.05
        metric_value = task_reward

    # ── 2. Phase Recognition Tasks ────────────────────────────────────────────
    elif qtype in PHASE_TASK_TYPES:
        if isinstance(ground_truth, dict):
            gt_phase = normalize_phase(ground_truth.get("phase_id", ground_truth.get("phase")))
            if gt_phase is None:
                gt_phase = normalize_phase_name(ground_truth.get("phase_name", ""))
        else:
            gt_phase = normalize_phase(ground_truth) or normalize_phase_name(str(ground_truth))

        pred_id: Optional[str] = None
        pred_name_raw: str = ""
        pred_name_id: Optional[str] = None
        schema_bad = False

        if isinstance(ans_obj, dict):
            raw_pid = ans_obj.get("phase_id", ans_obj.get("phase"))
            raw_pname = ans_obj.get("phase_name")
            if raw_pid is not None:
                pred_id = normalize_phase(raw_pid)
                if pred_id is None:
                    schema_bad = True
            if raw_pname is not None:
                if not isinstance(raw_pname, str):
                    schema_bad = True
                else:
                    pred_name_raw = raw_pname.strip()
                    if pred_name_raw:
                        pred_name_id = normalize_phase_name(pred_name_raw)
                        # If phase_name is provided alongside phase_id and doesn't map to any valid phase
                        # or contradicts phase_id, reject!
                        if pred_name_id is None:
                            schema_bad = True
            if pred_id is None and pred_name_id is None:
                schema_bad = True
            elif pred_id is not None and pred_name_id is not None and pred_id != pred_name_id:
                # Direct phase_id vs phase_name contradiction -> penalize!
                schema_bad = True
        elif isinstance(ans_obj, str):
            pred_id = normalize_phase(ans_obj) or normalize_phase_name(ans_obj)
            if pred_id is None:
                schema_bad = True
        else:
            schema_bad = True

        if schema_bad or gt_phase is None:
            format_reward = neg_penalty
        else:
            resolved_pred = pred_id or pred_name_id
            dag_partial = max(0.0, float(phase_dag_partial_credit or 0.0))
            if resolved_pred == gt_phase:
                task_reward = 1.0
                is_correct = True
            elif dag_partial > 0.0 and resolved_pred in CATARACT_PHASE_DAG.get(gt_phase, set()):
                task_reward = dag_partial
                is_correct = False
            else:
                task_reward = 0.0
                is_correct = False

            if is_correct and resolved_pred is not None and not has_cjk and not _has_cjk_or_non_english(reasoning_text):
                kws = PHASE_COHERENCE_KEYWORDS.get(resolved_pred, ())
                canon_name = PHASE_ID_TO_NAME.get(resolved_pred, "").lower()
                if (canon_name and canon_name in reasoning_lower) or any(
                    kw in reasoning_lower for kw in kws
                ):
                    coherence_bonus = 0.05

        metric_value = task_reward

    # ── 3. Boundary Detection ─────────────────────────────────────────────────
    elif qtype == "boundary_detection":
        gt_t = _parse_float(ground_truth.get("timestamp")) if isinstance(ground_truth, dict) else _parse_float(ground_truth)
        pred_t = _parse_float(ans_obj.get("timestamp")) if isinstance(ans_obj, dict) else None

        if gt_t is None or pred_t is None:
            format_reward = neg_penalty
        elif pred_t < 0.0 or (duration_sec is not None and duration_sec > 0.0 and pred_t > float(duration_sec) + 1.0):
            # Reject negative or out-of-bounds timestamps (P1-10)
            format_reward = neg_penalty
            task_reward = 0.0
        else:
            err = abs(pred_t - gt_t)
            task_reward = math.exp(-err / 1.5)
            is_correct = err <= 1.5
            if (
                task_reward >= 0.3
                and not has_cjk
                and not _has_cjk_or_non_english(reasoning_text)
                and (
                    _check_reasoning_timestamps(reasoning_text, [pred_t], tol=2.0)
                    or any(kw in reasoning_lower for kw in ("begins", "starts", "transition", "inactive", "phase", "enter"))
                )
            ):
                coherence_bonus = 0.05

        metric_value = task_reward

    # ── 4. Temporal Localization ──────────────────────────────────────────────
    elif qtype == "temporal_localization":
        gt_start = _parse_float(ground_truth.get("start")) if isinstance(ground_truth, dict) else None
        gt_end = _parse_float(ground_truth.get("end")) if isinstance(ground_truth, dict) else None
        pred_start = _parse_float(ans_obj.get("start")) if isinstance(ans_obj, dict) else None
        pred_end = _parse_float(ans_obj.get("end")) if isinstance(ans_obj, dict) else None

        if gt_start is None or gt_end is None or pred_start is None or pred_end is None:
            format_reward = neg_penalty
        elif (
            pred_start < 0.0
            or pred_end < 0.0
            or pred_start >= pred_end
            or (
                duration_sec is not None
                and duration_sec > 0.0
                and (pred_start > float(duration_sec) + 1.0 or pred_end > float(duration_sec) + 1.0)
            )
        ):
            # Reject reversed (start >= end), negative, or out-of-bounds intervals (P1-10)
            format_reward = neg_penalty
            task_reward = 0.0
        else:
            inter = max(0.0, min(pred_end, gt_end) - max(pred_start, gt_start))
            union = (pred_end - pred_start) + (gt_end - gt_start) - inter
            tiou = (inter / union) if union > 0.0 else 0.0
            task_reward = tiou
            is_correct = tiou >= 0.5
            if (
                tiou >= 0.3
                and not has_cjk
                and not _has_cjk_or_non_english(reasoning_text)
                and (
                    _check_reasoning_timestamps(reasoning_text, [pred_start, pred_end], tol=2.5)
                    or any(kw in reasoning_lower for kw in ("from", "until", "between", "phase", "interval", "begins", "ends"))
                )
            ):
                coherence_bonus = 0.05

        metric_value = task_reward

    has_cjk = has_cjk or _has_cjk_or_non_english(reasoning_text)
    if has_cjk:
        format_reward = max(neg_penalty, format_reward - 0.1)
        coherence_bonus = 0.0

    total_reward = task_reward + format_reward + coherence_bonus + overlong_penalty

    return {
        "total_reward": float(total_reward),
        "task_reward": float(task_reward),
        "format_reward": float(format_reward),
        "coherence_bonus": float(coherence_bonus),
        "overlong_penalty": float(overlong_penalty),
        "is_correct": bool(is_correct),
        "json_valid": bool(json_valid),
        "parsed": parsed,
        "metric_name": metric_name,
        "metric_value": float(metric_value),
    }


def compute_rewards_batch(
    predictions: List[str],
    task_types: List[str],
    ground_truths: List[Any],
    durations_sec: Optional[List[Optional[float]]] = None,
    invalid_format_penalty: float = -0.2,
    comp_tokens_list: Optional[List[Optional[int]]] = None,
    max_comp_tokens: Optional[int] = None,
    overlong_buffer_tokens: int = 100,
    overlong_penalty_max: float = 0.5,
    phase_dag_partial_credit: float = 0.0,
) -> List[Dict[str, Any]]:
    """Batch wrapper around compute_reward returning full structured reward dicts."""
    n = len(predictions)
    durs = durations_sec if durations_sec is not None else [None] * n
    toks = comp_tokens_list if comp_tokens_list is not None else [None] * n
    results = []
    for pred, ttype, gt, dur, ntok in zip(predictions, task_types, ground_truths, durs, toks):
        results.append(
            compute_reward(
                prediction=pred,
                task_type=ttype,
                ground_truth=gt,
                duration_sec=dur,
                invalid_format_penalty=invalid_format_penalty,
                comp_tokens=ntok,
                max_comp_tokens=max_comp_tokens,
                overlong_buffer_tokens=overlong_buffer_tokens,
                overlong_penalty_max=overlong_penalty_max,
                phase_dag_partial_credit=phase_dag_partial_credit,
            )
        )
    return results


# ── Backward-compatible wrappers for legacy callers ───────────────────────────

def score_mcq_reward(completion_text: str, gold_answer: str, allow_fallback: bool = False) -> Tuple[float, float]:
    res = compute_reward(completion_text, "step_identification", gold_answer, invalid_format_penalty=-0.2)
    return res["task_reward"], (1.0 if res["format_reward"] >= 0.0 else 0.0)


def score_boundary_detection(
    completion_text: str,
    gold_answer: Dict[str, Any],
    tau: float = 1.5,
    allow_fallback: bool = False,
    duration_sec: Optional[float] = None,
) -> Tuple[float, float]:
    res = compute_reward(
        completion_text,
        "boundary_detection",
        gold_answer,
        duration_sec=duration_sec,
        invalid_format_penalty=-0.2,
    )
    return res["task_reward"], (1.0 if res["format_reward"] >= 0.0 else 0.0)


def score_temporal_localization(
    completion_text: str,
    gold_answer: Dict[str, Any],
    allow_fallback: bool = False,
    duration_sec: Optional[float] = None,
) -> Tuple[float, float]:
    res = compute_reward(
        completion_text,
        "temporal_localization",
        gold_answer,
        duration_sec=duration_sec,
        invalid_format_penalty=-0.2,
    )
    return res["task_reward"], (1.0 if res["format_reward"] >= 0.0 else 0.0)


def score_phase_recognition(
    completion_text: str,
    gold_answer: Union[Dict[str, Any], str],
    allow_fallback: bool = False,
) -> Tuple[float, float]:
    res = compute_reward(completion_text, "contextual_phase_recognition", gold_answer, invalid_format_penalty=-0.2)
    return res["task_reward"], (1.0 if res["format_reward"] >= 0.0 else 0.0)


def compute_reward_single(
    completion_text: str,
    correct_answer: Any,
    question_type: str,
    fmt_weight: float = 0.05,
    *,
    allow_fallback: bool = False,
    duration_sec: Optional[float] = None,
    invalid_format_penalty: float = -0.2,
) -> Dict[str, Any]:
    res = compute_reward(
        prediction=completion_text,
        task_type=question_type,
        ground_truth=correct_answer,
        duration_sec=duration_sec,
        invalid_format_penalty=invalid_format_penalty,
    )
    res["reward"] = res["total_reward"]
    return res


def compute_grpo_rewards(
    completions: List[str],
    correct_answers: List[Any],
    question_types: List[str],
    fmt_weight: float = 0.05,
    allow_fallback: bool = False,
    durations_sec: Optional[List[Optional[float]]] = None,
    invalid_format_penalty: float = -0.2,
) -> List[float]:
    batch = compute_rewards_batch(
        predictions=completions,
        task_types=question_types,
        ground_truths=correct_answers,
        durations_sec=durations_sec,
        invalid_format_penalty=invalid_format_penalty,
    )
    return [r["total_reward"] for r in batch]
