# -*- coding: utf-8 -*-
"""Motore B ontology + reliability-levels schema and validators (B2A).

Defines the multilabel ontology (9 classes, overlapping, with explicit
UNKNOWN / UNCERTAIN / NOT_PRESENT) and the label record schema with L0-L3
reliability levels. B2A only defines and validates the schema: existing
legacy labels (seed_cells_108.json, B1 recorder rows) are NOT migrated.

Rules enforced by `validate_label_record`:
  * all 9 classes are present with a state in {PRESENT, NOT_PRESENT, UNCERTAIN, UNKNOWN};
  * L0 = automatic pattern (NOT confirmed meteorological truth), needs evidence;
  * L1 = classification supported by radar evidence;
  * L2 = expert review (reviewer, reviewed_at, decision);
  * L3 = independent confirmation (independent source != label source);
  * for L0/L1 a PRESENT class needs >=2 distinct evidence kinds and the
    class-specific required kinds: no automatic class from a single feature.
"""
import datetime as dt
import json
from pathlib import Path

SCHEMA_DIR = Path(__file__).resolve().parent / "schemas"
ONTOLOGY_PATH = SCHEMA_DIR / "ontology_v1.json"
LABEL_SCHEMA_PATH = SCHEMA_DIR / "label_schema_v1.json"
DOPPLER_PARAMS_PATH = SCHEMA_DIR / "doppler_params_v1.json"
ARCHIVE_MANIFEST_PATH = SCHEMA_DIR / "archive_manifest_v1.json"

STATES = ("NOT_PRESENT", "UNCERTAIN", "UNKNOWN", "PRESENT")
RELIABILITY_LEVELS = ("L0", "L1", "L2", "L3")
RADAR_EVIDENCE_KINDS = ("reflectivity", "doppler", "temporal", "morphology", "radar_geometry")
EXPECTED_CLASS_IDS = (
    "convective_cell",
    "intense_convective_cell",
    "organized_convective_cell",
    "supercell",
    "rotation_signature",
    "squall_line",
    "bow_echo",
    "hail_potential",
    "dissipation",
)


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_ontology():
    return load_json(ONTOLOGY_PATH)


def load_label_schema():
    return load_json(LABEL_SCHEMA_PATH)


def load_doppler_params_example():
    return load_json(DOPPLER_PARAMS_PATH)


ONTOLOGY = load_ontology()
LABEL_SCHEMA = load_label_schema()


def class_ids():
    return [c["id"] for c in ONTOLOGY["classes"]]


def class_map():
    return {c["id"]: c for c in ONTOLOGY["classes"]}


def state_values():
    return list(ONTOLOGY["state_values"])


def evidence_kinds():
    return list(ONTOLOGY["evidence_kinds"])


def empty_labels(state="UNKNOWN"):
    if state not in STATES:
        raise ValueError("invalid state: %r" % (state,))
    return {cid: state for cid in class_ids()}


def _valid_iso_z(value):
    if not isinstance(value, str) or not value.endswith("Z"):
        return False
    try:
        dt.datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ")
        return True
    except ValueError:
        return False


def _check_evidence_list(items, where, errors, require_detail=False):
    if not isinstance(items, list):
        errors.append("%s: evidence must be a list" % where)
        return []
    good = []
    kinds = set(evidence_kinds())
    for i, it in enumerate(items):
        if not isinstance(it, dict):
            errors.append("%s[%d]: evidence item must be an object" % (where, i))
            continue
        kind = it.get("kind")
        if kind not in kinds:
            errors.append("%s[%d]: invalid evidence kind %r" % (where, i, kind))
            continue
        if require_detail and not str(it.get("detail", "")).strip():
            errors.append("%s[%d]: evidence detail is empty" % (where, i))
            continue
        good.append(it)
    return good


def validate_label_record(rec):
    """Return a list of validation errors (empty list == valid)."""
    errors = []
    if not isinstance(rec, dict):
        return ["record must be an object"]
    schema = LABEL_SCHEMA
    for f in schema["required_fields"]:
        if f not in rec:
            errors.append("missing required field: %s" % f)
    if errors:
        return errors
    if not str(rec.get("label_id", "")).strip():
        errors.append("label_id is empty")
    if rec.get("ontology_version") != ONTOLOGY["schema_id"]:
        errors.append("ontology_version must be %s" % ONTOLOGY["schema_id"])
    if not str(rec.get("event_id", "")).strip():
        errors.append("event_id is empty")
    if not _valid_iso_z(rec.get("timestamp_utc")):
        errors.append("timestamp_utc must be ISO8601 UTC ending in Z")
    if not _valid_iso_z(rec.get("created_at")):
        errors.append("created_at must be ISO8601 UTC ending in Z")
    if not str(rec.get("source", "")).strip():
        errors.append("source is empty")
    if not str(rec.get("method", "")).strip():
        errors.append("method is empty")
    level = rec.get("reliability_level")
    if level not in RELIABILITY_LEVELS:
        errors.append("reliability_level must be one of %s" % (list(RELIABILITY_LEVELS),))
    labels = rec.get("labels")
    if not isinstance(labels, dict):
        errors.append("labels must be an object")
        return errors
    expected = set(class_ids())
    got = set(labels.keys())
    if got != expected:
        missing = sorted(expected - got)
        extra = sorted(got - expected)
        if missing:
            errors.append("labels missing classes: %s" % missing)
        if extra:
            errors.append("labels unknown classes: %s" % extra)
    for cid in sorted(got & expected):
        if labels[cid] not in STATES:
            errors.append("labels.%s: invalid state %r" % (cid, labels[cid]))

    ev_global = _check_evidence_list(rec.get("evidence"), "evidence", errors,
                                     require_detail=True)
    ce = rec.get("class_evidence", {})
    if ce is not None and not isinstance(ce, dict):
        errors.append("class_evidence must be an object")
        ce = {}
    ce = ce or {}
    for k in ce:
        if k not in expected:
            errors.append("class_evidence: unknown class %r" % (k,))
    cmap = class_map()
    for cid in sorted(got & expected):
        st = labels.get(cid)
        items = _check_evidence_list(ce.get(cid, []), "class_evidence.%s" % cid,
                                     errors, require_detail=False) if cid in ce else []
        if st in ("UNCERTAIN", "NOT_PRESENT", "PRESENT") and not items:
            errors.append("class_evidence.%s: required for state %s" % (cid, st))
        if st == "PRESENT" and level in ("L0", "L1"):
            req = cmap[cid].get("present_requires_automatic") or {}
            min_kinds = int(req.get("min_distinct_evidence_kinds", 2))
            kinds = {it.get("kind") for it in items}
            if len(kinds) < min_kinds:
                errors.append(
                    "class_evidence.%s: PRESENT at %s needs >=%d distinct evidence kinds "
                    "(no automatic class from a single feature), got %s"
                    % (cid, level, min_kinds, sorted(k for k in kinds if k)))
            must_any = req.get("must_include_any_of") or []
            if must_any and not (kinds & set(must_any)):
                errors.append(
                    "class_evidence.%s: PRESENT at %s needs at least one of %s"
                    % (cid, level, must_any))

    if level == "L0":
        if not ev_global:
            errors.append("L0 requires at least one global evidence item")
    elif level == "L1":
        all_ev = list(ev_global) + [it for items in ce.values() if isinstance(items, list)
                                    for it in items if isinstance(it, dict)]
        if not any(it.get("kind") in RADAR_EVIDENCE_KINDS for it in all_ev):
            errors.append("L1 requires at least one radar evidence item")
    elif level == "L2":
        rv = rec.get("review")
        if not isinstance(rv, dict):
            errors.append("L2 requires review object")
        else:
            if not str(rv.get("reviewer", "")).strip():
                errors.append("L2 review.reviewer is empty")
            if not _valid_iso_z(rv.get("reviewed_at")):
                errors.append("L2 review.reviewed_at must be ISO8601 UTC ending in Z")
            if rv.get("decision") not in ("confirmed", "rejected", "modified"):
                errors.append("L2 review.decision must be confirmed|rejected|modified")
    elif level == "L3":
        cf = rec.get("confirmation")
        if not isinstance(cf, dict):
            errors.append("L3 requires confirmation object")
        else:
            src = str(cf.get("independent_source", "")).strip()
            if not src:
                errors.append("L3 confirmation.independent_source is empty")
            elif src.lower() == str(rec.get("source", "")).strip().lower():
                errors.append("L3 independent_source must differ from label source")
            if not str(cf.get("reference", "")).strip():
                errors.append("L3 confirmation.reference is empty")
            if not _valid_iso_z(cf.get("confirmed_at")):
                errors.append("L3 confirmation.confirmed_at must be ISO8601 UTC ending in Z")
            if cf.get("is_independent") is not True:
                errors.append("L3 confirmation.is_independent must be true")
    return errors


def make_label_record(label_id, event_id, timestamp_utc, source, level, method,
                      labels=None, class_evidence=None, evidence=None,
                      created_at=None, observation_id=None, **extra):
    rec = {
        "label_id": label_id,
        "ontology_version": ONTOLOGY["schema_id"],
        "event_id": event_id,
        "observation_id": observation_id,
        "timestamp_utc": timestamp_utc,
        "source": source,
        "reliability_level": level,
        "method": method,
        "labels": labels if labels is not None else empty_labels("UNKNOWN"),
        "class_evidence": class_evidence or {},
        "evidence": evidence or [],
        "created_at": created_at or dt.datetime.now(dt.timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"),
    }
    rec.update(extra)
    return rec
