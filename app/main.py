import logging
import re
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Optional

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import ValidationError
from sqlalchemy import delete, desc, func, select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db import check_db_connection, get_db, init_db
from app.models import AuthSession, ChatMessageRecord, ChatSession, PredictionRecord, UploadedReport, User
from app.schemas import (
    AlzheimersRequest,
    CancerRequest,
    ChatRequest,
    ChatResponse,
    ChatSessionRenameRequest,
    DeleteAccountRequest,
    DiabetesRequest,
    FeatureContribution,
    LoginRequest,
    PasswordChangeRequest,
    PredictionResponse,
    PreferencesUpdateRequest,
    ProfileUpdateRequest,
    RegisterRequest,
)
from app.services.auth_service import (
    clear_session_cookie,
    create_session,
    get_user_by_session_token,
    hash_password,
    revoke_other_sessions,
    revoke_session,
    serialize_user,
    set_session_cookie,
    verify_password,
)
from app.services.export_service import build_predictions_csv, build_predictions_pdf
from app.services.llm_service import (
    LLMAuthError,
    LLMModelNotFoundError,
    LLMNotConfiguredError,
    LLMProviderError,
    LLMRateLimitError,
    LLMService,
)
from app.services.ml_service import MLService, PredictionResult
from app.services.report_service import (
    ReportTooLargeError,
    UnsupportedReportError,
    parse_report_file,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

EMAIL_RE = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]+$")

settings = get_settings()
ml_service = MLService(settings)
llm_service = LLMService(settings)


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        init_db()
        logger.info("Database initialized (%s)", settings.database_backend)
    except Exception:
        logger.exception("Database initialization failed")
    yield


app = FastAPI(title=settings.app_name, debug=settings.debug, version="1.4.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE"],
    allow_headers=["*"],
)

if settings.static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(settings.static_dir)), name="static")

templates = Jinja2Templates(directory=str(settings.templates_dir))


# ---------------------------------------------------------------------------
# Auth & Helper Utilities
# ---------------------------------------------------------------------------


def _get_optional_user(request: Request, db: Session = Depends(get_db)) -> User | None:
    token = request.cookies.get(settings.session_cookie_name)
    return get_user_by_session_token(db, token)


def _require_user(request: Request, db: Session = Depends(get_db)) -> User:
    user = _get_optional_user(request, db)
    if user is None:
        raise HTTPException(status_code=401, detail="Authentication required. Please sign in.")
    return user


def _active_user_ref(user: User | None) -> str:
    return str(user.id) if user is not None else "guest"


def _normalize_email(email: str) -> str:
    cleaned = email.strip().lower()
    if not EMAIL_RE.match(cleaned):
        raise HTTPException(status_code=422, detail="Please enter a valid email address.")
    return cleaned


def _serialize_prediction_record(rec: PredictionRecord) -> dict:
    return {
        "id": rec.id,
        "disease": rec.disease,
        "disease_display": rec.disease_display,
        "result_label": rec.result_label,
        "is_positive": rec.is_positive,
        "probability": round(float(rec.probability), 2),
        "model_name": rec.model_name,
        "inputs": rec.inputs_json or {},
        "feature_contributions": rec.contributions_json or [],
        "insights": rec.insights_json,
        "insights_source": rec.insights_source,
        "created_at": rec.created_at.isoformat() if rec.created_at else None,
    }


def _serialize_report_record(rep: UploadedReport) -> dict:
    return {
        "id": rep.id,
        "filename": rep.filename,
        "file_type": rep.file_type,
        "extracted_text_preview": rep.extracted_text_preview,
        "extracted_metrics": rep.extracted_metrics_json or {},
        "suggested_disease": rep.suggested_disease,
        "created_at": rep.created_at.isoformat() if rep.created_at else None,
    }


def _build_and_store_prediction(
    prediction: PredictionResult,
    disease_key: str,
    raw_inputs: dict,
    db: Session,
    user_ref: str,
) -> PredictionResponse:
    insights = None
    insights_source = None
    if prediction.is_positive:
        insights, insights_source = llm_service.get_disease_insights(
            prediction.disease, prediction.profile_summary
        )

    contributions = [
        FeatureContribution(
            feature=item.feature,
            label=item.label,
            value=item.value,
            contribution=item.contribution,
            direction=item.direction,
            bar_pct=item.bar_pct,
        )
        for item in prediction.feature_contributions
    ]

    prediction_id: int | None = None
    try:
        record = PredictionRecord(
            disease=disease_key,
            disease_display=prediction.disease,
            result_label=prediction.result,
            is_positive=prediction.is_positive,
            probability=prediction.probability,
            model_name=prediction.model_name or "xgboost",
            inputs_json=raw_inputs,
            contributions_json=[c.model_dump() for c in contributions],
            insights_json=insights,
            insights_source=insights_source,
            user_ref=user_ref,
        )
        db.add(record)
        db.commit()
        db.refresh(record)
        prediction_id = record.id
    except Exception:
        db.rollback()
        logger.exception("Failed to persist prediction record")

    return PredictionResponse(
        prediction_id=prediction_id,
        disease=prediction.disease,
        result=prediction.result,
        is_positive=prediction.is_positive,
        probability=prediction.probability,
        probability_display=prediction.probability_display,
        model_name=prediction.model_name,
        explainability_method=prediction.explainability_method,
        feature_contributions=contributions,
        health_impact=insights["health_impact"] if insights else None,
        risk_factors=insights["risk_factors"] if insights else [],
        recommendations=insights["recommendations"] if insights else [],
        insights_source=insights_source,
    )


def _render_result(request: Request, response: PredictionResponse) -> HTMLResponse:
    return templates.TemplateResponse(
        request=request,
        name="result.html",
        context={
            "request": request,
            "prediction_id": response.prediction_id,
            "disease": response.disease,
            "result": response.result,
            "probability": response.probability_display,
            "is_positive": response.is_positive,
            "model_name": response.model_name,
            "explainability_method": response.explainability_method,
            "feature_contributions": [item.model_dump() for item in response.feature_contributions],
            "health_impact": response.health_impact,
            "risk_factors": response.risk_factors,
            "recommendations": response.recommendations,
            "insights_source": response.insights_source,
        },
    )


def _render_error(request: Request, disease: str, message: str, status_code: int = 400) -> HTMLResponse:
    return templates.TemplateResponse(
        request=request,
        name="result.html",
        context={
            "request": request,
            "disease": disease,
            "result": "Error occurred",
            "probability": message,
            "is_positive": False,
        },
        status_code=status_code,
    )


def _format_validation_error(exc: ValidationError) -> str:
    messages = []
    for err in exc.errors():
        loc = ".".join(str(part) for part in err.get("loc", ()))
        msg = err.get("msg", "Invalid input")
        messages.append(f"{loc}: {msg}" if loc else msg)
    return "; ".join(messages)


# ---------------------------------------------------------------------------
# Health & Page Routes
# ---------------------------------------------------------------------------


@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    return FileResponse(settings.static_dir / "favicon.svg", media_type="image/svg+xml")


@app.get("/health")
async def health_check() -> JSONResponse:
    models = ml_service.model_status()
    db_ok = check_db_connection()
    all_ready = all(models.values()) and db_ok
    return JSONResponse(
        status_code=200 if all_ready else 503,
        content={
            "status": "ok" if all_ready else "degraded",
            "models": models,
            "database_backend": settings.database_backend,
            "database_ok": db_ok,
            "auth_mode": "session_cookie_db",
            "llm_provider": llm_service.provider,
            "llm_model": llm_service.model,
            "llm_configured": llm_service.is_configured,
            "environment": settings.environment,
        },
    )


@app.get("/", response_class=HTMLResponse)
async def landing(request: Request):
    return templates.TemplateResponse(request=request, name="landing.html", context={"request": request})


@app.get("/dashboard", response_class=HTMLResponse)
async def dashboard(request: Request):
    return templates.TemplateResponse(request=request, name="index.html", context={"request": request})


@app.get("/get-started", response_class=HTMLResponse)
async def get_started(request: Request):
    return templates.TemplateResponse(request=request, name="auth.html", context={"request": request})


@app.get("/setting", response_class=HTMLResponse)
async def settings_page(request: Request):
    return templates.TemplateResponse(request=request, name="settings.html", context={"request": request})


@app.get("/chat", response_class=HTMLResponse)
async def chat_page(request: Request):
    return templates.TemplateResponse(request=request, name="chat.html", context={"request": request})


# ---------------------------------------------------------------------------
# Self-Contained Authentication APIs (SQLite / MySQL 9.4)
# ---------------------------------------------------------------------------


@app.post("/api/v1/auth/register")
async def api_register(payload: RegisterRequest, db: Session = Depends(get_db)):
    username = payload.username.strip()
    if len(username) < 3:
        raise HTTPException(status_code=422, detail="Username must be at least 3 characters long.")
    email = _normalize_email(payload.email)

    existing_email = db.scalar(select(User).where(func.lower(User.email) == email))
    if existing_email is not None:
        raise HTTPException(status_code=409, detail="Email is already registered. Please sign in.")

    existing_username = db.scalar(select(User).where(func.lower(User.username) == username.lower()))
    if existing_username is not None:
        raise HTTPException(status_code=409, detail="Username already exists. Please choose another one.")

    user = User(
        username=username,
        email=email,
        password_hash=hash_password(payload.password),
    )
    db.add(user)
    db.commit()
    db.refresh(user)

    # Require explicit sign-in after registration (no auto-login cookie)
    return JSONResponse(
        status_code=201,
        content={"registered": True, "authenticated": False, "user": serialize_user(user)},
    )


@app.post("/api/v1/auth/login")
async def api_login(payload: LoginRequest, db: Session = Depends(get_db)):
    email = _normalize_email(payload.email)
    user = db.scalar(select(User).where(func.lower(User.email) == email))
    if user is None or not verify_password(payload.password, user.password_hash):
        raise HTTPException(status_code=401, detail="Invalid email or password.")

    user.last_login_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(user)

    token, max_age = create_session(db, user, remember_me=payload.remember_me)
    response = JSONResponse(
        status_code=200,
        content={"authenticated": True, "user": serialize_user(user)},
    )
    set_session_cookie(response, settings, token, max_age)
    return response


@app.post("/api/v1/auth/logout")
async def api_logout(request: Request, db: Session = Depends(get_db)):
    token = request.cookies.get(settings.session_cookie_name)
    revoke_session(db, token)
    response = JSONResponse(status_code=200, content={"logged_out": True})
    clear_session_cookie(response, settings)
    return response


@app.get("/api/v1/auth/me")
async def api_me(user: User | None = Depends(_get_optional_user)):
    if user is None:
        return {"authenticated": False, "user": None}
    return {"authenticated": True, "user": serialize_user(user)}


@app.put("/api/v1/auth/profile")
async def api_update_profile(
    payload: ProfileUpdateRequest,
    user: User = Depends(_require_user),
    db: Session = Depends(get_db),
):
    username = payload.username.strip()
    if len(username) < 3:
        raise HTTPException(status_code=422, detail="Username must be at least 3 characters long.")
    email = _normalize_email(payload.email)

    other_email = db.scalar(select(User).where(func.lower(User.email) == email, User.id != user.id))
    if other_email is not None:
        raise HTTPException(status_code=409, detail="Email address is already in use.")

    other_username = db.scalar(
        select(User).where(func.lower(User.username) == username.lower(), User.id != user.id)
    )
    if other_username is not None:
        raise HTTPException(status_code=409, detail="Username already exists. Please choose another one.")

    user.username = username
    user.email = email
    db.commit()
    db.refresh(user)
    return {"updated": True, "user": serialize_user(user)}


@app.put("/api/v1/auth/preferences")
async def api_update_preferences(
    payload: PreferencesUpdateRequest,
    user: User = Depends(_require_user),
    db: Session = Depends(get_db),
):
    user.email_notifications = payload.emailNotifications
    user.research_updates = payload.researchUpdates
    user.security_alerts = payload.securityAlerts
    db.commit()
    db.refresh(user)
    return {"updated": True, "user": serialize_user(user)}


@app.put("/api/v1/auth/password")
async def api_change_password(
    payload: PasswordChangeRequest,
    request: Request,
    user: User = Depends(_require_user),
    db: Session = Depends(get_db),
):
    if not verify_password(payload.current_password, user.password_hash):
        raise HTTPException(status_code=401, detail="Current password is incorrect.")

    user.password_hash = hash_password(payload.new_password)
    db.commit()
    current_token = request.cookies.get(settings.session_cookie_name)
    revoke_other_sessions(db, user.id, current_token)
    return {"updated": True}


@app.delete("/api/v1/auth/account")
async def api_delete_account(
    payload: DeleteAccountRequest,
    user: User = Depends(_require_user),
    db: Session = Depends(get_db),
):
    if not verify_password(payload.password, user.password_hash):
        raise HTTPException(status_code=401, detail="Password is incorrect.")

    user_ref = str(user.id)
    db.execute(delete(PredictionRecord).where(PredictionRecord.user_ref == user_ref))
    db.execute(delete(UploadedReport).where(UploadedReport.user_ref == user_ref))
    db.execute(delete(ChatMessageRecord).where(ChatMessageRecord.user_ref == user_ref))
    db.execute(delete(ChatSession).where(ChatSession.user_ref == user_ref))
    db.execute(delete(AuthSession).where(AuthSession.user_id == user.id))
    db.delete(user)
    db.commit()

    response = JSONResponse(status_code=200, content={"deleted": True})
    clear_session_cookie(response, settings)
    return response


# ---------------------------------------------------------------------------
# Model Metrics & Prediction JSON APIs (v1)
# ---------------------------------------------------------------------------


@app.get("/api/v1/models/metrics")
async def api_models_metrics():
    try:
        return ml_service.get_metrics()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/v1/predict/alzheimers", response_model=PredictionResponse)
async def api_predict_alzheimers(
    payload: AlzheimersRequest,
    user: User | None = Depends(_get_optional_user),
    db: Session = Depends(get_db),
):
    try:
        return _build_and_store_prediction(
            ml_service.predict_alzheimers(payload),
            "alzheimers",
            payload.model_dump(exclude_none=True),
            db,
            _active_user_ref(user),
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Alzheimer's prediction API error")
        raise HTTPException(status_code=500, detail="Prediction failed.") from exc


@app.post("/api/v1/predict/diabetes", response_model=PredictionResponse)
async def api_predict_diabetes(
    payload: DiabetesRequest,
    user: User | None = Depends(_get_optional_user),
    db: Session = Depends(get_db),
):
    try:
        return _build_and_store_prediction(
            ml_service.predict_diabetes(payload),
            "diabetes",
            payload.model_dump(exclude_none=True),
            db,
            _active_user_ref(user),
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Diabetes prediction API error")
        raise HTTPException(status_code=500, detail="Prediction failed.") from exc


@app.post("/api/v1/predict/cancer", response_model=PredictionResponse)
async def api_predict_cancer(
    payload: CancerRequest,
    user: User | None = Depends(_get_optional_user),
    db: Session = Depends(get_db),
):
    try:
        return _build_and_store_prediction(
            ml_service.predict_cancer(payload),
            "cancer",
            payload.model_dump(exclude_none=True),
            db,
            _active_user_ref(user),
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Cancer prediction API error")
        raise HTTPException(status_code=500, detail="Prediction failed.") from exc


# ---------------------------------------------------------------------------
# History, Analytics, Compare, Reports & Export APIs (User-Scoped)
# ---------------------------------------------------------------------------


@app.get("/api/v1/history")
async def api_list_history(
    disease: Optional[str] = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    user: User | None = Depends(_get_optional_user),
    db: Session = Depends(get_db),
):
    user_ref = _active_user_ref(user)
    stmt = select(PredictionRecord).where(PredictionRecord.user_ref == user_ref)
    if disease and disease in ("alzheimers", "diabetes", "cancer"):
        stmt = stmt.where(PredictionRecord.disease == disease)
    stmt = stmt.order_by(desc(PredictionRecord.created_at), desc(PredictionRecord.id)).limit(limit)
    rows = db.scalars(stmt).all()
    return {"items": [_serialize_prediction_record(r) for r in rows], "count": len(rows)}


@app.get("/api/v1/history/{prediction_id}")
async def api_get_history_item(
    prediction_id: int,
    user: User | None = Depends(_get_optional_user),
    db: Session = Depends(get_db),
):
    row = db.get(PredictionRecord, prediction_id)
    if row is None or row.user_ref != _active_user_ref(user):
        raise HTTPException(status_code=404, detail="Prediction record not found.")
    return _serialize_prediction_record(row)


@app.delete("/api/v1/history/{prediction_id}")
async def api_delete_history_item(
    prediction_id: int,
    user: User | None = Depends(_get_optional_user),
    db: Session = Depends(get_db),
):
    row = db.get(PredictionRecord, prediction_id)
    if row is None or row.user_ref != _active_user_ref(user):
        raise HTTPException(status_code=404, detail="Prediction record not found.")
    db.delete(row)
    db.commit()
    return {"deleted": True, "id": prediction_id}


@app.get("/api/v1/analytics")
async def api_analytics(
    user: User | None = Depends(_get_optional_user),
    db: Session = Depends(get_db),
):
    user_ref = _active_user_ref(user)
    rows = db.scalars(
        select(PredictionRecord)
        .where(PredictionRecord.user_ref == user_ref)
        .order_by(PredictionRecord.created_at, PredictionRecord.id)
    ).all()
    reports = db.scalars(select(UploadedReport).where(UploadedReport.user_ref == user_ref)).all()

    by_disease: dict[str, list[float]] = {"alzheimers": [], "diabetes": [], "cancer": []}
    high_risk_count = 0
    for rec in rows:
        if rec.is_positive:
            high_risk_count += 1
        by_disease.setdefault(rec.disease, []).append(float(rec.probability))

    avg_prob = round(sum(r.probability for r in rows) / len(rows), 2) if rows else 0.0
    disease_summary = {}
    for key, probs in by_disease.items():
        disease_summary[key] = {
            "count": len(probs),
            "avg_probability": round(sum(probs) / len(probs), 2) if probs else 0.0,
            "max_probability": round(max(probs), 2) if probs else 0.0,
        }

    trend = [
        {
            "id": r.id,
            "disease": r.disease,
            "disease_display": r.disease_display,
            "probability": round(float(r.probability), 2),
            "label": r.created_at.strftime("%b %d %H:%M") if r.created_at else f"#{r.id}",
        }
        for r in rows[-20:]
    ]

    return {
        "total_predictions": len(rows),
        "high_risk_count": high_risk_count,
        "avg_probability": avg_prob,
        "uploaded_reports_count": len(reports),
        "database_backend": settings.database_backend,
        "by_disease": disease_summary,
        "trend": trend,
    }


@app.get("/api/v1/compare")
async def api_compare_predictions(
    id1: int = Query(..., ge=1),
    id2: int = Query(..., ge=1),
    user: User | None = Depends(_get_optional_user),
    db: Session = Depends(get_db),
):
    user_ref = _active_user_ref(user)
    first = db.get(PredictionRecord, id1)
    second = db.get(PredictionRecord, id2)
    if (
        first is None
        or second is None
        or first.user_ref != user_ref
        or second.user_ref != user_ref
    ):
        raise HTTPException(status_code=404, detail="One or both prediction records were not found.")
    return {
        "first": _serialize_prediction_record(first),
        "second": _serialize_prediction_record(second),
        "probability_delta": round(float(second.probability - first.probability), 2),
    }


@app.post("/api/v1/reports/upload")
async def api_upload_report(
    file: UploadFile = File(...),
    user: User | None = Depends(_get_optional_user),
    db: Session = Depends(get_db),
):
    data = await file.read()
    max_bytes = settings.max_upload_mb * 1024 * 1024
    try:
        parsed = parse_report_file(file.filename, data, max_bytes)
    except ReportTooLargeError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except UnsupportedReportError as exc:
        raise HTTPException(status_code=415, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Failed to parse uploaded report")
        raise HTTPException(status_code=400, detail=f"Could not parse file: {exc}") from exc

    record = UploadedReport(
        filename=parsed["filename"],
        file_type=parsed["file_type"],
        extracted_text_preview=parsed["extracted_text_preview"],
        extracted_metrics_json=parsed["extracted_metrics"],
        suggested_disease=parsed["suggested_disease"],
        user_ref=_active_user_ref(user),
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return _serialize_report_record(record)


@app.get("/api/v1/reports")
async def api_list_reports(
    user: User | None = Depends(_get_optional_user),
    db: Session = Depends(get_db),
):
    user_ref = _active_user_ref(user)
    rows = db.scalars(
        select(UploadedReport)
        .where(UploadedReport.user_ref == user_ref)
        .order_by(desc(UploadedReport.created_at), desc(UploadedReport.id))
    ).all()
    return {"items": [_serialize_report_record(r) for r in rows], "count": len(rows)}


@app.delete("/api/v1/reports/{report_id}")
async def api_delete_report(
    report_id: int,
    user: User | None = Depends(_get_optional_user),
    db: Session = Depends(get_db),
):
    row = db.get(UploadedReport, report_id)
    if row is None or row.user_ref != _active_user_ref(user):
        raise HTTPException(status_code=404, detail="Report not found.")
    db.delete(row)
    db.commit()
    return {"deleted": True, "id": report_id}


@app.get("/api/v1/export/csv")
async def api_export_csv(
    user: User | None = Depends(_get_optional_user),
    db: Session = Depends(get_db),
):
    user_ref = _active_user_ref(user)
    rows = db.scalars(
        select(PredictionRecord)
        .where(PredictionRecord.user_ref == user_ref)
        .order_by(desc(PredictionRecord.created_at), desc(PredictionRecord.id))
    ).all()
    csv_text = build_predictions_csv(rows)
    return Response(
        content=csv_text,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="lifeline_ai_predictions.csv"'},
    )


@app.get("/api/v1/export/pdf")
async def api_export_pdf(
    user: User | None = Depends(_get_optional_user),
    db: Session = Depends(get_db),
):
    user_ref = _active_user_ref(user)
    rows = db.scalars(
        select(PredictionRecord)
        .where(PredictionRecord.user_ref == user_ref)
        .order_by(desc(PredictionRecord.created_at), desc(PredictionRecord.id))
    ).all()
    pdf_bytes = build_predictions_pdf(rows)
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="lifeline_ai_report.pdf"'},
    )


@app.get("/api/v1/export/pdf/{prediction_id}")
async def api_export_single_pdf(
    prediction_id: int,
    user: User | None = Depends(_get_optional_user),
    db: Session = Depends(get_db),
):
    row = db.get(PredictionRecord, prediction_id)
    if row is None or row.user_ref != _active_user_ref(user):
        raise HTTPException(status_code=404, detail="Prediction record not found.")
    pdf_bytes = build_predictions_pdf([row], title=f"LifeLine AI — {row.disease_display} Result (#{row.id})")
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="lifeline_ai_prediction_{prediction_id}.pdf"'},
    )


# ---------------------------------------------------------------------------
# AI Chat Proxy + User-Scoped Persistence
# ---------------------------------------------------------------------------


def _auto_title(message: str) -> str:
    cleaned = " ".join(message.strip().split())
    if not cleaned:
        return "New Chat"
    return cleaned[:48] + ("…" if len(cleaned) > 48 else "")


@app.post("/api/chat", response_model=ChatResponse)
async def api_chat(
    payload: ChatRequest,
    user: User | None = Depends(_get_optional_user),
    db: Session = Depends(get_db),
):
    user_message = payload.message.strip()
    user_ref = _active_user_ref(user)
    try:
        result = llm_service.chat(user_message)
        try:
            now = datetime.now(timezone.utc)
            chat_session = db.scalar(
                select(ChatSession).where(ChatSession.session_id == payload.session_id)
            )
            if chat_session is None:
                chat_session = ChatSession(
                    session_id=payload.session_id,
                    title=_auto_title(user_message),
                    user_ref=user_ref,
                    created_at=now,
                    updated_at=now,
                )
                db.add(chat_session)
            elif chat_session.user_ref == user_ref:
                chat_session.updated_at = now

            db.add(
                ChatMessageRecord(
                    session_id=payload.session_id, role="user", content=user_message, user_ref=user_ref
                )
            )
            db.add(
                ChatMessageRecord(
                    session_id=payload.session_id, role="assistant", content=result["text"], user_ref=user_ref
                )
            )
            db.commit()
        except Exception:
            db.rollback()
            logger.exception("Failed to persist chat messages")
        return ChatResponse(text=result["text"], sources=result["sources"])
    except LLMNotConfiguredError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except LLMRateLimitError as exc:
        logger.warning("OpenRouter rate/quota limit exceeded: %s", exc)
        raise HTTPException(status_code=429, detail=f"OpenRouter rate or quota limit exceeded: {exc}") from exc
    except LLMAuthError as exc:
        logger.warning("OpenRouter authentication error: %s", exc)
        raise HTTPException(status_code=401, detail=f"OpenRouter API key rejected: {exc}") from exc
    except LLMModelNotFoundError as exc:
        logger.warning("OpenRouter model not found: %s", exc)
        raise HTTPException(
            status_code=502,
            detail=f"OpenRouter model '{settings.openrouter_model}' not found: {exc}",
        ) from exc
    except LLMProviderError as exc:
        logger.warning("OpenRouter provider error: %s", exc)
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("AI chat proxy failed")
        raise HTTPException(status_code=502, detail="AI chat provider request failed.") from exc


@app.get("/api/v1/chat/sessions")
async def api_list_chat_sessions(
    user: User | None = Depends(_get_optional_user),
    db: Session = Depends(get_db),
):
    user_ref = _active_user_ref(user)

    # Backfill session metadata rows for any earlier messages without one
    existing_sessions = db.scalars(
        select(ChatSession).where(ChatSession.user_ref == user_ref)
    ).all()
    known_ids = {s.session_id for s in existing_sessions}

    msgs = db.scalars(
        select(ChatMessageRecord)
        .where(ChatMessageRecord.user_ref == user_ref)
        .order_by(ChatMessageRecord.created_at, ChatMessageRecord.id)
    ).all()

    counts: dict[str, int] = {}
    first_user_msg: dict[str, str] = {}
    last_ts: dict[str, datetime] = {}
    first_ts: dict[str, datetime] = {}
    for m in msgs:
        sid = m.session_id
        counts[sid] = counts.get(sid, 0) + 1
        if sid not in first_ts and m.created_at:
            first_ts[sid] = m.created_at
        if m.created_at:
            last_ts[sid] = m.created_at
        if sid not in first_user_msg and m.role == "user":
            first_user_msg[sid] = m.content

    created_any = False
    for sid in counts:
        if sid not in known_ids:
            now = datetime.now(timezone.utc)
            new_s = ChatSession(
                session_id=sid,
                title=_auto_title(first_user_msg.get(sid, "Saved Chat")),
                user_ref=user_ref,
                created_at=first_ts.get(sid, now),
                updated_at=last_ts.get(sid, now),
            )
            db.add(new_s)
            existing_sessions.append(new_s)
            created_any = True
    if created_any:
        db.commit()

    existing_sessions.sort(
        key=lambda s: (s.updated_at or s.created_at or datetime.min.replace(tzinfo=timezone.utc)).replace(tzinfo=None),
        reverse=True,
    )
    return {
        "items": [
            {
                "session_id": s.session_id,
                "title": s.title,
                "message_count": counts.get(s.session_id, 0),
                "updated_at": s.updated_at.isoformat() if s.updated_at else None,
            }
            for s in existing_sessions
        ],
        "count": len(existing_sessions),
    }


@app.put("/api/v1/chat/sessions/{session_id}")
async def api_rename_chat_session(
    session_id: str,
    payload: ChatSessionRenameRequest,
    user: User | None = Depends(_get_optional_user),
    db: Session = Depends(get_db),
):
    user_ref = _active_user_ref(user)
    title = " ".join(payload.title.strip().split())
    if not title:
        raise HTTPException(status_code=422, detail="Title cannot be empty.")

    chat_session = db.scalar(
        select(ChatSession).where(ChatSession.session_id == session_id, ChatSession.user_ref == user_ref)
    )
    if chat_session is None:
        raise HTTPException(status_code=404, detail="Chat session not found.")

    chat_session.title = title[:120]
    chat_session.updated_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(chat_session)
    return {
        "updated": True,
        "session_id": chat_session.session_id,
        "title": chat_session.title,
        "updated_at": chat_session.updated_at.isoformat() if chat_session.updated_at else None,
    }


@app.delete("/api/v1/chat/sessions/{session_id}")
async def api_delete_chat_session(
    session_id: str,
    user: User | None = Depends(_get_optional_user),
    db: Session = Depends(get_db),
):
    user_ref = _active_user_ref(user)
    chat_session = db.scalar(
        select(ChatSession).where(ChatSession.session_id == session_id, ChatSession.user_ref == user_ref)
    )
    if chat_session is None:
        raise HTTPException(status_code=404, detail="Chat session not found.")

    db.execute(
        delete(ChatMessageRecord).where(
            ChatMessageRecord.session_id == session_id,
            ChatMessageRecord.user_ref == user_ref,
        )
    )
    db.delete(chat_session)
    db.commit()
    return {"deleted": True, "session_id": session_id}


@app.get("/api/v1/chat/history")
async def api_chat_history(
    session_id: Optional[str] = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    user: User | None = Depends(_get_optional_user),
    db: Session = Depends(get_db),
):
    user_ref = _active_user_ref(user)
    stmt = select(ChatMessageRecord).where(ChatMessageRecord.user_ref == user_ref)
    if session_id:
        stmt = stmt.where(ChatMessageRecord.session_id == session_id)
    stmt = stmt.order_by(ChatMessageRecord.created_at, ChatMessageRecord.id).limit(limit)
    rows = db.scalars(stmt).all()
    return {
        "items": [
            {
                "id": r.id,
                "session_id": r.session_id,
                "role": r.role,
                "content": r.content,
                "created_at": r.created_at.isoformat() if r.created_at else None,
            }
            for r in rows
        ],
        "count": len(rows),
    }


# ---------------------------------------------------------------------------
# HTML Form Prediction Routes (used by dashboard templates)
# ---------------------------------------------------------------------------


@app.post("/predict-alzheimers", response_class=HTMLResponse)
async def predict_alzheimers(
    request: Request,
    Age: int = Form(...),
    Cognitive_Test_Score: int = Form(...),
    Family_History_of_Alzheimer_s: str = Form(...),
    Genetic_Risk_Factor_APOE_ε4_allele: str = Form(...),
    user: User | None = Depends(_get_optional_user),
    db: Session = Depends(get_db),
):
    try:
        payload = AlzheimersRequest(
            age=Age,
            cognitive_test_score=Cognitive_Test_Score,
            family_history=Family_History_of_Alzheimer_s,
            genetic_risk_apoe4=Genetic_Risk_Factor_APOE_ε4_allele,
        )
        response = _build_and_store_prediction(
            ml_service.predict_alzheimers(payload),
            "alzheimers",
            payload.model_dump(exclude_none=True),
            db,
            _active_user_ref(user),
        )
        return _render_result(request, response)
    except ValidationError as exc:
        return _render_error(request, "Alzheimer's", _format_validation_error(exc), status_code=422)
    except Exception as exc:
        logger.exception("Alzheimer's form prediction error")
        return _render_error(request, "Alzheimer's", str(exc), status_code=500)


@app.post("/predict-diabetes", response_class=HTMLResponse)
async def predict_diabetes(
    request: Request,
    Age: int = Form(...),
    Glucose: float = Form(...),
    DiabetesPedigreeFunction: float = Form(...),
    BMI: Optional[str] = Form(None),
    bmi: Optional[str] = Form(None),
    height: Optional[str] = Form(None),
    weight: Optional[str] = Form(None),
    user: User | None = Depends(_get_optional_user),
    db: Session = Depends(get_db),
):
    try:
        raw_bmi = BMI if BMI not in (None, "") else bmi
        payload = DiabetesRequest(
            age=Age,
            glucose=Glucose,
            diabetes_pedigree_function=DiabetesPedigreeFunction,
            bmi=float(raw_bmi) if raw_bmi not in (None, "") else None,
            height=float(height) if height not in (None, "") else None,
            weight=float(weight) if weight not in (None, "") else None,
        )
        response = _build_and_store_prediction(
            ml_service.predict_diabetes(payload),
            "diabetes",
            payload.model_dump(exclude_none=True),
            db,
            _active_user_ref(user),
        )
        return _render_result(request, response)
    except ValidationError as exc:
        return _render_error(request, "Diabetes", _format_validation_error(exc), status_code=422)
    except ValueError as exc:
        return _render_error(request, "Diabetes", str(exc), status_code=422)
    except Exception as exc:
        logger.exception("Diabetes form prediction error")
        return _render_error(request, "Diabetes", str(exc), status_code=500)


@app.post("/predict-cancer", response_class=HTMLResponse)
async def predict_cancer(
    request: Request,
    Age: float = Form(...),
    Gender: str = Form(...),
    Smoking: str = Form(...),
    GeneticRisk: str = Form(...),
    PhysicalActivity: float = Form(...),
    AlcoholIntake: float = Form(...),
    CancerHistory: str = Form(...),
    BMI: Optional[str] = Form(None),
    Height: Optional[str] = Form(None),
    Weight: Optional[str] = Form(None),
    user: User | None = Depends(_get_optional_user),
    db: Session = Depends(get_db),
):
    try:
        payload = CancerRequest(
            age=Age,
            gender=Gender,
            smoking=Smoking,
            genetic_risk=GeneticRisk,
            physical_activity=PhysicalActivity,
            alcohol_intake=AlcoholIntake,
            cancer_history=CancerHistory,
            bmi=float(BMI) if BMI not in (None, "") else None,
            height=float(Height) if Height not in (None, "") else None,
            weight=float(Weight) if Weight not in (None, "") else None,
        )
        response = _build_and_store_prediction(
            ml_service.predict_cancer(payload),
            "cancer",
            payload.model_dump(exclude_none=True),
            db,
            _active_user_ref(user),
        )
        return _render_result(request, response)
    except ValidationError as exc:
        return _render_error(request, "Cancer", _format_validation_error(exc), status_code=422)
    except ValueError as exc:
        return _render_error(request, "Cancer", str(exc), status_code=422)
    except Exception as exc:
        logger.exception("Cancer form prediction error")
        return _render_error(request, "Cancer", str(exc), status_code=500)
