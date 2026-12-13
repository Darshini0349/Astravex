from __future__ import annotations

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, status
from sqlalchemy.orm import Session

from backend.app.deps import check_api_key, get_cfg, get_db, get_model, get_settings
from backend.app.schemas import ExampleCDMs, PredictRequest, PredictResponse, PredictTemplate
from backend.app.services import esa
from backend.app.services.cdm_input import cdm_frame, column_catalogue, event_features
from backend.app.services.model_service import ModelService, json_safe
from backend.app.services.store import register_version, store_predictions, store_user_event
from backend.app.settings import Settings
from ml.config import DataConfig

router = APIRouter(tags=["predict"])


@router.get("/predict/template", response_model=PredictTemplate, summary="Accepted CDM fields with units")
def template(cfg: DataConfig = Depends(get_cfg)) -> PredictTemplate:
    return PredictTemplate(cutoff_days=cfg.problem.cutoff_days,
                           high_risk_threshold=cfg.problem.high_risk_log10_threshold, columns=column_catalogue())


@router.get("/predict/example", response_model=ExampleCDMs, summary="CDMs of one ESA event, ready to post")
def example(cfg: DataConfig = Depends(get_cfg), event_key: int | None = Query(None, ge=0)) -> ExampleCDMs:
    try:
        key, cdms, eligible = esa.example_cdms(cfg, event_key)
    except KeyError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"ESA event {event_key} not found") from None
    except esa.DataUnavailable as e:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(e)) from None
    note = ("Real ESA Kelvins CDMs (CC BY 4.0). " + (
        "This event is in the deployed model's training data, so the prediction is in-sample; the event's "
        "out-of-fold prediction is on its event page." if eligible else
        "This event was not used for training (no valid label), so the prediction is out-of-sample."))
    records = json_safe(cdms.drop(columns=["event_id", "mission_id"]).to_dict("records"))
    return ExampleCDMs(source="esa_kelvins", event_key=esa.esa_key(key), note=note, cdms=records)


@router.post("/predict", response_model=PredictResponse, summary="Score the CDM history of one event")
def predict(body: PredictRequest, request: Request, db: Session = Depends(get_db),
            model: ModelService = Depends(get_model), cfg: DataConfig = Depends(get_cfg),
            settings: Settings = Depends(get_settings),
            x_api_key: str | None = Header(None)) -> PredictResponse:
    if len(body.cdms) > settings.max_cdms_per_request:
        raise HTTPException(422,
                            f"at most {settings.max_cdms_per_request} CDMs per request")
    if body.save:
        check_api_key(request, x_api_key)
    cdms, warnings = cdm_frame(body.cdms)
    X, n_inputs, more = event_features(cdms, cfg.problem, cfg.features)
    pkg = model.package
    records, explanations = model.score(X, pkg)
    rec, expl = records[0], explanations[0]
    event_id = None
    if body.save:
        latest = cdms[cdms["time_to_tca"] >= cfg.problem.cutoff_days].iloc[-1]
        ev = store_user_event(db, cdms, body.label, cfg.problem.cutoff_days, latest)
        mv = register_version(db, pkg.version, "deployed", pkg.describe(), activate=True)
        store_predictions(db, [ev.id], [rec], [expl], mv, ["live"])
        db.commit()
        event_id = ev.id
    return PredictResponse(model_version=pkg.version, n_cdms=len(cdms), n_input_cdms=n_inputs,
                           cutoff_days=cfg.problem.cutoff_days,
                           prediction={**rec, "model_version": pkg.version, "scoring_mode": "live"},
                           explanation=expl, warnings=warnings + more, event_id=event_id)
