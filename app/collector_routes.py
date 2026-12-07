"""换采集器工作台的 HTTP 路由（/api/collector/*）。

端点概览：

* ``GET  /api/collector/state``           模型/配方/批次总览（网页首屏）
* ``GET  /api/collector/demo``           按当前模型权重标定的示例配方 + 两批样例
* ``GET  /api/collector/models``         全部模型版本
* ``GET  /api/collector/recipes``        全部配方版本
* ``POST /api/collector/recipes``        校验并生效新配方（失败则原配方保留）
* ``POST /api/collector/recipes/validate`` 仅校验/分析，不改变生效配方
* ``POST /api/collector/evaluate``       单行即时判定（可指定 model/recipe 版本）
* ``POST /api/collector/batches``        受理读数批次（202，后台处理，快照锁定）
* ``GET  /api/collector/batches``        最近批次列表
* ``GET  /api/collector/batches/{id}``   批次状态与接单时锁定的 M#/R#
* ``GET  /api/collector/batches/{id}/rows``  分页/按状态筛选行结果
* ``GET  /api/collector/batches/{id}/export``  CSV / JSON 导出
"""

from __future__ import annotations

import json
import math
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from .collector import (
    MAX_CHANNELS,
    MAX_ROWS_PER_BATCH,
    BatchNotFound,
    BatchValidationError,
    CollectorValidationError,
    build_demo_payloads,
    collector_service,
    recipe_analysis,
    validate_channel_specs,
)

router = APIRouter(prefix="/api/collector", tags=["collector"])


# --------------------------------------------------------------------------- #
# 请求模型
# --------------------------------------------------------------------------- #

class ChannelSpecIn(BaseModel):
    name: str = Field(..., min_length=1, max_length=64, description="新采集器通道名（读数按此键提交）")
    coefficients: list[float] = Field(..., description="对原传感器特征的线性系数 A_i")
    offset: float = Field(0.0, description="通道零偏 d_i（线性组合之外的常数项）")

    @field_validator("coefficients")
    @classmethod
    def _coeffs_finite(cls, v: list[float]) -> list[float]:
        if not v:
            raise ValueError("coefficients 不能为空列表（长度须等于原特征数）")
        for x in v:
            if not isinstance(x, (int, float)) or isinstance(x, bool) or not math.isfinite(float(x)):
                raise ValueError("coefficients 必须全部为有限数值")
        return [float(x) for x in v]

    @field_validator("offset")
    @classmethod
    def _offset_finite(cls, v: float) -> float:
        if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(float(v)):
            raise ValueError("offset 必须是有限数值")
        return float(v)

    @field_validator("name")
    @classmethod
    def _name_strip(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("通道名不能为空")
        return v


class RecipeSubmitIn(BaseModel):
    name: str | None = Field(None, max_length=120, description="配方备注名（可选）")
    channels: list[ChannelSpecIn] = Field(
        ..., min_length=1, max_length=MAX_CHANNELS, description=f"通道配方，最多 {MAX_CHANNELS} 路"
    )


class ReadingRowIn(BaseModel):
    row_id: str | None = Field(None, max_length=128, description="调用方行标识（可选，原样回显）")
    readings: dict[str, float | None] = Field(
        default_factory=dict,
        description="通道名 -> 读数；缺测通道直接缺键，或显式给 null",
    )

    @field_validator("readings")
    @classmethod
    def _readings_finite(cls, v: dict[str, float | None]) -> dict[str, float | None]:
        for key, val in v.items():
            if not isinstance(key, str) or not key:
                raise ValueError("读数通道名必须是非空字符串")
            if val is not None and (
                isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val))
            ):
                raise ValueError(f"通道 {key!r} 的读数必须是有限数值或 null")
        return v


class BatchSubmitIn(BaseModel):
    batch_name: str | None = Field(None, max_length=120)
    rows: list[ReadingRowIn] = Field(
        ..., min_length=1, max_length=MAX_ROWS_PER_BATCH,
        description=f"读数行；单批最多 {MAX_ROWS_PER_BATCH} 行（数千行没问题）",
    )


class EvaluateIn(BaseModel):
    readings: dict[str, float | None] = Field(default_factory=dict)
    model_id: str | None = Field(None, description="指定模型版本；缺省用当前生效模型")
    recipe_id: str | None = Field(None, description="指定配方版本；缺省用当前生效配方")


# --------------------------------------------------------------------------- #
# 总览 / 样例 / 版本列表
# --------------------------------------------------------------------------- #

@router.get("/state")
def get_state() -> dict[str, Any]:
    return collector_service.state()


@router.get("/demo")
def get_demo() -> dict[str, Any]:
    """返回按**当前生效模型**真实权重标定的示例配方与两批内置样例。"""
    try:
        return build_demo_payloads(collector_service.active_model)
    except BatchNotFound as exc:  # pragma: no cover - 启动即有 M1
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.get("/models")
def list_models() -> dict[str, Any]:
    return {
        "active_model_id": collector_service.active_model_id,
        "models": [collector_service.model_summary(m) for m in collector_service.models.values()],
    }


@router.get("/recipes")
def list_recipes() -> dict[str, Any]:
    return {
        "active_recipe_id": collector_service.active_recipe_id,
        "recipes": [collector_service.recipe_summary(r) for r in collector_service.recipes.values()],
        "failed_attempts": list(reversed(collector_service.failed_attempts[-10:])),
    }


# --------------------------------------------------------------------------- #
# 配方：校验 / 生效
# --------------------------------------------------------------------------- #

def _recipe_payload(req: RecipeSubmitIn) -> dict[str, Any]:
    return req.model_dump()


@router.post("/recipes", status_code=201)
def submit_recipe(req: RecipeSubmitIn) -> dict[str, Any]:
    payload = _recipe_payload(req)
    try:
        recipe, created = collector_service.submit_recipe(payload)
    except CollectorValidationError as exc:
        # submit_recipe 已记录失败尝试；active_recipe_id 不变（原配方继续生效）。
        raise HTTPException(status_code=422, detail=exc.issues) from exc
    specs = [c.model_dump() for c in req.channels]
    return {
        "ok": True,
        "created": created,
        "recipe": collector_service.recipe_summary(recipe),
        "active_recipe_id": collector_service.active_recipe_id,
        "analysis": recipe_analysis(specs, recipe.feature_names),
        "message": (
            f"配方 {recipe.id} 校验通过并已生效（{len(recipe.channels)} 路）；"
            "此后受理的批次锁定该配方，历史批次仍用各自接单时的配方。"
            if created
            else f"提交内容与既有配方 {recipe.id} 完全一致，已直接复用并保持其为生效配方。"
        ),
    }


@router.post("/recipes/validate")
def validate_recipe(req: RecipeSubmitIn) -> dict[str, Any]:
    payload = _recipe_payload(req)
    try:
        # 先走与提交完全相同的清洗校验，再给秩/冗余分析；不写注册表。
        specs, model = collector_service.validate_payload(payload)
        return {
            "valid": True,
            "active_model_id": model.id,
            "analysis": recipe_analysis(specs, model.feature_names),
            "recipe_preview": {"name": payload.get("name"), "channels": specs},
        }
    except CollectorValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.issues) from exc


# --------------------------------------------------------------------------- #
# 单行即时判定
# --------------------------------------------------------------------------- #

@router.post("/evaluate")
def evaluate_one(req: EvaluateIn) -> dict[str, Any]:
    try:
        return collector_service.evaluate_single(
            req.readings, model_id=req.model_id, recipe_id=req.recipe_id
        )
    except BatchNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except CollectorValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.issues) from exc
    except BatchValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# --------------------------------------------------------------------------- #
# 批次：受理 / 查询 / 行结果 / 导出
# --------------------------------------------------------------------------- #

@router.post("/batches", status_code=202)
def submit_batch(req: BatchSubmitIn) -> dict[str, Any]:
    payload = req.model_dump()
    try:
        job = collector_service.submit_batch(payload)
    except BatchValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except BatchNotFound as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    # 接单响应必须明确带上接单时刻锁定的模型与配方编号。
    return collector_service.job_summary(job)


@router.get("/batches")
def list_batches(limit: int = Query(50, ge=1, le=200)) -> dict[str, Any]:
    jobs = list(reversed(list(collector_service.jobs.values())))[:limit]
    return {"batches": [collector_service.job_summary(j) for j in jobs]}


@router.get("/batches/{batch_id}")
def get_batch(batch_id: str) -> dict[str, Any]:
    try:
        job = collector_service.get_job(batch_id)
    except BatchNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return collector_service.job_detail(job, include_rows=False)


@router.get("/batches/{batch_id}/rows")
def get_batch_rows(
    batch_id: str,
    status: str = Query("all", pattern="^(all|scored|conflict|insufficient|error)$"),
    limit: int = Query(100, ge=1, le=5000),
    offset: int = Query(0, ge=0),
) -> dict[str, Any]:
    try:
        job = collector_service.get_job(batch_id)
        rows, filtered_total = collector_service.query_rows(batch_id, status=status, limit=limit, offset=offset)
    except BatchNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {
        "batch_id": batch_id,
        "status": job.status,
        "counts": dict(job.counts),
        "status_filter": status,
        "limit": limit,
        "offset": offset,
        "total_rows": len(job.results),
        "filtered_total": filtered_total,
        "rows": rows,
    }


@router.get("/batches/{batch_id}/export")
def export_batch(
    batch_id: str,
    format: str = Query("csv", pattern="^(csv|json)$"),
) -> Response:
    try:
        job = collector_service.get_job(batch_id)
    except BatchNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    stem = f"{batch_id}-model{job.model.id}-recipe{job.recipe.id}"
    if format == "csv":
        csv_text = collector_service.export_csv(job)
        return Response(
            content=csv_text,
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{stem}.csv"'},
        )
    detail = collector_service.job_detail(job, include_rows=True)
    try:
        body = json.dumps(detail, ensure_ascii=False, allow_nan=False)
    except ValueError as exc:  # 理论上数值均已做有限性映射
        raise HTTPException(status_code=500, detail=f"结果含非有限数值，无法导出严格 JSON: {exc}") from exc
    return JSONResponse(
        content=json.loads(body),
        headers={"Content-Disposition": f'attachment; filename="{stem}.json"'},
    )
