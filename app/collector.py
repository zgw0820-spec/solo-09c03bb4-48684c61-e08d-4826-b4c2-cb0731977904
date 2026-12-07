"""换采集器：通道配方、读数相容判定与沿用训练模型出分（纯逻辑 + 内存服务）。

业务语义（与网页 / API 文档一致）：

* 已训练振动模型为线性模型 ``score = w·x + b0``，其中 ``x`` 是训练样本里的
  **原传感器特征**（``vibration_normal`` 的 4 个物理特征；常数列 ``bias``
  对应的权重作为截距 ``b0``）。
* 新采集器的每一路通道定义为原特征的线性组合加零偏：
  ``c_i = A_i·x + d_i``，通道数上限 :data:`MAX_CHANNELS`（16）。
* 一批读数按通道名提交，每行只含实际报到的通道（缺测 = 键缺失或值为 null）。
  每行把已报通道转成关于未知原特征 ``x`` 的线性约束
  ``A_obs·x = c_obs − d_obs``：

  1. 约束方程组无解（含冗余通道互相矛盾）→ 该行 ``conflict``（冲突）；
  2. 方程组相容，且模型权重方向 ``w`` 落在已报约束的行空间内
     （等价于 ``w`` 与 ``A_obs`` 零空间正交）→ 可行原特征上预测值恒定，
     按训练权重 + 截距出分（``scored``）；
  3. 方程组相容但预测值在可行域上不唯一 → ``insufficient``（信息不足），
     不出分。

* 每个模型版本（每次常规工况训练成功注册一个不可变 ``M#``）与每个校验通过的
  配方（不可变 ``R#``）都被批次在**接单时刻**快照锁定；之后更换配方或重训，
  在途/已接批次仍用原 ``M# + R#`` 计算。新配方校验失败不会替换当前生效配方。

数值实现全部 float64（NumPy/SVD），容差按读数尺度缩放，以吸收浮点舍入、
同时保留对明显人工矛盾（样例中 0.5 / 1.25 量级）的检出。
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import Any

import numpy as np

from .engine import run_training
from .samples import SampleSet, get_dataset

MAX_CHANNELS = 16
MAX_ROWS_PER_BATCH = 20_000
MAX_JOB_HISTORY = 300

#: 一致性 / 不变性判定的相对容差（按方程尺度缩放）。
TOL_REL = 1e-7
#: 绝对地板（读数单位），避免近零尺度下容差消失。
TOL_ABS = 1e-9
#: SVD 秩判定阈值倍数（相对最大奇异值 × 维度 × eps）。
RANK_EPS_FACTOR = 16.0

DEMO_RECIPE_NAME = "内置示例配方 · 新采集器 B（7 通道，含冗余孪生通道）"


# --------------------------------------------------------------------------- #
# 异常
# --------------------------------------------------------------------------- #

class CollectorValidationError(ValueError):
    """配方 / 读数等输入语义校验失败（携带多条中文问题）。"""

    def __init__(self, issues: list[str] | str):
        self.issues = [issues] if isinstance(issues, str) else list(issues)
        super().__init__("；".join(self.issues))


class BatchValidationError(ValueError):
    """批次受理阶段的校验失败（如出现配方中不存在的通道名）。"""


class BatchNotFound(KeyError):
    """批次编号不存在。"""


# --------------------------------------------------------------------------- #
# 不可变产物：模型版本 / 配方 / 批次任务
# --------------------------------------------------------------------------- #

def now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


@dataclass(frozen=True)
class CollectorModel:
    """一次常规工况训练得到的、可被采集器配方引用的模型版本（不可变）。"""

    id: str
    name: str
    dataset_key: str
    dataset_name: str
    feature_names: list[str]          # 原传感器特征名（去掉 bias 常数列）
    sensor_indices: list[int]        # 这些特征在训练样本 X 列中的下标
    bias_feature_name: str | None     # 截距对应的常数列名（通常 "bias"）
    weights: list[float]              # 与 feature_names 对齐的训练权重 w
    intercept: float                  # 常数列权重 = 截距 b0
    created_at: str
    source: str                      # bootstrap-default | api-train
    training: dict[str, Any] = field(default_factory=dict)

    @property
    def dim(self) -> int:
        return len(self.feature_names)

    def weight_array(self) -> np.ndarray:
        return np.asarray(self.weights, dtype=np.float64)


@dataclass(frozen=True)
class RecipeChannel:
    name: str
    coefficients: list[float]        # 长度 = 模型原特征维数 k
    offset: float                    # 通道零偏 d


@dataclass(frozen=True)
class Recipe:
    """一个校验通过的通道配方版本（不可变）。"""

    id: str
    name: str
    model_id: str                    # 校验时所依据的模型版本（特征空间）
    feature_names: list[str]
    channels: list[RecipeChannel]
    created_at: str
    matrix_rank: int = 0
    redundant: list[bool] = field(default_factory=list)
    partners: list[list[int]] = field(default_factory=list, repr=False)

    def __post_init__(self) -> None:
        A = self.matrix()
        rank = _matrix_rank(A)
        partners = redundancy_partners(A)
        object.__setattr__(self, "matrix_rank", rank)
        object.__setattr__(self, "redundant", [bool(p) for p in partners])
        object.__setattr__(self, "partners", partners)

    def matrix(self) -> np.ndarray:
        return np.asarray([ch.coefficients for ch in self.channels], dtype=np.float64)

    def offsets(self) -> np.ndarray:
        return np.asarray([ch.offset for ch in self.channels], dtype=np.float64)

    def channel_names(self) -> list[str]:
        return [ch.name for ch in self.channels]

    def submit_payload(self) -> dict[str, Any]:
        """转回 POST /api/collector/recipes 可用的请求体。"""
        return {
            "name": self.name,
            "channels": [
                {"name": ch.name, "coefficients": list(ch.coefficients), "offset": ch.offset}
                for ch in self.channels
            ],
        }


@dataclass
class BatchJob:
    id: str
    batch_name: str | None
    status: str                       # accepted | processing | done | failed
    created_at: str
    model: CollectorModel
    recipe: Recipe
    input_rows: list[dict[str, Any]]
    accepted_at: str = ""
    finished_at: str | None = None
    results: list[dict[str, Any]] = field(default_factory=list)
    counts: dict[str, int] = field(default_factory=dict)
    error: str | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)


# --------------------------------------------------------------------------- #
# 数值工具
# --------------------------------------------------------------------------- #

def _finite_float(v: Any) -> float:
    f = float(v)
    if not np.isfinite(f):
        raise ValueError(f"数值必须有限，收到 {v!r}")
    return f


def _matrix_rank(A: np.ndarray) -> int:
    if A.size == 0:
        return 0
    s = np.linalg.svd(A, compute_uv=False)
    if s.size == 0 or float(s[0]) == 0.0:
        return 0
    tol = RANK_EPS_FACTOR * max(A.shape) * np.finfo(np.float64).eps * float(s[0])
    return int(np.sum(s > tol))


def _rows_proportional(a: np.ndarray, b: np.ndarray) -> bool:
    """两个系数行是否描述同一线性方向（成比例；含两个零行这种常量通道）。"""
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return na < 1e-12 and nb < 1e-12
    return _matrix_rank(np.stack([a, b])) == 1


def redundancy_partners(A: np.ndarray) -> list[list[int]]:
    """对每个通道行，返回与其系数成比例（冗余测量）的其他行下标。"""
    m = A.shape[0]
    partners: list[list[int]] = [[] for _ in range(m)]
    for i in range(m):
        for j in range(i + 1, m):
            if _rows_proportional(A[i], A[j]):
                partners[i].append(j)
                partners[j].append(i)
    return partners


def _left_null_inconsistency(A: np.ndarray, b: np.ndarray) -> float:
    """b 在 A 左零空间上的最大投影：相容方程组该值为 0（仅余舍入）。"""
    u, _s, _vt = np.linalg.svd(A, full_matrices=True)
    m = A.shape[0]
    rank = _matrix_rank(A)
    if rank >= m:
        return 0.0
    left_null = u[:, rank:]
    proj = left_null.T @ b
    return float(np.max(np.abs(proj))) if proj.size else 0.0


def _find_conflict_suspects(
    A: np.ndarray, b: np.ndarray, reported: list[str], tol: float
) -> tuple[list[str], str]:
    """定位矛盾最可能来自哪些通道。

    优先检查成比例的冗余通道对（同一约束方向，读数必须按比例一致）；
    若矛盾来自“多条不同方向约束的集体不一致”，再用留一法：删掉某通道后
    系统变相容，则该通道最可能是矛盾源。
    """
    m = A.shape[0]
    # 1) 冗余比例对之间的直接核对。
    pair_hits: set[str] = set()
    for i in range(m):
        for j in range(i + 1, m):
            if not _rows_proportional(A[i], A[j]):
                continue
            ai, aj = A[i], A[j]
            if float(np.linalg.norm(ai)) < 1e-12:
                agree = abs(float(b[i]) - float(b[j])) <= tol
                alpha = 1.0
            else:
                alpha = float(ai @ aj) / float(ai @ ai)  # ai = alpha * aj? 见下
                # 以 |a| 较大的行为基准求比例：A_i ≈ ratio * A_j
                ratio = float(np.dot(A[i], A[j]) / np.dot(A[j], A[j])) if np.dot(A[j], A[j]) > 0 else 0.0
                expected_bi = ratio * float(b[j])
                agree = abs(float(b[i]) - expected_bi) <= max(tol, TOL_ABS + TOL_REL * _scale(np.asarray([b[i], b[j], expected_bi])))
                alpha = ratio
            if not agree:
                pair_hits.add(reported[i])
                pair_hits.add(reported[j])
    if pair_hits:
        return sorted(pair_hits), "redundant_pair"

    # 2) 留一法定位集体矛盾中的异常通道。
    loo_hits: list[str] = []
    for i in range(m):
        mask = [p for p in range(m) if p != i]
        if not mask:
            continue
        incons = _left_null_inconsistency(A[mask], b[mask])
        sub_tol = TOL_ABS + TOL_REL * _scale(b[mask])
        if incons <= sub_tol:
            loo_hits.append(reported[i])
    if loo_hits:
        return loo_hits, "leave_one_out"
    return list(reported), "all"


def _safe_list(arr: np.ndarray) -> list[float | None]:
    return [float(v) if bool(np.isfinite(v)) else None for v in np.asarray(arr).ravel()]


def _scale(values: np.ndarray) -> float:
    if values.size == 0:
        return 1.0
    return max(1.0, float(np.max(np.abs(values))))


# --------------------------------------------------------------------------- #
# 单行判定：冲突 / 出分 / 信息不足
# --------------------------------------------------------------------------- #

def evaluate_row(
    readings: dict[str, Any],
    recipe: Recipe,
    model: CollectorModel,
) -> dict[str, Any]:
    """对一行（按通道名 -> 读数，缺测键缺失或 None）执行完整判定。

    返回可直接 JSON 序列化的结果字典（不含 row_index/row_id，由调用方补）。
    """
    names = recipe.channel_names()
    name_to_ch = {ch.name: ch for ch in recipe.channels}

    reported: list[str] = []
    obs_idx: list[int] = []
    for key, value in readings.items():
        if value is None:
            continue  # 显式 null 视为缺测
        if key not in name_to_ch:
            raise BatchValidationError(f"读数包含配方 {recipe.id} 中不存在的通道名: {key}")
        _finite_float(value)
        obs_idx.append(names.index(key))
        reported.append(key)

    missing = [n for n in names if n not in reported]
    base: dict[str, Any] = {
        "status": "insufficient",
        "reported_channels": reported,
        "missing_channels": missing,
        "score": None,
        "intercept": model.intercept,
        "feature_names": list(model.feature_names),
        "representative_features": None,
        "feature_rank": 0,
        "feature_dim": model.dim,
        "features_fully_determined": False,
        "prediction_determined": False,
        "conflict": None,
        "reason": "",
    }

    # 一行什么通道都没报：对原特征没有任何约束。
    if not obs_idx:
        base["reason"] = "该行未报告任何通道读数，无法反演原特征，预测值不唯一（信息不足）。"
        return base

    A_full = recipe.matrix()
    d_full = recipe.offsets()
    values = np.asarray([float(readings[n]) for n in reported], dtype=np.float64)
    A = A_full[obs_idx]
    b = values - d_full[obs_idx]  # A·x = c - d

    # ---- SVD：同时得到左零空间（矛盾方向）与右零空间（自由原特征方向） ----
    u, s, vt = np.linalg.svd(A, full_matrices=True)
    m, k = A.shape
    rank = int(np.sum(s > RANK_EPS_FACTOR * max(m, k) * np.finfo(np.float64).eps * float(s[0]))) if s.size and s[0] > 0 else 0
    rank = min(rank, k)

    tol_eq = TOL_ABS + TOL_REL * _scale(b)

    # 矛盾性：b 在 A 左零空间上的投影必须为 0（相容方程组存在解）。
    inconsistency = _left_null_inconsistency(A, b)

    if inconsistency > tol_eq:
        suspect, suspect_method = _find_conflict_suspects(A, b, reported, tol_eq)
        x_ls, *_ = np.linalg.lstsq(A, b, rcond=None)
        resid = A @ x_ls - b
        base.update(
            {
                "status": "conflict",
                "feature_rank": rank,
                "conflict": {
                    "inconsistency": inconsistency,
                    "tolerance": tol_eq,
                    "suspect_channels": suspect,
                    "suspect_method": suspect_method,
                    "equation_residuals": {
                        reported[j]: float(resid[j]) for j in range(m)
                    },
                    "detail": (
                        f"已报 {m} 路通道构成的线性约束互不相容（左零空间残差 "
                        f"{inconsistency:.6g} > 容差 {tol_eq:.6g}）；"
                        f"定位方式={suspect_method}，嫌疑通道："
                        f"{('、'.join(suspect)) if suspect else '（无法定位）'}。"
                    ),
                },
                "reason": "同一行的已报读数互相矛盾，不存在能同时满足全部通道配方的原特征。",
            }
        )
        return base

    # ---- 相容：判断模型预测在可行仿射空间上是否恒定 ----
    w = model.weight_array()
    if rank >= k:
        # 约束列满秩：原特征被唯一确定，预测必然唯一。
        pred_constant = True
        w_null_proj = 0.0
        right_null = np.empty((0, k))
    else:
        right_null = vt[rank:]  # 行正交基，张成 A 的右零空间
        w_null = right_null @ w
        w_null_proj = float(np.max(np.abs(w_null))) if w_null.size else 0.0
        tol_w = TOL_ABS + TOL_REL * max(1.0, float(np.linalg.norm(w)))
        pred_constant = w_null_proj <= tol_w

    x_rep, *_ = np.linalg.lstsq(A, b, rcond=None)
    if not np.all(np.isfinite(x_rep)):
        base["status"] = "error"
        base["reason"] = "反演数值非有限（输入尺度超出 float64 稳定范围），本行无法判定。"
        return base

    base["feature_rank"] = rank
    base["representative_features"] = _safe_list(x_rep)
    base["features_fully_determined"] = rank >= k

    if not pred_constant:
        free_dim = k - rank
        # 指出模型权重中仍落在自由方向上的分量对应的原特征。
        free_contrib = []
        for j, fname in enumerate(model.feature_names):
            # w_j 在右零空间各基向量上的投影能量
            if right_null.size:
                energy = float(np.sum(right_null[:, j] ** 2))
            else:
                energy = 0.0
            if energy > 1e-12 and abs(w[j]) > 1e-12:
                free_contrib.append(f"{fname}(w={w[j]:.4g})")
        base.update(
            {
                "status": "insufficient",
                "prediction_determined": False,
                "reason": (
                    f"读数相容，但已报 {m} 路通道只确定了 {rank}/{k} 个原特征方向，"
                    f"仍有 {free_dim} 个自由维度；模型权重在自由方向上的投影为 "
                    f"{w_null_proj:.4g}（容差 {TOL_ABS + TOL_REL * max(1.0, float(np.linalg.norm(w))):.4g}），"
                    "所有可行原特征不能得到同一预测值，按规则提示信息不足、不出分。"
                    + (" 未覆盖的权重方向：" + "、".join(free_contrib) if free_contrib else "")
                ),
            }
        )
        return base

    score = float(w @ x_rep + model.intercept)
    if not np.isfinite(score):
        base["status"] = "error"
        base["reason"] = "得分计算结果非有限，本行无法出分。"
        return base

    base.update(
        {
            "status": "scored",
            "score": score,
            "prediction_determined": True,
            "reason": (
                "读数相容，且模型权重方向完全被已报通道的线性约束覆盖"
                + ("（原特征已唯一反演）" if rank >= k else "（原特征虽未全部唯一，但预测值恒定）")
                + f"；按训练权重与截距出分：score = w·x + {model.intercept:.6g} = {score:.6g}。"
            ),
        }
    )
    return base


# --------------------------------------------------------------------------- #
# 配方校验 / 分析
# --------------------------------------------------------------------------- #

def validate_channel_specs(
    channels: Any,
    feature_names: list[str],
) -> list[dict[str, Any]]:
    """校验配方通道列表，返回清洗后的规格字典；失败抛 :class:`CollectorValidationError`。"""
    issues: list[str] = []
    k = len(feature_names)

    if not isinstance(channels, list) or len(channels) == 0:
        raise CollectorValidationError("配方必须包含至少 1 路通道")
    if len(channels) > MAX_CHANNELS:
        issues.append(f"通道数为 {len(channels)}，超过上限 {MAX_CHANNELS} 路")

    cleaned: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    for i, ch in enumerate(channels):
        label = f"第 {i + 1} 路"
        if not isinstance(ch, dict):
            issues.append(f"{label} 必须是对象 {{name, coefficients, offset}}")
            continue
        name = ch.get("name")
        if not isinstance(name, str) or not name.strip():
            issues.append(f"第 {i + 1} 路通道名称不能为空（name 必须是非空字符串）")
            name_clean = f"<第{i + 1}路>"
        else:
            name_clean = name.strip()
            if len(name_clean) > 64:
                issues.append(f"{label} 通道名 {name_clean!r} 超过 64 字符")
            if name_clean in seen_names:
                issues.append(f"通道名重复：{name_clean}（通道名是读数的键，必须唯一）")
            seen_names.add(name_clean)
            label = f"通道 {name_clean!r}"

        coeffs = ch.get("coefficients")
        if not isinstance(coeffs, list) or len(coeffs) != k:
            issues.append(
                f"{label} coefficients 必须是长度 {k} 的列表（对应原特征 {feature_names}），"
                f"实际为 {('长度 ' + str(len(coeffs))) if isinstance(coeffs, list) else type(coeffs).__name__}"
            )
            coeff_clean = [0.0] * k
        else:
            coeff_clean: list[float] = []
            for j, v in enumerate(coeffs):
                if isinstance(v, bool) or not isinstance(v, (int, float)):
                    issues.append(f"{label} coefficients[{j}]={v!r} 不是数值")
                    coeff_clean.append(0.0)
                else:
                    try:
                        coeff_clean.append(_finite_float(v))
                    except ValueError:
                        issues.append(f"{label} coefficients[{j}] 必须有限（不能是 NaN/Infinity）")
                        coeff_clean.append(0.0)

        offset = ch.get("offset", 0.0)
        if isinstance(offset, bool) or not isinstance(offset, (int, float)):
            issues.append(f"{label} offset 零偏必须是数值，收到 {offset!r}")
            offset_clean = 0.0
        else:
            try:
                offset_clean = _finite_float(offset)
            except ValueError:
                issues.append(f"{label} offset 必须有限（不能是 NaN/Infinity）")
                offset_clean = 0.0

        cleaned.append({"name": name_clean, "coefficients": coeff_clean, "offset": offset_clean})

    if issues:
        raise CollectorValidationError(issues)
    return cleaned


def recipe_analysis(specs: list[dict[str, Any]], feature_names: list[str]) -> dict[str, Any]:
    """返回配方矩阵秩与冗余（成比例通道对）分析（供“仅校验”与页面说明）。"""
    A = np.asarray([c["coefficients"] for c in specs], dtype=np.float64)
    rank = _matrix_rank(A)
    partners = redundancy_partners(A)
    name_list = [s["name"] for s in specs]
    return {
        "n_channels": len(specs),
        "n_features": len(feature_names),
        "matrix_rank": rank,
        "rank_deficient": rank < len(feature_names),
        "redundant_channels": [
            {
                "name": name_list[i],
                "redundant": bool(partners[i]),
                "partners": [name_list[j] for j in partners[i]],
            }
            for i in range(len(specs))
        ],
        "note": (
            "矩阵列满秩时全部原特征可由通道唯一反演；系数行成比例的通道互为冗余测量，"
            "它们的读数不一致会被判定为冲突。"
        ),
    }


# --------------------------------------------------------------------------- #
# 内置示例配方 / 样例批次（按当前生效模型的真实权重标定）
# --------------------------------------------------------------------------- #

def demo_channel_specs(model: CollectorModel) -> list[dict[str, Any]]:
    """构造教学示例配方：4 路恒等直测 + 1 路模型方向探针 + 2 路完全冗余混合通道。"""
    k = model.dim
    specs: list[dict[str, Any]] = []
    direct_names = [
        "ch_rms_velocity",
        "ch_peak_accel",
        "ch_crest_factor",
        "ch_dominant_freq",
    ]
    for j, fname in enumerate(model.feature_names):
        coeff = [0.0] * k
        coeff[j] = 1.0
        specs.append({"name": direct_names[j] if j < len(direct_names) else f"ch_direct_{j}",
                      "coefficients": coeff, "offset": 0.0})

    # 模型方向探针：系数恰好等于训练权重 w，带 0.75 的采集器零偏。
    # 该通道单独报到即可确定预测：score = reading - 0.75 + intercept。
    specs.append({
        "name": "ch_model_score_probe",
        "coefficients": [float(v) for v in model.weights],
        "offset": 0.75,
    })

    # 两路定义完全相同的冗余混合通道（用于冲突样例）。
    mix_coeff = [2.0, 1.0, 0.5, 0.0][:k]
    if k < 4:  # 理论上常规模型恒为 4 个传感器特征，这里做防御性补齐
        mix_coeff = (mix_coeff + [0.0] * k)[:k]
    specs.append({"name": "ch_mix_redundant", "coefficients": mix_coeff, "offset": 0.25})
    specs.append({"name": "ch_mix_redundant_twin", "coefficients": list(mix_coeff), "offset": 0.25})
    return specs


def _readings_from_specs(specs: list[dict[str, Any]], x_sensor: np.ndarray) -> dict[str, float]:
    out: dict[str, float] = {}
    x = np.asarray(x_sensor, dtype=np.float64)
    for sp in specs:
        a = np.asarray(sp["coefficients"], dtype=np.float64)
        out[sp["name"]] = float(a @ x + float(sp.get("offset", 0.0)))
    return out


def build_demo_payloads(model: CollectorModel) -> dict[str, Any]:
    """基于内置常规数据集的真实行生成“缺测可出分”与“冗余冲突”样例批次。"""
    ds: SampleSet | None = get_dataset(model.dataset_key)
    if ds is None:  # pragma: no cover - 模型一定来自内置集
        raise CollectorValidationError(f"示例数据依赖内置数据集 {model.dataset_key}，但未找到")

    specs = demo_channel_specs(model)
    sensor_idx = model.sensor_indices
    w = model.weight_array()

    def x_of(ds_row: int) -> np.ndarray:
        return ds.X[ds_row][sensor_idx]

    def pred_of(ds_row: int) -> float:
        return float(w @ x_of(ds_row) + model.intercept)

    full = {i: _readings_from_specs(specs, x_of(i)) for i in range(8)}

    def row(ds_row: int, channels: list[str], *, corrupt: dict[str, float] | None = None,
            row_id: str | None = None) -> dict[str, Any]:
        readings = {n: full[ds_row][n] for n in channels}
        if corrupt:
            readings.update(corrupt)
        return {"row_id": row_id, "readings": readings}

    direct4 = [
        "ch_rms_velocity", "ch_peak_accel", "ch_crest_factor", "ch_dominant_freq",
    ]
    probe = "ch_model_score_probe"
    mix = "ch_mix_redundant"
    twin = "ch_mix_redundant_twin"

    # ---- 缺测仍可出分批次（5 行：4 出分 + 1 信息不足对照） ----
    missing_rows = [
        row(0, [probe], row_id="miss-01-probe-only"),
        row(1, [probe, "ch_rms_velocity"], row_id="miss-02-probe-plus-rms"),
        row(2, direct4, row_id="miss-03-four-direct"),
        row(3, ["ch_rms_velocity", "ch_peak_accel"], row_id="miss-04-only-two-direct"),
        row(4, [mix, twin, probe], row_id="miss-05-redundant-agree-plus-probe"),
    ]
    missing_expect = [
        {"row_id": "miss-01-probe-only", "ds_row": 1, "status": "scored", "score": pred_of(0)},
        {"row_id": "miss-02-probe-plus-rms", "ds_row": 2, "status": "scored", "score": pred_of(1)},
        {"row_id": "miss-03-four-direct", "ds_row": 3, "status": "scored", "score": pred_of(2)},
        {"row_id": "miss-04-only-two-direct", "ds_row": 4, "status": "insufficient", "score": None},
        {"row_id": "miss-05-redundant-agree-plus-probe", "ds_row": 5, "status": "scored", "score": pred_of(4)},
    ]

    # ---- 冗余通道冲突批次（3 行：2 冲突 + 1 全部相容对照） ----
    conflict_rows = [
        row(5, [mix, twin, probe],
            corrupt={twin: full[5][twin] + 1.25}, row_id="conf-01-twin-disagree"),
        row(6, direct4 + [probe, mix, twin],
            corrupt={probe: full[6][probe] - 0.5}, row_id="conf-02-probe-vs-direct"),
        row(7, direct4 + [probe, mix, twin], row_id="conf-03-all-consistent"),
    ]
    conflict_expect = [
        {"row_id": "conf-01-twin-disagree", "ds_row": 6, "status": "conflict", "score": None},
        {"row_id": "conf-02-probe-vs-direct", "ds_row": 7, "status": "conflict", "score": None},
        {"row_id": "conf-03-all-consistent", "ds_row": 8, "status": "scored", "score": pred_of(7)},
    ]

    return {
        "model_id": model.id,
        "recipe": {"name": DEMO_RECIPE_NAME, "channels": specs},
        "missing_batch": {
            "batch_name": "样例批次 A · 缺测仍可出分（含 1 行信息不足对照）",
            "rows": missing_rows,
        },
        "conflict_batch": {
            "batch_name": "样例批次 B · 冗余通道冲突",
            "rows": conflict_rows,
        },
        "expectations": {"missing_batch": missing_expect, "conflict_batch": conflict_expect},
        "notes": [
            "样例读数由内置 vibration_normal 的真实行按示例配方正算得到，得分应等于当前模型在该行的预测。",
            "miss-01 只报 1 路模型方向探针（其余 6 路全缺）仍可出分；miss-04 只报 2 路直测通道 → 信息不足。",
            "conf-01 的两路孪生混合通道定义完全相同却相差 1.25 → 冲突；conf-02 探针与四路直测矛盾 → 冲突。",
        ],
    }


# --------------------------------------------------------------------------- #
# 服务：模型 / 配方 / 批次的注册表（进程内、线程安全）
# --------------------------------------------------------------------------- #

class CollectorService:
    """采集器换型工作台的进程内状态中心。

    定位为本地/内网维护工具：状态保存在进程内存，不做持久化与多用户隔离
    （与原溢出复现台的无状态训练 API 互补：训练报告仍由调用方持有，
    本服务只登记“已成功的常规模型版本”和“校验通过的配方版本”）。
    """

    def __init__(self, bootstrap: bool = True) -> None:
        self._lock = threading.RLock()
        self.models: dict[str, CollectorModel] = {}
        self.recipes: dict[str, Recipe] = {}
        self.jobs: dict[str, BatchJob] = {}
        self.failed_attempts: list[dict[str, Any]] = []
        self.active_model_id: str | None = None
        self.active_recipe_id: str | None = None
        self._model_seq = 0
        self._recipe_seq = 0
        self._batch_seq = 0
        if bootstrap:
            self.bootstrap_default()

    # ------------------------------------------------------------- 模型版本
    def _next_model_id(self) -> str:
        self._model_seq += 1
        return f"M{self._model_seq}"

    def register_model(self, model: CollectorModel, *, activate: bool = True) -> CollectorModel:
        with self._lock:
            # CollectorModel 是 frozen；空 id 时用 dataclasses.replace 分配编号。
            if not model.id:
                model = replace(model, id=self._next_model_id())
            self.models[model.id] = model
            if activate or self.active_model_id is None:
                self.active_model_id = model.id
            return model

    def register_from_report(
        self, ds: SampleSet, report: dict[str, Any], *, source: str = "api-train"
    ) -> CollectorModel:
        """把一次已完成的常规工况训练报告登记为新模型版本并激活。"""
        if report.get("status") != "completed":
            raise CollectorValidationError(
                f"只有训练完成（status=completed）的常规工况模型才能登记，当前 status={report.get('status')}"
            )
        names = list(ds.feature_names)
        weights_all = [float(v) for v in report["final_state"]["weights"]]
        if len(weights_all) != len(names):
            raise CollectorValidationError(
                f"训练权重长度 {len(weights_all)} 与特征数 {len(names)} 不一致"
            )
        bias_idx = next((i for i, n in enumerate(names) if n == "bias"), None)
        if bias_idx is None:
            raise CollectorValidationError("训练特征中没有 bias 常数列，无法分离截距")

        sensor_indices = [i for i in range(len(names)) if i != bias_idx]
        curve = report.get("loss_curve") or []
        final_loss = curve[-1]["loss_full_after"] if curve else report.get("initial_loss_full")
        cfg = report.get("config", {})
        model = CollectorModel(
            id="",
            name=f"常规工况模型 · {ds.name}",
            dataset_key=ds.key,
            dataset_name=ds.name,
            feature_names=[names[i] for i in sensor_indices],
            sensor_indices=sensor_indices,
            bias_feature_name=names[bias_idx],
            weights=[weights_all[i] for i in sensor_indices],
            intercept=weights_all[bias_idx],
            created_at=now_iso(),
            source=source,
            training={
                "batch_size": cfg.get("batch_size"),
                "learning_rate": cfg.get("learning_rate"),
                "momentum": cfg.get("momentum"),
                "executed_batches": report.get("executed_batches"),
                "planned_batches": report.get("planned_batches"),
                "initial_loss_full": report.get("initial_loss_full"),
                "final_loss_full": final_loss,
                "numpy": (report.get("engine_versions") or {}).get("numpy"),
            },
        )
        return self.register_model(model, activate=True)

    def bootstrap_default(self) -> CollectorModel:
        """启动时用默认超参跑一遍常规训练，登记 M1 与内置示例配方 R1。"""
        ds = get_dataset("vibration_normal")
        assert ds is not None
        rep = run_training(ds, batch_size=8, learning_rate=3e-5, momentum=0.9)
        model = self.register_from_report(ds, rep, source="bootstrap-default")
        specs = demo_channel_specs(model)
        # 首个配方自然分配为 R1（_recipe_seq 从 0 自增）。
        recipe = self._build_recipe(name=DEMO_RECIPE_NAME, specs=specs, model=model)
        with self._lock:
            self.recipes[recipe.id] = recipe
            self.active_recipe_id = recipe.id
        return model

    def get_model(self, model_id: str | None = None) -> CollectorModel:
        with self._lock:
            mid = model_id or self.active_model_id
            if not mid or mid not in self.models:
                raise BatchNotFound(f"模型版本不存在: {model_id}")
            return self.models[mid]

    @property
    def active_model(self) -> CollectorModel:
        return self.get_model(None)

    # ------------------------------------------------------------- 配方版本
    def _next_recipe_id(self) -> str:
        self._recipe_seq += 1
        return f"R{self._recipe_seq}"

    def _build_recipe(
        self, *, name: str | None, specs: list[dict[str, Any]], model: CollectorModel,
        recipe_id: str | None = None,
    ) -> Recipe:
        return Recipe(
            id=recipe_id or self._next_recipe_id(),
            name=(name or f"采集器配方 · {model.id} · {now_iso()}")[:120],
            model_id=model.id,
            feature_names=list(model.feature_names),
            channels=[
                RecipeChannel(
                    name=s["name"],
                    coefficients=[float(v) for v in s["coefficients"]],
                    offset=float(s.get("offset", 0.0)),
                )
                for s in specs
            ],
            created_at=now_iso(),
        )

    def validate_payload(self, payload: dict[str, Any]) -> tuple[list[dict[str, Any]], CollectorModel]:
        model = self.active_model
        specs = validate_channel_specs(payload.get("channels"), model.feature_names)
        return specs, model

    def submit_recipe(self, payload: dict[str, Any]) -> tuple[Recipe, bool]:
        """校验并使新配方生效；内容与既有配方完全相同时复用旧编号。

        校验失败抛 :class:`CollectorValidationError`，当前生效配方保持不变。
        返回 ``(recipe, created)``。
        """
        with self._lock:
            try:
                specs, model = self.validate_payload(payload)
            except CollectorValidationError as exc:
                # 校验失败也要留痕；当前生效配方指针绝不改动（原配方继续生效）。
                self.record_failed_attempt(payload, exc.issues)
                raise
            canonical = json.dumps(
                sorted(
                    (s["name"], tuple(round(float(c), 12) for c in s["coefficients"]),
                     round(float(s.get("offset", 0.0)), 12))
                    for s in specs
                ),
                ensure_ascii=False,
            )
            for existing in self.recipes.values():
                if existing.model_id == model.id and self._recipe_canonical(existing) == canonical:
                    self.active_recipe_id = existing.id
                    return existing, False
            recipe = self._build_recipe(name=payload.get("name"), specs=specs, model=model)
            self.recipes[recipe.id] = recipe
            self.active_recipe_id = recipe.id
            return recipe, True

    @staticmethod
    def _recipe_canonical(recipe: Recipe) -> str:
        return json.dumps(
            sorted(
                (ch.name, tuple(round(float(c), 12) for c in ch.coefficients),
                 round(float(ch.offset), 12))
                for ch in recipe.channels
            ),
            ensure_ascii=False,
        )

    def record_failed_attempt(self, payload: dict[str, Any], issues: list[str]) -> None:
        with self._lock:
            self.failed_attempts.append(
                {
                    "at": now_iso(),
                    "name": (payload or {}).get("name"),
                    "channel_count": len((payload or {}).get("channels") or [])
                    if isinstance((payload or {}).get("channels"), list) else None,
                    "issues": issues,
                    "active_recipe_id": self.active_recipe_id,
                }
            )
            del self.failed_attempts[:-20]

    def dry_validate(self, payload: dict[str, Any]) -> dict[str, Any]:
        specs, model = self.validate_payload(payload)
        analysis = recipe_analysis(specs, model.feature_names)
        return {
            "valid": True,
            "active_model_id": model.id,
            "analysis": analysis,
            "recipe_preview": {
                "name": payload.get("name"),
                "channels": specs,
            },
        }

    def get_recipe(self, recipe_id: str | None = None) -> Recipe:
        with self._lock:
            rid = recipe_id or self.active_recipe_id
            if not rid or rid not in self.recipes:
                raise BatchNotFound(f"配方编号不存在: {recipe_id}")
            return self.recipes[rid]

    @property
    def active_recipe(self) -> Recipe:
        return self.get_recipe(None)

    # ------------------------------------------------------------- 批次任务
    def create_job(self, payload: dict[str, Any]) -> BatchJob:
        """受理批次：在这一刻快照当前模型与生效配方（不启动处理）。"""
        if not isinstance(payload, dict) or not isinstance(payload.get("rows"), list):
            raise BatchValidationError("批次请求体必须是 {\"rows\": [...]}")
        rows = payload["rows"]
        if len(rows) == 0:
            raise BatchValidationError("批次至少包含 1 行读数")
        if len(rows) > MAX_ROWS_PER_BATCH:
            raise BatchValidationError(
                f"单批最多 {MAX_ROWS_PER_BATCH} 行，收到 {len(rows)} 行；请拆分为多批连续提交"
            )

        with self._lock:
            model = self.active_model
            recipe = self.active_recipe
            known = set(recipe.channel_names())
            unknown: set[str] = set()
            for i, r in enumerate(rows):
                if not isinstance(r, dict) or not isinstance(r.get("readings"), dict):
                    raise BatchValidationError(f"第 {i + 1} 行必须是 {{\"readings\": {{...}}}} 对象")
                for key, value in r["readings"].items():
                    if key not in known:
                        unknown.add(str(key))
                    elif value is not None:
                        if isinstance(value, bool) or not isinstance(value, (int, float)):
                            raise BatchValidationError(f"第 {i + 1} 行通道 {key!r} 的读数不是数值")
                        if not np.isfinite(float(value)):
                            raise BatchValidationError(f"第 {i + 1} 行通道 {key!r} 的读数必须有限")
            if unknown:
                raise BatchValidationError(
                    "读数包含当前生效配方 "
                    f"{recipe.id} 中不存在的通道名：{', '.join(sorted(unknown))}；"
                    "请先提交包含这些通道的新配方，或改用配方内通道名。"
                )

            self._batch_seq += 1
            job = BatchJob(
                id=f"B{self._batch_seq}",
                batch_name=(str(payload["batch_name"])[:120] if payload.get("batch_name") else None),
                status="accepted",
                created_at=now_iso(),
                accepted_at=now_iso(),
                model=model,
                recipe=recipe,
                input_rows=rows,
                counts={"total": len(rows), "scored": 0, "conflict": 0,
                        "insufficient": 0, "error": 0},
            )
            self.jobs[job.id] = job
            self._trim_jobs()
            return job

    def submit_batch(self, payload: dict[str, Any]) -> BatchJob:
        job = self.create_job(payload)
        thread = threading.Thread(
            target=self._run_job_thread, args=(job.id,),
            name=f"collector-batch-{job.id}", daemon=True,
        )
        thread.start()
        return job

    def _trim_jobs(self) -> None:
        if len(self.jobs) <= MAX_JOB_HISTORY:
            return
        for old_id in list(self.jobs.keys())[: len(self.jobs) - MAX_JOB_HISTORY]:
            self.jobs.pop(old_id, None)

    def _run_job_thread(self, job_id: str) -> None:
        try:
            self.process_job(job_id)
        except Exception as exc:  # noqa: BLE001 - 后台线程不能让进程崩溃
            job = self.jobs.get(job_id)
            if job is not None:
                with job._lock:
                    job.status = "failed"
                    job.error = f"{type(exc).__name__}: {exc}"
                    job.finished_at = now_iso()

    def process_job(self, job_id: str) -> BatchJob:
        """同步执行一个已受理批次（API 后台线程与自测都可调用）。"""
        job = self.jobs.get(job_id)
        if job is None:
            raise BatchNotFound(f"批次不存在: {job_id}")
        with job._lock:
            if job.status == "done":
                return job
            if job.status == "failed" and job.results:
                return job
            job.status = "processing"

        results: list[dict[str, Any]] = []
        counts = {"total": len(job.input_rows), "scored": 0, "conflict": 0,
                  "insufficient": 0, "error": 0}
        for i, row in enumerate(job.input_rows):
            readings = row.get("readings") or {}
            row_id = row.get("row_id")
            try:
                res = evaluate_row(readings, job.recipe, job.model)
            except Exception as exc:  # noqa: BLE001 - 单行异常不应拖垮整批
                res = {
                    "status": "error",
                    "reported_channels": [k for k, v in readings.items() if v is not None],
                    "missing_channels": [n for n in job.recipe.channel_names()
                                        if n not in readings or readings[n] is None],
                    "score": None,
                    "intercept": job.model.intercept,
                    "feature_names": list(job.model.feature_names),
                    "representative_features": None,
                    "feature_rank": 0,
                    "feature_dim": job.model.dim,
                    "features_fully_determined": False,
                    "prediction_determined": False,
                    "conflict": None,
                    "reason": f"该行处理失败：{type(exc).__name__}: {exc}",
                }
            res["row_index"] = i
            res["row_id"] = row_id if isinstance(row_id, str) else (str(row_id) if row_id is not None else None)
            results.append(res)
            counts[res["status"]] = counts.get(res["status"], 0) + 1

        with job._lock:
            job.results = results
            job.counts = counts
            job.status = "done"
            job.finished_at = now_iso()
        return job

    def get_job(self, job_id: str) -> BatchJob:
        job = self.jobs.get(job_id)
        if job is None:
            raise BatchNotFound(f"批次不存在: {job_id}")
        return job

    def query_rows(
        self, job_id: str, status: str | None = None, limit: int = 100, offset: int = 0
    ) -> tuple[list[dict[str, Any]], int]:
        job = self.get_job(job_id)
        rows = job.results
        if status and status != "all":
            rows = [r for r in rows if r.get("status") == status]
        total = len(rows)
        limit = max(1, min(int(limit), 5000))
        offset = max(0, int(offset))
        return rows[offset:offset + limit], total

    # ------------------------------------------------------------- 序列化
    def model_summary(self, m: CollectorModel) -> dict[str, Any]:
        return {
            "model_id": m.id,
            "name": m.name,
            "dataset_key": m.dataset_key,
            "dataset_name": m.dataset_name,
            "feature_names": m.feature_names,
            "bias_feature_name": m.bias_feature_name,
            "weights": [round(float(v), 12) for v in m.weights],
            "intercept": round(float(m.intercept), 12),
            "weight_map": {n: round(float(w), 12) for n, w in zip(m.feature_names, m.weights)},
            "created_at": m.created_at,
            "source": m.source,
            "training": m.training,
        }

    def recipe_summary(self, r: Recipe) -> dict[str, Any]:
        return {
            "recipe_id": r.id,
            "name": r.name,
            "model_id": r.model_id,
            "feature_names": r.feature_names,
            "channel_count": len(r.channels),
            "matrix_rank": r.matrix_rank,
            "redundant": r.redundant,
            "created_at": r.created_at,
            "channels": [
                {"name": ch.name, "coefficients": [round(float(c), 12) for c in ch.coefficients],
                 "offset": round(float(ch.offset), 12),
                 "redundant": bool(r.redundant[i]),
                 "partners": [r.channels[j].name for j in r.partners[i]]}
                for i, ch in enumerate(r.channels)
            ],
        }

    def job_summary(self, j: BatchJob) -> dict[str, Any]:
        return {
            "batch_id": j.id,
            "batch_name": j.batch_name,
            "status": j.status,
            "created_at": j.created_at,
            "accepted_at": j.accepted_at,
            "finished_at": j.finished_at,
            "model_id": j.model.id,
            "recipe_id": j.recipe.id,
            "model": self.model_summary(j.model),
            "recipe": self.recipe_summary(j.recipe),
            "counts": dict(j.counts),
            "error": j.error,
        }

    def job_detail(self, j: BatchJob, *, include_rows: bool = False) -> dict[str, Any]:
        data = self.job_summary(j)
        if include_rows:
            data["rows"] = j.results
        return data

    def state(self) -> dict[str, Any]:
        with self._lock:
            models = [self.model_summary(m) for m in self.models.values()]
            recipes = [self.recipe_summary(r) for r in self.recipes.values()]
            jobs = [self.job_summary(j) for j in list(reversed(list(self.jobs.values())))[:20]]
            attempts = list(reversed(self.failed_attempts[-10:]))
            return {
                "service": "collector-recipe-scoring",
                "limits": {"max_channels": MAX_CHANNELS, "max_rows_per_batch": MAX_ROWS_PER_BATCH},
                "active_model_id": self.active_model_id,
                "active_recipe_id": self.active_recipe_id,
                "active_model": self.model_summary(self.models[self.active_model_id])
                if self.active_model_id in self.models else None,
                "active_recipe": self.recipe_summary(self.recipes[self.active_recipe_id])
                if self.active_recipe_id in self.recipes else None,
                "models": models,
                "recipes": recipes,
                "recent_batches": jobs,
                "failed_attempts": attempts,
                "rules": {
                    "recipe_formula": "channel_i = sum_j A_ij * original_feature_j + offset_i",
                    "row_constraint": "A_obs * x = reported - offset_obs",
                    "conflict": "约束方程组无解（含冗余通道读数矛盾）",
                    "scored": "相容且 w 位于 A_obs 行空间：可行原特征上预测恒定，score = w.x + intercept",
                    "insufficient": "相容但预测在可行域上不唯一，提示信息不足",
                    "snapshot": "批次在接单时锁定 model_id/recipe_id，之后换配方/重训不影响在途批次",
                },
            }

    def evaluate_single(
        self, readings: dict[str, Any], model_id: str | None = None, recipe_id: str | None = None
    ) -> dict[str, Any]:
        model = self.get_model(model_id)
        recipe = self.get_recipe(recipe_id)
        result = evaluate_row(readings or {}, recipe, model)
        return {
            "model_id": model.id,
            "recipe_id": recipe.id,
            "model": self.model_summary(model),
            "recipe": self.recipe_summary(recipe),
            "row": result,
        }

    def export_csv(self, job: BatchJob) -> str:
        import csv
        import io

        buf = io.StringIO()
        buf.write("\ufeff")  # Excel 友好的 UTF-8 BOM
        writer = csv.writer(buf)
        writer.writerow([
            "row_index", "row_id", "status", "score", "reported_channels",
            "missing_channels", "representative_features", "features_fully_determined",
            "conflict_suspect_channels", "reason",
        ])
        for r in job.results:
            writer.writerow([
                r.get("row_index", ""),
                r.get("row_id") or "",
                r.get("status", ""),
                "" if r.get("score") is None else f"{r['score']:.10g}",
                "|".join(r.get("reported_channels") or []),
                "|".join(r.get("missing_channels") or []),
                "|".join("" if v is None else f"{v:.6g}" for v in (r.get("representative_features") or [])),
                str(r.get("features_fully_determined", "")),
                "|".join((r.get("conflict") or {}).get("suspect_channels") or []),
                r.get("reason", ""),
            ])
        return buf.getvalue()


# 进程级单例：uvicorn / TestClient 共用同一注册表；启动即登记 M1 + 示例 R1。
collector_service = CollectorService(bootstrap=True)
