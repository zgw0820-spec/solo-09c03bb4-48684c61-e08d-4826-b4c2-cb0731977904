"""换采集器子系统测试：配方校验、单行判定三态、快照隔离、批次 API、版本联动、静态页面。

分两层：
1. 直接使用 ``CollectorService(bootstrap=True)`` 的隔离实例做数值/语义/快照断言；
2. 通过 FastAPI TestClient 打全局单例与真实路由（含后台线程批次、分页、导出）。
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.collector import (  # noqa: E402
    CollectorService,
    CollectorValidationError,
    build_demo_payloads,
    evaluate_row,
    validate_channel_specs,
)
from app.main import app  # noqa: E402


# --------------------------------------------------------------------------- #
# 纯数值规则（手工构造 k=2 模型，答案可手算）
# --------------------------------------------------------------------------- #

def _hand_model():
    from app.collector import CollectorModel
    return CollectorModel(
        id="MT", name="手工模型", dataset_key="t", dataset_name="t",
        feature_names=["x_feat", "y_feat"], sensor_indices=[0, 1],
        bias_feature_name="bias", weights=[1.0, 1.0], intercept=0.5,
        created_at="now", source="test",
    )


def _hand_recipe():
    from app.collector import Recipe, RecipeChannel
    return Recipe(
        id="RT", name="手工配方", model_id="MT",
        feature_names=["x_feat", "y_feat"],
        channels=[
            RecipeChannel("sum_ch", [1.0, 1.0], 0.0),
            RecipeChannel("x_ch", [1.0, 0.0], 0.0),
            RecipeChannel("y_ch", [0.0, 1.0], 0.0),
            RecipeChannel("twin_a", [1.0, 1.0], 0.0),
            RecipeChannel("twin_b", [1.0, 1.0], 0.0),
            RecipeChannel("const_ch", [0.0, 0.0], 10.0),
        ],
        created_at="now",
    )


def test_rule_probe_direction_alone_gives_constant_score():
    """单路通道系数恰好等于 w 时，即使其余通道全缺，预测也唯一。"""
    r = evaluate_row({"sum_ch": 3.0}, _hand_recipe(), _hand_model())
    assert r["status"] == "scored"
    assert r["score"] == pytest.approx(3.5)  # w·x + b0 = (x+y) + 0.5 = 3 + 0.5
    assert r["prediction_determined"] is True
    assert r["features_fully_determined"] is False  # 原特征未唯一，但分数恒定


def test_rule_full_direct_channels_recover_features_and_score():
    r = evaluate_row({"x_ch": 2.0, "y_ch": 5.0}, _hand_recipe(), _hand_model())
    assert r["status"] == "scored"
    assert r["score"] == pytest.approx(7.5)
    assert r["features_fully_determined"] is True
    assert r["representative_features"] == pytest.approx([2.0, 5.0])


def test_rule_single_orthogonal_channel_is_insufficient():
    """只报 x 方向通道，w=[1,1] 在自由方向上有投影 -> 信息不足，不出分。"""
    r = evaluate_row({"x_ch": 2.0}, _hand_recipe(), _hand_model())
    assert r["status"] == "insufficient"
    assert r["score"] is None
    assert "信息不足" in r["reason"]


def test_rule_twin_contradiction_is_conflict_and_localized():
    r = evaluate_row({"twin_a": 3.0, "twin_b": 4.0}, _hand_recipe(), _hand_model())
    assert r["status"] == "conflict"
    assert set(r["conflict"]["suspect_channels"]) == {"twin_a", "twin_b"}
    assert r["conflict"]["inconsistency"] > r["conflict"]["tolerance"]


def test_rule_twin_agreement_is_scored_when_direction_covers_w():
    r = evaluate_row({"twin_a": 3.0, "twin_b": 3.0}, _hand_recipe(), _hand_model())
    # 两路一致的 [1,1] 约束覆盖 w 方向
    assert r["status"] == "scored"
    assert r["score"] == pytest.approx(3.5)


def test_rule_empty_and_null_readings_are_missing():
    r1 = evaluate_row({}, _hand_recipe(), _hand_model())
    assert r1["status"] == "insufficient" and r1["score"] is None
    r2 = evaluate_row({"x_ch": None, "y_ch": None}, _hand_recipe(), _hand_model())
    assert r2["status"] == "insufficient"
    assert r2["reported_channels"] == []
    assert set(r2["missing_channels"]) == {
        "sum_ch", "x_ch", "y_ch", "twin_a", "twin_b", "const_ch"}


def test_rule_zero_coeff_constant_channel():
    # 常量通道读数等于零偏 -> 恒真约束，无信息
    ok = evaluate_row({"const_ch": 10.0}, _hand_recipe(), _hand_model())
    assert ok["status"] == "insufficient"
    # 读数偏离零偏 -> 单通道自相矛盾
    bad = evaluate_row({"const_ch": 11.0}, _hand_recipe(), _hand_model())
    assert bad["status"] == "conflict"


# --------------------------------------------------------------------------- #
# 配方校验
# --------------------------------------------------------------------------- #

def test_recipe_validation_bounds_and_shapes():
    names = ["f1", "f2", "f3", "f4"]
    good = [{"name": f"c{i}", "coefficients": [1.0, 0, 0, 0], "offset": 0} for i in range(16)]
    assert len(validate_channel_specs(good, names)) == 16

    with pytest.raises(CollectorValidationError) as ei:
        validate_channel_specs(good + [{"name": "c17", "coefficients": [1, 0, 0, 0]}], names)
    assert any("上限 16" in m for m in ei.value.issues)

    with pytest.raises(CollectorValidationError) as ei:
        validate_channel_specs([
            {"name": "a", "coefficients": [1, 0, 0, 0]},
            {"name": "a", "coefficients": [0, 1, 0, 0]},
        ], names)
    assert any("通道名重复" in m for m in ei.value.issues)

    with pytest.raises(CollectorValidationError) as ei:
        validate_channel_specs([{"name": "", "coefficients": [1, 0, 0, 0]}], names)
    assert any("名称不能为空" in m for m in ei.value.issues)

    with pytest.raises(CollectorValidationError) as ei:
        validate_channel_specs([{"name": "a", "coefficients": [1, 0, 0]}], names)
    assert any("长度 4" in m for m in ei.value.issues)

    with pytest.raises(CollectorValidationError) as ei:
        validate_channel_specs([{"name": "a", "coefficients": [1, float("nan"), 0, 0]}], names)
    assert any("有限" in m for m in ei.value.issues)

    with pytest.raises(CollectorValidationError):
        validate_channel_specs([], names)


# --------------------------------------------------------------------------- #
# 隔离服务：引导、样例标定、失败不替换、快照隔离
# --------------------------------------------------------------------------- #

@pytest.fixture()
def svc():
    return CollectorService(bootstrap=True)


def test_bootstrap_registers_m1_and_demo_r1(svc):
    st = svc.state()
    assert st["active_model_id"] == "M1"
    assert st["active_recipe_id"] == "R1"
    m = svc.active_model
    assert m.dataset_key == "vibration_normal"
    assert m.feature_names == [
        "rms_velocity_mms", "peak_accel_ms2", "crest_factor", "dominant_freq_100hz"]
    assert m.intercept == pytest.approx(0.033017, abs=1e-4)
    assert len(m.weights) == 4 and all(abs(w) > 0 for w in m.weights)
    r = svc.active_recipe
    assert r.id == "R1" and len(r.channels) == 7 and r.matrix_rank == 4
    twin = [c.name for c in r.channels if c.name.endswith("_twin")]
    assert twin and svc.recipe_summary(r)["channels"][-1]["partners"] == ["ch_mix_redundant"]


def test_demo_batches_verdict_and_scores(svc):
    demo = build_demo_payloads(svc.active_model)
    jm = svc.create_job(demo["missing_batch"])
    svc.process_job(jm.id)
    assert jm.counts == {"total": 5, "scored": 4, "conflict": 0, "insufficient": 1, "error": 0}
    for i, exp in enumerate(demo["expectations"]["missing_batch"]):
        got = jm.results[i]
        assert got["status"] == exp["status"], (i, got["status"], got.get("reason"))
        if exp["score"] is not None:
            assert got["score"] == pytest.approx(exp["score"], rel=1e-12)

    jc = svc.create_job(demo["conflict_batch"])
    svc.process_job(jc.id)
    assert jc.counts == {"total": 3, "scored": 1, "conflict": 2, "insufficient": 0, "error": 0}
    assert jc.results[0]["conflict"]["suspect_channels"] == [
        "ch_mix_redundant", "ch_mix_redundant_twin"]
    assert jc.results[2]["status"] == "scored"
    assert jc.results[2]["score"] == pytest.approx(
        demo["expectations"]["conflict_batch"][2]["score"], rel=1e-12)
    json.dumps(svc.job_detail(jm, include_rows=True), allow_nan=False)


def test_failed_recipe_keeps_active_and_records_attempt(svc):
    before = svc.active_recipe_id
    bad = {"name": "坏配方", "channels": [{"name": "a", "coefficients": [1, 0, 0], "offset": 0}]}
    with pytest.raises(CollectorValidationError):
        svc.submit_recipe(bad)
    assert svc.active_recipe_id == before
    assert svc.failed_attempts[-1]["active_recipe_id"] == before
    assert svc.failed_attempts[-1]["issues"]


def test_successful_recipe_versions_and_dedup(svc):
    payload = {
        "name": "新配方 B",
        "channels": [
            {"name": "c1", "coefficients": [1, 0, 0, 0], "offset": 0},
            {"name": "c2", "coefficients": [0, 1, 0, 0], "offset": 0},
            {"name": "c3", "coefficients": [0, 0, 1, 0], "offset": 0},
            {"name": "c4", "coefficients": [0, 0, 0, 1], "offset": 0},
        ],
    }
    recipe, created = svc.submit_recipe(payload)
    assert created is True and recipe.id == "R2"
    assert svc.active_recipe_id == "R2"
    # 完全相同的内容再次提交 -> 复用 R2，不产生 R3
    recipe2, created2 = svc.submit_recipe(dict(payload))
    assert created2 is False and recipe2.id == "R2"
    # 改一个系数 -> 新版本 R3 并激活
    payload["channels"][0]["coefficients"] = [2, 0, 0, 0]
    recipe3, created3 = svc.submit_recipe(payload)
    assert created3 is True and recipe3.id == "R3"
    assert svc.active_recipe_id == "R3"
    assert "R1" in svc.recipes and "R2" in svc.recipes and "R3" in svc.recipes


def test_inflight_batch_keeps_original_recipe_after_change(svc):
    """接单快照：旧批次在配方更换后仍按 R1 组合算完；新批次用 R2。"""
    demo = build_demo_payloads(svc.active_model)
    old_job = svc.create_job(demo["missing_batch"])  # 已接单，尚未处理
    assert old_job.recipe.id == "R1" and old_job.model.id == "M1"

    new_payload = {
        "name": "更换后的配方",
        "channels": [
            {"name": n, "coefficients": [3 if j == i else 0 for j in range(4)], "offset": 0.5}
            for i, n in enumerate(["ch_rms_velocity", "ch_peak_accel",
                                   "ch_crest_factor", "ch_dominant_freq"])
        ] + [
            {"name": "ch_model_score_probe", "coefficients": [9, 9, 9, 9], "offset": 1.0},
            {"name": "ch_mix_redundant", "coefficients": [1, 1, 1, 1], "offset": 0.0},
            {"name": "ch_mix_redundant_twin", "coefficients": [1, 1, 1, 1], "offset": 0.0},
        ],
    }
    new_recipe, _ = svc.submit_recipe(new_payload)
    assert new_recipe.id == "R2" and svc.active_recipe_id == "R2"

    svc.process_job(old_job.id)
    assert old_job.status == "done"
    assert old_job.recipe.id == "R1" and old_job.model.id == "M1"
    for i, exp in enumerate(demo["expectations"]["missing_batch"]):
        assert old_job.results[i]["status"] == exp["status"]
        if exp["score"] is not None:
            assert old_job.results[i]["score"] == pytest.approx(exp["score"], rel=1e-12)

    new_job = svc.create_job(demo["missing_batch"])
    assert new_job.recipe.id == "R2"
    svc.process_job(new_job.id)
    assert new_job.status == "done"
    assert sum(new_job.counts[k] for k in ("scored", "conflict", "insufficient", "error")) == 5


def test_retrain_registers_new_model_version(svc):
    from app.engine import run_training
    from app.samples import get_dataset

    before = svc.active_model.id
    rep = run_training(get_dataset("vibration_normal"), batch_size=8,
                      learning_rate=3e-5, momentum=0.9)
    m = svc.register_from_report(get_dataset("vibration_normal"), rep, source="api-train")
    assert m.id == "M2" and svc.active_model_id == "M2" and m.id != before
    assert m.weights == [round(v, 12) for v in rep["final_state"]["weights"][:4]] or \
        m.weights == pytest.approx(rep["final_state"]["weights"][:4])
    assert m.intercept == pytest.approx(rep["final_state"]["weights"][4])


def test_large_batch_thousands_of_rows(svc):
    import numpy as np
    demo = build_demo_payloads(svc.active_model)
    specs = demo["recipe"]["channels"]
    rng = np.random.default_rng(7)
    rows = []
    names = [c["name"] for c in specs]
    for i in range(3000):
        x = rng.uniform(0.5, 12.0, size=4)
        readings = {}
        for sp in specs:
            a = np.asarray(sp["coefficients"], dtype=float)
            readings[sp["name"]] = float(a @ x + sp.get("offset", 0.0))
        # 每行随机缺 0..5 个通道
        keep = rng.choice(names, size=int(rng.integers(1, len(names) + 1)), replace=False)
        rows.append({"row_id": f"big-{i}", "readings": {n: readings[n] for n in keep}})
    t0 = time.time()
    job = svc.create_job({"batch_name": "3000 行压力", "rows": rows})
    svc.process_job(job.id)
    elapsed = time.time() - t0
    assert job.status == "done"
    assert job.counts["total"] == 3000
    assert sum(job.counts[k] for k in ("scored", "conflict", "insufficient", "error")) == 3000
    assert job.counts["error"] == 0
    # 所有读数都由同一真值 x 正算、仅做缺测掩码 -> 不应出现冲突；
    # 含探针通道或四路直测齐全的行占多数，这些行预测恒定可出分。
    assert job.counts["conflict"] == 0
    assert job.counts["scored"] >= 1500, job.counts
    assert elapsed < 15, f"3000 行处理耗时 {elapsed:.2f}s 过长"
    csv_text = svc.export_csv(job)
    assert "row_index,row_id,status,score" in csv_text and csv_text.count("\n") > 3000


# --------------------------------------------------------------------------- #
# HTTP API（全局单例 + 真实路由 + 后台线程）
# --------------------------------------------------------------------------- #

@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def _wait_batch(client: TestClient, bid: str, timeout: float = 20.0) -> dict:
    deadline = time.time() + timeout
    last = {}
    while time.time() < deadline:
        r = client.get(f"/api/collector/batches/{bid}")
        assert r.status_code == 200, r.text
        last = r.json()
        if last["status"] in ("done", "failed"):
            return last
        time.sleep(0.05)
    raise AssertionError(f"批次 {bid} 未在 {timeout}s 内完成: {last}")


def test_collector_state_and_page_assets(client):
    r = client.get("/api/collector/state")
    assert r.status_code == 200
    st = r.json()
    assert st["active_model_id"] and st["active_recipe_id"]
    assert st["limits"]["max_channels"] == 16
    assert "conflict" in st["rules"] and "insufficient" in st["rules"]
    assert len(st["active_model"]["feature_names"]) == 4
    # 网页与新脚本已挂载
    page = client.get("/")
    assert page.status_code == 200 and 'id="collectorWorkbench"' in page.text
    js = client.get("/static/collector.js")
    assert js.status_code == 200 and "cwSubmitBatch" in js.text and "/api/collector" in js.text
    css = client.get("/static/styles.css")
    assert css.status_code == 200 and "cw-row-conflict" in css.text


def test_api_recipe_lifecycle_and_failure_keeps_active(client):
    st0 = client.get("/api/collector/state").json()
    active_before = st0["active_recipe_id"]
    demo = client.get("/api/collector/demo").json()

    # 语义校验失败（系数长度不对）-> 422 且原配方仍生效
    bad = {"name": "坏", "channels": [{"name": "a", "coefficients": [1, 0, 0]}]}
    r = client.post("/api/collector/recipes", json=bad)
    assert r.status_code == 422 and isinstance(r.json()["detail"], list)
    st1 = client.get("/api/collector/state").json()
    assert st1["active_recipe_id"] == active_before

    # 17 路 -> Pydantic 422
    r17 = client.post("/api/collector/recipes", json={
        "channels": [{"name": f"c{i}", "coefficients": [1, 0, 0, 0]} for i in range(17)]})
    assert r17.status_code == 422

    # 仅校验端点不生效
    rv = client.post("/api/collector/recipes/validate", json=demo["recipe"])
    assert rv.status_code == 200 and rv.json()["valid"] is True
    assert rv.json()["analysis"]["matrix_rank"] == 4

    # 正式提交示例配方 -> 201 并成为生效配方
    rs = client.post("/api/collector/recipes", json=demo["recipe"])
    assert rs.status_code == 201, rs.text
    recipe_id = rs.json()["recipe"]["recipe_id"]
    assert rs.json()["active_recipe_id"] == recipe_id
    assert rs.json()["analysis"]["redundant_channels"][-1]["partners"] == ["ch_mix_redundant"]
    st2 = client.get("/api/collector/state").json()
    assert st2["active_recipe_id"] == recipe_id
    # 失败尝试已记录
    assert any(a["issues"] for a in st2["failed_attempts"])


def test_api_demo_batches_poll_rows_filter_and_export(client):
    demo = client.get("/api/collector/demo").json()
    state = client.get("/api/collector/state").json()
    model_id = state["active_model_id"]
    recipe_id = state["active_recipe_id"]

    # 缺测样例批次
    r = client.post("/api/collector/batches", json=demo["missing_batch"])
    assert r.status_code == 202, r.text
    acc = r.json()
    bid_m = acc["batch_id"]
    assert acc["model_id"] == model_id and acc["recipe_id"] == recipe_id
    done = _wait_batch(client, bid_m)
    assert done["status"] == "done"
    assert done["counts"] == {"total": 5, "scored": 4, "conflict": 0, "insufficient": 1, "error": 0}

    rows = client.get(f"/api/collector/batches/{bid_m}/rows?status=scored&limit=100").json()
    assert rows["filtered_total"] == 4
    for exp in demo["expectations"]["missing_batch"]:
        if exp["status"] != "scored":
            continue
        match = next(x for x in rows["rows"] if x["row_id"] == exp["row_id"])
        assert match["score"] == pytest.approx(exp["score"], rel=1e-12)

    ins = client.get(f"/api/collector/batches/{bid_m}/rows?status=insufficient").json()
    assert ins["filtered_total"] == 1 and ins["rows"][0]["row_id"] == "miss-04-only-two-direct"

    # 冲突样例批次
    r = client.post("/api/collector/batches", json=demo["conflict_batch"])
    bid_c = r.json()["batch_id"]
    done_c = _wait_batch(client, bid_c)
    assert done_c["counts"]["conflict"] == 2 and done_c["counts"]["scored"] == 1
    conf = client.get(f"/api/collector/batches/{bid_c}/rows?status=conflict").json()
    assert conf["filtered_total"] == 2
    first_conflict = next(x for x in conf["rows"] if x["row_id"] == "conf-01-twin-disagree")
    assert first_conflict["conflict"]["suspect_channels"] == [
        "ch_mix_redundant", "ch_mix_redundant_twin"]

    # 分页参数与全量
    page = client.get(f"/api/collector/batches/{bid_c}/rows?limit=1&offset=0").json()
    assert page["rows"] and page["limit"] == 1 and page["total_rows"] == 3

    # CSV / JSON 导出
    csv_r = client.get(f"/api/collector/batches/{bid_c}/export?format=csv")
    assert csv_r.status_code == 200 and "text/csv" in csv_r.headers["content-type"]
    assert "conf-01-twin-disagree" in csv_r.text and csv_r.text.startswith("\ufeff")
    js_r = client.get(f"/api/collector/batches/{bid_c}/export?format=json")
    assert js_r.status_code == 200
    exported = js_r.json()
    assert exported["batch_id"] == bid_c and len(exported["rows"]) == 3
    json.dumps(exported, allow_nan=False)

    # 列表与 404
    lst = client.get("/api/collector/batches").json()["batches"]
    assert any(b["batch_id"] == bid_m for b in lst)
    assert client.get("/api/collector/batches/B-does-not-exist").status_code == 404
    assert client.get("/api/collector/batches/B-does-not-exist/rows").status_code == 404


def test_api_unknown_channel_rejected_at_acceptance(client):
    r = client.post("/api/collector/batches", json={"rows": [{"readings": {"ghost_ch": 1}}]})
    assert r.status_code == 400 and "ghost_ch" in r.json()["detail"]


def test_api_evaluate_endpoint(client):
    st = client.get("/api/collector/state").json()
    m = st["active_model"]
    # 用当前模型权重构造探针读数（offset 0.75）
    probe_value = float(sum(w * x for w, x in zip(m["weights"], [9.669, 5.933, 2.397, 3.204])) + 0.75)
    r = client.post("/api/collector/evaluate", json={"readings": {"ch_model_score_probe": probe_value}})
    assert r.status_code == 200, r.text
    row = r.json()["row"]
    assert row["status"] == "scored"
    expected = sum(w * x for w, x in zip(m["weights"], [9.669, 5.933, 2.397, 3.204])) + m["intercept"]
    assert row["score"] == pytest.approx(expected, rel=1e-10)
    # 显式指定不存在的版本 -> 404
    r404 = client.post("/api/collector/evaluate", json={"readings": {}, "model_id": "M9999"})
    assert r404.status_code == 404


def test_api_retrain_creates_model_and_old_batch_keeps_stamp(client):
    before = client.get("/api/collector/state").json()
    old_model = before["active_model_id"]
    # 先接一个批次并完成，记录其锁定编号
    demo = client.get("/api/collector/demo").json()
    bid = client.post("/api/collector/batches", json=demo["missing_batch"]).json()["batch_id"]
    _wait_batch(client, bid)
    stamped = client.get(f"/api/collector/batches/{bid}").json()
    assert stamped["model_id"] == old_model

    # 通过既有训练端点重训常规工况（默认参数，确定性权重但生成新版本号）
    tr = client.post("/api/train", json={
        "dataset_key": "vibration_normal", "batch_size": 8,
        "learning_rate": 0.00003, "momentum": 0.9})
    assert tr.status_code == 200 and tr.json()["status"] == "completed"

    after = client.get("/api/collector/state").json()
    assert after["active_model_id"] != old_model
    # 旧批次仍是接单时的模型编号与配方编号
    again = client.get(f"/api/collector/batches/{bid}").json()
    assert again["model_id"] == old_model
    assert again["recipe_id"] == stamped["recipe_id"]


def test_api_large_batch_1500_rows(client):
    demo = client.get("/api/collector/demo").json()
    names = [c["name"] for c in demo["recipe"]["channels"]]
    rows = []
    for i in range(1500):
        readings = {n: (i % 17) * 0.13 + (j % 5) * 0.7 for j, n in enumerate(names)}
        rows.append({"row_id": f"api-big-{i}", "readings": readings})
    r = client.post("/api/collector/batches", json={"batch_name": "API 1500 行", "rows": rows})
    assert r.status_code == 202, r.text
    done = _wait_batch(client, r.json()["batch_id"], timeout=30)
    assert done["status"] == "done" and done["counts"]["total"] == 1500
    assert done["counts"]["error"] == 0
