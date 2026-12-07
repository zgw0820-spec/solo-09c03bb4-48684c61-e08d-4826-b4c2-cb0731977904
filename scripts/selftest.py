#!/usr/bin/env python3
"""交付前端到端自测：

1. 引擎关键断言（溢出定位 / 最小组合 / 重放 / 常规收敛）；
2. 以与 Docker CMD 相同的方式启动 `uvicorn app.main:app`（127.0.0.1:8011）；
3. 用标准库 urllib 走真实 HTTP 核验页面、静态资源与全部 API（含 422 校验）。

用法：
    python3 scripts/selftest.py
退出码 0 表示全部通过。
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.engine import run_replay, run_training  # noqa: E402
from app.samples import get_dataset  # noqa: E402
from app.collector import (  # noqa: E402
    CollectorService,
    CollectorValidationError,
    build_demo_payloads,
)

PORT = int(os.environ.get("SELFTEST_PORT", "8011"))
BASE = f"http://127.0.0.1:{PORT}"

CHECKS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    CHECKS.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))


def http(method: str, path: str, payload: dict | None = None, timeout: int = 10):
    url = BASE + path
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8")
            return resp.status, body
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8")


def wait_for_health(proc: subprocess.Popen, deadline: float = 40.0) -> bool:
    start = time.time()
    while time.time() - start < deadline:
        if proc.poll() is not None:
            return False
        try:
            status, _ = http("GET", "/api/health", timeout=3)
            if status == 200:
                return True
        except Exception:  # noqa: BLE001
            pass
        time.sleep(0.5)
    return False


def engine_checks() -> None:
    print("\n=== 1. 引擎层关键断言 ===")
    ov = get_dataset("fp16_overflow_repro")
    rep = run_training(ov, batch_size=8, learning_rate=3e-5, momentum=0.9)
    f = rep["failure"]
    check("溢出样例 bs=8 状态为 overflow", rep["status"] == "overflow")
    check("首次溢出在第 5 步 / 样本 #5",
          f["overflow_step"] == 5 and f["overflow_sample_id"] == 5,
          f"step={f['overflow_step']} sample=#{f['overflow_sample_id']}")
    check("溢出分量为 impact_energy_index = -∞",
          f["overflow_components"][0]["name"] == "impact_energy_index"
          and f["overflow_components"][0]["kind"] == "negative_inf")
    mn = f["minimal"]
    check("最小组合为 4 条且字典序最小是 [1,2,3,5]",
          mn["minimal_size"] == 4 and mn["primary"]["sample_ids"] == [1, 2, 3, 5],
          str(mn["primary"]["sample_ids"]))
    check("批前权重/动量保留为零，最终状态无成功批次",
          f["state_before"]["weights"] == [0.0] * 4
          and rep["final_state"]["last_successful_batch_number"] is None)

    w0 = f["state_before"]["weights"]
    rmin = run_replay(ov, [1, 2, 3, 5], w0, f["state_before"]["momentum"])
    check("引擎重放最小组合复现溢出（第 4 步）",
          rmin["reproduced_overflow"] and rmin["first_overflow"]["step"] == 4)
    rp = run_replay(ov, [1, 2, 3, 4], w0)
    check("对照前缀 #1-#4 不溢出（终值 -64000）",
          (not rp["reproduced_overflow"]) and rp["final_acc"][0] == -64000.0)

    nm = get_dataset("vibration_normal")
    rn = run_training(nm, batch_size=8, learning_rate=3e-5, momentum=0.9)
    full = [c["loss_full_after"] for c in rn["loss_curve"]]
    monotone = all(a > b for a, b in zip(full, full[1:]))
    check("常规样本完成且全量 SSE 单调下降",
          rn["status"] == "completed" and monotone
          and full[-1] < rn["initial_loss_full"] * 0.3,
          f"{rn['initial_loss_full']:.0f} -> {full[-1]:.0f}")

    json.dumps(rep, allow_nan=False)
    check("训练报告可严格 JSON 序列化（无 NaN/Infinity）", True)


def http_checks() -> None:
    print("\n=== 2. 真实 HTTP 服务核验（uvicorn app.main:app） ===")
    status, body = http("GET", "/api/health")
    check("GET /api/health -> 200", status == 200, body[:120])

    status, body = http("GET", "/")
    check("GET / 返回网页且含标题", status == 200 and "float16 梯度溢出复现台" in body)

    status, body = http("GET", "/static/app.js")
    check("GET /static/app.js -> 200 且含重放逻辑",
          status == 200 and "runReplay" in body and "/api/replay" in body)

    status, body = http("GET", "/static/styles.css")
    check("GET /static/styles.css -> 200", status == 200 and "status-overflow" in body)

    status, body = http("GET", "/api/datasets")
    keys = [d["key"] for d in json.loads(body)["datasets"]]
    check("GET /api/datasets 含两个内置集",
          status == 200 and keys == ["vibration_normal", "fp16_overflow_repro"], str(keys))

    status, body = http("POST", "/api/train", {
        "dataset_key": "fp16_overflow_repro", "batch_size": 8,
        "learning_rate": 0.00003, "momentum": 0.9})
    rep = json.loads(body) if status == 200 else {}
    check("POST /api/train 溢出夹具 bs=8 -> 200 且答案 [1,2,3,5]",
          status == 200
          and rep.get("failure", {}).get("minimal", {}).get("primary", {}).get("sample_ids") == [1, 2, 3, 5],
          f"http={status}")

    sb = rep.get("failure", {}).get("state_before", {})
    status, body = http("POST", "/api/replay", {
        "dataset_key": "fp16_overflow_repro",
        "sample_ids": [1, 2, 3, 5],
        "weights_before": sb.get("weights", [0.0] * 4),
        "momentum_before": sb.get("momentum", [0.0] * 4)})
    rr = json.loads(body) if status == 200 else {}
    check("POST /api/replay 最小组合 -> 复现",
          status == 200 and rr.get("reproduced_overflow") is True,
          f"http={status} step={rr.get('first_overflow', {}).get('step')}")

    status, _ = http("POST", "/api/train",
                      {"dataset_key": "fp16_overflow_repro", "batch_size": 9})
    check("batch_size=9 被 Pydantic 拒绝 -> 422", status == 422, f"http={status}")

    status, _ = http("POST", "/api/train",
                      {"dataset_key": "nope", "batch_size": 8})
    check("未知样本集 -> 404", status == 404, f"http={status}")

    status, body = http("POST", "/api/train", {
        "dataset_key": "vibration_normal", "batch_size": 8})
    rn = json.loads(body) if status == 200 else {}
    check("常规集默认参数训练完成 -> 200",
          status == 200 and rn.get("status") == "completed", f"http={status}")


def collector_engine_checks() -> None:
    print("\n=== 1b. 换采集器引擎层断言（隔离服务实例） ===")
    svc = CollectorService(bootstrap=True)
    st = svc.state()
    check("引导即登记 M1 模型与 R1 示例配方（7 通道 / 秩 4）",
          st["active_model_id"] == "M1" and st["active_recipe_id"] == "R1"
          and len(svc.active_recipe.channels) == 7 and svc.active_recipe.matrix_rank == 4,
          f"{st['active_model_id']}/{st['active_recipe_id']}")
    twin = [c for c in svc.recipe_summary(svc.active_recipe)["channels"]
            if c["name"] == "ch_mix_redundant_twin"][0]
    check("冗余孪生通道被识别为成比例通道对",
          twin["redundant"] is True and twin["partners"] == ["ch_mix_redundant"])

    demo = build_demo_payloads(svc.active_model)
    jm = svc.create_job(demo["missing_batch"])
    svc.process_job(jm.id)
    check("缺测样例批：4 出分 + 1 信息不足，得分与标定一致",
          jm.counts == {"total": 5, "scored": 4, "conflict": 0, "insufficient": 1, "error": 0}
          and all(jm.results[i]["status"] == e["status"]
                  and (e["score"] is None or abs(jm.results[i]["score"] - e["score"]) < 1e-9)
                  for i, e in enumerate(demo["expectations"]["missing_batch"])),
          str(jm.counts))

    jc = svc.create_job(demo["conflict_batch"])
    svc.process_job(jc.id)
    check("冲突样例批：2 冲突 + 1 相容对照，首行定位孪生通道",
          jc.counts["conflict"] == 2 and jc.counts["scored"] == 1
          and jc.results[0]["conflict"]["suspect_channels"]
          == ["ch_mix_redundant", "ch_mix_redundant_twin"],
          str(jc.counts))

    before = svc.active_recipe_id
    try:
        svc.submit_recipe({"channels": [{"name": "bad", "coefficients": [1, 0, 0]}]})
        check("非法配方抛错且原配方继续生效", False, "未抛异常")
    except CollectorValidationError:
        check("非法配方抛错且原配方继续生效", svc.active_recipe_id == before
              and bool(svc.failed_attempts))

    old_job = svc.create_job(demo["missing_batch"])
    svc.submit_recipe({"name": "变更配方", "channels": [
        {"name": n, "coefficients": [3 if j == i else 0 for j in range(4)], "offset": 0.5}
        for i, n in enumerate(["ch_rms_velocity", "ch_peak_accel",
                               "ch_crest_factor", "ch_dominant_freq"])
    ] + [
        {"name": "ch_model_score_probe", "coefficients": [9, 9, 9, 9], "offset": 1},
        {"name": "ch_mix_redundant", "coefficients": [1, 1, 1, 1]},
        {"name": "ch_mix_redundant_twin", "coefficients": [1, 1, 1, 1]},
    ]})
    svc.process_job(old_job.id)
    check("快照隔离：换配方后旧批次仍按 R1/M1 算完且答案不变",
          old_job.recipe.id == "R1" and old_job.model.id == "M1"
          and old_job.counts["scored"] == 4
          and abs(old_job.results[0]["score"]
                  - demo["expectations"]["missing_batch"][0]["score"]) < 1e-9)


def _wait_collector_batch(bid: str, timeout: float = 20.0) -> dict:
    start = time.time()
    while time.time() - start < timeout:
        status, body = http("GET", f"/api/collector/batches/{bid}", timeout=5)
        if status == 200:
            d = json.loads(body)
            if d.get("status") in ("done", "failed"):
                return d
        time.sleep(0.1)
    raise RuntimeError(f"collector batch {bid} not finished")


def collector_http_checks() -> None:
    print("\n=== 2b. 换采集器真实 HTTP 核验 ===")
    status, body = http("GET", "/api/collector/state")
    st = json.loads(body) if status == 200 else {}
    check("GET /api/collector/state -> 200 且含 M#/R# 与 16 路上限",
          status == 200 and bool(st.get("active_model_id")) and bool(st.get("active_recipe_id"))
          and st.get("limits", {}).get("max_channels") == 16,
          f"http={status} {st.get('active_model_id')}/{st.get('active_recipe_id')}")

    status, page = http("GET", "/")
    check("网页含采集器工作台区块", status == 200 and 'id="collectorWorkbench"' in page)
    status, js = http("GET", "/static/collector.js")
    check("GET /static/collector.js -> 200 且含提交逻辑",
          status == 200 and "cwSubmitBatch" in js and "/api/collector" in js)
    status, css = http("GET", "/static/styles.css")
    check("样式含采集器行状态类 cw-row-conflict", status == 200 and "cw-row-conflict" in css)

    status, body = http("GET", "/api/collector/demo")
    demo = json.loads(body) if status == 200 else {}
    check("GET /api/collector/demo -> 200 且含两批样例",
          status == 200 and len(demo.get("recipe", {}).get("channels", [])) == 7
          and len(demo.get("missing_batch", {}).get("rows", [])) == 5
          and len(demo.get("conflict_batch", {}).get("rows", [])) == 3,
          f"model={demo.get('model_id')}")

    status, body = http("POST", "/api/collector/recipes", demo.get("recipe", {}))
    rr = json.loads(body) if status == 201 else {}
    recipe_id = rr.get("recipe", {}).get("recipe_id")
    check("POST /api/collector/recipes 示例配方 -> 201 并成为生效配方",
          status == 201 and bool(recipe_id) and rr.get("active_recipe_id") == recipe_id,
          f"http={status} rid={recipe_id}")

    status, body = http("POST", "/api/collector/recipes/validate", demo.get("recipe", {}))
    vr = json.loads(body) if status == 200 else {}
    check("POST /recipes/validate 仅校验 -> 200 秩 4 且识别孪生冗余",
          status == 200 and vr.get("analysis", {}).get("matrix_rank") == 4
          and any(x["name"] == "ch_mix_redundant_twin" and x["partners"] == ["ch_mix_redundant"]
                  for x in vr.get("analysis", {}).get("redundant_channels", [])),
          f"http={status}")

    status, body = http("POST", "/api/collector/recipes",
                        {"name": "坏配方", "channels": [{"name": "x", "coefficients": [1, 0, 0]}]})
    check("系数长度错误配方 -> 422（原配方继续生效）", status == 422)
    status, body = http("GET", "/api/collector/state")
    st2 = json.loads(body)
    check("校验失败后 active_recipe_id 不变且失败留痕",
          st2.get("active_recipe_id") == recipe_id and bool(st2.get("failed_attempts")),
          f"active={st2.get('active_recipe_id')}")

    status, body = http("POST", "/api/collector/recipes",
                        {"channels": [{"name": f"c{i}", "coefficients": [1, 0, 0, 0]} for i in range(17)]})
    check("17 路配方 -> 422（最多 16 路）", status == 422, f"http={status}")

    status, body = http("POST", "/api/collector/batches", demo.get("missing_batch", {}))
    acc = json.loads(body) if status == 202 else {}
    bid_m = acc.get("batch_id")
    check("POST /batches 缺测样例 -> 202 且接单锁定 M#/R#",
          status == 202 and bool(bid_m) and acc.get("recipe_id") == recipe_id
          and bool(acc.get("model_id")), f"{bid_m} {acc.get('model_id')}/{acc.get('recipe_id')}")
    dm = _wait_collector_batch(bid_m)
    check("缺测批处理完成：4 出分 / 1 信息不足",
          dm.get("status") == "done" and dm.get("counts") ==
          {"total": 5, "scored": 4, "conflict": 0, "insufficient": 1, "error": 0},
          str(dm.get("counts")))
    status, body = http("GET", f"/api/collector/batches/{bid_m}/rows?status=scored&limit=100")
    srows = json.loads(body) if status == 200 else {}
    score_ok = True
    for exp in demo.get("expectations", {}).get("missing_batch", []):
        if exp["status"] != "scored":
            continue
        hit = next((r for r in srows.get("rows", []) if r.get("row_id") == exp["row_id"]), None)
        if not hit or abs(hit["score"] - exp["score"]) > 1e-9:
            score_ok = False
    check("缺测出分行得分与按真实权重的标定值一致", score_ok and srows.get("filtered_total") == 4)

    status, body = http("POST", "/api/collector/batches", demo.get("conflict_batch", {}))
    bid_c = json.loads(body).get("batch_id") if status == 202 else None
    dc = _wait_collector_batch(bid_c)
    check("冲突批处理完成：2 冲突 / 1 出分",
          dc.get("counts", {}).get("conflict") == 2 and dc.get("counts", {}).get("scored") == 1,
          str(dc.get("counts")))
    status, body = http("GET", f"/api/collector/batches/{bid_c}/rows?status=conflict")
    crows = json.loads(body)
    c0 = crows["rows"][0]
    check("冲突行定位到冗余孪生通道对",
          crows.get("filtered_total") == 2
          and c0.get("conflict", {}).get("suspect_channels")
          == ["ch_mix_redundant", "ch_mix_redundant_twin"])

    status, _ = http("GET", f"/api/collector/batches/{bid_c}/export?format=csv")
    check("批次 CSV 导出 -> 200", status == 200, f"http={status}")
    status, body = http("POST", "/api/collector/batches",
                        {"rows": [{"readings": {"ghost_channel": 1}}]})
    check("未知通道名批次 -> 400", status == 400 and "ghost_channel" in body)

    # 重训联动：新模型版本激活，旧批次保留原编号。
    old_model = dm.get("model_id")
    status, body = http("POST", "/api/train", {
        "dataset_key": "vibration_normal", "batch_size": 8,
        "learning_rate": 0.00003, "momentum": 0.9})
    tr = json.loads(body) if status == 200 else {}
    check("采集器流程中重训常规集 -> 200 completed",
          status == 200 and tr.get("status") == "completed")
    status, body = http("GET", "/api/collector/state")
    st3 = json.loads(body)
    check("重训后激活新模型编号，旧批次仍锁定旧 M#/R#",
          st3.get("active_model_id") != old_model
          and dm.get("model_id") == old_model and dm.get("recipe_id") == recipe_id,
          f"old={old_model} new={st3.get('active_model_id')}")


def main() -> int:
    engine_checks()
    collector_engine_checks()

    print(f"\n=== 3. 启动 uvicorn（端口 {PORT}） ===")
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app.main:app",
         "--host", "127.0.0.1", "--port", str(PORT)],
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        if not wait_for_health(proc):
            out = proc.stdout.read(2000) if proc.stdout else ""
            check("uvicorn 健康检查通过", False, "服务未在 40s 内就绪\n" + out)
            _summary()
            return 1
        check("uvicorn 已启动并通过 /api/health 轮询", True)
        http_checks()
        collector_http_checks()
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

    return _summary()


def _summary() -> int:
    total = len(CHECKS)
    passed = sum(1 for _, ok, _ in CHECKS if ok)
    print(f"\n{'='*60}\n自测结果：{passed}/{total} 项通过")
    if passed != total:
        print("失败项：")
        for name, ok, detail in CHECKS:
            if not ok:
                print(f"  - {name} {detail}")
        return 1
    print("全部自测通过 ✅")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
