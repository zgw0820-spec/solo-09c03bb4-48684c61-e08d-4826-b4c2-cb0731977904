# 设备振动模型工作台 · float16 溢出复现 + 换采集器配方沿用出分

> 本项目在原有「设备振动线性回归 float16 梯度溢出复现台」之上，新增**换采集器验证**能力：
> 常规工况训练成功后，维护员在网页填写新采集器的**通道配方**（每路通道 = 原传感器特征的
> 线性组合 + 零偏，最多 16 路），按通道名连续提交可缺测、每批数千行的读数；
> 服务端逐行判定 **冲突 / 可出分 / 信息不足**，出分时严格沿用训练得到的权重与截距。
> 每个批次在**接单时刻**锁定当时的模型编号 `M#` 与生效配方编号 `R#`，
> 更换配方或重训都不影响在途/已接批次；新配方校验失败时原配方继续生效。
>
> 技术栈不变：FastAPI + 原生 HTML/CSS/JS（**无外部 CDN、无构建步骤**）+ NumPy(CPU/SVD)，
> Docker Compose 一键启动，浏览器打开 http://localhost:8000 。

---

## 1. 需求对照（本次任务逐条落地）

| # | 任务要求 | 实现位置 | 验证 |
|---|---------|---------|------|
| 1 | 常规工况训练成功后评估换采集器能否沿用模型 | 训练 `vibration_normal` 完成即登记不可变模型版本 `M#`（4 个物理特征权重 + bias 列权重作截距）；工作台①展示当前模型 | pytest `test_api_retrain_creates_model...`、selftest 2b |
| 2 | 网页填写新采集器通道配方，每路=原传感器特征线性组合+零偏，最多 16 路 | `static/index.html` 工作台② + `static/collector.js` 动态配方表单（每路 4 个系数 + 零偏，增删通道，16 路上限）；`app/collector.py::validate_channel_specs` | jsdom 增删/上限；pytest 校验用例 |
| 3 | 按通道名连续提交多批读数，每批数千行，各行可缺不同通道 | `POST /api/collector/batches`（202 异步后台线程）；`rows[].readings` 按通道名给值，缺键或 `null` 即缺测；单批上限 20000 行；批次历史列表可连续提交 | 3000 行 0.63s / 10000 行 2.16s 实测；pytest 大批次 |
| 4 | 一行已报读数互相矛盾 → 标为冲突 | 行约束 `A_obs·x = c_obs−d_obs` 做 SVD 左零空间一致性检验；无解即 `conflict`，并定位嫌疑通道（冗余比例对 / 留一法） | 冲突样例 2/3 行；pytest 孪生矛盾 |
| 5 | 读数相容时，只有所有符合已报读数的原特征得到同一预测值才出分，否则提示信息不足 | 检验模型权重 `w` 是否落在 `A_obs` 行空间（`w` 与右零空间正交）；恒定则 `score=w·x_rep+b0`，否则 `insufficient` 不出分并说明未覆盖方向 | 探针单通道出分、两直测通道不足等 7 条手算用例 |
| 6 | 每批标明接单时的模型和生效配方编号；换配方/重训后在途批次仍用原组合算完 | `BatchJob` 在 `create_job` 时快照 `model`/`recipe` 不可变对象与 `M#/R#`；后台线程用快照计算；路由/列表/结果/导出全程回显编号 | 隔离服务快照测试 + HTTP 重训联动测试 + E2E |
| 7 | 新配方校验失败时原配方继续生效 | 校验先于注册；失败抛 `CollectorValidationError`→422 且不移动 `active_recipe_id`，失败尝试留痕；前端红色提示并刷新确认 | pytest 服务层+API；selftest；jsdom 空名拦截 |
| 8 | Docker Compose 启动 | 沿用 `Dockerfile`（python:3.11-slim、非 root、HEALTHCHECK）+ `docker-compose.yml`（8000 端口、健康检查、restart）；新模块在 `app/`、新脚本在 `static/`，均被现有 `COPY` 覆盖 | Compose YAML 解析、Dockerfile 路径核对、同 CMD 本机真实运行 |
| 9 | 网页附「缺测仍可出分」和「冗余通道冲突」样例 | 工作台三个样例按钮 + 「一键运行内置样例」；`GET /api/collector/demo` 按当前模型真实权重生成配方与两批数据；页面内嵌规则说明 | jsdom 42/42；selftest；curl E2E |
| 10 | 交付前核对实际改动并自测，写明改了什么/结果/待完成 | 新增 22 项 pytest、扩展 selftest 至 45/45、jsdom 42/42、真实 HTTP E2E；本 README 第 9–11 节 | 见第 9 节 |

原有 float16 溢出复现台的全部功能与 18 项旧测试**保持不变且全部通过**（见第 6 节）。

---

## 2. 判定语义与数学（换采集器核心）

### 2.1 模型与特征空间

内置常规数据集 `vibration_normal` 的训练特征列为

```
[rms_velocity_mms, peak_accel_ms2, crest_factor, dominant_freq_100hz, bias(=1)]
```

默认超参（`lr=3e-5, momentum=0.9, batch_size=8`）确定性训练 6 批完成后，
登记为引导模型 **M1**（每次服务启动用同一配置重跑，权重确定）：

| 原传感器特征 | 训练权重 w |
|---|---|
| rms_velocity_mms | 0.227283 |
| peak_accel_ms2 | 0.305270 |
| crest_factor | 0.141481 |
| dominant_freq_100hz | 0.077672 |
| **截距 b0（bias 列权重）** | **0.033017** |

模型出分公式为 `ŷ = w·x + b0`。采集器配方只针对前 4 个**物理原特征** `x∈R⁴`；
bias 列权重自动作为截距 `b0`。每次通过 `/api/train` 成功训练 `vibration_normal`
（或点工作台①的重训按钮）都会登记一个新的不可变模型版本 `M2、M3…` 并激活；
溢出/失败训练不登记。

### 2.2 通道配方

新采集器最多 16 路通道，每路定义为

```
c_i = A_i · x + d_i          # A_i：4 个原特征的系数；d_i：通道零偏
```

配方校验规则（`app/collector.py::validate_channel_specs`，API 层另有 Pydantic 约束）：

- 通道数 1–16；通道名非空、≤64 字符、**唯一**（通道名就是读数 JSON 的键）；
- `coefficients` 长度必须等于当前模型原特征维数（常规模型为 4），全部为有限数值；
- `offset` 必须是有限数值（缺省 0）；
- 校验通过才分配/复用 `R#` 并激活；内容与既有配方完全相同（按通道名→系数/零偏规范化比较）时复用旧编号；
- 校验失败返回 HTTP 422 与逐条中文问题，**当前生效配方不变**，失败尝试进入 `failed_attempts`。

### 2.3 单行三态判定

一行读数 `{通道名: 值}`（缺键或 `null` 表示缺测）。取该行已报通道对应的配方行，
令 `A_obs` 为这些通道的系数矩阵、`b = c_obs − d_obs`，得到线性约束

```
A_obs · x = b
```

在 float64 + SVD 下依次判定：

1. **冲突 `conflict`**：`b` 在 `A_obs` 左零空间上的投影超过尺度自适应容差
   `tol = 1e-9 + 1e-7·max(1, ‖b‖∞)`，即约束方程组无解——典型如两条系数成比例的
   冗余通道报了不一致的值。结果附带 `inconsistency`、容差、`equation_residuals`
   与 `suspect_channels`：先用**成比例通道对直接核对**定位（样例孪生对），
   对多方向集体矛盾再用**留一法**找出“删掉它系统即相容”的通道。
2. **出分 `scored`**：方程组相容，且模型权重方向完全被已报约束覆盖——
   即 `rank(A_obs)=k`（原特征唯一反演）或 `max|N·w| ≤ 1e-9+1e-7·max(1,‖w‖)`
   （`N` 为 `A_obs` 右零空间正交基；此时可行仿射空间上 `w·x+b0` 恒定）。
   用最小二乘代表解 `x_rep` 计算 `score = w·x_rep + b0`；
   即使原特征欠定（如只报 1 路“模型方向探针”），只要分数恒定就出分，
   并在结果中标注 `features_fully_determined`。
3. **信息不足 `insufficient`**：相容但 `w` 在自由方向上仍有投影，
   所有符合读数的原特征不能得到同一预测值；`score=null`，
   原因中给出秩 `rank/k`、自由维数与未覆盖的权重方向。

> 容差设计用于吸收 float64 舍入（干净正算数据残差 ~1e-14 量级），
> 同时对样例中 0.5 / 1.25 量级的人为矛盾稳定检出。

### 2.4 批次与版本快照

- `POST /api/collector/batches` 在**受理时刻**读取当前 `active_model` / `active_recipe`
  引用，写入 `BatchJob`（含 `model_id`、`recipe_id` 与完整不可变对象），
  随即返回 `202` 与批次号 `B#`；后台守护线程执行逐行判定。
- 处理函数只使用任务内快照，因此受理之后用户提交新配方（`R2…`）或重训
  （`M2…`）都不会改变该批结果；`GET /api/collector/batches/{B#}` 永远回显接单编号。
- 服务进程内保留最近 300 个批次任务与最近 20 条批次列表摘要；行结果支持
  `?status=&limit=&offset=` 分页筛选与 CSV/JSON 导出（CSV 带 UTF-8 BOM，Excel 可直接打开）。

---

## 3. 网页操作指南（Docker Compose 启动后）

1. `docker compose up --build`，浏览器打开 <http://localhost:8000>。
   页面下方新增整宽区块 **「🔌 换采集器验证」**（顶栏有锚点按钮可跳转），
   区块顶部是三步判定规则说明。
2. **① 当前生效模型**：卡片显示 `M1` 的 4 个权重、截距、训练配置与 SSE；
   点「用『常规工况』默认参数重训并启用新模型版本」会调用 `/api/train`，
   上方原训练台同步渲染完整训练报告（SSE 曲线/批次卡），采集器模型切换为新 `M#`。
   （在上方训练台选择 `vibration_normal` 点「开始训练」成功，效果相同。）
3. **② 通道配方**：表单首次加载已预填内置 7 路示例配方（即引导 `R1`）。
   可直接修改系数/零偏/通道名，用「＋ 添加通道」增路（≤16）、`✕` 删路；
   「载入内置示例配方」随时按**当前模型权重**重新标定；
   「仅校验分析」只返回矩阵秩与冗余通道对、不生效；
   「校验并生效配方」成功后显示 `R#` 与分析，失败则红色提示且原配方继续生效，
   下方「配方版本与校验失败记录」可查看全部版本与 422 原因。
4. **③ 提交读数批次**：
   - 点「📥 载入样例：缺测仍可出分」或「📥 载入样例：冗余通道冲突」把样例 JSON
     填入文本域（可编辑），再点「接单并处理批次」；
   - 或直接点「**▶ 一键运行内置样例**」：自动提交标定配方 → 依次受理两批样例 →
     轮询完成 → 打开冲突批结果表并 Toast 汇总；
   - 也可粘贴自己的 `{"rows":[{"row_id":"...","readings":{"通道名":数值,...}}]}`。
5. **批次记录与结果**：批次卡显示 `B#`、状态、接单锁定的 `M#+R#`、
   各状态行数与时间；点击任意批次查看行表，可按 全部/出分/冲突/信息不足/异常 筛选、
   翻页、下载 CSV；冲突行红底并高亮嫌疑通道，出分行显示分数与代表反演特征，
   信息不足行给出文字原因。

---

## 4. 内置样例的数值标定（页面随附，确定性可复现）

`GET /api/collector/demo` 用当前生效模型的真实权重 + 内置 `vibration_normal`
数据集前 8 行真值 `x` 正算生成，因此样例得分就是该模型在对应数据行上的预测。

**示例配方（7 路，≤16 限制内）**

| 通道名 | 系数 A（对应 4 个原特征） | 零偏 d | 作用 |
|---|---|---|---|
| `ch_rms_velocity` | `[1,0,0,0]` | 0 | 直测 x0 |
| `ch_peak_accel` | `[0,1,0,0]` | 0 | 直测 x1 |
| `ch_crest_factor` | `[0,0,1,0]` | 0 | 直测 x2 |
| `ch_dominant_freq` | `[0,0,0,1]` | 0 | 直测 x3（四路合起来列满秩） |
| `ch_model_score_probe` | **= 当前模型 w** `[0.227283,0.305270,0.141481,0.077672]` | 0.75 | 模型方向探针：单路即可确定预测 |
| `ch_mix_redundant` | `[2,1,0.5,0]` | 0.25 | 冗余混合通道 A |
| `ch_mix_redundant_twin` | `[2,1,0.5,0]` | 0.25 | 与上者**定义完全相同**的孪生通道 |

**样例批次 A「缺测仍可出分」（5 行，实测）**

| row_id | 上报通道 | 判定 | 得分（与模型预测一致） |
|---|---|---|---|
| `miss-01-probe-only`（数据行 #1） | 仅探针（其余 6 路全缺） | ✅ scored | **4.629830** |
| `miss-02-probe-plus-rms`（#2） | 探针 + rms | ✅ scored | 5.945585 |
| `miss-03-four-direct`（#3） | 四路直测（探针/混合全缺） | ✅ scored（原特征唯一反演） | 6.591081 |
| `miss-04-only-two-direct`（#4） | 仅 rms + peak | ❓ insufficient | —（w 在 x2/x3 方向有投影） |
| `miss-05-redundant-agree-plus-probe`（#5） | 两个冗余混合（一致）+ 探针 | ✅ scored | 2.994698 |

**样例批次 B「冗余通道冲突」（3 行，实测）**

| row_id | 构造 | 判定 | 定位 |
|---|---|---|---|
| `conf-01-twin-disagree`（#6） | 孪生通道之一的读数人为 +1.25 | ⚠️ conflict | `ch_mix_redundant`、`ch_mix_redundant_twin`（redundant_pair） |
| `conf-02-probe-vs-direct`（#7） | 四路直测为真，探针读数人为 −0.5 | ⚠️ conflict | 留一法定位到探针/自由维通道 |
| `conf-03-all-consistent`（#8） | 7 路全部由同一真值正算 | ✅ scored | 4.400262（对照） |

---

## 5. HTTP API 摘要

原有训练/重放接口不变：`GET /api/health`（新增 `collector` 状态块）、
`GET /api/datasets[/{key}]`、`POST /api/train`（常规集 completed 时自动登记模型版本）、
`POST /api/replay`。新增采集器接口（FastAPI 自动文档 <http://localhost:8000/docs>，
标签 `collector`）：

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/collector/state` | 工作台总览：当前模型/配方、全部版本、最近 20 批、失败记录、判定规则、上限 |
| GET | `/api/collector/demo` | 按当前模型权重标定的示例配方 + 缺测/冲突两批样例 + 期望值 |
| GET | `/api/collector/models` | 全部模型版本（含权重/截距/训练配置） |
| GET | `/api/collector/recipes` | 全部配方版本 + 最近失败尝试 |
| POST | `/api/collector/recipes` | 校验并生效配方；201 返回 `recipe`/`analysis`/`message`；失败 422（`detail` 为中文问题列表），原配方不变 |
| POST | `/api/collector/recipes/validate` | 只校验 + 秩/冗余分析，不写注册表 |
| POST | `/api/collector/evaluate` | 单行即时判定；body `{readings, model_id?, recipe_id?}`，可显式指定历史版本 |
| POST | `/api/collector/batches` | 受理批次（202）；body `{batch_name?, rows:[{row_id?, readings:{name:float\|null}}]}`；返回接单快照摘要 |
| GET | `/api/collector/batches` | 最近批次列表 |
| GET | `/api/collector/batches/{id}` | 批次状态、计数、锁定的 `model_id/recipe_id` |
| GET | `/api/collector/batches/{id}/rows` | 行结果分页：`?status=all\|scored\|conflict\|insufficient\|error&limit=100&offset=0` |
| GET | `/api/collector/batches/{id}/export` | `?format=csv`（默认，带 BOM）或 `json`（含全部行） |

curl 示例：

```bash
# 提交一个 2 路配方（系数长度必须等于当前模型原特征数 4）
curl -X POST http://localhost:8000/api/collector/recipes \
  -H 'Content-Type: application/json' -d '{
    "name": "我的新采集器",
    "channels": [
      {"name": "ch_rms", "coefficients": [1,0,0,0], "offset": 0},
      {"name": "ch_probe", "coefficients": [0.227283,0.30527,0.141481,0.077672], "offset": 0.75}
    ]}'

# 提交一批可缺测读数
curl -X POST http://localhost:8000/api/collector/batches \
  -H 'Content-Type: application/json' -d '{
    "rows": [
      {"row_id": "r1", "readings": {"ch_probe": 5.35}},
      {"row_id": "r2", "readings": {"ch_rms": 9.669, "ch_probe": 7.61}}
    ]}'
# -> 202 {"batch_id":"B1","model_id":"M1","recipe_id":"R2", ...}
curl http://localhost:8000/api/collector/batches/B1
curl "http://localhost:8000/api/collector/batches/B1/rows?status=scored"
```

---

## 6. 原有 float16 溢出复现台（保留能力与标定证据）

项目第一阶段的功能完整保留：FastAPI 网页选择两个内置样本集
（`vibration_normal` 48 条常规振动、`fp16_overflow_repro` 16 条标定夹具），
设置每批 1–8 条，NumPy CPU 带动量线性回归；梯度逐条转 float16 并写入
**float16 累加器**顺序相加，首次非有限即中止该批、保留批前权重/动量；
对失败批次枚举全部子集（n≤8，最多 255 个）按基数递增找最小复现组合，
网页可重放核实、下载报告 JSON。

核心标定（NumPy 2.4.6 实测，仍由 9 项引擎测试锁定）：

- float16 最大有限值 65504；夹具初始 w=0、y=1，`impact_energy_index`
  前 8 条为 `[16000,16000,16000,16000,24000,8000,8000,8000]`，
  逐条梯度恰好是有限 fp16 的 `[-16000×4,-24000,-8000×3]`；
- 顺序累加 `−16000→−32000→−48000→−64000→第 5 条加 −24000 = −∞`，
  首次溢出在**第 5 步 / 样本 #5 / impact_energy_index**；
- 最小复现基数 K=4，字典序最小组合 **`[1,2,3,5]`**（组内第 4 步溢出），
  K=4 全部 4 组合 `[1,2,3,5]、[1,2,4,5]、[1,3,4,5]、[2,3,4,5]`；
  对照 `[#1–#4]` 终值 −64000 不溢出；
- 常规集默认配置 6 批全程有限，全数据集 SSE **3678.5 → 745.6** 且逐批单调下降。

---

## 7. 目录结构（本次新增以 ➕ 标注）

```
/workspace
├── app/
│   ├── __init__.py
│   ├── main.py            # FastAPI 路由/静态挂载；/api/train 成功后登记模型；health 含 collector
│   ├── engine.py          # 训练循环、fp16 累加、子集穷举、重放（未改动）
│   ├── samples.py        # 两个内置样本集（未改动）
│   ├── collector.py      # ➕ 配方校验、SVD 三态判定、样例标定、模型/配方/批次服务与快照
│   └── collector_routes.py # ➕ /api/collector/* 路由与 Pydantic 模型
├── static/
│   ├── index.html        # 新增换采集器工作台区块、顶栏锚点、collector.js 引用
│   ├── app.js             # 原溢出台逻辑；末尾暴露 window.VibLab 工具与训练事件钩子
│   ├── collector.js      # ➕ 工作台全部前端交互（配方表单/样例/轮询/筛选/分页/导出）
│   └── styles.css         # 追加 .cw-* 工作台样式与响应式
├── tests/
│   ├── test_engine.py     # 原 9 项引擎测试（未改动，9/9 通过）
│   ├── test_api.py        # 原 9 项 API 测试（未改动，全部通过）
│   └── test_collector.py  # ➕ 22 项采集器测试（手算规则/校验/快照/API/联动/大批次）
├── scripts/
│   ├── selftest.py        # 扩展为 45 项：新增 6 项引擎 + 19 项真实 HTTP 采集器核验
│   └── reproduce_fp16_overflow.py  # CLI 证据脚本（未改动，输出与标定一致）
├── requirements.txt / requirements-dev.txt  # 依赖未变（仅用现有 numpy/fastapi/pydantic）
├── Dockerfile / docker-compose.yml / .dockerignore
└── README.md
```

---

## 8. 启动与自测

### 8.1 Docker Compose（交付要求的方式）

```bash
docker compose up --build
# 浏览器 http://localhost:8000 ；接口文档 http://localhost:8000/docs
```

Compose 构建 `python:3.11-slim` 镜像、安装锁定依赖、非 root 运行 uvicorn，
映射 `8000:8000`，配置 `/api/health` 健康检查与 `restart: unless-stopped`。
新增 Python/JS 文件分别位于 `app/`、`static/`，已被 Dockerfile 的
`COPY app /app/app`、`COPY static /app/static` 整体覆盖，无需改 Dockerfile/compose。

### 8.2 本地直接运行（本环境实测方式）

```bash
python3 -m pip install -r requirements.txt
python3 -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

### 8.3 自测命令

```bash
python3 -m pytest tests/ -v          # 40 passed（18 旧 + 22 新）
python3 tests/test_engine.py         # 9/9 引擎断言
python3 scripts/selftest.py          # 45/45（自动在 127.0.0.1:8011 拉起真实 uvicorn）
node --check static/app.js && node --check static/collector.js
```

---

## 9. 交付前实测结果（本环境真实执行，2026-12-07）

环境：Linux x86_64，Python 3.11.2，NumPy 2.4.6，FastAPI 0.165.2，
Pydantic 2.14.4，Uvicorn 0.55.0，Node v22.23.4；依赖按 `requirements*.txt` 安装。

| 核验 | 命令/方式 | 结果 |
|---|---|---|
| 全量 pytest | `python3 -m pytest tests/ -q` | **40 passed**（原 18 项零回归 + 新增 22 项） |
| 引擎直跑 | `python3 tests/test_engine.py` | **9/9** |
| 端到端自测 | `python3 scripts/selftest.py`（真实 uvicorn:8011 + urllib） | **45/45 通过**（原 20 + 新增 25：6 引擎层、19 HTTP） |
| 真实端口 E2E | 全新 uvicorn 127.0.0.1:8000 + 脚本走完整流程 | **ALL E2E CHECKS PASSED**：页面/资源、demo、配方去重 R1、两批样例计数与得分、孪生定位、CSV、重训 M2 后旧批仍 M1/R1、M2 标定配方 R2、坏配方 422 且 R2 保留、未知通道 400、evaluate |
| 前端 DOM 冒烟 | 隔离临时目录安装 jsdom@24.1.3，`JSDOM.fromURL` 执行**真实** app.js+collector.js 打真实 8012 服务 | **42/42 通过，0 未捕获脚本错误**：含原训练台溢出点击回归、M1 首屏、校验分析、一键样例、筛选/分页、B1 回看、样例载入、增删通道、空名拦截、面板重训 M2 联动 |
| 大批次性能 | 服务层直接处理 | 3000 行（随机缺测）**0.63s≈4781 行/s**，10000 行 **2.16s≈4637 行/s**；2000 行全冲突（含留一定位）0.47s≈4240 行/s；`error=0` |
| 静态/语法 | `python3 -m compileall app scripts tests`；`node --check` 两个 JS | 全部通过 |
| 容器编排核对 | PyYAML 解析 compose；核对 Dockerfile COPY 路径与 `.dockerignore` | YAML 合法、端口/健康检查/构建上下文正确；新文件均在拷贝目录内 |
| 服务日志 | 8000/8012 两实例访问日志 | 仅预期 200/201/400/422，**无 traceback / 500** |

关键行为均有确定性断言：示例批 A 计数 `{scored:4, insufficient:1}` 且 4 个得分
与标定值误差 <1e-9；批 B `{conflict:2, scored:1}` 且首行嫌疑通道恰为孪生对；
快照测试中旧批次在配方更换后仍按 R1 算出 4.629830。

---

## 10. 本次改动清单（相对交付基线）

**新增文件**

- `app/collector.py`（约 1180 行）：`CollectorModel/Recipe/RecipeChannel/BatchJob`
  不可变/快照数据结构；配方校验与秩/冗余分析；SVD 一致性、行空间不变性判定
  `evaluate_row`；按模型权重标定的 demo 配方与样例批次生成；
  线程安全 `CollectorService`（模型/配方/批次注册表、后台线程、分页、CSV 导出、状态总览）；
  进程级单例 `collector_service`（启动即跑默认常规训练登记 M1 + 示例 R1）。
- `app/collector_routes.py`（约 300 行）：12 个 `/api/collector/*` 端点与 Pydantic 校验模型。
- `static/collector.js`（约 700 行）：配方动态表单、样例载入/一键运行、批次轮询、
  结果表筛选分页、CSV 链接、重训联动、Toast/消息；暴露 `window.CollectorWorkbench`。
- `tests/test_collector.py`（510 行，22 个测试）：7 个手算规则用例、配方校验 6 类、
  隔离服务引导/样例/失败保留/版本去重/快照隔离/重训登记/3000 行性能、
  8 组 TestClient API 流程（生命周期、样例轮询、筛选分页导出、400/404、evaluate、重训联动、1500 行）。

**修改文件**

- `app/main.py`：注册 `collector_router`；FastAPI 标题/描述升级为 1.1.0；
  `/api/health` 增加 `collector` 块；`/api/train` 在 `status=completed` 时
  调用 `collector_service.register_from_report(...)` 登记并激活新模型版本。
- `static/index.html`：顶栏增加「🔌 换采集器出分」锚点徽章；`</main>` 后新增
  `#collectorWorkbench` 整宽工作台（规则条、左模型+配方、右批次录入+历史+结果）；
  引入 `/static/collector.js`。
- `static/app.js`：`renderReport` 末尾调用 `CollectorWorkbench.onTrainingReported`；
  暴露 `window.VibLab`（api/esc/fmtNum/toast 等）供 collector.js 复用；
  监听 `vib:trained` 自定义事件以复用主训练报告渲染。原有逻辑零改动。
- `static/styles.css`：追加约 330 行 `.cw-*` 深色主题样式（配方网格、状态药丸、
  行状态底色、 chips、分页、响应式 1280/640 断点），并新增测试依赖的
  `cw-row-conflict` 等类。
- `scripts/selftest.py`：新增 `collector_engine_checks()`（6 项）与
  `collector_http_checks()`（19 项），自测总数 20 → **45**；启动的真实 uvicorn
  仍为与 Docker CMD 相同的命令。
- `README.md`：本文件（新增换采集器完整说明、需求对照、数学语义、样例标定、
  新 API、实测结果与待完成项；保留原 fp16 台文档与标定证据）。

**未改动**：`app/engine.py`、`app/samples.py`、`tests/test_engine.py`、
`tests/test_api.py`、`scripts/reproduce_fp16_overflow.py`、
`requirements*.txt`、`Dockerfile`、`docker-compose.yml`、`.dockerignore`、`.gitignore`。

---

## 11. 待完成项 / 已知限制（如实说明）

1. **本交付环境没有 Docker CLI / daemon（`docker`、`podman` 均不存在，
   无 `/var/run/docker.sock`）**，因此未实际执行 `docker compose build/up`。
   已做等价验证：compose YAML 经 PyYAML 解析且结构正确、Dockerfile 拷贝路径与
   新文件位置核对无误、容器启动命令
   `python -m uvicorn app.main:app --host 0.0.0.0 --port 8000`
   在本机 Python 3.11 真实运行并通过全部 E2E/selftest（selftest 用 8011 临时端口）。
   在有 Docker 的机器上应先执行 `docker compose up --build` 做容器级确认。
2. **没有图形浏览器**：前端经 jsdom 24.1.3 真实执行两个 JS 文件完成 42 项 DOM/交互
   断言且无脚本错误，但未做像素级视觉走查；CSS 响应式与配色建议在浏览器中最终确认。
   jsdom 冒烟脚本为临时验证物（装在 `/tmp/jsdom-smoke`，未入库）；
   入库的可重复自测是 `pytest` 与 `scripts/selftest.py`。
3. **采集器状态为进程内内存态**（模型/配方/批次/失败记录），不做持久化、
   历史归档、鉴权与多用户隔离——定位为本地/内网维护工具；容器重启或 `restart`
   后注册表回到启动基线（M1 + 内置 R1）。原训练 API 仍保持无状态（报告在浏览器）。
   如需跨重启保留配方/批次，后续可加 SQLite/卷挂载（compose 已可挂 volume）。
4. **数值容差为尺度相对容差**（冲突/不变性判定 `1e-7` 相对 + `1e-9` 绝对地板，
   SVD 秩阈值 `16·max(m,k)·eps·s₀`）。对量级极端（如系数/读数接近 1e300 或
   矛盾小于约 1e-7 相对尺度）的输入，判定可能退化为相容；本任务样例与常规振动
   尺度（特征 O(0.25–18)、标定矛盾 ≥0.5）不受影响。
5. 配方语义绑定 `vibration_normal` 的 4 个物理特征与 bias 截距约定；
   若未来接入特征数不同的新训练集，需要在模型登记处扩展特征/截距映射
   （`CollectorModel.sensor_indices` 已预留列下标）。
6. 数据仍为确定性合成/标定数据；接入真实采集器时，只需通过网页配方或
   `POST /api/collector/recipes` 描述真实通道映射，读数按通道名提交即可，
   判定与版本快照逻辑与数据来源无关。
7. `requirements.txt` 仍锁定原 Linux x86_64 / CPython 3.11 实测版本；
   本次未新增第三方依赖（SVD 用已锁定的 NumPy），ARM64/其他 Python 版本未实测。

---

## 12. 维护者交接建议（两条工作主线）

**换采集器主线（本次新增）**

1. `docker compose up --build` 后打开页面，滚到「🔌 换采集器验证」；
2. 若常规模型不是最新训练结果，点工作台①的重训按钮（或在上方训练台选
   `vibration_normal` 训练），确认模型卡显示目标 `M#` 与权重/截距；
3. 点「载入内置示例配方」理解配方格式，按新采集器实际通道修改系数与零偏
   （每路都是原 4 特征的线性组合），先「仅校验分析」看秩与冗余对，再「校验并生效」；
4. 点「一键运行内置样例」确认环境：缺测批应 4 出分 + 1 信息不足，冲突批应 2 冲突 + 1 出分；
5. 用真实通道名组织读数 JSON 分批提交；在批次结果表按状态筛选、下载 CSV 归档；
   每批卡片/结果标题与导出文件名都带 `M#-R#`，可直接作为「该批用哪套模型与配方算完」的凭证；
6. 换配方/重训后旧批次编号与结果不变；若新配方校验失败，页面会保留并显示原 `R#`，
   按 422 中文问题修正后重新提交即可。

**fp16 调查主线（原有）**

选择「溢出复现夹具」、批大小 8、开始训练 → 红色面板给出首次溢出
（第 5 步/#5/impact_energy_index −∞）与最小组合 `#1,#2,#3,#5` →
一键重放核实、下载报告 JSON 或运行 `python3 scripts/reproduce_fp16_overflow.py`。
