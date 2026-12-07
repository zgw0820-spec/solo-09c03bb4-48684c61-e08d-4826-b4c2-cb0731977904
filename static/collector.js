/* 换采集器工作台 · 前端逻辑（原生 JS，无依赖）
 * 依赖同页 app.js 暴露的 window.VibLab（api/esc/fmtNum/toast），
 * 并在缺失时提供等价本地实现，保证脚本可独立加载。
 */
(function () {
  "use strict";

  const Lab = window.VibLab || {};
  const $ = (id) => document.getElementById(id);

  const esc = Lab.esc || function (s) {
    return String(s == null ? "" : s)
      .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
  };
  const fmtNum = Lab.fmtNum || function (v) {
    if (v === null || v === undefined || typeof v !== "number" || !Number.isFinite(v)) return "—";
    const a = Math.abs(v);
    if (a !== 0 && (a < 1e-4 || a >= 1e7)) return v.toExponential(2);
    return String(Math.round(v * 1e4) / 1e4);
  };
  const toast = Lab.toast || function (msg, kind) {
    // 兜底：app.js 的 toast 一定存在；这里仅保证不报错。
    console.log("[collector]", kind || "", msg);
  };
  const api = Lab.api || async function (path, options) {
    const resp = await fetch(path, Object.assign({ headers: { "Content-Type": "application/json" } }, options));
    const text = await resp.text();
    let data = null;
    try { data = text ? JSON.parse(text) : null; } catch (e) { data = { detail: text }; }
    if (!resp.ok) {
      let msg = "请求失败（HTTP " + resp.status + "）";
      if (data) {
        if (typeof data.detail === "string") msg = data.detail;
        else if (Array.isArray(data.detail)) msg = data.detail.map((d) => typeof d === "string" ? d : JSON.stringify(d)).join("\n");
      }
      const err = new Error(msg);
      err.status = resp.status;
      throw err;
    }
    return data;
  };

  const PAGE_LIMIT = 100;
  const state = {
    cw: null,
    demo: null,
    formInitialized: false,
    selectedId: null,
    filter: "all",
    offset: 0,
    filteredTotal: 0,
    batchCache: new Map(),
    watchTimers: new Map(),
    trainLoading: false,
  };

  const STATUS_META = {
    scored: { label: "出分", cls: "cw-pill-scored" },
    conflict: { label: "冲突", cls: "cw-pill-conflict" },
    insufficient: { label: "信息不足", cls: "cw-pill-insufficient" },
    error: { label: "异常", cls: "cw-pill-error" },
    accepted: { label: "已接单", cls: "cw-pill-running" },
    processing: { label: "处理中", cls: "cw-pill-running" },
    done: { label: "完成", cls: "cw-pill-done" },
    failed: { label: "失败", cls: "cw-pill-conflict" },
  };

  function pill(status) {
    const meta = STATUS_META[status] || { label: status, cls: "" };
    return `<span class="cw-pill ${meta.cls}">${esc(meta.label)}</span>`;
  }

  function shortName(name) {
    return String(name || "").replace(/^ch_/, "").replace(/_/g, " ");
  }

  // ------------------------------------------------------------- 状态加载
  async function loadState() {
    const s = await api("/api/collector/state");
    state.cw = s;
    renderModelCard();
    renderActiveRecipe();
    renderRecipeHistory();
    renderBatchList();
    if (!state.formInitialized) {
      renderRecipeForm(s.active_recipe ? s.active_recipe.channels : []);
      state.formInitialized = true;
    }
    if (state.selectedId) renderResult();
    return s;
  }

  async function ensureDemo(force) {
    if (state.demo && !force) return state.demo;
    state.demo = await api("/api/collector/demo");
    return state.demo;
  }

  // ------------------------------------------------------------- 模型卡片
  function renderModelCard() {
    const m = state.cw && state.cw.active_model;
    const box = $("cwModelCard");
    if (!m) { box.innerHTML = '<span class="cw-msg cw-msg-err">尚无生效模型，请先训练常规工况。</span>'; return; }
    const t = m.training || {};
    const lossTxt = (t.final_loss_full != null)
      ? `${fmtNum(t.initial_loss_full)} → ${fmtNum(t.final_loss_full)}（${t.executed_batches ?? "?"} 批）`
      : "—";
    box.innerHTML = `
      <div class="cw-model-head">
        <span class="cw-id-badge">${esc(m.model_id)}</span>
        <span class="cw-model-name">${esc(m.name)}</span>
        <span class="cw-chip cw-chip-source">${m.source === "bootstrap-default" ? "启动基线（默认训练）" : "网页训练登记"}</span>
      </div>
      <div class="cw-model-meta muted">数据集 ${esc(m.dataset_key)} · 登记于 ${esc(m.created_at)}</div>
      <div class="table-scroll cw-model-table-wrap">
        <table class="data-table cw-model-table">
          <thead><tr><th>原传感器特征</th><th>训练权重 w</th></tr></thead>
          <tbody>
            ${m.feature_names.map((f, j) => `<tr><td title="${esc(f)}">${esc(f.replace(/_/g, " "))}</td><td>${fmtNum(m.weights[j])}</td></tr>`).join("")}
            <tr class="cw-intercept-row"><td>截距 b0（bias 列权重）</td><td><b>${fmtNum(m.intercept)}</b></td></tr>
          </tbody>
        </table>
      </div>
      <div class="cw-model-train muted">默认训练配置：lr=${esc(t.learning_rate ?? "3e-5")} · μ=${esc(t.momentum ?? "0.9")} · batch=${esc(t.batch_size ?? 8)} · 全量 SSE ${lossTxt}</div>`;
  }

  // ------------------------------------------------------------- 配方表单
  function renderRecipeForm(channels) {
    const m = state.cw && state.cw.active_model;
    const featureNames = (m && m.feature_names) || ["f0", "f1", "f2", "f3"];
    const list = channels && channels.length ? channels : [
      { name: "", coefficients: featureNames.map(() => 0), offset: 0 },
    ];
    const form = $("cwRecipeForm");
    form.innerHTML = list.map((ch, i) => {
      const coeffs = ch.coefficients || featureNames.map(() => 0);
      return `
      <div class="cw-ch-row" data-idx="${i}">
        <div class="cw-ch-head">
          <input type="text" class="control cw-ch-name" maxlength="64" value="${esc(ch.name || "")}"
                 placeholder="通道名（唯一，读数按此键提交，如 ch_rms_velocity）" aria-label="第 ${i + 1} 路通道名" />
          <button type="button" class="btn btn-small btn-ghost cw-ch-remove" title="删除该通道" aria-label="删除第 ${i + 1} 路">✕</button>
        </div>
        <div class="cw-coeff-grid">
          ${featureNames.map((f, j) => `
            <label class="cw-coeff">
              <span title="原特征 ${esc(f)} 的系数 A[${i}]${j}">A·${esc(shortName(f))}</span>
              <input type="number" step="any" class="control cw-coeff-input" data-j="${j}"
                     value="${coeffs[j] === undefined || coeffs[j] === null ? 0 : coeffs[j]}" aria-label="通道 ${esc(ch.name || i + 1)} 对 ${esc(f)} 的系数" />
            </label>`).join("")}
          <label class="cw-coeff cw-offset">
            <span title="通道零偏 d（线性组合之外的常数）">零偏 d</span>
            <input type="number" step="any" class="control cw-offset-input" value="${ch.offset === undefined || ch.offset === null ? 0 : ch.offset}" aria-label="第 ${i + 1} 路零偏" />
          </label>
        </div>
      </div>`;
    }).join("");
    updateAddButton();
  }

  function updateAddButton() {
    const count = document.querySelectorAll("#cwRecipeForm .cw-ch-row").length;
    const btn = $("cwAddChannelBtn");
    btn.disabled = count >= 16;
    btn.textContent = count >= 16 ? "已达上限 16 路" : "＋ 添加通道（当前 " + count + " 路）";
  }

  function collectRecipePayload() {
    const m = state.cw && state.cw.active_model;
    const k = m ? m.feature_names.length : 4;
    const rows = Array.from(document.querySelectorAll("#cwRecipeForm .cw-ch-row"));
    if (!rows.length) throw new Error("配方至少需要 1 路通道");
    if (rows.length > 16) throw new Error("通道数不能超过 16");
    const channels = rows.map((row, i) => {
      const name = (row.querySelector(".cw-ch-name").value || "").trim();
      if (!name) throw new Error(`第 ${i + 1} 路通道名不能为空`);
      const coeffInputs = Array.from(row.querySelectorAll(".cw-coeff-input"));
      if (coeffInputs.length !== k) throw new Error(`第 ${i + 1} 路系数个数应为 ${k}`);
      const coefficients = coeffInputs.map((inp) => Number(inp.value));
      if (coefficients.some((v) => !Number.isFinite(v))) throw new Error(`通道 ${name} 的系数必须全部是有限数值`);
      const offset = Number(row.querySelector(".cw-offset-input").value);
      if (!Number.isFinite(offset)) throw new Error(`通道 ${name} 的零偏必须是有限数值`);
      return { name, coefficients, offset };
    });
    const names = channels.map((c) => c.name);
    const dup = names.filter((n, i) => names.indexOf(n) !== i);
    if (dup.length) throw new Error("通道名重复：" + Array.from(new Set(dup)).join("、"));
    return { name: null, channels };
  }

  function showRecipeMsg(kind, contentHtml) {
    const box = $("cwRecipeMsg");
    box.hidden = false;
    box.className = "cw-msg cw-msg-" + kind;
    box.innerHTML = contentHtml;
  }

  function renderActiveRecipe() {
    const r = state.cw && state.cw.active_recipe;
    const box = $("cwActiveRecipeCard");
    if (!r) { box.innerHTML = ""; return; }
    const chs = r.channels.map((c) => {
      const formula = c.coefficients.map((v, j) => `${fmtNum(v)}·x${j + 1}`).join(" + ")
        + (Math.abs(c.offset) > 1e-12 ? ` ${c.offset >= 0 ? "+" : "−"} ${fmtNum(Math.abs(c.offset))}` : "");
      const red = c.redundant && c.partners && c.partners.length
        ? `<span class="cw-chip cw-chip-warn" title="与 ${esc(c.partners.join("、"))} 系数成比例，互为冗余通道">冗余↔${esc(c.partners.join("、"))}</span>`
        : "";
      return `<li><code class="cw-ch-name-code">${esc(c.name)}</code>
        <span class="cw-formula">${esc(formula)}</span>${red}</li>`;
    }).join("");
    box.innerHTML = `
      <div class="cw-active-head">
        <span class="cw-id-badge cw-id-recipe">${esc(r.recipe_id)}</span>
        <b>${esc(r.name || "未命名配方")}</b>
        <span class="muted">依据模型 ${esc(r.model_id)} · ${r.channel_count} 路 · 矩阵秩 ${r.matrix_rank} · ${esc(r.created_at)}</span>
      </div>
      <ul class="cw-channel-list">${chs}</ul>`;
  }

  function renderRecipeHistory() {
    const cw = state.cw;
    const hist = $("cwRecipeHistory");
    if (!cw) { hist.innerHTML = ""; return; }
    const recipes = (cw.recipes || []).slice().reverse().map((r) => `
      <div class="cw-hist-row ${r.recipe_id === cw.active_recipe_id ? "cw-hist-active" : ""}">
        <span class="cw-id-badge cw-id-recipe cw-id-small">${esc(r.recipe_id)}</span>
        <span class="cw-hist-name">${esc(r.name || "未命名")}</span>
        <span class="muted">${r.channel_count} 路 / 秩 ${r.matrix_rank} / 模型 ${esc(r.model_id)}</span>
        ${r.recipe_id === cw.active_recipe_id ? '<span class="cw-chip cw-chip-ok">生效中</span>' : ""}
      </div>`).join("");
    const attempts = (cw.failed_attempts || []).map((a) => `
      <div class="cw-attempt">
        <div class="cw-attempt-head">⚠️ 校验失败 @ ${esc(a.at)}（${a.channel_count ?? "?"} 路）——原配方 ${esc(a.active_recipe_id)} 继续生效</div>
        <ul>${(a.issues || []).map((x) => `<li>${esc(x)}</li>`).join("")}</ul>
      </div>`).join("");
    hist.innerHTML = `<div class="cw-hist-list">${recipes || '<span class="muted">尚无配方版本</span>'}</div>`
      + (attempts ? `<div class="cw-attempts">${attempts}</div>` : "");
  }

  // ------------------------------------------------------------- 批次列表
  function batchSummary(b) {
    return state.batchCache.get(b.batch_id) || b;
  }

  function renderBatchList() {
    const list = $("cwBatchList");
    const batches = (state.cw && state.cw.recent_batches) || [];
    if (!batches.length) {
      list.innerHTML = '<div class="muted cw-empty">还没有批次。载入内置样例或粘贴 JSON 后点击「接单并处理批次」。</div>';
      return;
    }
    list.innerHTML = batches.map((b0) => {
      const b = batchSummary(b0);
      const c = b.counts || {};
      const selected = state.selectedId === b.batch_id ? " cw-batch-item-selected" : "";
      return `
      <button type="button" class="cw-batch-item${selected}" data-bid="${esc(b.batch_id)}">
        <div class="cw-batch-line1">
          <span class="cw-id-badge cw-id-batch cw-id-small">${esc(b.batch_id)}</span>
          <span class="cw-batch-name">${esc(b.batch_name || "未命名批次")}</span>
          <span class="cw-batch-spacer"></span>
          ${pill(b.status)}
        </div>
        <div class="cw-batch-line2">
          <span class="cw-lock">接单锁定 <b>${esc(b.model_id)}</b> + <b>${esc(b.recipe_id)}</b></span>
          <span class="cw-counts">
            ${c.total != null ? `共 <b>${c.total}</b> 行 ·` : ""}
            <span class="cw-c-scored">出分 ${c.scored || 0}</span> ·
            <span class="cw-c-conflict">冲突 ${c.conflict || 0}</span> ·
            <span class="cw-c-insufficient">不足 ${c.insufficient || 0}</span>
          </span>
        </div>
        <div class="cw-batch-line3 muted">接单 ${esc(b.accepted_at || b.created_at)}${b.finished_at ? " · 完成 " + esc(b.finished_at) : ""}${b.error ? " · <span class='cw-c-conflict'>" + esc(b.error) + "</span>" : ""}</div>
      </button>`;
    }).join("");
    list.querySelectorAll(".cw-batch-item").forEach((btn) => {
      btn.addEventListener("click", () => selectBatch(btn.dataset.bid));
    });
  }

  function watchBatch(bid) {
    if (state.watchTimers.has(bid)) return;
    const tick = async () => {
      try {
        const b = await api(`/api/collector/batches/${encodeURIComponent(bid)}`);
        state.batchCache.set(bid, b);
        renderBatchList();
        if (state.selectedId === bid) renderResult();
        if (b.status === "done" || b.status === "failed") {
          state.watchTimers.delete(bid);
          await loadState();
          if (state.selectedId === bid) renderResult();
          return;
        }
      } catch (e) {
        state.watchTimers.delete(bid);
        return;
      }
      state.watchTimers.set(bid, setTimeout(tick, 350));
    };
    state.watchTimers.set(bid, setTimeout(tick, 250));
  }

  function selectBatch(bid) {
    state.selectedId = bid;
    state.filter = "all";
    state.offset = 0;
    document.querySelectorAll("#cwRowFilter .cw-filter-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.filter === "all");
    });
    $("cwResultCard").hidden = false;
    renderBatchList();
    renderResult();
    $("cwResultCard").scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  // ------------------------------------------------------------- 结果表
  async function renderResult() {
    const bid = state.selectedId;
    if (!bid) return;
    let detail;
    try {
      detail = await api(`/api/collector/batches/${encodeURIComponent(bid)}`);
    } catch (e) {
      $("cwResultSummary").innerHTML = `<span class="cw-msg cw-msg-err">加载批次失败：${esc(e.message)}</span>`;
      return;
    }
    $("cwResultTitle").textContent = `· ${bid}（接单锁定 ${detail.model_id} / ${detail.recipe_id}）`;
    const c = detail.counts || {};
    $("cwResultSummary").innerHTML = `
      <div class="cw-result-banner cw-result-${detail.status}">
        <div class="cw-result-stamps">
          ${pill(detail.status)}
          <span class="cw-lock">模型 <b>${esc(detail.model_id)}</b>（${esc(detail.model.feature_names.join(", "))}）</span>
          <span class="cw-lock">配方 <b>${esc(detail.recipe_id)}</b>（${detail.recipe.channel_count} 路）</span>
        </div>
        <div class="cw-result-counts">
          <span class="cw-stat cw-stat-total">总行数 <b>${c.total ?? 0}</b></span>
          <span class="cw-stat cw-stat-scored">✅ 出分 <b>${c.scored || 0}</b></span>
          <span class="cw-stat cw-stat-conflict">⚠️ 冲突 <b>${c.conflict || 0}</b></span>
          <span class="cw-stat cw-stat-insufficient">❓ 信息不足 <b>${c.insufficient || 0}</b></span>
          ${c.error ? `<span class="cw-stat cw-stat-error">异常 <b>${c.error}</b></span>` : ""}
        </div>
      </div>`;
    $("cwExportCsvBtn").href = `/api/collector/batches/${encodeURIComponent(bid)}/export?format=csv`;

    let data;
    try {
      const q = new URLSearchParams({
        status: state.filter, limit: String(PAGE_LIMIT), offset: String(state.offset),
      });
      data = await api(`/api/collector/batches/${encodeURIComponent(bid)}/rows?${q.toString()}`);
    } catch (e) {
      $("cwRowsTable").querySelector("tbody").innerHTML =
        `<tr><td colspan="6" class="cw-c-conflict">行结果加载失败：${esc(e.message)}</td></tr>`;
      return;
    }
    state.filteredTotal = data.filtered_total;
    state.totalRows = data.total_rows;
    renderRowsTable(data.rows);
    const from = data.filtered_total === 0 ? 0 : state.offset + 1;
    const to = Math.min(state.offset + data.rows.length, data.filtered_total);
    $("cwPagerInfo").textContent = `显示 ${from}–${to} / 筛选命中 ${data.filtered_total} 行（批次共 ${data.total_rows} 行）`;
    $("cwPrevPageBtn").disabled = state.offset === 0;
    $("cwNextPageBtn").disabled = state.offset + PAGE_LIMIT >= data.filtered_total;
  }

  function featureChips(row) {
    const feats = row.feature_names || [];
    const reps = row.representative_features;
    if (!reps) return '<span class="muted">—</span>';
    return '<span class="cw-feat-cell">' + reps.map((v, j) =>
      `<span class="cw-feat-chip" title="${esc(feats[j] || ("x" + j))}（代表解，欠定时不唯一）"><span class="cw-feat-name">${esc(shortName(feats[j] || ("x" + j)))}</span>${fmtNum(v)}</span>`
    ).join("") + "</span>";
  }

  function channelChips(names, bad) {
    if (!names || !names.length) return '<span class="muted">无</span>';
    return '<span class="cw-chips">' + names.map((n) =>
      `<span class="cw-mini-chip ${bad && bad.has(n) ? "cw-mini-bad" : ""}" title="${esc(n)}">${esc(shortName(n))}</span>`
    ).join("") + "</span>";
  }

  function renderRowsTable(rows) {
    const head = `<thead><tr>
      <th>行</th><th>判定</th><th>已报通道</th><th>得分</th><th>反演原特征（代表解）</th><th>说明 / 冲突定位</th>
    </tr></thead>`;
    const body = "<tbody>" + rows.map((r) => {
      const conf = r.conflict || null;
      const suspectSet = new Set(conf && conf.suspect_channels ? conf.suspect_channels : []);
      const statusCls = "cw-row-" + r.status;
      let detail = esc(r.reason || "");
      if (conf && conf.detail) detail = esc(conf.detail);
      if (r.status === "scored" && r.features_fully_determined) {
        detail += ' <span class="cw-hint-inline">（原特征唯一反演）</span>';
      } else if (r.status === "scored") {
        detail += ' <span class="cw-hint-inline">（原特征未全部唯一，但预测恒定）</span>';
      }
      return `<tr class="${statusCls}">
        <td class="cw-row-id">${r.row_id ? esc(r.row_id) : "#" + ((r.row_index ?? 0) + 1)}<span class="cw-row-idx muted">#${(r.row_index ?? 0) + 1}</span></td>
        <td>${pill(r.status)}</td>
        <td>${channelChips(r.reported_channels, suspectSet)}</td>
        <td class="cw-score-cell">${r.score === null || r.score === undefined ? '<span class="muted">—</span>' : `<b class="cw-score">${fmtNum(r.score)}</b>`}</td>
        <td>${featureChips(r)}</td>
        <td class="cw-reason-cell" title="${esc(r.reason || "")}">${detail}</td>
      </tr>`;
    }).join("") + "</tbody>";
    $("cwRowsTable").innerHTML = head + body;
  }

  // ------------------------------------------------------------- 批次提交
  function setBatchMsg(text, kind) {
    const el = $("cwBatchSubmitMsg");
    el.textContent = text || "";
    el.className = "tiny-note " + (kind === "err" ? "cw-text-err" : kind === "ok" ? "cw-text-ok" : "");
  }

  function parseBatchText() {
    const text = $("cwBatchJson").value.trim();
    if (!text) throw new Error("请先粘贴或载入批次 JSON");
    let payload;
    try { payload = JSON.parse(text); }
    catch (e) { throw new Error("批次 JSON 解析失败：" + e.message); }
    if (!payload || typeof payload !== "object" || !Array.isArray(payload.rows)) {
      throw new Error('批次 JSON 必须是 {"rows": [...]} 结构');
    }
    if (!payload.rows.length) throw new Error("批次至少包含 1 行");
    if (!$("cwBatchName").value.trim() && !payload.batch_name) {
      payload.batch_name = null;
    } else {
      payload.batch_name = $("cwBatchName").value.trim() || payload.batch_name || null;
    }
    return payload;
  }

  async function submitBatchPayload(payload, opts) {
    opts = opts || {};
    const r = await api("/api/collector/batches", { method: "POST", body: JSON.stringify(payload) });
    if (!opts.silent) {
      setBatchMsg(`批次 ${r.batch_id} 已接单：锁定模型 ${r.model_id} / 配方 ${r.recipe_id}，共 ${r.counts.total ?? payload.rows.length} 行，后台处理中…`, "ok");
      toast(`批次 ${r.batch_id} 已接单（${r.model_id} / ${r.recipe_id}）`);
    }
    state.batchCache.set(r.batch_id, r);
    await loadState();
    selectBatch(r.batch_id);
    watchBatch(r.batch_id);
    return r;
  }

  // ------------------------------------------------------------- 训练联动
  async function trainNormalModel() {
    if (state.trainLoading) return;
    state.trainLoading = true;
    const btn = $("cwTrainNormalBtn");
    btn.disabled = true;
    const oldText = btn.textContent;
    btn.textContent = "训练中（6 批，NumPy CPU）…";
    try {
      const report = await api("/api/train", {
        method: "POST",
        body: JSON.stringify({ dataset_key: "vibration_normal", batch_size: 8, learning_rate: 0.00003, momentum: 0.9 }),
      });
      // 让上方训练台复用同一报告渲染（含 SSE 曲线/批次卡）。
      window.dispatchEvent(new CustomEvent("vib:trained", { detail: report }));
      await loadState();
      toast(`常规训练完成，采集器已启用新模型版本 ${state.cw.active_model_id}`);
      showRecipeMsg("info", `常规工况训练成功（SSE ${fmtNum(report.initial_loss_full)} → ${fmtNum(report.loss_curve[report.loss_curve.length - 1].loss_full_after)}），已登记并激活新模型 <b>${esc(state.cw.active_model_id)}</b>。当前生效配方仍为 <b>${esc(state.cw.active_recipe_id)}</b>；之后受理的批次使用新模型，在途/历史批次保留原编号。`);
    } catch (e) {
      toast("常规训练失败：" + e.message, "err");
      showRecipeMsg("err", "训练失败：" + esc(e.message));
    } finally {
      btn.disabled = false;
      btn.textContent = oldText;
      state.trainLoading = false;
    }
  }

  function onTrainingReported(report) {
    if (!report || report.dataset.key !== "vibration_normal" || report.status !== "completed") return;
    loadState().then(() => {
      toast(`采集器模型已随训练更新为 ${state.cw.active_model_id}（旧批次编号不变）`);
    }).catch((e) => console.error("collector refresh failed", e));
  }
  window.CollectorWorkbench = { onTrainingReported };

  // ------------------------------------------------------------- 样例一键
  async function runDemoAll() {
    const btn = $("cwRunDemoAllBtn");
    btn.disabled = true;
    try {
      const demo = await ensureDemo(true);
      // 1) 提交与当前模型标定的示例配方（失败则中止并展示原因，原配方保留）。
      let recipeResp;
      try {
        recipeResp = await api("/api/collector/recipes", { method: "POST", body: JSON.stringify(demo.recipe) });
      } catch (e) {
        showRecipeMsg("err", "示例配方校验失败（原配方继续生效）：" + esc(e.message));
        toast("示例配方校验失败", "err");
        return;
      }
      renderRecipeForm(recipeResp.recipe.channels);
      await loadState();
      // 2) 两批样例依次受理并等待完成。
      const m = await submitBatchPayload(demo.missing_batch, { silent: true });
      await waitForDone(m.batch_id);
      const c = await submitBatchPayload(demo.conflict_batch, { silent: true });
      await waitForDone(c.batch_id);
      await loadState();
      selectBatch(c.batch_id);
      const cm = state.batchCache.get(m.batch_id) || {};
      const cc = state.batchCache.get(c.batch_id) || {};
      toast(`样例运行完成：缺测批 ${m.batch_id} 出分 ${(cm.counts || {}).scored ?? "?"}；冲突批 ${c.batch_id} 冲突 ${(cc.counts || {}).conflict ?? "?"}`);
      $("cwBatchJson").value = JSON.stringify(demo.conflict_batch, null, 2);
      $("cwBatchName").value = demo.conflict_batch.batch_name || "";
    } catch (e) {
      toast("一键样例失败：" + e.message, "err");
    } finally {
      btn.disabled = false;
    }
  }

  function waitForDone(bid, timeoutMs) {
    const deadline = Date.now() + (timeoutMs || 30000);
    return new Promise((resolve, reject) => {
      const tick = async () => {
        try {
          const b = await api(`/api/collector/batches/${encodeURIComponent(bid)}`);
          state.batchCache.set(bid, b);
          renderBatchList();
          if (b.status === "done") return resolve(b);
          if (b.status === "failed") return reject(new Error(b.error || "批次处理失败"));
          if (Date.now() > deadline) return reject(new Error("批次等待超时"));
          setTimeout(tick, 300);
        } catch (e) { reject(e); }
      };
      tick();
    });
  }

  // ------------------------------------------------------------- 事件绑定
  function bind() {
    $("cwTrainNormalBtn").addEventListener("click", trainNormalModel);

    $("cwAddChannelBtn").addEventListener("click", () => {
      const m = state.cw && state.cw.active_model;
      const k = m ? m.feature_names.length : 4;
      const count = document.querySelectorAll("#cwRecipeForm .cw-ch-row").length;
      if (count >= 16) { toast("最多 16 路通道", "err"); return; }
      const current = collectFormChannelsDom();
      current.push({ name: "", coefficients: Array(k).fill(0), offset: 0 });
      renderRecipeForm(current);
    });
    $("cwRecipeForm").addEventListener("click", (e) => {
      const rm = e.target.closest(".cw-ch-remove");
      if (!rm) return;
      const current = collectFormChannelsDom();
      const idx = Number(rm.closest(".cw-ch-row").dataset.idx);
      current.splice(idx, 1);
      renderRecipeForm(current.length ? current : [{ name: "", coefficients: (state.cw.active_model.feature_names || [0, 0, 0, 0]).map(() => 0), offset: 0 }]);
    });

    $("cwLoadDemoRecipeBtn").addEventListener("click", async () => {
      try {
        const demo = await ensureDemo(true);
        renderRecipeForm(demo.recipe.channels);
        $("cwBatchJson").value = JSON.stringify(demo.missing_batch, null, 2);
        $("cwBatchName").value = demo.missing_batch.batch_name || "";
        showRecipeMsg("info", "已按当前生效模型 <b>" + esc(demo.model_id) + "</b> 的真实权重载入 7 路示例配方（含 4 路直测、1 路模型方向探针、2 路冗余孪生通道）。点击「校验并生效配方」后即可运行样例批次；也可直接点「一键运行内置样例」。");
        toast("已载入内置示例配方");
      } catch (e) { toast("载入样例失败：" + e.message, "err"); }
    });

    $("cwValidateRecipeBtn").addEventListener("click", async () => {
      let payload;
      try { payload = collectRecipePayload(); } catch (e) { showRecipeMsg("err", esc(e.message)); return; }
      try {
        const r = await api("/api/collector/recipes/validate", { method: "POST", body: JSON.stringify(payload) });
        const a = r.analysis;
        const reds = a.redundant_channels.filter((x) => x.redundant)
          .map((x) => `${esc(x.name)} ↔ ${esc(x.partners.join("、"))}`).join("；");
        showRecipeMsg("ok",
          `✅ 校验通过（<b>不改变生效配方</b>）：${a.n_channels} 路通道 × ${a.n_features} 个原特征，矩阵秩 ${a.matrix_rank}${a.rank_deficient ? "（列秩不足，部分原特征不能唯一反演）" : "（列满秩，原特征可唯一反演）"}。`
          + (reds ? `<br/>冗余成比例通道对：${reds}——这些通道读数不一致时会判冲突。` : "<br/>未发现系数成比例的冗余通道对。"));
      } catch (e) {
        showRecipeMsg("err", "校验失败：<br/>" + esc(e.message).replace(/\n/g, "<br/>"));
      }
    });

    $("cwSubmitRecipeBtn").addEventListener("click", async () => {
      let payload;
      try { payload = collectRecipePayload(); }
      catch (e) { showRecipeMsg("err", "表单校验未通过：" + esc(e.message)); return; }
      const btn = $("cwSubmitRecipeBtn");
      btn.disabled = true;
      try {
        const r = await api("/api/collector/recipes", { method: "POST", body: JSON.stringify(payload) });
        renderRecipeForm(r.recipe.channels);
        await loadState();
        const a = r.analysis || {};
        showRecipeMsg("ok", `✅ ${esc(r.message)}<br/>配方矩阵秩 ${a.matrix_rank || r.recipe.matrix_rank}；当前生效配方：<b>${esc(r.active_recipe_id)}</b>。`);
        toast(`配方 ${r.recipe.recipe_id} 已生效`);
      } catch (e) {
        const detail = e.message;
        showRecipeMsg("err", `❌ 新配方校验失败，<b>原配方 ${esc(state.cw ? state.cw.active_recipe_id : "?")} 继续生效</b>：<br/>${esc(detail).replace(/\n/g, "<br/>")}`);
        await loadState(); // 确认生效指针未变、失败记录已出现
      } finally {
        btn.disabled = false;
      }
    });

    $("cwLoadMissingBtn").addEventListener("click", async () => {
      try {
        const demo = await ensureDemo();
        $("cwBatchJson").value = JSON.stringify(demo.missing_batch, null, 2);
        $("cwBatchName").value = demo.missing_batch.batch_name || "";
        setBatchMsg("已载入「缺测仍可出分」样例 5 行（4 行出分 + 1 行信息不足对照）。请先确保示例配方已生效，再点击「接单并处理批次」。", "ok");
        toast("已载入缺测样例批次");
      } catch (e) { toast("载入样例失败：" + e.message, "err"); }
    });

    $("cwLoadConflictBtn").addEventListener("click", async () => {
      try {
        const demo = await ensureDemo();
        $("cwBatchJson").value = JSON.stringify(demo.conflict_batch, null, 2);
        $("cwBatchName").value = demo.conflict_batch.batch_name || "";
        setBatchMsg("已载入「冗余通道冲突」样例 3 行（2 行冲突 + 1 行全部相容对照）。", "ok");
        toast("已载入冲突样例批次");
      } catch (e) { toast("载入样例失败：" + e.message, "err"); }
    });

    $("cwRunDemoAllBtn").addEventListener("click", runDemoAll);

    $("cwSubmitBatchBtn").addEventListener("click", async () => {
      let payload;
      try { payload = parseBatchText(); }
      catch (e) { setBatchMsg(e.message, "err"); toast(e.message, "err"); return; }
      const btn = $("cwSubmitBatchBtn");
      btn.disabled = true;
      try {
        await submitBatchPayload(payload);
      } catch (e) {
        setBatchMsg("接单失败：" + e.message, "err");
        toast("批次接单失败：" + e.message, "err");
      } finally {
        btn.disabled = false;
      }
    });

    $("cwRowFilter").addEventListener("click", (e) => {
      const btn = e.target.closest(".cw-filter-btn");
      if (!btn) return;
      state.filter = btn.dataset.filter;
      state.offset = 0;
      document.querySelectorAll("#cwRowFilter .cw-filter-btn").forEach((b) => b.classList.toggle("active", b === btn));
      renderResult();
    });
    $("cwRefreshRowsBtn").addEventListener("click", () => renderResult());
    $("cwPrevPageBtn").addEventListener("click", () => {
      state.offset = Math.max(0, state.offset - PAGE_LIMIT);
      renderResult();
    });
    $("cwNextPageBtn").addEventListener("click", () => {
      state.offset += PAGE_LIMIT;
      renderResult();
    });
  }

  // 从当前 DOM 回收配方通道（添加/删除前保留用户已填内容）。
  function collectFormChannelsDom() {
    const m = state.cw && state.cw.active_model;
    const k = m ? m.feature_names.length : 4;
    return Array.from(document.querySelectorAll("#cwRecipeForm .cw-ch-row")).map((row) => ({
      name: row.querySelector(".cw-ch-name").value.trim(),
      coefficients: Array.from(row.querySelectorAll(".cw-coeff-input")).map((inp) => Number(inp.value) || 0),
      offset: Number(row.querySelector(".cw-offset-input").value) || 0,
    })).map((ch) => {
      while (ch.coefficients.length < k) ch.coefficients.push(0);
      ch.coefficients = ch.coefficients.slice(0, k);
      return ch;
    });
  }

  async function init() {
    bind();
    try {
      await loadState();
      // 预取样例（失败不阻塞页面）。
      ensureDemo().catch(() => {});
      // 若页面刷新时已有在途批次，自动续看最近一个未完成批次。
      const running = (state.cw.recent_batches || []).find((b) => b.status === "accepted" || b.status === "processing");
      if (running) { state.selectedId = running.batch_id; selectBatch(running.batch_id); watchBatch(running.batch_id); }
    } catch (e) {
      const box = $("cwModelCard");
      if (box) box.innerHTML = `<span class="cw-msg cw-msg-err">无法加载采集器状态：${esc(e.message)}（请确认后端已启动）</span>`;
    }
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
