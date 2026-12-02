/* Two-Stage Improved v2 — Interactive Step-by-Step Pipeline Walkthrough Client */
(function () {
  "use strict";

  const state = {
    app: null,
    report: null,
    activeStep: 1,
    viewMode: "focus", // "focus" | "all"
    showAll32: false,
    autoPlayTimer: null,
    currentSplit: "validation",
    currentPos: 0,
    uploadedDataUrl: null,
    uploadedName: null,
    activeCuratedId: null,
    splitItems: [],
  };

  const $ = (id) => document.getElementById(id);

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function pct(val, digits = 1) {
    if (typeof val !== "number" || Number.isNaN(val)) return "-";
    return (val * 100).toFixed(digits) + "%";
  }

  function imgUrl(kind, pos, size = 384) {
    const ds = encodeURIComponent(state.app?.active_dataset || "");
    return `/api/image?kind=${encodeURIComponent(kind)}&pos=${pos}&size=${size}&ds=${ds}`;
  }

  function currentQueryImageUrl(size = 512) {
    if (state.report?.query?.kind === "external" && state.uploadedDataUrl) {
      return state.uploadedDataUrl;
    }
    const q = state.report?.query;
    if (q && (q.kind === "validation" || q.kind === "test")) {
      return imgUrl(q.kind, q.position, size);
    }
    return imgUrl(state.currentSplit, state.currentPos, size);
  }

  function setLoading(show, msg = "Đang chạy suy luận trên GPU từ checkpoint thật…") {
    $("loadingText").textContent = msg;
    $("loadingBar").classList.toggle("hidden", !show);
    $("btnRunPredict").disabled = show;
  }

  async function apiGet(url) {
    const res = await fetch(url);
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    return data;
  }

  async function apiPost(url, payload) {
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    return data;
  }

  /* ---------------- Auto-Play & Step Navigation ---------------- */
  function stopAutoPlay() {
    if (state.autoPlayTimer) {
      clearInterval(state.autoPlayTimer);
      state.autoPlayTimer = null;
    }
    const btn = $("btnAutoPlay");
    btn.classList.remove("playing");
    btn.textContent = "▶ Tự động đi từng bước";
  }

  function toggleAutoPlay() {
    if (state.autoPlayTimer) {
      stopAutoPlay();
      return;
    }
    setViewMode("focus");
    if (state.activeStep >= 5) setStep(1);
    const btn = $("btnAutoPlay");
    btn.classList.add("playing");
    btn.textContent = "⏸ Tạm dừng trình chiếu";
    state.autoPlayTimer = setInterval(() => {
      if (state.activeStep < 5) {
        setStep(state.activeStep + 1);
      } else {
        stopAutoPlay();
      }
    }, 3400);
  }

  function setViewMode(mode) {
    state.viewMode = mode;
    const ws = $("workspace");
    ws.classList.toggle("mode-focus", mode === "focus");
    ws.classList.toggle("mode-all", mode === "all");
    $("modeFocus").classList.toggle("active", mode === "focus");
    $("modeAll").classList.toggle("active", mode === "all");
    if (state.report) {
      requestAnimationFrame(() => {
        drawStep1Overlay();
        drawStep4Heatmaps();
      });
    }
  }

  function setStep(step) {
    const clamped = Math.max(1, Math.min(5, step));
    state.activeStep = clamped;
    $("stepIndicator").textContent = `Bước ${clamped} / 5`;

    document.querySelectorAll(".step-node").forEach((el) => {
      const s = Number(el.dataset.step);
      el.classList.toggle("active", s === clamped);
      el.classList.toggle("done", s < clamped);
    });

    document.querySelectorAll(".step-panel").forEach((el) => {
      const s = Number(el.dataset.step);
      el.classList.toggle("active", s === clamped);
    });

    if (state.viewMode === "all") {
      const panel = $(`panelStep${clamped}`);
      if (panel) panel.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }

    updateNarration();
    requestAnimationFrame(() => {
      if (clamped === 1 || state.viewMode === "all") drawStep1Overlay();
      if (clamped === 4 || state.viewMode === "all") drawStep4Heatmaps();
    });
  }

  function updateNarration() {
    const r = state.report;
    const s = state.activeStep;
    $("narrationStepTag").textContent = `BƯỚC ${s} / 5`;
    if (!r) {
      $("narrationText").textContent = "Chọn một ví dụ chọn lọc hoặc tải ảnh lên để bắt đầu quan sát quy trình 5 bước.";
      return;
    }
    const q = r.query;
    const s2 = r.step2_stage1;
    const s3 = r.step3_stage2_v2;
    const s4 = r.step4_patch_fusion;
    const v2 = r.step5_comparison.models[0];
    const v2nc = r.step5_comparison.models[1];

    if (s === 1) {
      const truthTxt = q.target ? `nhãn thật là "${q.target}"` : "là ảnh tải lên (không có nhãn thật)";
      $("narrationText").textContent =
        `Ảnh đầu vào ${r.dataset_title} (${q.original_size[0]}×${q.original_size[1]}, ${truthTxt}) được Resize 256×256, chuẩn hóa ImageNet và chia thành lưới 16×16 = 256 patch token (384-D). Kho ứng viên cố định gồm ${s2.pool_size} ảnh train.`;
    } else if (s === 2) {
      const sameTxt =
        s2.same_class_in_topk != null
          ? ` Có ${s2.same_class_in_topk}/${s2.topk_count} ảnh trong Top-32 cùng lớp "${q.target}".`
          : "";
      $("narrationText").textContent =
        `GĐ1 (Frozen DINOv3) quét độ tương đồng cosine qua toàn bộ ${s2.pool_size} ảnh pool trong ${s2.latency_ms.toFixed(1)} ms để lọc nhanh Top-${s2.topk_count} ứng viên gần nhất. Hạng #1 GĐ1 là "${s2.top1.label}" (cos=${s2.top1.frozen_cos.toFixed(3)}).${sameTxt}`;
    } else if (s === 3) {
      const sel = s3.selected;
      const moveTxt = s3.reranked
        ? `GĐ2 ĐẢO HẠNG: kéo ảnh "${sel.label}" từ GĐ1 #${sel.stage1_rank} lên #1 (vượt qua "${s3.stage1_top1.label}")`
        : `GĐ2 giữ vững ảnh "${sel.label}" ở vị trí #1`;
      $("narrationText").textContent =
        `NÂNG CẤP CỐT LÕI V2 — Residual Cosine (${s3.w_frozen.toFixed(2)}·cos_Frozen + ${s3.logit_scale.toFixed(2)}·cos_Selector): ${moveTxt} với điểm tổng ${sel.v2_fused_score.toFixed(2)}. Xem bảng đối chiếu phía dưới để thấy Two-Stage gốc bị thiên lệch norm và TACS bài báo bị sụp đổ hubness!`;
    } else if (s === 4) {
      const sw = s4.same_weights_comparison;
      const deltaStr =
        sw.target_prob_delta != null
          ? ` Xác suất lớp thật thay đổi ${(sw.target_prob_delta >= 0 ? "+" : "") + (sw.target_prob_delta * 100).toFixed(1)} điểm % khi ghép Context.`
          : "";
      $("narrationText").textContent =
        `GĐ3 ghép ${s4.query_tokens} patch Query + ${s4.context_tokens} patch Context (cộng role_v2) thành chuỗi ${s4.total_tokens} token đưa qua 12 tầng ViT-S/16 (trọng số EMA).${deltaStr}`;
    } else {
      $("narrationText").textContent = r.step5_comparison.summary_text;
    }
  }

  /* ---------------- Canvas Overlays (Step 1 Grid & Step 4 Real 16x16 Heatmap) ---------------- */
  function computeContainRect(imgEl, canvasW, canvasH) {
    const nw = imgEl.naturalWidth || 1;
    const nh = imgEl.naturalHeight || 1;
    const scale = Math.min(canvasW / nw, canvasH / nh);
    const dw = nw * scale;
    const dh = nh * scale;
    return { x: (canvasW - dw) / 2, y: (canvasH - dh) / 2, w: dw, h: dh };
  }

  function drawStep1Overlay() {
    const canvas = $("step1GridCanvas");
    const img = $("step1QueryImg");
    if (!canvas || !img) return;
    const rect = canvas.getBoundingClientRect();
    if (rect.width < 10 || rect.height < 10) return;
    canvas.width = Math.round(rect.width);
    canvas.height = Math.round(rect.height);
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    if (!$("togglePatchGrid").checked) return;
    const box = computeContainRect(img, canvas.width, canvas.height);
    ctx.strokeStyle = "rgba(56, 189, 248, 0.45)";
    ctx.lineWidth = 1;
    for (let i = 0; i <= 16; i++) {
      const gx = box.x + (box.w * i) / 16;
      const gy = box.y + (box.h * i) / 16;
      ctx.beginPath();
      ctx.moveTo(gx, box.y);
      ctx.lineTo(gx, box.y + box.h);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(box.x, gy);
      ctx.lineTo(box.x + box.w, gy);
      ctx.stroke();
    }
    ctx.strokeStyle = "rgba(37, 99, 235, 0.9)";
    ctx.lineWidth = 2;
    ctx.strokeRect(box.x, box.y, box.w, box.h);
  }

  function heatColor(v) {
    // Smooth warm scientific palette (deep blue -> emerald -> amber -> bright coral)
    const t = Math.max(0, Math.min(1, v));
    let r, g, b;
    if (t < 0.35) {
      const u = t / 0.35;
      r = Math.round(15 + 20 * u);
      g = Math.round(45 + 110 * u);
      b = Math.round(130 + 80 * u);
    } else if (t < 0.7) {
      const u = (t - 0.35) / 0.35;
      r = Math.round(35 + 210 * u);
      g = Math.round(155 + 65 * u);
      b = Math.round(210 - 150 * u);
    } else {
      const u = (t - 0.7) / 0.3;
      r = Math.round(245 + 10 * u);
      g = Math.round(220 - 140 * u);
      b = Math.round(60 - 40 * u);
    }
    const alpha = 0.12 + 0.55 * Math.pow(t, 1.35);
    return `rgba(${r},${g},${b},${alpha.toFixed(3)})`;
  }

  function drawHeatmapOnCanvas(canvasId, imgId, grid) {
    const canvas = $(canvasId);
    const img = $(imgId);
    if (!canvas || !img) return;
    const rect = canvas.getBoundingClientRect();
    if (rect.width < 10 || rect.height < 10) return;
    canvas.width = Math.round(rect.width);
    canvas.height = Math.round(rect.height);
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    if (!$("togglePatchHeatmap").checked || !Array.isArray(grid) || grid.length !== 16) return;
    const box = computeContainRect(img, canvas.width, canvas.height);
    const cw = box.w / 16;
    const ch = box.h / 16;
    for (let r = 0; r < 16; r++) {
      for (let c = 0; c < 16; c++) {
        ctx.fillStyle = heatColor(grid[r][c]);
        ctx.fillRect(box.x + c * cw, box.y + r * ch, cw + 0.5, ch + 0.5);
      }
    }
    ctx.strokeStyle = "rgba(255,255,255,0.22)";
    ctx.lineWidth = 0.6;
    for (let i = 0; i <= 16; i += 4) {
      const gx = box.x + (box.w * i) / 16;
      const gy = box.y + (box.h * i) / 16;
      ctx.beginPath();
      ctx.moveTo(gx, box.y);
      ctx.lineTo(gx, box.y + box.h);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(box.x, gy);
      ctx.lineTo(box.x + box.w, gy);
      ctx.stroke();
    }
  }

  function drawStep4Heatmaps() {
    if (!state.report) return;
    const s4 = state.report.step4_patch_fusion;
    drawHeatmapOnCanvas("step4QueryHeat", "step4QueryImg", s4.query_patch_cls_cos);
    drawHeatmapOnCanvas("step4CtxHeat", "step4CtxImg", s4.context_patch_cls_cos);
  }

  /* ---------------- Render State & Controls ---------------- */
  function renderAppState() {
    const app = state.app;
    if (!app) return;

    // Dataset switcher
    const sw = $("datasetSwitcher");
    sw.innerHTML = app.datasets
      .map(
        (ds) =>
          `<button class="ds-tab ${ds.key === app.active_dataset ? "active" : ""}" data-ds="${ds.key}" type="button" title="${escapeHtml(ds.subtitle)}">${escapeHtml(ds.title)} (${ds.num_classes})</button>`
      )
      .join("");
    sw.querySelectorAll(".ds-tab").forEach((btn) => {
      btn.addEventListener("click", () => switchDataset(btn.dataset.ds));
    });

    // Hardware pill
    const m = app.metadata;
    const devLabel = m.device.toUpperCase() + (m.amp ? " · AMP" : "");
    $("hardwarePill").textContent = `${devLabel} · Weights Frozen · Verified SHA-256`;

    // Curated buttons
    const cur = $("curatedPills");
    cur.innerHTML = (app.curated_examples || [])
      .map(
        (ex) =>
          `<button class="curated-btn tone-${ex.tone} ${state.activeCuratedId === ex.id ? "active" : ""}" data-id="${ex.id}" title="${escapeHtml(ex.description)}" type="button">${escapeHtml(ex.label)}</button>`
      )
      .join("");
    cur.querySelectorAll(".curated-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const ex = app.curated_examples.find((x) => x.id === btn.dataset.id);
        if (!ex) return;
        state.activeCuratedId = ex.id;
        state.currentSplit = ex.split;
        state.currentPos = ex.position;
        $("splitSelect").value = ex.split;
        $("posInput").value = ex.position;
        updateMaxPosLabel();
        highlightCurated();
        runSplitPredict(ex.split, ex.position);
      });
    });

    // Class dropdown
    const csel = $("classSelect");
    csel.innerHTML =
      `<option value="">Nhảy tới lớp (${app.classes.length} lớp)…</option>` +
      app.classes.map((c) => `<option value="${escapeHtml(c)}">${escapeHtml(c)}</option>`).join("");

    updateMaxPosLabel();

    // Provenance footer
    const ck = m.checkpoints;
    $("footerProvenance").textContent =
      `Dataset: ${m.dataset_title} | Pool: ${m.pool_size} | Val: ${m.validation_size} | Test: ${m.test_size} | ` +
      `v2 SHA256: ${ck.two_stage_v2.sha256.slice(0, 12)}… (ep ${ck.two_stage_v2.epoch}, val ${(ck.two_stage_v2.val_accuracy * 100).toFixed(2)}%) | ` +
      `w_frozen=${m.learned_frozen_weight} · scale=${m.learned_logit_scale} | weights_updated=False`;
  }

  function highlightCurated() {
    document.querySelectorAll(".curated-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.id === state.activeCuratedId);
    });
  }

  function updateMaxPosLabel() {
    const m = state.app?.metadata;
    if (!m) return;
    const maxN = state.currentSplit === "validation" ? m.validation_size : m.test_size;
    $("posInput").max = Math.max(0, maxN - 1);
    $("posMaxLabel").textContent = `/ ${maxN - 1}`;
  }

  /* ---------------- Render Full 5-Step Report ---------------- */
  function renderReport(r) {
    state.report = r;
    $("btnExportJson").disabled = false;

    const q = r.query;
    const s1 = r.step1_input;
    const s2 = r.step2_stage1;
    const s3 = r.step3_stage2_v2;
    const s4 = r.step4_patch_fusion;
    const s5 = r.step5_comparison;
    const v2Row = s5.models[0];

    // Stepper mini summaries
    $("stepperMeta1").textContent = q.target ? `Nhãn: ${q.target}` : "Ảnh tải lên (custom)";
    $("stepperMeta2").textContent = `${s2.pool_size}→${s2.topk_count} · ${s2.latency_ms.toFixed(1)} ms`;
    $("stepperMeta3").textContent = s3.reranked
      ? `Đảo #${s3.selected.stage1_rank}→#1 (${s3.selected.label})`
      : `Giữ #1 (${s3.selected.label})`;
    $("stepperMeta4").textContent = `${s4.total_tokens} tok · ${r.timings_ms.stage3_v2_task.toFixed(1)} ms`;
    const vTag = v2Row.correct === true ? "ĐÚNG" : v2Row.correct === false ? "SAI" : "Custom";
    $("stepperMeta5").textContent = `${v2Row.prediction} (${pct(v2Row.confidence)}) · ${vTag}`;

    // ---- STEP 1 ----
    const qImgUrl = currentQueryImageUrl(512);
    const s1Img = $("step1QueryImg");
    s1Img.onload = () => drawStep1Overlay();
    s1Img.src = qImgUrl;
    $("step1Caption").textContent = `${q.filename || "Query"} · Gốc ${q.original_size[0]}×${q.original_size[1]} px`;

    const splitLabel = q.kind === "validation" ? `Validation (#${q.position})` : q.kind === "test" ? `Test độc lập (#${q.position})` : "Ảnh riêng (Custom Upload)";
    $("step1MetaList").innerHTML = `
      <dt>Bộ dữ liệu</dt><dd>${escapeHtml(r.dataset_title)} (${s1.num_classes} lớp)</dd>
      <dt>Nguồn ảnh</dt><dd>${escapeHtml(splitLabel)}</dd>
      <dt>Nhãn thật (Ground Truth)</dt><dd>${q.target ? `<strong style="color:var(--emerald)">${escapeHtml(q.target)}</strong>` : "<span style='color:var(--amber)'>Không có (ảnh ngoài tập)</span>"}</dd>
      <dt>Kích thước gốc</dt><dd>${q.original_size[0]} × ${q.original_size[1]} px → 256 × 256 px</dd>
      <dt>Lưới Patch Token</dt><dd>16 × 16 = 256 patch tokens (384-D)</dd>
      <dt>Kho ứng viên (Pool)</dt><dd>${s1.pool_size} ảnh train cố định (tách biệt hoàn toàn)</dd>
      <dt>SHA-256 ảnh RGB</dt><dd>${escapeHtml((q.rgb_sha256 || "").slice(0, 20))}…</dd>
    `;
    const warnEl = $("step1ExternalWarn");
    if (q.warning) {
      warnEl.textContent = q.warning;
      warnEl.classList.remove("hidden");
    } else {
      warnEl.classList.add("hidden");
    }

    // ---- STEP 2 ----
    $("step2Stats").innerHTML = `
      <span class="stat-chip">Kho: ${s2.pool_size} ảnh</span>
      <span class="stat-chip">Giữ: Top-${s2.topk_count}</span>
      <span class="stat-chip">Thời gian: ${s2.latency_ms.toFixed(1)} ms</span>
      ${s2.same_class_in_topk != null ? `<span class="stat-chip" style="border-color:var(--emerald-border);background:var(--emerald-soft);color:#065f46">Cùng lớp trong Top-32: ${s2.same_class_in_topk}/32</span>` : ""}
    `;
    $("step2Funnel").innerHTML = `
      <div class="funnel-box">
        <div class="funnel-k">1. Mã hóa Query (Frozen DINOv3)</div>
        <div class="funnel-v">384-D (L2=1.0)</div>
        <div class="funnel-s">Encoder cố định từ baseline</div>
      </div>
      <div class="funnel-box">
        <div class="funnel-k">2. Quét toàn bộ kho ứng viên</div>
        <div class="funnel-v">${s2.pool_size} ảnh</div>
        <div class="funnel-s">Cosine pool: [${s2.pool_cos_min.toFixed(2)} .. ${s2.pool_cos_max.toFixed(2)}] (median ${s2.pool_cos_median.toFixed(2)})</div>
      </div>
      <div class="funnel-box">
        <div class="funnel-k">3. Ngưỡng lọc Top-32</div>
        <div class="funnel-v">${s2.topk_min_cos.toFixed(3)} – ${s2.topk_max_cos.toFixed(3)}</div>
        <div class="funnel-s">Hạng #1 GĐ1: ${escapeHtml(s2.top1.label)}</div>
      </div>
      <div class="funnel-box" style="border-color:var(--emerald-border);background:var(--emerald-soft)">
        <div class="funnel-k">4. Vị trí của ảnh v2 chọn sau GĐ2</div>
        <div class="funnel-v" style="color:var(--emerald)">GĐ1 #${s3.selected.stage1_rank} → GĐ2 #1</div>
        <div class="funnel-s">${escapeHtml(s3.selected.label)} (cos=${s3.selected.frozen_cos.toFixed(3)})</div>
      </div>
    `;
    renderStep2Gallery();

    // ---- STEP 3 ----
    $("valWFrozen").textContent = s3.w_frozen.toFixed(2);
    $("valLogitScale").textContent = s3.logit_scale.toFixed(2);
    $("step3Stats").innerHTML = `
      <span class="stat-chip">${s3.reranked ? `🔄 Đảo hạng: GĐ1 #${s3.selected.stage1_rank} → #1 (+${s3.rank_delta})` : "✓ Giữ GĐ1 #1"}</span>
      <span class="stat-chip">Cách hạng #2: +${s3.score_margin_to_2nd.toFixed(3)}</span>
      <span class="stat-chip">${s3.latency_ms.toFixed(1)} ms</span>
    `;
    renderStep3Decomp(s3);
    renderStep3Contrast(s3);

    // ---- STEP 4 ----
    const s4q = $("step4QueryImg");
    const s4c = $("step4CtxImg");
    s4q.onload = () => drawStep4Heatmaps();
    s4c.onload = () => drawStep4Heatmaps();
    s4q.src = qImgUrl;
    s4c.src = imgUrl("pool", s3.selected.pool_position, 384);
    $("step4QueryFoot").textContent = q.target ? `Query: ${q.target}` : "Query (ảnh tải lên)";
    $("step4CtxFoot").textContent = `Context v2: ${s3.selected.label} (GĐ1 #${s3.selected.stage1_rank}→#1)`;
    $("step4VitMeta").textContent =
      `Chuỗi đầu vào: ${s4.prefix_tokens} prefix + ${s4.query_tokens} query + ${s4.context_tokens} ctx = ${s4.total_tokens} tokens × ${s4.embed_dim}-D | ‖role_v2‖ = ${s4.context_role_norm.toFixed(3)}`;

    const sw = s4.same_weights_comparison;
    if (sw.target_prob_delta != null) {
      const sign = sw.target_prob_delta >= 0 ? "+" : "";
      $("step4DeltaBadge").textContent =
        `P(nhãn thật "${q.target}"): ${(sw.target_prob_without_context * 100).toFixed(1)}% (bỏ ctx) → ${(sw.target_prob_with_context * 100).toFixed(1)}% (có ctx) | Δ = ${sign}${(sw.target_prob_delta * 100).toFixed(1)} điểm %`;
    } else {
      $("step4DeltaBadge").textContent = "So sánh trực tiếp trên cùng bộ trọng số EMA v2";
    }
    renderStep4Ablation(sw, s3.reranked);

    // ---- STEP 5 ----
    $("step5TimingBadge").innerHTML = `
      <span class="stat-chip" style="border-color:var(--emerald-border);background:var(--emerald-soft);color:#065f46">Tổng thời gian v2: ${r.timings_ms.total_v2.toFixed(1)} ms</span>
      <span class="stat-chip">Chạy cả 5 mô hình: ${r.timings_ms.total_all.toFixed(1)} ms</span>
    `;
    const verd = $("step5Verdict");
    verd.className = `verdict-banner verdict-${s5.summary_tone}`;
    verd.textContent = s5.summary_text;

    $("step5TruthLabel").textContent = q.target ? `Nhãn thật: ${q.target}` : "Ảnh tải lên (không có nhãn thật)";
    $("step5Top5Bars").innerHTML = v2Row.top5
      .map((item, idx) => {
        const isTruth = q.target && item.label === q.target;
        return `
          <div class="prob-row">
            <div class="prob-lbl ${isTruth ? "is-truth" : ""}" title="${escapeHtml(item.label)}">
              ${idx + 1}. ${escapeHtml(item.label)} ${isTruth ? "✓" : ""}
            </div>
            <div class="prob-track">
              <div class="prob-fill ${idx === 0 ? "is-top1" : ""}" style="width:${(item.probability * 100).toFixed(2)}%"></div>
            </div>
            <div class="prob-val">${(item.probability * 100).toFixed(1)}%</div>
          </div>
        `;
      })
      .join("");

    $("step5PairPreview").innerHTML = `
      <div class="pair-item">
        <img src="${qImgUrl}" alt="Query" />
        <div class="pair-cap">Ảnh Query</div>
        <div class="pair-sub">${q.target ? `Nhãn: ${escapeHtml(q.target)}` : "Ảnh tải lên"}</div>
      </div>
      <div class="pair-item">
        <img src="${imgUrl("pool", s3.selected.pool_position, 320)}" alt="Context v2" />
        <div class="pair-cap">Context v2 chọn</div>
        <div class="pair-sub">${escapeHtml(s3.selected.label)} (GĐ1 #${s3.selected.stage1_rank}→#1)</div>
      </div>
    `;

    renderStep5CompareTable(s5.models);
    renderBenchmarkTable(s5.benchmark, "step5BenchTitle", "step5BenchBody", "step5McNemar");
    updateNarration();
    requestAnimationFrame(() => {
      if ($("step1QueryImg").complete) drawStep1Overlay();
      if ($("step4QueryImg").complete || $("step4CtxImg").complete) drawStep4Heatmaps();
    });
  }

  function renderStep2Gallery() {
    const r = state.report;
    if (!r) return;
    const cands = r.step3_stage2_v2.candidates;
    const limit = state.showAll32 ? cands.length : Math.min(16, cands.length);
    $("btnToggleAll32").textContent = state.showAll32 ? "Thu gọn Top-16" : `Hiện đủ cả ${cands.length} ứng viên`;

    $("step2Gallery").innerHTML = cands
      .slice(0, limit)
      .map((c) => {
        const cls = ["cand-card"];
        if (c.same_class_as_query === true) cls.push("same-cls");
        if (c.is_v2_selected) cls.push("is-v2-sel");
        const badges = [];
        if (c.is_v2_selected) badges.push('<span class="mini-badge mb-v2">★ GĐ2 v2 CHỌN</span>');
        if (c.is_stage1_top1) badges.push('<span class="mini-badge mb-s1">GĐ1 #1</span>');
        if (c.is_orig_ts_selected) badges.push('<span class="mini-badge mb-ts">TS cũ</span>');
        if (c.is_paper_tacs_selected) badges.push('<span class="mini-badge mb-pp">Paper</span>');
        const barW = Math.max(4, Math.min(100, c.frozen_cos * 100));
        return `
          <div class="${cls.join(" ")}">
            <div class="cand-thumb-wrap">
              <img src="${imgUrl("pool", c.pool_position, 220)}" alt="${escapeHtml(c.label)}" loading="lazy" />
              <span class="cand-rank-tag">#${c.stage1_rank}</span>
              <div class="cand-badges">${badges.join("")}</div>
            </div>
            <div class="cand-body">
              <div class="cand-label" title="${escapeHtml(c.label)}">${escapeHtml(c.label)}</div>
              <div class="cand-score-row">
                <span>cos1=${c.frozen_cos.toFixed(3)}</span>
                <span>GĐ2 #${c.stage2_v2_rank}</span>
              </div>
              <div class="mini-bar-track"><div class="mini-bar-fill" style="width:${barW.toFixed(1)}%"></div></div>
            </div>
          </div>
        `;
      })
      .join("");
  }

  function renderStep3Decomp(s3) {
    const sorted = [...s3.candidates].sort((a, b) => a.stage2_v2_rank - b.stage2_v2_rank).slice(0, 10);
    const maxTotal = Math.max(1.0, ...sorted.map((c) => Math.max(0, c.frozen_contrib) + Math.max(0, c.selector_contrib)));

    $("step3DecompList").innerHTML = sorted
      .map((c) => {
        const fPos = Math.max(0, c.frozen_contrib);
        const sPos = Math.max(0, c.selector_contrib);
        const fPct = ((fPos / maxTotal) * 100).toFixed(1);
        const sPct = ((sPos / maxTotal) * 100).toFixed(1);
        let shiftHtml = `<span class="shift-pill shift-same">GĐ1 #${c.stage1_rank} (giữ)</span>`;
        if (c.rank_shift > 0) {
          shiftHtml = `<span class="shift-pill shift-up">GĐ1 #${c.stage1_rank} → #${c.stage2_v2_rank} (↑+${c.rank_shift})</span>`;
        } else if (c.rank_shift < 0) {
          shiftHtml = `<span class="shift-pill shift-down">GĐ1 #${c.stage1_rank} → #${c.stage2_v2_rank} (↓${c.rank_shift})</span>`;
        }
        const sameBadge =
          c.same_class_as_query === true
            ? ' <span style="color:var(--emerald);font-weight:800" title="Cùng lớp với Query">✓</span>'
            : "";

        return `
          <div class="decomp-row ${c.is_v2_selected ? "is-winner" : ""}">
            <div class="decomp-rank">#${c.stage2_v2_rank}</div>
            <img class="decomp-thumb" src="${imgUrl("pool", c.pool_position, 140)}" alt="${escapeHtml(c.label)}" />
            <div class="decomp-info">
              <div class="decomp-label" title="${escapeHtml(c.label)}">${escapeHtml(c.label)}${sameBadge}</div>
              ${shiftHtml}
            </div>
            <div class="stacked-bar-area">
              <div class="stacked-track">
                <div class="seg-frozen" style="width:${fPct}%" title="Neo Frozen: ${c.frozen_contrib.toFixed(2)}">+${c.frozen_contrib.toFixed(2)}</div>
                <div class="seg-selector" style="width:${sPct}%" title="Selector Cosine: ${c.selector_contrib.toFixed(2)}">${c.selector_contrib >= 0 ? "+" : ""}${c.selector_contrib.toFixed(2)}</div>
              </div>
              <div class="stacked-sub">cos_Frz=${c.frozen_cos.toFixed(3)} · cos_Sel=${c.selector_cos.toFixed(3)}</div>
            </div>
            <div class="decomp-total">
              <div class="decomp-score-big">${c.v2_fused_score.toFixed(2)}</div>
              <div class="decomp-prob">p = ${(c.v2_softmax_prob * 100).toFixed(1)}%</div>
            </div>
          </div>
        `;
      })
      .join("");
  }

  function renderStep3Contrast(s3) {
    const sel = s3.selected;
    const ts = s3.old_selectors_contrast.two_stage_orig;
    const pp = s3.old_selectors_contrast.tacs_paper;

    function sameTag(flag) {
      if (flag === true) return '<span class="pill pill-emerald">Cùng lớp ✓</span>';
      if (flag === false) return '<span class="pill pill-red">Khác lớp ✗</span>';
      return '<span class="pill pill-amber">Ảnh riêng</span>';
    }

    $("step3ContrastGrid").innerHTML = `
      <div class="contrast-box c-v2">
        <div class="contrast-head">
          <span class="contrast-title" style="color:var(--emerald)">★ Two-Stage Improved v2</span>
          ${sameTag(sel.same_class_as_query)}
        </div>
        <div class="contrast-body">
          <img class="contrast-img" src="${imgUrl("pool", sel.pool_position, 220)}" alt="${escapeHtml(sel.label)}" />
          <div class="contrast-meta">
            <div><b>Chọn:</b> ${escapeHtml(sel.label)}</div>
            <div><b>Thứ hạng:</b> GĐ1 #${sel.stage1_rank} → GĐ2 #1</div>
            <div><b>Điểm v2:</b> ${sel.v2_fused_score.toFixed(2)} (cos1=${sel.frozen_cos.toFixed(3)}, cos2=${sel.selector_cos.toFixed(3)})</div>
            <div><b>Chuẩn hóa L2:</b> Có (loại bỏ norm bias)</div>
          </div>
        </div>
        <div class="contrast-note">Kết hợp neo Frozen DINOv3 + Selector Cosine chuẩn hóa L2 giúp chọn đúng ngữ cảnh đa dạng và bám sát lớp thật.</div>
      </div>

      <div class="contrast-box c-ts">
        <div class="contrast-head">
          <span class="contrast-title" style="color:var(--amber)">Two-Stage Gốc (Dot Top-1)</span>
          ${sameTag(ts.same_class_as_query)}
        </div>
        <div class="contrast-body">
          <img class="contrast-img" src="${imgUrl("pool", ts.pool_position, 220)}" alt="${escapeHtml(ts.label)}" />
          <div class="contrast-meta">
            <div><b>Chọn:</b> ${escapeHtml(ts.label)}</div>
            <div><b>Hạng GĐ1:</b> #${ts.stage1_rank} / 32 (cos1=${ts.frozen_cos.toFixed(3)})</div>
            <div><b>Dot chưa chuẩn hóa:</b> ${ts.dot_score.toFixed(1)}</div>
            <div><b>Độ dài vector ‖e_c‖:</b> ${ts.cand_norm.toFixed(2)} (P${(ts.norm_percentile * 100).toFixed(0)} trong Top-32)</div>
          </div>
        </div>
        <div class="contrast-note">Chấm tích vô hướng chưa chuẩn hóa nên dễ bị hút vào các ứng viên có độ dài vector ‖e_c‖ lớn bất thường.</div>
      </div>

      <div class="contrast-box c-pp">
        <div class="contrast-head">
          <span class="contrast-title" style="color:var(--red)">TACS Đúng Bài báo (Full Pool)</span>
          ${sameTag(pp.same_class_as_query)}
        </div>
        <div class="contrast-body">
          <img class="contrast-img" src="${imgUrl("pool", pp.pool_position, 220)}" alt="${escapeHtml(pp.label)}" />
          <div class="contrast-meta">
            <div><b>Chọn:</b> ${escapeHtml(pp.label)}</div>
            <div><b>Hạng GĐ1 toàn pool:</b> #${pp.stage1_rank_full_pool} (${pp.in_stage1_topk ? "trong Top-32" : "ngoài Top-32!"})</div>
            <div><b>Dot toàn pool:</b> ${pp.dot_score.toFixed(1)} (cos1=${pp.frozen_cos.toFixed(3)})</div>
            <div><b>Độ dài ‖e_c‖:</b> ${pp.cand_norm.toFixed(2)} (P${(pp.norm_percentile * 100).toFixed(0)} toàn pool)</div>
          </div>
        </div>
        <div class="contrast-note">Quét dot-product toàn bộ pool không neo Frozen → dễ sụp đổ vào vài ảnh "hub" (trên Pets kẹt 1/736 ảnh duy nhất!).</div>
      </div>
    `;
  }

  function renderStep4Ablation(sw, reranked) {
    const cards = [
      { title: "Có Context v2 (517 tokens)", row: sw.with_context, primary: true },
      { title: "Bỏ Context — CÙNG weights v2 (261 tokens)", row: sw.without_context, primary: false },
    ];
    if (reranked) {
      cards.push({ title: "Nếu giữ GĐ1 #1 — CÙNG weights v2", row: sw.with_stage1_top1, primary: false });
    }
    $("step4AblationGrid").innerHTML = cards
      .map(({ title, row, primary }) => {
        const vc =
          row.correct === true
            ? '<span class="verdict-chip vc-ok">ĐÚNG</span>'
            : row.correct === false
            ? '<span class="verdict-chip vc-err">SAI</span>'
            : '<span class="verdict-chip vc-na">Ảnh riêng</span>';
        const top3Html = row.top5
          .slice(0, 3)
          .map(
            (x) =>
              `<div style="display:flex;justify-content:space-between;font-size:12px;font-family:var(--font-mono);color:var(--text-muted)"><span>${escapeHtml(x.label)}</span><span>${(x.probability * 100).toFixed(1)}%</span></div>`
          )
          .join("");
        return `
          <div class="ablation-card ${primary ? "ab-primary" : ""}">
            <div class="ab-head"><span>${escapeHtml(title)}</span>${vc}</div>
            <div class="ab-pred">${escapeHtml(row.prediction)} <span style="font-size:13px;font-family:var(--font-mono);color:var(--text-muted)">(${(row.confidence * 100).toFixed(1)}%)</span></div>
            <div style="font-size:11.5px;color:var(--text-muted);margin-bottom:6px">${escapeHtml(row.context_note || "")}</div>
            ${top3Html}
          </div>
        `;
      })
      .join("");
  }

  function renderStep5CompareTable(models) {
    $("step5CompareBody").innerHTML = models
      .map((m) => {
        const isV2 = m.key === "two_stage_v2";
        const vc =
          m.correct === true
            ? '<span class="verdict-chip vc-ok">ĐÚNG</span>'
            : m.correct === false
            ? '<span class="verdict-chip vc-err">SAI</span>'
            : '<span class="verdict-chip vc-na">Chưa rõ nhãn</span>';

        let ctxHtml = `<span style="color:var(--text-light);font-size:12px">— Không dùng context —</span>`;
        if (m.context_pool_pos != null) {
          const sameDot =
            m.context_same_class === true
              ? ' <span style="color:var(--emerald)">(cùng lớp ✓)</span>'
              : m.context_same_class === false
              ? ' <span style="color:var(--red)">(khác lớp)</span>'
              : "";
          ctxHtml = `
            <div class="ctx-cell">
              <img class="ctx-mini-img" src="${imgUrl("pool", m.context_pool_pos, 120)}" alt="${escapeHtml(m.context_label)}" />
              <div>
                <div class="ctx-mini-lbl">${escapeHtml(m.context_label)}${sameDot}</div>
                <div class="ctx-mini-sub">GĐ1 #${m.context_stage1_rank ?? "?"} · ${escapeHtml(m.context_note || "")}</div>
              </div>
            </div>
          `;
        }
        return `
          <tr class="${isV2 ? "row-v2" : ""}">
            <td>
              <div class="model-cell-name">${escapeHtml(m.name)}</div>
              <div class="model-cell-sub">${escapeHtml(m.group)} · SHA ${escapeHtml((m.checkpoint_sha256 || "").slice(0, 8))}</div>
            </td>
            <td>${ctxHtml}</td>
            <td><strong>${escapeHtml(m.prediction)}</strong></td>
            <td style="font-family:var(--font-mono);font-weight:700">${(m.confidence * 100).toFixed(1)}%</td>
            <td>${vc}</td>
            <td style="font-family:var(--font-mono)">${m.latency_ms.toFixed(1)} ms</td>
          </tr>
        `;
      })
      .join("");
  }

  function renderBenchmarkTable(bench, titleId, bodyId, mcId) {
    if (!bench) return;
    if (titleId) {
      $(titleId).textContent = `Tổng hợp kết quả chuẩn trên toàn bộ tập Test độc lập (${bench.num_queries.toLocaleString()} ảnh, pool ${bench.pool_size})`;
    }
    $(bodyId).innerHTML = (bench.results || [])
      .map((row) => {
        const isV2 = row.method.includes("Improved v2 (Exact");
        const uniq = row.unique_contexts != null ? `${row.unique_contexts}/${bench.pool_size}` : "—";
        const same = row.same_class_rate_pct != null ? `${row.same_class_rate_pct.toFixed(2)}%` : "—";
        return `
          <tr class="${isV2 ? "row-v2" : ""}">
            <td>${escapeHtml(row.method)}</td>
            <td style="font-family:var(--font-mono);font-weight:700">${row.accuracy_pct.toFixed(2)}% <span style="color:var(--text-light);font-weight:400">(${row.correct}/${row.total})</span></td>
            <td style="font-family:var(--font-mono)">${row.macc_pct.toFixed(2)}%</td>
            <td style="font-family:var(--font-mono)">${row.mean_ce.toFixed(4)}</td>
            <td style="font-family:var(--font-mono)">${uniq}</td>
            <td style="font-family:var(--font-mono)">${same}</td>
          </tr>
        `;
      })
      .join("");

    if (mcId && bench.mcnemar_comparisons) {
      const labels = {
        v2_vs_indep_no_context: "v2 vs No-context",
        v2_vs_orig_two_stage: "v2 vs Two-Stage gốc",
        v2_vs_paper_tacs: "v2 vs TACS bài báo",
        v2_context_vs_same_weights_nc: "v2 Context vs bỏ ctx (cùng weights)",
      };
      $(mcId).innerHTML = Object.entries(labels)
        .filter(([k]) => bench.mcnemar_comparisons[k])
        .map(([k, title]) => {
          const v = bench.mcnemar_comparisons[k];
          const pTxt = v.p_value < 0.0001 ? "p < 1e-4" : `p = ${v.p_value.toFixed(4)}`;
          const sign = v.net_images >= 0 ? "+" : "";
          return `<div class="mc-chip">${title}: <strong>${sign}${v.net_images} ảnh</strong> (+${v.b_helped}/-${v.b_hurt}, ${pTxt})</div>`;
        })
        .join("");
    }
  }

  /* ---------------- Actions ---------------- */
  async function runSplitPredict(split, pos) {
    stopAutoPlay();
    setLoading(true, `Đang chạy suy luận 5 mô hình thật cho ${split} #${pos}…`);
    try {
      state.uploadedDataUrl = null;
      state.uploadedName = null;
      const report = await apiPost("/api/predict", { split, position: pos });
      renderReport(report);
    } catch (err) {
      alert("Lỗi suy luận: " + err.message);
    } finally {
      setLoading(false);
    }
  }

  async function runUploadPredict(file) {
    stopAutoPlay();
    state.activeCuratedId = null;
    highlightCurated();
    const reader = new FileReader();
    reader.onload = async () => {
      state.uploadedDataUrl = reader.result;
      state.uploadedName = file.name;
      setLoading(true, `Đang suy luận ảnh tải lên "${file.name}" qua toàn bộ 5 bước…`);
      try {
        const report = await apiPost("/api/predict_upload", {
          filename: file.name,
          data_url: state.uploadedDataUrl,
        });
        renderReport(report);
        setStep(1);
      } catch (err) {
        alert("Không thể xử lý ảnh tải lên: " + err.message);
      } finally {
        setLoading(false);
      }
    };
    reader.readAsDataURL(file);
  }

  async function switchDataset(datasetKey) {
    if (state.app?.active_dataset === datasetKey) return;
    stopAutoPlay();
    setLoading(true, `Đang chuyển sang ${datasetKey}, xác minh SHA-256 và nạp checkpoint thật…`);
    try {
      state.app = await apiPost("/api/dataset", { dataset: datasetKey });
      const firstCurated = state.app.curated_examples?.[0];
      state.activeCuratedId = firstCurated ? firstCurated.id : null;
      state.currentSplit = firstCurated ? firstCurated.split : "validation";
      state.currentPos = firstCurated ? firstCurated.position : 0;
      $("splitSelect").value = state.currentSplit;
      $("posInput").value = state.currentPos;
      renderAppState();
      await runSplitPredict(state.currentSplit, state.currentPos);
      setStep(1);
    } catch (err) {
      alert("Lỗi chuyển bộ dữ liệu: " + err.message);
    } finally {
      setLoading(false);
    }
  }

  async function jumpToClass(className) {
    if (!className) return;
    try {
      const data = await apiGet(`/api/items?split=${encodeURIComponent(state.currentSplit)}&q=${encodeURIComponent(className)}&limit=50`);
      const exact = data.items.find((x) => x.label.toLowerCase() === className.toLowerCase()) || data.items[0];
      if (!exact) {
        alert(`Không tìm thấy ảnh lớp "${className}" trong tập ${state.currentSplit}.`);
        return;
      }
      state.activeCuratedId = null;
      highlightCurated();
      state.currentPos = exact.position;
      $("posInput").value = exact.position;
      await runSplitPredict(state.currentSplit, exact.position);
    } catch (err) {
      alert("Lỗi lọc lớp: " + err.message);
    }
  }

  function exportJson() {
    if (!state.report) return;
    const blob = new Blob([JSON.stringify(state.report, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    const q = state.report.query;
    a.download = `v2_demo_${state.report.dataset}_${q.kind}_${q.position ?? "custom"}.json`;
    a.click();
    URL.revokeObjectURL(url);
  }

  function openBenchmarkModal() {
    const app = state.app;
    if (!app) return;
    const m = app.metadata;
    const ckRows = Object.entries(m.checkpoints)
      .map(
        ([k, v]) =>
          `<tr><td><strong>${escapeHtml(k)}</strong></td><td style="font-family:var(--font-mono);font-size:12px">${escapeHtml(v.sha256)}</td><td style="font-family:var(--font-mono)">${v.epoch ?? "—"}</td><td style="font-family:var(--font-mono)">${v.val_accuracy != null ? (v.val_accuracy * 100).toFixed(2) + "%" : "—"}</td></tr>`
      )
      .join("");

    $("benchModalBody").innerHTML = `
      <div>
        <h4 style="margin:0 0 8px">1. Kết quả đánh giá độc lập toàn bộ tập Test (${escapeHtml(m.dataset_title)})</h4>
        <div class="table-wrap">
          <table class="compare-table">
            <thead><tr><th>Mô hình</th><th>Test Acc</th><th>Test mAcc</th><th>Mean CE ↓</th><th>Unique Contexts</th><th>Same-Class Rate</th></tr></thead>
            <tbody id="modalBenchBody"></tbody>
          </table>
        </div>
        <div class="mcnemar-row" id="modalMcNemar"></div>
      </div>
      <div>
        <h4 style="margin:0 0 8px">2. Xác minh toàn vẹn Checkpoint (SHA-256)</h4>
        <div class="table-wrap">
          <table class="compare-table">
            <thead><tr><th>Thành phần</th><th>SHA-256 (khóa nguyên vẹn)</th><th>Best Epoch</th><th>Best Val Acc</th></tr></thead>
            <tbody>${ckRows}</tbody>
          </table>
        </div>
      </div>
    `;
    renderBenchmarkTable(app.benchmark, null, "modalBenchBody", "modalMcNemar");
    $("benchModal").classList.remove("hidden");
  }

  /* ---------------- Wire Events & Boot ---------------- */
  function bindEvents() {
    document.querySelectorAll(".step-node").forEach((btn) => {
      btn.addEventListener("click", () => {
        stopAutoPlay();
        setStep(Number(btn.dataset.step));
      });
    });

    $("btnStepPrev").addEventListener("click", () => { stopAutoPlay(); setStep(state.activeStep - 1); });
    $("btnStepNext").addEventListener("click", () => { stopAutoPlay(); setStep(state.activeStep + 1); });
    $("btnAutoPlay").addEventListener("click", toggleAutoPlay);

    $("modeFocus").addEventListener("click", () => setViewMode("focus"));
    $("modeAll").addEventListener("click", () => { stopAutoPlay(); setViewMode("all"); });

    $("togglePatchGrid").addEventListener("change", drawStep1Overlay);
    $("togglePatchHeatmap").addEventListener("change", drawStep4Heatmaps);

    $("btnToggleAll32").addEventListener("click", () => {
      state.showAll32 = !state.showAll32;
      renderStep2Gallery();
    });

    $("splitSelect").addEventListener("change", (e) => {
      state.currentSplit = e.target.value;
      state.currentPos = 0;
      state.activeCuratedId = null;
      highlightCurated();
      $("posInput").value = 0;
      updateMaxPosLabel();
      runSplitPredict(state.currentSplit, 0);
    });

    $("btnPrevImg").addEventListener("click", () => {
      const next = Math.max(0, Number($("posInput").value || 0) - 1);
      state.currentPos = next;
      state.activeCuratedId = null;
      highlightCurated();
      $("posInput").value = next;
      runSplitPredict(state.currentSplit, next);
    });

    $("btnNextImg").addEventListener("click", () => {
      const maxVal = Number($("posInput").max || 0);
      const next = Math.min(maxVal, Number($("posInput").value || 0) + 1);
      state.currentPos = next;
      state.activeCuratedId = null;
      highlightCurated();
      $("posInput").value = next;
      runSplitPredict(state.currentSplit, next);
    });

    $("btnRandomImg").addEventListener("click", () => {
      const maxVal = Number($("posInput").max || 0);
      const rnd = Math.floor(Math.random() * (maxVal + 1));
      state.currentPos = rnd;
      state.activeCuratedId = null;
      highlightCurated();
      $("posInput").value = rnd;
      runSplitPredict(state.currentSplit, rnd);
    });

    $("btnRunPredict").addEventListener("click", () => {
      const val = Math.max(0, Math.min(Number($("posInput").max || 0), Number($("posInput").value || 0)));
      state.currentPos = val;
      $("posInput").value = val;
      state.activeCuratedId = null;
      highlightCurated();
      runSplitPredict(state.currentSplit, val);
    });

    $("posInput").addEventListener("keydown", (e) => {
      if (e.key === "Enter") $("btnRunPredict").click();
    });

    $("classSelect").addEventListener("change", (e) => {
      if (e.target.value) jumpToClass(e.target.value);
    });

    $("fileUpload").addEventListener("change", (e) => {
      const f = e.target.files?.[0];
      if (f) runUploadPredict(f);
      e.target.value = "";
    });

    $("btnExportJson").addEventListener("click", exportJson);
    $("btnBenchmarkModal").addEventListener("click", openBenchmarkModal);
    $("btnCloseModal").addEventListener("click", () => $("benchModal").classList.add("hidden"));
    $("benchModal").addEventListener("click", (e) => {
      if (e.target === $("benchModal")) $("benchModal").classList.add("hidden");
    });

    window.addEventListener("resize", () => {
      drawStep1Overlay();
      drawStep4Heatmaps();
    });

    window.addEventListener("keydown", (e) => {
      if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT" || e.target.tagName === "TEXTAREA") return;
      if (e.key === "ArrowRight") {
        e.preventDefault();
        stopAutoPlay();
        setStep(state.activeStep + 1);
      } else if (e.key === "ArrowLeft") {
        e.preventDefault();
        stopAutoPlay();
        setStep(state.activeStep - 1);
      } else if (e.key === " ") {
        e.preventDefault();
        toggleAutoPlay();
      }
    });
  }

  async function init() {
    bindEvents();
    setLoading(true, "Đang tải trạng thái demo & xác minh checkpoint thật…");
    try {
      state.app = await apiGet("/api/state");
      const first = state.app.curated_examples?.[0];
      state.activeCuratedId = first ? first.id : null;
      state.currentSplit = first ? first.split : "validation";
      state.currentPos = first ? first.position : 0;
      $("splitSelect").value = state.currentSplit;
      $("posInput").value = state.currentPos;
      renderAppState();
      await runSplitPredict(state.currentSplit, state.currentPos);
      setStep(1);
    } catch (err) {
      $("narrationText").textContent = "Không thể kết nối server demo: " + err.message;
    } finally {
      setLoading(false);
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();
