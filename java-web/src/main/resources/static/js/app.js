const state = {
    audit: null,
    dsPage: 1,
    dsPageSize: 12,
    training: null,
    robustness: null,
    explainability: null,
    history: null,
    charts: {}
};

const MODULE_TITLES = {
    "mod-dashboard": "Panel Principal",
    "mod-dataset": "Gestión del Dataset",
    "mod-preprocessing": "Preprocesamiento de Datos",
    "mod-training": "Entrenamiento y Comparación ML",
    "mod-predict": "Clasificación Automática de Reclamos",
    "mod-robustness": "Análisis de Perturbación y Robustez",
    "mod-explainability": "Análisis de Explicabilidad",
    "mod-history": "Historial y Reportes"
};

function toggleSidebar() {
    document.getElementById("sidebar").classList.toggle("open");
}

function showModule(moduleId, btn) {
    document.querySelectorAll(".module-section").forEach(el => el.classList.remove("active"));
    document.getElementById(moduleId).classList.add("active");
    document.querySelectorAll(".nav-btn").forEach(b => b.classList.remove("active"));
    if (btn) btn.classList.add("active");
    document.getElementById("topbar-title").textContent = MODULE_TITLES[moduleId] || "SUNASS-ML";
    if (window.innerWidth < 992) {
        document.getElementById("sidebar").classList.remove("open");
    }
    if (moduleId === "mod-history") loadHistory();
}

function showModuleById(moduleId) {
    const btn = document.querySelector(`.nav-btn[data-module="${moduleId}"]`);
    showModule(moduleId, btn);
}

function sanitizeErrorMessage(msg) {
    const text = String(msg ?? "").trim();
    if (!text) return "Ocurrió un error inesperado al comunicarse con el servidor.";
    if (/<\s*(!doctype|html|head|style|body)\b/i.test(text)) {
        return "El servicio remoto devolvió una página de error HTML (posible HTTP 502/503 o reinicio del servicio en Render) en lugar de JSON.";
    }
    return text.length > 500 ? text.slice(0, 500) + "..." : text;
}

function showAlert(message, type = "success") {
    const box = document.getElementById("global-alert-container");
    const wrapper = document.createElement("div");
    wrapper.className = `alert alert-${type} alert-dismissible fade show`;
    wrapper.innerHTML = `${escapeHtml(sanitizeErrorMessage(message))}<button type="button" class="btn-close" data-bs-dismiss="alert"></button>`;
    box.innerHTML = "";
    box.appendChild(wrapper);
    if (type === "danger" || type === "warning") {
        box.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
}

function setProgress(active, text = "Procesando...") {
    const el = document.getElementById("global-progress");
    document.getElementById("global-progress-text").textContent = text;
    el.classList.toggle("d-none", !active);
}

function escapeHtml(val) {
    return String(val ?? "")
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;");
}

function destroyChart(key) {
    if (state.charts[key]) {
        state.charts[key].destroy();
        delete state.charts[key];
    }
}

async function apiFetch(url, options = {}) {
    const res = await fetch(url, options);
    const rawText = await res.text();
    let data = {};
    if (rawText && !/^\s*</.test(rawText)) {
        try {
            data = JSON.parse(rawText);
        } catch (_) {
            data = {};
        }
    }
    if (!res.ok) {
        if (data.error || data.detail) {
            throw new Error(sanitizeErrorMessage(data.error || data.detail));
        }
        if (/<\s*(!doctype|html|head|style|body)\b/i.test(rawText)) {
            throw new Error(`Error HTTP ${res.status}: el servidor devolvió HTML (posible error 502/503 de gateway o servicio ML apagado).`);
        }
        throw new Error(rawText ? sanitizeErrorMessage(`Error HTTP ${res.status}: ${rawText}`) : `Error HTTP ${res.status}`);
    }
    return data;
}

async function refreshAllState() {
    try {
        const health = await apiFetch("/api/health");
        const jBadge = document.getElementById("badge-java-status");
        const pBadge = document.getElementById("badge-python-status");
        jBadge.className = "badge text-bg-success";
        jBadge.textContent = "Java API: UP";
        const pyUp = health.pythonMl && health.pythonMl.status === "UP";
        pBadge.className = `badge ${pyUp ? "text-bg-success" : "text-bg-danger"}`;
        pBadge.textContent = pyUp ? "Python ML: UP" : "Python ML: DOWN";
        document.getElementById("sidebar-status-line").textContent = pyUp ? "Conectado al motor ML" : "Motor Python desconectado";

        if (!pyUp && health.pythonMl && health.pythonMl.error) {
            showAlert(`Motor Python ML desconectado: ${health.pythonMl.error}`, "warning");
        }

        const dash = await apiFetch("/api/dashboard");
        updateDashboardUI(dash);
        await loadHistory();
    } catch (err) {
        showAlert(err.message, "danger");
    }
}

function updateDashboardUI(dash) {
    const ds = dash.latestDataset;
    const tr = dash.latestTraining;
    const ml = dash.mlStatus || {};

    if (ds) {
        document.getElementById("kpi-records").textContent = Number(ds.rowCount || 0).toLocaleString();
        document.getElementById("kpi-dataset-name").textContent = ds.filename;
        document.getElementById("kpi-target-name").textContent = `Objetivo: ${ds.targetColumn}`;
        const summary = ds.summary || {};
        const dist = summary.category_distribution || {};
        document.getElementById("kpi-categories").textContent = Object.keys(dist).length || "-";
        renderPieChart("chart-dash-classes", dist);
    }

    if (tr) {
        document.getElementById("kpi-winner").textContent = tr.winningAlgorithm || "Pendiente";
        document.getElementById("kpi-train-status").textContent = "Entrenado y evaluado";
        document.getElementById("kpi-last-run").textContent = tr.executedAt ? String(tr.executedAt).replace("T", " ").slice(0, 19) : "-";
        renderDashModelsChart(tr.metrics || []);
        if (!state.training && tr.metrics) {
            renderTrainingComparison({
                winning_algorithm: tr.winningAlgorithm,
                winning_reason: tr.winningReason,
                metrics: tr.metrics,
                preprocessing_summary: tr.preprocessing
            });
        }
    }
    document.getElementById("kpi-claims-count").textContent = `${dash.classificationCount || 0} reclamos clasificados`;

    if (ml.dataset_audit && !state.audit) {
        state.audit = ml.dataset_audit;
        renderDatasetAudit(ml.dataset_audit);
    }
    if (ml.training_result && ml.training_result.known_empresas) {
        populateEmpresasDatalist(ml.training_result.known_empresas);
    }
}

function populateEmpresasDatalist(empresas) {
    const dl = document.getElementById("empresas-datalist");
    dl.innerHTML = (empresas || []).map(e => `<option value="${escapeHtml(e)}">`).join("");
}

function renderPieChart(canvasId, distObj) {
    const labels = Object.keys(distObj || {});
    const values = Object.values(distObj || {});
    if (!labels.length) return;
    destroyChart(canvasId);
    const ctx = document.getElementById(canvasId);
    state.charts[canvasId] = new Chart(ctx, {
        type: "doughnut",
        data: {
            labels,
            datasets: [{
                data: values,
                backgroundColor: ["#0f2d59", "#0ea5e9", "#2563eb", "#64748b", "#16a34a"]
            }]
        },
        options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { position: "bottom" } } }
    });
}

function renderDashModelsChart(metrics) {
    if (!metrics || !metrics.length) return;
    destroyChart("chart-dash-models");
    const labels = metrics.map(m => m.algorithm);
    state.charts["chart-dash-models"] = new Chart(document.getElementById("chart-dash-models"), {
        type: "bar",
        data: {
            labels,
            datasets: [
                { label: "Accuracy", data: metrics.map(m => m.accuracy), backgroundColor: "#0f2d59" },
                { label: "F1-Macro", data: metrics.map(m => m.f1_macro), backgroundColor: "#0ea5e9" }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: { y: { min: 0, max: 1 } }
        }
    });
}

async function loadOfficialDataset() {
    try {
        setProgress(true, "Cargando y auditando el dataset oficial SUNASS...");
        const audit = await apiFetch("/api/dataset/load-official", { method: "POST" });
        state.audit = audit;
        state.dsPage = 1;
        renderDatasetAudit(audit);
        showAlert(`Dataset oficial cargado: ${audit.row_count} registros y ${audit.col_count} columnas.`, "success");
        await refreshAllState();
        showModuleById("mod-dataset");
    } catch (err) {
        showAlert(err.message, "danger");
    } finally {
        setProgress(false);
    }
}

document.getElementById("form-upload-dataset").addEventListener("submit", async (e) => {
    e.preventDefault();
    const fileInput = document.getElementById("dataset-file-input");
    if (!fileInput.files.length) return;
    const formData = new FormData();
    formData.append("file", fileInput.files[0]);
    const targetCol = document.getElementById("dataset-target-input").value.trim();
    if (targetCol) formData.append("targetColumn", targetCol);

    try {
        setProgress(true, "Analizando estructura y calidad del dataset...");
        const audit = await apiFetch("/api/dataset/upload", { method: "POST", body: formData });
        state.audit = audit;
        state.dsPage = 1;
        renderDatasetAudit(audit);
        showAlert(`Dataset '${audit.filename}' auditado correctamente (${audit.row_count} registros).`, "success");
        await refreshAllState();
    } catch (err) {
        showAlert(err.message, "danger");
    } finally {
        setProgress(false);
    }
});

function renderDatasetAudit(audit) {
    document.getElementById("dataset-audit-panel").classList.remove("d-none");
    document.getElementById("ds-dims").textContent = `${audit.row_count.toLocaleString()} × ${audit.col_count}`;
    document.getElementById("ds-nulls").textContent = audit.total_nulls;
    document.getElementById("ds-dups").textContent = audit.exact_duplicates;
    document.getElementById("ds-target").textContent = `${audit.target_column} (${audit.target_categories} clases)`;

    const warnBox = document.getElementById("ds-warnings-box");
    const warnings = [];
    if (audit.leakage_warnings) warnings.push(...audit.leakage_warnings);
    if (audit.domain_note) warnings.push(audit.domain_note);
    if (audit.whitespace_inconsistencies && Object.keys(audit.whitespace_inconsistencies).length) {
        warnings.push("Inconsistencias de espacios detectadas y normalizadas: " + JSON.stringify(audit.whitespace_inconsistencies));
    }
    warnBox.innerHTML = warnings.map(w => `<div class="alert alert-warning py-2 mb-2 small">${escapeHtml(w)}</div>`).join("");

    const colBody = document.querySelector("#tbl-ds-columns tbody");
    colBody.innerHTML = (audit.columns_info || []).map(c => {
        const topStr = Object.entries(c.top_values || {}).slice(0, 3).map(([k, v]) => `${k} (${v})`).join(", ");
        return `<tr>
            <td class="fw-semibold">${escapeHtml(c.name)}</td>
            <td>${escapeHtml(c.inferred_type)}</td>
            <td>${c.non_null_count}</td>
            <td>${c.null_count}</td>
            <td>${c.unique_count}</td>
            <td>${c.high_cardinality ? '<span class="badge text-bg-warning">Sí</span>' : '<span class="badge text-bg-light">No</span>'}</td>
            <td class="small">${escapeHtml(topStr)}</td>
        </tr>`;
    }).join("");

    renderPieChart("chart-ds-dist", audit.category_distribution || {});

    const hcAudit = audit.high_cardinality_audit || {};
    let hcHtml = "<strong>Auditoría de Alta Cardinalidad (Empresa / Localidad / Materia):</strong><ul class='mb-0 mt-1'>";
    for (const [col, info] of Object.entries(hcAudit)) {
        if (info.present) {
            hcHtml += `<li><strong>${col}</strong>: ${info.unique_categories} categorías únicas (${info.rare_count} poco frecuentes con &le; 5 registros).</li>`;
        } else {
            hcHtml += `<li><strong>${col}</strong>: <span class="text-muted">${escapeHtml(info.note)}</span></li>`;
        }
    }
    hcHtml += "</ul>";
    document.getElementById("ds-high-card-audit").innerHTML = hcHtml;

    if (hcAudit.EMPRESA_PRESTADORA && hcAudit.EMPRESA_PRESTADORA.present) {
        const epsList = Object.keys(hcAudit.EMPRESA_PRESTADORA.top_10 || {});
        if (epsList.length) populateEmpresasDatalist(epsList);
    }

    renderDatasetTable();
}

function renderDatasetTable() {
    if (!state.audit || !state.audit.preview_rows) return;
    const rows = state.audit.preview_rows;
    const q = (document.getElementById("ds-search").value || "").toLowerCase();
    const filtered = q ? rows.filter(r => JSON.stringify(r).toLowerCase().includes(q)) : rows;
    const totalPages = Math.max(1, Math.ceil(filtered.length / state.dsPageSize));
    if (state.dsPage > totalPages) state.dsPage = totalPages;
    const start = (state.dsPage - 1) * state.dsPageSize;
    const slice = filtered.slice(start, start + state.dsPageSize);

    const cols = rows.length ? Object.keys(rows[0]) : [];
    document.querySelector("#tbl-ds-preview thead").innerHTML = `<tr>${cols.map(c => `<th>${escapeHtml(c)}</th>`).join("")}</tr>`;
    document.querySelector("#tbl-ds-preview tbody").innerHTML = slice.map(r =>
        `<tr>${cols.map(c => `<td>${escapeHtml(r[c])}</td>`).join("")}</tr>`
    ).join("");
    document.getElementById("ds-page-info").textContent = `Mostrando ${slice.length} de ${filtered.length} registros previsualizados (Página ${state.dsPage}/${totalPages})`;
}

function changeDsPage(delta) {
    state.dsPage = Math.max(1, state.dsPage + delta);
    renderDatasetTable();
}

function goToPreprocessAndTrain() {
    showModuleById("mod-preprocessing");
    runPreprocessAndTrain();
}

document.getElementById("form-preprocess").addEventListener("submit", async (e) => {
    e.preventDefault();
    await runPreprocessAndTrain();
});

async function runPreprocessAndTrain() {
    const payload = {
        min_freq: parseInt(document.getElementById("prep-min-freq").value || "5", 10),
        top_k: parseInt(document.getElementById("prep-top-k").value || "50", 10),
        test_size: parseFloat(document.getElementById("prep-test-size").value || "0.20"),
        drop_duplicates: document.getElementById("prep-dedup").checked
    };
    try {
        setProgress(true, "Ejecutando preprocesamiento disperso y entrenando SVM Lineal, KNN y Árbol de Decisión...");
        const res = await apiFetch("/api/ml/train", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload)
        });
        state.training = res;
        renderPreprocessingSummary(res.preprocessing_summary);
        renderTrainingComparison(res);
        if (res.explainability) renderExplainability(res.explainability);
        if (res.known_empresas) populateEmpresasDatalist(res.known_empresas);
        showAlert(`Entrenamiento completado. Algoritmo ganador: ${res.winning_algorithm}.`, "success");
        await refreshAllState();
    } catch (err) {
        showAlert(err.message, "danger");
    } finally {
        setProgress(false);
    }
}

function renderPreprocessingSummary(prep) {
    if (!prep) return;
    document.getElementById("prep-results-panel").classList.remove("d-none");
    const db = prep.dimensions_before || {};
    const da = prep.dimensions_after_encoding || {};
    document.getElementById("prep-dims-before").textContent = `${db.rows} × ${db.columns}`;
    document.getElementById("prep-feats-gen").textContent = da.features_generated;
    document.getElementById("prep-split-info").textContent = `Train: ${da.train_rows} | Test: ${da.test_rows}`;
    document.getElementById("prep-sparsity").textContent = `${Number(prep.sparsity_percentage).toFixed(2)} %`;
    document.getElementById("prep-mem-info").textContent = `${prep.memory_sparse_kb} KB CSR (ahorro ${prep.memory_savings_pct}% vs densa)`;
    document.getElementById("prep-time").textContent = `${prep.preprocessing_time_ms} ms`;

    const cardBody = document.querySelector("#tbl-prep-cardinality tbody");
    cardBody.innerHTML = Object.entries(prep.cardinality_summary || {}).map(([col, info]) => `
        <tr>
            <td class="fw-semibold">${escapeHtml(col)}</td>
            <td>${info.original_categories}</td>
            <td>${info.retained_categories}</td>
            <td>${info.grouped_into_otros}</td>
        </tr>
    `).join("");

    document.getElementById("prep-technical-notes").innerHTML = `
        <ul class="mb-0 small">
            <li><strong>Formato de matriz:</strong> ${escapeHtml(prep.matrix_format)} (${prep.nnz_train} valores no nulos en entrenamiento).</li>
            <li><strong>Columnas excluidas por fuga de datos (data leakage):</strong> ${escapeHtml((prep.excluded_leakage_columns || []).join(", ") || "Ninguna")}</li>
            <li><strong>Variables categóricas codificadas:</strong> ${escapeHtml((prep.categorical_columns_used || []).join(", "))}</li>
            <li><strong>Variables numéricas escaladas (MaxAbsScaler, conserva dispersión):</strong> ${escapeHtml((prep.numeric_columns_used || []).join(", "))}</li>
            <li><strong>División estratificada:</strong> ${prep.stratified_split ? "Sí" : "No"} | Duplicados eliminados: ${prep.duplicates_removed}</li>
        </ul>
    `;
}

function renderTrainingComparison(res) {
    if (!res || !res.metrics) return;
    renderPreprocessingSummary(res.preprocessing_summary);
    document.getElementById("training-empty-state").classList.add("d-none");
    document.getElementById("training-results-panel").classList.remove("d-none");

    document.getElementById("win-algo-name").textContent = res.winning_algorithm;
    document.getElementById("win-algo-reason").textContent = res.winning_reason || "";

    const byAlgo = {};
    res.metrics.forEach(m => { byAlgo[m.algorithm] = m; });
    const algos = ["SVM Lineal", "KNN", "Árbol de Decisión"];
    const rows = [
        ["Accuracy", m => m.accuracy.toFixed(4)],
        ["Precision (Macro)", m => m.precision_macro.toFixed(4)],
        ["Precision (Weighted)", m => m.precision_weighted.toFixed(4)],
        ["Recall (Macro)", m => m.recall_macro.toFixed(4)],
        ["Recall (Weighted)", m => m.recall_weighted.toFixed(4)],
        ["F1-Score (Macro)", m => m.f1_macro.toFixed(4)],
        ["F1-Score (Weighted)", m => m.f1_weighted.toFixed(4)],
        ["Validación Cruzada (Acc)", m => m.cv_accuracy_mean !== null ? `${Number(m.cv_accuracy_mean).toFixed(4)} (${m.cv_folds}-fold)` : "N/A"],
        ["Tiempo de entrenamiento (ms)", m => `${m.train_time_ms} ms`],
        ["Tiempo de inferencia (ms)", m => `${m.inference_time_ms} ms`],
        ["Mejores parámetros", m => JSON.stringify(m.best_params || {})],
        ["Explicabilidad", m => m.explainability]
    ];

    document.querySelector("#tbl-algo-compare tbody").innerHTML = rows.map(([label, fn]) => `
        <tr>
            <td class="fw-semibold">${escapeHtml(label)}</td>
            ${algos.map(a => `<td>${byAlgo[a] ? escapeHtml(fn(byAlgo[a])) : "-"}</td>`).join("")}
        </tr>
    `).join("");

    // Gráficos comparativos
    destroyChart("chart-cmp-acc");
    state.charts["chart-cmp-acc"] = new Chart(document.getElementById("chart-cmp-acc"), {
        type: "bar",
        data: {
            labels: res.metrics.map(m => m.algorithm),
            datasets: [{ label: "Accuracy", data: res.metrics.map(m => m.accuracy), backgroundColor: ["#0f2d59", "#0284c7", "#2563eb"] }]
        },
        options: { responsive: true, maintainAspectRatio: false, scales: { y: { min: 0, max: 1 } } }
    });

    destroyChart("chart-cmp-f1");
    state.charts["chart-cmp-f1"] = new Chart(document.getElementById("chart-cmp-f1"), {
        type: "bar",
        data: {
            labels: res.metrics.map(m => m.algorithm),
            datasets: [
                { label: "F1-Macro", data: res.metrics.map(m => m.f1_macro), backgroundColor: "#0f2d59" },
                { label: "F1-Weighted", data: res.metrics.map(m => m.f1_weighted), backgroundColor: "#0ea5e9" }
            ]
        },
        options: { responsive: true, maintainAspectRatio: false, scales: { y: { min: 0, max: 1 } } }
    });

    destroyChart("chart-cmp-time");
    state.charts["chart-cmp-time"] = new Chart(document.getElementById("chart-cmp-time"), {
        type: "bar",
        data: {
            labels: res.metrics.map(m => m.algorithm),
            datasets: [
                { label: "Entrenamiento (ms)", data: res.metrics.map(m => m.train_time_ms), backgroundColor: "#0f2d59" },
                { label: "Inferencia (ms)", data: res.metrics.map(m => m.inference_time_ms), backgroundColor: "#16a34a" }
            ]
        },
        options: { responsive: true, maintainAspectRatio: false }
    });

    // Matrices de confusión e informe por clase
    const cmContainer = document.getElementById("confusion-matrices-row");
    cmContainer.innerHTML = res.metrics.map(m => {
        const labels = m.class_labels || [];
        const cm = m.confusion_matrix || [];
        const cmRows = cm.map((row, i) => `<tr><th>${escapeHtml(labels[i])}</th>${row.map(v => `<td class="text-center fw-semibold">${v}</td>`).join("")}</tr>`).join("");
        const repRows = labels.map(lbl => {
            const cr = (m.classification_report || {})[lbl] || {};
            return `<tr><td>${escapeHtml(lbl)}</td><td>${Number(cr.precision || 0).toFixed(3)}</td><td>${Number(cr.recall || 0).toFixed(3)}</td><td>${Number(cr["f1-score"] || 0).toFixed(3)}</td><td>${cr.support || 0}</td></tr>`;
        }).join("");
        return `
        <div class="col-lg-4">
            <div class="panel-card h-100">
                <div class="card-header">${escapeHtml(m.algorithm)} — Matriz de Confusión</div>
                <div class="card-body table-responsive">
                    <table class="table table-sm table-bordered mb-3">
                        <thead><tr><th>Real \\ Pred</th>${labels.map(l => `<th class="small">${escapeHtml(l)}</th>`).join("")}</tr></thead>
                        <tbody>${cmRows}</tbody>
                    </table>
                    <div class="small fw-semibold mb-1">Informe por clase</div>
                    <table class="table table-sm table-striped mb-0">
                        <thead><tr><th>Clase</th><th>Prec</th><th>Rec</th><th>F1</th><th>Sop</th></tr></thead>
                        <tbody>${repRows}</tbody>
                    </table>
                </div>
            </div>
        </div>`;
    }).join("");
}

document.getElementById("form-predict").addEventListener("submit", async (e) => {
    e.preventDefault();
    const payload = {
        expediente: document.getElementById("pred-expediente").value.trim(),
        empresa_prestadora: document.getElementById("pred-empresa").value.trim(),
        fecha_referencia: document.getElementById("pred-fecha").value.trim(),
        algorithm: document.getElementById("pred-algorithm").value || null
    };
    try {
        setProgress(true, "Aplicando preprocesamiento y clasificando reclamo...");
        const res = await apiFetch("/api/ml/predict", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload)
        });
        renderPredictionResult(res);
        showAlert("Reclamo clasificado y registrado en el historial.", "success");
        await loadHistory();
    } catch (err) {
        showAlert(err.message, "danger");
    } finally {
        setProgress(false);
    }
});

function renderPredictionResult(res) {
    const confPct = (Number(res.confidence || 0) * 100).toFixed(1);
    const probsHtml = Object.entries(res.class_probabilities || {})
        .map(([k, v]) => `<div class="d-flex justify-content-between small mb-1"><span>${escapeHtml(k)}</span><strong>${(v * 100).toFixed(1)}%</strong></div>`)
        .join("");

    let localHtml = "";
    const le = res.local_explanation || {};
    if (le.type === "decision_path") {
        localHtml = `<div class="small"><strong>Ruta de decisión (Árbol):</strong><ul class="mb-0">${(le.steps || []).map(s => `<li>${escapeHtml(s)}</li>`).join("")}</ul></div>`;
    } else if (le.type === "svm_contributions") {
        localHtml = `<div class="small"><strong>Factores con mayor peso (SVM):</strong><ul class="mb-0">${(le.top_contributions || []).map(c => `<li>${escapeHtml(c.feature)}: ${c.contribution}</li>`).join("")}</ul></div>`;
    } else if (le.type === "knn_neighbors") {
        localHtml = `<div class="small"><strong>Vecinos históricos más cercanos (KNN):</strong><ul class="mb-0">${(le.neighbors || []).map(n => `<li>${escapeHtml(n.expediente)} (${escapeHtml(n.empresa_prestadora)}) &rarr; <strong>${escapeHtml(n.category)}</strong> (dist=${n.distance})</li>`).join("")}</ul></div>`;
    }

    document.getElementById("predict-result-box").innerHTML = `
        <div class="d-flex align-items-center justify-content-between flex-wrap gap-2 mb-3">
            <div>
                <span class="text-muted small">Categoría Sugerida</span>
                <h4 class="fw-bold text-primary mb-0">${escapeHtml(res.predicted_category)}</h4>
            </div>
            <div class="text-end">
                <span class="badge text-bg-primary">${escapeHtml(res.algorithm_used)}</span>
                <div class="fw-bold mt-1">Confianza: ${confPct}%</div>
            </div>
        </div>
        <div class="progress mb-3" style="height: 10px;">
            <div class="progress-bar bg-primary" style="width: ${confPct}%"></div>
        </div>
        <div class="alert alert-light border small mb-3">${escapeHtml(res.routing_suggestion)}</div>
        <div class="row g-3">
            <div class="col-md-5"><div class="p-2 bg-light rounded border">${probsHtml}</div></div>
            <div class="col-md-7"><div class="p-2 bg-light rounded border">${localHtml}</div></div>
        </div>
    `;
}

document.getElementById("form-robustness").addEventListener("submit", async (e) => {
    e.preventDefault();
    const payload = {
        target_feature: document.getElementById("rob-feature").value,
        scenario: document.getElementById("rob-scenario").value,
        perturbation_rate: parseFloat(document.getElementById("rob-rate").value || "0.30")
    };
    try {
        setProgress(true, "Simulando perturbaciones sobre copia del conjunto de prueba...");
        const res = await apiFetch("/api/ml/robustness", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload)
        });
        renderRobustnessResults(res);
        showAlert(`Análisis de robustez completado. Algoritmo más estable: ${res.overall_most_stable_algorithm}.`, "success");
    } catch (err) {
        showAlert(err.message, "danger");
    } finally {
        setProgress(false);
    }
});

function renderRobustnessResults(res) {
    document.getElementById("robustness-results-panel").classList.remove("d-none");
    document.getElementById("rob-summary-banner").innerHTML =
        `<strong>Variable perturbada:</strong> ${escapeHtml(res.target_feature)} (${Math.round(res.perturbation_rate * 100)}%) &nbsp;|&nbsp; ` +
        `<strong>Algoritmo más estable:</strong> ${escapeHtml(res.overall_most_stable_algorithm)}<br>` +
        `<small>${escapeHtml(res.methodology_note)}</small>`;

    const tbody = document.querySelector("#tbl-robustness tbody");
    const rowsHtml = [];
    const chartLabels = [];
    const f1DropByAlgo = { "SVM Lineal": [], "KNN": [], "Árbol de Decisión": [] };

    (res.scenarios || []).forEach(sc => {
        chartLabels.push(sc.scenario_label);
        (sc.results || []).forEach(r => {
            if (f1DropByAlgo[r.algorithm]) f1DropByAlgo[r.algorithm].push(r.f1_perturbed);
            rowsHtml.push(`<tr>
                <td>${escapeHtml(sc.scenario_label)}</td>
                <td class="fw-semibold">${escapeHtml(r.algorithm)}</td>
                <td>${r.accuracy_original.toFixed(4)}</td>
                <td>${r.accuracy_perturbed.toFixed(4)}</td>
                <td class="${r.accuracy_variation_pct < 0 ? 'text-danger fw-semibold' : ''}">${r.accuracy_variation_pct}%</td>
                <td>${r.f1_original.toFixed(4)}</td>
                <td>${r.f1_perturbed.toFixed(4)}</td>
                <td class="${r.f1_variation_pct < 0 ? 'text-danger fw-semibold' : ''}">${r.f1_variation_pct}%</td>
                <td>${sc.processing_time_ms} ms</td>
            </tr>`);
        });
    });
    tbody.innerHTML = rowsHtml.join("");

    destroyChart("chart-robustness");
    state.charts["chart-robustness"] = new Chart(document.getElementById("chart-robustness"), {
        type: "bar",
        data: {
            labels: chartLabels,
            datasets: [
                { label: "SVM Lineal (F1 Perturbado)", data: f1DropByAlgo["SVM Lineal"], backgroundColor: "#0f2d59" },
                { label: "KNN (F1 Perturbado)", data: f1DropByAlgo["KNN"], backgroundColor: "#0ea5e9" },
                { label: "Árbol de Decisión (F1 Perturbado)", data: f1DropByAlgo["Árbol de Decisión"], backgroundColor: "#16a34a" }
            ]
        },
        options: { responsive: true, maintainAspectRatio: false, scales: { y: { min: 0, max: 1 } } }
    });
}

function renderExplainability(exp) {
    if (!exp) return;
    document.getElementById("explainability-panel").classList.remove("d-none");
    document.getElementById("exp-disclaimer").textContent = exp.disclaimer || "";

    const dt = exp.decision_tree || {};
    document.getElementById("exp-dt-rules").textContent = dt.rules_text || "";
    document.getElementById("exp-dt-tree").innerHTML = renderTreeNodeHtml(dt.tree_structure);

    const dtImps = (dt.top_importances || []).slice(0, 10);
    destroyChart("chart-exp-dt");
    state.charts["chart-exp-dt"] = new Chart(document.getElementById("chart-exp-dt"), {
        type: "bar",
        data: {
            labels: dtImps.map(i => i.feature),
            datasets: [{ label: "Importancia (Gini/Entropy)", data: dtImps.map(i => i.importance), backgroundColor: "#0f2d59" }]
        },
        options: { indexAxis: "y", responsive: true, maintainAspectRatio: false }
    });

    const svm = exp.svm_linear || {};
    const svmImps = (svm.global_importance || []).slice(0, 10);
    destroyChart("chart-exp-svm");
    state.charts["chart-exp-svm"] = new Chart(document.getElementById("chart-exp-svm"), {
        type: "bar",
        data: {
            labels: svmImps.map(i => i.feature),
            datasets: [{ label: "Magnitud Media |Coef|", data: svmImps.map(i => i.mean_abs_weight), backgroundColor: "#0ea5e9" }]
        },
        options: { indexAxis: "y", responsive: true, maintainAspectRatio: false }
    });

    const svmClassesBox = document.getElementById("exp-svm-classes");
    svmClassesBox.innerHTML = Object.entries(svm.per_class_top_weights || {}).map(([cls, list]) => `
        <div class="mb-2">
            <div class="fw-bold small text-primary">${escapeHtml(cls)}</div>
            <div class="small">${list.slice(0, 5).map(w => `<span class="badge text-bg-light border me-1 mb-1">${escapeHtml(w.feature)}: ${w.weight}</span>`).join("")}</div>
        </div>
    `).join("");

    const knn = exp.knn || {};
    document.getElementById("exp-knn-meta").textContent = `Configuración óptima: k=${knn.n_neighbors}, métrica=${knn.metric}, pesos=${knn.weights}`;
    document.querySelector("#tbl-exp-knn tbody").innerHTML = (knn.sample_test_neighbors || []).map(n => `
        <tr>
            <td>${n.distance}</td>
            <td>${escapeHtml(n.expediente)}</td>
            <td>${escapeHtml(n.empresa_prestadora)}</td>
            <td><span class="badge text-bg-info">${escapeHtml(n.actual_category)}</span></td>
        </tr>
    `).join("");
}

function renderTreeNodeHtml(node) {
    if (!node) return "";
    if (node.is_leaf) {
        return `<div class="tree-node"><span class="tree-badge tree-leaf">Hoja &rarr; ${escapeHtml(node.predicted_class)} (n=${node.samples})</span></div>`;
    }
    return `
        <div class="tree-node">
            <span class="tree-badge">${escapeHtml(node.feature)} &le; ${node.threshold} (n=${node.samples}, pred=${escapeHtml(node.predicted_class)})</span>
            <div class="ms-2">
                <div class="small text-muted mt-1">Sí (&le; ${node.threshold}):</div>
                ${renderTreeNodeHtml(node.left)}
                <div class="small text-muted mt-1">No (&gt; ${node.threshold}):</div>
                ${renderTreeNodeHtml(node.right)}
            </div>
        </div>
    `;
}

async function loadHistory() {
    try {
        const hist = await apiFetch("/api/history");
        state.history = hist;
        renderHistoryTables();
    } catch (ignored) {
    }
}

function renderHistoryTables() {
    const hist = state.history;
    if (!hist) return;

    document.querySelector("#tbl-hist-trainings tbody").innerHTML = (hist.trainings || []).map(t => `
        <tr>
            <td>#${t.id}</td>
            <td>${escapeHtml(t.targetColumn)}</td>
            <td class="fw-bold text-primary">${escapeHtml(t.winningAlgorithm)}</td>
            <td>${t.trainRows} / ${t.testRows}</td>
            <td>${t.featuresGenerated}</td>
            <td>${Number(t.matrixSparsityPct || 0).toFixed(2)}%</td>
            <td>${escapeHtml(String(t.executedAt || "").replace("T", " ").slice(0, 19))}</td>
        </tr>
    `).join("");

    const q = (document.getElementById("hist-claims-search").value || "").toLowerCase();
    const claims = (hist.classifications || []).filter(c => !q || JSON.stringify(c).toLowerCase().includes(q));
    document.querySelector("#tbl-hist-claims tbody").innerHTML = claims.map(c => `
        <tr>
            <td>#${c.id}</td>
            <td>${escapeHtml(c.expediente)}</td>
            <td>${escapeHtml(c.empresaPrestadora)}</td>
            <td>${escapeHtml(c.algorithmUsed)}</td>
            <td><span class="badge text-bg-primary">${escapeHtml(c.predictedCategory)}</span></td>
            <td>${((c.confidence || 0) * 100).toFixed(1)}%</td>
            <td>${escapeHtml(String(c.createdAt || "").replace("T", " ").slice(0, 19))}</td>
        </tr>
    `).join("");
}

window.addEventListener("DOMContentLoaded", refreshAllState);
