let selectedRunId = null;
let currentJob = null;
let eventSource = null;
let defaultModels = [];
let generationBestModels = [];
let defaultPerModelBudgetUsd = 1;
let defaultReconstructionModels = [];
let bestReconstructionModels = [];
let allModels = [];
let selectedModelIds = [];
let selectedJudgeModelIds = [];
let defaultJudgeModel = "";
let judgePickerMode = "setup";
let judgePickerRestoreParent = null;
let judgePickerRestoreNextSibling = null;
let appendModelEntries = [];
let appendModelRole = "idea";
let appendJudgeDropdownRenderTimer = null;
let appendJudgeConfirmReadyAt = 0;
let minModels = 4;
let minReconstructionModels = 1;
let lastInputMode = null;
let hindsightGroundTruthDays = 30;
let renderedEventCount = 0;
let actionInFlight = false;
let uploadedPapers = [];
const failedSeedUploadOverrides = new Map();
const appendSeedDrafts = new Map();
/** @type {Map<string, boolean>} */
const failedSeedsPanelExpandedByRun = new Map();
/** @type {Map<string, boolean>} */
const seedPapersExpandedByRun = new Map();
const SEED_PAPERS_COLLAPSE_EDGE = 3;
const SEED_PRECHECK_MIN_READY_RATIO = 0.7;
/** @type {{ seedKey: string, seedPapers: string[], results: object[], nextIndex: number, status: string, abortController: AbortController | null } | null} */
let precheckSession = null;
let lastCsvImport = null;
let textEntries = [];
let pendingUploads = [];
const uploadProcessingTimers = new Map();
let activeUploadCount = 0;
let liveStreamHadGateBallots = false;
const activeTokenStreams = new Map();
let activeTokenStreamCount = 0;
const jobCache = new Map();
let streamHydrateToken = 0;
let streamExpandAllPreference = false;
let activeSessionGroup = null;
let activeTournamentGroup = null;
let activeHindsightGroup = null;
let activeStepAGroup = null;
let activePaperBatchGroup = null;
let activePaperBatchKey = null;
let paperAttemptByIndex = {};
const paperBatchGroupsByIndex = new Map();
const paperBatchGroupsByIdentity = new Map();
let activeGlobalPipelineProgress = null;
const activeProposerPipelineProgress = new Map();
const hindsightScoreMap = new Map();
let tournamentMeta = null;
let tournamentCandidateMap = {};
const sessionRoundsCache = new Map();
const lazyRoundsPreload = new WeakMap();
const referenceCatalogByRun = new Map();
const REFERENCE_ID_PATTERN = /ref-\d{3}/g;

const runListEl = document.getElementById("run-list");
const streamLogEl = document.getElementById("stream-log");
const resultPanelEl = document.getElementById("result-panel");
const resultContentEl = document.getElementById("result-content");
const statusBadgeEl = document.getElementById("status-badge");
const mainTitleEl = document.getElementById("main-title");
const mainSubtitleEl = document.getElementById("main-subtitle");
const setupPanelEl = document.getElementById("setup-panel");
const runPanelEl = document.getElementById("run-panel");
const runMetaEl = document.getElementById("run-meta");
const startForm = document.getElementById("start-form");
const startBtn = document.getElementById("start-btn");
const launchProgressEl = document.getElementById("launch-progress");
const precheckPauseBtn = document.getElementById("precheck-pause-btn");
const precheckContinueBtn = document.getElementById("precheck-continue-btn");
const selectedModelsEl = document.getElementById("selected-models");
const modelDropdownEl = document.getElementById("model-dropdown-list");
const modelSearchEl = document.getElementById("model-search");
const modelCountEl = document.getElementById("model-count");
const modelPickerBarEl = document.getElementById("model-picker-bar");
const modelPickerAddBtnEl = document.getElementById("model-picker-add-btn");
const modelPickerPopoverEl = document.getElementById("model-picker-popover");
const modelPickerCountEl = document.getElementById("model-picker-count");
const rerunBtn = document.getElementById("rerun-btn");
const duplicateBtn = document.getElementById("duplicate-btn");
const appendJudgeBtn = document.getElementById("append-judge-btn");
const deriveMultiAgentBtn = document.getElementById("derive-multi-agent-btn");
const continueBtn = document.getElementById("continue-btn");
const stopBtn = document.getElementById("stop-btn");
const streamStatusEl = document.getElementById("stream-status");
const streamPanelEl = document.getElementById("stream-panel");
const streamPanelMetaEl = document.getElementById("stream-panel-meta");
const streamExpandAllBtn = document.getElementById("stream-expand-all-btn");
const streamPendingEl = document.getElementById("stream-pending");
const streamPendingTextEl = document.getElementById("stream-pending-text");
const paperUploadInputEl = document.getElementById("paper-upload-input");
const paperUploadBtnEl = document.getElementById("paper-upload-btn");
const composerAttachmentsEl = document.getElementById("composer-attachments");
const composerSeedWarningEl = document.getElementById("composer-seed-warning");
const seedPrecheckPanelEl = document.getElementById("seed-precheck-panel");
const seedPapersInputEl = document.getElementById("seed-papers-input");
const seedPaperSectionEl = document.getElementById("seed-paper-section");
const seedPapersLabelEl = document.getElementById("seed-papers-label");
const seedPaperHintEl = document.getElementById("seed-paper-hint");
const cutoffDateInputEl = document.getElementById("cutoff-date-input");
const cutoffDateRowEl = document.getElementById("cutoff-date-row");
const cutoffDateWarningEl = document.getElementById("cutoff-date-warning");
const cutoffDateConstraintEl = document.getElementById("cutoff-date-constraint");
const evaluationWindowEndInputEl = document.getElementById("evaluation-window-end-input");
const evaluationWindowDaysDisplayEl = document.getElementById("evaluation-window-days-display");
const uploadStatusEl = document.getElementById("upload-status");
const judgeModelSectionEl = document.getElementById("judge-model-section");
const selectedJudgeModelEl = document.getElementById("selected-judge-model");
const judgePickerBarEl = document.getElementById("judge-picker-bar");
const judgePickerAddBtnEl = document.getElementById("judge-picker-add-btn");
const judgePickerPopoverEl = document.getElementById("judge-picker-popover");
const judgeSearchEl = document.getElementById("judge-search");
const judgeDropdownEl = document.getElementById("judge-dropdown-list");
const judgeCountEl = document.getElementById("judge-count");
const judgePickerCountEl = document.getElementById("judge-picker-count");
const judgePickerAppendSelectionEl = document.getElementById("judge-picker-append-selection");
const judgePickerAppendActionsEl = document.getElementById("judge-picker-append-actions");
const appendJudgeSelectedEl = document.getElementById("append-judge-selected");
const appendJudgeConfirmBtn = document.getElementById("append-judge-confirm-btn");
const appendJudgeCancelBtn = document.getElementById("append-judge-cancel-btn");
const appendModelRoleToggleEl = document.getElementById("append-model-role-toggle");
const selectJudgeDefaultsBtn = document.getElementById("select-judge-defaults-btn");
const selectBestModelsBtn = document.getElementById("select-best-models-btn");
const perModelBudgetInputEl = document.getElementById("per-model-budget-input");
const spendPanelEl = document.getElementById("spend-panel");
const spendTotalEl = document.getElementById("spend-total");
const spendBarEl = document.getElementById("spend-bar");
const spendBreakdownEl = document.getElementById("spend-breakdown");
const spendBudgetMetaEl = document.getElementById("spend-budget-meta");
const budgetGateEl = document.getElementById("budget-gate");
const budgetGateMessageEl = document.getElementById("budget-gate-message");
const approveBudgetBtn = document.getElementById("approve-budget-btn");
const selectJudgeBestModelsBtn = document.getElementById("select-judge-best-models-btn");
const appShellEl = document.querySelector(".app-shell");
const sidebarEl = document.getElementById("sidebar");
const sidebarToggleBtn = document.getElementById("sidebar-toggle-btn");
const sidebarRailEl = document.getElementById("sidebar-rail");
const sidebarRailToggleBtn = document.getElementById("sidebar-rail-toggle-btn");
const sidebarRailNewRunBtn = document.getElementById("sidebar-rail-new-run-btn");
const SIDEBAR_COLLAPSED_STORAGE_KEY = "ai-professor-sidebar-collapsed";
const RUN_FAVORITES_STORAGE_KEY = "ai-professor-run-favorites";
let runFavoritesCache = new Set();
let runFavoritesLoaded = false;
let runSummariesById = new Map();
const paperViewerEl = document.getElementById("paper-viewer");
const paperViewerTitleEl = document.getElementById("paper-viewer-title");
const paperViewerFrameEl = document.getElementById("paper-viewer-frame");
const paperViewerOpenTabEl = document.getElementById("paper-viewer-open-tab");
const paperViewerCloseEl = document.getElementById("paper-viewer-close");
const UPLOADED_PAPERS_STORAGE_KEY = "ai-professor-uploaded-papers";
const TEXT_ENTRIES_STORAGE_KEY = "ai-professor-text-entries";
const CSV_IMPORT_STORAGE_KEY = "ai-professor-csv-import";
const PROMPT_DRAFT_STORAGE_KEY = "ai-professor-prompt-draft";
const SELECTED_RUN_STORAGE_KEY = "ai-professor-selected-run";
const PRECHECK_SESSION_STORAGE_KEY = "ai-professor-seed-precheck-session";
const BENCHMARK_MODEL_FILTER_STORAGE_PREFIX = "ai-professor-benchmark-model-filter:";
const RUN_ROUTE_HASH_PREFIX = "#/run/";
const UPLOAD_TIMEOUT_MS = 10 * 60 * 1000;
const paperBlobCache = new Map();
const paperPrefetchInFlight = new Map();

function getRunIdFromLocation() {
  const hash = window.location.hash || "";
  if (!hash.startsWith(RUN_ROUTE_HASH_PREFIX)) return null;
  const runId = decodeURIComponent(hash.slice(RUN_ROUTE_HASH_PREFIX.length)).trim();
  return runId || null;
}

function syncRunIdToLocation(runId, { replace = true } = {}) {
  const nextHash = runId ? `${RUN_ROUTE_HASH_PREFIX}${encodeURIComponent(runId)}` : "";
  const url = new URL(window.location.href);
  url.hash = nextHash;
  const state = { runId: runId || null };
  if (replace) {
    window.history.replaceState(state, "", url);
  } else {
    window.history.pushState(state, "", url);
  }
  try {
    if (runId) {
      sessionStorage.setItem(SELECTED_RUN_STORAGE_KEY, runId);
    } else {
      sessionStorage.removeItem(SELECTED_RUN_STORAGE_KEY);
    }
  } catch {
    /* ignore quota or privacy mode */
  }
}

function evaluationVerdictLabel(verdict) {
  const normalized =
    verdict === "upheld" ? "fail" : verdict === "failed" ? "pass" : verdict;
  if (normalized === "pass") {
    return {
      text: "passed",
      className: "pass",
      meaning: "Evaluation passed — substantial residual value or building blocks are ready.",
    };
  }
  if (normalized === "fail") {
    return {
      text: "not passed",
      className: "fail",
      meaning: "Evaluation not passed — too close (pseudo-novelty) or too far (infeasible).",
    };
  }
  return { text: verdict || "unknown", className: "neutral", meaning: "" };
}

function gateVoteLabel(vote) {
  if (vote === "pass") return { text: "pass", className: "pass" };
  if (vote === "fail") return { text: "fail", className: "fail" };
  return { text: vote || "?", className: "neutral" };
}

function renderListItems(items) {
  if (!items?.length) return '<span class="muted">—</span>';
  return `<ul class="report-list">${items.map((item) => `<li>${escapeHtml(String(item))}</li>`).join("")}</ul>`;
}

function referenceExternalUrl(ref) {
  if (ref?.url && ref.url.startsWith("http")) return ref.url;
  const paperId = ref?.paper_id || "";
  if (paperId.startsWith("doi:")) {
    return `https://doi.org/${encodeURIComponent(paperId.slice(4))}`;
  }
  if (paperId.startsWith("arxiv:")) {
    return `https://arxiv.org/abs/${encodeURIComponent(paperId.slice(6))}`;
  }
  return null;
}

function registerReferenceCatalogFromPayload(runId, payload) {
  if (!runId || !payload) return;
  const refs = payload.all_references?.length ? payload.all_references : payload.visible_references;
  if (!refs?.length) return;
  const catalog = new Map();
  for (const ref of refs) {
    if (ref.anonymous_id) {
      catalog.set(ref.anonymous_id, ref);
    }
  }
  referenceCatalogByRun.set(runId, catalog);
}

function ensureReferenceCatalogFromEvents(runId, events) {
  if (!runId || referenceCatalogByRun.has(runId)) return;
  for (const event of events || []) {
    if (event.event_type === "references_resolved") {
      registerReferenceCatalogFromPayload(runId, event.payload);
      return;
    }
  }
}

function linkifyReferenceIds(text, runId) {
  if (!text) return "";
  const escaped = escapeHtml(text);
  if (!runId) return escaped;
  return escaped.replace(REFERENCE_ID_PATTERN, (match) => {
    const ref = referenceCatalogByRun.get(runId)?.get(match);
    const externalUrl = referenceExternalUrl(ref);
    if (!externalUrl) return match;
    const title = ref?.title ? escapeHtml(ref.title) : "";
    const published = ref?.published ? escapeHtml(ref.published) : "";
    const tooltip = title ? `${title}${published ? ` (${published})` : ""}` : externalUrl;
    return `<a href="${escapeHtml(externalUrl)}" class="reference-link" target="_blank" rel="noopener noreferrer" title="${tooltip}">${match}</a>`;
  });
}

function renderTextWithReferenceLinks(text, runId) {
  return linkifyReferenceIds(text, runId);
}

function renderReferenceListItems(items, runId) {
  if (!items?.length) return '<span class="muted">—</span>';
  return `<ul class="report-list">${items
    .map((item) => `<li>${linkifyReferenceIds(String(item), runId)}</li>`)
    .join("")}</ul>`;
}

function renderCollapsible(title, innerHtml, { open = false, className = "" } = {}) {
  if (!innerHtml) return "";
  const extraClass = className ? ` ${className}` : "";
  return `
    <details class="step-details${extraClass}"${open ? " open" : ""}>
      <summary class="step-details-summary">${escapeHtml(title)}</summary>
      <div class="step-details-body">${innerHtml}</div>
    </details>
  `;
}

function renderSessionRoundsHtml(rounds) {
  if (!rounds?.length) {
    return '<span class="muted">No review rounds</span>';
  }
  return rounds
    .map((round) => {
      const reports = (round.reviewer_reports || [])
        .map((report) => renderReviewReportCompactHtml(report))
        .join("");
      return `
        <div class="report-section">
          <div class="report-section-title">Round ${round.round_index}</div>
          ${reports || '<span class="muted">No reviewer reports</span>'}
        </div>
      `;
    })
    .join("");
}

function renderLazySessionRoundsCollapsible({ sessionId, runId, roundsCount }) {
  if (!sessionId || !roundsCount) return "";
  return `
    <details class="step-details lazy-rounds" data-run-id="${escapeHtml(runId || "")}" data-session-id="${escapeHtml(sessionId)}">
      <summary class="step-details-summary">All review rounds (${roundsCount})</summary>
      <div class="step-details-body">
        <p class="muted lazy-rounds-status">Expand to load review rounds…</p>
      </div>
    </details>
  `;
}

async function fetchSessionRounds(runId, sessionId, preloaded) {
  const key = `${runId}:${sessionId}`;
  if (sessionRoundsCache.has(key)) {
    return sessionRoundsCache.get(key);
  }
  if (preloaded?.length) {
    sessionRoundsCache.set(key, preloaded);
    return preloaded;
  }
  const data = await fetchJson(
    `/api/runs/${encodeURIComponent(runId)}/sessions/${encodeURIComponent(sessionId)}/rounds`
  );
  const rounds = data.rounds || [];
  sessionRoundsCache.set(key, rounds);
  return rounds;
}

async function handleLazyRoundsToggle(details) {
  if (!details.open || details.dataset.loaded === "1") return;
  const runId = details.dataset.runId || selectedRunId;
  const sessionId = details.dataset.sessionId;
  const body = details.querySelector(".step-details-body");
  if (!runId || !sessionId || !body) return;

  body.innerHTML = '<p class="muted lazy-rounds-status">Loading review rounds…</p>';
  try {
    const rounds = await fetchSessionRounds(runId, sessionId, lazyRoundsPreload.get(details));
    body.innerHTML = renderSessionRoundsHtml(rounds);
    details.dataset.loaded = "1";
  } catch (error) {
    body.innerHTML = `<p class="muted lazy-rounds-status">Failed to load: ${escapeHtml(error.message)}</p>`;
  }
}

function bindLazyRoundsElement(details) {
  if (!details || details.dataset.bound === "1") return;
  details.dataset.bound = "1";
  details.addEventListener("toggle", () => {
    void handleLazyRoundsToggle(details);
  });
}

function renderAssessmentSection(label, assessment) {
  if (!assessment) return "";
  const isImportance = label === "Importance";
  const verdict = isImportance
    ? { text: assessment.level || "unknown", className: "neutral", meaning: "Importance level from reviewer" }
    : evaluationVerdictLabel(assessment.verdict);
  const listKey =
    label === "Novelty"
      ? ["covered_aspects", "residual_delta"]
      : label === "Feasibility"
      ? ["ready_building_blocks", "missing_building_blocks"]
      : ["pain_points", "downstream_benefits"];
  const [firstKey, secondKey] = listKey;
  return `
    <div class="report-section">
      <div class="report-section-title">${escapeHtml(label)} evaluation · ${escapeHtml(verdict.text)}</div>
      ${verdict.meaning ? `<div class="muted" style="font-size:0.8rem;">${escapeHtml(verdict.meaning)}</div>` : ""}
      ${assessment[firstKey] ? `<div><strong>${firstKey.replace(/_/g, " ")}</strong>${renderListItems(assessment[firstKey])}</div>` : ""}
      ${assessment[secondKey] ? `<div><strong>${secondKey.replace(/_/g, " ")}</strong>${renderListItems(assessment[secondKey])}</div>` : ""}
      ${assessment.rationale ? `<p class="report-rationale">${escapeHtml(assessment.rationale)}</p>` : ""}
      ${assessment.evidence_paper_ids?.length ? `<div class="muted" style="font-size:0.8rem;">Evidence: ${renderEvidencePaperLinks(assessment.evidence_paper_ids)}</div>` : ""}
    </div>
  `;
}

function renderReviewReportHtml(report) {
  if (!report) return "";
  const novelty = evaluationVerdictLabel(report.novelty?.verdict);
  const feasibility = evaluationVerdictLabel(report.feasibility?.verdict);
  return `
    <div class="report-card">
      <div class="report-card-header">
        <span>${escapeHtml(report.reviewer)}</span>
        <span class="verdict-tag ${novelty.className}">novelty: ${escapeHtml(novelty.text)}</span>
        <span class="verdict-tag ${feasibility.className}">feasibility: ${escapeHtml(feasibility.text)}</span>
        ${report.importance?.level ? `<span class="verdict-tag neutral">importance: ${escapeHtml(report.importance.level)}</span>` : ""}
      </div>
      ${renderAssessmentSection("Novelty", report.novelty)}
      ${renderAssessmentSection("Feasibility", report.feasibility)}
      ${renderAssessmentSection("Importance", report.importance)}
    </div>
  `;
}

function renderReviewReportCompactHtml(report) {
  if (!report) return "";
  const novelty = evaluationVerdictLabel(report.novelty?.verdict);
  const feasibility = evaluationVerdictLabel(report.feasibility?.verdict);
  const importanceLevel = report.importance?.level || "unknown";
  return `
    <div class="report-card report-card-compact">
      <div class="report-card-header">
        <span>${escapeHtml(report.reviewer)}</span>
        <span class="verdict-tag ${novelty.className}">novelty: ${escapeHtml(novelty.text)}</span>
        <span class="verdict-tag ${feasibility.className}">feasibility: ${escapeHtml(feasibility.text)}</span>
        <span class="verdict-tag neutral">importance: ${escapeHtml(importanceLevel)}</span>
      </div>
    </div>
  `;
}

function renderGateBallotHtml(ballot) {
  if (!ballot) return "";
  const novelty = gateVoteLabel(ballot.novelty_vote);
  const feasibility = gateVoteLabel(ballot.feasibility_vote);
  return `
    <div class="ballot-card">
      <div class="ballot-card-header">
        <span>${escapeHtml(ballot.reviewer)}</span>
        <span class="verdict-tag ${novelty.className}">novelty vote: ${escapeHtml(novelty.text)}</span>
        <span class="verdict-tag ${feasibility.className}">feasibility vote: ${escapeHtml(feasibility.text)}</span>
      </div>
      ${ballot.rationale ? `<p class="report-rationale">${escapeHtml(ballot.rationale)}</p>` : ""}
    </div>
  `;
}

function renderIdeaHtml(idea, label = "Idea") {
  if (!idea) return "";
  const body = `
    ${idea.title ? `<p><strong>${escapeHtml(idea.title)}</strong></p>` : ""}
    ${idea.summary ? `<p class="report-rationale">${escapeHtml(idea.summary)}</p>` : ""}
    ${idea.problem_gap ? `<div class="report-section"><div class="report-section-title">Problem gap</div><p class="report-rationale">${escapeHtml(idea.problem_gap)}</p></div>` : ""}
    ${idea.proposed_approach ? `<div class="report-section"><div class="report-section-title">Proposed approach</div><p class="report-rationale">${escapeHtml(idea.proposed_approach)}</p></div>` : ""}
    ${idea.expected_contribution ? `<div class="report-section"><div class="report-section-title">Expected contribution</div><p class="report-rationale">${escapeHtml(idea.expected_contribution)}</p></div>` : ""}
    ${idea.key_dependencies?.length ? `<div class="report-section"><div class="report-section-title">Dependencies</div>${renderListItems(idea.key_dependencies)}</div>` : ""}
  `;
  return renderCollapsible(label, body, { open: false });
}

function renderFinalIdeaHtml(idea, label = "Final idea", { bare = false } = {}) {
  if (!idea) return "";
  const body = `
    ${idea.title ? `<p><strong>${escapeHtml(idea.title)}</strong></p>` : ""}
    ${idea.summary ? `<p class="report-rationale">${escapeHtml(idea.summary)}</p>` : ""}
  `;
  if (!body.trim()) return "";
  if (bare) {
    return `<div class="final-idea-body">${body}</div>`;
  }
  return renderCollapsible(label, body, { open: false });
}

function renderPlausibleIdeaHtml(
  idea,
  label = "Hypothesis",
  { open = false, highlight = false, runId = null } = {},
) {
  if (!idea) return "";
  const linkText = (text) => (runId ? renderTextWithReferenceLinks(text, runId) : escapeHtml(text));
  const body = `
    ${idea.title ? `<p><strong>${escapeHtml(idea.title)}</strong></p>` : ""}
    ${idea.summary ? `<p class="report-rationale">${linkText(idea.summary)}</p>` : ""}
  `;
  if (!body.trim()) return "";
  const className = highlight ? "step-a-proxy-card" : "";
  return `<div class="${className}">${renderCollapsible(label, body, { open })}</div>`;
}

function referenceStatusLabel(status) {
  switch (status) {
    case "visible":
      return "Visible";
    case "after_cutoff":
      return "After cutoff";
    case "skipped":
      return "Skipped";
    case "unresolved":
      return "Unresolved";
    default:
      return status || "—";
  }
}

function renderReferenceResolutionHtml(payload, runId = selectedRunId) {
  if (runId) {
    registerReferenceCatalogFromPayload(runId, payload);
  }
  const refs = payload?.all_references?.length
    ? payload.all_references
    : payload?.visible_references || [];
  if (!refs.length) {
    return `<div class="step-detail muted">Reference list not available for this run.</div>`;
  }

  const total = payload?.reference_count || refs.length;
  const resolved = payload?.resolved_count || 0;
  const visible = payload?.step_a_visible_count || payload?.visible_references?.length || 0;
  const cutoff = payload?.step_a_cutoff || "—";
  const unresolved = payload?.unresolved_count || 0;
  const hidden =
    payload?.hidden_after_cutoff_count ??
    Math.max(0, resolved - visible);

  const intro = `
    <div class="step-detail reference-resolution-note">
      Extracted <strong>${total}</strong> bibliography entries from the seed paper.
      Reconstruction uses <strong>${visible}</strong> references published strictly before
      <strong>${escapeHtml(cutoff)}</strong>.
      ${hidden ? `<span class="reference-resolution-filtered">${hidden} resolved entries are hidden (published on/after the seed date or otherwise excluded).</span>` : ""}
      ${unresolved ? `<span class="reference-resolution-filtered">${unresolved} entries could not be resolved.</span>` : ""}
    </div>
  `;

  const showStatus = Boolean(payload?.all_references?.length);
  const rows = refs
    .map((ref) => {
      const status = ref.status || "visible";
      const statusClass = `reference-status reference-status--${status}`;
      const refId = ref.anonymous_id || "?";
      const externalUrl = referenceExternalUrl(ref);
      const refIdCell = externalUrl
        ? `<a href="${escapeHtml(externalUrl)}" class="reference-link reference-link--id" target="_blank" rel="noopener noreferrer" title="${escapeHtml(ref.title || externalUrl)}">${escapeHtml(refId)}</a>`
        : escapeHtml(refId);
      const titleCell = externalUrl
        ? `<a href="${escapeHtml(externalUrl)}" class="reference-title-link" target="_blank" rel="noopener noreferrer">${escapeHtml(ref.title || "—")}</a>`
        : escapeHtml(ref.title || "—");
      return `
      <tr class="${status === "visible" ? "reference-row-visible" : "reference-row-muted"}">
        <td class="reference-id">${refIdCell}</td>
        <td>${titleCell}</td>
        <td>${escapeHtml(ref.published || "—")}</td>
        ${
          showStatus
            ? `<td><span class="${statusClass}" title="${escapeHtml(ref.status_detail || "")}">${escapeHtml(referenceStatusLabel(status))}</span></td>`
            : ""
        }
      </tr>
    `;
    })
    .join("");

  const tableHtml = `
    <table class="tournament-table reference-table">
      <thead>
        <tr>
          <th>Ref ID</th>
          <th>Title</th>
          <th>Published</th>
          ${showStatus ? "<th>Status</th>" : ""}
        </tr>
      </thead>
      <tbody>${rows}</tbody>
    </table>
  `;

  return `
    ${intro}
    ${renderCollapsible(`References (${refs.length})`, tableHtml, {
      open: false,
      className: "reference-list-collapsible",
    })}
  `;
}

function renderSemanticCosineHtml(payload) {
  const scores = payload?.cosine_scores || payload?.cosine_hypothesis_scores || [];
  if (!scores.length) {
    return `<div class="step-detail muted">No semantic cosine scores available.</div>`;
  }
  const bestId = payload.best_cosine_hypothesis_id;
  const backend = payload.cosine_similarity_backend || "specter2";
  const seedTitle = payload.seed_paper_title || payload.seed_paper_id || "seed paper";
  const rows = scores
    .map((item) => {
      const isBest = item.hypothesis_id === bestId;
      const value = item.cosine_similarity ?? item.score ?? 0;
      return `
      <tr${isBest ? ' class="reference-score-best"' : ""}>
        <td>${escapeHtml(item.hypothesis_id || "?")}</td>
        <td>${escapeHtml(item.title || "—")}</td>
        <td>${escapeHtml(String(item.plausibility || "—"))}</td>
        <td>${Number(value).toFixed(3)}</td>
      </tr>
    `;
    })
    .join("");
  return `
    <p class="step-detail muted">Semantic cosine similarity vs held-out seed paper (${escapeHtml(backend)}): ${escapeHtml(seedTitle)}</p>
    <table class="tournament-table reference-table">
      <thead>
        <tr>
          <th>Hypothesis</th>
          <th>Title</th>
          <th>Plausibility</th>
          <th>Cosine</th>
        </tr>
      </thead>
      <tbody>${rows}</tbody>
    </table>
  `;
}

function renderBlindReconstructionHtml(payload) {
  const scores = payload?.scores || payload?.hypothesis_scores || [];
  if (!scores.length) {
    return `<div class="step-detail muted">No blind reconstruction scores available.</div>`;
  }
  const bestId = payload.best_hypothesis_id;
  const rows = scores
    .map((item) => {
      const isBest = item.hypothesis_id === bestId;
      return `
      <tr${isBest ? ' class="reference-score-best"' : ""}>
        <td>${escapeHtml(item.hypothesis_id || "?")}</td>
        <td>${escapeHtml(item.title || "—")}</td>
        <td>${escapeHtml(String(item.plausibility || "—"))}</td>
        <td>${Number(item.score || 0).toFixed(3)}</td>
      </tr>
    `;
    })
    .join("");
  return `
    <p class="step-detail muted">Keyword overlap vs held-out seed paper (seed paper was not visible during reconstruction).</p>
    <table class="tournament-table reference-table">
      <thead>
        <tr>
          <th>Hypothesis</th>
          <th>Title</th>
          <th>Plausibility</th>
          <th>Keyword</th>
        </tr>
      </thead>
      <tbody>${rows}</tbody>
    </table>
  `;
}

function benchmarkModelFilterStorageKey(runId) {
  return `${BENCHMARK_MODEL_FILTER_STORAGE_PREFIX}${runId || "default"}`;
}

function getExcludedBenchmarkModelIds(runId = selectedRunId) {
  if (!runId) return new Set();
  try {
    const parsed = JSON.parse(localStorage.getItem(benchmarkModelFilterStorageKey(runId)) || "[]");
    return new Set(
      Array.isArray(parsed) ? parsed.map((item) => normalizeModelId(item)).filter(Boolean) : [],
    );
  } catch {
    return new Set();
  }
}

function setExcludedBenchmarkModelIds(runId, modelIds) {
  if (!runId) return;
  try {
    localStorage.setItem(
      benchmarkModelFilterStorageKey(runId),
      JSON.stringify([...new Set(modelIds)].sort()),
    );
  } catch {
    // Filtering still works for the current render if storage is unavailable.
  }
}

function benchmarkSummaryModelIds(summary) {
  const ids = new Set();
  for (const row of summary?.per_model || []) {
    const id = normalizeModelId(row.proposer_model_id);
    if (id) ids.add(id);
  }
  for (const block of summary?.per_judge || []) {
    const id = normalizeModelId(block.judge_model_id);
    if (id) ids.add(id);
  }
  for (const id of summary?.judge_model_ids || []) {
    const normalized = normalizeModelId(id);
    if (normalized) ids.add(normalized);
  }
  return [...ids].sort((left, right) => left.localeCompare(right));
}

function activeBenchmarkJudgeModelIds(job = currentJob) {
  const excluded = getExcludedBenchmarkModelIds(job?.run_id || selectedRunId);
  return getBenchmarkJudgeModelIds(job).filter(
    (modelId) => !excluded.has(normalizeModelId(modelId)),
  );
}

function activeJudgeModelIdsForSummary(summary, runId = selectedRunId) {
  const excluded = getExcludedBenchmarkModelIds(runId);
  return (summary?.judge_model_ids || []).filter(
    (modelId) => !excluded.has(normalizeModelId(modelId)),
  );
}

function renderBenchmarkModelFilterHtml(summary, runId) {
  const modelIds = benchmarkSummaryModelIds(summary);
  if (!runId || !modelIds.length) return "";
  const excluded = getExcludedBenchmarkModelIds(runId);
  const includedCount = modelIds.filter((id) => !excluded.has(id)).length;
  const excludedCount = modelIds.length - includedCount;
  const options = modelIds
    .map(
      (modelId) => `
        <label class="benchmark-model-filter-option">
          <input
            type="checkbox"
            data-benchmark-model-filter="${escapeHtml(modelId)}"
            ${excluded.has(modelId) ? "" : "checked"}
          />
          <span>${escapeHtml(modelId)}</span>
        </label>
      `,
    )
    .join("");
  return `
    <details class="benchmark-model-filter">
      <summary>
        Models included: ${includedCount}/${modelIds.length}
        ${excludedCount ? ` · ${excludedCount} excluded` : ""}
      </summary>
      <p class="muted benchmark-model-filter-hint">
        Excluded models are hidden as idea models and judges. Their verdicts are also removed
        from displayed averages and they will not judge subsequently appended idea models.
      </p>
      <div class="benchmark-model-filter-actions">
        <button type="button" class="text-btn" data-benchmark-filter-action="all">Include all</button>
        <button type="button" class="text-btn" data-benchmark-filter-action="none">Exclude all</button>
      </div>
      <div class="benchmark-model-filter-options">${options}</div>
    </details>
  `;
}

const BENCHMARK_CHART_COLORS = [
  "#d62728",
  "#9467bd",
  "#1f77b4",
  "#2ca02c",
  "#17becf",
  "#ff7f0e",
  "#8c564b",
  "#e377c2",
  "#7f7f7f",
  "#bcbd22",
];

function shortBenchmarkModelLabel(modelId, proposer = "") {
  const fromProposer = String(proposer || "").trim();
  if (fromProposer) return fromProposer;
  const id = normalizeModelId(modelId);
  if (!id) return "?";
  const slash = id.lastIndexOf("/");
  return slash >= 0 ? id.slice(slash + 1) : id;
}

function benchmarkCumulativeChartTitle(job) {
  const filename = String(job?.seed_csv_filename || "").trim();
  if (!filename) return "Average Match Rate";
  const stem = filename.replace(/\.csv$/i, "");
  const cleaned = stem
    .replace(/^nature[_-]?/i, "")
    .replace(/[_-]+/g, " ")
    .trim();
  if (!cleaned) return "Average Match Rate";
  return cleaned.replace(/\b\w/g, (char) => char.toUpperCase());
}

function benchmarkCumulativeCheckpoints(paperCount) {
  const total = Math.max(0, Number(paperCount) || 0);
  if (total < 2) return [];
  // Partial appends / newly added idea models often have <10 papers; still emit
  // enough points to draw a line instead of dropping the series entirely.
  if (total < 10) {
    return total === 2 ? [1, 2] : [2, total];
  }
  const points = [];
  for (let n = 10; n < total; n += 10) points.push(n);
  points.push(total);
  return points;
}

function caseJudgeMatchRate(benchmarkCase, judgeModelId) {
  const reconstruction = benchmarkCase?.reconstruction;
  const n = reconstruction?.hypotheses?.length || 0;
  if (!n) return null;
  const verdict = (benchmarkCase.verdicts || []).find(
    (item) => normalizeModelId(item.judge_model_id) === normalizeModelId(judgeModelId),
  );
  if (!verdict) return null;
  const matchedIds = matchedHypothesisIds(verdict);
  const matched = Array.from({ length: n }, (_, index) => `hypothesis-${index + 1}`).filter((id) =>
    matchedIds.has(id),
  ).length;
  return matched / n;
}

function buildBenchmarkCumulativeSeries(job, { excluded = new Set() } = {}) {
  const results = getJobResults(job).filter(
    (result) => (result?.benchmark_cases || []).length > 0,
  );
  if (results.length < 2) return null;

  const summary = resolveBenchmarkSummary(job);
  const judgeModelIds = (summary?.judge_model_ids || []).filter(
    (modelId) => !excluded.has(normalizeModelId(modelId)),
  );

  const proposerMeta = new Map();
  for (const result of results) {
    for (const benchmarkCase of result.benchmark_cases || []) {
      const proposerModelId = normalizeModelId(benchmarkCase.proposer_model_id);
      if (!proposerModelId || excluded.has(proposerModelId)) continue;
      if (!proposerMeta.has(proposerModelId)) {
        proposerMeta.set(proposerModelId, {
          proposerModelId,
          proposer: shortBenchmarkModelLabel(proposerModelId, benchmarkCase.proposer),
          ratesByJudge: new Map(),
          paperCount: 0,
        });
      }
      const meta = proposerMeta.get(proposerModelId);
      meta.paperCount += 1;
      for (const judgeModelId of judgeModelIds) {
        if (normalizeModelId(judgeModelId) === proposerModelId) continue;
        if (!meta.ratesByJudge.has(judgeModelId)) {
          meta.ratesByJudge.set(judgeModelId, []);
        }
        meta.ratesByJudge.get(judgeModelId).push(caseJudgeMatchRate(benchmarkCase, judgeModelId));
      }
    }
  }

  const models = [...proposerMeta.values()].filter((meta) => meta.paperCount >= 2);
  if (!models.length) return null;

  const maxPapers = Math.max(...models.map((meta) => meta.paperCount));
  const checkpoints = benchmarkCumulativeCheckpoints(maxPapers);
  if (!checkpoints.length) return null;

  const series = models
    .map((meta) => {
      // Global checkpoints start at 10; shorter proposers (e.g. mid-append idea
      // models) need their own checkpoint set or they vanish from the chart.
      let ns = checkpoints.filter((n) => n <= meta.paperCount);
      if (ns.length < 2) {
        ns = benchmarkCumulativeCheckpoints(meta.paperCount);
      }
      const points = ns
        .map((n) => {
          const judgeRates = [];
          for (const rates of meta.ratesByJudge.values()) {
            const slice = rates.slice(0, n).filter((rate) => rate != null && Number.isFinite(rate));
            if (!slice.length) continue;
            judgeRates.push(slice.reduce((sum, rate) => sum + rate, 0) / slice.length);
          }
          if (!judgeRates.length) return null;
          const mean = judgeRates.reduce((sum, rate) => sum + rate, 0) / judgeRates.length;
          const std = matchRateStdDev(judgeRates);
          return { n, mean, std };
        })
        .filter(Boolean);
      if (points.length < 2) return null;
      return {
        proposerModelId: meta.proposerModelId,
        proposer: meta.proposer,
        points,
        finalMean: points[points.length - 1].mean,
      };
    })
    .filter(Boolean)
    .sort((left, right) => {
      const rateDiff = right.finalMean - left.finalMean;
      if (rateDiff !== 0) return rateDiff;
      return left.proposer.localeCompare(right.proposer);
    });

  if (!series.length) return null;
  const axisCheckpoints = [
    ...new Set([
      ...checkpoints,
      ...series.flatMap((item) => item.points.map((point) => point.n)),
    ]),
  ].sort((left, right) => left - right);
  return {
    title: benchmarkCumulativeChartTitle(job),
    checkpoints: axisCheckpoints,
    series,
  };
}

function niceChartMax(value) {
  if (!Number.isFinite(value) || value <= 0) return 10;
  const padded = value * 1.12;
  const step = padded <= 10 ? 2.5 : padded <= 25 ? 5 : 10;
  return Math.ceil(padded / step) * step;
}

function renderBenchmarkCumulativeChartHtml(job, { excluded = new Set() } = {}) {
  const data = buildBenchmarkCumulativeSeries(job, { excluded });
  if (!data?.series?.length) return "";

  const width = 760;
  const height = 380;
  const margin = { top: 48, right: 24, bottom: 64, left: 62 };
  const plotW = width - margin.left - margin.right;
  const plotH = height - margin.top - margin.bottom;

  const allMeans = data.series.flatMap((item) =>
    item.points.map((point) => point.mean * 100),
  );
  const allHighs = data.series.flatMap((item) =>
    item.points.map((point) => (point.mean + point.std) * 100),
  );
  const yMax = niceChartMax(Math.max(...allMeans, ...allHighs, 1));
  const xMin = data.checkpoints[0];
  const xMax = data.checkpoints[data.checkpoints.length - 1];
  const xSpan = Math.max(xMax - xMin, 1);

  const xScale = (n) => margin.left + ((n - xMin) / xSpan) * plotW;
  const yScale = (pct) => margin.top + plotH - (pct / yMax) * plotH;

  const yTicks = [];
  const yStep = yMax <= 10 ? 2.5 : yMax <= 25 ? 5 : 10;
  for (let tick = 0; tick <= yMax + 1e-9; tick += yStep) {
    yTicks.push(Number(tick.toFixed(4)));
  }

  const gridLines = yTicks
    .map((tick) => {
      const y = yScale(tick);
      return `<line class="benchmark-cum-grid" x1="${margin.left}" y1="${y}" x2="${
        margin.left + plotW
      }" y2="${y}" />`;
    })
    .join("");

  const yLabels = yTicks
    .map((tick) => {
      const y = yScale(tick);
      return `<text class="benchmark-cum-axis-label" x="${
        margin.left - 10
      }" y="${y + 3}" text-anchor="end">${tick.toFixed(1)}</text>`;
    })
    .join("");

  const xLabels = data.checkpoints
    .map((n) => {
      const x = xScale(n);
      const rotate = data.checkpoints.length > 10;
      if (rotate) {
        return `<text class="benchmark-cum-axis-label benchmark-cum-x-label" x="${x}" y="${
          margin.top + plotH + 14
        }" text-anchor="end" transform="rotate(-35 ${x} ${margin.top + plotH + 14})">${n}</text>`;
      }
      return `<text class="benchmark-cum-axis-label benchmark-cum-x-label" x="${x}" y="${
        margin.top + plotH + 18
      }" text-anchor="middle">${n}</text>`;
    })
    .join("");

  const xGrid = data.checkpoints
    .map((n) => {
      const x = xScale(n);
      return `<line class="benchmark-cum-grid" x1="${x}" y1="${margin.top}" x2="${x}" y2="${
        margin.top + plotH
      }" />`;
    })
    .join("");

  const seriesSvg = data.series
    .map((item, index) => {
      const color = BENCHMARK_CHART_COLORS[index % BENCHMARK_CHART_COLORS.length];
      const pts = item.points;
      const linePoints = pts
        .map((point) => `${xScale(point.n).toFixed(1)},${yScale(point.mean * 100).toFixed(1)}`)
        .join(" ");
      const areaTop = pts
        .map(
          (point) =>
            `${xScale(point.n).toFixed(1)},${yScale((point.mean + point.std) * 100).toFixed(1)}`,
        )
        .join(" ");
      const areaBottom = [...pts]
        .reverse()
        .map(
          (point) =>
            `${xScale(point.n).toFixed(1)},${yScale(Math.max(0, (point.mean - point.std) * 100)).toFixed(1)}`,
        )
        .join(" ");
      const markers = pts
        .map((point) => {
          const cx = xScale(point.n).toFixed(1);
          const cy = yScale(point.mean * 100).toFixed(1);
          const pct = (point.mean * 100).toFixed(1);
          return `
            <circle
              class="benchmark-cum-marker"
              cx="${cx}"
              cy="${cy}"
              r="3.2"
              fill="${color}"
              stroke="#fff"
              stroke-width="1"
              data-n="${point.n}"
              data-pct="${pct}"
              data-label="${escapeHtml(item.proposer)}"
              data-color="${color}"
            />`;
        })
        .join("");
      return `
        <g class="benchmark-cum-series" data-model="${escapeHtml(item.proposerModelId)}">
          <polygon
            class="benchmark-cum-band"
            points="${areaTop} ${areaBottom}"
            fill="${color}"
            fill-opacity="0.14"
            stroke="none"
          />
          <polyline
            class="benchmark-cum-line"
            points="${linePoints}"
            fill="none"
            stroke="${color}"
            stroke-width="2"
          />
          ${markers}
        </g>
      `;
    })
    .join("");

  const legendItems = data.series
    .map((item, index) => {
      const color = BENCHMARK_CHART_COLORS[index % BENCHMARK_CHART_COLORS.length];
      return `
        <span class="benchmark-cum-legend-item">
          <span class="benchmark-cum-legend-swatch" style="--swatch:${color}"></span>
          <span>${escapeHtml(item.proposer)}</span>
        </span>
      `;
    })
    .join("");

  return `
    <div
      class="benchmark-cumulative-chart"
      role="img"
      aria-label="Cumulative average match rate by number of papers"
      data-plot-left="${margin.left}"
      data-plot-right="${margin.left + plotW}"
      data-plot-top="${margin.top}"
      data-plot-bottom="${margin.top + plotH}"
    >
      <div class="benchmark-cum-legend">${legendItems}</div>
      <svg class="benchmark-cum-svg" viewBox="0 0 ${width} ${height}" preserveAspectRatio="xMidYMid meet">
        <text class="benchmark-cum-title" x="${width / 2}" y="22" text-anchor="middle">${escapeHtml(
          data.title,
        )}</text>
        ${gridLines}
        ${xGrid}
        <line class="benchmark-cum-axis" x1="${margin.left}" y1="${margin.top}" x2="${
          margin.left
        }" y2="${margin.top + plotH}" />
        <line class="benchmark-cum-axis" x1="${margin.left}" y1="${
          margin.top + plotH
        }" x2="${margin.left + plotW}" y2="${margin.top + plotH}" />
        ${yLabels}
        ${xLabels}
        <text class="benchmark-cum-axis-title" transform="translate(16 ${
          margin.top + plotH / 2
        }) rotate(-90)" text-anchor="middle">Average Match Rate (%)</text>
        <text class="benchmark-cum-axis-title" x="${margin.left + plotW / 2}" y="${
          height - 8
        }" text-anchor="middle">No. of Papers</text>
        ${seriesSvg}
        <g class="benchmark-cum-hover" hidden>
          <line class="benchmark-cum-hover-x" x1="0" y1="${margin.top}" x2="0" y2="${
            margin.top + plotH
          }" />
          <g class="benchmark-cum-hover-labels"></g>
        </g>
      </svg>
    </div>
  `;
}

function clientToSvgPoint(svg, clientX, clientY) {
  const ctm = svg.getScreenCTM();
  if (!ctm) return null;
  const point = svg.createSVGPoint();
  point.x = clientX;
  point.y = clientY;
  return point.matrixTransform(ctm.inverse());
}

function bindBenchmarkCumulativeChartHover() {
  if (!resultContentEl) return;
  resultContentEl.querySelectorAll(".benchmark-cumulative-chart").forEach((chart) => {
    const svg = chart.querySelector(".benchmark-cum-svg");
    const hoverLayer = svg?.querySelector(".benchmark-cum-hover");
    const labelLayer = hoverLayer?.querySelector(".benchmark-cum-hover-labels");
    const hoverLine = hoverLayer?.querySelector(".benchmark-cum-hover-x");
    if (!svg || !hoverLayer || !labelLayer || !hoverLine || svg.dataset.hoverBound === "1") {
      return;
    }
    svg.dataset.hoverBound = "1";

    const markers = [...svg.querySelectorAll(".benchmark-cum-marker")];
    if (!markers.length) return;

    const plotLeft = Number(chart.dataset.plotLeft) || 0;
    const plotRight = Number(chart.dataset.plotRight) || 0;
    const plotTop = Number(chart.dataset.plotTop) || 0;
    const plotBottom = Number(chart.dataset.plotBottom) || 0;
    const hoverRadius = 18;

    const byN = new Map();
    for (const marker of markers) {
      const n = Number(marker.dataset.n);
      if (!Number.isFinite(n)) continue;
      if (!byN.has(n)) byN.set(n, []);
      byN.get(n).push(marker);
    }

    const clearHover = () => {
      hoverLayer.setAttribute("hidden", "");
      labelLayer.replaceChildren();
      markers.forEach((marker) => {
        marker.classList.remove("is-active");
        marker.setAttribute("r", "3.2");
        marker.setAttribute("stroke-width", "1");
      });
    };

    const showAtN = (n) => {
      const group = byN.get(n) || [];
      if (!group.length) {
        clearHover();
        return;
      }
      const x = Number(group[0].getAttribute("cx"));
      hoverLine.setAttribute("x1", String(x));
      hoverLine.setAttribute("x2", String(x));
      hoverLayer.removeAttribute("hidden");

      markers.forEach((marker) => {
        const active = Number(marker.dataset.n) === n;
        marker.classList.toggle("is-active", active);
        marker.setAttribute("r", active ? "5" : "3.2");
        marker.setAttribute("stroke-width", active ? "1.5" : "1");
      });

      const showModelName = group.length > 1;
      const labelNodes = group
        .slice()
        .sort((left, right) => Number(left.getAttribute("cy")) - Number(right.getAttribute("cy")))
        .map((marker) => {
          const cx = Number(marker.getAttribute("cx"));
          const cy = Number(marker.getAttribute("cy"));
          const pct = marker.dataset.pct || "0.0";
          const label = marker.dataset.label || "";
          const color = marker.dataset.color || "#111";
          const text = showModelName ? `${label} ${pct}%` : `${pct}%`;
          const placeLeft = cx > (plotLeft + plotRight) / 2;
          const textX = placeLeft ? cx - 8 : cx + 8;
          const anchor = placeLeft ? "end" : "start";
          // Rough width for background pill; keeps labels readable on dense charts.
          const approxWidth = Math.max(36, text.length * 6.2 + 10);
          const rectX = placeLeft ? textX - approxWidth : textX;
          return `
            <g class="benchmark-cum-value-label">
              <rect
                x="${rectX.toFixed(1)}"
                y="${(cy - 10).toFixed(1)}"
                width="${approxWidth.toFixed(1)}"
                height="16"
                rx="3"
                ry="3"
              />
              <text
                x="${textX.toFixed(1)}"
                y="${(cy + 2).toFixed(1)}"
                text-anchor="${anchor}"
                fill="${color}"
              >${escapeHtml(text)}</text>
            </g>
          `;
        });
      labelLayer.innerHTML = labelNodes.join("");
    };

    svg.addEventListener("mousemove", (event) => {
      const pt = clientToSvgPoint(svg, event.clientX, event.clientY);
      if (!pt) {
        clearHover();
        return;
      }
      if (pt.x < plotLeft - 8 || pt.x > plotRight + 8 || pt.y < plotTop - 8 || pt.y > plotBottom + 8) {
        clearHover();
        return;
      }

      let best = null;
      let bestDist = Infinity;
      for (const marker of markers) {
        const cx = Number(marker.getAttribute("cx"));
        const cy = Number(marker.getAttribute("cy"));
        const dist = Math.hypot(pt.x - cx, pt.y - cy);
        if (dist < bestDist) {
          bestDist = dist;
          best = marker;
        }
      }
      if (!best || bestDist > hoverRadius) {
        clearHover();
        return;
      }
      showAtN(Number(best.dataset.n));
    });

    svg.addEventListener("mouseleave", clearHover);
  });
}

function renderBenchmarkLeaderboardHtml(
  summary,
  {
    totalSeeds = null,
    failedCount = 0,
    completedCount = null,
    runId = null,
    showModelFilter = false,
    job = null,
  } = {},
) {
  summary = normalizeBenchmarkSummary(summary);
  if (!summary?.per_model?.length) {
    return `<div class="step-detail muted">No benchmark summary available.</div>`;
  }
  const excluded = showModelFilter ? getExcludedBenchmarkModelIds(runId) : new Set();
  const chartHtml =
    job && showModelFilter
      ? renderBenchmarkCumulativeChartHtml(job, { excluded })
      : "";

  function renderMergedJudgeTable(judgeBlocks) {
    const modelMap = new Map();
    for (const block of judgeBlocks) {
      const judgeModelId = block.judge_model_id || block.judge_slot || "Judge";
      if (excluded.has(normalizeModelId(judgeModelId))) continue;
      for (const row of block.per_model || []) {
        const proposerModelId = normalizeModelId(row.proposer_model_id);
        if (excluded.has(proposerModelId)) continue;
        const key = proposerModelId || row.proposer || "?";
        if (!modelMap.has(key)) {
          modelMap.set(key, {
            proposer: row.proposer || "?",
            proposerModelId,
            rows: [],
          });
        }
        modelMap.get(key).rows.push({
          judgeModelId,
          row,
        });
      }
    }

    const models = sortBenchmarkLeaderboardModels([...modelMap.values()]);

    const rows = models
      .flatMap((modelData, groupIndex) => {
        const groupClass = benchmarkModelGroupClass(groupIndex);
        const judgeRows = sortLeaderboardJudgeRows(modelData.rows);
        const rowspan = judgeRows.length + 2;
        const judgeRates = judgeRows.map((entry) => benchmarkSummaryRowMatchRate(entry.row));
        const judgeRowsHtml = judgeRows
          .map((entry, index) => {
            const { row, judgeModelId } = entry;
            const matchRate = formatMatchRate(benchmarkSummaryRowMatchRate(row));
            const modelCell =
              index === 0
                ? `<td rowspan="${rowspan}" class="benchmark-model-cell">${escapeHtml(modelData.proposer)}</td>`
                : "";
            return `
          <tr class="${groupClass}">
            ${modelCell}
            <td class="benchmark-judge-model-cell muted">${escapeHtml(judgeModelId)}</td>
            <td class="benchmark-match-rate-cell"><strong>${escapeHtml(matchRate)}</strong></td>
            <td class="muted">${escapeHtml(String(row.paper_count ?? 0))}</td>
          </tr>
        `;
          })
          .join("");
        const avgRate = judgeRates.reduce((sum, rate) => sum + rate, 0) / judgeRates.length;
        const avgRow = `
          <tr class="benchmark-model-avg-row ${groupClass}">
            <td class="benchmark-judge-model-cell muted"><strong>Average</strong></td>
            <td class="benchmark-match-rate-cell"><strong>${escapeHtml(formatMatchRate(avgRate))}</strong></td>
            <td class="muted benchmark-avg-cell">—</td>
          </tr>
        `;
        const stdDevLabel =
          judgeRates.length > 1 ? formatMatchRateStdDev(matchRateStdDev(judgeRates)) : "—";
        const stdDevRow = `
          <tr class="benchmark-model-stddev-row ${groupClass}">
            <td class="benchmark-judge-model-cell muted"><strong>Std dev</strong></td>
            <td class="benchmark-match-rate-cell muted"><strong>${escapeHtml(stdDevLabel)}</strong></td>
            <td class="muted benchmark-avg-cell">—</td>
          </tr>
        `;
        return judgeRowsHtml + avgRow + stdDevRow;
      })
      .join("");

    if (!rows) {
      return `<div class="step-detail muted">No models are included in this view.</div>`;
    }

    return `
      <table class="tournament-table reference-table benchmark-table">
        <thead>
          <tr>
            <th>Model</th>
            <th>Judge Model</th>
            <th>Match rate</th>
            <th>Papers</th>
          </tr>
        </thead>
        <tbody>${rows}</tbody>
      </table>
    `;
  }

  const perJudge = summary.per_judge || [];
  const judgeBlocks =
    perJudge.length > 0
      ? perJudge
      : [
          {
            judge_model_id: summary.judge_model_ids?.[0] || "Judge",
            per_model: summary.per_model,
          },
        ];
  const tableHtml = renderMergedJudgeTable(judgeBlocks);

  const completed = completedCount ?? summary.total_papers ?? 0;
  const total = totalSeeds ?? completed;
  const failedLabel = failedCount > 0 ? ` · ${failedCount} failed` : "";
  const progressLabel =
    total > completed
      ? `${completed}/${total} seed papers completed${failedLabel}`
      : `${completed} seed papers`;

  return `
    <div class="summary-card benchmark-summary-card">
      <p><strong>Reconstruction benchmark</strong></p>
      <p class="muted">${escapeHtml(progressLabel)} · ${summary.total_cases || 0} model evaluations</p>
      ${showModelFilter ? renderBenchmarkModelFilterHtml(summary, runId) : ""}
      ${chartHtml}
      ${tableHtml}
    </div>
  `;
}

function formatMatchRate(value) {
  const rate = Number(value);
  if (!Number.isFinite(rate)) return "0.0%";
  return `${(rate * 100).toFixed(1)}%`;
}

function matchRateStdDev(values) {
  const rates = values.filter((value) => Number.isFinite(value));
  if (rates.length <= 1) return 0;
  const mean = rates.reduce((sum, value) => sum + value, 0) / rates.length;
  const variance =
    rates.reduce((sum, value) => sum + (value - mean) ** 2, 0) / (rates.length - 1);
  return Math.sqrt(variance);
}

function formatMatchRateStdDev(value) {
  const stdDev = Number(value);
  if (!Number.isFinite(stdDev) || stdDev <= 0) return "0%";
  const percent = stdDev * 100;
  return percent < 10 ? `${percent.toFixed(1)}%` : `${Math.round(percent)}%`;
}

function matchedHypothesisIds(verdict) {
  if (!verdict) return new Set();
  const perHypothesis = verdict.hypothesis_verdicts || [];
  if (perHypothesis.length) {
    return new Set(
      perHypothesis.filter((item) => Boolean(item?.matched)).map((item) => item.hypothesis_id),
    );
  }
  const legacyVerdict = String(verdict.verdict || "").toLowerCase();
  if ((legacyVerdict === "match" || legacyVerdict === "hit") && verdict.matched_hypothesis_id) {
    return new Set([verdict.matched_hypothesis_id]);
  }
  return new Set();
}

function eligibleVerdictsForCase(benchmarkCase, judgeModelIds = []) {
  const configuredIds = judgeModelIds.length
    ? judgeModelIds
    : [...new Set((benchmarkCase.verdicts || []).map((item) => item.judge_model_id).filter(Boolean))];
  const verdicts = [];
  const seen = new Set();
  for (const judgeModelId of configuredIds) {
    if (judgeModelId === benchmarkCase.proposer_model_id) continue;
    const verdict = (benchmarkCase.verdicts || []).find((item) => item.judge_model_id === judgeModelId);
    if (!verdict || seen.has(verdict.judge_model_id)) continue;
    verdicts.push(verdict);
    seen.add(verdict.judge_model_id);
  }
  if (verdicts.length) return verdicts;
  return (benchmarkCase.verdicts || []).filter(
    (verdict) => verdict.judge_model_id !== benchmarkCase.proposer_model_id,
  );
}

function computeCaseMatchFromVerdicts(benchmarkCase, judgeModelIds = []) {
  const reconstruction = benchmarkCase?.reconstruction;
  const n = reconstruction?.hypotheses?.length || 0;
  if (!n) {
    return {
      match_rate: 0,
      match_count: 0,
      hypothesis_count: 0,
    };
  }
  const verdicts = eligibleVerdictsForCase(benchmarkCase, judgeModelIds);
  if (!verdicts.length) {
    return {
      match_rate: Number(benchmarkCase.match_rate) || 0,
      match_count: Number(benchmarkCase.match_count) || 0,
      hypothesis_count: n,
    };
  }
  let rateSum = 0;
  let countSum = 0;
  for (const verdict of verdicts) {
    const matchedIds = matchedHypothesisIds(verdict);
    const c = Array.from({ length: n }, (_, index) => `hypothesis-${index + 1}`).filter((id) =>
      matchedIds.has(id),
    ).length;
    rateSum += c / n;
    countSum += c;
  }
  const judgeCount = verdicts.length;
  return {
    match_rate: rateSum / judgeCount,
    match_count: countSum / judgeCount,
    hypothesis_count: n,
  };
}

function benchmarkCaseMatchRate(benchmarkCase, judgeModelIds = []) {
  if (!benchmarkCase) return 0;
  if ((benchmarkCase.verdicts || []).length) {
    return computeCaseMatchFromVerdicts(benchmarkCase, judgeModelIds).match_rate;
  }
  return Number(benchmarkCase.match_rate) || 0;
}

function benchmarkCaseMatchLabel(benchmarkCase, judgeModelIds = []) {
  return formatMatchRate(benchmarkCaseMatchRate(benchmarkCase, judgeModelIds));
}

function renderBenchmarkMatchRateHeaderHtml(benchmarkCase, judgeModelIds = []) {
  const rate = benchmarkCaseMatchRate(benchmarkCase, judgeModelIds);
  const label = benchmarkCaseMatchLabel(benchmarkCase, judgeModelIds);
  const statusClass = rate > 0 ? "pass" : "fail";
  return `<span class="benchmark-match-rate-label ${statusClass}">Match rate: ${escapeHtml(label)}</span>`;
}

function verdictMatchRate(verdict, hypothesisIds = []) {
  if (!verdict) return 0;
  const n = hypothesisIds.length;
  if (!n) {
    const legacyVerdict = String(verdict.verdict || "").toLowerCase();
    const matched = legacyVerdict === "match" || legacyVerdict === "hit";
    return matched ? 1 : 0;
  }
  const matchedIds = matchedHypothesisIds(verdict);
  const c = hypothesisIds.filter((id) => matchedIds.has(id)).length;
  return c / n;
}

function verdictMatchLabel(verdict, hypothesisIds = []) {
  return formatMatchRate(verdictMatchRate(verdict, hypothesisIds));
}

function sortJudgeVerdictsByMatchRate(verdicts, hypothesisIds = []) {
  return [...verdicts].sort((left, right) => {
    const rateDiff = verdictMatchRate(right, hypothesisIds) - verdictMatchRate(left, hypothesisIds);
    if (rateDiff !== 0) return rateDiff;
    const leftId = left.judge_model_id || left.judge_slot || "";
    const rightId = right.judge_model_id || right.judge_slot || "";
    return leftId.localeCompare(rightId);
  });
}

function sortLeaderboardJudgeRows(rows) {
  return [...rows].sort((left, right) => {
    const rateDiff =
      benchmarkSummaryRowMatchRate(right.row) - benchmarkSummaryRowMatchRate(left.row);
    if (rateDiff !== 0) return rateDiff;
    return String(left.judgeModelId).localeCompare(String(right.judgeModelId));
  });
}

function avgBenchmarkMatchRate(cases, judgeModelIds = []) {
  if (!cases?.length) return 0;
  return cases.reduce((sum, item) => sum + benchmarkCaseMatchRate(item, judgeModelIds), 0) / cases.length;
}

function benchmarkDimensionClass(value) {
  const normalized = String(value || "miss").toLowerCase();
  if (normalized === "match") return "pass";
  if (normalized === "partial") return "neutral";
  return "fail";
}

function renderJudgeDimensionsHtml(dimensions) {
  if (!dimensions) return "";
  const labels = {
    problem: "Problem",
    method: "Method",
    contribution: "Contribution",
  };
  const chips = Object.entries(labels)
    .map(([key, label]) => {
      const value = String(dimensions[key] || "miss").toLowerCase();
      return `<span class="benchmark-dimension-chip verdict-tag ${benchmarkDimensionClass(value)}">${escapeHtml(label)}: ${escapeHtml(value)}</span>`;
    })
    .join("");
  return `<div class="benchmark-dimensions">${chips}</div>`;
}

function benchmarkVerdictClass(verdictLabel) {
  const label = String(verdictLabel || "").toLowerCase();
  if (label === "match" || label === "hit") return "pass";
  return "fail";
}

function benchmarkCaseStatusLabel(benchmarkCase, judgeModelIds = []) {
  if (!benchmarkCase) return "Judged";
  const rate = benchmarkCaseMatchRate(benchmarkCase, judgeModelIds);
  if (rate > 0) return `Match ${benchmarkCaseMatchLabel(benchmarkCase, judgeModelIds)}`;
  return "No match";
}

function resolveStreamJudgeModelIds(job = currentJob, info = null) {
  if (info?.benchmarkSummary?.judge_model_ids?.length) {
    return info.benchmarkSummary.judge_model_ids;
  }
  const summary = resolveBenchmarkSummary(job);
  if (summary?.judge_model_ids?.length) {
    return summary.judge_model_ids;
  }
  const started = (job?.events || []).find((event) => event.event_type === "run_started");
  return started?.payload?.judge_model_ids || [];
}

function lookupBenchmarkCasesFromJob(group, job = currentJob) {
  if (!group || !job) return [];
  const identityKey = group.identityKey || paperBatchIdentityKey(group.identityPayload || {});
  const paperIndex = Number(group.paperIndex || 0);
  const results = getJobResults(job);
  if (paperIndex > 0 && paperIndex <= results.length) {
    const byIndex = results[paperIndex - 1];
    if (byIndex?.benchmark_cases?.length) {
      return byIndex.benchmark_cases;
    }
  }
  if (!identityKey) return [];
  for (const result of results) {
    const keys = [result.seed_paper_id, result.seed_paper_title, result.seed_query]
      .map(seedIdentityKey)
      .filter(Boolean);
    if (keys.includes(identityKey)) {
      return result.benchmark_cases || [];
    }
  }
  return [];
}

function resolveBenchmarkCasesForPaperGroup(group, job = currentJob) {
  const streamed = group?.benchmarkCases || [];
  const fromJob = lookupBenchmarkCasesFromJob(group, job);
  if (fromJob.length) {
    if (!streamed.length || fromJob.length >= streamed.length) {
      return fromJob;
    }
  }
  return streamed;
}

function upsertBenchmarkCaseList(cases, benchmarkCase) {
  if (!benchmarkCase) return null;
  if (!cases) return null;
  const proposer = benchmarkCase.proposer;
  let existing = cases.find((item) => item.proposer === proposer);
  if (!existing) {
    const created = {
      ...benchmarkCase,
      verdicts: [...(benchmarkCase.verdicts || [])],
    };
    cases.push(created);
    return created;
  }
  if (!existing.reconstruction && benchmarkCase.reconstruction) {
    existing.reconstruction = benchmarkCase.reconstruction;
  }
  if (!existing.proposer_model_id && benchmarkCase.proposer_model_id) {
    existing.proposer_model_id = benchmarkCase.proposer_model_id;
  }
  const verdicts = existing.verdicts || [];
  for (const verdict of benchmarkCase.verdicts || []) {
    const judgeModelId = verdict.judge_model_id;
    if (!judgeModelId) continue;
    const index = verdicts.findIndex((item) => item.judge_model_id === judgeModelId);
    if (index >= 0) {
      verdicts[index] = verdict;
    } else {
      verdicts.push(verdict);
    }
  }
  existing.verdicts = verdicts;
  return existing;
}

function upsertPaperBatchBenchmarkCase(group, benchmarkCase) {
  if (!group || !benchmarkCase) return null;
  if (!group.benchmarkCases) {
    group.benchmarkCases = [];
  }
  return upsertBenchmarkCaseList(group.benchmarkCases, benchmarkCase);
}

function upsertSessionBenchmarkCase(sessionGroup, benchmarkCase) {
  if (!sessionGroup || !benchmarkCase) return null;
  if (!sessionGroup.benchmarkCases) {
    sessionGroup.benchmarkCases = [];
  }
  return upsertBenchmarkCaseList(sessionGroup.benchmarkCases, benchmarkCase);
}

function enrichReconstructionJudgedInfo(info, event, job = currentJob) {
  if (!info?.benchmarkCase) return info;
  const proposer = event.payload?.proposer || info.model || "proposer";
  const judgeModelIds = resolveStreamJudgeModelIds(job, info);
  let mergedCase = info.benchmarkCase;

  let sessionGroup =
    activeSessionGroup && activeSessionGroup.proposer === proposer ? activeSessionGroup : null;
  if (!sessionGroup && streamLogEl) {
    sessionGroup = findSessionGroupForProposer(streamLogEl, proposer);
    if (sessionGroup && !sessionGroup.benchmarkCases) {
      sessionGroup.benchmarkCases = [];
    }
  }
  if (sessionGroup) {
    mergedCase = upsertSessionBenchmarkCase(sessionGroup, info.benchmarkCase) || mergedCase;
  }

  const judgedGroup = findPaperBatchGroup(event.payload) || activePaperBatchGroup;
  if (judgedGroup) {
    mergedCase = upsertPaperBatchBenchmarkCase(judgedGroup, info.benchmarkCase) || mergedCase;
  }

  // Card header/detail use this event's judge only; mergedCase stays for session/paper aggregates.
  const computed = computeCaseMatchFromVerdicts(info.benchmarkCase, judgeModelIds);
  const matchLabel = formatMatchRate(computed.match_rate);
  return {
    ...info,
    mergedBenchmarkCase: mergedCase,
    detail: `Match rate: ${matchLabel}`,
    benchmarkCase: {
      ...info.benchmarkCase,
      match_rate: computed.match_rate,
      match_count: computed.match_count,
    },
  };
}

function paperBatchMatchStatusLabel(cases, judgeModelIds = []) {
  if (!cases?.length) return "";
  return `Match rate ${formatMatchRate(avgBenchmarkMatchRate(cases, judgeModelIds))}`;
}

function paperBatchMatchStatusClass(cases, judgeModelIds = []) {
  if (!cases?.length) return "neutral";
  return avgBenchmarkMatchRate(cases, judgeModelIds) > 0 ? "pass" : "fail";
}

function updatePaperBatchGroupMatchStatus(group, job = currentJob, info = null) {
  if (!group?.statusEl || !isBatchBenchmarkRun(job)) return;
  const cases = resolveBenchmarkCasesForPaperGroup(group, job);
  if (!cases.length) return;
  const judgeModelIds = resolveStreamJudgeModelIds(job, info);
  const statusClass = paperBatchMatchStatusClass(cases, judgeModelIds);
  group.statusEl.textContent = ` · ${paperBatchMatchStatusLabel(cases, judgeModelIds)}`;
  group.statusEl.className = `session-group-status paper-batch-status verdict-tag ${statusClass}`;
}

function refreshAllPaperBatchMatchStatuses(job = currentJob) {
  if (!streamLogEl || !isBatchBenchmarkRun(job)) return;
  const judgeModelIds = resolveStreamJudgeModelIds(job);
  streamLogEl.querySelectorAll(".paper-batch-group").forEach((details) => {
    const statusEl = details.querySelector(".paper-batch-status");
    if (!statusEl || statusEl.textContent.includes("Failed")) return;
    const paperIndex = Number(details.dataset.paperIndex || 0);
    const group =
      (paperIndex ? paperBatchGroupsByIndex.get(paperIndex) : null) ||
      findPaperBatchGroup({ paper_index: paperIndex });
    const wrapper =
      group ||
      ({
        paperIndex,
        identityPayload: {},
        benchmarkCases: [],
        statusEl,
      });
    wrapper.statusEl = statusEl;
    const cases = resolveBenchmarkCasesForPaperGroup(wrapper, job);
    if (!cases.length) return;
    const statusClass = paperBatchMatchStatusClass(cases, judgeModelIds);
    statusEl.textContent = ` · ${paperBatchMatchStatusLabel(cases, judgeModelIds)}`;
    statusEl.className = `session-group-status paper-batch-status verdict-tag ${statusClass}`;
  });
}

function hypothesisMatchedByVerdict(verdict, hypothesisId) {
  if (!verdict) return false;
  const perHypothesis = verdict.hypothesis_verdicts || [];
  if (perHypothesis.length) {
    return perHypothesis.some(
      (item) => item?.hypothesis_id === hypothesisId && Boolean(item?.matched),
    );
  }
  const legacyVerdict = String(verdict.verdict || "").toLowerCase();
  if (legacyVerdict !== "match" && legacyVerdict !== "hit") {
    return false;
  }
  return verdict.matched_hypothesis_id === hypothesisId;
}

function collectBenchmarkHypothesisIds(verdicts) {
  const hypothesisIds = [];
  for (const verdict of verdicts || []) {
    for (const item of verdict.hypothesis_verdicts || []) {
      const id = item?.hypothesis_id;
      if (id && !hypothesisIds.includes(id)) {
        hypothesisIds.push(id);
      }
    }
  }
  hypothesisIds.sort((a, b) => {
    const numA = Number(String(a).replace(/\D/g, ""));
    const numB = Number(String(b).replace(/\D/g, ""));
    if (numA && numB) return numA - numB;
    return String(a).localeCompare(String(b));
  });
  return hypothesisIds;
}

function renderBenchmarkHypothesisVerdictCell(item) {
  const matched = Boolean(item?.matched);
  const verdictClass = matched ? "pass" : "fail";
  const label = matched ? "match" : "no match";
  return `<td class="benchmark-hypothesis-verdict-cell"><span class="verdict-tag ${verdictClass}">${escapeHtml(label)}</span></td>`;
}

function renderBenchmarkJudgeRationalesHtml(verdicts, hypothesisIds = []) {
  if (!verdicts?.length) return "";

  const panels = verdicts
    .map((verdict) => {
      const judgeModelId = verdict.judge_model_id || verdict.judge_slot || "judge";
      const byId = Object.fromEntries(
        (verdict.hypothesis_verdicts || []).map((item) => [item.hypothesis_id, item]),
      );

      let bodyHtml = "";
      if (hypothesisIds.length) {
        const items = hypothesisIds
          .map((id) => {
            const item = byId[id];
            const matched = Boolean(item?.matched);
            const verdictClass = matched ? "pass" : "fail";
            const label = matched ? "match" : "no match";
            const rationale = String(item?.rationale || "").trim();
            const rationaleHtml = rationale
              ? `<p class="benchmark-rationale report-rationale muted">${escapeHtml(rationale)}</p>`
              : "";
            return `
              <div class="benchmark-judge-hypothesis-rationale">
                <div class="benchmark-judge-hypothesis-rationale-header">
                  <span class="benchmark-judge-hypothesis-id">${escapeHtml(id)}</span>
                  <span class="verdict-tag ${verdictClass}">${escapeHtml(label)}</span>
                </div>
                ${rationaleHtml}
              </div>
            `;
          })
          .join("");
        bodyHtml = `<div class="benchmark-judge-hypothesis-rationales">${items}</div>`;
      } else {
        const legacyVerdict = String(verdict.verdict || "").toLowerCase();
        const matched = legacyVerdict === "match" || legacyVerdict === "hit";
        const verdictClass = matched ? "pass" : "fail";
        const label = matched
          ? `${verdict.matched_hypothesis_id || "match"}: match`
          : "no match";
        const rationale = String(verdict.rationale || "").trim();
        const rationaleHtml = rationale
          ? `<p class="benchmark-rationale report-rationale muted">${escapeHtml(rationale)}</p>`
          : "";
        bodyHtml = `
          <div class="benchmark-judge-hypothesis-rationale">
            <div class="benchmark-judge-hypothesis-rationale-header">
              <span class="verdict-tag ${verdictClass}">${escapeHtml(label)}</span>
            </div>
            ${rationaleHtml}
          </div>
        `;
      }

      const dimensionsHtml = renderJudgeDimensionsHtml(verdict.dimensions);
      const innerHtml = `${dimensionsHtml}${bodyHtml}`;
      if (!innerHtml.trim()) return "";

      return renderCollapsible(`Judge comments · ${judgeModelId}`, innerHtml, {
        open: false,
        className: "benchmark-judge-rationale-panel",
      });
    })
    .filter(Boolean)
    .join("");

  if (!panels) return "";
  return `<div class="benchmark-judge-rationales">${panels}</div>`;
}

function renderBenchmarkModelAverageRow(hypothesisIds, averageLabel, groupClass = "") {
  const emptyCells = hypothesisIds.length
    ? hypothesisIds
        .map(() => `<td class="benchmark-hypothesis-verdict-cell benchmark-avg-cell muted">—</td>`)
        .join("")
    : `<td class="benchmark-hypothesis-verdict-cell benchmark-avg-cell muted">—</td>`;
  return `
    <tr class="benchmark-model-avg-row ${groupClass}">
      <td class="benchmark-judge-model-cell muted"><strong>Average</strong></td>
      ${emptyCells}
      <td class="benchmark-match-rate-cell"><strong>${escapeHtml(averageLabel)}</strong></td>
    </tr>
  `;
}

function renderBenchmarkModelStdDevRow(hypothesisIds, stdDevLabel, groupClass = "") {
  const emptyCells = hypothesisIds.length
    ? hypothesisIds
        .map(() => `<td class="benchmark-hypothesis-verdict-cell benchmark-avg-cell muted">—</td>`)
        .join("")
    : `<td class="benchmark-hypothesis-verdict-cell benchmark-avg-cell muted">—</td>`;
  return `
    <tr class="benchmark-model-stddev-row ${groupClass}">
      <td class="benchmark-judge-model-cell muted"><strong>Std dev</strong></td>
      ${emptyCells}
      <td class="benchmark-match-rate-cell muted"><strong>${escapeHtml(stdDevLabel)}</strong></td>
    </tr>
  `;
}

function benchmarkModelGroupClass(groupIndex) {
  return groupIndex % 2 === 1 ? "benchmark-model-group-alt" : "";
}

function sortBenchmarkCasesByMatchRate(cases, judgeModelIds = []) {
  return [...cases].sort((left, right) => {
    const rateDiff =
      benchmarkCaseMatchRate(right, judgeModelIds) - benchmarkCaseMatchRate(left, judgeModelIds);
    if (rateDiff !== 0) return rateDiff;
    return String(left.proposer || left.proposer_model_id || "").localeCompare(
      String(right.proposer || right.proposer_model_id || ""),
    );
  });
}

function leaderboardModelAverageRate(modelData) {
  const judgeRows = modelData?.rows || [];
  if (!judgeRows.length) return 0;
  return (
    judgeRows.reduce((sum, entry) => sum + benchmarkSummaryRowMatchRate(entry.row), 0) /
    judgeRows.length
  );
}

function sortBenchmarkLeaderboardModels(models) {
  return [...models].sort((left, right) => {
    const rateDiff = leaderboardModelAverageRate(right) - leaderboardModelAverageRate(left);
    if (rateDiff !== 0) return rateDiff;
    return String(left.proposer).localeCompare(String(right.proposer));
  });
}

function renderBenchmarkMergedVerdictsTableHtml(benchmarkCases, { judgeModelIds = [] } = {}) {
  if (!benchmarkCases?.length) return "";

  const sortedCases = sortBenchmarkCasesByMatchRate(benchmarkCases, judgeModelIds);
  const allVerdicts = sortedCases.flatMap((benchmarkCase) =>
    eligibleVerdictsForCase(benchmarkCase, judgeModelIds),
  );
  if (!allVerdicts.length) return "";

  const hypothesisIds = collectBenchmarkHypothesisIds(allVerdicts);
  if (!hypothesisIds.length) {
    const rows = sortedCases
      .flatMap((benchmarkCase, groupIndex) => {
        const groupClass = benchmarkModelGroupClass(groupIndex);
        const verdicts = sortJudgeVerdictsByMatchRate(
          eligibleVerdictsForCase(benchmarkCase, judgeModelIds),
        );
        if (!verdicts.length) return [];

        const modelLabel = benchmarkCase.proposer || benchmarkCase.proposer_model_id || "?";
        const modelTitle =
          benchmarkCase.proposer_model_id && benchmarkCase.proposer_model_id !== benchmarkCase.proposer
            ? benchmarkCase.proposer_model_id
            : "";
        const modelCellHtml = `<td rowspan="${verdicts.length + 2}" class="benchmark-model-cell"${
          modelTitle ? ` title="${escapeHtml(modelTitle)}"` : ""
        }>${escapeHtml(modelLabel)}</td>`;

        const judgeRows = verdicts
          .map((verdict, index) => {
            const judgeModelId = verdict.judge_model_id || verdict.judge_slot || "judge";
            const judgeSlot = verdict.judge_slot || "judge";
            const legacyVerdict = String(verdict.verdict || "").toLowerCase();
            const matched = legacyVerdict === "match" || legacyVerdict === "hit";
            const verdictClass = matched ? "pass" : "fail";
            const label = matched
              ? `${verdict.matched_hypothesis_id || "match"}: match`
              : "no match";
            const modelCell = index === 0 ? modelCellHtml : "";
            const matchRateLabel = verdictMatchLabel(verdict);
            return `
            <tr class="${groupClass}">
              ${modelCell}
              <td class="benchmark-judge-model-cell muted" title="${escapeHtml(judgeSlot)}">${escapeHtml(judgeModelId)}</td>
              <td class="benchmark-hypothesis-verdict-cell"><span class="verdict-tag ${verdictClass}">${escapeHtml(label)}</span></td>
              <td class="benchmark-match-rate-cell"><strong>${escapeHtml(matchRateLabel)}</strong></td>
            </tr>
          `;
          })
          .join("");
        const judgeRates = verdicts.map((verdict) => verdictMatchRate(verdict));
        const stdDevLabel =
          judgeRates.length > 1 ? formatMatchRateStdDev(matchRateStdDev(judgeRates)) : "—";
        const avgRow = renderBenchmarkModelAverageRow(
          [],
          benchmarkCaseMatchLabel(benchmarkCase, judgeModelIds),
          groupClass,
        );
        const stdDevRow = renderBenchmarkModelStdDevRow([], stdDevLabel, groupClass);
        return judgeRows + avgRow + stdDevRow;
      })
      .join("");

    return `
      <table class="tournament-table reference-table benchmark-verdict-table">
        <thead>
          <tr>
            <th>Model</th>
            <th>Judge Model</th>
            <th>Verdict</th>
            <th>Match rate</th>
          </tr>
        </thead>
        <tbody>${rows}</tbody>
      </table>
    `;
  }

  const headerCells = hypothesisIds.map((id) => `<th>${escapeHtml(id)}</th>`).join("");
  const rows = sortedCases
    .flatMap((benchmarkCase, groupIndex) => {
      const groupClass = benchmarkModelGroupClass(groupIndex);
      const verdicts = sortJudgeVerdictsByMatchRate(
        eligibleVerdictsForCase(benchmarkCase, judgeModelIds),
        hypothesisIds,
      );
      if (!verdicts.length) return [];

      const modelLabel = benchmarkCase.proposer || benchmarkCase.proposer_model_id || "?";
      const modelTitle =
        benchmarkCase.proposer_model_id && benchmarkCase.proposer_model_id !== benchmarkCase.proposer
          ? benchmarkCase.proposer_model_id
          : "";
      const modelCellHtml = `<td rowspan="${verdicts.length + 2}" class="benchmark-model-cell"${
        modelTitle ? ` title="${escapeHtml(modelTitle)}"` : ""
      }>${escapeHtml(modelLabel)}</td>`;

      const judgeRows = verdicts
        .map((verdict, index) => {
          const judgeModelId = verdict.judge_model_id || verdict.judge_slot || "judge";
          const judgeSlot = verdict.judge_slot || "judge";
          const byId = Object.fromEntries(
            (verdict.hypothesis_verdicts || []).map((item) => [item.hypothesis_id, item]),
          );
          const cells = hypothesisIds
            .map((id) => renderBenchmarkHypothesisVerdictCell(byId[id]))
            .join("");
          const matchRateLabel = verdictMatchLabel(verdict, hypothesisIds);
          const modelCell = index === 0 ? modelCellHtml : "";
          return `
          <tr class="${groupClass}">
            ${modelCell}
            <td class="benchmark-judge-model-cell muted" title="${escapeHtml(judgeSlot)}">${escapeHtml(judgeModelId)}</td>
            ${cells}
            <td class="benchmark-match-rate-cell"><strong>${escapeHtml(matchRateLabel)}</strong></td>
          </tr>
        `;
        })
        .join("");
      const judgeRates = verdicts.map((verdict) => verdictMatchRate(verdict, hypothesisIds));
      const stdDevLabel =
        judgeRates.length > 1 ? formatMatchRateStdDev(matchRateStdDev(judgeRates)) : "—";
      const avgRow = renderBenchmarkModelAverageRow(
        hypothesisIds,
        benchmarkCaseMatchLabel(benchmarkCase, judgeModelIds),
        groupClass,
      );
      const stdDevRow = renderBenchmarkModelStdDevRow(hypothesisIds, stdDevLabel, groupClass);
      return judgeRows + avgRow + stdDevRow;
    })
    .join("");

  return `
    <table class="tournament-table reference-table benchmark-verdict-table">
      <thead>
        <tr>
          <th>Model</th>
          <th>Judge Model</th>
          ${headerCells}
          <th>Match rate</th>
        </tr>
      </thead>
      <tbody>${rows}</tbody>
    </table>
  `;
}

function renderBenchmarkCaseDetailsHtml(
  benchmarkCase,
  { runId = selectedRunId, judgeModelIds = [] } = {},
) {
  if (!benchmarkCase) return "";
  const verdicts = eligibleVerdictsForCase(benchmarkCase, judgeModelIds);
  const reconstruction = benchmarkCase.reconstruction;
  const hypothesisIds = collectBenchmarkHypothesisIds(verdicts);
  const hypothesesHtml = (reconstruction?.hypotheses || [])
    .map((idea, index) => {
      const hypothesisId = `hypothesis-${index + 1}`;
      return renderPlausibleIdeaHtml(idea, `Hypothesis ${index + 1}`, {
        open: false,
        highlight: verdicts.some((verdict) => hypothesisMatchedByVerdict(verdict, hypothesisId)),
        runId,
      });
    })
    .join("");
  const judgeRationalesHtml = renderBenchmarkJudgeRationalesHtml(verdicts, hypothesisIds);
  return `
    <div class="benchmark-case-details">
      ${hypothesesHtml}
      ${judgeRationalesHtml}
    </div>
  `;
}

function renderBenchmarkCaseCollapsibleHtml(
  benchmarkCase,
  { runId = selectedRunId, judgeModelIds = [] } = {},
) {
  if (!benchmarkCase) return "";
  const proposer = benchmarkCase.proposer || benchmarkCase.proposer_model_id || "?";
  const matchRate = benchmarkCaseMatchLabel(benchmarkCase, judgeModelIds);
  const detailsHtml = renderBenchmarkCaseDetailsHtml(benchmarkCase, { runId, judgeModelIds });
  if (!detailsHtml.trim()) return "";
  return renderCollapsible(`${proposer} · Match rate ${matchRate}`, detailsHtml, {
    open: false,
    className: "benchmark-model-details-panel",
  });
}

function renderBenchmarkVerdictsTableHtml(
  verdicts,
  { proposer = "?", proposerModelId = "" } = {},
) {
  if (!verdicts?.length) return "";

  const modelLabel = proposer || proposerModelId || "?";
  const modelTitle = proposerModelId && proposerModelId !== proposer ? proposerModelId : "";
  const modelCellHtml = `<td rowspan="${verdicts.length}" class="benchmark-model-cell"${
    modelTitle ? ` title="${escapeHtml(modelTitle)}"` : ""
  }>${escapeHtml(modelLabel)}</td>`;

  const hypothesisIds = collectBenchmarkHypothesisIds(verdicts);
  if (!hypothesisIds.length) {
    const rows = verdicts
      .map((verdict, index) => {
        const judgeModelId = verdict.judge_model_id || verdict.judge_slot || "judge";
        const judgeSlot = verdict.judge_slot || "judge";
        const legacyVerdict = String(verdict.verdict || "").toLowerCase();
        const matched = legacyVerdict === "match" || legacyVerdict === "hit";
        const verdictClass = matched ? "pass" : "fail";
        const label = matched
          ? `${verdict.matched_hypothesis_id || "match"}: match`
          : "no match";
        const modelCell = index === 0 ? modelCellHtml : "";
        const matchRateLabel = verdictMatchLabel(verdict);
        return `
          <tr>
            ${modelCell}
            <td class="benchmark-judge-model-cell muted" title="${escapeHtml(judgeSlot)}">${escapeHtml(judgeModelId)}</td>
            <td class="benchmark-hypothesis-verdict-cell"><span class="verdict-tag ${verdictClass}">${escapeHtml(label)}</span></td>
            <td class="benchmark-match-rate-cell"><strong>${escapeHtml(matchRateLabel)}</strong></td>
          </tr>
        `;
      })
      .join("");
    return `
      <table class="tournament-table reference-table benchmark-verdict-table">
        <thead>
          <tr>
            <th>Model</th>
            <th>Judge Model</th>
            <th>Verdict</th>
            <th>Match rate</th>
          </tr>
        </thead>
        <tbody>${rows}</tbody>
      </table>
    `;
  }

  const headerCells = hypothesisIds.map((id) => `<th>${escapeHtml(id)}</th>`).join("");
  const rows = verdicts
    .map((verdict, index) => {
      const judgeModelId = verdict.judge_model_id || verdict.judge_slot || "judge";
      const judgeSlot = verdict.judge_slot || "judge";
      const byId = Object.fromEntries(
        (verdict.hypothesis_verdicts || []).map((item) => [item.hypothesis_id, item]),
      );
      const cells = hypothesisIds
        .map((id) => renderBenchmarkHypothesisVerdictCell(byId[id]))
        .join("");
      const matchRateLabel = verdictMatchLabel(verdict, hypothesisIds);
      const modelCell = index === 0 ? modelCellHtml : "";
      return `
        <tr>
          ${modelCell}
          <td class="benchmark-judge-model-cell muted" title="${escapeHtml(judgeSlot)}">${escapeHtml(judgeModelId)}</td>
          ${cells}
          <td class="benchmark-match-rate-cell"><strong>${escapeHtml(matchRateLabel)}</strong></td>
        </tr>
      `;
    })
    .join("");

  return `
    <table class="tournament-table reference-table benchmark-verdict-table">
      <thead>
        <tr>
          <th>Model</th>
          <th>Judge Model</th>
          ${headerCells}
          <th>Match rate</th>
        </tr>
      </thead>
      <tbody>${rows}</tbody>
    </table>
  `;
}

function renderBenchmarkCaseHtml(
  benchmarkCase,
  { runId = selectedRunId, includeHypotheses = false, judgeModelIds = [], aggregateBenchmarkCase = null } = {},
) {
  if (!benchmarkCase) return "";
  const verdicts = eligibleVerdictsForCase(benchmarkCase, judgeModelIds);
  const summaryCase = aggregateBenchmarkCase || benchmarkCase;
  const verdictsHtml = renderBenchmarkVerdictsTableHtml(verdicts, {
    proposer: benchmarkCase.proposer,
    proposerModelId: benchmarkCase.proposer_model_id,
  });
  const detailsHtml = includeHypotheses
    ? renderBenchmarkCaseDetailsHtml(summaryCase, { runId, judgeModelIds })
    : "";
  return `
    <div class="benchmark-case-card">
      <div class="benchmark-case-header">
        ${renderBenchmarkMatchRateHeaderHtml(benchmarkCase, judgeModelIds)}
      </div>
      ${verdicts.length ? `<div class="benchmark-verdicts">${verdictsHtml}</div>` : ""}
      ${detailsHtml}
    </div>
  `;
}

function renderCollapsiblePaperResult(
  result,
  {
    paperIndex = 0,
    paperTotal = 1,
    events = [],
    runId = selectedRunId,
    open = false,
  } = {},
) {
  const title = result.seed_paper_title || result.seed_query || result.seed_paper_id || "Seed paper";
  const excluded = getExcludedBenchmarkModelIds(runId);
  const visibleCases = (result.benchmark_cases || []).filter(
    (item) => !excluded.has(normalizeModelId(item.proposer_model_id)),
  );
  const caseCount = visibleCases.length;
  const judgeModelIds = activeJudgeModelIdsForSummary(result.benchmark_summary, runId);
  const avgMatch = avgBenchmarkMatchRate(visibleCases, judgeModelIds);
  const inner = renderPaperResult(result, {
    showHeading: false,
    paperIndex,
    paperTotal,
    events,
    runId,
  });
  return `
    <details class="paper-result-group paper-result-collapsible step-details"${open ? " open" : ""}>
      <summary class="paper-result-summary step-details-summary">
        <span class="paper-result-index">Paper ${paperIndex + 1}/${paperTotal}</span>
        <span class="paper-result-title">${escapeHtml(title)}</span>
        <span class="paper-result-meta muted">${caseCount} eval · Match rate ${formatMatchRate(avgMatch)}</span>
      </summary>
      <div class="paper-result-body step-details-body">${inner}</div>
    </details>
  `;
}

function renderBenchmarkPaperResult(result, { runId = selectedRunId, events = [], wrapDetails = true } = {}) {
  if (!result?.benchmark_cases?.length && !result?.benchmark_ground_truth) return "";

  const groundTruth = result.benchmark_ground_truth;
  const excluded = getExcludedBenchmarkModelIds(runId);
  const judgeModelIds = activeJudgeModelIdsForSummary(result.benchmark_summary, runId);
  const visibleCases = (result.benchmark_cases || []).filter(
    (item) => !excluded.has(normalizeModelId(item.proposer_model_id)),
  );
  const sortedCases = sortBenchmarkCasesByMatchRate(visibleCases, judgeModelIds);
  const mergedTableHtml = renderBenchmarkMergedVerdictsTableHtml(sortedCases, {
    judgeModelIds,
  });
  const modelDetailsHtml = sortedCases
    .map((item) => renderBenchmarkCaseCollapsibleHtml(item, { runId, judgeModelIds }))
    .join("");
  const groundTruthHtml = groundTruth
    ? `
      <details class="step-details">
        <summary class="step-details-summary">Ground-truth research idea</summary>
        <div class="step-details-body">
          ${renderFinalIdeaHtml(groundTruth, "", { bare: true })}
        </div>
      </details>
    `
    : "";

  const body = `
    ${groundTruthHtml}
    ${mergedTableHtml ? `<div class="benchmark-verdicts">${mergedTableHtml}</div>` : ""}
    ${modelDetailsHtml ? `<div class="benchmark-model-details">${modelDetailsHtml}</div>` : ""}
  `;

  if (!wrapDetails) {
    return `<div class="step-a-result-panel">${body}</div>`;
  }

  return `
    <details class="step-details step-a-result-panel"${isBatchBenchmarkRun() ? "" : " open"}>
      <summary class="step-details-summary">Reconstruction benchmark · ${escapeHtml(result.seed_paper_title || result.seed_paper_id || "Seed paper")}</summary>
      <div class="step-details-body">${body}</div>
    </details>
  `;
}

function isReconstructionBenchmarkResult(result) {
  return (
    isReconstructionMode(result?.input_mode) &&
    ((result?.benchmark_cases?.length || 0) > 0 || result?.benchmark_summary != null)
  );
}

function renderStepAResultSummary(result, { runId = selectedRunId, events = [], wrapDetails = true } = {}) {
  if (!isReconstructionBenchmarkResult(result)) return "";
  return renderBenchmarkPaperResult(result, { runId, events, wrapDetails });
}

function getStreamStepDetailsElements() {
  return streamLogEl ? [...streamLogEl.querySelectorAll("details.step-details")] : [];
}

function areAllStreamDetailsExpanded() {
  const details = getStreamStepDetailsElements();
  if (!details.length) return false;
  return details.every((el) => el.open);
}

function updateStreamExpandAllButton() {
  if (!streamExpandAllBtn) return;
  const details = getStreamStepDetailsElements();
  const hasDetails = details.length > 0;
  streamExpandAllBtn.classList.toggle("hidden", !hasDetails);
  if (!hasDetails) {
    streamExpandAllBtn.setAttribute("aria-pressed", "false");
    return;
  }
  const expanded = areAllStreamDetailsExpanded();
  streamExpandAllBtn.textContent = expanded ? "Collapse all" : "Expand all";
  streamExpandAllBtn.setAttribute("aria-pressed", String(expanded));
}

async function setAllStreamDetailsExpanded(expanded, root = streamLogEl) {
  streamExpandAllPreference = expanded;
  const scope = root || streamLogEl;
  const details = scope
    ? [...scope.querySelectorAll("details.step-details")]
    : getStreamStepDetailsElements();
  for (const el of details) {
    el.open = expanded;
    if (expanded && el.classList.contains("lazy-rounds")) {
      await handleLazyRoundsToggle(el);
    }
  }
  updateStreamExpandAllButton();
}

async function toggleAllStreamDetails() {
  await setAllStreamDetailsExpanded(!areAllStreamDetailsExpanded());
}

function applyStreamExpandAllPreference(root) {
  if (!streamExpandAllPreference || !root) return;
  root.querySelectorAll("details.step-details").forEach((el) => {
    el.open = true;
    if (el.classList.contains("lazy-rounds")) {
      void handleLazyRoundsToggle(el);
    }
  });
  updateStreamExpandAllButton();
}

function updateStreamLiveIndicator(active, message = "Waiting for next step…") {
  if (streamStatusEl) {
    streamStatusEl.classList.toggle("hidden", !active);
  }
  const showPending = active && activeTokenStreamCount === 0;
  if (streamPendingEl) {
    streamPendingEl.classList.toggle("hidden", !showPending);
  }
  if (streamPendingTextEl && message && showPending) {
    streamPendingTextEl.textContent = message;
  }
  if (active) {
    updateStreamPanelMeta("Live");
  }
  syncStreamActivePlaceholder(active, message);
}

function syncStreamActivePlaceholder(active, message = "") {
  if (!streamLogEl) return;
  const placeholderId = "stream-active-placeholder";
  let placeholder = document.getElementById(placeholderId);
  const showPlaceholder = Boolean(
    active && streamLogEl.children.length === 0 && activeTokenStreamCount === 0,
  );
  if (!showPlaceholder) {
    placeholder?.remove();
    return;
  }
  const text = message || currentJob?.progress_message || "Run in progress…";
  if (!placeholder) {
    placeholder = document.createElement("div");
    placeholder.id = placeholderId;
    placeholder.className = "stream-active-placeholder";
    streamLogEl.appendChild(placeholder);
  }
  placeholder.innerHTML = `
    <span class="stream-pending-dot"></span>
    <div class="stream-active-placeholder-body">
      <div class="stream-active-placeholder-title">Working…</div>
      <div class="stream-active-placeholder-detail">${escapeHtml(text)}</div>
      <div class="stream-active-placeholder-hint muted">LLM streaming appears once idea generation starts. Literature search and model loading happen first.</div>
    </div>
  `;
}

function setStreamPanelDefaultState(job) {
  if (!streamPanelEl) return;
  streamPanelEl.open = isRunActive(job);
}

function updateStreamPanelMeta(text) {
  if (!streamPanelMetaEl) return;
  streamPanelMetaEl.textContent = text ? ` · ${text}` : "";
}

function updateStreamPanelHydrationProgress(rendered, total) {
  if (!total) {
    updateStreamPanelMeta("");
    return;
  }
  if (rendered < total) {
    updateStreamPanelMeta(`Loading ${rendered}/${total}…`);
    return;
  }
  updateStreamPanelMeta(`${total} steps`);
}

function getActiveStreamAppendTarget() {
  if (isBatchBenchmarkRun()) {
    if (activePaperBatchGroup?.body) return activePaperBatchGroup.body;
    if (activeSessionGroup?.body) return activeSessionGroup.body;
  } else if (activeSessionGroup?.body) {
    return activeSessionGroup.body;
  }
  return streamLogEl;
}

function wrapStreamStepBodyInCollapsedDetails(step, { open = false, title = "" } = {}) {
  if (!step || step.dataset.streamCollapsed === "true") return;
  const body = step.querySelector(":scope > .step-body");
  if (!body) return;
  const summaryTitle = title || step.querySelector(".step-title")?.textContent || "Details";
  const details = document.createElement("details");
  details.className = "step-details stream-step-nested";
  if (open) details.open = true;
  const summary = document.createElement("summary");
  summary.className = "step-details-summary stream-step-nested-summary";
  summary.textContent = summaryTitle;
  const inner = document.createElement("div");
  inner.className = "step-details-body";
  while (body.firstChild) {
    inner.appendChild(body.firstChild);
  }
  details.append(summary, inner);
  body.appendChild(details);
  step.dataset.streamCollapsed = "true";
}

function finalizeLiveStreamStep(step) {
  if (!step || step.dataset.streamCollapsed === "true") return;
  const body = step.querySelector(":scope > .step-body");
  if (!body) return;
  const title = body.querySelector(".step-title")?.textContent || "Generation output";
  const modelBadge = body.querySelector(".model-badge");
  const time = body.querySelector(".step-time");
  const summaryTitle = [title, modelBadge?.textContent].filter(Boolean).join(" · ");
  const details = document.createElement("details");
  details.className = "step-details stream-step-nested";
  const summary = document.createElement("summary");
  summary.className = "step-details-summary stream-step-nested-summary";
  summary.textContent = summaryTitle;
  const inner = document.createElement("div");
  inner.className = "step-details-body";
  if (time) {
    inner.appendChild(time);
  }
  body.querySelector(".step-header")?.remove();
  while (body.firstChild) {
    inner.appendChild(body.firstChild);
  }
  details.append(summary, inner);
  body.appendChild(details);
  step.dataset.streamCollapsed = "true";
}

function adoptOrphanedStreamStepsIntoGroup(group) {
  if (!group?.body || !streamLogEl) return;
  streamLogEl.querySelectorAll(
    ":scope > .stream-step:not([data-event-type]), :scope > .stream-step[data-event-type='pipeline_progress']",
  ).forEach((step) => {
    if (step.classList.contains("stream-step-live")) {
      finalizeLiveStreamStep(step);
    }
    group.body.appendChild(step);
  });
}

function collapseBatchRunMetaStreamSteps() {
  if (!isBatchBenchmarkRun() || !streamLogEl) return;
  streamLogEl
    .querySelectorAll(
      ':scope > .stream-step[data-event-type="run_started"], :scope > .stream-step[data-event-type="run_continued"], :scope > .stream-step[data-event-type="run_failed"], :scope > .stream-step[data-event-type="run_completed"], :scope > .stream-step[data-event-type="run_cancelled"]',
    )
    .forEach((step) => {
      wrapStreamStepBodyInCollapsedDetails(step, {
        title: step.querySelector(".step-title")?.textContent || "Run update",
      });
    });
}

function handleLlmStreamStart(payload, timestamp) {
  const streamId = payload.stream_id;
  if (!streamId || activeTokenStreams.has(streamId)) return;

  const step = document.createElement("div");
  step.className = "stream-step stream-step-live";
  step.dataset.streamId = streamId;
  const label = payload.label || payload.phase || "Generating";
  const modelBadgeHtml =
    payload.model || payload.model_id
      ? renderModelBadgeHtml({
          slot: payload.model || "",
          modelId: payload.model_id || "",
          extraClass: payload.phase === "reconstruction_judge" ? "judge-badge" : "",
        })
      : "";
  step.innerHTML = `
    <div class="step-icon review">⚡</div>
    <div class="step-body">
      <div class="step-header">
        <span class="step-title">${escapeHtml(label)}</span>
        ${modelBadgeHtml}
        <span class="step-time">${formatTime(timestamp)}</span>
      </div>
      <pre class="live-token-reasoning hidden"></pre>
      <pre class="live-token-output"></pre>
    </div>
  `;
  getActiveStreamAppendTarget().appendChild(step);
  activeTokenStreams.set(streamId, {
    reasoningEl: step.querySelector(".live-token-reasoning"),
    contentEl: step.querySelector(".live-token-output"),
    cursorEl: step.querySelector(".live-token-output"),
  });
  activeTokenStreamCount += 1;
  streamLogEl.scrollTop = streamLogEl.scrollHeight;
  updateStreamLiveIndicator(true, label);
}

function setStreamCursor(entry) {
  if (!entry) return;
  entry.reasoningEl?.classList.remove("stream-cursor-active");
  entry.contentEl?.classList.remove("stream-cursor-active");
  const target =
    entry.contentEl?.textContent?.length
      ? entry.contentEl
      : entry.reasoningEl?.textContent?.length
        ? entry.reasoningEl
        : entry.contentEl;
  target?.classList.add("stream-cursor-active");
}

function handleLlmToken(payload) {
  const entry = activeTokenStreams.get(payload.stream_id);
  if (!entry || !payload.token) return;
  const channel = payload.channel || "content";
  if (channel === "reasoning") {
    entry.reasoningEl.classList.remove("hidden");
    entry.reasoningEl.textContent += payload.token;
  } else {
    entry.contentEl.textContent += payload.token;
  }
  setStreamCursor(entry);
  streamLogEl.scrollTop = streamLogEl.scrollHeight;
}

function handleLlmStreamEnd(payload) {
  const streamId = payload.stream_id;
  const entry = activeTokenStreams.get(streamId);
  if (entry) {
    entry.reasoningEl?.classList.remove("stream-cursor-active");
    entry.contentEl?.classList.remove("stream-cursor-active");
    const step = entry.contentEl?.closest(".stream-step");
    step?.classList.remove("stream-step-live");
    if (isBatchBenchmarkRun()) {
      finalizeLiveStreamStep(step);
    }
    activeTokenStreams.delete(streamId);
    activeTokenStreamCount = Math.max(0, activeTokenStreamCount - 1);
    if (isRunActive(currentJob)) {
      updateStreamLiveIndicator(
        true,
        currentJob?.progress_message || "Waiting for next step…",
      );
    }
  }
}

function processStreamEvent(event) {
  const type = event.event_type;
  if (type === "llm_stream_start") {
    handleLlmStreamStart(event.payload || {}, event.timestamp);
    return true;
  }
  if (type === "llm_usage" || type === "budget_exceeded" || type === "budget_approved") {
    if (currentJob) {
      const spend = event.payload?.spend;
      if (spend) currentJob.model_spend = spend;
      if (type === "budget_exceeded") currentJob.status = "waiting_budget";
      if (type === "budget_approved") currentJob.status = "running";
      renderSpendPanel(currentJob);
      applyRunStatusBadge(currentJob);
    }
    return true;
  }
  if (type === "llm_token") {
    handleLlmToken(event.payload || {});
    return true;
  }
  if (type === "llm_stream_end") {
    handleLlmStreamEnd(event.payload || {});
    return true;
  }
  return false;
}

function formatTime(iso) {
  if (!iso) return "";
  return new Date(iso).toLocaleString();
}

function formatDuration(seconds) {
  if (seconds == null || Number.isNaN(seconds)) return "—";
  const total = Math.round(seconds);
  const hours = Math.floor(total / 3600);
  const mins = Math.floor((total % 3600) / 60);
  const secs = total % 60;
  if (hours > 0) return `${hours}h ${mins}m ${secs}s`;
  if (mins > 0) return `${mins}m ${secs}s`;
  return `${secs}s`;
}

function getJobDurationSeconds(job) {
  if (job?.duration_seconds != null) return job.duration_seconds;
  if (job?.result?.duration_seconds != null) return job.result.duration_seconds;
  const results = getJobResults(job);
  if (results.length) {
    const total = results.reduce((sum, result) => sum + (result.duration_seconds || 0), 0);
    if (total > 0) return total;
  }
  if (job?.completed_at && job?.created_at) {
    const seconds = (new Date(job.completed_at) - new Date(job.created_at)) / 1000;
    if (Number.isFinite(seconds) && seconds > 0) return seconds;
  }
  return null;
}

function formatRunHeaderTitle(runId) {
  return runId ? `Research Run：${runId}` : "Research Run";
}

function setRunHeader(jobOrRunId, { subtitle = "" } = {}) {
  const runId = typeof jobOrRunId === "string" ? jobOrRunId : jobOrRunId?.run_id;
  mainTitleEl.classList.remove("main-title-multi");
  mainTitleEl.textContent = formatRunHeaderTitle(runId);
  if (mainSubtitleEl) {
    mainSubtitleEl.textContent = subtitle;
    mainSubtitleEl.classList.toggle("hidden", !subtitle);
  }
}

function statusClass(status) {
  return `status-badge ${status || "idle"}`;
}

function streamEventsForResult(events) {
  return filterStreamEventsForDisplay(events);
}

function filterStreamEventsForDisplay(events) {
  const filtered = (events || []).filter((event) => !event.event_type?.startsWith("llm_"));
  return compactBenchmarkRetryStreamEvents(dedupeResumedStreamEvents(filtered));
}

function isMultiAgentReconstructionEventStream(events) {
  const started = (events || []).find((event) => event.event_type === "run_started");
  const mode = String(started?.payload?.reconstruction_mode || "").trim().toLowerCase();
  if (
    isReconstructionMode(started?.payload?.input_mode) &&
    (mode === "multi_agent" || mode === "multi-agent" || mode === "multiagent")
  ) {
    return true;
  }
  return (events || []).some((event) =>
    [
      "multi_agent_slot_started",
      "multi_agent_slot_completed",
      "multi_agent_hypotheses_assembled",
    ].includes(event.event_type),
  );
}

function isReconstructionBenchmarkEventStream(events) {
  const started = events.find((event) => event.event_type === "run_started");
  if (started && isReconstructionMode(started.payload?.input_mode)) {
    return true;
  }
  return events.some((event) => event.event_type === "benchmark_completed");
}

function compactBenchmarkRetryStreamEvents(events) {
  if (!events?.length || !isReconstructionBenchmarkEventStream(events)) {
    return events;
  }

  const benchmarkIndices = events
    .map((event, index) => (event.event_type === "benchmark_completed" ? index : -1))
    .filter((index) => index >= 0);
  if (!benchmarkIndices.length) {
    return events;
  }

  const lastBenchmarkIdx = benchmarkIndices[benchmarkIndices.length - 1];
  const hide = new Set();

  if (benchmarkIndices.length > 1) {
    for (let index = 0; index < benchmarkIndices.length - 1; index += 1) {
      hide.add(benchmarkIndices[index]);
    }
  }

  const hasRetryBeforeFinal = events
    .slice(0, lastBenchmarkIdx)
    .some((event) => isBenchmarkRetryContinuation(event.payload || {}));

  if (!hasRetryBeforeFinal && benchmarkIndices.length <= 1) {
    return events;
  }

  for (let index = 0; index < lastBenchmarkIdx; index += 1) {
    if (isBenchmarkRetryContinuation(events[index].payload || {})) {
      hide.add(index);
    }
    if (events[index].event_type === "run_completed") {
      hide.add(index);
    }
  }

  return events.filter((_, index) => !hide.has(index));
}

function pruneSupersededBenchmarkRetryStreamSteps() {
  if (!streamLogEl) return;
  streamLogEl
    .querySelectorAll('.stream-step[data-event-type="benchmark_completed"]')
    .forEach((element) => element.remove());
  streamLogEl
    .querySelectorAll('.stream-step[data-benchmark-retry-continuation="true"]')
    .forEach((element) => element.remove());
  streamLogEl
    .querySelectorAll('.stream-step[data-event-type="run_completed"]')
    .forEach((element) => element.remove());
}

function resolveJobJudgePositionBias(job) {
  if (job?.judge_position_bias === true || job?.judge_position_bias === false) {
    return job.judge_position_bias;
  }
  const results = getJobResults(job);
  if (!results.length) return null;
  const events = streamEventsForResult(job.events || jobCache.get(job.run_id)?.events || []);
  const summary = computeJudgePositionBiasSummary(results[0], events);
  if (!summary?.totalMatches) return null;
  return summary.biasedModels.length > 0;
}

function applyRunStatusBadge(job) {
  const bias = resolveJobJudgePositionBias(job);
  if (job?.status === "completed" && bias === true) {
    statusBadgeEl.className = "status-badge completed-bias-warning";
    statusBadgeEl.textContent = "completed";
    statusBadgeEl.title = "Judge position bias detected in Swiss tournament";
    return;
  }
  statusBadgeEl.title = "";
  statusBadgeEl.className = statusClass(job?.status);
  statusBadgeEl.textContent = job?.status || "idle";
}

function updateRunListBiasIndicator(runId, bias) {
  if (!runId || (bias !== true && bias !== false)) return;
  const item = runListEl.querySelector(`[data-run-id="${CSS.escape(runId)}"]`);
  if (!item) return;
  item.classList.remove("run-item--bias-warning", "run-item--bias-clean");
  if (bias === true) {
    item.classList.add("run-item--bias-warning");
  } else {
    item.classList.add("run-item--bias-clean");
  }
  item.title = runBiasStatusTitle({ judge_position_bias: bias });
}

function isLocalPaperRef(value) {
  return /^local:/i.test(String(value || "").trim());
}

function splitSeedPaperRef(value) {
  const text = String(value || "").trim();
  if (!text) return [];
  if (text.includes("\n")) {
    const lines = text.split(/\r?\n/).map((line) => line.trim()).filter(Boolean);
    if (lines.length > 1) return lines;
  }
  return [text];
}

function latestBenchmarkSeedPapersFromEvents(job) {
  const events = job?.events || [];
  for (let index = events.length - 1; index >= 0; index -= 1) {
    const event = events[index];
    if (event.event_type !== "run_started" && event.event_type !== "run_continued") {
      continue;
    }
    const papers = (event.payload?.seed_papers || []).map((item) => String(item || "").trim()).filter(Boolean);
    if (papers.length) return papers;
  }
  return [];
}

function getJobSeedPapers(job) {
  const raw = job?.seed_papers?.length ? job.seed_papers : job?.seed_paper ? [job.seed_paper] : [];
  const expanded = raw.flatMap(splitSeedPaperRef);
  const fromResults = (job?.results || [])
    .map((result) => String(result.seed_query || "").trim())
    .filter(Boolean);
  const fromEvents = latestBenchmarkSeedPapersFromEvents(job);
  const best = [expanded, fromResults, fromEvents].reduce(
    (longest, current) => (current.length > longest.length ? current : longest),
    [],
  );
  if (best.length) return best;

  const started = (job?.events || []).find((event) => event.event_type === "run_started");
  const fromEvent = started?.payload?.seed_queries;
  if (fromEvent?.length) return fromEvent.filter(Boolean);

  const fallback =
    job?.seed_paper_id ||
    job?.result?.seed_query ||
    job?.result?.seed_paper_id;
  return fallback ? splitSeedPaperRef(fallback) : [];
}

function getJobPaperTotal(job) {
  const results = getJobResults(job);
  const seeds = getJobSeedPapers(job);
  const events = job?.events || [];
  let fromEvent = 0;
  for (let index = events.length - 1; index >= 0; index -= 1) {
    const event = events[index];
    if (
      event.event_type === "benchmark_completed" ||
      event.event_type === "run_started" ||
      event.event_type === "run_continued"
    ) {
      fromEvent = Number(
        event.payload?.total_papers ||
          event.payload?.seed_paper_count ||
          event.payload?.seed_papers?.length ||
          0,
      );
      if (fromEvent > 0) break;
    }
  }
  return Math.max(seeds.length, results.length, fromEvent);
}

function isMultiPaperJob(job) {
  const papers = getJobSeedPapers(job);
  return papers.length > 1 || (job.paper_count || 0) > 1;
}

function isCombinedSeedTitle(title) {
  const text = String(title || "").trim();
  return /^\d+\s+seed\s+papers$/i.test(text);
}

function usableSeedTitleList(titles, paperCount) {
  const cleaned = (titles || []).map((title) => String(title || "").trim()).filter(Boolean);
  if (!cleaned.length) return [];
  if (paperCount > 1) {
    const usable = cleaned.filter((title) => !isCombinedSeedTitle(title) && !isLocalPaperRef(title));
    if (usable.length === paperCount) return usable;
    if (usable.length > 1) return usable;
    return [];
  }
  return cleaned.filter((title) => !isCombinedSeedTitle(title));
}

function resolvePaperDisplayTitle(query, titles, index) {
  const fromJob = titles[index];
  if (fromJob && !isLocalPaperRef(fromJob) && !isCombinedSeedTitle(fromJob)) return fromJob;
  const uploaded = getUploadedPaperRecords().find((paper) => paper.paper_ref === query);
  if (uploaded?.title && !isLocalPaperRef(uploaded.title)) return uploaded.title;
  return fromJob && !isCombinedSeedTitle(fromJob) ? fromJob : uploaded?.title || query;
}

function collectPaperTitles(job) {
  const papers = getJobSeedPapers(job);
  const paperTotal = getJobPaperTotal(job);
  const multi = paperTotal > 1 || isMultiPaperJob(job);

  const fromJobTitles = usableSeedTitleList(job.seed_paper_titles, paperTotal);
  if (fromJobTitles.length) {
    if (multi) {
      return papers.map((query, index) => resolvePaperDisplayTitle(query, fromJobTitles, index));
    }
    return fromJobTitles;
  }
  if (!multi && job.seed_paper_id && job.seed_paper_title && !isCombinedSeedTitle(job.seed_paper_title)) {
    return [job.seed_paper_title];
  }
  if (!multi && job.result?.seed_paper_id && job.result?.seed_paper_title && !isCombinedSeedTitle(job.result.seed_paper_title)) {
    return [job.result.seed_paper_title];
  }
  const fromResults = usableSeedTitleList(
    (job.results || []).map((result) => result.seed_paper_title).filter(Boolean),
    paperTotal,
  );
  if (fromResults.length) {
    if (multi && fromResults.length >= paperTotal) {
      return papers.map((query, index) => resolvePaperDisplayTitle(query, fromResults, index));
    }
    return fromResults;
  }
  const fromEvents = usableSeedTitleList(
    (job.events || [])
      .filter((event) => event.event_type === "run_started")
      .map((event) => event.payload?.seed_paper_title)
      .filter(Boolean),
    papers.length,
  );
  if (fromEvents.length) {
    if (multi && fromEvents.length === papers.length) {
      return papers.map((query, index) => resolvePaperDisplayTitle(query, fromEvents, index));
    }
    if (!multi) return fromEvents;
  }
  const single = job.seed_paper_title || job.result?.seed_paper_title;
  return single && !isCombinedSeedTitle(single) ? [single] : [];
}

function formatPaperTitles(titles, { numbered = false } = {}) {
  if (!titles.length) return "";
  if (titles.length === 1) return titles[0];
  return titles
    .map((title, index) => (numbered ? `${index + 1}. ${title}` : title))
    .join("\n");
}

function seedLabel(job) {
  const papers = getJobSeedPapers(job);
  const titles = collectPaperTitles(job);
  const paperCount = Math.max(job.paper_count || 0, papers.length, titles.length);

  if (paperCount > 1 || titles.length > 1) {
    if (titles.length) return formatPaperTitles(titles);
    return `${paperCount} papers`;
  }

  const title = titles[0] || job.seed_paper_title || job.result?.seed_paper_title;
  const id = job.seed_paper_id || job.result?.seed_paper_id || papers[0] || job.seed_paper;
  if (title && id) return `${title} (${id})`;
  return title || id || job.seed_paper || "Research Run";
}

function isJobTerminal(job) {
  return job && ["completed", "failed", "cancelled"].includes(job.status);
}

function cacheJob(job) {
  if (!job?.run_id) return;
  jobCache.set(job.run_id, job);
}

function updateRunListSelection(runId) {
  runListEl.querySelectorAll(".run-item").forEach((item) => {
    item.classList.toggle("active", item.dataset.runId === runId);
  });
}

function getJobResults(job) {
  if (job.results?.length) return job.results;
  if (job.result) return [job.result];
  return [];
}

function resolveBenchmarkSummary(job) {
  const results = getJobResults(job);
  const summaries = results.map((item) => item.benchmark_summary).filter(Boolean);
  if (summaries.length) {
    const best = summaries.reduce((left, right) => {
      if (!left) return right;
      if ((right.total_cases || 0) > (left.total_cases || 0)) return right;
      if ((right.total_papers || 0) > (left.total_papers || 0)) return right;
      return left;
    }, null);
    return normalizeBenchmarkSummary(best);
  }

  const eventSummary = [...(job?.events || [])]
    .reverse()
    .find((event) => event.event_type === "benchmark_completed")?.payload;
  return normalizeBenchmarkSummary(eventSummary?.per_model?.length ? eventSummary : null);
}

function benchmarkSummaryRowMatchRate(row) {
  if (!row) return 0;
  const candidates = [
    row.match_rate,
    row.success_at_k_rate,
    row.success_at_5_rate,
    row.success_at_3_rate,
    row.success_at_1_rate,
  ];
  for (const value of candidates) {
    const rate = Number(value);
    if (Number.isFinite(rate)) return rate;
  }
  return 0;
}

function normalizeBenchmarkSummary(summary) {
  if (!summary) return null;
  const normalizeRow = (row) => ({
    ...row,
    match_rate: benchmarkSummaryRowMatchRate(row),
  });
  return {
    ...summary,
    per_model: (summary.per_model || []).map(normalizeRow),
    per_judge: (summary.per_judge || []).map((block) => ({
      ...block,
      per_model: (block.per_model || []).map(normalizeRow),
    })),
  };
}

function parseSeedPapers(text) {
  return text
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean);
}

function looksLikePaperReference(text) {
  const value = String(text || "").trim();
  if (!value) return false;
  if (/^local:/i.test(value)) return true;
  if (/^https?:\/\//i.test(value)) return true;
  if (/^(arxiv:|doi:)/i.test(value)) return true;
  if (/arxiv\.org/i.test(value)) return true;
  if (/\b10\.\d{4,9}\/\S+/i.test(value)) return true;
  if (/^\d{4}\.\d{4,5}(?:v\d+)?$/i.test(value)) return true;
  if (looksLikeUserPrompt(value)) return false;
  if (!value.includes("\n") && value.length <= 180) return true;
  return false;
}

function looksLikeUserPrompt(text) {
  const value = String(text || "").trim();
  if (!value) return false;
  if (
    /[？?]$/.test(value) &&
    !value.includes("\n") &&
    value.length <= 160 &&
    !/^\s*(address|explore|investigate|develop|design|propose|study|analyze|analyse|improve|mitigate|reduce|optimize|optimise|extend|apply|leverage|bridge|tackle|focus on|examine|evaluate|compare|build|create|formulate|identify|characterize|characterise)\b/i.test(
      value,
    )
  ) {
    return false;
  }
  if (/[？?]/.test(value)) return true;
  if (/[，。；！]/.test(value)) return true;
  if (value.includes("\n")) return true;
  if (value.length > 180) return true;
  if (
    /^\s*(address|explore|investigate|develop|design|propose|study|analyze|analyse|improve|mitigate|reduce|optimize|optimise|extend|apply|leverage|bridge|tackle|focus on|examine|evaluate|compare|build|create|formulate|identify|characterize|characterise)\b/i.test(
      value
    )
  ) {
    return true;
  }
  if (/\b(problem|issue|challenge|gap|direction|research question|open question)\b/i.test(value)) {
    return true;
  }
  return /(?:使用|可以|哪些|如何|为什么|请|帮我|基于|这篇|论文里|提到|解决|引导|约束|势函数|有价值)/.test(
    value
  ) || /\b(using|what|how|which|why|please|help|based on|mentioned|solve|guide|focus|potential)\b/i.test(
    value
  );
}

function appendUserPrompt(existing, addition) {
  const extra = String(addition || "").trim();
  if (!extra) return existing || null;
  if (!existing) return extra;
  return `${existing}\n${extra}`;
}

function classifyComposerLines(lines) {
  const paperRefs = [];
  let userPrompt = null;
  for (const line of lines) {
    if (looksLikePaperReference(line)) {
      paperRefs.push(line);
    } else {
      userPrompt = appendUserPrompt(userPrompt, line);
    }
  }
  return { paperRefs, userPrompt };
}

function fileTypeLabel(filename = "") {
  const ext = filename.split(".").pop()?.toUpperCase() || "FILE";
  if (ext === "PDF") return "PDF";
  if (ext === "TXT") return "TXT";
  if (ext === "MD") return "MD";
  if (ext === "TEX") return "TEX";
  return ext.slice(0, 4);
}

function formatFileSize(bytes) {
  if (bytes == null || Number.isNaN(bytes)) return "";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(bytes < 10 * 1024 ? 1 : 0)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function localPaperViewUrl(paperRef) {
  const ref = String(paperRef || "");
  if (!ref.startsWith("local:")) return null;
  const uploadId = ref.slice("local:".length);
  if (!uploadId) return null;
  return `/api/papers/local/${encodeURIComponent(uploadId)}/file`;
}

function resolvePaperExternalLink(query) {
  const text = String(query || "").trim();
  if (!text) return null;
  if (/^https?:\/\//i.test(text)) return text;

  const arxivMatch =
    text.match(/(?:arxiv:)?(\d{4}\.\d{4,5}(?:v\d+)?)/i) ||
    text.match(/arxiv\.org\/(?:abs|pdf)\/(\d{4}\.\d{4,5}(?:v\d+)?)/i);
  if (arxivMatch) return `https://arxiv.org/abs/${arxivMatch[1]}`;

  const doiMatch = text.match(/(?:doi:)?\s*(10\.\d{4,9}\/[^\s]+)/i);
  if (doiMatch) return `https://doi.org/${doiMatch[1].replace(/[.,;]+$/, "")}`;

  const pubmedMatch = text.match(/(?:pubmed:)?(\d{7,8})\b/i);
  if (pubmedMatch) return `https://pubmed.ncbi.nlm.nih.gov/${pubmedMatch[1]}/`;

  if (text.length >= 8) {
    return `https://scholar.google.com/scholar?q=${encodeURIComponent(text)}`;
  }
  return null;
}

function dedupeEvidencePaperIds(paperIds) {
  const grouped = new Map();
  for (const raw of paperIds || []) {
    const paperId = String(raw || "").trim();
    if (!paperId) continue;
    const key = canonicalPaperKey(paperId);
    if (!key) continue;
    if (!grouped.has(key)) grouped.set(key, []);
    grouped.get(key).push(paperId);
  }
  return [...grouped.values()].map((aliases) => preferredPaperId(...aliases));
}

function canonicalPaperKey(paperId) {
  const text = String(paperId || "").trim();
  if (!text) return "";
  const lowered = text.toLowerCase();
  if (lowered.startsWith("local:")) return lowered;

  let match = lowered.match(/^arxiv:(\d{4}\.\d{4,5})(?:v\d+)?$/i);
  if (match) return `arxiv:${match[1]}`;

  match = lowered.match(/^(\d{4}\.\d{4,5})(?:v\d+)?$/);
  if (match) return `arxiv:${match[1]}`;

  if (lowered.startsWith("doi:")) {
    const doi = text.slice(4);
    const arxivInDoi = doi.match(/10\.48550\/arxiv\.(\d{4}\.\d{4,5})/i);
    if (arxivInDoi) return `arxiv:${arxivInDoi[1]}`;
    return `doi:${doi.toLowerCase()}`;
  }

  match = text.match(/arxiv[:\s/]+(\d{4}\.\d{4,5})(?:v\d+)?/i);
  if (match) return `arxiv:${match[1]}`;
  return lowered;
}

function preferredPaperId(...paperIds) {
  const candidates = paperIds.filter(Boolean);
  if (!candidates.length) return "";
  const baseArxiv = candidates.find((id) => /^arxiv:\d{4}\.\d{4,5}$/i.test(id));
  if (baseArxiv) return baseArxiv.toLowerCase().replace(/^arxiv:/i, "arxiv:");
  const anyArxiv = candidates.find((id) => /^arxiv:/i.test(id));
  if (anyArxiv) {
    const match = anyArxiv.match(/^arxiv:(\d{4}\.\d{4,5})/i);
    if (match) return `arxiv:${match[1]}`;
    return anyArxiv;
  }
  const doi = candidates.find((id) => /^doi:/i.test(id));
  if (doi) return doi;
  return candidates[0];
}

function renderEvidencePaperLinks(paperIds) {
  return dedupeEvidencePaperIds(paperIds)
    .map((paperId) => {
      const label = escapeHtml(paperId);
      const href = localPaperViewUrl(paperId) || resolvePaperExternalLink(paperId);
      if (href) {
        return `<a class="report-evidence-link" href="${escapeHtml(href)}" target="_blank" rel="noopener noreferrer">${label}</a>`;
      }
      return label;
    })
    .join(", ");
}

function setPaperViewerLoading(loading) {
  if (!paperViewerEl) return;
  paperViewerEl.classList.toggle("is-loading", Boolean(loading));
}

function setPaperViewerOpen(open) {
  appShellEl?.classList.toggle("paper-viewer-open", Boolean(open));
}

function setSidebarCollapsed(collapsed, { persist = true } = {}) {
  const isCollapsed = Boolean(collapsed);
  appShellEl?.classList.toggle("sidebar-collapsed", isCollapsed);
  sidebarToggleBtn?.setAttribute("aria-expanded", String(!isCollapsed));
  sidebarRailToggleBtn?.setAttribute("aria-expanded", String(!isCollapsed));

  if (sidebarToggleBtn) {
    const label = isCollapsed ? "Expand sidebar" : "Collapse sidebar";
    sidebarToggleBtn.dataset.tooltip = label;
    sidebarToggleBtn.setAttribute("aria-label", label);
  }
  if (sidebarRailToggleBtn) {
    const label = isCollapsed ? "Expand sidebar" : "Collapse sidebar";
    sidebarRailToggleBtn.dataset.tooltip = label;
    sidebarRailToggleBtn.setAttribute("aria-label", label);
  }

  if (sidebarRailEl) {
    sidebarRailEl.classList.toggle("hidden", !isCollapsed);
    sidebarRailEl.setAttribute("aria-hidden", String(!isCollapsed));
  }

  if (persist) {
    try {
      localStorage.setItem(SIDEBAR_COLLAPSED_STORAGE_KEY, isCollapsed ? "1" : "0");
    } catch {
      // Ignore storage failures.
    }
  }
}

function toggleSidebarCollapsed() {
  setSidebarCollapsed(appShellEl?.classList.contains("sidebar-collapsed") === false);
}

function restoreSidebarState() {
  let collapsed = false;
  try {
    collapsed = localStorage.getItem(SIDEBAR_COLLAPSED_STORAGE_KEY) === "1";
  } catch {
    collapsed = false;
  }
  setSidebarCollapsed(collapsed, { persist: false });
}

async function ensurePaperBlobUrl(viewUrl) {
  if (!viewUrl) return null;
  if (paperBlobCache.has(viewUrl)) {
    return paperBlobCache.get(viewUrl);
  }
  if (paperPrefetchInFlight.has(viewUrl)) {
    return paperPrefetchInFlight.get(viewUrl);
  }

  const task = fetch(viewUrl)
    .then((response) => {
      if (!response.ok) {
        throw new Error(`Failed to load paper preview (${response.status})`);
      }
      return response.blob().then((blob) => ({ blob, contentType: response.headers.get("content-type") || blob.type || "" }));
    })
    .then(({ blob, contentType }) => {
      const isCsv =
        /csv/i.test(contentType) ||
        /\.csv(?:$|[?#])/i.test(viewUrl) ||
        /\/seed-csv(?:$|[?#])/i.test(viewUrl);
      const previewBlob = isCsv
        ? new Blob([blob], { type: "text/plain;charset=utf-8" })
        : blob;
      const blobUrl = URL.createObjectURL(previewBlob);
      paperBlobCache.set(viewUrl, blobUrl);
      return blobUrl;
    })
    .finally(() => {
      paperPrefetchInFlight.delete(viewUrl);
    });

  paperPrefetchInFlight.set(viewUrl, task);
  return task;
}

function prefetchPaperView(viewUrl) {
  if (!viewUrl || paperBlobCache.has(viewUrl) || paperPrefetchInFlight.has(viewUrl)) return;
  ensurePaperBlobUrl(viewUrl).catch(() => {});
}

async function openPaperViewer(viewUrl, title = "Paper") {
  if (!paperViewerEl || !paperViewerFrameEl) {
    window.open(viewUrl, "_blank", "noopener,noreferrer");
    return;
  }
  paperViewerEl.classList.remove("hidden");
  paperViewerEl.setAttribute("aria-hidden", "false");
  setPaperViewerOpen(true);
  if (paperViewerTitleEl) paperViewerTitleEl.textContent = title;
  setPaperViewerLoading(true);
  paperViewerFrameEl.removeAttribute("src");

  let openUrl = viewUrl;
  try {
    openUrl = (await ensurePaperBlobUrl(viewUrl)) || viewUrl;
  } catch {
    openUrl = viewUrl;
  }

  if (paperViewerOpenTabEl) {
    paperViewerOpenTabEl.href = openUrl;
  }
  paperViewerFrameEl.onload = () => setPaperViewerLoading(false);
  paperViewerFrameEl.onerror = () => setPaperViewerLoading(false);
  paperViewerFrameEl.src = openUrl;
}

function closePaperViewer() {
  if (!paperViewerEl || !paperViewerFrameEl) return;
  paperViewerEl.classList.add("hidden");
  paperViewerEl.setAttribute("aria-hidden", "true");
  setPaperViewerOpen(false);
  setPaperViewerLoading(false);
  paperViewerFrameEl.onload = null;
  paperViewerFrameEl.onerror = null;
  paperViewerFrameEl.removeAttribute("src");
  if (paperViewerOpenTabEl) {
    paperViewerOpenTabEl.href = "#";
  }
}

function openExternalPaperLink(href, title = "") {
  if (!href) return;
  window.open(href, "_blank", "noopener,noreferrer");
}

function handlePaperCardClick(card) {
  if (!card) return;
  const viewUrl = card.dataset.viewUrl;
  const href = card.dataset.href;
  const title = card.dataset.title || card.querySelector(".composer-attachment-name")?.textContent || "Paper";
  if (viewUrl) {
    openPaperViewer(viewUrl, title);
    return;
  }
  if (href) {
    openExternalPaperLink(href, title);
  }
}

function resizeComposerInput() {
  if (!seedPapersInputEl) return;
  seedPapersInputEl.style.height = "auto";
  seedPapersInputEl.style.height = `${Math.min(seedPapersInputEl.scrollHeight, 160)}px`;
}

function normalizeUploadedPaperRecord(paper) {
  if (typeof paper === "string") {
    const paperRef = paper.trim();
    return paperRef
      ? { paper_ref: paperRef, filename: "Uploaded paper", title: "Uploaded paper" }
      : null;
  }
  if (!paper || typeof paper !== "object") return null;
  const paperRef = String(paper.paper_ref || paper.paper_id || "").trim();
  if (!paperRef) return null;
  return {
    ...paper,
    paper_ref: paperRef,
    filename: paper.filename || paper.title || "Uploaded paper",
    title: paper.title || paper.filename || "Uploaded paper",
  };
}

function getUploadedPaperRecords() {
  const normalized = uploadedPapers
    .map((paper) => normalizeUploadedPaperRecord(paper))
    .filter(Boolean);
  if (normalized.length) return normalized;

  try {
    const raw = sessionStorage.getItem(UPLOADED_PAPERS_STORAGE_KEY);
    if (!raw) return [];
    return normalizeUploadedPapers(JSON.parse(raw))
      .map((paper) => normalizeUploadedPaperRecord(paper))
      .filter(Boolean);
  } catch {
    return [];
  }
}

function getUploadedPaperRefs() {
  const refs = getUploadedPaperRecords().map((paper) => paper.paper_ref);
  if (refs.length || !composerAttachmentsEl) return refs;

  return [...composerAttachmentsEl.querySelectorAll('.composer-attachment[data-type="file"][data-paper-ref]')]
    .map((element) => element.dataset.paperRef)
    .filter(Boolean);
}

function todayIsoDate() {
  const now = new Date();
  return `${now.getFullYear()}-${String(now.getMonth() + 1).padStart(2, "0")}-${String(now.getDate()).padStart(2, "0")}`;
}

function addDaysToIsoDate(isoDate, days) {
  const base = new Date(`${isoDate}T00:00:00`);
  base.setDate(base.getDate() + days);
  return `${base.getFullYear()}-${String(base.getMonth() + 1).padStart(2, "0")}-${String(base.getDate()).padStart(2, "0")}`;
}

function daysBetweenIsoDates(startIso, endIso) {
  if (!startIso || !endIso) return null;
  const start = new Date(`${startIso}T00:00:00`);
  const end = new Date(`${endIso}T00:00:00`);
  const days = Math.round((end - start) / (24 * 60 * 60 * 1000));
  return Number.isFinite(days) ? days : null;
}

function defaultEvaluationWindowEnd(cutoffIso) {
  if (!cutoffIso) return "";
  return addDaysToIsoDate(cutoffIso, hindsightGroundTruthDays);
}

function getEvaluationWindowEnd() {
  return evaluationWindowEndInputEl?.value?.trim() || "";
}

function getEvaluationWindowDays() {
  const cutoff = getCutoffDate();
  const end = getEvaluationWindowEnd();
  const days = daysBetweenIsoDates(cutoff, end);
  return days !== null && days >= 1 ? days : null;
}

function renderEvaluationWindowDaysDisplay() {
  if (!evaluationWindowDaysDisplayEl) return;
  const days = getEvaluationWindowDays();
  evaluationWindowDaysDisplayEl.innerHTML =
    days === null
      ? "Evaluation window: — days"
      : `Evaluation window: <strong>${days}</strong> day${days === 1 ? "" : "s"}`;
}

function updateEvaluationWindowUi() {
  const isHindsight = getSelectedEvaluationMode() === "hindsight";
  if (!isHindsight) {
    if (evaluationWindowEndInputEl) evaluationWindowEndInputEl.required = false;
    renderEvaluationWindowDaysDisplay();
    return;
  }
  const cutoff = getCutoffDate();
  if (!cutoff || !evaluationWindowEndInputEl) {
    renderEvaluationWindowDaysDisplay();
    return;
  }
  const minEnd = addDaysToIsoDate(cutoff, 1);
  evaluationWindowEndInputEl.min = minEnd;
  evaluationWindowEndInputEl.required = true;
  if (!evaluationWindowEndInputEl.value || evaluationWindowEndInputEl.value <= cutoff) {
    evaluationWindowEndInputEl.value = defaultEvaluationWindowEnd(cutoff);
  } else if (evaluationWindowEndInputEl.value < minEnd) {
    evaluationWindowEndInputEl.value = minEnd;
  }
  renderEvaluationWindowDaysDisplay();
}

function modelReleaseDateForId(modelId) {
  const model = allModels.find((item) => item.id === modelId);
  if (model?.release_date) return model.release_date;
  if (model?.created) {
    const date = new Date(Number(model.created) * 1000);
    if (!Number.isNaN(date.getTime())) {
      return `${date.getUTCFullYear()}-${String(date.getUTCMonth() + 1).padStart(2, "0")}-${String(date.getUTCDate()).padStart(2, "0")}`;
    }
  }
  return null;
}

function getEarliestAllowedHindsightCutoff() {
  const releaseDates = getSelectedModels().map((modelId) => modelReleaseDateForId(modelId)).filter(Boolean);
  if (!releaseDates.length) return null;
  return addDaysToIsoDate(releaseDates.sort().at(-1), 1);
}

function isHindsightCutoffAllowed(cutoffDate) {
  const earliest = getEarliestAllowedHindsightCutoff();
  if (!earliest || !cutoffDate) return true;
  return cutoffDate >= earliest;
}

function resolveRunEvaluationContext(job) {
  const result = job?.result || job?.results?.[0];
  const started = (job?.events || []).find((event) => event.event_type === "run_started");
  const hasHindsightSessions = (result?.sessions || []).some((session) => session.hindsight);
  const evaluationMode =
    result?.evaluation_mode ||
    job?.evaluation_mode ||
    started?.payload?.evaluation_mode ||
    (hasHindsightSessions || result?.cutoff_date ? "hindsight" : "default");
  const cutoffDate =
    result?.cutoff_date || job?.cutoff_date || started?.payload?.cutoff_date || null;
  const windowDays =
    result?.hindsight_ground_truth_days ??
    job?.hindsight_ground_truth_days ??
    started?.payload?.hindsight_ground_truth_days ??
    hindsightGroundTruthDays;
  return { evaluationMode, cutoffDate, windowDays, result };
}

function updateCutoffDateConstraints() {
  const isHindsight = getSelectedEvaluationMode() === "hindsight";
  cutoffDateWarningEl?.classList.toggle("hidden", !isHindsight);
  if (!isHindsight) {
    cutoffDateConstraintEl?.classList.add("hidden");
    cutoffDateInputEl?.removeAttribute("min");
    return;
  }
  const earliest = getEarliestAllowedHindsightCutoff();
  if (earliest && cutoffDateInputEl) {
    cutoffDateInputEl.min = earliest;
    cutoffDateConstraintEl?.classList.remove("hidden");
    if (cutoffDateConstraintEl) {
      cutoffDateConstraintEl.textContent = `Earliest selectable T: ${earliest} (day after the latest selected model release).`;
    }
    if (cutoffDateInputEl.value && cutoffDateInputEl.value < earliest) {
      cutoffDateInputEl.value = earliest;
    }
  } else {
    cutoffDateConstraintEl?.classList.add("hidden");
    cutoffDateInputEl?.removeAttribute("min");
  }
  if (cutoffDateInputEl && !cutoffDateInputEl.value) {
    cutoffDateInputEl.value = todayIsoDate();
  }
  cutoffDateInputEl.max = todayIsoDate();
  updateEvaluationWindowUi();
}

function getSelectedEvaluationMode() {
  const selected = startForm?.querySelector('input[name="evaluation_mode"]:checked');
  const value = String(selected?.value || "default").trim().toLowerCase();
  if (value === "hindsight") return "hindsight";
  if (value === "x") return "x";
  return "default";
}

function getCutoffDate() {
  return cutoffDateInputEl?.value?.trim() || "";
}

function updateEvaluationModeUi() {
  const isHindsight = getSelectedEvaluationMode() === "hindsight";
  cutoffDateRowEl?.classList.toggle("hidden", !isHindsight);
  if (cutoffDateInputEl) cutoffDateInputEl.required = isHindsight;
  if (isHindsight) {
    if (cutoffDateInputEl && !cutoffDateInputEl.value) cutoffDateInputEl.value = todayIsoDate();
    updateCutoffDateConstraints();
    updateEvaluationWindowUi();
  } else {
    cutoffDateConstraintEl?.classList.add("hidden");
    updateEvaluationWindowUi();
  }
}

function setEvaluationMode(mode, cutoffDate = "", windowDays = null) {
  const text = String(mode || "default").trim().toLowerCase();
  const normalized = text === "hindsight" ? "hindsight" : text === "x" ? "x" : "default";
  const input = startForm?.querySelector(`input[name="evaluation_mode"][value="${normalized}"]`);
  if (input) input.checked = true;
  if (cutoffDateInputEl) cutoffDateInputEl.value = cutoffDate || todayIsoDate();
  if (evaluationWindowEndInputEl) {
    const cutoff = cutoffDateInputEl?.value || todayIsoDate();
    const days = windowDays || hindsightGroundTruthDays;
    evaluationWindowEndInputEl.value = addDaysToIsoDate(cutoff, days);
  }
  updateEvaluationModeUi();
}

function collectHindsightRowsFromSessions(sessions) {
  return (sessions || [])
    .filter((session) => session.hindsight)
    .map((session) => ({
      model: session.proposer,
      score: Number(session.hindsight.score ?? 0),
      matchCount: Number(session.hindsight.match_count ?? 0),
      topMatches: session.hindsight.top_matches || [],
    }));
}

function resolveHindsightPaperLink(match) {
  if (!match) return null;
  if (match.url) return match.url;
  const paperId = match.paper_id || "";
  return localPaperViewUrl(paperId) || resolvePaperExternalLink(paperId);
}

function renderHindsightMatchHtml(match) {
  if (!match) return "";
  const title = escapeHtml(match.title || match.paper_id || "Untitled paper");
  const href = resolveHindsightPaperLink(match);
  const titleHtml = href
    ? `<a class="hindsight-match-link" href="${escapeHtml(href)}" target="_blank" rel="noopener noreferrer">${title}</a>`
    : `<span class="hindsight-match-title">${title}</span>`;
  const metaParts = [
    `Similarity ${Number(match.similarity ?? 0).toFixed(3)}`,
    match.impact_score != null ? `Impact ${Number(match.impact_score).toFixed(3)}` : null,
    match.venue ? escapeHtml(match.venue) : null,
    match.published ? escapeHtml(match.published) : null,
  ].filter(Boolean);
  const abstract = String(match.abstract || "").trim();
  return `
    <div class="hindsight-match">
      <div class="hindsight-match-header">
        ${titleHtml}
        <span class="hindsight-match-meta muted">${metaParts.join(" · ")}</span>
      </div>
      ${abstract ? `<p class="hindsight-match-abstract muted">${escapeHtml(abstract)}</p>` : ""}
    </div>`;
}

function renderHindsightMatchesHtml(matches) {
  const list = matches || [];
  if (!list.length) {
    return `<div class="hindsight-matches-empty muted">No papers above the similarity threshold.</div>`;
  }
  return `<div class="hindsight-matches">${list.map((match) => renderHindsightMatchHtml(match)).join("")}</div>`;
}

function collectTournamentMatches(result, events = []) {
  if (result?.tournament_matches?.length) {
    return result.tournament_matches;
  }
  return (events || [])
    .filter((event) => event.event_type === "tournament_match")
    .map((event) => event.payload?.match)
    .filter(Boolean);
}

function computeJudgePositionBiasSummary(result, events = []) {
  const matches = collectTournamentMatches(result, events);
  const biasCounts = {};
  const judgeMatchCounts = {};
  for (const match of matches) {
    const positionBiasByJudge = judgePositionBiasByJudge(match);
    for (const [judge, hasBias] of Object.entries(positionBiasByJudge)) {
      judgeMatchCounts[judge] = (judgeMatchCounts[judge] || 0) + 1;
      if (hasBias) {
        biasCounts[judge] = (biasCounts[judge] || 0) + 1;
      }
    }
  }
  const biasedModels = Object.entries(biasCounts)
    .filter(([, count]) => count > 0)
    .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]));
  return { biasCounts, judgeMatchCounts, totalMatches: matches.length, biasedModels };
}

function formatJudgeBiasCell(model, summary, { cellClass = "leaderboard-metric leaderboard-bias-metric" } = {}) {
  if (!summary) {
    return `<td class="${cellClass}">—</td>`;
  }
  const count = summary.biasCounts[model] || 0;
  if (!count) {
    return `<td class="${cellClass} leaderboard-bias-clean" title="No position bias detected when judging">—</td>`;
  }
  const judged = summary.judgeMatchCounts[model] || count;
  return `<td class="${cellClass} leaderboard-bias-flagged" title="Verdict flipped between A/B and B/A order in ${count} of ${judged} judged match(es)"><span class="position-bias-count-badge">${count}×</span></td>`;
}

function renderPositionBiasSummaryHtml(summary) {
  if (!summary?.totalMatches) return "";
  const matchLabel = summary.totalMatches === 1 ? "match" : "matches";
  if (!summary.biasedModels.length) {
    return `
      <div class="summary-card position-bias-summary position-bias-summary--clean">
        <p><strong>Judge position bias</strong> · No models showed position bias across ${summary.totalMatches} tournament ${matchLabel}. Raw and debiased Swiss scores should be equally trustworthy.</p>
      </div>`;
  }
  const items = summary.biasedModels
    .map(([model, count]) => {
      const judged = summary.judgeMatchCounts[model] || count;
      const judgedLabel = judged === 1 ? "match" : "matches";
      return `<li><strong>${escapeHtml(model)}</strong> — ${count} of ${judged} judged ${judgedLabel}</li>`;
    })
    .join("");
  return `
    <div class="summary-card position-bias-summary position-bias-summary--warning" role="alert">
      <p><strong>Judge position bias detected</strong> · These models picked different winners when candidate order was swapped (A/B vs B/A). Their ballots are excluded from the Position debias score.</p>
      <ul class="position-bias-summary-list">${items}</ul>
    </div>`;
}

function buildCombinedLeaderboardRows(swissStandings, hindsightRows) {
  const swissSorted = [...(swissStandings || [])].sort(
    (a, b) => (b.debias_score ?? 0) - (a.debias_score ?? 0) || (b.score ?? 0) - (a.score ?? 0),
  );
  const hindsightSorted = [...(hindsightRows || [])].sort(
    (a, b) => b.score - a.score || b.matchCount - a.matchCount,
  );
  const swissByModel = new Map(
    swissSorted.map((item, index) => [
      item.proposer,
      {
        rank: index + 1,
        score: Number(item.score ?? 0),
        debiasScore: Number(item.debias_score ?? 0),
      },
    ]),
  );
  const hindsightByModel = new Map(
    hindsightSorted.map((row, index) => [
      row.model,
      {
        rank: index + 1,
        score: Number(row.score ?? 0),
        matchCount: Number(row.matchCount ?? 0),
      },
    ]),
  );
  const models = [
    ...new Set([
      ...swissSorted.map((item) => item.proposer),
      ...hindsightSorted.map((row) => row.model),
    ]),
  ];
  return models
    .map((model) => ({
      model,
      swiss: swissByModel.get(model) || null,
      hindsight: hindsightByModel.get(model) || null,
    }))
    .sort((a, b) => {
      const aRank = a.swiss?.rank ?? a.hindsight?.rank ?? 999;
      const bRank = b.swiss?.rank ?? b.hindsight?.rank ?? 999;
      return aRank - bRank || a.model.localeCompare(b.model);
    });
}

function renderCombinedLeaderboardTable(swissStandings, hindsightRows, biasSummary = null) {
  const rows = buildCombinedLeaderboardRows(swissStandings, hindsightRows);
  if (!rows.length) {
    return `<div class="step-detail muted">No leaderboard data yet.</div>`;
  }
  const body = rows
    .map((row) => {
      const swissRank = row.swiss ? row.swiss.rank : "—";
      const swissScore = row.swiss ? row.swiss.score : "—";
      const swissDebiasScore = row.swiss ? row.swiss.debiasScore : "—";
      const biasCell = formatJudgeBiasCell(row.model, biasSummary);
      const hindsightRank = row.hindsight ? row.hindsight.rank : "—";
      const impactScore = row.hindsight ? row.hindsight.score.toFixed(3) : "—";
      const matchCount = row.hindsight ? row.hindsight.matchCount : "—";
      const costCell = formatLeaderboardCostCell(row.model);
      return `
      <tr${summaryRowHasBias(row.model, biasSummary) ? ' class="leaderboard-row-bias"' : ""}>
        <td class="leaderboard-rank">${escapeHtml(String(swissRank))}</td>
        <td class="leaderboard-metric">${escapeHtml(String(swissScore))}</td>
        <td class="leaderboard-metric leaderboard-debias-metric" title="Score minus ballots from judges with position bias">${escapeHtml(String(swissDebiasScore))}</td>
        ${biasCell}
        ${costCell}
        <td class="leaderboard-model" title="${escapeHtml(row.model)}">${escapeHtml(row.model)}</td>
        <td class="leaderboard-rank">${escapeHtml(String(hindsightRank))}</td>
        <td class="leaderboard-metric">${escapeHtml(String(impactScore))}</td>
        <td class="leaderboard-metric">${escapeHtml(String(matchCount))}</td>
      </tr>`;
    })
    .join("");
  return `
    <table class="leaderboard-combined-table tournament-table">
      <colgroup>
        <col class="leaderboard-col-rank" />
        <col class="leaderboard-col-metric" />
        <col class="leaderboard-col-debias" />
        <col class="leaderboard-col-bias" />
        <col class="leaderboard-col-cost" />
        <col class="leaderboard-col-model" />
        <col class="leaderboard-col-rank" />
        <col class="leaderboard-col-metric" />
        <col class="leaderboard-col-metric" />
      </colgroup>
      <thead>
        <tr class="leaderboard-section-head">
          <th colspan="5">Swiss Tournament</th>
          <th rowspan="2">Model</th>
          <th colspan="3">HindSight</th>
        </tr>
        <tr class="leaderboard-metric-head">
          <th>Rank</th>
          <th>Score</th>
          <th class="leaderboard-debias-head" title="Score minus ballots from judges with position bias">Position debias score</th>
          <th class="leaderboard-bias-head" title="Times this model's verdict flipped between A/B and B/A presentation order">Position bias</th>
          <th class="leaderboard-cost-head" title="Total model spend for this run">Cost</th>
          <th>Rank</th>
          <th title="Impact score">Impact</th>
          <th title="Future match(es)">Matches</th>
        </tr>
      </thead>
      <tbody>${body}</tbody>
    </table>`;
}

function summaryRowHasBias(model, summary) {
  return Boolean(summary?.biasCounts?.[model]);
}

function renderHindsightSummaryTable(rows) {
  const sorted = [...rows].sort((a, b) => b.score - a.score || b.matchCount - a.matchCount);
  if (!sorted.length) return `<div class="step-detail muted">No HindSight scores yet.</div>`;
  const body = sorted
    .map(
      (row, index) => `
      <tr>
        <td>${index + 1}</td>
        <td>${escapeHtml(row.model)}</td>
        <td>${escapeHtml(row.score.toFixed(3))}</td>
        <td>${escapeHtml(String(row.matchCount))}</td>
      </tr>`,
    )
    .join("");
  return `
    <table class="hindsight-results-table tournament-table">
      <thead><tr><th>Rank</th><th>Model</th><th>Impact score</th><th>Future match(es)</th></tr></thead>
      <tbody>${body}</tbody>
    </table>`;
}

function renderHindsightResultsTable(rows) {
  const sorted = [...rows].sort((a, b) => b.score - a.score || b.matchCount - a.matchCount);
  if (!sorted.length) return `<div class="step-detail muted">No HindSight scores yet.</div>`;
  const body = sorted
    .map((row, index) => {
      const matches = row.topMatches || [];
      const summaryRow = `
      <tr class="hindsight-model-row">
        <td>${index + 1}</td>
        <td>${escapeHtml(row.model)}</td>
        <td>${escapeHtml(row.score.toFixed(3))}</td>
        <td>${escapeHtml(String(row.matchCount))}</td>
      </tr>`;
      if (!matches.length) return summaryRow;
      const matchesRow = `
      <tr class="hindsight-matches-row">
        <td colspan="4">${renderHindsightMatchesHtml(matches)}</td>
      </tr>`;
      return summaryRow + matchesRow;
    })
    .join("");
  return `
    <table class="hindsight-results-table tournament-table">
      <thead><tr><th>Rank</th><th>Model</th><th>Impact score</th><th>Future match(es)</th></tr></thead>
      <tbody>${body}</tbody>
    </table>`;
}

function biasedJudgePointsForMatch(match) {
  const sidA = match.candidate_a_session_id;
  const sidB = match.candidate_b_session_id;
  const positionBiasByJudge = judgePositionBiasByJudge(match);
  const votes = { [sidA]: 0, [sidB]: 0 };
  for (const ballot of match.ballots || []) {
    const judge = ballot.judge || "?";
    if (!positionBiasByJudge[judge]) continue;
    const winnerId = ballot.winner_session_id;
    if (winnerId in votes) votes[winnerId] += 1;
  }
  return {
    [sidA]: votes[sidA] / 2,
    [sidB]: votes[sidB] / 2,
  };
}

function debiasPointsForMatch(match) {
  const sidA = match.candidate_a_session_id;
  const sidB = match.candidate_b_session_id;
  const matchPoints = match.match_points || {};
  const biasedPoints = biasedJudgePointsForMatch(match);
  return {
    [sidA]: Math.max(0, (Number(matchPoints[sidA]) || 0) - (Number(biasedPoints[sidA]) || 0)),
    [sidB]: Math.max(0, (Number(matchPoints[sidB]) || 0) - (Number(biasedPoints[sidB]) || 0)),
  };
}

function filterTournamentEventsThroughRound(events, roundNumber) {
  const roundLimit = Number(roundNumber);
  if (!Number.isFinite(roundLimit)) return events || [];
  return (events || []).filter((event) => {
    if (event.event_type === "tournament_bye") {
      return Number(event.payload?.round) <= roundLimit;
    }
    if (event.event_type !== "tournament_match") return false;
    const matchRound = Number(event.payload?.match?.round_index ?? event.payload?.round);
    return Number.isFinite(matchRound) && matchRound <= roundLimit;
  });
}

function computeBiasedJudgeDeductions(events, sessionIds) {
  const deductions = Object.fromEntries(sessionIds.map((sessionId) => [sessionId, 0]));
  for (const event of events || []) {
    if (event.event_type !== "tournament_match") continue;
    const match = event.payload?.match || {};
    const biasedPoints = biasedJudgePointsForMatch(match);
    for (const [sessionId, points] of Object.entries(biasedPoints)) {
      if (sessionId in deductions) {
        deductions[sessionId] += Number(points) || 0;
      }
    }
  }
  return deductions;
}

function enrichStandingsWithDebiasScore(standings, events, roundNumber = null) {
  if (!standings?.length) return standings || [];
  const sessionIds = standings.map((item) => item.session_id).filter(Boolean);
  const scopedEvents = roundNumber == null ? events : filterTournamentEventsThroughRound(events, roundNumber);
  const deductions = computeBiasedJudgeDeductions(scopedEvents, sessionIds);
  return standings.map((item) => {
    const score = Number(item.score ?? 0);
    const deduction = deductions[item.session_id] || 0;
    return {
      ...item,
      debias_score: Math.max(0, score - deduction),
    };
  });
}

function computeSwissStandingsFromEvents(events, result) {
  const poolIds = new Set(result.candidate_pool || []);
  const proposerBySession = {};
  for (const session of result.sessions || []) {
    if (!session?.session_id) continue;
    poolIds.add(session.session_id);
    proposerBySession[session.session_id] = session.proposer;
  }
  for (const event of events || []) {
    if (event.event_type !== "tournament_started") continue;
    for (const candidate of event.payload?.candidates || []) {
      if (!candidate?.session_id) continue;
      poolIds.add(candidate.session_id);
      proposerBySession[candidate.session_id] = candidate.proposer || candidate.session_id;
    }
  }
  if (!poolIds.size) return [];

  const scores = Object.fromEntries([...poolIds].map((sessionId) => [sessionId, 0]));
  const debiasScores = Object.fromEntries([...poolIds].map((sessionId) => [sessionId, 0]));
  const biasedDeductions = Object.fromEntries([...poolIds].map((sessionId) => [sessionId, 0]));

  for (const event of events || []) {
    if (event.event_type === "tournament_bye") {
      const sessionId = event.payload?.session_id;
      if (!sessionId || !(sessionId in scores)) continue;
      scores[sessionId] += 1;
      debiasScores[sessionId] += 1;
      continue;
    }
    if (event.event_type !== "tournament_match") continue;
    const match = event.payload?.match || {};
    const matchPoints = match.match_points || {};
    const biasedPoints = biasedJudgePointsForMatch(match);
    for (const [sessionId, points] of Object.entries(matchPoints)) {
      if (sessionId in scores) scores[sessionId] += Number(points) || 0;
    }
    for (const [sessionId, points] of Object.entries(biasedPoints)) {
      if (sessionId in biasedDeductions) biasedDeductions[sessionId] += Number(points) || 0;
    }
  }

  for (const sessionId of poolIds) {
    debiasScores[sessionId] = Math.max(0, scores[sessionId] - biasedDeductions[sessionId]);
  }

  return Object.entries(scores)
    .map(([sessionId, score]) => ({
      session_id: sessionId,
      proposer: proposerBySession[sessionId] || sessionId,
      score,
      debias_score: debiasScores[sessionId],
    }))
    .sort((a, b) => (b.debias_score ?? 0) - (a.debias_score ?? 0) || (b.score ?? 0) - (a.score ?? 0));
}

function computeSwissStandingsFromMatches(result) {
  const poolIds = new Set(result.candidate_pool || []);
  if (!poolIds.size) return [];
  const proposerBySession = {};
  for (const session of result.sessions || []) {
    proposerBySession[session.session_id] = session.proposer;
  }
  const scores = Object.fromEntries([...poolIds].map((sessionId) => [sessionId, 0]));
  const biasedDeductions = Object.fromEntries([...poolIds].map((sessionId) => [sessionId, 0]));
  for (const match of result.tournament_matches || []) {
    const matchPoints = match.match_points || {};
    const biasedPoints = biasedJudgePointsForMatch(match);
    for (const [sessionId, points] of Object.entries(matchPoints)) {
      if (sessionId in scores) {
        scores[sessionId] += Number(points) || 0;
      }
    }
    for (const [sessionId, points] of Object.entries(biasedPoints)) {
      if (sessionId in biasedDeductions) {
        biasedDeductions[sessionId] += Number(points) || 0;
      }
    }
  }
  return Object.entries(scores)
    .map(([sessionId, score]) => ({
      session_id: sessionId,
      proposer: proposerBySession[sessionId] || sessionId,
      score,
      debias_score: Math.max(0, score - (biasedDeductions[sessionId] || 0)),
    }))
    .sort((a, b) => (b.debias_score ?? 0) - (a.debias_score ?? 0) || (b.score ?? 0) - (a.score ?? 0));
}

function collectSwissStandingsFromResult(result, events = []) {
  const matchEvents = (events || []).filter((event) => event.event_type === "tournament_match");
  if (matchEvents.length > 0) {
    return computeSwissStandingsFromEvents(events, result);
  }
  if (result.tournament_matches?.length) {
    return computeSwissStandingsFromMatches(result);
  }

  const poolIds = new Set(result.candidate_pool || []);
  const roundEvents = (events || []).filter((event) => event.event_type === "tournament_round_completed");
  for (let index = roundEvents.length - 1; index >= 0; index -= 1) {
    const standings = roundEvents[index].payload?.standings || [];
    if (!standings.length) continue;
    if (poolIds.size > 0) {
      const standingIds = standings.map((item) => item.session_id);
      if (
        standingIds.length === poolIds.size &&
        standingIds.every((sessionId) => poolIds.has(sessionId))
      ) {
        return standings;
      }
      continue;
    }
    const proposers = new Set((result.sessions || []).map((session) => session.proposer));
    if (standings.every((item) => proposers.has(item.proposer))) {
      return standings;
    }
  }

  const last = roundEvents[roundEvents.length - 1];
  return last?.payload?.standings || [];
}

function renderLeaderboardPanel({
  swissStandings = [],
  hindsightRows = [],
  isHindsight = false,
  open = true,
  biasSummary = null,
} = {}) {
  const showSwiss = swissStandings.length > 0 || !isHindsight;
  const showHindsight = isHindsight;
  if (!showSwiss && !showHindsight) return "";

  let bodyHtml = "";
  if (showSwiss && showHindsight) {
    bodyHtml = renderCombinedLeaderboardTable(swissStandings, hindsightRows, biasSummary);
  } else if (showHindsight) {
    bodyHtml = renderHindsightSummaryTable(hindsightRows);
  } else {
    bodyHtml = swissStandings.length
      ? renderTournamentStandingsHtml(swissStandings, biasSummary)
      : `<div class="step-detail muted">No tournament standings available.</div>`;
  }

  return `
    <details class="step-details leaderboard-panel"${open ? " open" : ""}>
      <summary class="step-details-summary">Leaderboard</summary>
      <div class="step-details-body">
        ${bodyHtml}
      </div>
    </details>`;
}

function createHindsightGroupElement() {
  const details = document.createElement("details");
  details.className = "hindsight-group session-group step-details";
  details.open = Boolean(isRunActive(currentJob));
  const summary = document.createElement("summary");
  summary.className = "session-group-summary step-details-summary hindsight-group-summary";
  summary.innerHTML = `<span class="session-group-title">HindSight results</span><span class="session-group-status hindsight-group-status muted"></span>`;
  const body = document.createElement("div");
  body.className = "session-group-body step-details-body";
  body.innerHTML = renderHindsightResultsTable([]);
  details.append(summary, body);
  return { details, summary, body, statusEl: summary.querySelector(".hindsight-group-status") };
}

function refreshHindsightGroupTable(group) {
  const rows = [...hindsightScoreMap.values()];
  group.body.innerHTML = renderHindsightResultsTable(rows);
  if (group.statusEl) group.statusEl.textContent = rows.length ? `${rows.length} model(s) scored` : "";
}

function ensureHindsightGroup(parent) {
  if (activeHindsightGroup) return activeHindsightGroup;
  const group = createHindsightGroupElement();
  parent.appendChild(group.details);
  activeHindsightGroup = group;
  applyStreamExpandAllPreference(group.details);
  return group;
}

function finishHindsightGroup(group) {
  if (group?.details && !isRunActive(currentJob)) {
    group.details.open = false;
  }
  activeHindsightGroup = null;
}

function isHindsightScopedEvent(type) {
  return type === "hindsight_scored";
}

function isBatchBenchmarkRun(job = currentJob) {
  if (!job) return false;
  if (!isReconstructionMode(resolveJobInputMode(job))) return false;
  const started = (job.events || []).find((event) => event.event_type === "run_started");
  const count = Number(started?.payload?.seed_paper_count || 0);
  if (count > 1) return true;
  if ((job.results || []).length > 1) return true;
  return getJobSeedPapers(job).length > 1;
}

function resetPaperAttemptTracking() {
  paperAttemptByIndex = {};
  paperBatchGroupsByIndex.clear();
  paperBatchGroupsByIdentity.clear();
}

function paperBatchIdentityKey(payload = {}) {
  const paperId = String(payload.seed_paper_id || "").trim();
  if (paperId) {
    const key = canonicalPaperKey(paperId);
    if (key) return key;
  }
  const ref = String(payload.seed_paper_ref || "").trim();
  if (ref) {
    const refKey = seedIdentityKey(ref);
    if (refKey) return refKey;
  }
  const title = String(payload.seed_paper_title || "").trim();
  if (title) return seedIdentityKey(title);
  return "";
}

function findPaperBatchGroup(payload = {}) {
  const identityKey = paperBatchIdentityKey(payload);
  if (identityKey && paperBatchGroupsByIdentity.has(identityKey)) {
    return paperBatchGroupsByIdentity.get(identityKey);
  }
  const paperIndex = Number(payload.paper_index || 0);
  if (paperIndex > 0) {
    return findPaperBatchGroupByIndex(paperIndex);
  }
  return null;
}

function registerPaperBatchGroup(group, paperIndex, identityKey = "") {
  if (!group) return;
  if (paperIndex) {
    paperBatchGroupsByIndex.set(paperIndex, group);
    group.details.dataset.paperIndex = String(paperIndex);
    if (!group.paperIndex || paperIndex < group.paperIndex) {
      group.paperIndex = paperIndex;
    }
  }
  const resolvedIdentity = identityKey || paperBatchIdentityKey(group.identityPayload || {});
  if (resolvedIdentity) {
    group.identityKey = resolvedIdentity;
    const existing = paperBatchGroupsByIdentity.get(resolvedIdentity);
    if (!existing || (group.paperIndex || paperIndex) < (existing.paperIndex || Infinity)) {
      paperBatchGroupsByIdentity.set(resolvedIdentity, group);
    }
  }
}

function findPaperBatchGroupByIndex(paperIndex) {
  return paperBatchGroupsByIndex.get(paperIndex) || null;
}

function preparePaperBatchRetry(group, attempt) {
  if (!group?.body) return;
  const marker = `retryMarker${attempt}`;
  if (!group.details.dataset[marker]) {
    const divider = document.createElement("div");
    divider.className = "paper-batch-retry-divider muted";
    divider.textContent = `Retry attempt ${attempt}`;
    group.body.appendChild(divider);
    group.details.dataset[marker] = "1";
  }
  if (group.statusEl) {
    group.statusEl.textContent = " · In progress";
    group.statusEl.className = "session-group-status paper-batch-status verdict-tag neutral";
  }
  group.summary?.querySelector(".paper-batch-retry-btn")?.remove();
  if (group.details && isRunActive(currentJob)) {
    group.details.open = true;
    if (isBatchBenchmarkRun()) {
      streamLogEl?.querySelectorAll("details.paper-batch-group").forEach((details) => {
        if (details !== group.details) {
          details.open = false;
        }
      });
    }
  }
}

function resolvePaperBatchAttempt(payload = {}, eventType = "") {
  const index = Number(payload.paper_index || 0);
  if (!index) return 1;
  if (eventType === "references_resolved") {
    const attempt = (paperAttemptByIndex[index] || 0) + 1;
    paperAttemptByIndex[index] = attempt;
    return attempt;
  }
  if (eventType === "seed_paper_failed") {
    if (!paperAttemptByIndex[index]) {
      paperAttemptByIndex[index] = 1;
    }
    return paperAttemptByIndex[index];
  }
  return paperAttemptByIndex[index] || 1;
}

function isBenchmarkRetryContinuation(payload = {}) {
  return (
    isReconstructionMode(payload.input_mode) &&
    Number(payload.remaining_papers || 0) > 0 &&
    Number(payload.completed_papers || 0) > 0
  );
}

function paperBatchKeyFromPayload(payload = {}, eventType = "") {
  const identityKey = paperBatchIdentityKey(payload);
  if (identityKey) return identityKey;
  const index = Number(payload.paper_index || 0);
  if (index > 0) {
    if (eventType === "references_resolved" || eventType === "seed_paper_failed") {
      resolvePaperBatchAttempt(payload, eventType);
    }
    return `paper-index-${index}`;
  }
  if (payload.seed_paper_ref) return String(payload.seed_paper_ref);
  if (payload.seed_paper_id) return String(payload.seed_paper_id);
  return "";
}

function updatePaperBatchIndexLabel(group, paperIndex, paperTotal) {
  if (!group?.summary || !paperIndex) return;
  const indexEl = group.summary.querySelector(".paper-batch-index");
  if (indexEl) {
    indexEl.textContent = `Paper ${paperIndex}/${paperTotal}`;
  }
  group.paperIndex = paperIndex;
  group.paperTotal = paperTotal;
}

function createPaperBatchGroupElement(paperIndex, paperTotal, title) {
  const details = document.createElement("details");
  details.className = "paper-batch-group session-group step-details";
  details.open = Boolean(isRunActive(currentJob));

  const indexLabel = `Paper ${paperIndex}/${paperTotal}`;

  const summary = document.createElement("summary");
  summary.className = "session-group-summary step-details-summary paper-batch-summary";
  summary.innerHTML = `
    <span class="paper-batch-index">${escapeHtml(indexLabel)}</span>
    <span class="session-group-sep muted">·</span>
    <span class="session-group-title paper-batch-title">${escapeHtml(title || "Seed paper")}</span>
    <span class="session-group-status paper-batch-status"></span>
  `;

  const body = document.createElement("div");
  body.className = "session-group-body step-details-body paper-batch-body";
  details.append(summary, body);
  return {
    details,
    summary,
    body,
    statusEl: summary.querySelector(".paper-batch-status"),
    titleEl: summary.querySelector(".paper-batch-title"),
    paperIndex,
    paperTotal,
    benchmarkCases: [],
  };
}

function updatePaperBatchGroupTitle(group, title) {
  if (group?.titleEl && title) {
    group.titleEl.textContent = title;
  }
}

function ensureOnlyActivePaperBatchGroupExpanded() {
  if (!streamLogEl || !isBatchBenchmarkRun()) return;
  const groups = [...streamLogEl.querySelectorAll("details.paper-batch-group")];
  if (!groups.length) return;
  const openGroup = activePaperBatchGroup?.details || groups[groups.length - 1];
  groups.forEach((details) => {
    details.open = details === openGroup;
  });
}

function cleanupOrphanedTopLevelStreamSteps() {
  if (!isBatchBenchmarkRun() || !streamLogEl) return;
  const lastBody = streamLogEl.querySelector("details.paper-batch-group:last-of-type .paper-batch-body");
  streamLogEl
    .querySelectorAll(
      ":scope > .stream-step:not([data-event-type]), :scope > .stream-step[data-event-type='pipeline_progress']",
    )
    .forEach((step) => {
      if (lastBody) {
        finalizeLiveStreamStep(step);
        lastBody.appendChild(step);
      } else {
        step.remove();
      }
    });
}

function shouldCollapseStreamGroupOnFinish() {
  return !isRunActive(currentJob) || isBatchBenchmarkRun();
}

function finishPaperBatchGroup(group, info = null) {
  if (group?.statusEl) {
    const detail = info?.detail || info?.status || "";
    if (detail) {
      group.statusEl.textContent = ` · ${detail}`;
      group.statusEl.className = `session-group-status paper-batch-status verdict-tag ${info?.statusClass || "neutral"}`;
    } else if (isBatchBenchmarkRun()) {
      const cases = resolveBenchmarkCasesForPaperGroup(group, currentJob);
      if (cases.length) {
        const judgeModelIds = resolveStreamJudgeModelIds(currentJob, info);
        const statusClass = paperBatchMatchStatusClass(cases, judgeModelIds);
        group.statusEl.textContent = ` · ${paperBatchMatchStatusLabel(cases, judgeModelIds)}`;
        group.statusEl.className = `session-group-status paper-batch-status verdict-tag ${statusClass}`;
      } else if (isRunActive(currentJob)) {
        group.statusEl.textContent = " · In progress";
        group.statusEl.className = "session-group-status paper-batch-status verdict-tag neutral";
      } else {
        group.statusEl.textContent = " · Completed";
        group.statusEl.className = "session-group-status paper-batch-status verdict-tag neutral";
      }
    } else {
      group.statusEl.textContent = " · Completed";
      group.statusEl.className = "session-group-status paper-batch-status verdict-tag neutral";
    }
  }
  if (info?.statusClass === "fail") {
    attachPaperBatchRetryButton(group);
  } else {
    group?.summary?.querySelector(".paper-batch-retry-btn")?.remove();
  }
  if (group?.body) {
    adoptOrphanedStreamStepsIntoGroup(group);
    group.body.querySelectorAll(".stream-step-live").forEach((step) => {
      finalizeLiveStreamStep(step);
      step.classList.remove("stream-step-live");
    });
    group.body
      .querySelectorAll('.stream-step[data-event-type="references_resolved"], .stream-step[data-event-type="ground_truth_extracted"]')
      .forEach((step) => {
        wrapStreamStepBodyInCollapsedDetails(step, {
          title: step.querySelector(".step-title")?.textContent || "Step details",
        });
      });
  }
  if (group?.details && shouldCollapseStreamGroupOnFinish()) {
    group.details.open = false;
  }
  collapseBatchRunMetaStreamSteps();
}

function ensurePaperBatchGroup(parent, event) {
  const payload = event?.payload || {};
  const eventType = event?.event_type || "";
  const paperIndex = Number(payload.paper_index || 0);
  const attempt = eventType
    ? resolvePaperBatchAttempt(payload, eventType)
    : paperAttemptByIndex[paperIndex] || 1;
  const identityKey = paperBatchIdentityKey(payload);
  const key = paperBatchKeyFromPayload(payload, eventType);
  if (!key) {
    return activePaperBatchGroup;
  }

  const existingByIdentity = identityKey ? findPaperBatchGroup(payload) : null;
  if (existingByIdentity) {
    existingByIdentity.identityPayload = { ...existingByIdentity.identityPayload, ...payload };
    const title = payload.seed_paper_title || payload.seed_paper_ref;
    if (title) {
      updatePaperBatchGroupTitle(existingByIdentity, title);
    }
    const paperTotal = Number(payload.paper_total || getJobPaperTotal(currentJob) || 1);
    if (paperIndex && (!existingByIdentity.paperIndex || paperIndex < existingByIdentity.paperIndex)) {
      updatePaperBatchIndexLabel(existingByIdentity, paperIndex, paperTotal);
    }
    registerPaperBatchGroup(existingByIdentity, paperIndex, identityKey);
    activePaperBatchGroup = existingByIdentity;
    activePaperBatchKey = key;
    return existingByIdentity;
  }

  if (paperIndex > 0 && attempt > 1) {
    const existing = findPaperBatchGroupByIndex(paperIndex);
    if (existing) {
      const title = payload.seed_paper_title || payload.seed_paper_ref;
      if (title) {
        updatePaperBatchGroupTitle(existing, title);
      }
      preparePaperBatchRetry(existing, attempt);
      activePaperBatchGroup = existing;
      activePaperBatchKey = key;
      return existing;
    }
  }

  if (activePaperBatchGroup && activePaperBatchKey === key) {
    const title = payload.seed_paper_title || payload.seed_paper_ref;
    if (title) {
      updatePaperBatchGroupTitle(activePaperBatchGroup, title);
    }
    return activePaperBatchGroup;
  }
  if (activePaperBatchGroup) {
    finishPaperBatchGroup(activePaperBatchGroup);
  }
  const paperTotal = Number(payload.paper_total || getJobPaperTotal(currentJob) || 1);
  const title = payload.seed_paper_title || payload.seed_paper_ref || `Paper ${paperIndex || 1}`;
  const group = createPaperBatchGroupElement(paperIndex || 1, paperTotal, title);
  group.identityPayload = { ...payload };
  group.identityKey = identityKey;
  parent.appendChild(group.details);
  registerPaperBatchGroup(group, paperIndex, identityKey);
  activePaperBatchGroup = group;
  activePaperBatchKey = key;
  if (isBatchBenchmarkRun() && isRunActive(currentJob)) {
    group.details.open = true;
    streamLogEl?.querySelectorAll("details.paper-batch-group").forEach((details) => {
      if (details !== group.details) {
        details.open = false;
      }
    });
    collapseBatchRunMetaStreamSteps();
  }
  applyStreamExpandAllPreference(group.details);
  return group;
}

function paperBatchParent(parent, event) {
  if (!isBatchBenchmarkRun()) {
    return parent;
  }
  const type = event?.event_type || "";
  const payload = event?.payload || {};
  if (type === "ground_truth_extracted" && paperBatchIdentityKey(payload)) {
    const group = ensurePaperBatchGroup(parent, event);
    return group?.body || parent;
  }
  if (
    activePaperBatchGroup &&
    (type === "hypotheses_generated" ||
      type === "reconstruction_judged" ||
      isSessionScopedEvent(type))
  ) {
    return activePaperBatchGroup.body;
  }
  const group = ensurePaperBatchGroup(parent, event);
  return group?.body || parent;
}

function isStepAScopedEvent(type) {
  return REFERENCE_STEP_A_EVENT_TYPES.has(type);
}

function createStepAGroupElement(subtitle = "") {
  const details = document.createElement("details");
  details.className = "step-a-group session-group step-details";
  details.open = Boolean(isRunActive(currentJob));

  const summary = document.createElement("summary");
  summary.className = "session-group-summary step-details-summary step-a-group-summary";
  summary.innerHTML = `
    <span class="session-group-title">Reconstruction</span>
    <span class="session-group-sep muted">·</span>
    <span class="session-group-proposer step-a-group-subtitle">${escapeHtml(subtitle || "Bibliography → hypotheses")}</span>
    <span class="session-group-status step-a-group-status"></span>
  `;

  const body = document.createElement("div");
  body.className = "session-group-body step-details-body";
  details.append(summary, body);
  return {
    details,
    summary,
    body,
    statusEl: summary.querySelector(".step-a-group-status"),
    subtitleEl: summary.querySelector(".step-a-group-subtitle"),
  };
}

function updateStepAGroupSubtitle(group, text) {
  if (group?.subtitleEl && text) {
    group.subtitleEl.textContent = text;
  }
}

function ensureStepAGroup(parent, subtitle = "") {
  if (activeStepAGroup) {
    return activeStepAGroup;
  }
  const group = createStepAGroupElement(subtitle);
  parent.appendChild(group.details);
  activeStepAGroup = group;
  applyStreamExpandAllPreference(group.details);
  return group;
}

function finishStepAGroup(group, info = null) {
  if (group?.statusEl) {
    const detail = info?.detail || "";
    group.statusEl.textContent = detail ? ` · ${detail}` : " · Completed";
    group.statusEl.className = "session-group-status step-a-group-status verdict-tag neutral";
  }
  if (group?.details && !isRunActive(currentJob)) {
    group.details.open = false;
  }
  activeStepAGroup = null;
}

function isReconstructionMode(value) {
  return value === "reconstruction" || value === "reference_pipeline";
}

function formatInputModeLabel(mode) {
  return isReconstructionMode(mode) ? "Reconstruction" : "Generation";
}

function formatReconstructionModeLabel(mode) {
  return String(mode || "").trim().toLowerCase() === "multi_agent" ? "Multi-agent" : "Default";
}

function formatEvaluationModeLabel(mode) {
  const text = String(mode || "").trim().toLowerCase();
  if (text === "hindsight") return "Hindsight";
  if (text === "x") return "X";
  return "Default";
}

function formatResearchFieldLabel(field) {
  const text = String(field || "").trim();
  return text || "Unknown";
}

/** History path: Generation/{Default,Hindsight,X}/Field or Reconstruction/{Default,Multi-agent}/Field */
function formatRunHistoryPath(run) {
  const inputMode = resolveRunInputMode(run);
  const top = formatInputModeLabel(inputMode);
  const mid = isReconstructionMode(inputMode)
    ? formatReconstructionModeLabel(run?.reconstruction_mode)
    : formatEvaluationModeLabel(run?.evaluation_mode);
  const field = formatResearchFieldLabel(run?.research_field);
  return `${top}/${mid}/${field}`;
}

function resolveInputMode(entity) {
  if (!entity) return "generation";
  if (isReconstructionMode(entity.input_mode)) return "reconstruction";

  const results = entity.results?.length
    ? entity.results
    : entity.result
      ? [entity.result]
      : [];
  for (let index = results.length - 1; index >= 0; index -= 1) {
    const result = results[index];
    if (isReconstructionMode(result?.input_mode)) return "reconstruction";
    if (result?.benchmark_cases?.length || result?.benchmark_summary) return "reconstruction";
  }

  const started = (entity.events || []).find((event) => event.event_type === "run_started");
  if (isReconstructionMode(started?.payload?.input_mode)) return "reconstruction";

  return "generation";
}

function resolveRunInputMode(run) {
  return resolveInputMode(run);
}

function getSelectedInputMode() {
  const selected = document.querySelector('input[name="input_mode"]:checked');
  return isReconstructionMode(selected?.value) ? "reconstruction" : "generation";
}

function getSelectedReconstructionMode() {
  const selected = document.querySelector('input[name="reconstruction_mode"]:checked');
  return selected?.value === "multi_agent" ? "multi_agent" : "default";
}

function getRequiredMinModels(inputMode = getSelectedInputMode(), reconstructionMode = getSelectedReconstructionMode()) {
  if (isReconstructionMode(inputMode) && reconstructionMode === "multi_agent") {
    return Math.max(minModels, minReconstructionModels);
  }
  return isReconstructionMode(inputMode) ? minReconstructionModels : minModels;
}

function isCsvFile(file) {
  const name = String(file?.name || "").toLowerCase();
  return name.endsWith(".csv") || file?.type === "text/csv";
}

function handleComposerUploadFiles(fileList) {
  const files = Array.from(fileList || []);
  if (!files.length) return;
  const csvFiles = files.filter(isCsvFile);
  const paperFiles = files.filter((file) => !isCsvFile(file));
  if (csvFiles.length && !isReconstructionMode(getSelectedInputMode())) {
    alert("CSV import is only available in Reconstruction mode.");
    return;
  }
  for (const file of csvFiles) {
    importSeedPapersCsv(file);
  }
  if (paperFiles.length) {
    uploadLocalPapers(paperFiles);
  }
}

function updateInputModeUI() {
  const reconstructionMode = isReconstructionMode(getSelectedInputMode());
  const mode = reconstructionMode ? "reconstruction" : "generation";
  if (mode !== lastInputMode) {
    if (reconstructionMode) {
      selectedModelIds = [...defaultReconstructionModels];
      selectedJudgeModelIds = defaultJudgeModel ? [defaultJudgeModel] : [];
      renderSelectedJudgeModels();
    } else {
      selectedModelIds = [...defaultModels];
    }
    renderSelectedModels();
    lastInputMode = mode;
  }
  if (reconstructionMode && getSelectedReconstructionMode() === "multi_agent") {
    // Multi-agent defaults to Best Models (shared idea + judge pool).
    const best = normalizeBestModelIds(bestReconstructionModels);
    if (best.length >= minModels) {
      const alreadyBest =
        selectedModelIds.length === best.length &&
        selectedModelIds.every((id, index) => id === best[index]);
      const looksLikeDefaultSingle =
        selectedModelIds.length < minModels ||
        (defaultReconstructionModels.length &&
          selectedModelIds.length === defaultReconstructionModels.length &&
          selectedModelIds.every((id, index) => id === defaultReconstructionModels[index]));
      if (!alreadyBest && looksLikeDefaultSingle) {
        selectedModelIds = [...best];
        renderSelectedModels();
      }
    } else if (selectedModelIds.length < minModels && defaultModels.length >= minModels) {
      selectedModelIds = [...defaultModels];
      renderSelectedModels();
    }
  }
  const requiredMin = getRequiredMinModels();
  if (seedPapersLabelEl) {
    seedPapersLabelEl.textContent = reconstructionMode ? "Seed papers" : "Seed Papers";
  }
  if (seedPaperHintEl) {
    seedPaperHintEl.textContent = reconstructionMode
      ? "Use + to upload PDFs or import a CSV of paper titles, or add titles/DOIs/URLs below. Each paper's bibliography is extracted; models reconstruct ideas from pre-publication references and a judge scores match rate (c/n)."
      : "Upload PDF or text files with +, or press Enter to add a paper reference. Type a prompt in the box to steer idea generation—it won't be treated as a paper title.";
  }
  if (paperUploadInputEl) {
    paperUploadInputEl.accept = reconstructionMode
      ? ".pdf,.txt,.md,.tex,.csv,text/csv,application/pdf,text/plain,text/markdown"
      : ".pdf,.txt,.md,.tex,application/pdf,text/plain,text/markdown";
  }
  if (paperUploadBtnEl) {
    const label = reconstructionMode ? "Upload PDF or CSV" : "Upload paper file";
    paperUploadBtnEl.title = label;
    paperUploadBtnEl.setAttribute("aria-label", label);
  }
  if (seedPapersInputEl) {
    seedPapersInputEl.placeholder = reconstructionMode
      ? "Add another paper title, DOI, URL, or arXiv id…"
      : "Add paper title, DOI, URL, or a research direction…";
  }
  const inputModeHintEl = document.getElementById("input-mode-hint");
  if (inputModeHintEl) {
    inputModeHintEl.textContent = reconstructionMode
      ? "Reconstruction benchmark: batch seed papers, each model reconstructs research ideas from bibliography-only context, and an LLM judge measures how often they match the true paper idea."
      : "Generation proposes successor research ideas from seed papers using multi-model review and a Swiss tournament.";
  }
  const evaluationSection = document.getElementById("evaluation-mode-section");
  if (evaluationSection) {
    evaluationSection.classList.toggle("hidden", reconstructionMode);
  }
  const reconstructionModeSection = document.getElementById("reconstruction-mode-section");
  if (reconstructionModeSection) {
    reconstructionModeSection.classList.toggle("hidden", !reconstructionMode);
  }
  if (judgeModelSectionEl) {
    const showJudges =
      reconstructionMode && getSelectedReconstructionMode() !== "multi_agent";
    judgeModelSectionEl.classList.toggle("hidden", !showJudges);
  }
  selectBestModelsBtn?.classList.remove("hidden");
  const defaultsBtn = document.getElementById("select-defaults-btn");
  if (defaultsBtn) defaultsBtn.textContent = "Defaults";
  if (selectBestModelsBtn) selectBestModelsBtn.textContent = "Best Models";

  const reconstructionModeHintEl = document.getElementById("reconstruction-mode-hint");
  if (reconstructionModeHintEl) {
    reconstructionModeHintEl.textContent =
      getSelectedReconstructionMode() === "multi_agent"
        ? "Multi-agent: models form one shared pool for Step A + refs-only cross-model review/Swiss (self-recusal on COI). Default Best Models are used; Judges are not selected separately."
        : "Default: each model independently generates 5 hypotheses from blind refs. Multi-agent: same Step A, then each slot runs refs-only cross-model review + Swiss (no external search / no novelty gate); the 5 winners form the system output for fair comparison with Default.";
  }
  if (modelCountEl) {
    const count = selectedModelIds.length;
    const invalid = selectedModelIds.filter((id) => !isValidModelId(id));
    modelCountEl.textContent = invalid.length
      ? `(${count} selected, ${invalid.length} invalid)`
      : "";
  }
  if (startBtn) {
    startBtn.textContent = reconstructionMode ? "Launch Reconstruction" : "Launch Generation";
    if (reconstructionMode) {
      updateReconstructionStartButton();
    } else {
      const count = selectedModelIds.length;
      const invalid = selectedModelIds.filter((id) => !isValidModelId(id));
      startBtn.disabled = count < requiredMin || invalid.length > 0;
    }
  }
  renderComposerSeedWarning(mode);
}

function getComposerAttachmentCount() {
  return getUploadedPaperRefs().length + textEntries.length;
}

function getSeedSubmitDiagnostics(inputMode) {
  const uploadedRefs = getUploadedPaperRefs();
  const { paperRefs } = collectComposerPaperRefs(inputMode);
  const submitPapers = [...new Set([...uploadedRefs, ...paperRefs].filter(Boolean))];
  const submitKeys = new Set(submitPapers.map(seedTitleKey));
  const excluded = [];

  for (const entry of textEntries) {
    const key = seedTitleKey(entry.query);
    if (!key || submitKeys.has(key)) continue;
    let reason = "Not included in launch payload";
    if (!isReconstructionMode(inputMode)) {
      reason = looksLikeUserPrompt(entry.query)
        ? "Treated as research prompt, not a seed paper"
        : "Not recognized as a paper reference";
    }
    excluded.push({ query: entry.query, reason });
  }

  const csvMissing = lastCsvImport
    ? lastCsvImport.titles.filter((title) => !submitKeys.has(seedTitleKey(title)))
    : [];

  return {
    submitCount: submitPapers.length,
    composerCount: getComposerAttachmentCount(),
    excluded,
    csvMissing,
    csvExpected: lastCsvImport?.titles.length || 0,
    csvFilename: lastCsvImport?.filename || "",
  };
}

function formatSeedMismatchList(items, limit = 6) {
  const lines = items.slice(0, limit).map((item) => {
    const text = typeof item === "string" ? item : item.query;
    const reason = typeof item === "string" ? "" : item.reason;
    const suffix = reason ? ` (${reason})` : "";
    return `• ${text}${suffix}`;
  });
  if (items.length > limit) {
    lines.push(`• …and ${items.length - limit} more`);
  }
  return lines.join("\n");
}

function renderComposerSeedWarning(inputMode = getSelectedInputMode()) {
  if (!composerSeedWarningEl) return;
  const diag = getSeedSubmitDiagnostics(inputMode);
  const issues = [];
  if (diag.excluded.length) {
    issues.push(
      `<strong>${diag.excluded.length} listed paper(s) will not be submitted</strong>` +
        `<pre class="seed-mismatch-list">${escapeHtml(formatSeedMismatchList(diag.excluded))}</pre>`,
    );
  }
  if (diag.csvMissing.length) {
    const source = diag.csvFilename ? ` from ${escapeHtml(diag.csvFilename)}` : "";
    issues.push(
      `<strong>${diag.csvMissing.length} of ${diag.csvExpected} CSV title(s)${source} will not run</strong>` +
        `<pre class="seed-mismatch-list">${escapeHtml(formatSeedMismatchList(diag.csvMissing))}</pre>`,
    );
  }
  if (!issues.length) {
    composerSeedWarningEl.innerHTML = "";
    composerSeedWarningEl.classList.add("hidden");
    return;
  }
  composerSeedWarningEl.innerHTML = `
    <div class="composer-seed-warning-body">
      <div class="composer-seed-warning-title">Seed paper mismatch</div>
      ${issues.join("")}
      <p class="muted composer-seed-warning-foot">
        Only <strong>${diag.submitCount}</strong> of <strong>${Math.max(diag.composerCount, diag.csvExpected || diag.composerCount)}</strong>
        listed paper(s) will launch. Fix the list before starting.
      </p>
    </div>
  `;
  composerSeedWarningEl.classList.remove("hidden");
}

function clearSeedPrecheckPanel() {
  if (!seedPrecheckPanelEl) return;
  seedPrecheckPanelEl.innerHTML = "";
  seedPrecheckPanelEl.classList.add("hidden");
}

function renderSeedPrecheckPanel(summary) {
  if (!seedPrecheckPanelEl) return;
  const results = Array.isArray(summary?.results) ? summary.results : [];
  if (!results.length) {
    clearSeedPrecheckPanel();
    return;
  }

  const rows = results
    .map((item) => {
      const label = escapeHtml(item.title || item.seed_ref || "Unknown seed");
      const statusClass = item.ready ? "seed-precheck-status--ready" : "seed-precheck-status--fail";
      const statusText = item.ready ? "Ready" : "Needs fix";
      const doi = escapeHtml(item.doi || "—");
      const issue = escapeHtml((item.issues || [])[0] || "—");
      const suggestion = item.suggestion ? `<div class="muted">${escapeHtml(item.suggestion)}</div>` : "";
      return `
        <tr>
          <td class="${statusClass}">${statusText}</td>
          <td>${label}</td>
          <td>${doi}</td>
          <td>${item.online_ref_count ?? 0}</td>
          <td>${item.step_a_visible_count ?? 0}</td>
          <td>
            <div class="seed-precheck-issue">${issue}</div>
            ${suggestion}
          </td>
        </tr>
      `;
    })
    .join("");

  const readyCount = summary.ready_count ?? results.filter((item) => item.ready).length;
  const total = summary.total ?? results.length;
  const allReady = summary.all_ready ?? readyCount === total;
  const readyRatio =
    summary.ready_ratio ?? (total > 0 ? readyCount / total : 0);
  const minReadyRatio = summary.min_ready_ratio ?? SEED_PRECHECK_MIN_READY_RATIO;
  const launchReady =
    summary.launch_ready ?? (readyCount > 0 && readyRatio >= minReadyRatio);
  const readyPct = Math.round(readyRatio * 100);
  const minReadyPct = Math.round(minReadyRatio * 100);
  const title = allReady
    ? "Seed precheck passed"
    : summary.paused
      ? "Seed precheck paused"
      : launchReady
        ? "Seed precheck ready to launch"
        : "Seed precheck failed";
  const foot = allReady
    ? "All seeds passed. You can launch the reconstruction benchmark."
    : summary.paused
      ? `Paused at ${summary.checked_count ?? readyCount}/${total}. Progress is cached — Continue resumes from here (not from scratch), or Launch if ≥ ${minReadyPct}% are already ready.`
      : launchReady
        ? `${readyCount}/${total} (${readyPct}%) passed (≥ ${minReadyPct}% required). Failing seeds will be skipped on launch.`
        : `Only ${readyCount}/${total} (${readyPct}%) passed; need at least ${minReadyPct}% ready. Fix failing seeds or remove them before launching.`;

  seedPrecheckPanelEl.innerHTML = `
    <div class="seed-precheck-title">${title}</div>
    <div class="seed-precheck-summary">
      ${readyCount}/${total} seed paper(s) ready (${readyPct}%; launch threshold ≥ ${minReadyPct}%).
      Checks: resolve to DOI (or uploaded PDF), online refs ≥ 3, Step A visible refs ≥ 3.
    </div>
    <table class="seed-precheck-table">
      <thead>
        <tr>
          <th>Status</th>
          <th>Seed</th>
          <th>DOI</th>
          <th>Online refs</th>
          <th>Step A refs</th>
          <th>Issue</th>
        </tr>
      </thead>
      <tbody>${rows}</tbody>
    </table>
    <p class="seed-precheck-foot muted">${foot}</p>
  `;
  seedPrecheckPanelEl.classList.remove("hidden");
}

function formatSeedPrecheckFailureAlert(summary) {
  const results = Array.isArray(summary?.results) ? summary.results : [];
  const failed = results.filter((item) => !item.ready);
  const lines = failed.slice(0, 8).map((item) => {
    const label = item.title || item.seed_ref || "Unknown seed";
    const issue = (item.issues || [])[0] || "Failed precheck";
    return `• ${label}\n  ${issue}`;
  });
  if (failed.length > 8) {
    lines.push(`• …and ${failed.length - 8} more`);
  }
  return lines.join("\n");
}

function validateSeedPapersBeforeLaunch(inputMode) {
  const diag = getSeedSubmitDiagnostics(inputMode);
  const problems = [...diag.excluded, ...diag.csvMissing.map((title) => ({ query: title, reason: "Missing from launch payload" }))];
  if (!problems.length) return true;

  const reconstructionMode = isReconstructionMode(inputMode);
  const headline = reconstructionMode
    ? `Cannot launch reconstruction: ${problems.length} paper(s) in your list will be skipped.`
    : `${problems.length} paper(s) in your list will not be submitted as seed papers.`;
  const detail = formatSeedMismatchList(problems);
  const footer = reconstructionMode
    ? `\n\nOnly ${diag.submitCount} paper(s) would run. Remove or fix the entries above before launching.`
    : `\n\nContinue with ${diag.submitCount} seed paper(s) only?`;
  if (reconstructionMode) {
    alert(`${headline}\n\n${detail}${footer}`);
    return false;
  }
  return window.confirm(`${headline}\n\n${detail}${footer}`);
}

function collectComposerPaperRefs(inputMode) {
  const reconstructionMode = isReconstructionMode(inputMode);
  const paperRefs = [];
  let userPrompt = null;

  for (const entry of textEntries) {
    if (reconstructionMode || looksLikePaperReference(entry.query)) {
      paperRefs.push(entry.query);
    } else {
      userPrompt = appendUserPrompt(userPrompt, entry.query);
    }
  }

  const pending = seedPapersInputEl?.value.trim() || "";
  if (pending) {
    if (reconstructionMode) {
      paperRefs.push(...parseSeedPapers(pending));
    } else {
      const classified = classifyComposerLines(parseSeedPapers(pending));
      paperRefs.push(...classified.paperRefs);
      userPrompt = appendUserPrompt(userPrompt, classified.userPrompt);
    }
  }

  return { paperRefs, userPrompt };
}

function getSubmitPayload() {
  const inputMode = getSelectedInputMode();
  const uploadedRefs = getUploadedPaperRefs();
  const { paperRefs, userPrompt } = collectComposerPaperRefs(inputMode);

  if (isReconstructionMode(inputMode)) {
    const seedPapers = dedupeSeedRefLines([...uploadedRefs, ...paperRefs].filter(Boolean));
    const judgeModelIds = getJudgeModelIdsForSubmit();
    return {
      inputMode,
      seedPapers,
      userPrompt: null,
      evaluationMode: "default",
      cutoffDate: null,
      hindsightGroundTruthDays: null,
      judgeModelIds,
    };
  }

  return {
    inputMode,
    seedPapers: dedupeSeedRefLines([...uploadedRefs, ...paperRefs].filter(Boolean)),
    userPrompt,
    evaluationMode: getSelectedEvaluationMode(),
    cutoffDate: getSelectedEvaluationMode() === "hindsight" ? getCutoffDate() : null,
    hindsightGroundTruthDays:
      getSelectedEvaluationMode() === "hindsight" ? getEvaluationWindowDays() : null,
  };
}

function getSeedPapersForSubmit() {
  return getSubmitPayload().seedPapers;
}

function seedIdentityKey(value) {
  const text = String(value || "").trim();
  if (!text) return "";
  const idKey = canonicalPaperKey(text);
  if (idKey.startsWith("arxiv:") || idKey.startsWith("doi:") || idKey.startsWith("local:")) {
    return idKey;
  }
  return `title:${seedTitleKey(text)}`;
}

function collectKnownSeedIdentityKeys(job, extraRefs = []) {
  const keys = new Set();
  for (const ref of [...getJobSeedPapers(job), ...extraRefs]) {
    const key = seedIdentityKey(ref);
    if (key) keys.add(key);
  }
  for (const result of getJobResults(job)) {
    for (const value of [result.seed_paper_id, result.seed_paper_title, result.seed_query]) {
      const key = seedIdentityKey(value);
      if (key) keys.add(key);
    }
  }
  return keys;
}

function dedupeSeedRefLines(refs, knownKeys = new Set()) {
  const seen = new Set(knownKeys);
  const unique = [];
  for (const ref of refs) {
    const key = seedIdentityKey(ref);
    if (!key || seen.has(key)) continue;
    seen.add(key);
    unique.push(ref);
  }
  return unique;
}

function seedTitleKey(value) {
  return String(value || "").trim().toLowerCase();
}

function findSeedEntryIndex(query) {
  const key = seedTitleKey(query);
  return textEntries.findIndex((entry) => seedTitleKey(entry.query) === key);
}

function truncateSeedTitle(text, max = 80) {
  const trimmed = String(text || "").trim();
  if (trimmed.length <= max) return trimmed;
  return `${trimmed.slice(0, max - 1)}…`;
}

function renderCsvImportStatus({ titles, addedTitles, existingTitles, skippedTitles = [] }) {
  const cleaned = (titles || []).map((title) => String(title || "").trim()).filter(Boolean);
  if (!cleaned.length) return "No titles found in CSV.";

  const addedKeys = new Set(addedTitles.map(seedTitleKey));
  const existingKeys = new Set(existingTitles.map(seedTitleKey));
  const skippedKeys = new Map(
    skippedTitles.map((item) => [seedTitleKey(item.title), item.reason || "skipped"]),
  );

  const summary = `Imported ${cleaned.length} title(s) from CSV: ${addedTitles.length} new${
    existingTitles.length ? `, ${existingTitles.length} already listed` : ""
  }${skippedTitles.length ? `, ${skippedTitles.length} skipped` : ""}.`;
  const summaryClass = skippedTitles.length ? "csv-import-summary-line csv-import-summary-line--warning" : "csv-import-summary-line";

  const rows = cleaned.map((title) => {
    const key = seedTitleKey(title);
    let tag = "listed";
    let tagClass = "csv-import-tag--existing";
    if (addedKeys.has(key)) {
      tag = "new";
      tagClass = "csv-import-tag--new";
    } else if (skippedKeys.has(key)) {
      tag = "skipped";
      tagClass = "csv-import-tag--skipped";
    }
    return `<li><span class="csv-import-tag ${tagClass}">${tag}</span> ${escapeHtml(truncateSeedTitle(title))}</li>`;
  });

  return `
    <div class="csv-import-summary">
      <div class="${summaryClass}">${escapeHtml(summary)}</div>
      <ul class="csv-import-list">${rows.join("")}</ul>
    </div>
  `;
}

function addSeedTitleFromCsv(raw) {
  const query = String(raw || "").trim();
  if (!query || query.includes("\n")) return false;
  if (findSeedEntryIndex(query) >= 0) return false;
  textEntries.push({ query, href: resolvePaperExternalLink(query) });
  persistComposerState();
  renderComposerAttachments();
  return true;
}

function setCsvImportStatus(html) {
  if (!uploadStatusEl) return;
  uploadStatusEl.innerHTML = html;
  uploadStatusEl.classList.toggle("hidden", !html);
  uploadStatusEl.classList.add("csv-import-status");
}

function addTextEntry(raw) {
  const query = raw.trim();
  if (!query || !looksLikePaperReference(query)) return;
  if (findSeedEntryIndex(query) < 0) {
    textEntries.push({ query, href: resolvePaperExternalLink(query) });
    persistComposerState();
    renderComposerAttachments();
  }
  if (seedPapersInputEl) {
    seedPapersInputEl.value = "";
    resizeComposerInput();
  }
}

function removeComposerAttachment(type, index) {
  if (type === "file") {
    uploadedPapers.splice(index, 1);
  } else if (type === "text") {
    textEntries.splice(index, 1);
  }
  persistComposerState();
  renderComposerAttachments();
  refreshUploadStatus();
}

function normalizeUploadedPapers(payload) {
  if (Array.isArray(payload)) return payload;
  if (payload && typeof payload === "object") return [payload];
  return [];
}

function persistComposerState() {
  try {
    sessionStorage.setItem(UPLOADED_PAPERS_STORAGE_KEY, JSON.stringify(uploadedPapers));
    sessionStorage.setItem(TEXT_ENTRIES_STORAGE_KEY, JSON.stringify(textEntries));
    sessionStorage.setItem(PROMPT_DRAFT_STORAGE_KEY, seedPapersInputEl?.value || "");
    if (lastCsvImport?.csvId) {
      sessionStorage.setItem(CSV_IMPORT_STORAGE_KEY, JSON.stringify(lastCsvImport));
    } else {
      sessionStorage.removeItem(CSV_IMPORT_STORAGE_KEY);
    }
  } catch {
    /* ignore quota or privacy mode */
  }
}

function persistUploadedPapers() {
  persistComposerState();
}

function restoreComposerState() {
  let restoredUploads = [];
  try {
    const rawUploads = sessionStorage.getItem(UPLOADED_PAPERS_STORAGE_KEY);
    if (rawUploads) {
      const parsed = JSON.parse(rawUploads);
      restoredUploads = normalizeUploadedPapers(parsed)
        .map((paper) => normalizeUploadedPaperRecord(paper))
        .filter(Boolean);
    }
  } catch {
    restoredUploads = [];
  }
  uploadedPapers = restoredUploads;

  try {
    const rawText = sessionStorage.getItem(TEXT_ENTRIES_STORAGE_KEY);
    if (rawText) {
      const parsed = JSON.parse(rawText);
      const restoredEntries = Array.isArray(parsed)
        ? parsed
            .filter((entry) => entry?.query)
            .map((entry) => ({
              query: entry.query,
              href: entry.href || resolvePaperExternalLink(entry.query),
            }))
        : [];
      const keptRefs = [];
      let recoveredPrompt = sessionStorage.getItem(PROMPT_DRAFT_STORAGE_KEY) || "";
      const reconstructionMode = isReconstructionMode(getSelectedInputMode());
      for (const entry of restoredEntries) {
        if (reconstructionMode || looksLikePaperReference(entry.query)) {
          keptRefs.push(entry);
        } else {
          recoveredPrompt = appendUserPrompt(recoveredPrompt, entry.query) || "";
        }
      }
      textEntries = keptRefs;
      if (recoveredPrompt) {
        sessionStorage.setItem(PROMPT_DRAFT_STORAGE_KEY, recoveredPrompt);
      }
    }
    const promptDraft = sessionStorage.getItem(PROMPT_DRAFT_STORAGE_KEY);
    if (promptDraft && seedPapersInputEl) {
      seedPapersInputEl.value = promptDraft;
      resizeComposerInput();
    }
  } catch {
    textEntries = [];
  }

  try {
    const rawCsv = sessionStorage.getItem(CSV_IMPORT_STORAGE_KEY);
    if (rawCsv) {
      const parsed = JSON.parse(rawCsv);
      const csvId = String(parsed?.csvId || "").trim();
      const filename = String(parsed?.filename || "").trim();
      const titles = Array.isArray(parsed?.titles)
        ? parsed.titles.map((title) => String(title || "").trim()).filter(Boolean)
        : [];
      lastCsvImport = csvId
        ? {
            filename: filename || "seeds.csv",
            csvId,
            titles,
            importedAt: Number(parsed?.importedAt) || Date.now(),
          }
        : null;
    } else {
      lastCsvImport = null;
    }
  } catch {
    lastCsvImport = null;
  }
}

function restoreUploadedPapers() {
  restoreComposerState();
}

function setUploadStatus(message = "") {
  if (!uploadStatusEl) return;
  const text = message.trim();
  uploadStatusEl.textContent = text;
  uploadStatusEl.classList.toggle("hidden", !text);
  uploadStatusEl.classList.remove("csv-import-status");
}

function updateUploadControls() {
  if (!paperUploadBtnEl) return;
  paperUploadBtnEl.disabled = activeUploadCount > 0;
}

function refreshUploadStatus() {
  if (pendingUploads.length > 0) {
    setUploadStatus("");
    return;
  }
  const total = uploadedPapers.length + textEntries.length;
  const promptDraft = seedPapersInputEl?.value.trim() || "";
  if (total) {
    const base = `${total} paper(s) ready`;
    setUploadStatus(promptDraft ? `${base} · direction added` : base);
  } else if (promptDraft) {
    setUploadStatus("Direction added — add at least one paper");
  } else {
    setUploadStatus("");
  }
}

function renderUploadProgressIcon(progress, badgeClass) {
  const radius = 14;
  const circumference = 2 * Math.PI * radius;
  const clamped = Math.max(0, Math.min(1, progress));
  const processing = clamped >= 0.9 && clamped < 1;
  const displayProgress = processing ? 0.9 : clamped;
  const offset = circumference * (1 - displayProgress);
  const percent = Math.round(displayProgress * 100);
  const label = processing ? "…" : `${percent}%`;
  const ariaLabel = processing ? "Extracting text" : `Uploading ${percent}%`;
  return `
    <div class="composer-attachment-icon ${badgeClass} is-uploading${processing ? " is-processing" : ""}" aria-label="${ariaLabel}">
      <svg class="upload-progress-ring" viewBox="0 0 36 36" aria-hidden="true">
        <circle
          class="upload-progress-track"
          cx="18"
          cy="18"
          r="${radius}"
          fill="none"
          stroke-width="2.5"
        />
        <circle
          class="upload-progress-fill${processing ? " is-processing" : ""}"
          cx="18"
          cy="18"
          r="${radius}"
          fill="none"
          stroke-width="2.5"
          stroke-dasharray="${circumference.toFixed(2)}"
          stroke-dashoffset="${offset.toFixed(2)}"
        />
      </svg>
      <span class="upload-progress-label">${label}</span>
    </div>
  `;
}

function clearUploadProcessingTimer(batchId) {
  const timerId = uploadProcessingTimers.get(batchId);
  if (timerId != null) {
    window.clearInterval(timerId);
    uploadProcessingTimers.delete(batchId);
  }
}

function startUploadProcessingProgress(batchId) {
  clearUploadProcessingTimer(batchId);
  // Hold at 90% with an indeterminate animation until the server responds.
  setPendingUploadProgress(batchId, 0.9);
}

function setPendingUploadProgress(batchId, progress) {
  pendingUploads = pendingUploads.map((item) =>
    item.batchId === batchId ? { ...item, progress } : item
  );
  renderComposerAttachments();
}

function removePendingUploadBatch(batchId) {
  clearUploadProcessingTimer(batchId);
  pendingUploads = pendingUploads.filter((item) => item.batchId !== batchId);
  renderComposerAttachments();
}

function renderComposerAttachments() {
  if (!composerAttachmentsEl) return;
  const chips = [
    ...pendingUploads.map((item) => {
      const fileLabel = item.badge || fileTypeLabel(item.filename);
      const sizeLabel = formatFileSize(item.file_size);
      const progress = item.progress ?? 0;
      const percent = Math.round(progress * 100);
      const processing = progress >= 0.9 && progress < 1;
      const statusLabel = processing ? "Extracting text…" : "Uploading";
      return {
        kind: "pending",
        name: item.filename || "Uploading…",
        subtitle: sizeLabel
          ? `${fileLabel} · ${processing ? statusLabel : `${percent}%`}`
          : `${statusLabel} · ${percent}%`,
        badgeClass: item.badgeClass || (fileLabel === "PDF" ? "pdf" : "text"),
        progress,
      };
    }),
    ...uploadedPapers.map((paper, index) => {
      const viewUrl = localPaperViewUrl(paper.paper_ref);
      const fileLabel = fileTypeLabel(paper.filename);
      const sizeLabel = formatFileSize(paper.file_size);
      return {
        kind: "file",
        type: "file",
        index,
        name: paper.title || paper.filename || "Uploaded paper",
        subtitle: sizeLabel ? `${fileLabel} ${sizeLabel}` : fileLabel,
        badge: fileLabel,
        badgeClass: fileLabel === "PDF" ? "pdf" : "text",
        viewUrl,
        href: null,
        clickable: Boolean(viewUrl),
      };
    }),
    ...textEntries.map((entry, index) => {
      const href = entry.href || resolvePaperExternalLink(entry.query);
      return {
        kind: "text",
        type: "text",
        index,
        name: entry.query,
        subtitle: href ? "Open paper link" : "Reference",
        badge: href && /^https?:\/\//i.test(entry.query) ? "URL" : "REF",
        badgeClass: "text",
        viewUrl: null,
        href,
        clickable: Boolean(href),
      };
    }),
  ];

  if (!chips.length) {
    composerAttachmentsEl.innerHTML = "";
    composerAttachmentsEl.classList.add("hidden");
    renderComposerSeedWarning();
    return;
  }

  composerAttachmentsEl.classList.remove("hidden");
  composerAttachmentsEl.innerHTML = chips
    .map((chip) => {
      if (chip.kind === "pending") {
        return `
        <div class="composer-attachment is-uploading" aria-busy="true">
          <div class="composer-attachment-body">
            ${renderUploadProgressIcon(chip.progress, chip.badgeClass)}
            <div class="composer-attachment-meta">
              <div class="composer-attachment-name" title="${escapeHtml(chip.name)}">${escapeHtml(chip.name)}</div>
              <div class="composer-attachment-type" title="${escapeHtml(chip.subtitle)}">${escapeHtml(chip.subtitle)}</div>
            </div>
          </div>
        </div>
      `;
      }
      return `
        <div class="composer-attachment${chip.clickable ? " is-clickable" : ""}"
          data-type="${chip.type}"
          data-index="${chip.index}"
          data-title="${escapeHtml(chip.name)}"
          ${chip.viewUrl ? `data-view-url="${escapeHtml(chip.viewUrl)}"` : ""}
          ${chip.href ? `data-href="${escapeHtml(chip.href)}"` : ""}>
          <div class="composer-attachment-body" role="${chip.clickable ? "button" : "presentation"}" tabindex="${chip.clickable ? "0" : "-1"}">
            <div class="composer-attachment-icon ${chip.badgeClass}">${escapeHtml(chip.badge)}</div>
            <div class="composer-attachment-meta">
              <div class="composer-attachment-name" title="${escapeHtml(chip.name)}">${escapeHtml(chip.name)}</div>
              <div class="composer-attachment-type" title="${escapeHtml(chip.subtitle)}">${escapeHtml(chip.subtitle)}</div>
            </div>
          </div>
          <button class="composer-attachment-remove" type="button" data-type="${chip.type}" data-index="${chip.index}" aria-label="Remove">×</button>
        </div>
      `;
    })
    .join("");
  renderComposerSeedWarning();
}

function renderUploadedPapers() {
  renderComposerAttachments();
}

function clearComposer({ keepPrompt = false } = {}) {
  uploadedPapers = [];
  textEntries = [];
  pendingUploads = [];
  lastCsvImport = null;
  clearPrecheckSession();
  clearSeedPrecheckPanel();
  try {
    sessionStorage.removeItem(UPLOADED_PAPERS_STORAGE_KEY);
    sessionStorage.removeItem(TEXT_ENTRIES_STORAGE_KEY);
    sessionStorage.removeItem(CSV_IMPORT_STORAGE_KEY);
    if (!keepPrompt) {
      sessionStorage.removeItem(PROMPT_DRAFT_STORAGE_KEY);
    }
  } catch {
    /* ignore */
  }
  setUploadStatus("");
  renderComposerAttachments();
  if (paperUploadInputEl) {
    paperUploadInputEl.value = "";
  }
  if (seedPapersInputEl) {
    if (!keepPrompt) {
      seedPapersInputEl.value = "";
      resizeComposerInput();
    }
  }
}

function clearUploadedPapers() {
  clearComposer();
}

async function uploadPapersBatch(files, { signal, onProgress, onUploadBytesComplete } = {}) {
  const formData = new FormData();
  for (const file of files) {
    formData.append("files", file);
  }

  if (typeof XMLHttpRequest !== "undefined") {
    return new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open("POST", "/api/papers/upload");
      xhr.responseType = "json";

      if (signal) {
        if (signal.aborted) {
          reject(new DOMException("Upload aborted", "AbortError"));
          return;
        }
        signal.addEventListener(
          "abort",
          () => {
            xhr.abort();
          },
          { once: true }
        );
      }

      xhr.upload.onprogress = (event) => {
        if (!onProgress || !event.lengthComputable) return;
        onProgress(event.loaded / event.total);
      };

      xhr.upload.onload = () => {
        if (onUploadBytesComplete) {
          onUploadBytesComplete();
        }
      };

      xhr.onload = () => {
        if (xhr.status >= 200 && xhr.status < 300) {
          const uploaded = normalizeUploadedPapers(xhr.response);
          if (!uploaded.length) {
            reject(new Error("No upload results returned"));
            return;
          }
          resolve(uploaded);
          return;
        }
        let detail = xhr.responseText || `Upload failed: ${xhr.status}`;
        try {
          const parsed = JSON.parse(xhr.responseText);
          detail = parsed.detail || detail;
        } catch {
          /* keep text */
        }
        reject(new Error(detail));
      };

      xhr.onerror = () => reject(new Error("Upload failed: network error"));
      xhr.onabort = () => reject(new DOMException("Upload aborted", "AbortError"));
      xhr.send(formData);
    });
  }

  const response = await fetch("/api/papers/upload", {
    method: "POST",
    body: formData,
    signal,
  });
  if (!response.ok) {
    let detail = await response.text();
    try {
      const parsed = JSON.parse(detail);
      detail = parsed.detail || detail;
    } catch {
      /* keep text */
    }
    throw new Error(detail || `Upload failed: ${response.status}`);
  }
  const uploaded = normalizeUploadedPapers(await response.json());
  if (!uploaded.length) {
    throw new Error("No upload results returned");
  }
  return uploaded;
}

async function uploadSinglePaper(file, options = {}) {
  const [paper] = await uploadPapersBatch([file], options);
  return paper;
}

async function uploadLocalPaper(file, index = 0) {
  const batchId = `upload-${Date.now()}-${index}-${Math.random().toString(36).slice(2, 8)}`;
  const fileLabel = fileTypeLabel(file.name);
  pendingUploads.push({
    batchId,
    id: `${batchId}-0`,
    filename: file.name,
    file_size: file.size,
    progress: 0,
    badge: fileLabel,
    badgeClass: fileLabel === "PDF" ? "pdf" : "text",
  });
  renderComposerAttachments();

  activeUploadCount += 1;
  updateUploadControls();
  refreshUploadStatus();

  const controller = new AbortController();
  const timeoutId = window.setTimeout(() => controller.abort(), UPLOAD_TIMEOUT_MS);
  try {
    const uploaded = await uploadPapersBatch([file], {
      signal: controller.signal,
      onProgress: (ratio) => {
        setPendingUploadProgress(batchId, Math.min(ratio, 1) * 0.88);
      },
      onUploadBytesComplete: () => {
        startUploadProcessingProgress(batchId);
      },
    });
    clearUploadProcessingTimer(batchId);
    setPendingUploadProgress(batchId, 1);
    const paper = uploaded[0];
    uploadedPapers.push({
      ...paper,
      file_size: paper.file_size ?? file.size,
    });
    persistUploadedPapers();
    removePendingUploadBatch(batchId);
    renderUploadedPapers();
    const viewUrl = localPaperViewUrl(paper.paper_ref);
    if (viewUrl) prefetchPaperView(viewUrl);
    return paper;
  } catch (error) {
    removePendingUploadBatch(batchId);
    throw error;
  } finally {
    window.clearTimeout(timeoutId);
    activeUploadCount = Math.max(0, activeUploadCount - 1);
    updateUploadControls();
    refreshUploadStatus();
  }
}

async function uploadLocalPapers(fileList) {
  const files = [...fileList];
  if (!files.length) return;

  if (paperUploadInputEl) {
    paperUploadInputEl.value = "";
  }

  const results = await Promise.allSettled(
    files.map((file, index) => uploadLocalPaper(file, index))
  );
  const failures = results.filter((result) => result.status === "rejected");
  if (!failures.length) return;

  const message = failures
    .map((result) => {
      const error = result.reason;
      if (error?.name === "AbortError") {
        return `Upload timed out after ${Math.round(UPLOAD_TIMEOUT_MS / 60000)} minutes`;
      }
      return error?.message || "Upload failed";
    })
    .join("\n");
  const prefix = uploadedPapers.length
    ? `${uploadedPapers.length} file(s) uploaded, but ${failures.length} failed:\n`
    : "Upload failed:\n";
  alert(prefix + message);
}

function getRerunSeedPapers(job) {
  const papers = getJobSeedPapers(job);
  if (papers.length) return papers;
  const results = getJobResults(job);
  if (results.length) {
    return results.flatMap((result) => splitSeedPaperRef(result.seed_query || result.seed_paper_id)).filter(Boolean);
  }
  return [];
}

async function fetchJson(url, options = {}) {
  let response;
  try {
    response = await fetch(url, options);
  } catch (error) {
    throw new Error(
      "Cannot reach the server. The backend may be restarting — wait a few seconds and try again."
    );
  }
  if (!response.ok) {
    let detail = await response.text();
    try {
      const parsed = JSON.parse(detail);
      detail = parsed.detail || detail;
    } catch {
      /* keep text */
    }
    throw new Error(detail || `Request failed: ${response.status}`);
  }
  return response.json();
}

function getSelectedModels() {
  return [...selectedModelIds];
}

function normalizeModelId(modelId) {
  return (modelId || "").trim();
}

function modelMeta(modelId) {
  const normalized = normalizeModelId(modelId);
  return allModels.find((model) => model.id === normalized);
}

function isValidModelId(modelId) {
  const normalized = normalizeModelId(modelId);
  if (!normalized) return false;
  if (!allModels.length) return true;
  return allModels.some((model) => model.id === normalized);
}

function providerKey(modelId) {
  const id = normalizeModelId(modelId).replace(/^~/, "");
  return (id.split("/")[0] || "model").toLowerCase();
}

function providerIconLetter(modelId) {
  const provider = providerKey(modelId);
  return provider.charAt(0).toUpperCase();
}

function displayNameForModel(modelId) {
  const meta = modelMeta(modelId);
  if (meta?.name) return meta.name;
  return modelId.split("/").pop() || modelId;
}

function modelBadgeLabel({ slot, modelId } = {}) {
  if (modelId) return displayNameForModel(modelId);
  return slot || "model";
}

function renderModelBadgeHtml({ slot, modelId, extraClass = "" } = {}) {
  const label = modelBadgeLabel({ slot, modelId });
  const title = modelId && modelId !== label ? modelId : "";
  const className = extraClass ? `model-badge ${extraClass}` : "model-badge";
  return `<span class="${className}"${title ? ` title="${escapeHtml(title)}"` : ""}>${escapeHtml(label)}</span>`;
}

function displayNameWithReleaseDateForModel(modelId) {
  const name = displayNameForModel(modelId);
  const releaseDate = modelReleaseDateForId(modelId);
  return releaseDate ? `${name} (${releaseDate})` : name;
}

function renderModelChipLabelHtml(modelId) {
  const name = escapeHtml(displayNameForModel(modelId));
  const releaseDate = modelReleaseDateForId(modelId);
  if (!releaseDate) return name;
  return `${name} <span class="model-release-date">(${escapeHtml(releaseDate)})</span>`;
}

function escapeHtml(text) {
  if (text == null) return "";
  return String(text)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function sessionImportanceLabel(session) {
  const value = session?.aggregate_importance;
  if (value == null || value === "") return "—";
  if (typeof value === "object") {
    return value.level || value.value || "—";
  }
  return String(value);
}

function renderXThreadHtml(thread) {
  const posts = thread?.posts || [];
  if (!posts.length) return "";
  const charLimit = Number(thread.char_limit || 280);
  const items = posts
    .map((post, index) => {
      const text = String(post.text || "");
      const count = Number(thread.character_counts?.[index] ?? text.length);
      const role = String(post.role || "").replace(/_/g, " ");
      return `
        <div class="x-thread-post">
          <div class="x-thread-post-meta muted">
            <span>${index + 1}/${posts.length}${role ? ` · ${escapeHtml(role)}` : ""}</span>
            <span>${count}/${charLimit}</span>
          </div>
          <p class="x-thread-post-text">${escapeHtml(text)}</p>
        </div>
      `;
    })
    .join("");
  return `
    <div class="x-thread-card">
      <div class="x-thread-header">
        <h4>X thread · ${posts.length} posts</h4>
        <button type="button" class="text-btn x-thread-copy-btn">Copy thread</button>
      </div>
      <p class="muted">Faithful draft for sharing. Same scientific idea as the winner; packaging only.</p>
      ${items}
    </div>
  `;
}

async function copyXThreadFromButton(button) {
  const card = button?.closest(".x-thread-card");
  if (!card) return;
  const posts = [...card.querySelectorAll(".x-thread-post-text")].map((el) => el.textContent.trim());
  const text = posts.map((post, index) => `${index + 1}/${posts.length}\n${post}`).join("\n\n");
  if (!text.trim()) return;
  try {
    await navigator.clipboard.writeText(text);
    const original = button.textContent;
    button.textContent = "Copied";
    window.setTimeout(() => {
      button.textContent = original || "Copy thread";
    }, 1500);
  } catch (_err) {
    button.textContent = "Copy failed";
  }
}

function updateModelCount() {
  const count = selectedModelIds.length;
  const invalid = selectedModelIds.filter((id) => !isValidModelId(id));
  const requiredMin = getRequiredMinModels();
  if (modelCountEl) {
    modelCountEl.textContent = invalid.length
      ? `(${count} selected, ${invalid.length} invalid)`
      : "";
  }
  startBtn.disabled = count < requiredMin || invalid.length > 0;
}

function isModelPickerOpen() {
  return modelPickerPopoverEl && !modelPickerPopoverEl.classList.contains("hidden");
}

function openModelPicker() {
  if (!modelPickerPopoverEl || !modelPickerAddBtnEl) return;
  modelPickerPopoverEl.classList.remove("hidden");
  modelPickerAddBtnEl.setAttribute("aria-expanded", "true");
  if (modelSearchEl) {
    modelSearchEl.value = "";
    renderModelDropdown("");
    modelSearchEl.focus();
  }
}

function closeModelPicker() {
  if (!modelPickerPopoverEl || !modelPickerAddBtnEl) return;
  modelPickerPopoverEl.classList.add("hidden");
  modelPickerAddBtnEl.setAttribute("aria-expanded", "false");
}

function toggleModelPicker() {
  if (isModelPickerOpen()) {
    closeModelPicker();
  } else {
    openModelPicker();
  }
}

function renderSelectedModels() {
  selectedModelsEl.innerHTML = "";

  if (!selectedModelIds.length) {
    const hint = document.createElement("div");
    hint.className = "selected-models-hint muted";
    hint.textContent = "Click + to add models";
    selectedModelsEl.appendChild(hint);
  }

  for (let index = 0; index < selectedModelIds.length; index += 1) {
    const modelId = selectedModelIds[index];
    const invalid = !isValidModelId(modelId);
    const chip = document.createElement("div");
    chip.className = `model-chip${invalid ? " model-chip-invalid" : ""}`;
    const chipLabel = displayNameWithReleaseDateForModel(modelId);
    chip.innerHTML = `
      <span class="model-chip-icon provider-${providerKey(modelId)}">${providerIconLetter(modelId)}</span>
      <span class="model-chip-label" title="${escapeHtml(chipLabel)}">${renderModelChipLabelHtml(modelId)}</span>
      <button type="button" class="model-chip-remove" aria-label="Remove ${escapeHtml(chipLabel)}">×</button>
    `;
    chip.querySelector(".model-chip-remove").addEventListener("click", () => {
      removeModelAt(index);
    });
    selectedModelsEl.appendChild(chip);
  }

  if (selectedModelIds.length > 0) {
    const clearBtn = document.createElement("button");
    clearBtn.type = "button";
    clearBtn.className = "clear-models-btn";
    clearBtn.title = "Clear all";
    clearBtn.textContent = "Clear";
    clearBtn.addEventListener("click", () => {
      selectedModelIds = [];
      renderSelectedModels();
      if (isModelPickerOpen()) {
        renderModelDropdown(modelSearchEl?.value || "");
      }
    });
    selectedModelsEl.appendChild(clearBtn);
  }

  updateModelCount();
  updateCutoffDateConstraints();
  updateReconstructionStartButton();
}

function addModel(modelId) {
  const normalized = normalizeModelId(modelId);
  if (!normalized) return;
  selectedModelIds.push(normalized);
  renderSelectedModels();
  renderModelDropdown(modelSearchEl.value);
}

function removeModelAt(index) {
  if (index < 0 || index >= selectedModelIds.length) return;
  selectedModelIds.splice(index, 1);
  renderSelectedModels();
  renderModelDropdown(modelSearchEl.value);
}

function getJudgeModelIdsForSubmit() {
  // Multi-agent uses the same model pool for idea generation and judging;
  // COI recusal happens during review / Swiss / final judge.
  if (getSelectedReconstructionMode() === "multi_agent") {
    return [...selectedModelIds];
  }
  if (selectedJudgeModelIds.length) {
    return [...selectedJudgeModelIds];
  }
  return defaultJudgeModel ? [defaultJudgeModel] : [];
}

function getRequiredMinJudges() {
  return 1;
}

function isJudgePickerOpen() {
  return judgePickerPopoverEl && !judgePickerPopoverEl.classList.contains("hidden");
}

function positionAppendJudgePicker(anchorEl = appendJudgeBtn) {
  if (!judgePickerPopoverEl || !anchorEl) return;
  const rect = anchorEl.getBoundingClientRect();
  const width = Math.min(420, window.innerWidth - 24);
  let left = rect.right - width;
  left = Math.max(12, Math.min(left, window.innerWidth - width - 12));
  judgePickerPopoverEl.style.position = "fixed";
  judgePickerPopoverEl.style.top = `${rect.bottom + 8}px`;
  judgePickerPopoverEl.style.left = `${left}px`;
  judgePickerPopoverEl.style.right = "auto";
  judgePickerPopoverEl.style.width = `${width}px`;
  judgePickerPopoverEl.style.zIndex = "200";
}

function isModelSelectionPickerMode(mode = judgePickerMode) {
  return mode === "append" || mode === "derive";
}

function selectionPickerAnchor(mode = judgePickerMode) {
  if (mode === "derive") return deriveMultiAgentBtn;
  return appendJudgeBtn;
}

function portalJudgePicker(anchorEl) {
  if (!judgePickerPopoverEl || !anchorEl) return;
  if (!judgePickerRestoreParent) {
    judgePickerRestoreParent = judgePickerPopoverEl.parentElement;
    judgePickerRestoreNextSibling = judgePickerPopoverEl.nextSibling;
  }
  document.body.appendChild(judgePickerPopoverEl);
  judgePickerPopoverEl.classList.add("judge-picker-popover--append");
  positionAppendJudgePicker(anchorEl);
}

function restoreJudgePickerPopover() {
  if (!judgePickerPopoverEl || !judgePickerRestoreParent) return;
  judgePickerPopoverEl.classList.remove("judge-picker-popover--append");
  judgePickerPopoverEl.style.position = "";
  judgePickerPopoverEl.style.top = "";
  judgePickerPopoverEl.style.right = "";
  judgePickerPopoverEl.style.left = "";
  judgePickerPopoverEl.style.width = "";
  judgePickerPopoverEl.style.zIndex = "";
  if (judgePickerRestoreNextSibling) {
    judgePickerRestoreParent.insertBefore(judgePickerPopoverEl, judgePickerRestoreNextSibling);
  } else {
    judgePickerRestoreParent.appendChild(judgePickerPopoverEl);
  }
  judgePickerRestoreParent = null;
  judgePickerRestoreNextSibling = null;
}

function scheduleAppendJudgeDropdownRender() {
  if (appendJudgeDropdownRenderTimer) {
    clearTimeout(appendJudgeDropdownRenderTimer);
  }
  appendJudgeDropdownRenderTimer = setTimeout(() => {
    appendJudgeDropdownRenderTimer = null;
    renderJudgeDropdown(judgeSearchEl?.value || "");
  }, 0);
}

function markAppendJudgeConfirmPending() {
  appendJudgeConfirmReadyAt = Date.now() + 250;
  if (appendJudgeConfirmBtn) {
    appendJudgeConfirmBtn.disabled = true;
  }
}

function getSelectedAppendRole() {
  const checked = document.querySelector('input[name="append_model_role"]:checked');
  return checked?.value === "judge" ? "judge" : "idea";
}

function setAppendModelRole(role) {
  appendModelRole = role === "judge" ? "judge" : "idea";
  document.querySelectorAll('input[name="append_model_role"]').forEach((input) => {
    input.checked = input.value === appendModelRole;
  });
  scheduleAppendJudgeDropdownRender();
}

function getDeriveSelectedModelIds() {
  return [
    ...new Set(
      appendModelEntries
        .map((item) => normalizeModelId(item.modelId))
        .filter(Boolean)
    ),
  ];
}

function getDeriveRequiredModelCount() {
  return getRequiredMinModels("reconstruction", "multi_agent");
}

function updateAppendJudgeConfirmButton() {
  if (!appendJudgeConfirmBtn) return;
  const ready = Date.now() >= appendJudgeConfirmReadyAt;
  if (judgePickerMode === "derive") {
    const count = getDeriveSelectedModelIds().length;
    const required = getDeriveRequiredModelCount();
    const canDerive = count >= required;
    appendJudgeConfirmBtn.disabled = !canDerive || !ready;
    if (count < required) {
      appendJudgeConfirmBtn.textContent = `Select ${required - count} more model${
        required - count === 1 ? "" : "s"
      }`;
    } else {
      appendJudgeConfirmBtn.textContent =
        count === 1 ? "Derive with 1 model" : `Derive with ${count} models`;
    }
    if (canDerive && !ready) {
      const waitMs = Math.max(0, appendJudgeConfirmReadyAt - Date.now());
      setTimeout(() => {
        if (judgePickerMode === "derive") {
          updateAppendJudgeConfirmButton();
        }
      }, waitMs + 10);
    }
    return;
  }

  const count = appendModelEntries.length;
  appendJudgeConfirmBtn.disabled = count === 0 || !ready;
  appendJudgeConfirmBtn.textContent =
    count === 0 ? "Add models" : count === 1 ? "Add 1 model" : `Add ${count} models`;
  if (count > 0 && !ready) {
    const waitMs = Math.max(0, appendJudgeConfirmReadyAt - Date.now());
    setTimeout(() => {
      if (judgePickerMode === "append") {
        updateAppendJudgeConfirmButton();
      }
    }, waitMs + 10);
  }
}

function clearAppendJudgeSelection() {
  appendModelEntries = [];
  appendJudgeConfirmReadyAt = 0;
  renderAppendJudgeSelection();
}

function prefillDeriveModelSelection() {
  appendModelEntries = [];
  const defaults =
    bestReconstructionModels.length >= getDeriveRequiredModelCount()
      ? bestReconstructionModels
      : defaultModels;
  for (const modelId of defaults) {
    const normalized = normalizeModelId(modelId);
    if (normalized) appendModelEntries.push({ modelId: normalized, role: "model" });
  }
}

function addAppendModelEntry(modelId, role = appendModelRole) {
  const normalized = normalizeModelId(modelId);
  if (!normalized) return;
  if (judgePickerMode === "derive") {
    const pending = new Set(appendModelEntries.map((item) => item.modelId));
    if (pending.has(normalized)) return;
    markAppendJudgeConfirmPending();
    appendModelEntries.push({ modelId: normalized, role: "model" });
    renderAppendJudgeSelection();
    scheduleAppendJudgeDropdownRender();
    return;
  }
  const resolvedRole = role === "judge" ? "judge" : "idea";
  if (resolvedRole === "judge") {
    const existing = new Set([
      ...getBenchmarkJudgeModelIds(currentJob),
      ...appendModelEntries.filter((item) => item.role === "judge").map((item) => item.modelId),
    ]);
    if (existing.has(normalized)) return;
  } else {
    const existing = new Set([
      ...getBenchmarkIdeaModelIds(currentJob),
      ...appendModelEntries.filter((item) => item.role === "idea").map((item) => item.modelId),
    ]);
    if (existing.has(normalized)) return;
  }
  markAppendJudgeConfirmPending();
  appendModelEntries.push({ modelId: normalized, role: resolvedRole });
  renderAppendJudgeSelection();
  scheduleAppendJudgeDropdownRender();
}

function removeAppendJudgeAt(index) {
  if (index < 0 || index >= appendModelEntries.length) return;
  markAppendJudgeConfirmPending();
  appendModelEntries.splice(index, 1);
  renderAppendJudgeSelection();
  scheduleAppendJudgeDropdownRender();
}

function renderAppendJudgeSelection() {
  if (!appendJudgeSelectedEl) return;
  appendJudgeSelectedEl.innerHTML = "";
  for (let index = 0; index < appendModelEntries.length; index += 1) {
    const entry = appendModelEntries[index];
    const modelId = entry.modelId;
    const invalid = !isValidModelId(modelId);
    const showRole = judgePickerMode !== "derive" && entry.role !== "model";
    const roleLabel = entry.role === "judge" ? "Judge" : "Idea";
    const chip = document.createElement("div");
    chip.className = `model-chip${invalid ? " model-chip-invalid" : ""}`;
    const chipLabel = displayNameWithReleaseDateForModel(modelId);
    chip.innerHTML = `
      <span class="model-chip-icon provider-${providerKey(modelId)}">${providerIconLetter(modelId)}</span>
      <span class="model-chip-label" title="${escapeHtml(chipLabel)}">${renderModelChipLabelHtml(modelId)}</span>
      ${showRole ? `<span class="append-model-chip-role">${escapeHtml(roleLabel)}</span>` : ""}
      <button type="button" class="model-chip-remove" aria-label="Remove ${escapeHtml(chipLabel)}">×</button>
    `;
    chip.querySelector(".model-chip-remove").addEventListener("click", () => {
      removeAppendJudgeAt(index);
    });
    appendJudgeSelectedEl.appendChild(chip);
  }
  updateAppendJudgeConfirmButton();
}

function setAppendJudgePickerVisible(visible) {
  judgePickerAppendSelectionEl?.classList.toggle("hidden", !visible);
  judgePickerAppendActionsEl?.classList.toggle("hidden", !visible);
  const showRoleToggle = visible && judgePickerMode === "append";
  appendModelRoleToggleEl?.classList.toggle("hidden", !showRoleToggle);
  if (!visible) {
    if (appendJudgeDropdownRenderTimer) {
      clearTimeout(appendJudgeDropdownRenderTimer);
      appendJudgeDropdownRenderTimer = null;
    }
    clearAppendJudgeSelection();
  } else if (judgePickerMode === "append") {
    setAppendModelRole(getSelectedAppendRole() || "idea");
    renderAppendJudgeSelection();
  } else {
    renderAppendJudgeSelection();
  }
}

function openJudgePicker(mode = "setup") {
  judgePickerMode = mode;
  if (!judgePickerPopoverEl) return;
  if (isModelSelectionPickerMode(mode)) {
    portalJudgePicker(selectionPickerAnchor(mode));
    if (mode === "derive") {
      prefillDeriveModelSelection();
      markAppendJudgeConfirmPending();
      setAppendJudgePickerVisible(true);
    } else {
      setAppendModelRole("idea");
      setAppendJudgePickerVisible(true);
    }
  } else {
    restoreJudgePickerPopover();
    setAppendJudgePickerVisible(false);
    judgePickerAddBtnEl?.setAttribute("aria-expanded", "true");
  }
  judgePickerPopoverEl.classList.remove("hidden");
  if (judgeSearchEl) {
    judgeSearchEl.value = "";
    renderJudgeDropdown("");
    judgeSearchEl.focus();
  }
}

function closeJudgePicker() {
  if (!judgePickerPopoverEl) return;
  judgePickerPopoverEl.classList.add("hidden");
  judgePickerAddBtnEl?.setAttribute("aria-expanded", "false");
  if (isModelSelectionPickerMode(judgePickerMode)) {
    restoreJudgePickerPopover();
    setAppendJudgePickerVisible(false);
  }
  judgePickerMode = "setup";
}

function toggleJudgePicker(mode = "setup") {
  if (isJudgePickerOpen()) {
    // Switching between append/derive should reopen on the new anchor.
    if (isModelSelectionPickerMode(judgePickerMode) && mode !== judgePickerMode) {
      closeJudgePicker();
      openJudgePicker(mode);
      return;
    }
    closeJudgePicker();
  } else {
    openJudgePicker(mode);
  }
}

function addJudgeModel(modelId) {
  const normalized = normalizeModelId(modelId);
  if (!normalized) return;
  if (!selectedJudgeModelIds.includes(normalized)) {
    selectedJudgeModelIds.push(normalized);
  }
  renderSelectedJudgeModels();
  renderJudgeDropdown(judgeSearchEl?.value || "");
}

function removeJudgeAt(index) {
  if (index < 0 || index >= selectedJudgeModelIds.length) return;
  selectedJudgeModelIds.splice(index, 1);
  renderSelectedJudgeModels();
  renderJudgeDropdown(judgeSearchEl?.value || "");
}

function clearJudgeModels() {
  selectedJudgeModelIds = [];
  renderSelectedJudgeModels();
  if (isJudgePickerOpen()) {
    renderJudgeDropdown(judgeSearchEl?.value || "");
  }
}

function updateJudgeCount() {
  if (!judgeCountEl) return;
  const count = selectedJudgeModelIds.length;
  const invalid = selectedJudgeModelIds.filter((id) => !isValidModelId(id));
  const requiredMin = getRequiredMinJudges();
  if (invalid.length) {
    judgeCountEl.textContent = `(${count} selected, ${invalid.length} invalid)`;
    return;
  }
  judgeCountEl.textContent = count >= requiredMin ? "" : `(min ${requiredMin})`;
}

function renderSelectedJudgeModels() {
  if (!selectedJudgeModelEl) return;
  selectedJudgeModelEl.innerHTML = "";

  if (!selectedJudgeModelIds.length) {
    const hint = document.createElement("div");
    hint.className = "selected-models-hint muted";
    hint.textContent = "Click + to add judge models";
    selectedJudgeModelEl.appendChild(hint);
    updateJudgeCount();
    updateReconstructionStartButton();
    return;
  }

  for (let index = 0; index < selectedJudgeModelIds.length; index += 1) {
    const modelId = selectedJudgeModelIds[index];
    const invalid = !isValidModelId(modelId);
    const chip = document.createElement("div");
    chip.className = `model-chip${invalid ? " model-chip-invalid" : ""}`;
    const chipLabel = displayNameWithReleaseDateForModel(modelId);
    chip.innerHTML = `
      <span class="model-chip-icon provider-${providerKey(modelId)}">${providerIconLetter(modelId)}</span>
      <span class="model-chip-label" title="${escapeHtml(chipLabel)}">${renderModelChipLabelHtml(modelId)}</span>
      <button type="button" class="model-chip-remove" aria-label="Remove ${escapeHtml(chipLabel)}">×</button>
    `;
    chip.querySelector(".model-chip-remove").addEventListener("click", () => {
      removeJudgeAt(index);
    });
    selectedJudgeModelEl.appendChild(chip);
  }

  const clearBtn = document.createElement("button");
  clearBtn.type = "button";
  clearBtn.className = "clear-models-btn";
  clearBtn.title = "Clear all";
  clearBtn.textContent = "Clear";
  clearBtn.addEventListener("click", () => {
    clearJudgeModels();
  });
  selectedJudgeModelEl.appendChild(clearBtn);

  updateJudgeCount();
  updateReconstructionStartButton();
}

function renderJudgeDropdown(filter = "") {
  if (!judgeDropdownEl) return;
  const query = filter.trim().toLowerCase();
  const models = allModels.filter((model) => {
    if (!query) return true;
    return (
      model.id.toLowerCase().includes(query) ||
      (model.name || "").toLowerCase().includes(query)
    );
  });

  if (!allModels.length) {
    judgeDropdownEl.innerHTML = '<div class="muted loading-models">Loading models…</div>';
    return;
  }
  if (!models.length) {
    judgeDropdownEl.innerHTML = '<div class="muted loading-models">No models match your search.</div>';
    return;
  }

  if (judgePickerCountEl) {
    judgePickerCountEl.textContent = allModels.length ? `${models.length} models` : "";
  }

  const selectionMode = isModelSelectionPickerMode(judgePickerMode);
  const appendRole =
    judgePickerMode === "derive"
      ? "model"
      : selectionMode
        ? getSelectedAppendRole()
        : "judge";
  const benchmarkJudges =
    judgePickerMode === "append" ? new Set(getBenchmarkJudgeModelIds(currentJob)) : new Set();
  const benchmarkIdeaModels =
    judgePickerMode === "append" ? new Set(getBenchmarkIdeaModelIds(currentJob)) : new Set();
  const pendingForRole =
    judgePickerMode === "derive"
      ? appendModelEntries.map((item) => item.modelId)
      : appendModelEntries
          .filter((item) => item.role === appendRole)
          .map((item) => item.modelId);
  const existingForRole =
    judgePickerMode === "append"
      ? new Set([
          ...(appendRole === "judge" ? benchmarkJudges : benchmarkIdeaModels),
          ...pendingForRole,
        ])
      : judgePickerMode === "derive"
        ? new Set(pendingForRole)
        : new Set(selectedJudgeModelIds);
  const selectionCounts =
    selectionMode
      ? pendingForRole.reduce((counts, modelId) => {
          counts.set(modelId, (counts.get(modelId) || 0) + 1);
          return counts;
        }, new Map())
      : selectedJudgeModelIds.reduce((counts, modelId) => {
          counts.set(modelId, (counts.get(modelId) || 0) + 1);
          return counts;
        }, new Map());

  judgeDropdownEl.innerHTML = "";
  for (const model of models) {
    const alreadyApplied =
      judgePickerMode === "append" &&
      (appendRole === "judge" ? benchmarkJudges.has(model.id) : benchmarkIdeaModels.has(model.id));
    const alreadySelected =
      selectionMode && pendingForRole.includes(model.id);
    const alreadyUsed = existingForRole.has(model.id);
    const selectedCount = selectionCounts.get(model.id) || 0;
    const selectedSuffix = selectedCount ? ` · ${selectedCount} selected` : "";
    const statusSuffix = alreadyApplied
      ? appendRole === "judge"
        ? " · already judged"
        : " · already added"
      : alreadySelected
        ? " · selected"
        : "";
    const item = document.createElement("button");
    item.type = "button";
    item.className = "model-dropdown-item";
    item.disabled = selectionMode && alreadyUsed;
    item.innerHTML = `
      <span class="model-chip-icon provider-${providerKey(model.id)}">${providerIconLetter(model.id)}</span>
      <div class="model-dropdown-body">
        <div class="model-dropdown-id">${escapeHtml(model.id)}</div>
        <div class="model-dropdown-name">${escapeHtml(model.name || "")}${selectedSuffix}${statusSuffix}</div>
      </div>
    `;
    item.addEventListener("click", (event) => {
      event.preventDefault();
      event.stopPropagation();
      if (selectionMode) {
        if (alreadyUsed) return;
        addAppendModelEntry(model.id, appendRole === "model" ? "idea" : appendRole);
        return;
      }
      addJudgeModel(model.id);
      closeJudgePicker();
    });
    judgeDropdownEl.appendChild(item);
  }
}

function updateReconstructionStartButton() {
  if (!startBtn || !isReconstructionMode(getSelectedInputMode())) return;
  const judgeIds = getJudgeModelIdsForSubmit();
  const invalidJudges = judgeIds.filter((id) => !isValidModelId(id));
  const modelCount = selectedModelIds.length;
  const invalidModels = selectedModelIds.filter((id) => !isValidModelId(id));
  const requiredMin = getRequiredMinModels();
  startBtn.disabled =
    modelCount < requiredMin ||
    invalidModels.length > 0 ||
    judgeIds.length < getRequiredMinJudges() ||
    invalidJudges.length > 0;
}

async function importSeedPapersCsv(file) {
  if (!file) return;
  const formData = new FormData();
  formData.append("file", file);
  if (uploadStatusEl) {
    uploadStatusEl.classList.remove("hidden");
    uploadStatusEl.textContent = `Importing ${file.name}…`;
  }
  try {
    const response = await fetch("/api/seed-papers/import-csv", {
      method: "POST",
      body: formData,
    });
    if (!response.ok) {
      let detail = await response.text();
      try {
        const parsed = JSON.parse(detail);
        detail = parsed.detail || detail;
      } catch {
        /* keep text */
      }
      throw new Error(detail || `Import failed: ${response.status}`);
    }
    const payload = await response.json();
    const titles = payload.titles || [];
    const addedTitles = [];
    const existingTitles = [];
    const skippedTitles = [];
    for (const title of titles) {
      const query = String(title || "").trim();
      if (!query) continue;
      if (findSeedEntryIndex(query) >= 0) {
        existingTitles.push(query);
        continue;
      }
      if (addSeedTitleFromCsv(query)) {
        addedTitles.push(query);
      } else {
        skippedTitles.push({ title: query, reason: "skipped" });
      }
    }
    if (uploadStatusEl) {
      if (titles.length === 0) {
        setUploadStatus("No titles found in CSV.");
      } else {
        lastCsvImport = {
          filename: payload.filename || file.name,
          csvId: payload.csv_id || "",
          titles: titles.map((title) => String(title || "").trim()).filter(Boolean),
          importedAt: Date.now(),
        };
        persistComposerState();
        setCsvImportStatus(
          renderCsvImportStatus({
            titles,
            addedTitles,
            existingTitles,
            skippedTitles,
          }),
        );
        renderComposerSeedWarning();
      }
    }
  } catch (error) {
    if (uploadStatusEl) {
      uploadStatusEl.textContent = error.message;
    }
    alert(error.message);
  } finally {
    if (paperUploadInputEl) paperUploadInputEl.value = "";
  }
}

function getBenchmarkJudgeModelIds(job) {
  const summary = resolveBenchmarkSummary(job);
  if (summary?.judge_model_ids?.length) {
    return [...summary.judge_model_ids];
  }
  const started = (job?.events || []).find((event) => event.event_type === "run_started");
  return started?.payload?.judge_model_ids || [];
}

function getBenchmarkIdeaModelIds(job) {
  const ids = [];
  const seen = new Set();
  const push = (value) => {
    const normalized = normalizeModelId(value);
    if (!normalized || seen.has(normalized)) return;
    seen.add(normalized);
    ids.push(normalized);
  };
  if (job?.selected_models?.length) {
    job.selected_models.forEach(push);
  }
  const results = job?.results?.length ? job.results : job?.result ? [job.result] : [];
  for (const result of results) {
    Object.values(result?.participants || {}).forEach(push);
    for (const benchmarkCase of result?.benchmark_cases || []) {
      push(benchmarkCase.proposer_model_id);
    }
  }
  if (!ids.length) {
    const started = (job?.events || []).find((event) => event.event_type === "run_started");
    Object.values(started?.payload?.participants || {}).forEach(push);
  }
  return ids;
}

function isAppendJudgeAvailable(job) {
  if (!job?.run_id || isRunActive(job)) return false;
  if (!isReconstructionMode(resolveJobInputMode(job))) return false;
  const results = job.results?.length ? job.results : job.result ? [job.result] : [];
  return results.some((item) => item.benchmark_cases?.length);
}

function updateAppendJudgeButton(job) {
  if (!appendJudgeBtn) return;
  const show = isAppendJudgeAvailable(job);
  appendJudgeBtn.classList.toggle("hidden", !show);
  appendJudgeBtn.disabled = !show || actionInFlight;
  if (!actionInFlight) {
    appendJudgeBtn.textContent = "Add models";
    appendJudgeBtn.classList.remove("is-loading");
  }
}

function resolveJobReconstructionMode(job) {
  const direct = String(job?.reconstruction_mode || "").trim().toLowerCase();
  if (direct === "multi_agent" || direct === "multi-agent") return "multi_agent";
  if (direct === "default") return "default";
  const results = job?.results?.length ? job.results : job?.result ? [job.result] : [];
  for (const item of results) {
    const mode = String(item?.reconstruction_mode || "").trim().toLowerCase();
    if (mode === "multi_agent" || mode === "multi-agent") return "multi_agent";
  }
  const started = (job?.events || []).find((event) => event.event_type === "run_started");
  const fromEvent = String(started?.payload?.reconstruction_mode || "").trim().toLowerCase();
  if (fromEvent === "multi_agent" || fromEvent === "multi-agent") return "multi_agent";
  return "default";
}

function isDeriveMultiAgentAvailable(job) {
  if (!job?.run_id || isRunActive(job)) return false;
  if (!isReconstructionMode(resolveJobInputMode(job))) return false;
  if (resolveJobReconstructionMode(job) !== "default") return false;
  if (job.source_run_id) return false;
  const results = job.results?.length ? job.results : job.result ? [job.result] : [];
  return results.some((item) => item.benchmark_cases?.length || item.reference_context);
}

function updateDeriveMultiAgentButton(job) {
  if (!deriveMultiAgentBtn) return;
  const show = isDeriveMultiAgentAvailable(job);
  deriveMultiAgentBtn.classList.toggle("hidden", !show);
  deriveMultiAgentBtn.disabled = !show || actionInFlight;
  if (!actionInFlight) {
    deriveMultiAgentBtn.textContent = "Derive Multi-agent";
    deriveMultiAgentBtn.classList.remove("is-loading");
  }
}

async function deriveMultiAgentFromRun(job, { models = [] } = {}) {
  if (!job?.run_id || actionInFlight) return;
  const modelIds = [
    ...new Set((models || []).map((id) => normalizeModelId(id)).filter(Boolean)),
  ];
  const required = getDeriveRequiredModelCount();
  if (modelIds.length < required) {
    alert(`Select at least ${required} models for Multi-agent.`);
    return;
  }
  const invalid = modelIds.filter((id) => !isValidModelId(id));
  if (invalid.length) {
    alert(`Invalid model ID(s): ${invalid.join(", ")}`);
    return;
  }

  const confirmed = window.confirm(
    `Start a Multi-agent run with ${modelIds.length} models (shared idea + judge pool, COI recusal), freezing refs from this Default run?`
  );
  if (!confirmed) return;

  closeJudgePicker();
  setActionButtonsDisabled(true);
  if (deriveMultiAgentBtn) {
    deriveMultiAgentBtn.textContent = "Deriving";
    deriveMultiAgentBtn.classList.add("is-loading");
  }
  try {
    const derived = await fetchJson(
      `/api/runs/${encodeURIComponent(job.run_id)}/derive-multi-agent`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          models: modelIds,
          // Same pool for idea generation and judging; pipeline recuses on COI.
          judge_model_ids: modelIds,
        }),
      }
    );
    await loadRuns();
    await selectRun(derived.run_id);
  } catch (error) {
    alert(error?.message || String(error));
  } finally {
    setActionButtonsDisabled(false);
    updateAppendJudgeButton(currentJob);
    updateDeriveMultiAgentButton(currentJob);
  }
}

async function appendModelsToRun(entries) {
  if (!currentJob?.run_id || actionInFlight) return;
  const judgeIds = [];
  const ideaIds = [];
  const seenJudges = new Set();
  const seenIdeas = new Set();
  for (const entry of entries || []) {
    const modelId = normalizeModelId(entry.modelId || entry);
    if (!modelId) continue;
    if (entry.role === "judge") {
      if (seenJudges.has(modelId)) continue;
      seenJudges.add(modelId);
      judgeIds.push(modelId);
    } else {
      if (seenIdeas.has(modelId)) continue;
      seenIdeas.add(modelId);
      ideaIds.push(modelId);
    }
  }
  if (!judgeIds.length && !ideaIds.length) return;

  const existingJudges = new Set(getBenchmarkJudgeModelIds(currentJob));
  const existingIdeas = new Set(getBenchmarkIdeaModelIds(currentJob));
  const toAddJudges = judgeIds.filter((id) => !existingJudges.has(id));
  const toAddIdeas = ideaIds.filter((id) => !existingIdeas.has(id));
  if (!toAddJudges.length && !toAddIdeas.length) {
    alert("All selected models have already been added to this benchmark.");
    return;
  }
  const invalid = [...toAddJudges, ...toAddIdeas].filter((id) => !isValidModelId(id));
  if (invalid.length) {
    alert(`Invalid model ID(s): ${invalid.join(", ")}`);
    return;
  }
  const ideaJudgeIds = [
    ...new Set([...activeBenchmarkJudgeModelIds(currentJob), ...toAddJudges]),
  ];
  if (toAddIdeas.length && !ideaJudgeIds.length) {
    alert(
      "Include at least one judge model in the benchmark results before adding idea models.",
    );
    return;
  }

  closeJudgePicker();
  setActionButtonsDisabled(true);
  const total = toAddJudges.length + toAddIdeas.length;
  const loadingLabel = total === 1 ? "Adding model…" : `Adding ${total} models…`;
  if (appendJudgeBtn) {
    appendJudgeBtn.textContent = loadingLabel;
    appendJudgeBtn.classList.add("is-loading");
  }
  try {
    await fetchJson(`/api/runs/${encodeURIComponent(currentJob.run_id)}/append-models`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        judge_model_ids: toAddJudges,
        idea_model_ids: toAddIdeas,
        idea_judge_model_ids: toAddIdeas.length ? ideaJudgeIds : null,
      }),
    });
    await loadRuns();
    await selectRun(currentJob.run_id);
    if (!eventSource) connectEventStream(currentJob.run_id);
  } catch (error) {
    alert(error.message);
  } finally {
    setActionButtonsDisabled(false);
    updateAppendJudgeButton(currentJob);
    updateDeriveMultiAgentButton(currentJob);
    updateRerunButton(currentJob);
    updateAppendJudgeButton(currentJob);
    updateDeriveMultiAgentButton(currentJob);
    updateDuplicateButton(currentJob);
    updateStopButton(currentJob);
  }
}

function renderModelDropdown(filter = "") {
  const query = filter.trim().toLowerCase();
  const models = allModels.filter((model) => {
    if (!query) return true;
    return (
      model.id.toLowerCase().includes(query) ||
      (model.name || "").toLowerCase().includes(query)
    );
  });

  const selectionCounts = selectedModelIds.reduce((counts, modelId) => {
    counts.set(modelId, (counts.get(modelId) || 0) + 1);
    return counts;
  }, new Map());

  if (modelPickerCountEl) {
    modelPickerCountEl.textContent = allModels.length ? `${models.length} models` : "";
  }

  if (!allModels.length) {
    modelDropdownEl.innerHTML = '<div class="muted loading-models">Loading models…</div>';
    return;
  }

  if (!models.length) {
    modelDropdownEl.innerHTML = '<div class="muted loading-models">No models match your search.</div>';
    return;
  }

  modelDropdownEl.innerHTML = "";
  for (const model of models) {
    const selectedCount = selectionCounts.get(model.id) || 0;
    const selectedSuffix = selectedCount
      ? ` · ${selectedCount} selected`
      : "";
    const item = document.createElement("button");
    item.type = "button";
    item.className = "model-dropdown-item";
    item.innerHTML = `
      <span class="model-chip-icon provider-${providerKey(model.id)}">${providerIconLetter(model.id)}</span>
      <div class="model-dropdown-body">
        <div class="model-dropdown-id">${escapeHtml(model.id)}</div>
        <div class="model-dropdown-name">${escapeHtml(model.name || "")}${selectedSuffix}</div>
      </div>
    `;
    item.addEventListener("click", () => {
      addModel(model.id);
    });
    modelDropdownEl.appendChild(item);
  }
}

/** Deduplicate Best Models / default model id lists from /api/config. */
function normalizeBestModelIds(modelIds) {
  const seen = new Set();
  const normalized = [];
  for (const raw of modelIds || []) {
    const id = normalizeModelId(raw);
    if (!id || seen.has(id)) continue;
    seen.add(id);
    normalized.push(id);
  }
  return normalized;
}

function applyBestReconstructionModels() {
  selectedModelIds = normalizeBestModelIds(bestReconstructionModels);
  renderSelectedModels();
  if (isModelPickerOpen()) {
    renderModelDropdown(modelSearchEl.value);
  }
}

function applyBestJudgeModels() {
  selectedJudgeModelIds = normalizeBestModelIds(bestReconstructionModels);
  renderSelectedJudgeModels();
  if (isJudgePickerOpen()) {
    renderJudgeDropdown(judgeSearchEl?.value || "");
  }
}

async function loadConfig() {
  const config = await fetchJson("/api/config");
  defaultModels = config.default_models || [];
  generationBestModels = normalizeBestModelIds(
    config.generation_best_models?.length
      ? config.generation_best_models
      : defaultModels,
  );
  defaultPerModelBudgetUsd = Number(config.default_per_model_budget_usd ?? 1) || 1;
  if (perModelBudgetInputEl && (perModelBudgetInputEl.value === "" || perModelBudgetInputEl.value === "1")) {
    perModelBudgetInputEl.value = String(defaultPerModelBudgetUsd);
  }
  defaultReconstructionModels = config.reconstruction_default_models?.length
    ? config.reconstruction_default_models
    : defaultModels.slice(0, 1);
  bestReconstructionModels = normalizeBestModelIds(
    config.reconstruction_best_models?.length
      ? config.reconstruction_best_models
      : defaultModels,
  );
  defaultJudgeModel = config.reconstruction_judge_model || "";
  minModels = config.min_models || 4;
  minReconstructionModels = config.reconstruction_min_models || 1;
  hindsightGroundTruthDays = config.hindsight_ground_truth_days || 30;
  const reconstructionMode = isReconstructionMode(getSelectedInputMode());
  if (!selectedModelIds.length) {
    selectedModelIds = reconstructionMode
      ? [...defaultReconstructionModels]
      : [...defaultModels];
  }
  if (!selectedJudgeModelIds.length && defaultJudgeModel) {
    selectedJudgeModelIds = [defaultJudgeModel];
  }
  lastInputMode = reconstructionMode ? "reconstruction" : "generation";
  renderSelectedModels();
  renderSelectedJudgeModels();
}

async function loadOpenRouterModels() {
  if (isModelPickerOpen()) {
    renderModelDropdown(modelSearchEl?.value || "");
  }
  try {
    const response = await fetchJson("/api/openrouter/models");
    allModels = response.models || [];
    selectedModelIds = selectedModelIds.map(normalizeModelId).filter(Boolean);
    renderSelectedModels();
    if (isModelPickerOpen()) {
      renderModelDropdown(modelSearchEl?.value || "");
    }
    if (isJudgePickerOpen()) {
      renderJudgeDropdown(judgeSearchEl?.value || "");
    }
    renderSelectedJudgeModels();
  } catch (error) {
    if (isModelPickerOpen()) {
      modelDropdownEl.innerHTML = `<div class="muted loading-models">Could not load OpenRouter models: ${escapeHtml(error.message)}</div>`;
    }
    console.error(error);
  }
}

async function deleteRun(runId, seedTitle) {
  if (actionInFlight) return;
  const label = seedTitle || runId;
  if (!window.confirm(`Delete this run?\n\n${label}\n\nThis cannot be undone.`)) {
    return;
  }

  actionInFlight = true;
  try {
    const response = await fetch(`/api/runs/${encodeURIComponent(runId)}`, {
      method: "DELETE",
    });
    if (!response.ok) {
      let detail = await response.text();
      try {
        const parsed = JSON.parse(detail);
        detail = parsed.detail || detail;
      } catch {
        /* keep text */
      }
      throw new Error(detail || `Request failed: ${response.status}`);
    }

    jobCache.delete(runId);
    await removeRunFromHistoryPrefs(runId);

    if (selectedRunId === runId) {
      if (eventSource) {
        eventSource.close();
        eventSource = null;
      }
      showSetupView();
    } else {
      await loadRuns();
    }
  } catch (error) {
    alert(error.message);
  } finally {
    actionInFlight = false;
  }
}

function loadRunFavoritesFromLocalStorage() {
  try {
    const raw = localStorage.getItem(RUN_FAVORITES_STORAGE_KEY);
    if (!raw) return new Set();
    const parsed = JSON.parse(raw);
    return new Set(Array.isArray(parsed) ? parsed : []);
  } catch {
    return new Set();
  }
}

function loadRunFavorites() {
  return runFavoritesCache;
}

async function persistRunFavorites(favorites) {
  const next = favorites instanceof Set ? favorites : new Set(favorites);
  runFavoritesCache = next;
  const data = await fetchJson("/api/preferences/run-favorites", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ favorites: [...next] }),
  });
  runFavoritesCache = new Set(data.favorites || []);
}

async function ensureRunFavoritesLoaded() {
  if (runFavoritesLoaded) return;
  let serverFavorites = new Set();
  try {
    const data = await fetchJson("/api/preferences/run-favorites");
    serverFavorites = new Set(data.favorites || []);
  } catch (error) {
    console.warn("Could not load run favorites from server:", error);
    runFavoritesCache = loadRunFavoritesFromLocalStorage();
    runFavoritesLoaded = true;
    return;
  }

  const localFavorites = loadRunFavoritesFromLocalStorage();
  if (localFavorites.size > 0) {
    const merged = new Set([...serverFavorites, ...localFavorites]);
    if (merged.size !== serverFavorites.size) {
      try {
        await persistRunFavorites(merged);
      } catch (error) {
        console.warn("Could not migrate local run favorites to server:", error);
        runFavoritesCache = merged;
        runFavoritesLoaded = true;
        return;
      }
    } else {
      runFavoritesCache = serverFavorites;
    }
    try {
      localStorage.removeItem(RUN_FAVORITES_STORAGE_KEY);
    } catch {
      // Ignore storage failures.
    }
  } else {
    runFavoritesCache = serverFavorites;
  }
  runFavoritesLoaded = true;
}

function getRunCreatedAtTime(runId, runMap = runSummariesById) {
  const run = runMap.get(runId);
  return run ? new Date(run.created_at).getTime() : 0;
}

function sortRunIdsByCreatedAt(runIds, runMap = runSummariesById) {
  return [...runIds].sort(
    (a, b) => getRunCreatedAtTime(b, runMap) - getRunCreatedAtTime(a, runMap),
  );
}

function getRunDisplayOrderFromDom() {
  return [...runListEl.querySelectorAll(".run-item")]
    .map((item) => item.dataset.runId)
    .filter(Boolean);
}

function applyRunListOrder(orderedIds) {
  for (const id of orderedIds) {
    const item = runListEl.querySelector(`.run-item[data-run-id="${CSS.escape(id)}"]`);
    if (item) runListEl.appendChild(item);
  }
}

function reorderRunListByTime(favorites = loadRunFavorites()) {
  const favoriteSet = favorites instanceof Set ? favorites : new Set(favorites);
  const allIds = getRunDisplayOrderFromDom();
  const favoriteIds = sortRunIdsByCreatedAt(allIds.filter((id) => favoriteSet.has(id)));
  const nonFavoriteIds = sortRunIdsByCreatedAt(allIds.filter((id) => !favoriteSet.has(id)));
  applyRunListOrder([...favoriteIds, ...nonFavoriteIds]);
}

function favoritizeRunInList(runId) {
  const favorites = new Set(loadRunFavorites());
  favorites.add(runId);
  reorderRunListByTime(favorites);
}

function unfavoritizeRunInList(runId) {
  reorderRunListByTime(loadRunFavorites());
}

async function removeRunFromHistoryPrefs(runId) {
  const favorites = new Set(loadRunFavorites());
  if (favorites.delete(runId)) {
    try {
      await persistRunFavorites(favorites);
    } catch (error) {
      console.warn("Could not update run favorites after delete:", error);
      runFavoritesCache = favorites;
    }
  }
}

function sortRunsForDisplay(runs) {
  const runMap = new Map(runs.map((run) => [run.run_id, run]));
  const favorites = new Set(loadRunFavorites());
  const favoriteIds = sortRunIdsByCreatedAt(
    runs.filter((run) => favorites.has(run.run_id)).map((run) => run.run_id),
    runMap,
  );
  const nonFavoriteIds = sortRunIdsByCreatedAt(
    runs.filter((run) => !favorites.has(run.run_id)).map((run) => run.run_id),
    runMap,
  );
  return [...favoriteIds, ...nonFavoriteIds]
    .map((id) => runMap.get(id))
    .filter(Boolean);
}

function runStarIconHtml(favorited) {
  const fill = favorited ? "#f59e0b" : "none";
  const stroke = favorited ? "#f59e0b" : "currentColor";
  return `
    <svg viewBox="0 0 24 24" fill="${fill}" stroke="${stroke}" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
      <polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2"></polygon>
    </svg>
  `;
}

function runBiasStatusClass(run) {
  if (run.judge_position_bias === true) return " run-item--bias-warning";
  if (run.judge_position_bias === false) return " run-item--bias-clean";
  return "";
}

function runBiasStatusTitle(run) {
  if (run.judge_position_bias === true) {
    return "Judge position bias detected in Swiss tournament";
  }
  if (run.judge_position_bias === false) {
    return "No judge position bias detected in Swiss tournament";
  }
  return "";
}

function renderRunListItem(run, favorites) {
  const item = document.createElement("li");
  const active = isRunActive(run);
  const favorited = favorites.has(run.run_id);
  const biasClass = runBiasStatusClass(run);
  const biasTitle = runBiasStatusTitle(run);
  item.className = `run-item${run.run_id === selectedRunId ? " active" : ""}${favorited ? " favorited" : ""}${biasClass}`;
  item.dataset.runId = run.run_id;
  if (biasTitle) {
    item.title = biasTitle;
  }
  item.innerHTML = `
    <div class="run-item-controls">
      <button
        type="button"
        class="run-item-star${favorited ? " active" : ""}"
        aria-label="${favorited ? "Remove from favorites" : "Add to favorites"}"
        title="${favorited ? "Remove from favorites" : "Add to favorites"}"
      >${runStarIconHtml(favorited)}</button>
    </div>
    <div class="run-item-body">
      <div class="run-item-title">${escapeHtml(seedLabel(run))}</div>
      <div class="run-item-meta">
        <span class="run-item-mode run-item-mode--${resolveRunInputMode(run)}" title="${escapeHtml(formatRunHistoryPath(run))}">${escapeHtml(formatRunHistoryPath(run))}</span>
        · ${escapeHtml(run.status)} · ${formatTime(run.created_at)}
      </div>
    </div>
    <button
      type="button"
      class="run-item-delete"
      aria-label="Delete run"
      title="${active ? "Stop the run before deleting" : "Delete run"}"
      ${active ? "disabled" : ""}
    >×</button>
  `;
  item.querySelector(".run-item-body").addEventListener("click", () => selectRun(run.run_id));
  item.querySelector(".run-item-star").addEventListener("click", (event) => {
    event.stopPropagation();
    void toggleRunFavorite(run.run_id);
  });
  item.querySelector(".run-item-delete").addEventListener("click", (event) => {
    event.stopPropagation();
    deleteRun(run.run_id, seedLabel(run));
  });
  return item;
}

async function toggleRunFavorite(runId) {
  const favorites = new Set(loadRunFavorites());
  const wasFavorited = favorites.has(runId);
  if (wasFavorited) {
    favorites.delete(runId);
    runFavoritesCache = favorites;
    unfavoritizeRunInList(runId);
  } else {
    favoritizeRunInList(runId);
    favorites.add(runId);
    runFavoritesCache = favorites;
  }
  const item = runListEl.querySelector(`.run-item[data-run-id="${CSS.escape(runId)}"]`);
  const favorited = favorites.has(runId);
  if (item) {
    item.classList.toggle("favorited", favorited);
    const starBtn = item.querySelector(".run-item-star");
    starBtn.classList.toggle("active", favorited);
    starBtn.innerHTML = runStarIconHtml(favorited);
    starBtn.title = favorited ? "Remove from favorites" : "Add to favorites";
    starBtn.setAttribute("aria-label", starBtn.title);
  }
  try {
    await persistRunFavorites(favorites);
  } catch (error) {
    alert(error.message);
    await ensureRunFavoritesLoaded();
    await loadRuns();
  }
}

async function loadRuns() {
  await ensureRunFavoritesLoaded();
  const runs = await fetchJson("/api/runs");
  runSummariesById = new Map(runs.map((run) => [run.run_id, run]));
  for (const run of runs) {
    const cached = jobCache.get(run.run_id);
    if (!cached) continue;
    cacheJob({
      ...cached,
      status: run.status,
      progress_message: run.progress_message,
      continuable: run.continuable,
      retryable_failed_seeds: run.retryable_failed_seeds || [],
      updated_at: run.updated_at,
      completed_at: run.completed_at,
    });
    if (selectedRunId === run.run_id && currentJob?.run_id === run.run_id) {
      currentJob = jobCache.get(run.run_id) || currentJob;
      applyRunStatusBadge(currentJob);
      if (mainSubtitleEl && isRunActive(currentJob)) {
        mainSubtitleEl.textContent = currentJob.progress_message || "Run in progress…";
        mainSubtitleEl.classList.remove("hidden");
      }
      updateContinueButton(currentJob);
      updateStopButton(currentJob);
      if (isRunActive(currentJob)) {
        renderResult(currentJob);
      }
    }
  }
  runListEl.innerHTML = "";
  if (!runs.length) {
    runListEl.innerHTML = '<li class="muted" style="padding:8px 12px;">No runs yet.</li>';
    return;
  }
  const favorites = loadRunFavorites();
  for (const run of sortRunsForDisplay(runs)) {
    runListEl.appendChild(renderRunListItem(run, favorites));
  }
}

function stepIconClass(eventType) {
  if (eventType === "run_started") return "start";
  if (eventType === "run_continued") return "start";
  if (eventType === "seed_precheck_started" || eventType === "seed_precheck_checked") return "review";
  if (eventType === "seed_precheck_completed" || eventType === "seed_resolve_completed") return "done";
  if (eventType === "seed_precheck_failed") return "error";
  if (eventType === "seed_resolve_started" || eventType === "seed_resolve_progress") return "review";
  if (eventType === "idea_generated") return "idea";
  if (eventType === "review_round") return "review";
  if (eventType === "reviewer_report") return "review";
  if (eventType === "gate_ballot") return "session";
  if (eventType === "defense_round") return "defense";
  if (eventType === "session_completed") return "session";
  if (eventType === "tournament_started") return "tournament";
  if (eventType === "tournament_match") return "tournament";
  if (eventType === "tournament_round_completed") return "tournament";
  if (eventType === "tournament_bye") return "tournament";
  if (eventType === "run_completed") return "done";
  if (eventType === "run_failed") return "error";
  if (eventType === "run_cancelled") return "error";
  return "";
}

function stepIcon(eventType) {
  const icons = {
    run_started: "📄",
    run_continued: "▶",
    seed_precheck_started: "🔎",
    seed_precheck_checked: "🔎",
    seed_precheck_completed: "✅",
    seed_precheck_failed: "⚠",
    seed_resolve_started: "📚",
    seed_resolve_progress: "📚",
    seed_resolve_completed: "📚",
    references_resolved: "📚",
    ground_truth_extracted: "🎯",
    hypotheses_generated: "🧪",
    reconstruction_judged: "⚖",
    benchmark_completed: "📊",
    idea_generated: "💡",
    review_round: "🔍",
    reviewer_report: "🔍",
    gate_ballot: "🗳",
    defense_round: "🛡",
    session_completed: "✓",
    tournament_started: "🏆",
    tournament_match: "⚔",
    tournament_round_completed: "📊",
    tournament_bye: "⏭",
    run_completed: "🏁",
    run_failed: "✕",
    run_cancelled: "⏹",
  };
  return icons[eventType] || "•";
}

function formatStep(event) {
  const payload = event.payload || {};
  const type = event.event_type;

  if (type === "run_started") {
    if (isReconstructionMode(payload.input_mode)) {
      const count = payload.seed_paper_count || payload.seed_papers?.length || 1;
      const judges = (payload.judge_model_ids || []).join(", ");
      return {
        title: "Reconstruction benchmark started",
        detail: `${count} seed paper(s) · ${Object.keys(payload.participants || {}).length} models${judges ? ` · judge: ${judges}` : ""}`,
        models: Object.entries(payload.participants || {}).map(([slot, modelId]) => ({ slot, modelId })),
      };
    }
    return {
      title: "Seed paper loaded",
      detail: payload.seed_paper_title || payload.seed_paper_id || "",
      models: Object.entries(payload.participants || {}).map(([slot, modelId]) => ({ slot, modelId })),
    };
  }
  if (type === "seed_precheck_started") {
    return {
      title: "Seed precheck started",
      detail: payload.resumed
        ? `Resuming at ${payload.checked || 0}/${payload.total || 0}`
        : `Checking ${payload.total || 0} seed paper(s)`,
    };
  }
  if (type === "seed_precheck_checked") {
    return {
      title: "Prechecking seeds",
      detail: `${payload.checked || 0}/${payload.total || 0} · ${payload.title || payload.seed_ref || ""}`,
    };
  }
  if (type === "seed_precheck_completed") {
    return {
      title: "Seed precheck passed",
      detail: `${payload.ready_count || 0}/${payload.total || 0} ready (≥ ${Math.round((payload.min_ready_ratio || 0.7) * 100)}%)`,
    };
  }
  if (type === "seed_precheck_failed") {
    return {
      title: "Seed precheck failed",
      detail: `${payload.ready_count || 0}/${payload.total || 0} ready`,
    };
  }
  if (type === "seed_resolve_started") {
    return {
      title: "Resolving paper titles",
      detail: payload.resumed
        ? `Resuming at ${payload.resolved || 0}/${payload.total || 0}`
        : `${payload.total || 0} paper(s)`,
    };
  }
  if (type === "seed_resolve_progress") {
    return {
      title: "Resolving papers",
      detail: `${payload.resolved || 0}/${payload.total || 0} · ${payload.title || payload.seed_ref || ""}`,
    };
  }
  if (type === "seed_resolve_completed") {
    return {
      title: "Paper titles resolved",
      detail: `${payload.total || 0} seed paper(s)`,
    };
  }
  if (type === "references_resolved") {
    const cutoff = payload.step_a_cutoff || "—";
    const unresolved = payload.unresolved_count || 0;
    return {
      title: "References resolved",
      detail: `${payload.resolved_count || 0}/${payload.reference_count || 0} resolved · ${payload.step_a_visible_count || 0} visible before ${cutoff}${unresolved ? ` · ${unresolved} unresolved` : ""}`,
      referenceResolution: payload,
    };
  }
  if (type === "ground_truth_extracted") {
    const title = payload.seed_paper_title || payload.seed_paper_id || "Seed paper";
    return {
      title: "Ground truth extracted",
      detail: title,
      groundTruth: payload.ground_truth,
    };
  }
  if (type === "reconstruction_judged") {
    const benchmarkCase = {
      proposer: payload.proposer,
      proposer_model_id: payload.proposer_model_id,
      reconstruction: payload.reconstruction,
      verdicts: [
        {
          judge_slot: payload.judge_slot,
          judge_model_id: payload.judge_model_id,
          verdict: payload.verdict,
          matched_hypothesis_id: payload.matched_hypothesis_id,
          hypothesis_verdicts: payload.hypothesis_verdicts || [],
        },
      ],
    };
    const computed = computeCaseMatchFromVerdicts(benchmarkCase);
    const matchLabel = benchmarkCaseMatchLabel(benchmarkCase);
    return {
      title: "Reconstruction judged",
      models: [
        {
          slot: payload.proposer || "proposer",
          modelId: payload.proposer_model_id || payload.proposer || "",
        },
        {
          slot: payload.judge_slot || "judge",
          modelId: payload.judge_model_id || "",
        },
      ],
      detail: `Match rate: ${matchLabel}`,
      benchmarkCase: {
        ...benchmarkCase,
        match_rate: computed.match_rate,
        match_count: computed.match_count,
      },
    };
  }
  if (type === "benchmark_completed") {
    return {
      title: "Benchmark completed",
      detail: `${payload.total_papers || 0} papers · ${payload.total_cases || 0} evaluations`,
      benchmarkSummary: payload,
    };
  }
  if (type === "hypotheses_generated") {
    const count = payload.hypothesis_count || payload.hypotheses?.length || 0;
    const proxyTitle = payload.selected_proxy?.title || "";
    return {
      title: "Hypotheses generated",
      model: payload.proposer,
      detail: proxyTitle
        ? `${count} hypotheses · proxy: ${proxyTitle}`
        : `${count} reference-grounded hypotheses`,
      hypotheses: payload.hypotheses || [],
      selectedProxy: payload.selected_proxy,
      selectionRationale: payload.selection_rationale,
    };
  }
  if (type === "seed_paper_failed") {
    return {
      title: "Seed paper failed",
      detail: payload.error || "Could not prepare seed paper",
      statusClass: "fail",
    };
  }
  if (type === "run_continued") {
    if (payload.remaining_papers != null) {
      const retryingFailed = Number(payload.completed_papers || 0) > 0;
      return {
        title: retryingFailed ? "Retrying failed papers" : "Resuming benchmark",
        detail: `${payload.completed_papers || 0} completed · ${payload.remaining_papers} remaining`,
      };
    }
    const partial = payload.partial_session;
    const completed = payload.completed_sessions || 0;
    return {
      title: "Resuming pipeline",
      detail: partial
        ? `Continuing from [${partial}] (${completed} session(s) already done)`
        : `Continuing with ${completed} completed session(s)`,
    };
  }
  if (type === "pipeline_progress") {
    return {
      title: "In progress",
      detail: payload.message || event.step || "Working…",
      model: payload.proposer,
    };
  }
  if (type === "idea_generated") {
    return {
      title: "Idea generated",
      model: payload.proposer,
      modelId: payload.proposer_model,
      detail: payload.idea?.title || "",
      idea: payload.idea,
    };
  }
  if (type === "reviewer_report") {
    return {
      title: `Reviewer report (${payload.completed_count || "?"}/${payload.total_reviewers || "?"})`,
      model: payload.reviewer,
      detail: `Round ${payload.round || "?"} review from ${payload.reviewer || "reviewer"}`,
      report: payload.report,
    };
  }
  if (type === "review_round") {
    const reviewers = payload.reviewers || (payload.reports || []).map((r) => r.reviewer);
    const count = payload.report_count || payload.reports?.length || reviewers.length;
    return {
      title: `Review round ${payload.round || "?"} complete`,
      model: payload.proposer,
      detail: `All ${count} reviewer reports collected (${reviewers.join(", ")})`,
      reports: payload.reports || [],
    };
  }
  if (type === "defense_round") {
    return {
      title: `Defense round ${payload.round || "?"}`,
      model: payload.proposer,
      detail: payload.defense?.revised_idea
        ? "Idea revised after critique"
        : "Defended without revision",
      defense: payload.defense,
      idea: payload.defense?.revised_idea,
    };
  }
  if (type === "gate_ballot") {
    return {
      title: `Gate vote (${payload.completed_count || "?"}/${payload.total_reviewers || "?"})`,
      model: payload.reviewer,
      ballot: payload.ballot,
    };
  }
  if (type === "session_completed") {
    return {
      title: payload.passed_gate ? "Session passed gate" : "Session rejected",
      model: payload.proposer,
      detail: payload.final_idea?.title || "",
      session: payload,
    };
  }
  if (type === "hindsight_scored") {
    const score = Number(payload.score || 0).toFixed(3);
    return {
      title: "HindSight scored",
      model: payload.proposer,
      detail: `Score ${score} · ${payload.match_count || 0} future match(es)`,
      hindsight: payload,
    };
  }
  if (type === "tournament_started") {
    const meta = tournamentMetaFromStartedPayload(payload);
    return {
      title: "Tournament started",
      detail: formatTournamentSubtitle(meta),
      tournament: payload,
    };
  }
  if (type === "tournament_match") {
    const match = payload.match || {};
    const sidA = match.candidate_a_session_id;
    const sidB = match.candidate_b_session_id;
    const proposerA = proposerForSessionId(sidA);
    const proposerB = proposerForSessionId(sidB);
    const roundNum = (match.round_index ?? Number(payload.round) + 1) || 1;
    return {
      title: `Round ${roundNum}: ${proposerA} 🆚 ${proposerB}`,
      tournamentMatch: match,
    };
  }
  if (type === "tournament_round_completed") {
    return {
      title: `Swiss round ${payload.round} standings`,
      tournamentStandings: payload.standings || [],
    };
  }
  if (type === "tournament_bye") {
    return {
      title: `Swiss round ${payload.round} bye`,
      detail: `${resolveTournamentProposerLabel(payload.proposer || "?")} received a bye · score: ${payload.score ?? 0}`,
    };
  }
  if (type === "run_completed") {
    return {
      title: "Pipeline completed",
      detail: "All sessions and tournament finished",
    };
  }
  if (type === "run_failed") {
    return {
      title: "Run failed",
      detail: payload.error || "Unknown error",
    };
  }
  if (type === "run_cancelled") {
    return {
      title: "Run cancelled",
      detail: payload.error || "Run stopped by user",
    };
  }
  return {
    title: type.replace(/_/g, " "),
    detail: event.step || JSON.stringify(payload).slice(0, 160),
  };
}

function buildStepContentHtml(event, info, { runId = selectedRunId } = {}) {
  let html = "";
  const hasStructuredContent =
    info.session ||
    info.tournament ||
    info.tournamentMatch ||
    info.tournamentStandings ||
    info.referenceResolution ||
    info.hypotheses?.length ||
    info.groundTruth ||
    info.benchmarkCase ||
    info.benchmarkSummary;
  if (!hasStructuredContent) {
    html = `<div class="step-detail">${escapeHtml(info.detail || "")}</div>`;
  }

  if (info.referenceResolution) {
    html += renderReferenceResolutionHtml(info.referenceResolution, runId);
  }
  if (info.hypotheses?.length) {
    const proxyTitle = info.selectedProxy?.title || "";
    html += info.hypotheses
      .map((idea, index) =>
        renderPlausibleIdeaHtml(idea, `Hypothesis ${index + 1}`, {
          open: false,
          highlight: Boolean(proxyTitle && idea.title === proxyTitle),
          runId,
        }),
      )
      .join("");
    if (info.selectedProxy) {
      html += `<div class="step-detail muted">Selected proxy for Step B: <strong>${escapeHtml(info.selectedProxy.title || "—")}</strong>${info.selectionRationale ? ` · ${escapeHtml(info.selectionRationale)}` : ""}</div>`;
    }
  } else if (info.selectedProxy) {
    html += renderPlausibleIdeaHtml(info.selectedProxy, "Selected proxy", {
      open: true,
      highlight: true,
      runId,
    });
    if (info.selectionRationale) {
      html += `<div class="step-detail muted">${escapeHtml(info.selectionRationale)}</div>`;
    }
  }
  if (info.groundTruth) {
    html += renderIdeaHtml(info.groundTruth, "Ground-truth research idea");
  }
  if (info.benchmarkCase) {
    const judgeModelIds = info.benchmarkSummary?.judge_model_ids || resolveStreamJudgeModelIds();
    html += renderBenchmarkCaseHtml(info.benchmarkCase, {
      runId,
      judgeModelIds,
      aggregateBenchmarkCase: info.mergedBenchmarkCase || info.benchmarkCase,
    });
  }
  if (info.benchmarkSummary) {
    html += renderBenchmarkLeaderboardHtml(info.benchmarkSummary);
  }

  if (info.idea) {
    html += renderIdeaHtml(info.idea, "Full idea");
  }
  if (info.report) {
    html += renderReviewReportHtml(info.report);
  }
  if (info.reports?.length) {
    html += info.reports.map((report) => renderReviewReportHtml(report)).join("");
  }
  if (info.defense) {
    const defenseBody = `
      ${info.defense.accepted_critiques?.length ? `<div><strong>Accepted critiques</strong>${renderListItems(info.defense.accepted_critiques)}</div>` : ""}
      ${info.defense.rebuttals?.length ? `<div><strong>Rebuttals</strong>${renderListItems(info.defense.rebuttals)}</div>` : ""}
    `;
    html += renderCollapsible("Defense details", defenseBody, { open: false });
  }
  if (info.ballot) {
    html += renderGateBallotHtml(info.ballot);
  }
  if (info.session) {
    const session = info.session;
    html += `
      <div class="session-outcome ${session.passed_gate ? "passed" : "rejected"}">
        ${session.passed_gate ? "Passed novelty and feasibility gates." : `Rejected: ${escapeHtml(session.rejected_reason || "Did not pass gate votes")}`}
        ${session.aggregate_importance ? ` · Importance: ${escapeHtml(session.aggregate_importance)}` : ""}
      </div>
    `;
    if (session.final_idea) {
      html += renderFinalIdeaHtml(session.final_idea, "Final idea");
    }
    if (session.gate_ballots?.length && info.includeGateBallots !== false) {
      html += renderCollapsible(
        `Gate ballots (${session.gate_ballots.length})`,
        session.gate_ballots.map((ballot) => renderGateBallotHtml(ballot)).join(""),
        { open: true }
      );
    }
    const roundsCount = session.rounds_count ?? session.rounds?.length ?? 0;
    if (roundsCount > 0 && session.session_id) {
      html += renderLazySessionRoundsCollapsible({
        sessionId: session.session_id,
        runId,
        roundsCount,
      });
    }
  }
  if (info.tournament) {
    const meta = tournamentMetaFromStartedPayload(info.tournament);
    html += renderTournamentStartedHtml(info.tournament, meta);
  }
  if (info.tournamentMatch) {
    html += renderTournamentMatchHtml(info.tournamentMatch);
  }
  if (info.tournamentStandings) {
    const enriched = enrichStandingsWithDebiasScore(
      info.tournamentStandings,
      currentJob?.events || [],
      event.payload?.round,
    );
    html += renderTournamentStandingsHtml(enriched);
  }

  return html;
}

function isReconstructionSessionEvent(eventType) {
  return eventType === "hypotheses_generated";
}

function isSessionScopedEvent(eventType) {
  return (
    eventType === "idea_generated" ||
    eventType === "reviewer_report" ||
    eventType === "review_round" ||
    eventType === "defense_round" ||
    eventType === "gate_ballot" ||
    eventType === "session_completed" ||
    isReconstructionSessionEvent(eventType)
  );
}

function getSessionProposer(event) {
  if (!isSessionScopedEvent(event.event_type)) return null;
  return event.payload?.proposer || null;
}

function isTournamentScopedEvent(eventType) {
  return (
    eventType === "tournament_started" ||
    eventType === "tournament_match" ||
    eventType === "tournament_round_completed" ||
    eventType === "tournament_bye"
  );
}

const TOURNAMENT_STREAM_EVENT_TYPES = new Set([
  "tournament_started",
  "tournament_match",
  "tournament_round_completed",
  "tournament_bye",
]);

const REFERENCE_STEP_A_EVENT_TYPES = new Set(["references_resolved"]);

function lastEventIndex(events, eventType) {
  for (let index = events.length - 1; index >= 0; index -= 1) {
    if (events[index]?.event_type === eventType) {
      return index;
    }
  }
  return -1;
}

function dedupeResumedStreamEvents(events) {
  if (!events?.length) return [];

  const resumeIdx = lastEventIndex(events, "run_continued");
  if (resumeIdx >= 0) {
    return events.filter((event, index) => {
      if (index >= resumeIdx) return true;
      if (TOURNAMENT_STREAM_EVENT_TYPES.has(event.event_type)) return false;
      if (event.event_type === "hindsight_scored") return false;
      return true;
    });
  }

  // Multi-agent emits one Swiss tournament per hypothesis slot (often in parallel).
  // Do not collapse those blocks — that drops session→proposer maps and shows UUIDs.
  if (isMultiAgentReconstructionEventStream(events)) {
    return events;
  }

  const tournamentStarts = events
    .map((event, index) => (event.event_type === "tournament_started" ? index : -1))
    .filter((index) => index >= 0);
  if (tournamentStarts.length <= 1) {
    return events;
  }

  const keepFrom = tournamentStarts[tournamentStarts.length - 1];
  return events.filter((event, index) => {
    if (event.event_type === "hindsight_scored" && index < keepFrom) return false;
    if (!TOURNAMENT_STREAM_EVENT_TYPES.has(event.event_type)) return true;
    return index >= keepFrom;
  });
}

function resetStreamPhaseGroups() {
  if (!streamLogEl) return;
  streamLogEl
    .querySelectorAll(".tournament-group, .hindsight-group, .step-a-group, .paper-batch-group")
    .forEach((element) => {
      element.remove();
    });
  activeTournamentGroup = null;
  activeHindsightGroup = null;
  activeStepAGroup = null;
  activePaperBatchGroup = null;
  activePaperBatchKey = null;
  hindsightScoreMap.clear();
}

function clearGlobalPipelineProgress() {
  activeGlobalPipelineProgress?.remove();
  activeGlobalPipelineProgress = null;
}

function clearProposerPipelineProgress(proposer) {
  if (!proposer) return;
  activeProposerPipelineProgress.get(proposer)?.remove();
  activeProposerPipelineProgress.delete(proposer);
}

function clearAllPipelineProgress() {
  clearGlobalPipelineProgress();
  for (const element of activeProposerPipelineProgress.values()) {
    element.remove();
  }
  activeProposerPipelineProgress.clear();
}

function isPipelineProgressSuperseded(event, eventIndex, events) {
  const proposer = event.payload?.proposer;
  for (let index = eventIndex + 1; index < events.length; index += 1) {
    const later = events[index];
    if (proposer) {
      if (later.event_type === "pipeline_progress" && later.payload?.proposer === proposer) {
        return true;
      }
      if (later.event_type === "idea_generated" && getSessionProposer(later) === proposer) {
        return true;
      }
      continue;
    }
    if (later.event_type === "pipeline_progress" && !later.payload?.proposer) {
      return true;
    }
    if (later.event_type === "run_started" || later.event_type === "run_continued") {
      return true;
    }
  }
  return false;
}

function isTerminalRunEvent(eventType) {
  return eventType === "run_completed" || eventType === "run_failed" || eventType === "run_cancelled";
}

function tournamentMetaFromStartedPayload(payload) {
  if (!payload) return null;
  const candidateCount = Number(payload.candidate_count);
  const roundCount = Number(payload.round_count);
  if (!candidateCount) return null;
  return {
    candidateCount,
    roundCount: roundCount || Math.max(1, candidateCount - 1),
  };
}

function inferTournamentMetaFromEvents(events) {
  const started = [...(events || [])]
    .reverse()
    .find((event) => event.event_type === "tournament_started");
  if (started?.payload) {
    return tournamentMetaFromStartedPayload(started.payload);
  }

  const passedSessions = (events || []).filter(
    (event) => event.event_type === "session_completed" && event.payload?.passed_gate
  );
  const proposers = new Set();
  for (const event of events || []) {
    if (!isTournamentScopedEvent(event.event_type)) continue;
    if (event.payload?.proposer) proposers.add(event.payload.proposer);
    for (const item of event.payload?.standings || []) {
      if (item.proposer) proposers.add(item.proposer);
    }
    for (const item of event.payload?.candidates || []) {
      if (item.proposer) proposers.add(item.proposer);
    }
  }

  const candidateCount = passedSessions.length || proposers.size;
  if (candidateCount <= 1) return null;

  const maxRound = (events || [])
    .filter((event) => event.event_type === "tournament_round_completed")
    .reduce((max, event) => Math.max(max, Number(event.payload?.round) || 0), 0);

  return {
    candidateCount,
    roundCount: maxRound || Math.max(1, candidateCount - 1),
  };
}

function formatTournamentSubtitle(meta) {
  if (!meta?.candidateCount) return "Swiss tournament";
  const rounds = meta.roundCount ?? Math.max(1, meta.candidateCount - 1);
  return `${meta.candidateCount} candidates · ${rounds} rounds`;
}

function participantsMapForJob(job = currentJob) {
  const map = {};
  const merge = (participants) => {
    if (!participants || typeof participants !== "object") return;
    for (const [slot, modelId] of Object.entries(participants)) {
      if (slot && modelId) map[slot] = modelId;
    }
  };
  for (const result of getJobResults(job || {})) {
    merge(result?.participants);
  }
  const started = (job?.events || []).find((event) => event.event_type === "run_started");
  merge(started?.payload?.participants);
  return map;
}

function resolveTournamentProposerLabel(proposer) {
  if (!proposer) return "?";
  const participants = participantsMapForJob();
  const modelId = participants[proposer];
  if (modelId) return displayNameForModel(modelId);
  if (String(proposer).includes("/")) return displayNameForModel(proposer);
  return proposer;
}

function mergeTournamentCandidates(candidates) {
  for (const item of candidates || []) {
    if (!item?.session_id) continue;
    const existing = tournamentCandidateMap[item.session_id] || {};
    tournamentCandidateMap[item.session_id] = {
      proposer: item.proposer || existing.proposer || "?",
      title: item.title || existing.title || "",
    };
  }
}

function updateTournamentCandidateMap(payload, { replace = false } = {}) {
  if (replace) tournamentCandidateMap = {};
  mergeTournamentCandidates(payload?.candidates);
}

function seedTournamentCandidateMapFromEvents(events) {
  for (const event of events || []) {
    if (event.event_type === "tournament_started") {
      mergeTournamentCandidates(event.payload?.candidates);
    }
  }
}

function seedTournamentCandidateMapFromJob(job) {
  for (const result of getJobResults(job || {})) {
    for (const session of result.sessions || []) {
      if (!session?.session_id) continue;
      const existing = tournamentCandidateMap[session.session_id] || {};
      tournamentCandidateMap[session.session_id] = {
        proposer: session.proposer || existing.proposer || "?",
        title: session.final_idea?.title || existing.title || "",
      };
    }
  }
}

function proposerForSessionId(sessionId) {
  const raw = tournamentCandidateMap[sessionId]?.proposer || sessionId || "?";
  // Never surface raw session UUIDs when the map missed — fall back to "?" only if
  // the value looks like a UUID and we have no proposer mapping.
  if (
    raw === sessionId &&
    /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i.test(String(sessionId || ""))
  ) {
    return resolveTournamentProposerLabel("?");
  }
  return resolveTournamentProposerLabel(raw);
}

function matchVoteCounts(match) {
  const sidA = match.candidate_a_session_id;
  const sidB = match.candidate_b_session_id;
  const votes = { [sidA]: 0, [sidB]: 0 };
  for (const ballot of match.ballots || []) {
    const winnerId = ballot.winner_session_id;
    if (winnerId in votes) votes[winnerId] += 1;
  }
  return { sidA, sidB, votesA: votes[sidA], votesB: votes[sidB] };
}

function ballotScoresForMatch(ballot, sidA, sidB) {
  const aWon = ballot.winner_session_id === sidA;
  const bWon = ballot.winner_session_id === sidB;
  return {
    scoreA: aWon ? 1 : 0,
    scoreB: bWon ? 1 : 0,
    classA: aWon ? "tournament-winner" : "",
    classB: bWon ? "tournament-winner" : "",
  };
}

function judgePositionBiasByJudge(match) {
  const byJudge = {};
  for (const ballot of match.ballots || []) {
    const judge = ballot.judge || "?";
    if (!byJudge[judge]) {
      byJudge[judge] = { ab: null, ba: null };
    }
    const order = ballot.presentation_order || "A/B";
    if (order === "A/B") {
      byJudge[judge].ab = ballot;
    } else {
      byJudge[judge].ba = ballot;
    }
  }
  const biased = {};
  for (const [judge, pair] of Object.entries(byJudge)) {
    if (!pair.ab || !pair.ba) continue;
    biased[judge] =
      pair.ab.position_bias === true ||
      pair.ba.position_bias === true ||
      pair.ab.winner_session_id !== pair.ba.winner_session_id;
  }
  return biased;
}

function renderJudgePositionBiasWarningHtml() {
  return `<span class="judge-position-bias-warning" role="alert" title="This judge picked different winners in A/B vs B/A order. The verdict may reflect position bias and is not reliable.">Warning!</span>`;
}

/** Map all judge A/B labels in rationale to fixed match proposer names. */
function formatBallotRationale(rationale, order, proposerA, proposerB, winnerName) {
  if (!rationale) return { body: "", winnerName: winnerName || null };
  const presentedA = order === "B/A" ? proposerB : proposerA;
  const presentedB = order === "B/A" ? proposerA : proposerB;
  const bToken = "\u0000B\u0000";
  const aToken = "\u0000A\u0000";
  const nameTokens = new Map();

  let text = rationale.trim();
  for (const name of [proposerA, proposerB]) {
    if (!name || !text.includes(name)) continue;
    const token = `\u0000N${nameTokens.size}\u0000`;
    nameTokens.set(token, name);
    text = text.split(name).join(token);
  }

  text = text
    .replace(/\bCandidate B\b/g, bToken)
    .replace(/\bCandidate A\b/g, aToken)
    .replace(/\bcandidate B\b/g, bToken)
    .replace(/\bcandidate A\b/g, aToken)
    .replace(/\bB\b/g, bToken)
    .replace(/\bA\b/g, aToken)
    .replaceAll(bToken, presentedB)
    .replaceAll(aToken, presentedA);

  for (const [token, name] of nameTokens) {
    text = text.replaceAll(token, name);
  }

  text = text.replace(/\s*Winner:\s*[^.]*\.?\s*$/i, "").trimEnd();
  const body = text ? `${text.replace(/[.…\s]+$/, "")}.` : "";
  return { body, winnerName: winnerName || null };
}

function boldModelNamesInHtml(text, names) {
  let html = escapeHtml(text);
  const unique = [...new Set(names.filter(Boolean))].sort((a, b) => b.length - a.length);
  for (const name of unique) {
    const escaped = escapeHtml(name);
    if (!escaped) continue;
    html = html.split(escaped).join(`<strong class="tournament-rationale-model">${escaped}</strong>`);
  }
  return html;
}

function renderBallotRationaleHtml({ body, winnerName }, proposerA, proposerB) {
  let html = body ? boldModelNamesInHtml(body, [proposerA, proposerB]) : "";
  if (winnerName) {
    html += `<div class="tournament-ballot-winner">Winner: <strong class="tournament-rationale-model">${escapeHtml(winnerName)}</strong></div>`;
  }
  return html;
}

function renderTournamentStartedHtml(tournament, meta) {
  const candidates = tournament.candidates || [];
  const rows = candidates
    .map(
      (item) => `
      <tr>
        <td>${escapeHtml(resolveTournamentProposerLabel(item.proposer || "?"))}</td>
        <td>${escapeHtml(item.title || "")}</td>
      </tr>`
    )
    .join("");
  return `
    <div class="step-detail muted">${escapeHtml(formatTournamentSubtitle(meta))}</div>
    ${
      rows
        ? `<table class="tournament-table">
        <thead>
          <tr>
            <th>Model</th>
            <th>Idea</th>
          </tr>
        </thead>
        <tbody>${rows}</tbody>
      </table>`
        : ""
    }
  `;
}

function renderTournamentMatchHtml(match) {
  if (!match) return "";
  const sidA = match.candidate_a_session_id;
  const sidB = match.candidate_b_session_id;
  const proposerA = proposerForSessionId(sidA);
  const proposerB = proposerForSessionId(sidB);
  const { votesA, votesB } = matchVoteCounts(match);

  const ballots = match.ballots || [];
  const positionBiasByJudge = judgePositionBiasByJudge(match);
  const rows = ballots
    .map((ballot) => {
      const { scoreA, scoreB, classA, classB } = ballotScoresForMatch(ballot, sidA, sidB);
      const order = ballot.presentation_order || "A/B";
      const judge = resolveTournamentProposerLabel(ballot.judge || "?");
      const judgeWarning = positionBiasByJudge[ballot.judge || "?"] || positionBiasByJudge[judge]
        ? renderJudgePositionBiasWarningHtml()
        : "";
      const winnerName =
        ballot.winner_session_id === sidA
          ? proposerA
          : ballot.winner_session_id === sidB
            ? proposerB
            : null;
      const rationale = renderBallotRationaleHtml(
        formatBallotRationale(
          ballot.rationale || "",
          order,
          proposerA,
          proposerB,
          winnerName,
        ),
        proposerA,
        proposerB,
      );
      return `
      <tr${(positionBiasByJudge[ballot.judge || "?"] || positionBiasByJudge[judge]) ? ' class="tournament-ballot-position-bias"' : ""}>
        <td class="tournament-judge-cell">
          ${judgeWarning ? `<div class="tournament-judge-warning">${judgeWarning}</div>` : ""}
          <div class="tournament-judge-name">${escapeHtml(judge)}</div>
        </td>
        <td>${escapeHtml(order)}</td>
        <td class="${classA}">${escapeHtml(proposerA)} <span class="tournament-score" title="Ballot vote">${escapeHtml(String(scoreA))}</span></td>
        <td class="${classB}">${escapeHtml(proposerB)} <span class="tournament-score" title="Ballot vote">${escapeHtml(String(scoreB))}</span></td>
        <td class="tournament-rationale">${rationale}</td>
      </tr>`;
    })
    .join("");

  if (!rows) {
    return `<div class="step-detail muted">Match completed</div>`;
  }

  const drawNote = match.is_draw ? " · draw" : "";
  return `
    <div class="step-detail muted">Match total: ${escapeHtml(proposerA)} <span class="tournament-score">${escapeHtml(String(votesA))}</span> – ${escapeHtml(proposerB)} <span class="tournament-score">${escapeHtml(String(votesB))}</span>${drawNote}</div>
    <table class="tournament-table tournament-match-table">
      <thead>
        <tr>
          <th>Judge</th>
          <th>Order</th>
          <th title="${escapeHtml(proposerA)}">Candidate A</th>
          <th title="${escapeHtml(proposerB)}">Candidate B</th>
          <th>Rationale</th>
        </tr>
      </thead>
      <tbody>${rows}</tbody>
    </table>
  `;
}


function resolveProposerModelId(proposer, job = currentJob) {
  if (!proposer) return null;
  const text = String(proposer);
  const participants = participantsMapForJob(job);
  if (participants[proposer]) return participants[proposer];
  if (text.includes("/")) return text;
  for (const modelId of Object.values(participants)) {
    if (!modelId) continue;
    if (displayNameForModel(modelId) === proposer || shortModelLabel(modelId) === proposer) {
      return modelId;
    }
  }
  const spendModels = resolveSpendSnapshot(job)?.models || [];
  for (const row of spendModels) {
    const modelId = row?.model_id;
    if (!modelId) continue;
    if (displayNameForModel(modelId) === proposer || shortModelLabel(modelId) === proposer) {
      return modelId;
    }
  }
  return null;
}

function costUsdForProposer(proposer, job = currentJob) {
  const spendModels = resolveSpendSnapshot(job)?.models || [];
  if (!spendModels.length) return null;
  const modelId = resolveProposerModelId(proposer, job);
  if (!modelId) return null;
  const row = spendModels.find((item) => item?.model_id === modelId);
  if (!row) return null;
  return Number(row.cost_usd) || 0;
}

function formatLeaderboardCostCell(proposer, { cellClass = "leaderboard-metric leaderboard-cost-metric" } = {}) {
  const cost = costUsdForProposer(proposer);
  if (cost == null) {
    return `<td class="${cellClass}">—</td>`;
  }
  return `<td class="${cellClass}" title="Model spend">${escapeHtml(formatUsd(cost))}</td>`;
}

function renderTournamentStandingsHtml(standings, biasSummary = null) {
  const sorted = [...(standings || [])].sort(
    (a, b) => (b.debias_score ?? 0) - (a.debias_score ?? 0) || (b.score ?? 0) - (a.score ?? 0),
  );
  const rows = sorted
    .map((item, index) => {
      const model = resolveTournamentProposerLabel(item.proposer || "?");
      const biasKey = item.proposer || model;
      const biasCell = formatJudgeBiasCell(biasKey, biasSummary, { cellClass: "tournament-bias-metric" });
      const costCell = formatLeaderboardCostCell(item.proposer || model, {
        cellClass: "tournament-cost-metric",
      });
      return `
      <tr${summaryRowHasBias(biasKey, biasSummary) ? ' class="leaderboard-row-bias"' : ""}>
        <td>${index + 1}</td>
        <td>${escapeHtml(model)}</td>
        <td>${escapeHtml(String(item.score ?? 0))}</td>
        <td title="Score minus ballots from judges with position bias">${escapeHtml(String(item.debias_score ?? 0))}</td>
        ${biasCell}
        ${costCell}
      </tr>`;
    })
    .join("");
  if (!rows) {
    return `<div class="step-detail muted">Round completed</div>`;
  }
  return `
    <table class="tournament-table tournament-standings-table">
      <thead>
        <tr>
          <th>Rank</th>
          <th>Model</th>
          <th>Score</th>
          <th class="tournament-debias-head" title="Score minus ballots from judges with position bias">Position debias score</th>
          <th class="leaderboard-bias-head" title="Times this model's verdict flipped between A/B and B/A presentation order">Position bias</th>
          <th class="tournament-cost-head" title="Total model spend for this run">Cost</th>
        </tr>
      </thead>
      <tbody>${rows}</tbody>
    </table>
  `;
}

function createTournamentGroupElement(subtitle = "") {
  const details = document.createElement("details");
  details.className = "tournament-group session-group step-details";
  details.open = Boolean(isRunActive(currentJob));

  const summary = document.createElement("summary");
  summary.className = "session-group-summary step-details-summary tournament-group-summary";
  summary.innerHTML = `
    <span class="tournament-group-label">Tournament</span>
    <span class="session-group-sep muted">·</span>
    <span class="session-group-title">${escapeHtml(subtitle || "Swiss tournament")}</span>
    <span class="session-group-status tournament-group-status"></span>
  `;

  const body = document.createElement("div");
  body.className = "session-group-body step-details-body";

  details.append(summary, body);
  return {
    details,
    summary,
    body,
    statusEl: summary.querySelector(".tournament-group-status"),
  };
}

function updateTournamentGroupSubtitle(group, text) {
  const titleEl = group.summary?.querySelector(".session-group-title");
  if (titleEl && text) {
    titleEl.textContent = text;
  }
}

function ensureTournamentGroup(parent, event, info) {
  if (activeTournamentGroup) {
    return activeTournamentGroup;
  }

  if (event?.event_type === "tournament_started" && event.payload) {
    tournamentMeta = tournamentMetaFromStartedPayload(event.payload);
    updateTournamentCandidateMap(event.payload);
  } else if (!tournamentMeta) {
    tournamentMeta = inferTournamentMetaFromEvents(currentJob?.events || []);
  }

  const group = createTournamentGroupElement(formatTournamentSubtitle(tournamentMeta));
  parent.appendChild(group.details);
  activeTournamentGroup = group;
  applyStreamExpandAllPreference(group.details);
  return group;
}

function finishTournamentGroup(group) {
  if (group?.statusEl) {
    group.statusEl.textContent = " · Completed";
    group.statusEl.className = "session-group-status tournament-group-status verdict-tag neutral";
  }
  if (group?.details && !isRunActive(currentJob)) {
    group.details.open = false;
  }
  activeTournamentGroup = null;
}

function findSessionGroupForProposer(container, proposer) {
  if (!container || !proposer) return null;
  for (const details of container.querySelectorAll(
    ".session-group:not(.paper-batch-group):not(.tournament-group):not(.hindsight-group):not(.step-a-group)",
  )) {
    const proposerEl = details.querySelector(".session-group-proposer");
    if (proposerEl?.textContent === proposer) {
      return {
        details,
        summary: details.querySelector(".session-group-summary"),
        body: details.querySelector(".session-group-body"),
        proposer,
        statusEl: details.querySelector(".session-group-status"),
        benchmarkCases: details._benchmarkCases || (details._benchmarkCases = []),
      };
    }
  }
  return null;
}

function createSessionGroupElement(proposer, ideaTitle) {
  const details = document.createElement("details");
  details.className = "session-group step-details";
  details.open = Boolean(isRunActive(currentJob));

  const summary = document.createElement("summary");
  summary.className = "session-group-summary step-details-summary";
  summary.innerHTML = `
    <span class="session-group-proposer">${escapeHtml(proposer)}</span>
    <span class="session-group-sep muted">·</span>
    <span class="session-group-title">${escapeHtml(ideaTitle || "Research session")}</span>
    <span class="session-group-status"></span>
  `;

  const body = document.createElement("div");
  body.className = "session-group-body step-details-body";

  details.append(summary, body);
  const benchmarkCases = [];
  details._benchmarkCases = benchmarkCases;
  return {
    details,
    summary,
    body,
    proposer,
    statusEl: summary.querySelector(".session-group-status"),
    benchmarkCases,
  };
}

function finishSessionGroup(group, info) {
  const passed = info.session?.passed_gate;
  const judged = info.mergedBenchmarkCase || info.benchmarkCase;
  const judgeModelIds = resolveStreamJudgeModelIds(currentJob, info);
  const isReconstruction = Boolean(judged);
  const status = isReconstruction
    ? benchmarkCaseStatusLabel(judged, judgeModelIds)
    : passed
      ? "PASSED"
      : "REJECTED";
  const statusClass = isReconstruction
    ? benchmarkCaseMatchRate(judged, judgeModelIds) > 0
      ? "pass"
      : "fail"
    : passed
      ? "pass"
      : "fail";
  if (group.statusEl) {
    group.statusEl.textContent = ` · ${status}`;
    group.statusEl.className = `session-group-status verdict-tag ${statusClass}`;
  }
  if (shouldCollapseStreamGroupOnFinish()) {
    group.details.open = false;
  }
}

function enrichStepAInfoFromJob(event, info) {
  const results = currentJob?.results?.length ? currentJob.results : currentJob?.result ? [currentJob.result] : [];
  const eventIdentity = seedIdentityKey(event.payload?.seed_paper_id || event.payload?.seed_paper_title);
  const result =
    (eventIdentity
      ? results.find((item) => {
          const keys = [item.seed_paper_id, item.seed_paper_title, item.seed_query]
            .map(seedIdentityKey)
            .filter(Boolean);
          return keys.includes(eventIdentity);
        })
      : null) ||
    results.find((item) => item.seed_paper_id === event.payload?.seed_paper_id) ||
    results[0];
  if (!result) return info;

  if (event.event_type === "hypotheses_generated" && !info.hypotheses?.length) {
    const benchmarkCase = (result.benchmark_cases || []).find(
      (item) => item.proposer === (event.payload?.proposer || info.model),
    );
    const hypotheses = benchmarkCase?.reconstruction?.hypotheses || result.reconstruction?.hypotheses;
    if (hypotheses?.length) {
      return {
        ...info,
        hypotheses,
        selectedProxy:
          info.selectedProxy ||
          benchmarkCase?.reconstruction?.selected_proxy ||
          result.reconstruction?.selected_proxy,
        selectionRationale:
          info.selectionRationale ||
          benchmarkCase?.reconstruction?.selection_rationale ||
          result.reconstruction?.selection_rationale,
        detail: info.detail || `${hypotheses.length} reference-grounded hypotheses`,
      };
    }
  }

  if (event.event_type === "reconstruction_judged" && !info.benchmarkCase) {
    const benchmarkCase = (result.benchmark_cases || []).find(
      (item) => item.proposer === (event.payload?.proposer || info.model),
    );
    if (benchmarkCase) {
      const judgeModelIds = result.benchmark_summary?.judge_model_ids || [];
      return {
        ...info,
        benchmarkCase,
        mergedBenchmarkCase: benchmarkCase,
        detail: `Match rate: ${benchmarkCaseMatchLabel(benchmarkCase, judgeModelIds)}`,
      };
    }
  }

  return info;
}

function buildStreamStepElement(event, info) {
  const step = document.createElement("div");
  step.className = "stream-step";
  step.dataset.index = String(event.index ?? renderedEventCount);
  step.dataset.eventType = event.event_type || "";
  if (event.event_type === "run_continued" && isBenchmarkRetryContinuation(event.payload || {})) {
    step.dataset.benchmarkRetryContinuation = "true";
  }

  if (event.event_type === "tournament_match" && info.tournamentMatch) {
    const openByDefault = Boolean(isRunActive(currentJob));
    const matchBody = buildStepContentHtml(event, info, { runId: currentJob?.run_id || selectedRunId });
    step.innerHTML = `
      <div class="step-icon ${stepIconClass(event.event_type)}">${stepIcon(event.event_type)}</div>
      <div class="step-body">
        <details class="step-details tournament-round-details"${openByDefault ? " open" : ""}>
          <summary class="step-details-summary tournament-round-summary">
            <span class="step-title">${escapeHtml(info.title)}</span>
            <span class="step-time">${formatTime(event.timestamp)}</span>
          </summary>
          <div class="step-details-body">${matchBody}</div>
        </details>
      </div>
    `;
    applyStreamExpandAllPreference(step);
    return step;
  }

  let modelHtml = "";
  if (info.model) {
    modelHtml = renderModelBadgeHtml({ slot: info.model, modelId: info.modelId || "" });
  }
  if (info.models?.length) {
    modelHtml = info.models
      .map(({ slot, modelId }, index) => {
        const isJudgeBadge = event.event_type === "reconstruction_judged" && index === 1;
        const label = isJudgeBadge ? modelBadgeLabel({ slot, modelId }) : slot || modelBadgeLabel({ slot, modelId });
        const title = isJudgeBadge && modelId && modelId !== label ? modelId : "";
        return `<span class="model-badge${isJudgeBadge ? " judge-badge" : ""}"${
          title ? ` title="${escapeHtml(title)}"` : ""
        }>${escapeHtml(label)}</span>`;
      })
      .join("");
  }

  step.innerHTML = `
    <div class="step-icon ${stepIconClass(event.event_type)}">${stepIcon(event.event_type)}</div>
    <div class="step-body">
      <div class="step-header">
        <span class="step-title">${escapeHtml(info.title)}</span>
        ${modelHtml}
        <span class="step-time">${formatTime(event.timestamp)}</span>
      </div>
      ${buildStepContentHtml(event, info, { runId: currentJob?.run_id || selectedRunId })}
    </div>
  `;

  const lazyRoundsEl = step.querySelector("details.lazy-rounds");
  if (lazyRoundsEl && info.session?.rounds?.length) {
    lazyRoundsPreload.set(lazyRoundsEl, info.session.rounds);
  }
  if (lazyRoundsEl) {
    bindLazyRoundsElement(lazyRoundsEl);
  }
  applyStreamExpandAllPreference(step);
  return step;
}

function appendStreamStep(event, { fragment = null } = {}) {
  if (event.event_type === "references_resolved") {
    registerReferenceCatalogFromPayload(
      currentJob?.run_id || selectedRunId,
      event.payload,
    );
  }
  if (event.event_type === "run_continued") {
    if (!isBenchmarkRetryContinuation(event.payload || {})) {
      resetStreamPhaseGroups();
    }
    activePaperBatchGroup = null;
    activePaperBatchKey = null;
    activeSessionGroup = null;
  }
  if (event.event_type === "run_started" || event.event_type === "run_continued") {
    clearAllPipelineProgress();
    const mode = event.payload?.input_mode;
    if (activeStepAGroup && mode === "reference_pipeline") {
      finishStepAGroup(activeStepAGroup, info);
    }
  }
  if (event.event_type === "idea_generated") {
    clearProposerPipelineProgress(getSessionProposer(event) || event.payload?.proposer);
  }
  if (isTerminalRunEvent(event.event_type)) {
    clearAllPipelineProgress();
  }

  let info = enrichStepAInfoFromJob(event, formatStep(event));
  if (event.event_type === "reconstruction_judged") {
    info = enrichReconstructionJudgedInfo(info, event, currentJob);
  }
  if (event.event_type === "gate_ballot") {
    liveStreamHadGateBallots = true;
  }
  if (event.event_type === "session_completed" && liveStreamHadGateBallots) {
    info.includeGateBallots = false;
  }

  const step = buildStreamStepElement(event, info);
  const parent = fragment || streamLogEl;

  if (isTerminalRunEvent(event.event_type)) {
    if (activePaperBatchGroup) {
      finishPaperBatchGroup(activePaperBatchGroup);
      activePaperBatchGroup = null;
      activePaperBatchKey = null;
    }
    if (activeStepAGroup) {
      finishStepAGroup(activeStepAGroup);
    }
    if (activeTournamentGroup) {
      finishTournamentGroup(activeTournamentGroup);
    }
    if (activeHindsightGroup) {
      finishHindsightGroup(activeHindsightGroup);
    }
    parent.appendChild(step);
    if (isBatchBenchmarkRun()) {
      collapseBatchRunMetaStreamSteps();
    }
  } else if (event.event_type === "seed_paper_failed") {
    const group = ensurePaperBatchGroup(parent, event);
    registerPaperBatchGroup(group, Number(event.payload?.paper_index || 0));
    group.body.appendChild(step);
    finishPaperBatchGroup(group, {
      detail: "Failed",
      statusClass: "fail",
    });
    activePaperBatchGroup = null;
    activePaperBatchKey = null;
  } else if (
    event.event_type === "references_resolved" ||
    event.event_type === "ground_truth_extracted" ||
    event.event_type === "benchmark_completed"
  ) {
    if (event.event_type === "benchmark_completed") {
      if (activePaperBatchGroup) {
        activePaperBatchGroup.body.appendChild(step);
        finishPaperBatchGroup(activePaperBatchGroup);
        activePaperBatchGroup = null;
        activePaperBatchKey = null;
      } else {
        parent.appendChild(step);
        if (isBatchBenchmarkRun()) {
          wrapStreamStepBodyInCollapsedDetails(step, {
            title: step.querySelector(".step-title")?.textContent || "Benchmark completed",
          });
        }
      }
      pruneSupersededBenchmarkRetryStreamSteps();
      refreshAllPaperBatchMatchStatuses(currentJob);
    } else {
      paperBatchParent(parent, event).appendChild(step);
    }
  } else if (event.event_type === "idea_generated" || event.event_type === "hypotheses_generated") {
    const proposer = getSessionProposer(event) || info.model || "proposer";
    const group = createSessionGroupElement(
      proposer,
      info.detail || info.idea?.title || info.selectedProxy?.title || "Research session",
    );
    liveStreamHadGateBallots = false;
    group.body.appendChild(step);
    paperBatchParent(parent, event).appendChild(group.details);
    activeSessionGroup = group;
    applyStreamExpandAllPreference(group.details);
  } else if (event.event_type === "reconstruction_judged") {
    const proposer = event.payload?.proposer || info.model || "proposer";
    const batchParent = paperBatchParent(parent, event);
    batchParent.appendChild(step);
    const sessionGroup =
      activeSessionGroup && activeSessionGroup.proposer === proposer
        ? activeSessionGroup
        : findSessionGroupForProposer(batchParent, proposer);
    if (sessionGroup) {
      finishSessionGroup(sessionGroup, info);
    }
    if (isBatchBenchmarkRun()) {
      updatePaperBatchGroupMatchStatus(
        findPaperBatchGroup(event.payload) || activePaperBatchGroup,
        currentJob,
        info,
      );
    }
  } else if (isSessionScopedEvent(event.event_type)) {
    const proposer = getSessionProposer(event);
    if (activeSessionGroup && activeSessionGroup.proposer === proposer) {
      activeSessionGroup.body.appendChild(step);
      if (event.event_type === "session_completed") {
        finishSessionGroup(activeSessionGroup, info);
        activeSessionGroup = null;
      }
    } else {
      paperBatchParent(parent, event).appendChild(step);
    }
  } else if (isStepAScopedEvent(event.event_type)) {
    parent.appendChild(step);
  } else if (isTournamentScopedEvent(event.event_type)) {
    const group = ensureTournamentGroup(parent, event, info);
    if (event.event_type === "tournament_started" && event.payload) {
      tournamentMeta = tournamentMetaFromStartedPayload(event.payload);
      updateTournamentCandidateMap(event.payload);
      updateTournamentGroupSubtitle(group, formatTournamentSubtitle(tournamentMeta));
    }
    group.body.appendChild(step);
  } else if (isHindsightScopedEvent(event.event_type)) {
    const group = ensureHindsightGroup(parent);
    const payload = event.payload || {};
    const proposer = payload.proposer || info.model || "unknown";
    hindsightScoreMap.set(proposer, {
      model: proposer,
      score: Number(payload.score ?? 0),
      matchCount: Number(payload.match_count ?? 0),
      topMatches: payload.top_matches || [],
    });
    refreshHindsightGroupTable(group);
  } else if (
    event.event_type === "pipeline_progress" ||
    event.event_type === "seed_precheck_checked" ||
    event.event_type === "seed_resolve_progress"
  ) {
    if (!isRunActive(currentJob) && event.event_type === "pipeline_progress") {
      return;
    }
    const proposer = event.payload?.proposer;
    const progressParent = isBatchBenchmarkRun()
      ? proposer && activeSessionGroup?.body
        ? activeSessionGroup.body
        : paperBatchParent(parent, event)
      : parent;
    if (proposer) {
      clearProposerPipelineProgress(proposer);
      progressParent.appendChild(step);
      activeProposerPipelineProgress.set(proposer, step);
    } else {
      clearGlobalPipelineProgress();
      progressParent.appendChild(step);
      activeGlobalPipelineProgress = step;
    }
  } else {
    const target =
      isBatchBenchmarkRun() &&
      (event.event_type === "run_started" || event.event_type === "run_continued")
        ? parent
        : getActiveStreamAppendTarget();
    target.appendChild(step);
    if (
      isBatchBenchmarkRun() &&
      (event.event_type === "run_started" || event.event_type === "run_continued")
    ) {
      wrapStreamStepBodyInCollapsedDetails(step, {
        title: step.querySelector(".step-title")?.textContent || "Run update",
      });
    }
  }

  if (!fragment && streamPanelEl?.open) {
    streamLogEl.scrollTop = streamLogEl.scrollHeight;
  }
  renderedEventCount += 1;
  document.getElementById("stream-active-placeholder")?.remove();
  updateStreamExpandAllButton();
  if (isRunActive(currentJob)) {
    updateStreamLiveIndicator(true, event.step || event.progress_message || "Processing…");
  }
}

function isRunActive(job) {
  if (!job) return false;
  return job.status === "running" || job.status === "queued";
}

function isRunFailed(job) {
  if (!job) return false;
  if (job.status === "completed" || job.result || job.results?.length) return false;
  if (job.status === "failed" || job.status === "cancelled") return true;
  const events = job.events || [];
  const lastTerminal = [...events]
    .reverse()
    .find((event) =>
      event.event_type === "run_completed" ||
      event.event_type === "run_failed" ||
      event.event_type === "run_cancelled"
    );
  if (lastTerminal) {
    return (
      lastTerminal.event_type === "run_failed" ||
      lastTerminal.event_type === "run_cancelled"
    );
  }
  return false;
}

function isRunRerunnable(job) {
  if (!job || isRunActive(job)) return false;
  return job.status === "completed" || isRunFailed(job);
}

function isReconstructionBenchmarkJob(job) {
  return isReconstructionMode(resolveJobInputMode(job));
}

function benchmarkContinueProgress(job) {
  const events = job?.events || [];
  const continued = [...events].reverse().find((event) => event.event_type === "run_continued");
  const started = events.find((event) => event.event_type === "run_started");
  const total =
    started?.payload?.seed_paper_count ||
    getJobSeedPapers(job).length ||
    0;
  const completed = events.filter((event) => event.event_type === "references_resolved").length;
  if (continued?.payload?.remaining_papers != null) {
    const remaining = Number(continued.payload.remaining_papers) || 0;
    const completedPapers = Number(continued.payload.completed_papers ?? completed) || 0;
    return {
      completed: completedPapers,
      total: completedPapers + remaining,
      remaining,
    };
  }
  if (!total || !completed || completed >= total) {
    return null;
  }
  return { completed, total, remaining: total - completed };
}

function isBenchmarkAppendActive(job) {
  if (!job || !isRunActive(job) || !isReconstructionBenchmarkJob(job)) return false;
  const events = job.events || [];
  const continued = [...events].reverse().find((event) => event.event_type === "run_continued");
  return Boolean(continued?.payload?.append_mode);
}

function isBenchmarkRetryActive(job) {
  return Boolean(
    isRunActive(job) &&
    getJobResults(job).length &&
    isReconstructionBenchmarkJob(job) &&
    !isBenchmarkAppendActive(job),
  );
}

function renderBenchmarkRetryActiveBanner(job) {
  const progress = benchmarkContinueProgress(job);
  const appendMode = isBenchmarkAppendActive(job);
  const failedSeeds = getRetryableFailedSeeds(job);
  const retryCount = progress?.remaining || failedSeeds.length || "?";
  const completedCount = progress?.completed ?? getJobResults(job).length;
  const totalCount = progress?.total || getJobSeedPapers(job).length || completedCount + Number(retryCount);
  const detail =
    job.progress_message ||
    (appendMode
      ? `Appending ${retryCount} seed paper(s)…`
      : `Retrying ${retryCount} failed paper(s)…`);
  return `
    <div class="summary-card retry-active-banner" role="status" aria-live="polite">
      <div class="retry-active-header">
        <span class="status-badge running">running</span>
        <strong>${appendMode ? "Appending seed papers" : "Retrying failed papers"}</strong>
      </div>
      <p class="retry-active-detail">${escapeHtml(detail)}</p>
      <p class="muted retry-active-meta">
        ${escapeHtml(String(completedCount))} of ${escapeHtml(String(totalCount))} papers already completed.
        Live steps appear in the Pipeline Stream panel.
      </p>
    </div>
  `;
}

function reconcileRetryableFailedSeeds(job) {
  if (Array.isArray(job?.retryable_failed_seeds)) {
    return job.retryable_failed_seeds;
  }
  const events = job?.events || [];
  for (let index = events.length - 1; index >= 0; index -= 1) {
    const event = events[index];
    if (event.event_type === "benchmark_completed") {
      const failed = event.payload?.failed_seeds || [];
      if (failed.length) {
        return failed;
      }
      const seedPapers = getJobSeedPapers(job).filter(Boolean);
      const results = getJobResults(job);
      if (seedPapers.length > 0 && results.length >= seedPapers.length) {
        return [];
      }
      break;
    }
  }

  const started = events.find((event) => event.event_type === "run_started");
  const seedPapers = (started?.payload?.seed_papers || getJobSeedPapers(job)).filter(Boolean);
  if (!seedPapers.length) {
    return [];
  }

  const completedIndices = new Set(
    events
      .filter((event) => event.event_type === "references_resolved")
      .map((event) => Number(event.payload?.paper_index || 0))
      .filter((value) => value > 0),
  );
  if (completedIndices.size >= seedPapers.length) {
    return [];
  }

  const failuresByIndex = new Map();
  for (const event of events) {
    if (event.event_type !== "seed_paper_failed") {
      continue;
    }
    const paperIndex = Number(event.payload?.paper_index || 0);
    if (paperIndex > 0) {
      failuresByIndex.set(paperIndex, event.payload);
    }
  }

  const outstanding = [];
  seedPapers.forEach((seedRef, index) => {
    const paperIndex = index + 1;
    if (completedIndices.has(paperIndex)) {
      return;
    }
    const failure = failuresByIndex.get(paperIndex) || {};
    outstanding.push({
      paper_index: paperIndex,
      seed_paper_ref: seedRef,
      error: failure.error || "Seed paper not completed",
    });
  });
  return outstanding;
}

function getRetryableFailedSeeds(job) {
  return reconcileRetryableFailedSeeds(job);
}

function getOriginalSeedRefForPaperIndex(job, paperIndex) {
  const started = (job?.events || []).find((event) => event.event_type === "run_started");
  const seedPapers = started?.payload?.seed_papers || getJobSeedPapers(job);
  return String(seedPapers[Number(paperIndex) - 1] || "").trim();
}

function isOutstandingFailedPaperIndex(job, paperIndex) {
  if (!job || !paperIndex) {
    return false;
  }
  return getRetryableFailedSeeds(job).some(
    (item) => Number(item.paper_index) === Number(paperIndex),
  );
}

function attachPaperBatchRetryButton(group) {
  if (!group?.summary || !group.paperIndex || !currentJob) {
    return;
  }
  const existing = group.summary.querySelector(".paper-batch-retry-btn");
  if (isRunActive(currentJob) || !isOutstandingFailedPaperIndex(currentJob, group.paperIndex)) {
    existing?.remove();
    return;
  }
  const originalRef = getOriginalSeedRefForPaperIndex(currentJob, group.paperIndex);
  if (!originalRef) {
    existing?.remove();
    return;
  }
  let retryBtn = existing;
  if (!retryBtn) {
    retryBtn = document.createElement("button");
    retryBtn.type = "button";
    retryBtn.className = "text-btn paper-batch-retry-btn";
    retryBtn.textContent = "Retry";
    group.summary.appendChild(retryBtn);
  }
  retryBtn.onclick = (event) => {
    event.preventDefault();
    event.stopPropagation();
    continueRun(currentJob, { retryFailedOnly: true, seedRefs: [originalRef] });
  };
}

function refreshStreamFailedRetryButtons(job = currentJob) {
  if (!streamLogEl || !job) {
    return;
  }
  const latestByIndex = new Map();
  streamLogEl.querySelectorAll(".paper-batch-group").forEach((details) => {
    const indexText = details.querySelector(".paper-batch-index")?.textContent || "";
    const match = indexText.match(/Paper\s+(\d+)/i);
    if (!match) return;
    const paperIndex = Number(match[1]);
    latestByIndex.set(paperIndex, details);
  });

  streamLogEl.querySelectorAll(".paper-batch-group").forEach((details) => {
    const statusEl = details.querySelector(".paper-batch-status");
    const indexText = details.querySelector(".paper-batch-index")?.textContent || "";
    const match = indexText.match(/Paper\s+(\d+)/i);
    const paperIndex = match ? Number(match[1]) : 0;
    if (!paperIndex || latestByIndex.get(paperIndex) !== details) {
      details.querySelector(".paper-batch-retry-btn")?.remove();
      return;
    }
    if (!statusEl?.classList.contains("fail")) {
      details.querySelector(".paper-batch-retry-btn")?.remove();
      return;
    }
    attachPaperBatchRetryButton({
      summary: details.querySelector(".paper-batch-summary"),
      paperIndex,
    });
  });
}

function hasRetryableFailedSeeds(job) {
  return getRetryableFailedSeeds(job).length > 0;
}

function isRetryFailedRun(job) {
  return Boolean(job && job.status === "completed" && hasRetryableFailedSeeds(job));
}

function getFailedSeedOverrideValue(entry) {
  if (!entry) return null;
  if (entry.paper_ref) return entry.paper_ref;
  if (entry.query) return entry.query;
  return null;
}

function failedSeedOverrideStatus(runId, seedRef, stored) {
  if (stored?.paper_ref) {
    const label = stored.title || stored.filename || stored.paper_ref;
    return `Replacing with uploaded file: ${label}`;
  }
  if (stored?.query) {
    const query = String(stored.query).trim();
    if (query && query !== seedRef) {
      return `Replacing with: ${query}`;
    }
  }
  return "Enter a replacement title, DOI, arXiv ID, or URL — or upload a PDF/text file. Leave empty to retry the original.";
}

function getFailedSeedOverrides(runId, { onlySeeds = null } = {}) {
  if (!runId) return {};
  const allowed = onlySeeds ? new Set(onlySeeds) : null;
  const stored = failedSeedUploadOverrides.get(runId) || {};
  const overrides = {};
  for (const [seedRef, entry] of Object.entries(stored)) {
    if (allowed && !allowed.has(seedRef)) continue;
    const value = getFailedSeedOverrideValue(entry);
    if (!value) continue;
    // Ignore no-op "replacements" that are still the original ref.
    if (value === seedRef) continue;
    overrides[seedRef] = value;
  }
  if (resultContentEl) {
    resultContentEl.querySelectorAll(".failed-seed-row").forEach((row) => {
      const seedRef = row.dataset.seedRef || "";
      if (!seedRef || overrides[seedRef]) return;
      if (allowed && !allowed.has(seedRef)) return;
      const textInput = row.querySelector(".failed-seed-text-input");
      const text = textInput?.value?.trim() || "";
      if (!text || text === seedRef) return;
      if (!looksLikePaperReference(text)) return;
      overrides[seedRef] = text;
    });
  }
  return overrides;
}

function setFailedSeedOverride(runId, seedRef, value) {
  if (!runId || !seedRef) return;
  const current = failedSeedUploadOverrides.get(runId) || {};
  current[seedRef] = value;
  failedSeedUploadOverrides.set(runId, current);
}

function setFailedSeedTextOverride(runId, seedRef, query) {
  const trimmed = String(query || "").trim();
  const current = failedSeedUploadOverrides.get(runId) || {};
  if (!trimmed || trimmed === seedRef) {
    delete current[seedRef];
  } else {
    current[seedRef] = { query: trimmed };
  }
  if (!Object.keys(current).length) {
    failedSeedUploadOverrides.delete(runId);
  } else {
    failedSeedUploadOverrides.set(runId, current);
  }
}

function clearFailedSeedOverrides(runId, seedRefs = null) {
  if (!runId) return;
  if (!seedRefs) {
    failedSeedUploadOverrides.delete(runId);
    return;
  }
  const current = failedSeedUploadOverrides.get(runId);
  if (!current) return;
  for (const seedRef of seedRefs) {
    delete current[seedRef];
  }
  if (!Object.keys(current).length) {
    failedSeedUploadOverrides.delete(runId);
  } else {
    failedSeedUploadOverrides.set(runId, current);
  }
}

function validateFailedSeedRowInput(seedRef) {
  const row = resultContentEl?.querySelector(
    `.failed-seed-row[data-seed-ref="${CSS.escape(seedRef)}"]`,
  );
  if (!row) return true;
  const stored = failedSeedUploadOverrides.get(currentJob?.run_id || "")?.[seedRef];
  if (stored?.paper_ref) return true;
  const textInput = row.querySelector(".failed-seed-text-input");
  const text = textInput?.value?.trim() || "";
  if (!text || text === seedRef) return true;
  if (!looksLikePaperReference(text)) {
    alert("Enter a paper title, DOI, arXiv ID, or URL.");
    textInput?.focus();
    return false;
  }
  return true;
}

function renderFailedSeedsRetryPanel(job) {
  const failedSeeds = getRetryableFailedSeeds(job);
  if (!failedSeeds.length) return "";

  const total = getJobSeedPapers(job).length || failedSeeds.length;
  const completedCount = getJobResults(job).length;
  const storedBySeed = failedSeedUploadOverrides.get(job.run_id) || {};
  const rows = failedSeeds
    .map((item, index) => {
      const seedRef = String(item.seed_paper_ref || "");
      const paperIndex = Number(item.paper_index) || index + 1;
      const stored = storedBySeed[seedRef];
      let textValue = "";
      if (stored?.paper_ref) {
        textValue = stored.title || stored.filename || stored.paper_ref;
      } else if (stored?.query) {
        textValue = stored.query;
      }
      const statusText = failedSeedOverrideStatus(job.run_id, seedRef, stored);
      const hasReplacement = Boolean(stored?.paper_ref || (stored?.query && stored.query !== seedRef));
      return `
        <div class="failed-seed-row" data-seed-ref="${escapeHtml(seedRef)}">
          <div class="failed-seed-row-header">
            <strong>Paper ${escapeHtml(String(paperIndex))}/${escapeHtml(String(total))}</strong>
            <div class="failed-seed-row-actions">
              <button
                type="button"
                class="text-btn failed-seed-retry-one-btn"
                data-seed-ref="${escapeHtml(seedRef)}"
              >Retry</button>
              <button
                type="button"
                class="text-btn failed-seed-skip-one-btn"
                data-seed-ref="${escapeHtml(seedRef)}"
                title="Discard this failed paper so you can append a different one"
              >Skip</button>
              <span class="verdict-tag fail">Failed</span>
            </div>
          </div>
          <p class="failed-seed-original"><span class="muted">Original:</span> ${escapeHtml(seedRef)}</p>
          <p class="muted failed-seed-error">${escapeHtml(String(item.error || "Seed paper failed"))}</p>
          <label class="failed-seed-replace-label">Replace with another paper</label>
          <div class="failed-seed-retry-inputs">
            <input
              type="text"
              class="failed-seed-text-input"
              value="${escapeHtml(textValue)}"
              placeholder="Replacement title, DOI, arXiv ID, or URL"
              data-seed-ref="${escapeHtml(seedRef)}"
              ${stored?.paper_ref ? "disabled" : ""}
            />
            <label class="failed-seed-file-label">
              <input
                type="file"
                class="failed-seed-upload-input"
                accept=".pdf,.txt,.md,.tex"
                data-seed-ref="${escapeHtml(seedRef)}"
              />
              <span>Upload file</span>
            </label>
            ${
              hasReplacement
                ? `<button type="button" class="text-btn failed-seed-clear-btn" data-seed-ref="${escapeHtml(seedRef)}">Clear</button>`
                : ""
            }
          </div>
          <p class="muted failed-seed-override-status" data-seed-ref="${escapeHtml(seedRef)}">${escapeHtml(statusText)}</p>
        </div>
      `;
    })
    .join("");

  const expanded = failedSeedsPanelExpandedByRun.get(job.run_id) === true;
  return `
    <details class="summary-card failed-seeds-retry-card"${expanded ? " open" : ""}>
      <summary class="failed-summary-header failed-seeds-toggle">
        <strong class="failed-seeds-toggle-label">Failed seed papers (${failedSeeds.length})</strong>
        <div class="failed-summary-actions">
          <button type="button" class="text-btn failed-retry-btn" data-action="retry-failed">Retry all failed</button>
          <button type="button" class="text-btn failed-skip-all-btn" data-action="skip-all-failed">Skip all failed</button>
        </div>
      </summary>
      <div class="failed-seeds-panel-body">
        <p class="muted failed-continue-hint">
          ${escapeHtml(String(completedCount))} of ${escapeHtml(String(total))} papers completed.
          Replace a failed paper with another title/DOI/URL or PDF, then Retry — or Skip it and append a different paper afterward.
        </p>
        <div class="failed-seeds-list">${rows}</div>
      </div>
    </details>
  `;
}

function updateFailedSeedOverrideStatus(runId, seedRef) {
  const statusEl = resultContentEl?.querySelector(
    `.failed-seed-override-status[data-seed-ref="${CSS.escape(seedRef)}"]`,
  );
  if (!statusEl) return;
  const stored = failedSeedUploadOverrides.get(runId)?.[seedRef];
  statusEl.textContent = failedSeedOverrideStatus(runId, seedRef, stored);
}

function refreshFailedSeedRowControls(job, seedRef) {
  const row = resultContentEl?.querySelector(
    `.failed-seed-row[data-seed-ref="${CSS.escape(seedRef)}"]`,
  );
  if (!row || !job) return;
  const stored = failedSeedUploadOverrides.get(job.run_id)?.[seedRef];
  const textInput = row.querySelector(".failed-seed-text-input");
  const hasReplacement = Boolean(stored?.paper_ref || (stored?.query && stored.query !== seedRef));
  if (textInput) {
    if (stored?.paper_ref) {
      textInput.value = stored.title || stored.filename || stored.paper_ref;
      textInput.disabled = true;
    } else {
      textInput.value = stored?.query || "";
      textInput.disabled = false;
    }
  }
  let clearBtn = row.querySelector(".failed-seed-clear-btn");
  if (hasReplacement && !clearBtn) {
    clearBtn = document.createElement("button");
    clearBtn.type = "button";
    clearBtn.className = "text-btn failed-seed-clear-btn";
    clearBtn.dataset.seedRef = seedRef;
    clearBtn.textContent = "Clear";
    row.querySelector(".failed-seed-retry-inputs")?.appendChild(clearBtn);
    clearBtn.addEventListener("click", () => {
      clearFailedSeedOverrides(job.run_id, [seedRef]);
      refreshFailedSeedRowControls(job, seedRef);
      updateFailedSeedOverrideStatus(job.run_id, seedRef);
    });
  } else if (!hasReplacement && clearBtn) {
    clearBtn.remove();
  }
  updateFailedSeedOverrideStatus(job.run_id, seedRef);
}

async function skipFailedSeeds(job, seedRefs = null) {
  if (actionInFlight || !job?.run_id) return;
  const targets = seedRefs?.length
    ? seedRefs
    : getRetryableFailedSeeds(job).map((item) => String(item.seed_paper_ref || "")).filter(Boolean);
  if (!targets.length) return;
  const label =
    targets.length === 1
      ? `Skip failed paper and discard it?\n\n${targets[0]}\n\nYou can append a replacement afterward.`
      : `Skip ${targets.length} failed papers? You can append replacements afterward.`;
  if (!window.confirm(label)) return;

  setActionButtonsDisabled(true);
  try {
    const body = seedRefs?.length ? { seed_refs: seedRefs } : {};
    const updated = await fetchJson(`/api/runs/${encodeURIComponent(job.run_id)}/skip-failed-seeds`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    clearFailedSeedOverrides(job.run_id, seedRefs);
    await loadRuns();
    const fresh = jobCache.get(job.run_id) || updated;
    currentJob = fresh;
    renderResult(fresh);
    updateContinueButton(fresh);
    updateRerunButton(fresh);
    updateAppendJudgeButton(fresh);
    updateDeriveMultiAgentButton(fresh);
    updateDuplicateButton(fresh);
    updateStopButton(fresh);
  } catch (error) {
    alert(error.message);
  } finally {
    setActionButtonsDisabled(false);
  }
}

function bindFailedSeedsRetryPanel(job) {
  const panel = resultContentEl.querySelector(".failed-seeds-retry-card");
  if (panel) {
    panel.addEventListener("toggle", () => {
      if (!job?.run_id) return;
      failedSeedsPanelExpandedByRun.set(job.run_id, panel.open);
    });
  }
  // Clicks on header actions must not toggle the <details> panel.
  resultContentEl.querySelector(".failed-seeds-retry-card .failed-summary-actions")?.addEventListener(
    "click",
    (event) => {
      event.preventDefault();
      event.stopPropagation();
    },
  );
  resultContentEl.querySelector('[data-action="retry-failed"]')?.addEventListener("click", (event) => {
    event.preventDefault();
    event.stopPropagation();
    continueRun(job, { retryFailedOnly: true });
  });
  resultContentEl.querySelector('[data-action="skip-all-failed"]')?.addEventListener("click", (event) => {
    event.preventDefault();
    event.stopPropagation();
    skipFailedSeeds(job);
  });
  resultContentEl.querySelectorAll(".failed-seed-retry-one-btn").forEach((button) => {
    button.addEventListener("click", () => {
      const seedRef = button.dataset.seedRef || "";
      if (!seedRef) return;
      if (!validateFailedSeedRowInput(seedRef)) return;
      continueRun(job, { retryFailedOnly: true, seedRefs: [seedRef] });
    });
  });
  resultContentEl.querySelectorAll(".failed-seed-skip-one-btn").forEach((button) => {
    button.addEventListener("click", () => {
      const seedRef = button.dataset.seedRef || "";
      if (!seedRef) return;
      skipFailedSeeds(job, [seedRef]);
    });
  });
  resultContentEl.querySelectorAll(".failed-seed-clear-btn").forEach((button) => {
    button.addEventListener("click", () => {
      const seedRef = button.dataset.seedRef || "";
      if (!seedRef || !job?.run_id) return;
      clearFailedSeedOverrides(job.run_id, [seedRef]);
      refreshFailedSeedRowControls(job, seedRef);
    });
  });
  resultContentEl.querySelectorAll(".failed-seed-text-input").forEach((input) => {
    const seedRef = input.dataset.seedRef || "";
    input.addEventListener("change", () => {
      if (!job?.run_id || !seedRef) return;
      const text = input.value.trim();
      if (!text || text === seedRef) {
        const stored = failedSeedUploadOverrides.get(job.run_id)?.[seedRef];
        if (stored?.paper_ref) return;
        setFailedSeedTextOverride(job.run_id, seedRef, "");
        refreshFailedSeedRowControls(job, seedRef);
        return;
      }
      if (!looksLikePaperReference(text)) {
        alert("Enter a paper title, DOI, arXiv ID, or URL.");
        input.value = failedSeedUploadOverrides.get(job.run_id)?.[seedRef]?.query || "";
        return;
      }
      setFailedSeedTextOverride(job.run_id, seedRef, text);
      refreshFailedSeedRowControls(job, seedRef);
    });
    input.addEventListener("keydown", (event) => {
      if (event.key === "Enter") {
        event.preventDefault();
        input.blur();
        input.dispatchEvent(new Event("change"));
      }
    });
  });
  resultContentEl.querySelectorAll(".failed-seed-upload-input").forEach((input) => {
    input.addEventListener("change", async () => {
      const file = input.files?.[0];
      const seedRef = input.dataset.seedRef || "";
      if (!file || !seedRef || !job?.run_id) return;
      const row = input.closest(".failed-seed-row");
      const statusEl = row?.querySelector(".failed-seed-override-status");
      if (statusEl) statusEl.textContent = "Uploading…";
      try {
        const [uploaded] = await uploadPapersBatch([file]);
        setFailedSeedOverride(job.run_id, seedRef, uploaded);
        refreshFailedSeedRowControls(job, seedRef);
      } catch (error) {
        if (statusEl) statusEl.textContent = "Upload failed";
        alert(error.message);
        input.value = "";
      }
    });
  });
}

function canAppendSeedPapers(job) {
  return Boolean(
    job &&
    job.status === "completed" &&
    isReconstructionBenchmarkJob(job) &&
    !isRunActive(job) &&
    !getRetryableFailedSeeds(job).length &&
    !isInterruptedAppendRun(job) &&
    getJobResults(job).length,
  );
}

function getAppendSeedDraft(runId) {
  return appendSeedDrafts.get(runId) || "";
}

function setAppendSeedDraft(runId, value) {
  const text = String(value || "");
  if (!text.trim()) {
    appendSeedDrafts.delete(runId);
    return;
  }
  appendSeedDrafts.set(runId, text);
}

function collectAppendSeedPapers(job, rawText) {
  const knownKeys = collectKnownSeedIdentityKeys(job);
  const lines = parseSeedPapers(rawText);
  return dedupeSeedRefLines(lines, knownKeys);
}

function renderAppendSeedsPanel(job) {
  if (!canAppendSeedPapers(job)) return "";
  const existingCount = getJobSeedPapers(job).length;
  const draft = escapeHtml(getAppendSeedDraft(job.run_id));
  return `
    <div class="summary-card append-seeds-card">
      <div class="append-seeds-header">
        <strong>Append seed papers</strong>
      </div>
      <p class="muted append-seeds-hint">
        Add more papers to this benchmark run (${existingCount} already included). Duplicates are skipped automatically.
      </p>
      <textarea
        class="append-seeds-input"
        rows="4"
        placeholder="One title, DOI, URL, or arXiv ID per line…"
      >${draft}</textarea>
      <div class="append-seeds-actions">
        <label class="append-seeds-file-label">
          <input
            type="file"
            class="append-seeds-csv-input"
            accept=".csv,text/csv"
          />
          <span>Import CSV</span>
        </label>
        <button type="button" class="text-btn append-seeds-submit-btn" data-action="append-seeds">
          Append &amp; run
        </button>
      </div>
      <p class="muted append-seeds-status"></p>
    </div>
  `;
}

function bindAppendSeedsPanel(job) {
  const textarea = resultContentEl?.querySelector(".append-seeds-input");
  const statusEl = resultContentEl?.querySelector(".append-seeds-status");
  textarea?.addEventListener("input", () => {
    setAppendSeedDraft(job.run_id, textarea.value);
  });
  resultContentEl
    ?.querySelector('[data-action="append-seeds"]')
    ?.addEventListener("click", () => {
      appendSeedPapers(job, textarea?.value || getAppendSeedDraft(job.run_id));
    });
  resultContentEl?.querySelector(".append-seeds-csv-input")?.addEventListener("change", async (event) => {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file || !textarea) return;
    if (statusEl) statusEl.textContent = `Importing ${file.name}…`;
    try {
      const formData = new FormData();
      formData.append("file", file);
      const response = await fetch("/api/seed-papers/import-csv", {
        method: "POST",
        body: formData,
      });
      if (!response.ok) {
        let detail = await response.text();
        try {
          const parsed = JSON.parse(detail);
          detail = parsed.detail || detail;
        } catch {
          /* keep text */
        }
        throw new Error(detail || `Import failed: ${response.status}`);
      }
      const payload = await response.json();
      const titles = payload.titles || [];
      const existing = collectKnownSeedIdentityKeys(job);
      const draftLines = parseSeedPapers(textarea.value || getAppendSeedDraft(job.run_id));
      const merged = dedupeSeedRefLines([...draftLines, ...titles], existing);
      const nextValue = merged.join("\n");
      textarea.value = nextValue;
      setAppendSeedDraft(job.run_id, nextValue);
      if (statusEl) {
        statusEl.textContent = merged.length
          ? `Ready to append ${merged.length} new title(s).`
          : "All CSV titles are already in this run.";
      }
    } catch (error) {
      if (statusEl) statusEl.textContent = "";
      alert(error.message);
    }
  });
}

async function appendSeedPapers(job, rawText) {
  if (!canAppendSeedPapers(job) || actionInFlight) return;
  const seedPapers = collectAppendSeedPapers(job, rawText);
  if (!seedPapers.length) {
    alert("Enter at least one new seed paper that is not already in this run.");
    return;
  }

  setActionButtonsDisabled(true);
  try {
    const resumed = await fetchJson(`/api/runs/${encodeURIComponent(job.run_id)}/append-seeds`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ seed_papers: seedPapers }),
    });
    setAppendSeedDraft(job.run_id, "");
    const cached = jobCache.get(job.run_id) || job;
    const merged = {
      ...cached,
      ...resumed,
      events: cached.events || resumed.events || [],
      results: cached.results?.length ? cached.results : resumed.results,
      continuable: false,
      retryable_failed_seeds: [],
      progress_message: resumed.progress_message || `Appending ${seedPapers.length} seed paper(s)`,
    };
    await loadRuns();
    await resumeActiveRun(merged);
  } catch (error) {
    alert(error.message);
  } finally {
    setActionButtonsDisabled(false);
    updateContinueButton(currentJob);
    updateRerunButton(currentJob);
    updateAppendJudgeButton(currentJob);
    updateDeriveMultiAgentButton(currentJob);
    updateDuplicateButton(currentJob);
    updateStopButton(currentJob);
  }
}

function isInterruptedAppendRun(job) {
  if (!job || job.status !== "completed") return false;
  const events = job.events || [];
  for (let index = events.length - 1; index >= 0; index -= 1) {
    const event = events[index];
    if (event.event_type === "run_continued" && event.payload?.append_mode) {
      return !events.slice(index + 1).some((item) => item.event_type === "benchmark_completed");
    }
  }
  return Boolean(job.continuable && job.progress_message?.toLowerCase().includes("append"));
}

function isRunContinuable(job) {
  if (!job || isRunActive(job)) return false;
  if (isRetryFailedRun(job) || isInterruptedAppendRun(job)) return true;
  if (typeof job.continuable === "boolean") return job.continuable;
  if (job.status !== "failed" && job.status !== "cancelled") return false;
  if (isReconstructionBenchmarkJob(job)) {
    if (job.result || job.results?.length) return false;
    const events = job.events || [];
    return events.some(
      (event) =>
        event.event_type === "references_resolved" ||
        event.event_type === "reconstruction_judged"
    );
  }
  if (getJobSeedPapers(job).length > 1) return false;
  if (job.result || job.results?.length) return false;
  const events = job.events || [];
  if (!events.some((event) => event.event_type === "run_started")) return false;
  return events.some(
    (event) =>
      event.event_type === "session_completed" ||
      event.event_type === "idea_generated" ||
      event.event_type === "reconstruction_judged" ||
      event.event_type === "hypotheses_generated"
  );
}

function setLaunchProgress(state) {
  if (!startBtn) return;
  const { phase, resolved = 0, total = 0, current = "" } = state || {};
  if (!phase) {
    clearLaunchProgress();
    return;
  }
  startBtn.classList.add("is-resolving");
  startBtn.disabled = true;
  const pct = total > 0 ? Math.round((resolved / total) * 100) : 0;
  const reconstructionMode = isReconstructionMode(getSelectedInputMode());
  if (phase === "prechecking") {
    startBtn.textContent = `Prechecking seeds ${resolved}/${total} (${pct}%)`;
    if (launchProgressEl) {
      launchProgressEl.classList.remove("hidden");
      launchProgressEl.textContent = current
        ? `Prechecking: ${current}`
        : `Checking ${total} seed paper(s)…`;
    }
    return;
  }
  if (phase === "resolving") {
    startBtn.textContent = reconstructionMode
      ? `Resolving papers ${resolved}/${total} (${pct}%)`
      : `Resolving seeds ${resolved}/${total} (${pct}%)`;
    if (launchProgressEl) {
      launchProgressEl.classList.remove("hidden");
      launchProgressEl.textContent = current
        ? `Resolving: ${current}`
        : `Preparing ${total} paper(s)…`;
    }
    return;
  }
  if (phase === "launching") {
    startBtn.textContent = reconstructionMode ? "Launching reconstruction…" : "Launching…";
    if (launchProgressEl) {
      launchProgressEl.classList.remove("hidden");
      launchProgressEl.textContent = "Starting benchmark run…";
    }
  }
}

function clearLaunchProgress() {
  if (!startBtn) return;
  startBtn.classList.remove("is-resolving");
  if (launchProgressEl) {
    launchProgressEl.classList.add("hidden");
    launchProgressEl.textContent = "";
  }
  const mode = getSelectedInputMode();
  startBtn.textContent = isReconstructionMode(mode) ? "Launch Reconstruction" : "Launch Generation";
}

function showPausedPrecheckProgress(summary) {
  if (!startBtn) return;
  startBtn.classList.remove("is-resolving");
  const mode = getSelectedInputMode();
  startBtn.textContent = isReconstructionMode(mode) ? "Launch Reconstruction" : "Launch Generation";
  const checked = summary?.checked_count ?? 0;
  const total = summary?.total ?? 0;
  const ready = summary?.ready_count ?? 0;
  const readyPct = Math.round((summary?.ready_ratio || 0) * 100);
  if (launchProgressEl) {
    launchProgressEl.classList.remove("hidden");
    launchProgressEl.textContent = summary?.launch_ready
      ? `Paused at ${checked}/${total} (${ready} ready, ${readyPct}%). Continue precheck, or Launch with ready seeds.`
      : `Paused at ${checked}/${total} (${ready} ready, ${readyPct}%). Click Continue to resume precheck.`;
  }
  setPrecheckControlVisibility({ running: false, paused: true });
}

async function resolveSeedPapersBatch(seedPapers, onProgress) {
  const response = await fetch("/api/seed-papers/resolve-batch", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ seed_papers: seedPapers }),
  });
  if (!response.ok) {
    let detail = await response.text();
    try {
      const parsed = JSON.parse(detail);
      detail = parsed.detail || detail;
    } catch {
      /* keep text */
    }
    throw new Error(detail || `Resolve failed: ${response.status}`);
  }
  if (!response.body) {
    throw new Error("Resolve failed: empty response body");
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let titles = null;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const parts = buffer.split("\n\n");
    buffer = parts.pop() || "";
    for (const part of parts) {
      const line = part.split("\n").find((row) => row.startsWith("data: "));
      if (!line) continue;
      const event = JSON.parse(line.slice(6));
      if (event.type === "error") {
        throw new Error(event.message || "Failed to resolve seed papers");
      }
      if (event.type === "complete") {
        titles = event.titles;
      }
      onProgress?.(event);
    }
  }
  if (!titles) {
    throw new Error("Seed paper resolution did not complete");
  }
  return titles;
}

function seedPapersKey(seedPapers) {
  return (seedPapers || []).join("\n");
}

function summarizeMergedPrecheckResults(results, total, { paused = false } = {}) {
  const cleaned = (results || []).filter(Boolean);
  const readyCount = cleaned.filter((item) => item.ready).length;
  const readyRatio = total > 0 ? readyCount / total : 0;
  const launchReady = readyCount > 0 && readyRatio >= SEED_PRECHECK_MIN_READY_RATIO;
  return {
    type: paused ? "paused" : "complete",
    paused,
    total,
    ready_count: readyCount,
    failed_count: cleaned.length - readyCount,
    checked_count: cleaned.length,
    ready_ratio: readyRatio,
    all_ready: readyCount === total && total > 0 && !paused,
    launch_ready: launchReady,
    min_ready_ratio: SEED_PRECHECK_MIN_READY_RATIO,
    results: cleaned,
  };
}

function setPrecheckControlVisibility({ running = false, paused = false } = {}) {
  if (precheckPauseBtn) {
    precheckPauseBtn.classList.toggle("hidden", !running);
    precheckPauseBtn.disabled = !running;
  }
  if (precheckContinueBtn) {
    precheckContinueBtn.classList.toggle("hidden", !paused);
    precheckContinueBtn.disabled = !paused;
  }
}

function readPersistedPrecheckSession() {
  try {
    const raw = localStorage.getItem(PRECHECK_SESSION_STORAGE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw);
    if (!parsed || !Array.isArray(parsed.seedPapers) || !Array.isArray(parsed.results)) {
      return null;
    }
    return parsed;
  } catch {
    return null;
  }
}

function persistPrecheckSession() {
  try {
    if (!precheckSession) {
      localStorage.removeItem(PRECHECK_SESSION_STORAGE_KEY);
      return;
    }
    const status =
      precheckSession.status === "running" ? "paused" : precheckSession.status || "paused";
    localStorage.setItem(
      PRECHECK_SESSION_STORAGE_KEY,
      JSON.stringify({
        seedKey: precheckSession.seedKey,
        seedPapers: precheckSession.seedPapers,
        results: precheckSession.results,
        status,
        updatedAt: Date.now(),
      })
    );
  } catch {
    /* ignore quota / private mode */
  }
}

function clearPrecheckSession({ clearStorage = true } = {}) {
  precheckSession?.abortController?.abort();
  precheckSession = null;
  if (clearStorage) {
    try {
      localStorage.removeItem(PRECHECK_SESSION_STORAGE_KEY);
    } catch {
      /* ignore */
    }
  }
  setPrecheckControlVisibility();
}

function checkedSeedRefSet(results) {
  return new Set(
    (results || [])
      .map((item) => String(item?.seed_ref || "").trim())
      .filter(Boolean)
  );
}

function uncheckedSeedPapers(seedPapers, results) {
  const done = checkedSeedRefSet(results);
  return (seedPapers || []).filter((paper) => !done.has(String(paper || "").trim()));
}

function upsertPrecheckResults(session, results, { offset = 0 } = {}) {
  if (!session) return;
  const byRef = new Map(
    (session.results || []).map((item) => [String(item.seed_ref || "").trim(), item])
  );
  for (let i = 0; i < (results || []).length; i += 1) {
    const item = results[i];
    const seedRef = String(item?.seed_ref || "").trim();
    if (!seedRef) continue;
    byRef.set(seedRef, {
      ...item,
      seed_ref: seedRef,
      index: item.index ?? offset + i,
    });
  }
  // Keep results ordered by current seedPapers list when possible.
  const ordered = [];
  const seen = new Set();
  for (let i = 0; i < session.seedPapers.length; i += 1) {
    const ref = String(session.seedPapers[i] || "").trim();
    const hit = byRef.get(ref);
    if (hit) {
      ordered.push({ ...hit, index: i });
      seen.add(ref);
    }
  }
  for (const [ref, item] of byRef.entries()) {
    if (!seen.has(ref)) {
      ordered.push(item);
    }
  }
  session.results = ordered;
  session.nextIndex = ordered.length;
  persistPrecheckSession();
}

function ensurePrecheckSession(seedPapers) {
  const key = seedPapersKey(seedPapers);
  if (precheckSession && precheckSession.seedKey === key) {
    return precheckSession;
  }

  const persisted = readPersistedPrecheckSession();
  let results = [];
  let status = "idle";

  if (persisted) {
    if (persisted.seedKey === key) {
      results = Array.isArray(persisted.results) ? persisted.results : [];
      status = persisted.status === "complete" ? "complete" : "paused";
    } else if (Array.isArray(persisted.results) && persisted.results.length) {
      // Reuse per-seed hits when the list changed but overlaps.
      const byRef = new Map(
        persisted.results.map((item) => [String(item?.seed_ref || "").trim(), item])
      );
      results = seedPapers
        .map((paper, index) => {
          const hit = byRef.get(String(paper || "").trim());
          return hit ? { ...hit, index, seed_ref: String(paper || "").trim() } : null;
        })
        .filter(Boolean);
      status = results.length ? "paused" : "idle";
    }
  }

  precheckSession = {
    seedKey: key,
    seedPapers: [...seedPapers],
    results,
    nextIndex: results.length,
    status,
    abortController: null,
  };
  persistPrecheckSession();
  return precheckSession;
}

function getCachedPrecheckSummary(seedPapers) {
  const session = ensurePrecheckSession(seedPapers);
  if (!session.results.length && session.status === "idle") return null;
  if (session.status === "complete") {
    return summarizeMergedPrecheckResults(session.results, seedPapers.length);
  }
  if (session.results.length) {
    const remaining = uncheckedSeedPapers(seedPapers, session.results);
    return summarizeMergedPrecheckResults(session.results, seedPapers.length, {
      paused: remaining.length > 0,
    });
  }
  return null;
}

function restorePrecheckSessionUi() {
  const persisted = readPersistedPrecheckSession();
  if (!persisted?.results?.length) return;
  precheckSession = {
    seedKey: persisted.seedKey,
    seedPapers: [...(persisted.seedPapers || [])],
    results: [...persisted.results],
    nextIndex: persisted.results.length,
    status: persisted.status === "complete" ? "complete" : "paused",
    abortController: null,
  };
  const summary = summarizeMergedPrecheckResults(
    precheckSession.results,
    precheckSession.seedPapers.length,
    { paused: precheckSession.status !== "complete" }
  );
  renderSeedPrecheckPanel(summary);
  if (precheckSession.status === "paused") {
    showPausedPrecheckProgress(summary);
  } else if (summary.launch_ready && launchProgressEl) {
    launchProgressEl.classList.remove("hidden");
    const readyPct = Math.round((summary.ready_ratio || 0) * 100);
    launchProgressEl.textContent = `Cached precheck: ${summary.ready_count}/${summary.total} ready (${readyPct}%). Click Launch Reconstruction to start.`;
  }
}

async function precheckSeedPapersBatch(seedPapers, onProgress, { signal } = {}) {
  let response;
  try {
    response = await fetch("/api/seed-papers/precheck-batch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ seed_papers: seedPapers }),
      signal,
    });
  } catch (error) {
    if (signal?.aborted || error?.name === "AbortError") {
      return {
        type: "paused",
        paused: true,
        total: seedPapers.length,
        results: [],
        ready_count: 0,
        failed_count: 0,
      };
    }
    // Network failure before any bytes: pause with empty batch progress so
    // the caller keeps earlier cached results and can retry remaining seeds.
    return {
      type: "paused",
      paused: true,
      interrupted: true,
      message: error?.message || "Network error during seed precheck",
      total: seedPapers.length,
      results: [],
      ready_count: 0,
      failed_count: 0,
    };
  }
  if (!response.ok) {
    let detail = await response.text();
    try {
      const parsed = JSON.parse(detail);
      detail = parsed.detail || detail;
    } catch {
      /* keep text */
    }
    throw new Error(detail || `Precheck failed: ${response.status}`);
  }
  if (!response.body) {
    throw new Error("Precheck failed: empty response body");
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let summary = null;
  const collected = [];

  const abortReader = () => {
    reader.cancel().catch(() => {});
  };
  signal?.addEventListener("abort", abortReader, { once: true });

  const pausedPayload = (extra = {}) => ({
    type: "paused",
    paused: true,
    total: seedPapers.length,
    results: collected,
    ready_count: collected.filter((item) => item.ready).length,
    failed_count: collected.filter((item) => !item.ready).length,
    ...extra,
  });

  try {
    while (true) {
      if (signal?.aborted) {
        return pausedPayload();
      }
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const parts = buffer.split("\n\n");
      buffer = parts.pop() || "";
      for (const part of parts) {
        const line = part.split("\n").find((row) => row.startsWith("data: "));
        if (!line) continue;
        const event = JSON.parse(line.slice(6));
        if (event.type === "error") {
          throw new Error(event.message || "Failed to precheck seed papers");
        }
        if (event.type === "checked") {
          collected.push({
            seed_ref: event.seed_ref,
            index: event.index,
            ready: event.ready,
            resolved: event.resolved,
            has_doi: event.has_doi,
            doi: event.doi,
            paper_id: event.paper_id,
            title: event.title,
            online_ref_count: event.online_ref_count,
            step_a_visible_count: event.step_a_visible_count,
            step_a_cutoff: event.step_a_cutoff,
            min_required: event.min_required,
            issues: event.issues || [],
            suggestion: event.suggestion,
            from_cache: event.from_cache,
          });
        }
        if (event.type === "complete") {
          summary = event;
        }
        if (event.type === "paused") {
          summary = {
            ...event,
            paused: true,
            results: event.results?.length ? event.results : collected,
          };
        }
        onProgress?.(event);
      }
    }
  } catch (error) {
    if (signal?.aborted || error?.name === "AbortError") {
      return pausedPayload();
    }
    // Truncated streams / mid-flight network drops: keep checked items.
    return pausedPayload({
      interrupted: true,
      message: error?.message || "Seed precheck interrupted",
    });
  } finally {
    signal?.removeEventListener("abort", abortReader);
  }

  if (summary) {
    return summary;
  }
  if (signal?.aborted || collected.length) {
    return pausedPayload({ interrupted: !signal?.aborted });
  }
  throw new Error("Seed precheck did not complete");
}

async function runResumableSeedPrecheck(seedPapers, onProgress) {
  const session = ensurePrecheckSession(seedPapers);
  session.status = "running";
  setPrecheckControlVisibility({ running: true, paused: false });
  persistPrecheckSession();

  try {
    while (true) {
      const remaining = uncheckedSeedPapers(seedPapers, session.results);
      if (!remaining.length) {
        break;
      }

      const controller = new AbortController();
      session.abortController = controller;
      const checkedBefore = session.results.length;

      const batch = await precheckSeedPapersBatch(
        remaining,
        (event) => {
          if (event.type === "checked") {
            upsertPrecheckResults(session, [
              {
                seed_ref: event.seed_ref,
                index: checkedBefore + (event.index ?? 0),
                ready: event.ready,
                resolved: event.resolved,
                has_doi: event.has_doi,
                doi: event.doi,
                paper_id: event.paper_id,
                title: event.title,
                online_ref_count: event.online_ref_count,
                step_a_visible_count: event.step_a_visible_count,
                step_a_cutoff: event.step_a_cutoff,
                min_required: event.min_required,
                issues: event.issues || [],
                suggestion: event.suggestion,
                from_cache: event.from_cache,
              },
            ]);
          }
          if (event.type === "progress" || event.type === "checked") {
            onProgress?.({
              ...event,
              checked: session.results.length,
              total: seedPapers.length,
              index: session.results.length - (event.type === "checked" ? 1 : 0),
            });
          }
        },
        { signal: controller.signal }
      );

      const batchResults = Array.isArray(batch.results) ? batch.results : [];
      if (batchResults.length) {
        upsertPrecheckResults(session, batchResults);
      }

      if (batch.paused || batch.type === "paused") {
        session.status = "paused";
        persistPrecheckSession();
        return summarizeMergedPrecheckResults(session.results, seedPapers.length, {
          paused: true,
        });
      }

      // Completed this remaining batch.
      if (!uncheckedSeedPapers(seedPapers, session.results).length) {
        break;
      }
      // Safety: avoid tight loop if server returns empty complete for remaining.
      if (!batchResults.length) {
        session.status = "paused";
        persistPrecheckSession();
        return summarizeMergedPrecheckResults(session.results, seedPapers.length, {
          paused: true,
        });
      }
    }

    session.status = "complete";
    persistPrecheckSession();
    return summarizeMergedPrecheckResults(session.results, seedPapers.length);
  } catch (error) {
    session.status = "paused";
    persistPrecheckSession();
    if (session.results.length) {
      return summarizeMergedPrecheckResults(session.results, seedPapers.length, {
        paused: true,
      });
    }
    throw error;
  } finally {
    session.abortController = null;
    setPrecheckControlVisibility({
      running: false,
      paused: session.status === "paused",
    });
  }
}

function setActionButtonsDisabled(disabled) {
  actionInFlight = disabled;
  if (startBtn) {
    startBtn.disabled = disabled || getSelectedModels().length < getRequiredMinModels();
  }
  if (continueBtn) {
    continueBtn.disabled = disabled || !isRunContinuable(currentJob);
    continueBtn.classList.toggle("is-loading", disabled && isRunContinuable(currentJob));
    const retryFailed = isRetryFailedRun(currentJob);
    const resumeAppend = isInterruptedAppendRun(currentJob);
    continueBtn.textContent =
      disabled && isRunContinuable(currentJob)
        ? retryFailed
          ? "Retrying"
          : resumeAppend
            ? "Continuing"
            : "Continuing"
        : retryFailed
          ? "Retry failed"
          : resumeAppend
            ? "Continue append"
            : "Continue";
  }
  if (rerunBtn) {
    rerunBtn.disabled = disabled || !isRunRerunnable(currentJob);
    rerunBtn.classList.toggle("is-loading", disabled && isRunRerunnable(currentJob));
    rerunBtn.textContent = disabled && isRunRerunnable(currentJob) ? "Starting" : "Rerun";
  }
  if (duplicateBtn) {
    duplicateBtn.disabled = disabled || !isRunDuplicable(currentJob);
    duplicateBtn.classList.toggle("is-loading", disabled && isRunDuplicable(currentJob));
    duplicateBtn.textContent = disabled && isRunDuplicable(currentJob) ? "Duplicating" : "Duplicate";
  }
  if (deriveMultiAgentBtn) {
    const canDerive = isDeriveMultiAgentAvailable(currentJob);
    deriveMultiAgentBtn.disabled = disabled || !canDerive;
    deriveMultiAgentBtn.classList.toggle("is-loading", disabled && canDerive);
    if (!(disabled && canDerive)) {
      deriveMultiAgentBtn.textContent = "Derive Multi-agent";
    }
  }
}

function runErrorText(job) {
  if (job?.error) return job.error;
  const failedEvent = (job?.events || []).find((event) => event.event_type === "run_failed");
  return failedEvent?.payload?.error || "Unknown error";
}

function getUserPrompt(job) {
  if (!job) return null;
  const direct = String(job.user_prompt || "").trim();
  if (direct) return direct;
  const started = (job.events || []).find((event) => event.event_type === "run_started");
  const fromEvent = String(started?.payload?.user_prompt || "").trim();
  return fromEvent || null;
}

function renderRunMetaPaperLink(source) {
  const title = escapeHtml(source.title);
  if (source.viewUrl) {
    return `<button type="button" class="run-meta-paper-link" data-view-url="${escapeHtml(source.viewUrl)}" data-title="${title}">${title}</button>`;
  }
  if (source.href) {
    return `<a class="run-meta-paper-link" href="${escapeHtml(source.href)}" target="_blank" rel="noopener noreferrer">${title}</a>`;
  }
  return `<span class="run-meta-paper-text">${title}</span>`;
}

function renderSeedPaperListItems(sources, startIndex = 0) {
  return sources
    .map(
      (source, offset) =>
        `<li value="${startIndex + offset + 1}">${renderRunMetaPaperLink(source)}</li>`
    )
    .join("");
}

function renderRunMetaSeedPapersHtml(job) {
  const sources = collectSeedSources(job);
  if (!sources.length) {
    return "";
  }
  if (sources.length === 1) {
    return `
      <div class="run-meta-seed-papers">
        <div class="run-meta-label">Seed papers</div>
        <div class="run-meta-paper-list">${renderRunMetaPaperLink(sources[0])}</div>
      </div>
    `;
  }

  const canCollapse = sources.length > SEED_PAPERS_COLLAPSE_EDGE * 2;
  const expanded = canCollapse && seedPapersExpandedByRun.get(job?.run_id) === true;
  if (!canCollapse || expanded) {
    const collapseControl = canCollapse
      ? `<button type="button" class="run-meta-paper-collapse-toggle" data-action="toggle-seed-papers" aria-expanded="true">
          <span class="run-meta-paper-collapse-label">Show less</span>
        </button>`
      : "";
    return `
      <div class="run-meta-seed-papers${canCollapse ? " is-expanded" : ""}">
        <div class="run-meta-label">Seed papers</div>
        <ol class="run-meta-paper-list run-meta-paper-list-multi">
          ${renderSeedPaperListItems(sources)}
        </ol>
        ${collapseControl}
      </div>
    `;
  }

  const head = sources.slice(0, SEED_PAPERS_COLLAPSE_EDGE);
  const tail = sources.slice(-SEED_PAPERS_COLLAPSE_EDGE);
  const middle = sources.slice(SEED_PAPERS_COLLAPSE_EDGE, -SEED_PAPERS_COLLAPSE_EDGE);
  const hiddenCount = middle.length;
  const previewLines = middle
    .slice(0, 3)
    .map((source) => `<div class="run-meta-paper-expand-line">${escapeHtml(source.title)}</div>`)
    .join("");

  return `
    <div class="run-meta-seed-papers is-collapsed">
      <div class="run-meta-label">Seed papers</div>
      <ol class="run-meta-paper-list run-meta-paper-list-multi">
        ${renderSeedPaperListItems(head)}
      </ol>
      <button
        type="button"
        class="run-meta-paper-expand"
        data-action="toggle-seed-papers"
        aria-expanded="false"
        aria-label="Show ${hiddenCount} more seed papers"
      >
        <span class="run-meta-paper-expand-preview" aria-hidden="true">${previewLines}</span>
        <span class="run-meta-paper-expand-label">Show ${hiddenCount} more</span>
      </button>
      <ol class="run-meta-paper-list run-meta-paper-list-multi" start="${sources.length - SEED_PAPERS_COLLAPSE_EDGE + 1}">
        ${renderSeedPaperListItems(tail, sources.length - SEED_PAPERS_COLLAPSE_EDGE)}
      </ol>
    </div>
  `;
}

function resolveJobSeedCsv(job) {
  const filename = String(job?.seed_csv_filename || "").trim();
  const csvId = String(job?.seed_csv_id || "").trim();
  if (filename || csvId) {
    return { filename: filename || "seeds.csv", csvId };
  }
  const events = job?.events || [];
  const fromEvent =
    events.find((event) => event.event_type === "run_started") ||
    events.find((event) => event.event_type === "seed_precheck_started");
  const fromEventName = String(fromEvent?.payload?.seed_csv_filename || "").trim();
  const fromEventId = String(fromEvent?.payload?.seed_csv_id || "").trim();
  if (!fromEventName && !fromEventId) return null;
  return { filename: fromEventName || "seeds.csv", csvId: fromEventId };
}

function renderRunMetaSeedCsvHtml(job) {
  const csv = resolveJobSeedCsv(job);
  if (!csv) return "";
  const viewUrl = job?.run_id
    ? `/api/runs/${encodeURIComponent(job.run_id)}/seed-csv`
    : csv.csvId
      ? `/api/seed-papers/csv/${encodeURIComponent(csv.csvId)}/file`
      : null;
  const linkHtml = viewUrl
    ? `<button type="button" class="run-meta-paper-link" data-view-url="${escapeHtml(viewUrl)}" data-title="${escapeHtml(csv.filename)}">${escapeHtml(csv.filename)}</button>`
    : `<span class="run-meta-paper-text">${escapeHtml(csv.filename)}</span>`;
  return `
    <div class="run-meta-seed-csv">
      <div class="run-meta-label">Uploaded CSV</div>
      <div class="run-meta-paper-list">${linkHtml}</div>
    </div>
  `;
}

function renderRunMeta(job) {
  const participants = job.selected_models?.length
    ? job.selected_models
    : Object.values(job.result?.participants || {});

  const participantTags = participants
    .map((modelId) => `<span class="tag model" title="${modelId}">${modelId.split("/").pop()}</span>`)
    .join("");

  const active = isRunActive(job);
  const statusHtml = active
    ? `<div class="run-meta-actions">
        <span class="status-badge ${escapeHtml(job.status || "running")}">${escapeHtml(job.status || "running")}</span>
        <button type="button" class="stop-btn stop-btn-inline" data-action="stop">Stop</button>
      </div>`
    : `<span class="status-badge ${escapeHtml(job.status || "idle")}">${escapeHtml(job.status || "—")}</span>`;

  const userPrompt = getUserPrompt(job);
  const userPromptHtml = userPrompt
    ? `
    <div class="run-meta-prompt">
      <div class="run-meta-label">Research direction</div>
      <div class="run-meta-prompt-text">${escapeHtml(userPrompt)}</div>
    </div>
  `
    : "";

  const { evaluationMode, cutoffDate, windowDays } = resolveRunEvaluationContext(job);
  const inputMode = resolveJobInputMode(job);
  const inputModeHtml = `
    <div class="run-meta-input-mode">
      <div class="run-meta-label">Input mode</div>
      <div class="run-meta-mode-value">
        <span class="run-mode-badge run-mode-badge--${inputMode}">${escapeHtml(formatInputModeLabel(inputMode))}</span>
      </div>
    </div>
  `;
  const windowEnd =
    cutoffDate && windowDays ? addDaysToIsoDate(cutoffDate, windowDays) : null;
  const evaluationModeHtml = isReconstructionMode(inputMode)
    ? `
    <div class="run-meta-evaluation">
      <div class="run-meta-label">Evaluation</div>
      <div>LLM-as-a-Judge</div>
    </div>
  `
    : evaluationMode === "hindsight"
      ? `
    <div class="run-meta-evaluation">
      <div class="run-meta-label">Evaluation</div>
      <div>HindSight mode · cutoff ${escapeHtml(cutoffDate || "—")}${windowEnd ? ` → ${escapeHtml(windowEnd)}` : ""} · ${escapeHtml(String(windowDays))} days</div>
    </div>
  `
      : `
    <div class="run-meta-evaluation">
      <div class="run-meta-label">Evaluation</div>
      <div>Default mode · LLM reviewers + Swiss tournament</div>
    </div>
  `;

  runMetaEl.innerHTML = `
    ${renderRunMetaSeedPapersHtml(job)}
    ${renderRunMetaSeedCsvHtml(job)}
    ${userPromptHtml}
    ${inputModeHtml}
    ${evaluationModeHtml}
    <div class="run-meta-grid">
      <div>
        <div class="run-meta-label">Run ID</div>
        <div>${job.run_id}</div>
      </div>
      <div>
        <div class="run-meta-label">Status</div>
        ${statusHtml}
      </div>
      <div>
        <div class="run-meta-label">Started</div>
        <div>${formatTime(job.created_at)}</div>
      </div>
      <div>
        <div class="run-meta-label">Duration</div>
        <div>${formatDuration(getJobDurationSeconds(job))}</div>
      </div>
    </div>
    <div style="margin-top:12px;">
      <div class="run-meta-label">Models (${participants.length})</div>
      <div class="participant-tags">${participantTags || '<span class="muted">—</span>'}</div>
    </div>
  `;

  runMetaEl.querySelectorAll(".run-meta-paper-link[data-view-url]").forEach((link) => {
    link.addEventListener("mouseenter", () => {
      if (link.dataset.viewUrl) prefetchPaperView(link.dataset.viewUrl);
    });
  });

  runMetaEl.querySelectorAll('[data-action="toggle-seed-papers"]').forEach((button) => {
    button.addEventListener("click", () => {
      const runId = job?.run_id;
      if (!runId) return;
      seedPapersExpandedByRun.set(runId, seedPapersExpandedByRun.get(runId) !== true);
      renderRunMeta(job);
    });
  });

  runMetaEl.querySelector('[data-action="stop"]')?.addEventListener("click", () => {
    stopRun(job);
  });
}

function resolveJobInputMode(job) {
  const resolved = resolveInputMode(job);
  if (resolved === "reconstruction") return resolved;
  return resolveInputMode(runSummariesById.get(job?.run_id));
}

function setInputMode(mode) {
  const value = isReconstructionMode(mode) ? "reconstruction" : "generation";
  const input = document.querySelector(`input[name="input_mode"][value="${value}"]`);
  if (input) {
    input.checked = true;
  }
  updateInputModeUI();
}

function getRerunParams(job) {
  const seedPapers = getRerunSeedPapers(job);
  const userPrompt = getUserPrompt(job);
  const started = (job.events || []).find((event) => event.event_type === "run_started");
  const inputMode = resolveJobInputMode(job);

  let models = job.selected_models?.length ? [...job.selected_models] : [];
  if (!models.length && job.result?.participants) {
    models = Object.values(job.result.participants);
  }
  if (!models.length && job.results?.[0]?.participants) {
    models = Object.values(job.results[0].participants);
  }
  if (!models.length && started?.payload?.participants) {
    models = Object.values(started.payload.participants);
  }

  const evaluationContext = resolveRunEvaluationContext(job);

  return {
    seedPapers,
    models,
    userPrompt,
    inputMode,
    evaluationMode: evaluationContext.evaluationMode,
    cutoffDate: evaluationContext.cutoffDate,
    hindsightGroundTruthDays: evaluationContext.windowDays,
    judgeModelIds: getBenchmarkJudgeModelIds(job),
  };
}

function updateStopButton(job) {
  if (!stopBtn) return;
  const show = isRunActive(job);
  stopBtn.classList.toggle("hidden", !show);
  stopBtn.disabled = !show || actionInFlight;
}

function updateContinueButton(job) {
  if (!continueBtn) return;
  const show = isRunContinuable(job);
  continueBtn.classList.toggle("hidden", !show);
  continueBtn.disabled = !show || actionInFlight;
  if (!actionInFlight) {
    continueBtn.textContent = isRetryFailedRun(job) ? "Retry failed" : "Continue";
    continueBtn.classList.remove("is-loading");
  }
}

function isRunDuplicable(job) {
  if (!job?.run_id || isRunActive(job)) return false;
  return getRerunSeedPapers(job).length > 0;
}

function updateDuplicateButton(job) {
  if (!duplicateBtn) return;
  const show = isRunDuplicable(job);
  duplicateBtn.classList.toggle("hidden", !show);
  duplicateBtn.disabled = !show || actionInFlight;
  if (!actionInFlight) {
    duplicateBtn.textContent = "Duplicate";
    duplicateBtn.classList.remove("is-loading");
  }
}

function updateRerunButton(job) {
  if (!rerunBtn) return;
  const show = isRunRerunnable(job);
  rerunBtn.classList.toggle("hidden", !show);
  rerunBtn.disabled = !show || actionInFlight;
  if (!actionInFlight) {
    rerunBtn.textContent = "Rerun";
    rerunBtn.classList.remove("is-loading");
  }
}

async function stopRun(job) {
  if (!job?.run_id || !isRunActive(job)) return;
  stopBtn.disabled = true;
  document.querySelectorAll('[data-action="stop"]').forEach((button) => {
    button.disabled = true;
    button.textContent = "Stopping…";
  });
  try {
    const updated = await fetchJson(`/api/runs/${job.run_id}/cancel`, { method: "POST" });
    cacheJob(updated);
    currentJob = updated;
    renderRunMeta(updated);
    if (mainSubtitleEl) mainSubtitleEl.textContent = updated.progress_message || "Stopping pipeline…";
    updateStreamLiveIndicator(true, updated.progress_message || "Stopping pipeline…");
    if (!eventSource) connectEventStream(job.run_id);
  } catch (error) {
    alert(error.message);
  } finally {
    updateStopButton(currentJob);
    document.querySelectorAll('[data-action="stop"]').forEach((button) => {
      button.disabled = !isRunActive(currentJob);
      button.textContent = "Stop";
    });
  }
}

async function resumeActiveRun(job, { hydrateToken = null } = {}) {
  if (!job?.run_id) return;
  const runId = job.run_id;
  selectedRunId = runId;
  syncRunIdToLocation(runId);
  currentJob = job;
  cacheJob(job);
  updateRunListSelection(runId);
  showRunView(job);
  const token = hydrateToken ?? ++streamHydrateToken;
  if (job.events?.length) {
    await hydrateStreamFromJob(job, { token, resetMeta: "Live" });
    renderedEventCount = (job.events || []).length;
  } else {
    resetStream(job, { meta: "Connecting…" });
    renderedEventCount = 0;
  }
  updateStreamLiveIndicator(true, job.progress_message || "Run in progress…");
  setStreamPanelDefaultState(job);
  if (eventSource) {
    eventSource.close();
    eventSource = null;
  }
  connectEventStream(runId);
  void loadRunEvents(runId, { token });
}

async function continueRun(job, { retryFailedOnly = false, seedRefs = null } = {}) {
  if (actionInFlight || !job?.run_id) return;
  if (!isRunContinuable(job)) {
    alert("Cannot continue: no saved progress found for this run.");
    return;
  }

  const retryingFailed = retryFailedOnly || isRetryFailedRun(job);
  if (retryingFailed && seedRefs?.length) {
    for (const seedRef of seedRefs) {
      if (!validateFailedSeedRowInput(seedRef)) return;
    }
  }

  const seedOverrides = retryingFailed
    ? getFailedSeedOverrides(job.run_id, { onlySeeds: seedRefs })
    : {};

  setActionButtonsDisabled(true);
  try {
    const body = { seed_overrides: seedOverrides };
    if (seedRefs?.length) {
      body.seed_refs = seedRefs;
    }
    const resumed = await fetchJson(`/api/runs/${encodeURIComponent(job.run_id)}/continue`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    clearFailedSeedOverrides(job.run_id, seedRefs);
    const cached = jobCache.get(job.run_id) || job;
    const merged = {
      ...cached,
      ...resumed,
      events: cached.events || resumed.events || [],
      results: cached.results?.length ? cached.results : resumed.results,
      continuable: false,
      retryable_failed_seeds: [],
      progress_message: resumed.progress_message || "Retrying failed seed papers",
    };
    await loadRuns();
    await resumeActiveRun(merged);
  } catch (error) {
    alert(error.message);
  } finally {
    setActionButtonsDisabled(false);
    updateContinueButton(currentJob);
    updateRerunButton(currentJob);
    updateAppendJudgeButton(currentJob);
    updateDeriveMultiAgentButton(currentJob);
    updateDuplicateButton(currentJob);
    updateStopButton(currentJob);
  }
}

function applyRunSettingsToComposer(job) {
  const {
    seedPapers,
    models,
    userPrompt,
    inputMode,
    evaluationMode,
    cutoffDate,
    hindsightGroundTruthDays: windowDays,
  } = getRerunParams(job);
  const titles = collectPaperTitles(job);
  uploadedPapers = [];
  textEntries = [];
  for (let index = 0; index < seedPapers.length; index += 1) {
    const query = seedPapers[index];
    if (isLocalPaperRef(query)) {
      const title = resolvePaperDisplayTitle(query, titles, index);
      uploadedPapers.push({
        paper_ref: query,
        title,
        filename: title,
      });
      const viewUrl = localPaperViewUrl(query);
      if (viewUrl) prefetchPaperView(viewUrl);
    } else {
      textEntries.push({
        query,
        href: resolvePaperExternalLink(query),
      });
    }
  }
  selectedModelIds =
    models.length >= getRequiredMinModels(inputMode)
      ? [...models]
      : models.length
        ? [...models]
        : [...defaultModels];
  if (seedPapersInputEl) {
    seedPapersInputEl.value = isReconstructionMode(inputMode) ? "" : userPrompt || "";
    resizeComposerInput();
  }
  setInputMode(inputMode);
  if (!isReconstructionMode(inputMode)) {
    setEvaluationMode(evaluationMode, cutoffDate || todayIsoDate(), windowDays);
  }
  persistComposerState();
  renderComposerAttachments();
  renderSelectedModels();
  if (isReconstructionMode(inputMode)) {
    const judgeIds = getBenchmarkJudgeModelIds(job);
    selectedJudgeModelIds = judgeIds.length ? [...judgeIds] : defaultJudgeModel ? [defaultJudgeModel] : [];
  } else {
    selectedJudgeModelIds = [];
  }
  renderSelectedJudgeModels();
  updateModelCount();
}

function duplicateRun(job) {
  if (actionInFlight || !isRunDuplicable(job)) return;
  const { seedPapers } = getRerunParams(job);
  if (!seedPapers.length) {
    alert("Cannot duplicate: this run is missing seed paper information.");
    return;
  }

  applyRunSettingsToComposer(job);
  syncRunIdToLocation(null);
  selectedRunId = null;
  currentJob = null;
  if (eventSource) {
    eventSource.close();
    eventSource = null;
  }
  closePaperViewer();
  setupPanelEl.classList.remove("hidden");
  runPanelEl.classList.add("hidden");
  mainTitleEl.textContent = "New Research Run";
  if (mainSubtitleEl) {
    mainSubtitleEl.textContent = "Settings copied from the previous run. Review and launch when ready.";
    mainSubtitleEl.classList.remove("hidden");
  }
  statusBadgeEl.className = statusClass("idle");
  statusBadgeEl.textContent = "Ready";
  updateContinueButton(null);
  updateRerunButton(null);
  updateAppendJudgeButton(null);
  updateDeriveMultiAgentButton(null);
  updateDuplicateButton(null);
  updateAppendJudgeButton(null);
  updateDeriveMultiAgentButton(null);
  updateStopButton(null);
  updateRunListSelection(null);
}

async function rerunRun(job) {
  if (actionInFlight) return;
  const { seedPapers, models, userPrompt, inputMode, evaluationMode, cutoffDate, hindsightGroundTruthDays: windowDays } =
    getRerunParams(job);
  const requiredMin = getRequiredMinModels(inputMode);
  if (!seedPapers.length) {
    alert("Cannot rerun: this run is missing seed paper information.");
    return;
  }
  if (models.length < requiredMin) {
    alert(`Cannot rerun: need at least ${requiredMin} model(s) from the original run.`);
    return;
  }
  if (evaluationMode === "hindsight" && !cutoffDate) {
    alert("Cannot rerun: this HindSight run is missing a cutoff date.");
    return;
  }

  setActionButtonsDisabled(true);
  try {
    const payload = { input_mode: inputMode, seed_papers: seedPapers, models, evaluation_mode: evaluationMode };
    if (isReconstructionMode(inputMode)) {
      payload.reconstruction_mode = job?.reconstruction_mode || "default";
      const judgeModelIds = getBenchmarkJudgeModelIds(job);
      if (judgeModelIds.length) {
        payload.judge_model_ids = judgeModelIds;
      }
    }
    if (userPrompt) {
      payload.user_prompt = userPrompt;
    }
    if (evaluationMode === "hindsight") {
      payload.cutoff_date = cutoffDate;
      payload.hindsight_ground_truth_days = windowDays || hindsightGroundTruthDays;
    }
    const response = await fetchJson("/api/runs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    await loadRuns();
    await selectRun(response.run_id);
  } catch (error) {
    alert(error.message);
  } finally {
    setActionButtonsDisabled(false);
    updateRerunButton(currentJob);
    updateAppendJudgeButton(currentJob);
    updateDeriveMultiAgentButton(currentJob);
    updateDuplicateButton(currentJob);
    updateStopButton(currentJob);
  }
}

function renderPaperResult(
  result,
  {
    showHeading = false,
    paperIndex = 0,
    paperTotal = 1,
    events = [],
    runId = selectedRunId,
  } = {},
) {
  const reconstructionOnly = isReconstructionBenchmarkResult(result);
  const winner = result.sessions?.find((s) => s.session_id === result.winner_session_id);
  const passed = result.sessions?.filter((s) => s.passed_gate) || [];
  const hasHindsightSessions = (result.sessions || []).some((session) => session.hindsight);
  const isHindsight =
    !reconstructionOnly &&
    (result.evaluation_mode === "hindsight" || hasHindsightSessions || Boolean(result.cutoff_date));
  let html = "";

  if (showHeading) {
    const heading =
      paperTotal > 1
        ? `Paper ${paperIndex + 1} of ${paperTotal}: ${result.seed_paper_title || result.seed_query || result.seed_paper_id}`
        : result.seed_paper_title || result.seed_query || result.seed_paper_id;
    html += `<h3 class="paper-result-heading">${escapeHtml(heading)}</h3>`;
  }

  if (reconstructionOnly) {
    const summary = paperIndex === 0 && paperTotal <= 1 ? result.benchmark_summary : null;
    const excluded = getExcludedBenchmarkModelIds(runId);
    const visibleCases = (result.benchmark_cases || []).filter(
      (item) => !excluded.has(normalizeModelId(item.proposer_model_id)),
    );
    const judgeModelIds = activeJudgeModelIdsForSummary(result.benchmark_summary, runId);
    if (summary && paperIndex === 0) {
      html += renderBenchmarkLeaderboardHtml(summary, {
        runId,
        showModelFilter: true,
      });
    }
    html += `
      <div class="summary-card">
        <div class="summary-grid">
          <div>
            <div class="summary-stat-value">${formatDuration(result.duration_seconds)}</div>
            <div class="summary-stat-label">Total time</div>
          </div>
          <div>
            <div class="summary-stat-value">${visibleCases.length}</div>
            <div class="summary-stat-label">Model evaluations</div>
          </div>
          <div>
            <div class="summary-stat-value">${result.reference_count || 0}</div>
            <div class="summary-stat-label">References</div>
          </div>
          <div>
            <div class="summary-stat-value">${formatMatchRate(avgBenchmarkMatchRate(visibleCases, judgeModelIds))}</div>
            <div class="summary-stat-label">Match rate (paper)</div>
          </div>
        </div>
      </div>
    `;
    html += renderStepAResultSummary(result, { runId, events, wrapDetails: paperTotal <= 1 });
    return html;
  }

  if (isReconstructionBenchmarkResult(result)) {
    html += renderStepAResultSummary(result, { runId, events });
  }

  html += `
    <div class="summary-card">
      <div class="summary-grid">
        <div>
          <div class="summary-stat-value">${formatDuration(result.duration_seconds)}</div>
          <div class="summary-stat-label">Total time</div>
        </div>
        <div>
          <div class="summary-stat-value">${result.sessions?.length || 0}</div>
          <div class="summary-stat-label">Sessions</div>
        </div>
        <div>
          <div class="summary-stat-value">${passed.length}</div>
          <div class="summary-stat-label">Passed gate</div>
        </div>
        <div>
          <div class="summary-stat-value">${result.participants ? Object.keys(result.participants).length : 0}</div>
          <div class="summary-stat-label">Models</div>
        </div>
      </div>
    </div>
  `;

  const hindsightRows = collectHindsightRowsFromSessions(result.sessions);
  const scopedEvents = streamEventsForResult(events);
  const swissStandings = collectSwissStandingsFromResult(result, scopedEvents);
  const hasTournament = (result.candidate_pool?.length || 0) > 1 || swissStandings.length > 0;
  const biasSummary = hasTournament ? computeJudgePositionBiasSummary(result, scopedEvents) : null;

  if (isHindsight) {
    const windowDays = result.hindsight_ground_truth_days || hindsightGroundTruthDays;
    const windowEnd = result.cutoff_date ? addDaysToIsoDate(result.cutoff_date, windowDays) : null;
    html += `
      <div class="summary-card hindsight-banner">
        <p><strong>HindSight evaluation</strong> · literature before ${escapeHtml(result.cutoff_date || "T")}, scored against publications through ${escapeHtml(windowEnd || "—")} (${escapeHtml(String(windowDays))} days).</p>
      </div>
    `;
  }

  if (hasTournament) {
    html += renderPositionBiasSummaryHtml(biasSummary);
  }

  if (hasTournament || isHindsight) {
    html += renderLeaderboardPanel({
      swissStandings,
      hindsightRows,
      isHindsight,
      open: true,
      biasSummary,
    });
  }

  if (winner) {
    html += `
      <div class="winner-card">
        <h4>Winner · ${escapeHtml(winner.proposer)}</h4>
        <p><strong>${escapeHtml(winner.final_idea.title)}</strong></p>
        <p class="muted">${escapeHtml(winner.final_idea.summary)}</p>
        <p class="muted">Importance: ${escapeHtml(sessionImportanceLabel(winner))}</p>
      </div>
    `;
  }

  if (result.x_thread?.posts?.length) {
    html += renderXThreadHtml(result.x_thread);
  }

  for (const session of result.sessions || []) {
    if (winner && session.session_id === winner.session_id) continue;
    html += `
      <div class="session-card">
        <h4>${escapeHtml(session.proposer)} · ${session.passed_gate ? "PASSED" : "REJECTED"}</h4>
        <p><strong>${escapeHtml(session.final_idea.title)}</strong></p>
        <p class="muted">${escapeHtml(session.final_idea.summary)}</p>
        <p class="muted">Importance: ${escapeHtml(sessionImportanceLabel(session))}</p>
      </div>
    `;
  }

  return html;
}

function renderInterruptedAppendPanel(job) {
  if (!isInterruptedAppendRun(job)) return "";
  const events = job.events || [];
  const continued = [...events].reverse().find(
    (event) => event.event_type === "run_continued" && event.payload?.append_mode,
  );
  const remaining = Number(continued?.payload?.remaining_papers || 0);
  const completed = Number(continued?.payload?.completed_papers || getJobResults(job).length);
  const total = Number(continued?.payload?.total_papers || completed + remaining);
  const errorText = job.error ? `<p class="muted failed-seed-error">${escapeHtml(job.error)}</p>` : "";
  return `
    <div class="summary-card interrupted-append-card" role="alert">
      <div class="failed-summary-header">
        <strong>Append interrupted</strong>
        <div class="failed-summary-actions">
          <button type="button" class="text-btn failed-continue-btn" data-action="continue">Continue append</button>
        </div>
      </div>
      <p class="muted">
        ${completed} of ${total} papers finished. ${remaining || "Some"} remaining seed paper(s) did not complete.
        Reference resolution can take several minutes when external APIs are rate-limited.
      </p>
      ${errorText}
    </div>
  `;
}

function renderSeedSubmitGapWarning(job) {
  const events = job?.events || [];
  const started = events.find((event) => event.event_type === "run_started");
  const completed = [...events].reverse().find((event) => event.event_type === "benchmark_completed");
  const gap = Number(
    completed?.payload?.seed_submit_gap ??
      started?.payload?.seed_submit_gap ??
      0,
  );
  const composerCount = Number(
    completed?.payload?.composer_seed_count ??
      started?.payload?.composer_seed_count ??
      0,
  );
  const submittedCount = Number(
    started?.payload?.seed_paper_count ??
      getJobSeedPapers(job).length ??
      getJobResults(job).length,
  );
  const failedCount = Number(completed?.payload?.failed_seed_count ?? getRetryableFailedSeeds(job).length);
  const blocks = [];

  if (gap > 0) {
    blocks.push(`
      <p>
        <strong>${gap} paper(s) were listed in the composer but never submitted.</strong>
        The run launched with ${submittedCount} of ${composerCount} intended seed papers and still marked completed.
      </p>
    `);
  }
  if (failedCount > 0) {
    blocks.push(`
      <p>
        <strong>${failedCount} submitted paper(s) failed during the run.</strong>
        Use Retry failed below to rerun only those papers.
      </p>
    `);
  }
  if (!blocks.length) return "";

  return `
    <div class="summary-card seed-submit-gap-card" role="alert">
      <div class="seed-submit-gap-title">Seed paper coverage warning</div>
      ${blocks.join("")}
      <p class="muted seed-submit-gap-foot">
        Completed status only means the submitted papers finished processing, not that every intended seed paper ran.
      </p>
    </div>
  `;
}

function bindBenchmarkModelFilters(job) {
  if (!job?.run_id) return;
  const summary = resolveBenchmarkSummary(job);
  const allModelIds = benchmarkSummaryModelIds(summary);
  if (!allModelIds.length) return;

  resultContentEl
    .querySelectorAll("[data-benchmark-model-filter]")
    .forEach((input) => {
      input.addEventListener("change", () => {
        const excluded = getExcludedBenchmarkModelIds(job.run_id);
        const modelId = normalizeModelId(input.dataset.benchmarkModelFilter);
        if (!modelId) return;
        if (input.checked) {
          excluded.delete(modelId);
        } else {
          excluded.add(modelId);
        }
        setExcludedBenchmarkModelIds(job.run_id, excluded);
        renderResult(job);
      });
    });

  resultContentEl
    .querySelectorAll("[data-benchmark-filter-action]")
    .forEach((button) => {
      button.addEventListener("click", () => {
        const action = button.dataset.benchmarkFilterAction;
        setExcludedBenchmarkModelIds(
          job.run_id,
          action === "none" ? allModelIds : [],
        );
        renderResult(job);
      });
    });

  bindBenchmarkCumulativeChartHover();
}

function renderResult(job) {
  const results = getJobResults(job);
  if (results.length) {
    resultPanelEl.classList.remove("hidden");
  } else if (!isRunFailed(job)) {
    resultPanelEl.classList.add("hidden");
    return;
  } else {
    resultPanelEl.classList.remove("hidden");
  }

  if (!results.length && isRunFailed(job)) {
    const isCancelled = job.status === "cancelled";
    const errorText = escapeHtml(runErrorText(job));
    const continuable = isRunContinuable(job);
    const rerunnable = isRunRerunnable(job);
    const benchProgress = continuable ? benchmarkContinueProgress(job) : null;
    const continueHint = benchProgress
      ? `${benchProgress.completed} of ${benchProgress.total} papers completed. Use Continue to resume from paper ${benchProgress.completed + 1}.`
      : "Saved progress is available. Use Continue in the header to resume from the last checkpoint.";
    resultContentEl.innerHTML = `
      <div class="summary-card failed-summary-card">
        <div class="failed-summary-header">
          <strong>${isCancelled ? "Run cancelled" : "Run failed"}</strong>
          <div class="failed-summary-actions">
            ${
              continuable
                ? `<button type="button" class="text-btn failed-continue-btn" data-action="continue">Continue</button>`
                : ""
            }
            ${
              rerunnable
                ? `<button type="button" class="text-btn failed-rerun-btn" data-action="rerun">Rerun</button>`
                : ""
            }
          </div>
        </div>
        <p class="muted failed-error-text">${errorText}</p>
        ${
          continuable
            ? `<p class="muted failed-continue-hint">${escapeHtml(continueHint)}</p>`
            : ""
        }
      </div>
    `;
    resultContentEl.querySelector('[data-action="continue"]')?.addEventListener("click", () => {
      continueRun(job);
    });
    resultContentEl.querySelector('[data-action="rerun"]')?.addEventListener("click", () => {
      rerunRun(job);
    });
    return;
  }

  const multiPaper = results.length > 1;
  const events = job.events || jobCache.get(job.run_id)?.events || [];
  let html = "";

  if (isBenchmarkRetryActive(job) || isBenchmarkAppendActive(job)) {
    html += renderBenchmarkRetryActiveBanner(job);
  }

  if (job.status === "completed" && isReconstructionBenchmarkJob(job)) {
    html += renderSeedSubmitGapWarning(job);
  }

  if (multiPaper && resolveBenchmarkSummary(job)) {
    html += renderBenchmarkLeaderboardHtml(resolveBenchmarkSummary(job), {
      totalSeeds: getJobPaperTotal(job),
      failedCount: getRetryableFailedSeeds(job).length,
      completedCount: results.length,
      runId: job.run_id,
      showModelFilter: true,
      job,
    });
  }

  if (isRetryFailedRun(job)) {
    html += renderFailedSeedsRetryPanel(job);
  }

  if (isInterruptedAppendRun(job)) {
    html += renderInterruptedAppendPanel(job);
  }

  html += renderAppendSeedsPanel(job);

  results.forEach((result, index) => {
    if (multiPaper && isReconstructionBenchmarkResult(result)) {
      html += renderCollapsiblePaperResult(result, {
        paperIndex: index,
        paperTotal: getJobPaperTotal(job),
        events,
        runId: job.run_id,
        open: index === 0,
      });
      return;
    }
    html += `
      <div class="paper-result-group">
        ${renderPaperResult(result, {
          showHeading: multiPaper,
          paperIndex: index,
          paperTotal: getJobPaperTotal(job),
          events,
          runId: job.run_id,
        })}
      </div>
    `;
  });

  resultContentEl.innerHTML = html;
  if (isRetryFailedRun(job)) {
    bindFailedSeedsRetryPanel(job);
  }
  if (isInterruptedAppendRun(job)) {
    resultContentEl.querySelector('[data-action="continue"]')?.addEventListener("click", () => {
      continueRun(job);
    });
  }
  if (canAppendSeedPapers(job)) {
    bindAppendSeedsPanel(job);
  }
  bindBenchmarkModelFilters(job);
  refreshStreamFailedRetryButtons(job);
}

function showRunView(job) {
  closeJudgePicker();
  currentJob = job;
  setupPanelEl.classList.add("hidden");
  runPanelEl.classList.remove("hidden");
  setRunHeader(job, {
    subtitle: isRunActive(job) ? job.progress_message || "" : "",
  });
  applyRunStatusBadge(job);
  renderSpendPanel(job);
  updateRunListBiasIndicator(job.run_id, resolveJobJudgePositionBias(job));
  updateContinueButton(job);
  updateRerunButton(job);
  updateAppendJudgeButton(job);
  updateDeriveMultiAgentButton(job);
  updateDuplicateButton(job);
  updateStopButton(job);
  renderRunMeta(job);
  renderResult(job);
  setStreamPanelDefaultState(job);
  refreshStreamFailedRetryButtons(job);
}

function showSetupView() {
  closeJudgePicker();
  syncRunIdToLocation(null);
  selectedRunId = null;
  currentJob = null;
  clearUploadedPapers();
  updateContinueButton(null);
  updateRerunButton(null);
  updateAppendJudgeButton(null);
  updateDeriveMultiAgentButton(null);
  updateDuplicateButton(null);
  updateStopButton(null);
  setupPanelEl.classList.remove("hidden");
  runPanelEl.classList.add("hidden");
  mainTitleEl.textContent = "New Research Run";
  if (mainSubtitleEl) {
    mainSubtitleEl.textContent = "Add seed papers, select models, and launch the pipeline.";
    mainSubtitleEl.classList.remove("hidden");
  }
  statusBadgeEl.className = statusClass("idle");
  statusBadgeEl.textContent = "Ready";
  if (eventSource) {
    eventSource.close();
    eventSource = null;
  }
  closePaperViewer();
  loadRuns();
}

function collectSeedSourcesFromResults(job) {
  return getJobResults(job).map((result) => {
    const query = String(result.seed_query || result.seed_paper_id || "").trim();
    const title = String(
      result.seed_paper_title || result.seed_query || result.seed_paper_id || "Seed paper",
    ).trim();
    const viewUrl = localPaperViewUrl(query);
    const href = viewUrl ? null : resolvePaperExternalLink(query);
    return {
      query,
      title,
      isFile: Boolean(viewUrl),
      viewUrl,
      href,
      clickable: Boolean(viewUrl || href),
    };
  });
}

function collectSeedSources(job) {
  if (
    isReconstructionBenchmarkJob(job) &&
    job.status === "completed" &&
    getJobResults(job).length
  ) {
    return collectSeedSourcesFromResults(job);
  }

  const papers = getJobSeedPapers(job);
  const titles = collectPaperTitles(job);
  return papers.map((query, index) => {
    const viewUrl = localPaperViewUrl(query);
    const href = viewUrl ? null : resolvePaperExternalLink(query);
    return {
      query,
      title: resolvePaperDisplayTitle(query, titles, index),
      isFile: Boolean(viewUrl),
      viewUrl,
      href,
      clickable: Boolean(viewUrl || href),
    };
  });
}

function renderSeedSourcesTrace() {
  if (!streamLogEl) return;
  const existing = streamLogEl.querySelector(".seed-sources-trace");
  if (existing) existing.remove();
}

function setRunLoadingState(runId) {
  setupPanelEl.classList.add("hidden");
  runPanelEl.classList.remove("hidden");
  mainTitleEl.textContent = formatRunHeaderTitle(runId);
  if (mainSubtitleEl) {
    mainSubtitleEl.textContent = "Loading run…";
    mainSubtitleEl.classList.remove("hidden");
  }
  statusBadgeEl.className = statusClass("loading");
  statusBadgeEl.textContent = "Loading";
}

function prepareStreamPanelForJob(job) {
  if (!job || isRunActive(job)) return;
  if (job.events?.length) return;
  resetStream(job, { meta: "Expand to load" });
}

async function ensureStreamEventsLoaded({ token = null } = {}) {
  const runId = selectedRunId;
  if (!runId || !currentJob) return;
  const activeToken = token ?? streamHydrateToken;
  if (streamLogEl.children.length > 0 && currentJob.events?.length) {
    return;
  }
  if (currentJob.events?.length) {
    await hydrateStreamFromJob(currentJob, { token: activeToken });
    return;
  }
  updateStreamPanelMeta("Loading…");
  try {
    const payload = await fetchJson(`/api/runs/${encodeURIComponent(runId)}?include_events=true`);
    const merged = {
      ...currentJob,
      events: payload.events || [],
      progress_message: payload.progress_message || currentJob.progress_message,
      status: payload.status || currentJob.status,
      error: payload.error ?? currentJob.error,
      retryable_failed_seeds: payload.retryable_failed_seeds ?? currentJob.retryable_failed_seeds ?? [],
      continuable: payload.continuable ?? currentJob.continuable,
    };
    cacheJob(merged);
    if (selectedRunId !== runId) return;
    currentJob = merged;
    await hydrateStreamFromJob(merged, { token: activeToken });
    renderRunMeta(merged);
    renderResult(merged);
  } catch (error) {
    if (selectedRunId === runId) {
      updateStreamPanelMeta("Failed to load");
      console.error("Failed to load stream events:", error);
    }
  }
}

function resetStream(job = currentJob, { meta = "Loading…" } = {}) {
  streamLogEl.innerHTML = "";
  renderedEventCount = 0;
  activeSessionGroup = null;
  activeTournamentGroup = null;
  activeHindsightGroup = null;
  activeStepAGroup = null;
  activePaperBatchGroup = null;
  activePaperBatchKey = null;
  resetPaperAttemptTracking();
  clearAllPipelineProgress();
  hindsightScoreMap.clear();
  tournamentMeta = null;
  tournamentCandidateMap = {};
  liveStreamHadGateBallots = false;
  streamExpandAllPreference = false;
  activeTokenStreams.clear();
  activeTokenStreamCount = 0;
  updateStreamLiveIndicator(false);
  document.getElementById("stream-active-placeholder")?.remove();
  updateStreamPanelMeta(meta);
  updateStreamExpandAllButton();
}

function hydrateStreamFromJob(job, { token = null, resetMeta = "Loading…" } = {}) {
  resetStream(job, { meta: resetMeta });
  const events = filterStreamEventsForDisplay(job.events || []);
  for (const event of events) {
    if (event.event_type === "references_resolved") {
      registerReferenceCatalogFromPayload(job.run_id, event.payload);
    }
  }
  tournamentMeta = inferTournamentMetaFromEvents(events);
  // Merge candidates from every tournament_started (Multi-agent has one per slot)
  // plus sessions on the result, so match rows never fall back to session UUIDs.
  seedTournamentCandidateMapFromEvents(events);
  seedTournamentCandidateMapFromJob(job);
  const started = [...events].reverse().find((event) => event.event_type === "tournament_started");
  if (started?.payload) {
    updateTournamentCandidateMap(started.payload);
  }
  if (!events.length) {
    updateStreamPanelMeta("");
    refreshStreamFailedRetryButtons(job);
    return Promise.resolve();
  }

  const CHUNK_SIZE = 24;
  let index = 0;
  const total = events.length;
  updateStreamPanelHydrationProgress(0, total);

  return new Promise((resolve) => {
    const renderChunk = () => {
      if (token !== null && token !== streamHydrateToken) {
        resolve();
        return;
      }
      const fragment = document.createDocumentFragment();
      const limit = Math.min(index + CHUNK_SIZE, events.length);
      for (; index < limit; index += 1) {
        const event = events[index];
        if (event.event_type === "pipeline_progress" && isPipelineProgressSuperseded(event, index, events)) {
          continue;
        }
        const wrapped = { ...event, index };
        appendStreamStep(wrapped, { fragment });
      }
      streamLogEl.appendChild(fragment);
      if (streamPanelEl?.open) {
        streamLogEl.scrollTop = streamLogEl.scrollHeight;
      }
      updateStreamPanelHydrationProgress(index, total);

      if (index < events.length) {
        requestAnimationFrame(renderChunk);
      } else {
        updateStreamExpandAllButton();
        refreshStreamFailedRetryButtons(job);
        refreshAllPaperBatchMatchStatuses(job);
        collapseBatchRunMetaStreamSteps();
        cleanupOrphanedTopLevelStreamSteps();
        if (isBatchBenchmarkRun(job) && isRunActive(job)) {
          ensureOnlyActivePaperBatchGroupExpanded();
        }
        resolve();
      }
    };
    requestAnimationFrame(renderChunk);
  });
}

function benchmarkResultsCaseCount(results) {
  return (results || []).reduce(
    (total, result) => total + (result?.benchmark_cases?.length || 0),
    0,
  );
}

function preferRicherBenchmarkResults(cachedResults, freshResults) {
  if (!cachedResults?.length) return freshResults;
  if (!freshResults?.length) return cachedResults;
  // Prefer whichever payload has more judged cases so mid-append refreshes
  // cannot keep a stale 6-model snapshot after kimi/etc. was written.
  return benchmarkResultsCaseCount(freshResults) >= benchmarkResultsCaseCount(cachedResults)
    ? freshResults
    : cachedResults;
}

async function loadRunEvents(runId, { token = null } = {}) {
  const cached = jobCache.get(runId);
  const summary = runSummariesById.get(runId);
  const active = isRunActive(cached) || isRunActive(summary);
  if (cached?.events?.length && isJobTerminal(cached) && !active) {
    await hydrateStreamFromJob(cached, { token });
    if (selectedRunId === runId) {
      currentJob = cached;
      renderRunMeta(cached);
      renderResult(cached);
    }
    return cached;
  }

  const jobWithEvents = await fetchJson(`/api/runs/${encodeURIComponent(runId)}?include_events=true`);
  const merged = {
    ...(cached || {}),
    ...jobWithEvents,
    results: preferRicherBenchmarkResults(cached?.results, jobWithEvents.results),
    events: jobWithEvents.events || [],
  };
  cacheJob(merged);
  if (selectedRunId === runId) {
    currentJob = merged;
    await hydrateStreamFromJob(merged, { token });
    renderRunMeta(merged);
    renderResult(merged);
    updateContinueButton(merged);
  }
  return merged;
}

async function selectRun(runId, { userPrompt: optimisticPrompt = null, syncUrl = true } = {}) {
  const listSummary = runSummariesById.get(runId);
  const listActive = Boolean(listSummary && isRunActive(listSummary));
  if (
    selectedRunId === runId &&
    currentJob?.run_id === runId &&
    !actionInFlight &&
    !listActive &&
    !isRunActive(currentJob)
  ) {
    return;
  }

  selectedRunId = runId;
  if (syncUrl) {
    syncRunIdToLocation(runId);
  }
  updateRunListSelection(runId);
  streamHydrateToken += 1;
  const hydrateToken = streamHydrateToken;

  if (eventSource) {
    eventSource.close();
    eventSource = null;
  }

  const cached = jobCache.get(runId);
  const cachedHasResults =
    cached &&
    isJobTerminal(cached) &&
    !listActive &&
    !isRunActive(cached) &&
    (getJobResults(cached).length || isRunFailed(cached));

  if (cachedHasResults) {
    currentJob = cached;
    showRunView(cached);
    if (cached.events?.length) {
      void hydrateStreamFromJob(cached, { token: hydrateToken }).then(() => {
        if (selectedRunId === runId) renderResult(cached);
      });
    } else {
      prepareStreamPanelForJob(cached);
      void loadRunEvents(runId, { token: hydrateToken });
    }
    return;
  }

  resetStream();
  setRunLoadingState(runId);

  try {
    const job = await fetchJson(`/api/runs/${encodeURIComponent(runId)}?include_events=false`);
    const merged = {
      ...(cached || {}),
      ...job,
      events: cached?.events || [],
      user_prompt: job.user_prompt || optimisticPrompt || cached?.user_prompt || null,
    };
    cacheJob(merged);
    currentJob = merged;
    showRunView(merged);

    if (merged.status === "running" || merged.status === "queued") {
      renderedEventCount = 0;
      updateStreamLiveIndicator(true, merged.progress_message || "Run in progress…");
      connectEventStream(runId);
      void loadRunEvents(runId, { token: hydrateToken });
    } else {
      updateStreamLiveIndicator(false);
      updateStopButton(merged);
      prepareStreamPanelForJob(merged);
      if (isJobTerminal(merged) && getJobResults(merged).length) {
        void loadRunEvents(runId, { token: hydrateToken });
      }
    }
  } catch (error) {
    statusBadgeEl.className = statusClass("failed");
    statusBadgeEl.textContent = "Error";
    alert(error.message);
  }
}

function connectEventStream(runId) {
  if (eventSource) {
    eventSource.close();
    eventSource = null;
  }

  eventSource = new EventSource(`/api/runs/${runId}/events`);
  updateStreamLiveIndicator(true, "Connecting to live stream…");
  eventSource.onmessage = async (message) => {
    const payload = JSON.parse(message.data);
    if (payload.event_type === "stream_end") {
      eventSource.close();
      eventSource = null;
      updateStreamLiveIndicator(false);
      const job = await fetchJson(`/api/runs/${encodeURIComponent(runId)}?include_events=false`);
      cacheJob(job);
      showRunView(job);
      const jobWithEvents = await loadRunEvents(runId);
      const finalJob = jobWithEvents || jobCache.get(runId) || job;
      renderResult(finalJob);
      updateContinueButton(finalJob);
      setStreamPanelDefaultState(finalJob);
      await loadRuns();
      setActionButtonsDisabled(false);
      updateStopButton(currentJob);
      return;
    }

    if (payload.index >= renderedEventCount) {
      if (processStreamEvent(payload)) {
        renderedEventCount = payload.index + 1;
      } else {
        appendStreamStep(payload);
      }
    }

    if (payload.status && currentJob) {
      currentJob = {
        ...currentJob,
        status: payload.status,
        progress_message: payload.progress_message || currentJob.progress_message,
      };
      applyRunStatusBadge(currentJob);
      if (isBenchmarkRetryActive(currentJob)) {
        renderResult(currentJob);
      }
    }
    mainSubtitleEl.textContent = payload.progress_message || payload.step || payload.event_type;
    updateStreamLiveIndicator(true, payload.progress_message || payload.step || "Processing…");
    if ((payload.status === "failed" || payload.status === "cancelled") && currentJob) {
      currentJob = {
        ...currentJob,
        status: payload.status,
        error: payload.error || currentJob.error,
      };
      updateContinueButton(currentJob);
      updateRerunButton(currentJob);
      updateAppendJudgeButton(currentJob);
      updateDeriveMultiAgentButton(currentJob);
      updateDuplicateButton(currentJob);
      updateStopButton(currentJob);
      renderRunMeta(currentJob);
    }
  };
  eventSource.onerror = () => {
    if (eventSource) {
      eventSource.close();
      eventSource = null;
    }
    updateStreamLiveIndicator(false);
  };
}

startForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const {
    inputMode,
    seedPapers,
    userPrompt,
    evaluationMode,
    cutoffDate,
    hindsightGroundTruthDays: windowDays,
    judgeModelIds,
  } = getSubmitPayload();
  const models = getSelectedModels();
  const invalid = models.filter((id) => !isValidModelId(id));
  const referenceMode = isReconstructionMode(inputMode);
  const requiredMin = getRequiredMinModels(inputMode);
  const canStartReference = referenceMode && seedPapers.length > 0;
  const canStartSeed = !referenceMode && seedPapers.length > 0;
  if (
    (!canStartReference && !canStartSeed) ||
    models.length < requiredMin ||
    invalid.length ||
    actionInFlight
  ) {
    if (referenceMode && !canStartReference) {
      alert("Add at least one seed paper for reconstruction.");
    } else if (!referenceMode && !seedPapers.length) {
      alert("Add at least one paper file or reference.");
    } else if (invalid.length) {
      alert(`Invalid model ID(s): ${invalid.join(", ")}`);
    }
    return;
  }
  if (referenceMode) {
    const judges = judgeModelIds || [];
    const invalidJudges = judges.filter((id) => !isValidModelId(id));
    if (judges.length < getRequiredMinJudges()) {
      alert("Select at least one judge model.");
      return;
    }
    if (invalidJudges.length) {
      alert(`Invalid judge model ID(s): ${invalidJudges.join(", ")}`);
      return;
    }
  }
  if (evaluationMode === "hindsight" && !cutoffDate) {
    alert("Choose a cutoff date for HindSight mode.");
    return;
  }
  if (evaluationMode === "hindsight" && cutoffDate && !isHindsightCutoffAllowed(cutoffDate)) {
    const earliest = getEarliestAllowedHindsightCutoff();
    alert(
      earliest
        ? `Cutoff date must be on or after ${earliest} (day after the latest selected model release).`
        : "Cutoff date must be after every selected model's release date."
    );
    return;
  }

  if (evaluationMode === "hindsight" && (!windowDays || windowDays < 1)) {
    alert("Choose a valid evaluation window end date after cutoff T.");
    return;
  }

  if (!validateSeedPapersBeforeLaunch(inputMode)) {
    return;
  }

  const composerSeedCount = getComposerAttachmentCount();
  const pendingInput = seedPapersInputEl?.value.trim() || "";
  const composerSeedCountWithPending = pendingInput
    ? composerSeedCount + parseSeedPapers(pendingInput).length
    : composerSeedCount;

  setActionButtonsDisabled(true);
  try {
    // Reconstruction precheck + resolve run as job phases under a real run_id,
    // so Stop/Continue and page refresh can resume from the server checkpoint.
    setLaunchProgress({ phase: "launching" });
    const payload = {
      input_mode: inputMode,
      seed_papers: seedPapers,
      models,
      evaluation_mode: evaluationMode,
      per_model_budget_usd: getSelectedPerModelBudget(),
    };
    if (isReconstructionMode(inputMode)) {
      payload.reconstruction_mode = getSelectedReconstructionMode();
    }
    if (userPrompt) {
      payload.user_prompt = userPrompt;
    }
    if (evaluationMode === "hindsight") {
      payload.cutoff_date = cutoffDate;
      payload.hindsight_ground_truth_days = windowDays;
    }
    if (isReconstructionMode(inputMode) && judgeModelIds?.length) {
      payload.judge_model_ids = judgeModelIds;
    }
    if (composerSeedCountWithPending > seedPapers.length) {
      payload.composer_seed_count = composerSeedCountWithPending;
    }
    if (isReconstructionMode(inputMode) && lastCsvImport?.csvId) {
      payload.seed_csv_id = lastCsvImport.csvId;
      if (lastCsvImport.filename) {
        payload.seed_csv_filename = lastCsvImport.filename;
      }
    }
    clearPrecheckSession();
    clearSeedPrecheckPanel();
    const response = await fetchJson("/api/runs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    await loadRuns();
    await selectRun(response.run_id, { userPrompt });
    clearComposer({ keepPrompt: true });
  } catch (error) {
    if (error?.name !== "AbortError") {
      alert(error.message);
    }
  } finally {
    clearLaunchProgress();
    setActionButtonsDisabled(false);
    updateModelCount();
  }
});

document.getElementById("new-run-btn").addEventListener("click", showSetupView);
sidebarToggleBtn?.addEventListener("click", toggleSidebarCollapsed);
sidebarRailToggleBtn?.addEventListener("click", toggleSidebarCollapsed);
sidebarRailNewRunBtn?.addEventListener("click", showSetupView);
paperUploadBtnEl?.addEventListener("click", () => paperUploadInputEl?.click());
precheckPauseBtn?.addEventListener("click", () => {
  precheckSession?.abortController?.abort();
});
precheckContinueBtn?.addEventListener("click", async () => {
  if (actionInFlight || precheckSession?.status !== "paused") return;
  const seedPapers = precheckSession.seedPapers || [];
  if (!seedPapers.length) return;

  setActionButtonsDisabled(true);
  setPrecheckControlVisibility({ running: true, paused: false });
  try {
    setLaunchProgress({
      phase: "prechecking",
      resolved: precheckSession.nextIndex || 0,
      total: seedPapers.length,
    });
    const summary = await runResumableSeedPrecheck(seedPapers, (event) => {
      if (event.type === "progress" || event.type === "checked") {
        setLaunchProgress({
          phase: "prechecking",
          resolved: event.checked ?? 0,
          total: event.total ?? seedPapers.length,
          current: event.title || event.seed_ref || "",
        });
      }
    });
    renderSeedPrecheckPanel(summary);
    if (summary.paused) {
      showPausedPrecheckProgress(summary);
      return;
    }
    if (summary.launch_ready) {
      clearLaunchProgress();
      const readyPct = Math.round((summary.ready_ratio || 0) * 100);
      launchProgressEl?.classList.remove("hidden");
      if (launchProgressEl) {
        launchProgressEl.textContent = `Precheck finished: ${summary.ready_count}/${summary.total} ready (${readyPct}%). Click Launch Reconstruction to start.`;
      }
    } else {
      clearLaunchProgress();
    }
  } catch (error) {
    if (error?.name !== "AbortError") {
      alert(error.message || "Failed to continue precheck");
    }
  } finally {
    const paused = precheckSession?.status === "paused";
    setActionButtonsDisabled(false);
    updateModelCount();
    setPrecheckControlVisibility({ running: false, paused });
  }
});
judgePickerAddBtnEl?.addEventListener("click", (event) => {
  event.stopPropagation();
  toggleJudgePicker("setup");
});
judgeSearchEl?.addEventListener("input", () => renderJudgeDropdown(judgeSearchEl.value));
judgeSearchEl?.addEventListener("keydown", (event) => {
  if (event.key === "Enter") {
    event.preventDefault();
  }
  if (event.key === "Escape") {
    event.preventDefault();
    closeJudgePicker();
  }
});
judgeDropdownEl?.addEventListener("wheel", (event) => {
  event.stopPropagation();
}, { passive: true });
selectJudgeDefaultsBtn?.addEventListener("click", () => {
  selectedJudgeModelIds = defaultJudgeModel ? [defaultJudgeModel] : [];
  renderSelectedJudgeModels();
  if (isJudgePickerOpen()) {
    renderJudgeDropdown(judgeSearchEl?.value || "");
  }
});
selectJudgeBestModelsBtn?.addEventListener("click", () => {
  applyBestJudgeModels();
});
appendJudgeBtn?.addEventListener("click", (event) => {
  event.stopPropagation();
  if (!isAppendJudgeAvailable(currentJob)) return;
  toggleJudgePicker("append");
});
deriveMultiAgentBtn?.addEventListener("click", (event) => {
  event.stopPropagation();
  if (!isDeriveMultiAgentAvailable(currentJob)) return;
  toggleJudgePicker("derive");
});
appendJudgeConfirmBtn?.addEventListener("click", (event) => {
  event.preventDefault();
  event.stopPropagation();
  if (Date.now() < appendJudgeConfirmReadyAt) return;
  if (judgePickerMode === "derive") {
    deriveMultiAgentFromRun(currentJob, {
      models: getDeriveSelectedModelIds(),
    });
    return;
  }
  if (!appendModelEntries.length) return;
  appendModelsToRun(appendModelEntries);
});
appendJudgeCancelBtn?.addEventListener("click", (event) => {
  event.preventDefault();
  event.stopPropagation();
  closeJudgePicker();
});
document.querySelectorAll('input[name="append_model_role"]').forEach((input) => {
  input.addEventListener("change", () => {
    if (!isModelSelectionPickerMode(judgePickerMode)) return;
    setAppendModelRole(input.value);
  });
});
document.addEventListener("click", (event) => {
  if (!isJudgePickerOpen()) return;
  const target = event.target;
  if (judgePickerBarEl?.contains(target)) return;
  if (judgePickerPopoverEl?.contains(target)) return;
  if (appendJudgeBtn?.contains(target)) return;
  if (deriveMultiAgentBtn?.contains(target)) return;
  closeJudgePicker();
});
window.addEventListener("resize", () => {
  if (isJudgePickerOpen() && isModelSelectionPickerMode(judgePickerMode)) {
    positionAppendJudgePicker(selectionPickerAnchor());
  }
});
paperUploadInputEl?.addEventListener("change", (event) => {
  const files = event.target.files;
  if (files?.length) {
    handleComposerUploadFiles(files);
  }
});
document.querySelectorAll('input[name="input_mode"]').forEach((input) => {
  input.addEventListener("change", updateInputModeUI);
});
document.querySelectorAll('input[name="reconstruction_mode"]').forEach((input) => {
  input.addEventListener("change", () => {
    if (input.value === "multi_agent" && input.checked) {
      const best = normalizeBestModelIds(bestReconstructionModels);
      if (best.length >= minModels) {
        selectedModelIds = [...best];
        renderSelectedModels();
      }
    }
    updateInputModeUI();
    if (typeof updateReconstructionStartButton === "function") {
      updateReconstructionStartButton();
    }
  });
});
updateInputModeUI();
composerAttachmentsEl?.addEventListener("mouseover", (event) => {
  const card = event.target.closest(".composer-attachment[data-view-url]");
  if (card?.dataset.viewUrl) prefetchPaperView(card.dataset.viewUrl);
});
composerAttachmentsEl?.addEventListener("click", (event) => {
  const button = event.target.closest(".composer-attachment-remove");
  if (button) {
    event.stopPropagation();
    removeComposerAttachment(button.dataset.type, Number(button.dataset.index));
    return;
  }
  const card = event.target.closest(".composer-attachment.is-clickable");
  if (card) {
    handlePaperCardClick(card);
  }
});
composerAttachmentsEl?.addEventListener("keydown", (event) => {
  if (event.key !== "Enter" && event.key !== " ") return;
  const body = event.target.closest(".composer-attachment-body");
  if (!body) return;
  event.preventDefault();
  const card = body.closest(".composer-attachment.is-clickable");
  if (card) {
    handlePaperCardClick(card);
  }
});
seedPapersInputEl?.addEventListener("input", () => {
  persistComposerState();
  refreshUploadStatus();
  renderComposerSeedWarning();
});
seedPapersInputEl?.addEventListener("keydown", (event) => {
  if (event.key !== "Enter" || event.shiftKey) return;
  const value = seedPapersInputEl.value.trim();
  if (!value || !looksLikePaperReference(value)) return;
  event.preventDefault();
  addTextEntry(value);
});
seedPapersInputEl?.addEventListener("input", () => {
  resizeComposerInput();
});
rerunBtn?.addEventListener("click", () => {
  if (currentJob) {
    rerunRun(currentJob);
  }
});
duplicateBtn?.addEventListener("click", () => {
  if (currentJob) {
    duplicateRun(currentJob);
  }
});
continueBtn?.addEventListener("click", () => {
  if (currentJob) {
    continueRun(currentJob);
  }
});
approveBudgetBtn?.addEventListener("click", () => {
  if (currentJob) {
    void approveBudgetAndContinue(currentJob);
  }
});
stopBtn?.addEventListener("click", () => {
  if (currentJob) {
    stopRun(currentJob);
  }
});

const SPEND_COLORS = ["#3b82f6", "#14b8a6", "#f59e0b", "#a855f7", "#ef4444", "#64748b"];

function getSelectedPerModelBudget() {
  const raw = Number(perModelBudgetInputEl?.value);
  if (Number.isFinite(raw) && raw >= 0) return raw;
  return defaultPerModelBudgetUsd;
}

function formatUsd(value) {
  const n = Number(value) || 0;
  if (n > 0 && n < 0.01) return `$${n.toFixed(4)}`;
  return `$${n.toFixed(2)}`;
}

function shortModelLabel(modelId) {
  const text = String(modelId || "");
  const leaf = text.includes("/") ? text.split("/").pop() : text;
  return leaf || "unknown";
}

function resolveSpendSnapshot(job) {
  if (job?.model_spend && typeof job.model_spend === "object") return job.model_spend;
  const events = job?.events || [];
  for (let i = events.length - 1; i >= 0; i -= 1) {
    const ev = events[i];
    if (ev?.event_type === "llm_usage" && ev.payload?.spend) return ev.payload.spend;
    if (ev?.event_type === "budget_exceeded" && ev.payload?.spend) return ev.payload.spend;
    if (ev?.event_type === "budget_approved" && ev.payload?.spend) return ev.payload.spend;
  }
  return null;
}

function renderSpendPanel(job) {
  if (!spendPanelEl) return;
  const spend = resolveSpendSnapshot(job);
  const waiting = job?.status === "waiting_budget";
  if (!spend && !waiting) {
    spendPanelEl.classList.add("hidden");
    return;
  }
  spendPanelEl.classList.remove("hidden");
  const models = Array.isArray(spend?.models) ? spend.models : [];
  const total = Number(spend?.total_cost_usd || 0);
  if (spendTotalEl) spendTotalEl.textContent = formatUsd(total);
  if (spendBudgetMetaEl) {
    const budget = Number(job?.per_model_budget_usd ?? spend?.per_model_budget_usd ?? getSelectedPerModelBudget());
    spendBudgetMetaEl.textContent = `Budget ${formatUsd(budget)} / model`;
  }
  if (spendBarEl) {
    const sum = models.reduce((acc, row) => acc + (Number(row.cost_usd) || 0), 0) || 1;
    spendBarEl.innerHTML = models
      .map((row, index) => {
        const pct = Math.max(0, (Number(row.cost_usd) || 0) / sum * 100);
        const color = SPEND_COLORS[index % SPEND_COLORS.length];
        return `<div class="spend-bar-seg" style="width:${pct}%;background:${color}" title="${escapeHtml(shortModelLabel(row.model_id))}"></div>`;
      })
      .join("");
  }
  if (spendBreakdownEl) {
    spendBreakdownEl.innerHTML = models
      .map((row, index) => {
        const color = SPEND_COLORS[index % SPEND_COLORS.length];
        const tokens = Number(row.total_tokens || 0);
        return `<div class="spend-row">
          <span class="spend-swatch" style="background:${color}"></span>
          <span class="spend-model" title="${escapeHtml(row.model_id || "")}">${escapeHtml(shortModelLabel(row.model_id))}</span>
          <span class="spend-cost">${formatUsd(row.cost_usd)}</span>
          <span class="spend-tokens">${tokens.toLocaleString()} tok · budget ${formatUsd(row.budget_usd)}</span>
        </div>`;
      })
      .join("");
  }
  if (budgetGateEl) {
    budgetGateEl.classList.toggle("hidden", !waiting);
    if (waiting && budgetGateMessageEl) {
      const waitingId = spend?.waiting_model_id || models.find((m) => m.over_budget)?.model_id || "a model";
      const row = models.find((m) => m.model_id === waitingId);
      const spent = formatUsd(row?.cost_usd ?? spend?.total_cost_usd);
      const budget = formatUsd(row?.budget_usd ?? job?.per_model_budget_usd);
      budgetGateMessageEl.textContent =
        `${shortModelLabel(waitingId)} exceeded its budget (${spent} / ${budget}). Approve to raise the budget and continue, or stop the run.`;
    }
  }
}

async function approveBudgetAndContinue(job) {
  if (!job?.run_id) return;
  const spend = resolveSpendSnapshot(job);
  const modelId = spend?.waiting_model_id || null;
  const updated = await fetchJson(`/api/runs/${encodeURIComponent(job.run_id)}/approve-budget`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      model_id: modelId,
      raise_budget_by_usd: getSelectedPerModelBudget(),
    }),
  });
  currentJob = updated;
  renderSpendPanel(updated);
  applyRunStatusBadge(updated);
}


document.getElementById("select-defaults-btn").addEventListener("click", () => {
  selectedModelIds = isReconstructionMode(getSelectedInputMode())
    ? [...defaultReconstructionModels]
    : [...defaultModels];
  renderSelectedModels();
  if (isModelPickerOpen()) {
    renderModelDropdown(modelSearchEl.value);
  }
});
selectBestModelsBtn?.addEventListener("click", () => {
  if (isReconstructionMode(getSelectedInputMode())) {
    applyBestReconstructionModels();
    return;
  }
  selectedModelIds = normalizeBestModelIds(generationBestModels);
  renderSelectedModels();
  if (isModelPickerOpen()) {
    renderModelDropdown(modelSearchEl.value);
  }
});
modelPickerAddBtnEl?.addEventListener("click", (event) => {
  event.stopPropagation();
  toggleModelPicker();
});
modelSearchEl?.addEventListener("input", (event) => {
  renderModelDropdown(event.target.value);
});
modelSearchEl?.addEventListener("keydown", (event) => {
  if (event.key === "Enter") {
    event.preventDefault();
  }
  if (event.key === "Escape") {
    event.preventDefault();
    closeModelPicker();
  }
});
modelDropdownEl?.addEventListener("wheel", (event) => {
  event.stopPropagation();
}, { passive: true });
document.addEventListener("click", (event) => {
  if (!isModelPickerOpen()) return;
  if (event.target.closest("#model-picker-bar")) return;
  closeModelPicker();
});
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && isModelPickerOpen()) {
    closeModelPicker();
  }
  if (event.key === "Escape" && isJudgePickerOpen()) {
    closeJudgePicker();
  }
});

runMetaEl?.addEventListener("click", (event) => {
  const link = event.target.closest(".run-meta-paper-link[data-view-url]");
  if (!link) return;
  event.preventDefault();
  handlePaperCardClick(link);
});

streamLogEl.addEventListener(
  "toggle",
  (event) => {
    const details = event.target;
    if (details?.classList?.contains("lazy-rounds")) {
      void handleLazyRoundsToggle(details);
    }
    if (details?.classList?.contains("step-details")) {
      streamExpandAllPreference = areAllStreamDetailsExpanded();
      updateStreamExpandAllButton();
    }
  },
  true
);

streamExpandAllBtn?.addEventListener("click", (event) => {
  event.preventDefault();
  event.stopPropagation();
  void toggleAllStreamDetails();
});

paperViewerCloseEl?.addEventListener("click", closePaperViewer);

resultContentEl?.addEventListener("click", (event) => {
  const button = event.target?.closest?.(".x-thread-copy-btn");
  if (!button) return;
  event.preventDefault();
  void copyXThreadFromButton(button);
});

startForm?.querySelectorAll('input[name="evaluation_mode"]').forEach((input) => {
  input.addEventListener("change", updateEvaluationModeUi);
});
cutoffDateInputEl?.addEventListener("change", () => {
  updateCutoffDateConstraints();
  updateEvaluationWindowUi();
});
evaluationWindowEndInputEl?.addEventListener("change", updateEvaluationWindowUi);
updateEvaluationModeUi();

streamPanelEl?.addEventListener("toggle", () => {
  if (streamPanelEl.open) {
    void ensureStreamEventsLoaded({ token: streamHydrateToken });
    streamLogEl.scrollTop = streamLogEl.scrollHeight;
  }
});

(async function init() {
  restoreSidebarState();
  restoreComposerState();
  restorePrecheckSessionUi();
  renderComposerAttachments();
  resizeComposerInput();
  updateUploadControls();
  refreshUploadStatus();
  renderSelectedModels();
  closeModelPicker();
  const [configResult, modelsResult, runsResult] = await Promise.allSettled([
    loadConfig(),
    loadOpenRouterModels(),
    loadRuns(),
  ]);
  if (configResult.status === "rejected") {
    console.error("Failed to load config:", configResult.reason);
  }
  if (modelsResult.status === "rejected") {
    console.error("Failed to load OpenRouter models:", modelsResult.reason);
  }
  if (runsResult.status === "rejected") {
    console.error("Failed to load run history:", runsResult.reason);
    if (runListEl) {
      runListEl.innerHTML = '<li class="muted" style="padding:8px 12px;">Could not load history.</li>';
    }
  }

  const runIdFromLocation = getRunIdFromLocation();
  let runIdToRestore = runIdFromLocation;
  if (!runIdToRestore) {
    try {
      runIdToRestore = sessionStorage.getItem(SELECTED_RUN_STORAGE_KEY) || null;
    } catch {
      runIdToRestore = null;
    }
  }
  if (runIdToRestore) {
    if (runSummariesById.has(runIdToRestore)) {
      await selectRun(runIdToRestore, { syncUrl: !runIdFromLocation });
    } else {
      syncRunIdToLocation(null);
    }
  }
})();

window.addEventListener("hashchange", () => {
  const runId = getRunIdFromLocation();
  if (runId) {
    if (runId !== selectedRunId) {
      void selectRun(runId, { syncUrl: false });
    }
    return;
  }
  if (selectedRunId) {
    showSetupView();
  }
});

window.addEventListener("popstate", () => {
  const runId = getRunIdFromLocation();
  if (runId) {
    if (runId !== selectedRunId) {
      void selectRun(runId, { syncUrl: false });
    }
    return;
  }
  if (selectedRunId) {
    showSetupView();
  }
});
