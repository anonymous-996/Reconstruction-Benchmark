"""Nature X automation review panel (standalone script)."""

(() => {
  const natureXPanelEl = document.getElementById("nature-x-panel");
  const natureXBtn = document.getElementById("nature-x-btn");
  const natureXRailBtn = document.getElementById("sidebar-rail-nature-x-btn");
  const natureXStatusEl = document.getElementById("nature-x-status");
  const natureXListEl = document.getElementById("nature-x-list");
  const natureXFilterEl = document.getElementById("nature-x-filter");
  const natureXRefreshBtn = document.getElementById("nature-x-refresh-btn");
  const natureXPollBtn = document.getElementById("nature-x-poll-btn");
  const setupPanelEl = document.getElementById("setup-panel");
  const runPanelEl = document.getElementById("run-panel");
  const mainTitleEl = document.getElementById("main-title");
  const mainSubtitleEl = document.getElementById("main-subtitle");

  if (!natureXPanelEl) return;

  function escapeHtml(text) {
    if (text == null) return "";
    return String(text)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  async function fetchJson(url, options = {}) {
    const response = await fetch(url, options);
    const text = await response.text();
    let data = null;
    try {
      data = text ? JSON.parse(text) : null;
    } catch {
      data = { detail: text };
    }
    if (!response.ok) {
      const detail = data?.detail || data?.message || response.statusText;
      throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
    }
    return data;
  }

  function showNatureXPanel() {
    setupPanelEl?.classList.add("hidden");
    runPanelEl?.classList.add("hidden");
    natureXPanelEl.classList.remove("hidden");
    if (mainTitleEl) mainTitleEl.textContent = "Nature X Automation";
    if (mainSubtitleEl) {
      mainSubtitleEl.textContent =
        "Review fields, budgets, and publish Generation X reply threads.";
    }
    refreshNatureXPanel().catch((err) => {
      console.error(err);
      if (natureXStatusEl) {
        natureXStatusEl.textContent = String(err.message || err);
      }
    });
  }

  function hideNatureXPanel() {
    natureXPanelEl.classList.add("hidden");
  }

  natureXBtn?.addEventListener("click", showNatureXPanel);
  natureXRailBtn?.addEventListener("click", showNatureXPanel);
  natureXRefreshBtn?.addEventListener("click", () => {
    refreshNatureXPanel().catch(console.error);
  });
  natureXPollBtn?.addEventListener("click", async () => {
    try {
      await fetchJson("/api/nature-x/poll", { method: "POST" });
      await refreshNatureXPanel();
    } catch (err) {
      alert(err.message || String(err));
    }
  });
  natureXFilterEl?.addEventListener("change", () => {
    refreshNatureXPanel().catch(console.error);
  });

  document.getElementById("new-run-btn")?.addEventListener("click", hideNatureXPanel);
  document.getElementById("sidebar-rail-new-run-btn")?.addEventListener("click", hideNatureXPanel);

  async function refreshNatureXPanel() {
    const status = await fetchJson("/api/nature-x/status");
    if (natureXStatusEl) {
      const counts = status.job_counts || {};
      natureXStatusEl.innerHTML = `
        <div class="nature-x-status-grid">
          <div><span class="muted">Enabled</span><strong>${status.enabled ? "yes" : "no"}</strong></div>
          <div><span class="muted">Read</span><strong>${status.can_read ? "ok" : "missing"}</strong></div>
          <div><span class="muted">Write</span><strong>${status.can_write ? "ok" : "missing"}</strong></div>
          <div><span class="muted">Today</span><strong>${status.started_today}/${status.daily_limit}</strong></div>
          <div><span class="muted">Last poll</span><strong>${
            status.last_poll_at ? new Date(status.last_poll_at).toLocaleString() : "—"
          }</strong></div>
          <div><span class="muted">Queue</span><strong>${
            Object.entries(counts)
              .map(([k, v]) => `${k}:${v}`)
              .join(" · ") || "empty"
          }</strong></div>
        </div>
        ${
          status.last_poll_error
            ? `<p class="form-hint" style="color:#b45309">${escapeHtml(status.last_poll_error)}</p>`
            : ""
        }
        ${
          !status.can_write
            ? `<p class="form-hint muted">Write tokens not configured yet — publish stays pending until X_ACCESS_TOKEN / X_ACCESS_TOKEN_SECRET are set.</p>`
            : ""
        }
      `;
    }

    const filter = natureXFilterEl?.value || "";
    const qs = filter ? `?status=${encodeURIComponent(filter)}&limit=100` : "?limit=100";
    const payload = await fetchJson(`/api/nature-x/jobs${qs}`);
    const jobs = payload.jobs || [];
    if (!jobs.length) {
      natureXListEl.innerHTML = `<div class="step-detail muted">No Nature X jobs yet.</div>`;
      return;
    }
    natureXListEl.innerHTML = jobs.map(renderNatureXJobCard).join("");
    bindNatureXActions();
  }

  function renderNatureXJobCard(job) {
    const thread = (job.edited_thread || job.x_thread || [])
      .map(
        (p) =>
          `<li><strong>${escapeHtml(String(p.index))}.</strong> ${escapeHtml(p.text || "")}</li>`,
      )
      .join("");
    return `
      <article class="nature-x-card" data-job-id="${escapeHtml(job.job_id)}">
        <header>
          <div>
            <div class="nature-x-card-title">${escapeHtml(
              job.paper_title || job.nature_post_text || job.job_id,
            )}</div>
            <div class="muted nature-x-card-meta">
              ${escapeHtml(job.status)}
              ${job.field ? ` · ${escapeHtml(job.field)}` : ""}
              ${job.total_cost_usd != null ? ` · $${Number(job.total_cost_usd).toFixed(2)}` : ""}
              ${job.run_id ? ` · run ${escapeHtml(job.run_id)}` : ""}
            </div>
          </div>
          ${
            job.nature_post_url
              ? `<a href="${escapeHtml(job.nature_post_url)}" target="_blank" rel="noopener">Nature post</a>`
              : ""
          }
        </header>
        <p class="muted">${escapeHtml(
          job.field_reason || job.run_error || job.publish_error || "",
        )}</p>
        ${thread ? `<ol class="nature-x-thread">${thread}</ol>` : ""}
        <div class="nature-x-actions">${natureXActionsHtml(job)}</div>
      </article>
    `;
  }

  function natureXActionsHtml(job) {
    if (job.status === "field_review") {
      return `
        <label>Field
          <select data-action="field-select">
            <option value="Astronomy">Astronomy</option>
            <option value="Biology">Biology</option>
            <option value="Chemistry">Chemistry</option>
            <option value="Physics">Physics</option>
            <option value="Medicine">Medicine</option>
            <option value="Materials">Materials</option>
            <option value="CS/ML">CS/ML</option>
          </select>
        </label>
        <button type="button" class="primary-btn" data-action="field-approve">Approve field</button>
        <button type="button" data-action="field-skip">Skip</button>
      `;
    }
    if (job.status === "budget_review") {
      return `
        <button type="button" class="primary-btn" data-action="budget-continue">Continue (+$1)</button>
        <button type="button" data-action="budget-stop">Stop run</button>
      `;
    }
    if (job.status === "awaiting_publish") {
      return `
        <button type="button" class="primary-btn" data-action="publish-approve">Approve & publish</button>
        <button type="button" data-action="publish-reject">Reject</button>
      `;
    }
    return "";
  }

  function bindNatureXActions() {
    natureXListEl.querySelectorAll(".nature-x-card").forEach((card) => {
      const jobId = card.getAttribute("data-job-id");
      card.querySelector('[data-action="field-approve"]')?.addEventListener("click", async () => {
        const field = card.querySelector('[data-action="field-select"]')?.value;
        await fetchJson(`/api/nature-x/jobs/${encodeURIComponent(jobId)}/field-decision`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ field, skip: false }),
        });
        await refreshNatureXPanel();
      });
      card.querySelector('[data-action="field-skip"]')?.addEventListener("click", async () => {
        await fetchJson(`/api/nature-x/jobs/${encodeURIComponent(jobId)}/field-decision`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ skip: true, skip_reason: "Skipped by reviewer" }),
        });
        await refreshNatureXPanel();
      });
      card.querySelector('[data-action="budget-continue"]')?.addEventListener("click", async () => {
        await fetchJson(`/api/nature-x/jobs/${encodeURIComponent(jobId)}/budget-decision`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ action: "continue", raise_budget_by_usd: 1 }),
        });
        await refreshNatureXPanel();
      });
      card.querySelector('[data-action="budget-stop"]')?.addEventListener("click", async () => {
        await fetchJson(`/api/nature-x/jobs/${encodeURIComponent(jobId)}/budget-decision`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ action: "stop" }),
        });
        await refreshNatureXPanel();
      });
      card.querySelector('[data-action="publish-approve"]')?.addEventListener("click", async () => {
        const result = await fetchJson(
          `/api/nature-x/jobs/${encodeURIComponent(jobId)}/publish-decision`,
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ action: "approve" }),
          },
        );
        if (result.publish_error) {
          alert(result.publish_error);
        }
        await refreshNatureXPanel();
      });
      card.querySelector('[data-action="publish-reject"]')?.addEventListener("click", async () => {
        await fetchJson(`/api/nature-x/jobs/${encodeURIComponent(jobId)}/publish-decision`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ action: "reject", reject_reason: "Rejected by reviewer" }),
        });
        await refreshNatureXPanel();
      });
    });
  }
})();
