/**
 * TrashSortAI — Classifier Module
 * ==================================
 * Handles API communication for image classification,
 * saving, and result display.
 */

const ClassifierModule = (() => {
    // ─── State ───────────────────────────────────────────
    let currentResult = null;
    let currentImageBase64 = null;
    let isSaved = false;

    const API_BASE = "";

    // ─── Classify Image ──────────────────────────────────
    async function classify(base64Image) {
        currentImageBase64 = base64Image;
        currentResult = null;
        isSaved = false;

        showLoading();

        try {
            const response = await fetch(`${API_BASE}/api/classify`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ image: base64Image }),
            });

            if (!response.ok) {
                const err = await response.json().catch(() => ({}));
                throw new Error(err.error || `HTTP ${response.status}`);
            }

            currentResult = await response.json();

            if (currentResult.error) {
                showError(currentResult.error);
                return null;
            }

            displayResult(currentResult);
            return currentResult;
        } catch (err) {
            console.error("Classification failed:", err);
            showError(err.message);
            return null;
        }
    }

    // ─── Display Result ──────────────────────────────────
    function displayResult(result) {
        // Hide loading, empty; show result card
        hide("resultLoading");
        hide("resultEmpty");
        show("resultCard");

        const card = document.getElementById("resultCard");
        const catClass = result.category.toLowerCase().replace(/[^a-z]/g, "-");

        // Remove old category classes
        card.className = "result-card";
        card.classList.add(`cat-${catClass}`);

        // Icon & category
        document.getElementById("resultIcon").textContent = result.icon || "❓";
        document.getElementById("resultCategory").textContent = result.category;
        document.getElementById("resultCategory").style.color = result.color;
        document.getElementById("resultDescription").textContent =
            result.description || "";

        // Confidence bar
        const confidence = result.confidence * 100;
        const fill = document.getElementById("confidenceFill");
        fill.style.width = "0%";
        fill.style.background = `linear-gradient(90deg, ${result.color}88, ${result.color})`;

        // Animate fill
        requestAnimationFrame(() => {
            setTimeout(() => {
                fill.style.width = `${confidence}%`;
            }, 50);
        });

        // Confidence value (animate count-up)
        animateNumber("confidenceValue", 0, confidence, 800, "%");

        // Confidence label
        const label = document.getElementById("confidenceLabel");
        label.textContent = result.above_threshold
            ? "✓ Above confidence threshold"
            : "⚠ Below confidence threshold — verify manually";
        label.style.color = result.above_threshold
            ? "var(--clr-organic)"
            : "var(--clr-non-recyclable)";

        // All scores breakdown
        const breakdownEl = document.getElementById("scoresBreakdown");
        breakdownEl.innerHTML = "";

        const categoryColors = {
            Hazardous: "#FF4757",
            "Non-Recyclable": "#FFA502",
            Organic: "#2ED573",
            Recyclable: "#1E90FF",
        };

        if (result.all_scores) {
            // Sort by score descending
            const sorted = Object.entries(result.all_scores).sort(
                (a, b) => b[1] - a[1]
            );

            sorted.forEach(([cat, score]) => {
                const pct = (score * 100).toFixed(1);
                const color = categoryColors[cat] || "#888";
                const row = document.createElement("div");
                row.className = "score-row";
                row.innerHTML = `
                    <span class="score-label">${cat}</span>
                    <div class="score-bar">
                        <div class="score-fill" style="width:${pct}%; background:${color};"></div>
                    </div>
                    <span class="score-value">${pct}%</span>
                `;
                breakdownEl.appendChild(row);
            });
        }

        // Subcategories
        const subList = document.getElementById("subcategoryList");
        subList.innerHTML = "";
        if (result.subcategories && result.subcategories.length > 0) {
            show("subcategoriesSection");
            result.subcategories.forEach((sub) => {
                const tag = document.createElement("span");
                tag.className = "subcategory-tag";
                tag.textContent = sub;
                subList.appendChild(tag);
            });
        } else {
            hide("subcategoriesSection");
        }

        // Reset save button
        const saveBtn = document.getElementById("btnSaveResult");
        saveBtn.textContent = "✅ Save to Dataset";
        saveBtn.classList.remove("saved");
        saveBtn.disabled = false;

        // Reset correction select
        document.getElementById("correctionSelect").value = "";

        // Activate scan overlay briefly
        const scanOverlay = document.getElementById("scanOverlay");
        scanOverlay.classList.add("active");
        setTimeout(() => scanOverlay.classList.remove("active"), 2000);
    }

    // ─── Save to Dataset ─────────────────────────────────
    async function saveToDataset() {
        if (!currentResult || !currentImageBase64 || isSaved) return null;

        const correctionSelect = document.getElementById("correctionSelect");
        const correctedCategory = correctionSelect.value;
        const userCorrected = !!correctedCategory;
        const category = correctedCategory || currentResult.category;

        try {
            const response = await fetch(`${API_BASE}/api/save`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    image: currentImageBase64,
                    category: category,
                    confidence: currentResult.confidence,
                    all_scores: currentResult.all_scores,
                    user_corrected: userCorrected,
                    original_category: userCorrected
                        ? currentResult.category
                        : null,
                }),
            });

            if (!response.ok) {
                const err = await response.json().catch(() => ({}));
                throw new Error(err.error || `HTTP ${response.status}`);
            }

            const saveResult = await response.json();
            isSaved = true;

            // Update save button
            const saveBtn = document.getElementById("btnSaveResult");
            saveBtn.textContent = `✅ Saved to ${category}`;
            saveBtn.classList.add("saved");

            // Show toast
            AppModule.showToast(
                `Image saved to ${category} dataset`,
                "success"
            );

            // Refresh history & stats
            DashboardModule.refreshStats();

            return saveResult;
        } catch (err) {
            console.error("Save failed:", err);
            AppModule.showToast(`Save failed: ${err.message}`, "error");
            return null;
        }
    }

    // ─── Reset State ─────────────────────────────────────
    function reset() {
        currentResult = null;
        currentImageBase64 = null;
        isSaved = false;

        hide("resultCard");
        hide("resultLoading");
        show("resultEmpty");
    }

    // ─── Loading State ───────────────────────────────────
    function showLoading() {
        hide("resultEmpty");
        hide("resultCard");
        show("resultLoading");
    }

    // ─── Error State ─────────────────────────────────────
    function showError(message) {
        hide("resultLoading");
        hide("resultCard");
        show("resultEmpty");

        AppModule.showToast(message, "error");
    }

    // ─── Animate Number ──────────────────────────────────
    function animateNumber(elementId, start, end, duration, suffix = "") {
        const el = document.getElementById(elementId);
        if (!el) return;

        const startTime = performance.now();

        function update(currentTime) {
            const elapsed = currentTime - startTime;
            const progress = Math.min(elapsed / duration, 1);

            // Ease out cubic
            const eased = 1 - Math.pow(1 - progress, 3);
            const current = start + (end - start) * eased;

            el.textContent = `${current.toFixed(1)}${suffix}`;

            if (progress < 1) {
                requestAnimationFrame(update);
            }
        }

        requestAnimationFrame(update);
    }

    // ─── Helpers ─────────────────────────────────────────
    function show(id) {
        const el = document.getElementById(id);
        if (el) el.classList.remove("hidden");
    }

    function hide(id) {
        const el = document.getElementById(id);
        if (el) el.classList.add("hidden");
    }

    // ─── Public API ──────────────────────────────────────
    return {
        classify,
        saveToDataset,
        reset,
        get currentResult() { return currentResult; },
        get isSaved() { return isSaved; },
    };
})();
