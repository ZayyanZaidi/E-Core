/**
 * TrashSortAI — Dashboard Module
 * =================================
 * Manages statistics display, Chart.js charts,
 * history feed, gallery, and model info.
 */

const DashboardModule = (() => {
    // ─── State ───────────────────────────────────────────
    let pieChart = null;
    let barChart = null;
    let currentGalleryCategory = "Hazardous";
    let currentGalleryPage = 1;

    const API_BASE = "";

    const CATEGORY_COLORS = {
        Hazardous: "#FF4757",
        "Non-Recyclable": "#FFA502",
        Organic: "#2ED573",
        Recyclable: "#1E90FF",
    };

    // ─── Initialize ──────────────────────────────────────
    function init() {
        initCharts();
        refreshStats();
        refreshHistory();
        refreshModelInfo();
        bindGalleryEvents();
    }

    // ─── Refresh Statistics ──────────────────────────────
    async function refreshStats() {
        try {
            const response = await fetch(`${API_BASE}/api/stats`);
            if (!response.ok) return;

            const stats = await response.json();
            updateStatsDisplay(stats);
            updateCharts(stats);
        } catch (err) {
            console.error("Failed to fetch stats:", err);
        }
    }

    // ─── Update Stats Cards ──────────────────────────────
    function updateStatsDisplay(stats) {
        animateStatValue("statTotal", stats.total || 0);

        const categories = stats.categories || {};
        animateStatValue(
            "statHazardous",
            categories["Hazardous"]?.count || 0
        );
        animateStatValue(
            "statNonRecyclable",
            categories["Non-Recyclable"]?.count || 0
        );
        animateStatValue("statOrganic", categories["Organic"]?.count || 0);
        animateStatValue(
            "statRecyclable",
            categories["Recyclable"]?.count || 0
        );
    }

    function animateStatValue(elementId, targetValue) {
        const el = document.getElementById(elementId);
        if (!el) return;

        const current = parseInt(el.textContent) || 0;
        if (current === targetValue) return;

        const duration = 600;
        const startTime = performance.now();

        function update(time) {
            const elapsed = time - startTime;
            const progress = Math.min(elapsed / duration, 1);
            const eased = 1 - Math.pow(1 - progress, 3);
            const value = Math.round(current + (targetValue - current) * eased);
            el.textContent = value;
            if (progress < 1) requestAnimationFrame(update);
        }

        requestAnimationFrame(update);
    }

    // ─── Charts ──────────────────────────────────────────
    function initCharts() {
        const pieCtx = document.getElementById("pieChart")?.getContext("2d");
        const barCtx = document.getElementById("barChart")?.getContext("2d");

        if (!pieCtx || !barCtx) return;

        // Chart.js global defaults
        Chart.defaults.color = "#94A3B8";
        Chart.defaults.borderColor = "rgba(255, 255, 255, 0.06)";
        Chart.defaults.font.family =
            "'Inter', -apple-system, BlinkMacSystemFont, sans-serif";

        const labels = Object.keys(CATEGORY_COLORS);
        const colors = Object.values(CATEGORY_COLORS);

        pieChart = new Chart(pieCtx, {
            type: "doughnut",
            data: {
                labels: labels,
                datasets: [
                    {
                        data: [0, 0, 0, 0],
                        backgroundColor: colors.map((c) => c + "CC"),
                        borderColor: colors,
                        borderWidth: 2,
                        hoverOffset: 12,
                    },
                ],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                cutout: "65%",
                plugins: {
                    legend: {
                        position: "bottom",
                        labels: {
                            padding: 16,
                            usePointStyle: true,
                            pointStyleWidth: 10,
                            font: { size: 12, weight: 500 },
                        },
                    },
                },
                animation: {
                    animateRotate: true,
                    animateScale: true,
                    duration: 800,
                },
            },
        });

        barChart = new Chart(barCtx, {
            type: "bar",
            data: {
                labels: labels,
                datasets: [
                    {
                        label: "Items Sorted",
                        data: [0, 0, 0, 0],
                        backgroundColor: colors.map((c) => c + "99"),
                        borderColor: colors,
                        borderWidth: 1,
                        borderRadius: 8,
                        borderSkipped: false,
                    },
                ],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { display: false },
                },
                scales: {
                    y: {
                        beginAtZero: true,
                        ticks: {
                            precision: 0,
                            font: { size: 11 },
                        },
                        grid: {
                            color: "rgba(255, 255, 255, 0.04)",
                        },
                    },
                    x: {
                        ticks: { font: { size: 11 } },
                        grid: { display: false },
                    },
                },
                animation: { duration: 800 },
            },
        });
    }

    function updateCharts(stats) {
        if (!pieChart || !barChart) return;

        const cats = stats.categories || {};
        const data = [
            cats["Hazardous"]?.count || 0,
            cats["Non-Recyclable"]?.count || 0,
            cats["Organic"]?.count || 0,
            cats["Recyclable"]?.count || 0,
        ];

        pieChart.data.datasets[0].data = data;
        pieChart.update("active");

        barChart.data.datasets[0].data = data;
        barChart.update("active");
    }

    // ─── History Feed ────────────────────────────────────
    async function refreshHistory() {
        try {
            const response = await fetch(`${API_BASE}/api/history?limit=10`);
            if (!response.ok) return;

            const history = await response.json();
            displayHistory(history);
        } catch (err) {
            console.error("Failed to fetch history:", err);
        }
    }

    function displayHistory(items) {
        const list = document.getElementById("historyList");
        if (!list) return;

        if (!items || items.length === 0) {
            list.innerHTML =
                '<p class="history-empty">No classifications yet</p>';
            return;
        }

        list.innerHTML = "";
        items.forEach((item) => {
            const el = document.createElement("div");
            el.className = "history-item";

            const time = item.timestamp
                ? new Date(item.timestamp).toLocaleTimeString([], {
                      hour: "2-digit",
                      minute: "2-digit",
                  })
                : "--:--";

            const conf = item.confidence
                ? `${(item.confidence * 100).toFixed(0)}%`
                : "--%";

            const thumbHTML = item.thumbnail_base64
                ? `<img class="history-thumb" src="${item.thumbnail_base64}" alt="${item.category}" />`
                : `<div class="history-thumb skeleton"></div>`;

            el.innerHTML = `
                ${thumbHTML}
                <div class="history-info">
                    <div class="history-cat" style="color:${
                        CATEGORY_COLORS[item.category] || "#fff"
                    }">${item.category || "Unknown"}</div>
                    <div class="history-time">${time}</div>
                </div>
                <div class="history-conf">${conf}</div>
            `;

            list.appendChild(el);
        });
    }

    // ─── Model Info ──────────────────────────────────────
    async function refreshModelInfo() {
        try {
            const response = await fetch(`${API_BASE}/api/model/status`);
            if (!response.ok) return;

            const status = await response.json();
            displayModelInfo(status);
            updateModelStatusBadge(status);
        } catch (err) {
            console.error("Failed to fetch model info:", err);
        }
    }

    function displayModelInfo(status) {
        const statusEl = document.getElementById("infoStatus");
        if (statusEl) {
            statusEl.textContent = status.loaded ? "✅ Loaded" : "❌ Not Loaded";
            statusEl.style.color = status.loaded
                ? "var(--clr-organic)"
                : "var(--clr-hazardous)";
        }

        const paramsEl = document.getElementById("infoParams");
        if (paramsEl && status.info?.parameters) {
            paramsEl.textContent = status.info.parameters.toLocaleString();
        }

        const inputEl = document.getElementById("infoInput");
        if (inputEl && status.info?.input_shape) {
            inputEl.textContent = status.info.input_shape;
        }

        const threshEl = document.getElementById("infoThreshold");
        if (threshEl) {
            threshEl.textContent = `${(
                status.confidence_threshold * 100
            ).toFixed(0)}%`;
        }
    }

    function updateModelStatusBadge(status) {
        const badge = document.getElementById("modelStatus");
        if (!badge) return;

        const dot = badge.querySelector(".status-dot");
        const text = badge.querySelector(".status-text");

        if (status.loaded) {
            dot.className = "status-dot loaded";
            text.textContent = "Model Ready";
        } else if (status.model_exists) {
            dot.className = "status-dot";
            text.textContent = "Model Loading…";
        } else {
            dot.className = "status-dot error";
            text.textContent = "Model Not Found";
        }
    }

    // ─── Gallery ─────────────────────────────────────────
    function bindGalleryEvents() {
        // Tab clicks
        const tabs = document.querySelectorAll(".gallery-tab");
        tabs.forEach((tab) => {
            tab.addEventListener("click", () => {
                tabs.forEach((t) => {
                    t.classList.remove("active");
                    t.setAttribute("aria-selected", "false");
                });
                tab.classList.add("active");
                tab.setAttribute("aria-selected", "true");

                currentGalleryCategory = tab.dataset.category;
                currentGalleryPage = 1;
                loadGallery();
            });
        });

        // Pagination
        document.getElementById("btnPrevPage")?.addEventListener("click", () => {
            if (currentGalleryPage > 1) {
                currentGalleryPage--;
                loadGallery();
            }
        });

        document.getElementById("btnNextPage")?.addEventListener("click", () => {
            currentGalleryPage++;
            loadGallery();
        });
    }

    async function loadGallery() {
        try {
            const response = await fetch(
                `${API_BASE}/api/gallery/${encodeURIComponent(
                    currentGalleryCategory
                )}?page=${currentGalleryPage}&per_page=20`
            );
            if (!response.ok) return;

            const gallery = await response.json();
            displayGallery(gallery);
        } catch (err) {
            console.error("Failed to load gallery:", err);
        }
    }

    function displayGallery(gallery) {
        const grid = document.getElementById("galleryGrid");
        const pageInfo = document.getElementById("pageInfo");
        const prevBtn = document.getElementById("btnPrevPage");
        const nextBtn = document.getElementById("btnNextPage");

        if (!grid) return;

        if (!gallery.items || gallery.items.length === 0) {
            grid.innerHTML = `
                <div class="gallery-empty" id="galleryEmpty">
                    <span class="empty-icon">📭</span>
                    <p>No images sorted into ${currentGalleryCategory} yet</p>
                    <p class="hint">Use the camera to classify and save waste images</p>
                </div>
            `;
        } else {
            grid.innerHTML = "";
            gallery.items.forEach((item, idx) => {
                const el = document.createElement("div");
                el.className = "gallery-item";
                el.style.animationDelay = `${idx * 50}ms`;

                const time = item.timestamp
                    ? new Date(item.timestamp).toLocaleDateString()
                    : "";
                const conf = item.confidence
                    ? `${(item.confidence * 100).toFixed(0)}%`
                    : "";

                const imgSrc =
                    item.thumbnail_base64 || "data:image/gif;base64,R0lGODlhAQABAIAAAP///wAAACH5BAEAAAAALAAAAAABAAEAAAICRAEAOw==";

                el.innerHTML = `
                    <img src="${imgSrc}" alt="${item.category} waste" loading="lazy" />
                    <div class="gallery-item-overlay">
                        <span class="gallery-item-conf">${conf}</span>
                        <span class="gallery-item-time">${time}</span>
                    </div>
                `;
                grid.appendChild(el);
            });
        }

        // Pagination
        if (pageInfo) {
            pageInfo.textContent = `Page ${gallery.page} of ${gallery.pages}`;
        }
        if (prevBtn) {
            prevBtn.disabled = gallery.page <= 1;
        }
        if (nextBtn) {
            nextBtn.disabled = gallery.page >= gallery.pages;
        }
    }

    // ─── Public API ──────────────────────────────────────
    return {
        init,
        refreshStats,
        refreshHistory,
        refreshModelInfo,
        loadGallery,
    };
})();
