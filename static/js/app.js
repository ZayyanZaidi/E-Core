/**
 * TrashSortAI — Main Application Controller
 * =============================================
 * Orchestrates all modules, handles navigation,
 * onboarding, toasts, and keyboard shortcuts.
 */

const AppModule = (() => {
    // ─── State ───────────────────────────────────────────
    let currentView = "camera";
    let onboardingDismissed = false;

    // ─── Initialize ──────────────────────────────────────
    function init() {
        console.log("🤖 TrashSortAI initializing...");

        // Check onboarding
        if (localStorage.getItem("trashsortai_onboarded")) {
            dismissOnboarding(false);
        }

        // Initialize modules
        CameraModule.init();
        DashboardModule.init();

        // Bind events
        bindNavigation();
        bindCameraControls();
        bindOnboarding();
        bindKeyboardShortcuts();

        // Spawn background particles
        spawnParticles();

        console.log("✅ TrashSortAI ready.");
    }

    // ─── Navigation ──────────────────────────────────────
    function bindNavigation() {
        const navBtns = document.querySelectorAll(".nav-btn");

        navBtns.forEach((btn) => {
            btn.addEventListener("click", () => {
                const view = btn.dataset.view;
                if (!view || view === currentView) return;

                switchView(view);

                // Update active state
                navBtns.forEach((b) => b.classList.remove("active"));
                btn.classList.add("active");
            });
        });
    }

    function switchView(view) {
        // Hide all panels
        document.querySelectorAll(".view-panel").forEach((panel) => {
            panel.classList.remove("active");
        });

        // Show target panel
        const targetId = `view${capitalize(view)}`;
        const target = document.getElementById(targetId);
        if (target) {
            target.classList.add("active");
        }

        currentView = view;

        // Load data for view
        if (view === "dashboard") {
            DashboardModule.refreshStats();
            DashboardModule.refreshHistory();
            DashboardModule.refreshModelInfo();
        } else if (view === "gallery") {
            DashboardModule.loadGallery();
        }
    }

    // ─── Camera Controls ─────────────────────────────────
    function bindCameraControls() {
        // Capture button
        const btnCapture = document.getElementById("btnCapture");
        if (btnCapture) {
            btnCapture.addEventListener("click", handleCapture);
        }

        // Flip camera
        const btnFlip = document.getElementById("btnFlipCamera");
        if (btnFlip) {
            btnFlip.addEventListener("click", () => {
                CameraModule.flipCamera();
            });
        }

        // File upload
        const fileInput = document.getElementById("fileInput");
        if (fileInput) {
            fileInput.addEventListener("change", handleFileUpload);
        }

        // Retry camera
        const btnRetry = document.getElementById("btnRetryCamera");
        if (btnRetry) {
            btnRetry.addEventListener("click", () => {
                CameraModule.startCamera();
            });
        }

        // Save result
        const btnSave = document.getElementById("btnSaveResult");
        if (btnSave) {
            btnSave.addEventListener("click", async () => {
                btnSave.disabled = true;
                btnSave.textContent = "⏳ Saving…";
                await ClassifierModule.saveToDataset();
                DashboardModule.refreshHistory();
            });
        }

        // Retake
        const btnRetake = document.getElementById("btnRetake");
        if (btnRetake) {
            btnRetake.addEventListener("click", () => {
                ClassifierModule.reset();
                CameraModule.startCamera();
            });
        }
    }

    async function handleCapture() {
        const base64 = CameraModule.captureFrame();
        if (!base64) {
            showToast("Camera not ready. Try again.", "warning");
            return;
        }

        // Pause camera while classifying
        CameraModule.stopCamera();

        // Classify
        const result = await ClassifierModule.classify(base64);

        if (result) {
            // Update history sidebar
            DashboardModule.refreshHistory();
        }
    }

    async function handleFileUpload(event) {
        const file = event.target.files?.[0];
        if (!file) return;

        try {
            const base64 = await CameraModule.readFileAsBase64(file);

            // Show uploaded image in video area by drawing on a temp canvas
            showUploadedImage(base64);

            // Classify
            const result = await ClassifierModule.classify(base64);

            if (result) {
                DashboardModule.refreshHistory();
            }
        } catch (err) {
            showToast(`Upload failed: ${err.message}`, "error");
        }

        // Reset file input
        event.target.value = "";
    }

    function showUploadedImage(base64) {
        const video = document.getElementById("cameraFeed");
        const canvas = document.getElementById("captureCanvas");
        const wrapper = document.getElementById("cameraWrapper");

        if (!canvas || !wrapper) return;

        // Stop camera
        CameraModule.stopCamera();

        // Hide video, show canvas
        if (video) video.style.display = "none";

        const img = new Image();
        img.onload = () => {
            canvas.width = img.width;
            canvas.height = img.height;
            canvas.style.display = "block";
            canvas.style.width = "100%";
            canvas.style.height = "100%";
            canvas.style.objectFit = "cover";

            const ctx = canvas.getContext("2d");
            ctx.drawImage(img, 0, 0);
        };
        img.src = base64;

        // Hide placeholder
        const placeholder = document.getElementById("cameraPlaceholder");
        if (placeholder) placeholder.classList.add("hidden");
    }

    // ─── Onboarding ──────────────────────────────────────
    function bindOnboarding() {
        const btn = document.getElementById("btnStartApp");
        if (btn) {
            btn.addEventListener("click", () => dismissOnboarding(true));
        }
    }

    function dismissOnboarding(animate) {
        const overlay = document.getElementById("onboardingOverlay");
        if (!overlay) return;

        if (animate) {
            overlay.classList.add("hidden");
            localStorage.setItem("trashsortai_onboarded", "1");
        } else {
            overlay.style.display = "none";
        }
        onboardingDismissed = true;
    }

    // ─── Keyboard Shortcuts ──────────────────────────────
    function bindKeyboardShortcuts() {
        document.addEventListener("keydown", (e) => {
            // Don't fire if typing in an input
            if (
                e.target.tagName === "INPUT" ||
                e.target.tagName === "SELECT" ||
                e.target.tagName === "TEXTAREA"
            ) {
                return;
            }

            switch (e.key) {
                case " ": // Space — capture
                    e.preventDefault();
                    if (currentView === "camera") handleCapture();
                    break;
                case "1":
                    switchViewByKey("camera");
                    break;
                case "2":
                    switchViewByKey("dashboard");
                    break;
                case "3":
                    switchViewByKey("gallery");
                    break;
                case "f":
                case "F":
                    if (currentView === "camera") CameraModule.flipCamera();
                    break;
                case "s":
                case "S":
                    if (
                        currentView === "camera" &&
                        ClassifierModule.currentResult &&
                        !ClassifierModule.isSaved
                    ) {
                        ClassifierModule.saveToDataset().then(() => {
                            DashboardModule.refreshHistory();
                        });
                    }
                    break;
                case "r":
                case "R":
                    if (currentView === "camera") {
                        ClassifierModule.reset();
                        // Restore video display
                        const video = document.getElementById("cameraFeed");
                        const canvas = document.getElementById("captureCanvas");
                        if (video) video.style.display = "block";
                        if (canvas) {
                            canvas.style.display = "none";
                        }
                        CameraModule.startCamera();
                    }
                    break;
            }
        });
    }

    function switchViewByKey(view) {
        switchView(view);
        document.querySelectorAll(".nav-btn").forEach((btn) => {
            btn.classList.toggle("active", btn.dataset.view === view);
        });
    }

    // ─── Toast Notifications ─────────────────────────────
    function showToast(message, type = "info") {
        const container = document.getElementById("toastContainer");
        if (!container) return;

        const icons = {
            success: "✅",
            error: "❌",
            warning: "⚠️",
            info: "ℹ️",
        };

        const toast = document.createElement("div");
        toast.className = `toast ${type}`;
        toast.innerHTML = `
            <span class="toast-icon">${icons[type] || "ℹ️"}</span>
            <span>${message}</span>
        `;

        container.appendChild(toast);

        // Auto-dismiss after 4s
        setTimeout(() => {
            toast.classList.add("toast-out");
            setTimeout(() => toast.remove(), 300);
        }, 4000);
    }

    // ─── Background Particles ────────────────────────────
    function spawnParticles() {
        const container = document.getElementById("bgParticles");
        if (!container) return;

        const colors = ["#FF475733", "#FFA50233", "#2ED57333", "#1E90FF33"];

        for (let i = 0; i < 20; i++) {
            const particle = document.createElement("div");
            particle.className = "particle";

            const size = Math.random() * 6 + 2;
            const x = Math.random() * 100;
            const duration = Math.random() * 15 + 10;
            const delay = Math.random() * 15;
            const color = colors[Math.floor(Math.random() * colors.length)];

            particle.style.cssText = `
                width: ${size}px;
                height: ${size}px;
                left: ${x}%;
                background: ${color};
                animation-duration: ${duration}s;
                animation-delay: ${delay}s;
            `;

            container.appendChild(particle);
        }
    }

    // ─── Utilities ───────────────────────────────────────
    function capitalize(str) {
        return str.charAt(0).toUpperCase() + str.slice(1);
    }

    // ─── Public API ──────────────────────────────────────
    return {
        init,
        showToast,
        switchView,
    };
})();

// ─── Boot ────────────────────────────────────────────────
document.addEventListener("DOMContentLoaded", () => {
    AppModule.init();
});
