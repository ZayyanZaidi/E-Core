/**
 * TrashSortAI — Camera Module
 * ============================
 * Handles WebRTC camera access, switching, frame capture,
 * and file upload as an alternative input method.
 */

const CameraModule = (() => {
    // ─── State ───────────────────────────────────────────
    let stream = null;
    let videoElement = null;
    let canvasElement = null;
    let facingMode = "environment"; // "user" or "environment"
    let isActive = false;

    // ─── Initialize ──────────────────────────────────────
    function init() {
        videoElement = document.getElementById("cameraFeed");
        canvasElement = document.getElementById("captureCanvas");

        if (!videoElement || !canvasElement) {
            console.error("Camera elements not found in DOM.");
            return;
        }

        startCamera();
    }

    // ─── Start Camera ────────────────────────────────────
    async function startCamera() {
        try {
            // Stop existing stream
            stopCamera();

            const constraints = {
                video: {
                    facingMode: facingMode,
                    width: { ideal: 1280 },
                    height: { ideal: 960 },
                },
                audio: false,
            };

            stream = await navigator.mediaDevices.getUserMedia(constraints);
            videoElement.srcObject = stream;

            await videoElement.play();
            isActive = true;

            // Hide placeholder, show video
            const placeholder = document.getElementById("cameraPlaceholder");
            if (placeholder) placeholder.classList.add("hidden");

            console.log(
                `Camera started (${facingMode}): ` +
                `${videoElement.videoWidth}x${videoElement.videoHeight}`
            );

            return true;
        } catch (err) {
            console.error("Camera access failed:", err);
            isActive = false;

            // Show placeholder
            const placeholder = document.getElementById("cameraPlaceholder");
            if (placeholder) placeholder.classList.remove("hidden");

            return false;
        }
    }

    // ─── Stop Camera ─────────────────────────────────────
    function stopCamera() {
        if (stream) {
            stream.getTracks().forEach((track) => track.stop());
            stream = null;
        }
        isActive = false;
    }

    // ─── Flip Camera ─────────────────────────────────────
    async function flipCamera() {
        facingMode = facingMode === "environment" ? "user" : "environment";
        return await startCamera();
    }

    // ─── Capture Frame ───────────────────────────────────
    function captureFrame() {
        if (!isActive || !videoElement || videoElement.readyState < 2) {
            console.warn("Camera not ready for capture.");
            return null;
        }

        // Set canvas to video dimensions
        const width = videoElement.videoWidth;
        const height = videoElement.videoHeight;
        canvasElement.width = width;
        canvasElement.height = height;

        // Draw current frame
        const ctx = canvasElement.getContext("2d");
        ctx.drawImage(videoElement, 0, 0, width, height);

        // Convert to base64 JPEG
        const base64 = canvasElement.toDataURL("image/jpeg", 0.92);

        // Add capture animation
        triggerCaptureAnimation();

        return base64;
    }

    // ─── Capture Animation ───────────────────────────────
    function triggerCaptureAnimation() {
        const wrapper = document.getElementById("cameraWrapper");
        if (!wrapper) return;

        // Flash effect
        const flash = document.createElement("div");
        flash.style.cssText = `
            position: absolute; inset: 0; z-index: 10;
            background: rgba(255,255,255,0.6);
            pointer-events: none;
            animation: flashFade 0.3s ease forwards;
        `;
        wrapper.appendChild(flash);

        // Add keyframe dynamically
        if (!document.getElementById("flashStyle")) {
            const style = document.createElement("style");
            style.id = "flashStyle";
            style.textContent = `
                @keyframes flashFade {
                    from { opacity: 1; }
                    to { opacity: 0; }
                }
            `;
            document.head.appendChild(style);
        }

        setTimeout(() => flash.remove(), 300);

        // Button animation
        const btn = document.getElementById("btnCapture");
        if (btn) {
            btn.classList.add("capturing");
            setTimeout(() => btn.classList.remove("capturing"), 500);
        }
    }

    // ─── Read File as Base64 ─────────────────────────────
    function readFileAsBase64(file) {
        return new Promise((resolve, reject) => {
            if (!file || !file.type.startsWith("image/")) {
                reject(new Error("Invalid image file."));
                return;
            }

            const reader = new FileReader();
            reader.onload = () => resolve(reader.result);
            reader.onerror = () => reject(reader.error);
            reader.readAsDataURL(file);
        });
    }

    // ─── Public API ──────────────────────────────────────
    return {
        init,
        startCamera,
        stopCamera,
        flipCamera,
        captureFrame,
        readFileAsBase64,
        get isActive() { return isActive; },
    };
})();
