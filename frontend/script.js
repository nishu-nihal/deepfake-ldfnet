const imageInput = document.getElementById("imageInput");
const uploadArea = document.getElementById("uploadArea");
const previewContainer = document.getElementById("previewContainer");
const imagePreview = document.getElementById("imagePreview");
const removeImage = document.getElementById("removeImage");
const analyzeButton = document.getElementById("analyzeButton");
const statusMessage = document.getElementById("statusMessage");

const videoInput = document.getElementById("videoInput");
const videoUploadArea = document.getElementById("videoUploadArea");
const videoPreviewContainer = document.getElementById("videoPreviewContainer");
const videoPreview = document.getElementById("videoPreview");
const removeVideo = document.getElementById("removeVideo");
const analyzeVideoButton = document.getElementById("analyzeVideoButton");
const videoStatusMessage = document.getElementById("videoStatusMessage");

const resultCard = document.getElementById("resultCard");

let selectedFile = null;
let previewUrl = null;
let selectedVideo = null;
let videoPreviewUrl = null;

const MAX_IMAGE_SIZE = 10 * 1024 * 1024;
const MAX_VIDEO_SIZE = 100 * 1024 * 1024;

const ALLOWED_IMAGES = ["image/jpeg", "image/png", "image/webp"];
const ALLOWED_VIDEOS = [".mp4", ".mov", ".avi", ".mkv"];

function clearImage() {
    if (previewUrl) URL.revokeObjectURL(previewUrl);

    previewUrl = null;
    selectedFile = null;
    imageInput.value = "";
    imagePreview.removeAttribute("src");
    previewContainer.hidden = true;
    uploadArea.hidden = false;
    analyzeButton.disabled = true;
    statusMessage.textContent = "";
    resultCard.hidden = true;
}

function clearVideo() {
    if (videoPreviewUrl) URL.revokeObjectURL(videoPreviewUrl);

    videoPreviewUrl = null;
    selectedVideo = null;
    videoInput.value = "";
    videoPreview.removeAttribute("src");
    videoPreview.load();
    videoPreviewContainer.hidden = true;
    videoUploadArea.hidden = false;
    analyzeVideoButton.disabled = true;
    videoStatusMessage.textContent = "";
    resultCard.hidden = true;
}

imageInput.addEventListener("change", () => {
    const file = imageInput.files[0];
    if (!file) return;

    if (!ALLOWED_IMAGES.includes(file.type)) {
        clearImage();
        statusMessage.textContent = "Please select a JPG, PNG or WEBP image.";
        return;
    }

    if (file.size > MAX_IMAGE_SIZE) {
        clearImage();
        statusMessage.textContent = "Image must be smaller than 10 MB.";
        return;
    }

    if (previewUrl) URL.revokeObjectURL(previewUrl);

    selectedFile = file;
    previewUrl = URL.createObjectURL(file);
    imagePreview.src = previewUrl;

    previewContainer.hidden = false;
    uploadArea.hidden = true;
    analyzeButton.disabled = false;
    statusMessage.textContent = "Image selected successfully.";
    resultCard.hidden = true;
});

removeImage.addEventListener("click", clearImage);

videoInput.addEventListener("change", () => {
    const file = videoInput.files[0];
    if (!file) return;

    const extension = "." + file.name.split(".").pop().toLowerCase();

    if (!ALLOWED_VIDEOS.includes(extension)) {
        clearVideo();
        videoStatusMessage.textContent = "Please select a supported video format.";
        return;
    }

    if (file.size > MAX_VIDEO_SIZE) {
        clearVideo();
        videoStatusMessage.textContent = "Video must be smaller than 100 MB.";
        return;
    }

    if (videoPreviewUrl) URL.revokeObjectURL(videoPreviewUrl);

    selectedVideo = file;
    videoPreviewUrl = URL.createObjectURL(file);
    videoPreview.src = videoPreviewUrl;

    videoPreviewContainer.hidden = false;
    videoUploadArea.hidden = true;
    analyzeVideoButton.disabled = false;
    videoStatusMessage.textContent = "Video selected successfully.";
    resultCard.hidden = true;
});

removeVideo.addEventListener("click", clearVideo);

function displayResult(data, title) {
    document.getElementById("resultTitle").textContent = title;

    document.getElementById("prediction").textContent =
        "Prediction: " + data.predicted_class;

    const real = data.real_probability * 100;
    const fake = data.fake_probability * 100;

    document.getElementById("realProbability").textContent =
        real.toFixed(2) + "%";

    document.getElementById("fakeProbability").textContent =
        fake.toFixed(2) + "%";

    document.getElementById("realBar").style.width = real + "%";
    document.getElementById("fakeBar").style.width = fake + "%";

    document.getElementById("frameCount").textContent =
        data.frames_analyzed
            ? "Frames analyzed: " + data.frames_analyzed
            : "";

    resultCard.hidden = false;
    resultCard.scrollIntoView({ behavior: "smooth", block: "center" });
}

async function sendForPrediction(endpoint, fieldName, file, button, status, title) {
    const formData = new FormData();
    formData.append(fieldName, file);

    button.disabled = true;
    status.textContent = "Analyzing. Please wait...";
    resultCard.hidden = true;

    try {
        const response = await fetch(endpoint, {
            method: "POST",
            body: formData
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || "Prediction failed.");
        }

        if (!data.success) {
            throw new Error(data.error || "Prediction failed.");
        }

        displayResult(data, title);
        status.textContent = "Analysis completed.";

    } catch (error) {
        status.textContent = error.message;

    } finally {
        button.disabled = false;
    }
}

analyzeButton.addEventListener("click", () => {
    if (!selectedFile) return;

    sendForPrediction(
        "/predict",
        "image",
        selectedFile,
        analyzeButton,
        statusMessage,
        "Image Analysis Result"
    );
});

analyzeVideoButton.addEventListener("click", () => {
    if (!selectedVideo) return;

    sendForPrediction(
        "/predict-video",
        "video",
        selectedVideo,
        analyzeVideoButton,
        videoStatusMessage,
        "Video Analysis Result"
    );
});

// Grad-CAM Explainable AI
const explainButton = document.getElementById("explainButton");
const explanationSection = document.getElementById("explanationSection");
const gradcamImage = document.getElementById("gradcamImage");

explainButton.addEventListener("click", async () => {
    if (!selectedFile) {
        statusMessage.textContent = "Please select an image first.";
        return;
    }

    explainButton.disabled = true;
    explainButton.textContent = "Generating heatmap...";
    statusMessage.textContent = "Generating Grad-CAM explanation...";
    explanationSection.hidden = true;

    try {
        const formData = new FormData();
        formData.append("image", selectedFile);

        const response = await fetch("/explain", {
            method: "POST",
            body: formData
        });

        const data = await response.json();

        if (!response.ok || !data.success) {
            throw new Error(data.error || "Grad-CAM generation failed.");
        }

        gradcamImage.src = data.heatmap_url + "?t=" + Date.now();
        explanationSection.hidden = false;
        statusMessage.textContent =
            "Grad-CAM explanation generated successfully.";

    } catch (error) {
        statusMessage.textContent = error.message;

    } finally {
        explainButton.disabled = false;
        explainButton.textContent = "Explain Prediction (Grad-CAM)";
    }
});
