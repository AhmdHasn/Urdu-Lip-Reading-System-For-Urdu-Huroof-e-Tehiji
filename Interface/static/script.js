// =========================================
// ELEMENTS
// =========================================

const videoInput = document.getElementById("videoInput");
const selectButton = document.getElementById("selectButton");
const predictButton = document.getElementById("predictButton");

const uploadArea = document.getElementById("uploadArea");
const fileName = document.getElementById("fileName");

const videoPreview = document.getElementById("videoPreview");
const previewContainer = document.getElementById("previewContainer");

const loading = document.getElementById("loading");
const errorMessage = document.getElementById("errorMessage");
const resultSection = document.getElementById("resultSection");


// =========================================
// VARIABLES
// =========================================

let selectedVideo = null;
let previewURL = null;

const MAX_FILE_SIZE = 100 * 1024 * 1024;

const ALLOWED_EXTENSIONS = [
    "mp4",
    "avi",
    "mov",
    "mkv"
];


// =========================================
// SELECT VIDEO
// =========================================

selectButton.addEventListener("click", () => {
    videoInput.click();
});


// =========================================
// VALIDATE VIDEO
// =========================================

function validateVideo(file) {

    if (!file) {
        return "Please select a video.";
    }

    const extension = file.name
        .split(".")
        .pop()
        .toLowerCase();

    if (!ALLOWED_EXTENSIONS.includes(extension)) {
        return "Invalid video format. Use MP4, AVI, MOV or MKV.";
    }

    if (file.size > MAX_FILE_SIZE) {
        return "Video size must be smaller than 100 MB.";
    }

    if (file.size === 0) {
        return "The selected video is empty.";
    }

    return null;
}


// =========================================
// CLEAN PREVIOUS PREVIEW
// =========================================

function clearPreview() {

    videoPreview.pause();

    videoPreview.removeAttribute("src");
    videoPreview.load();

    previewContainer.style.display = "none";

    if (previewURL) {
        URL.revokeObjectURL(previewURL);
        previewURL = null;
    }

}


// =========================================
// RESET RESULTS
// =========================================

function clearResults() {

    resultSection.style.display = "none";

    document.getElementById("prediction").textContent = "--";

    document.getElementById("characterConfidence").textContent = "";

    document.getElementById("viseme").textContent = "--";

    document.getElementById("visemeConfidence").textContent = "";

    document.getElementById("framesProcessed").textContent = "--";

    document.getElementById("device").textContent = "--";

    document.getElementById("top5").innerHTML = "";

}


// =========================================
// DISPLAY ERROR
// =========================================

function showError(message) {

    errorMessage.textContent = message;

}


// =========================================
// LOAD VIDEO
// =========================================

function loadVideo(file) {

    clearResults();

    errorMessage.textContent = "";

    selectedVideo = null;

    const error = validateVideo(file);

    if (error) {

        clearPreview();

        fileName.textContent = "No video selected";

        predictButton.disabled = true;

        showError(error);

        return;

    }

    clearPreview();

    selectedVideo = file;

    previewURL = URL.createObjectURL(file);

    videoPreview.src = previewURL;

    previewContainer.style.display = "block";

    fileName.textContent = file.name;

    predictButton.disabled = false;

}


// =========================================
// VIDEO INPUT CHANGE
// =========================================

videoInput.addEventListener("change", () => {

    const file = videoInput.files[0];

    if (file) {
        loadVideo(file);
    }

});


// =========================================
// DRAG AND DROP
// =========================================

uploadArea.addEventListener("dragover", (event) => {

    event.preventDefault();

    uploadArea.classList.add("drag-active");

});


uploadArea.addEventListener("dragleave", (event) => {

    if (!uploadArea.contains(event.relatedTarget)) {
        uploadArea.classList.remove("drag-active");
    }

});


uploadArea.addEventListener("drop", (event) => {

    event.preventDefault();

    uploadArea.classList.remove("drag-active");

    const file = event.dataTransfer.files[0];

    if (!file) return;

    loadVideo(file);

});


// =========================================
// FORMAT CONFIDENCE
// =========================================

function formatConfidence(value) {

    const number = Number(value);

    if (!Number.isFinite(number)) {
        return value;
    }

    return number.toFixed(2);

}


// =========================================
// DISPLAY TOP 5 PREDICTIONS
// =========================================

function displayTop5(predictions) {

    const container = document.getElementById("top5");

    container.innerHTML = "";

    if (!Array.isArray(predictions) || predictions.length === 0) {

        container.textContent = "No alternative predictions available.";

        return;

    }

    predictions.forEach((item, index) => {

        const row = document.createElement("div");

        row.className = "top-item";

        const character = document.createElement("span");

        character.className = "top-character";

        character.textContent =
            `${index + 1}. ${item.character}`;


        const confidence = document.createElement("span");

        confidence.className = "top-confidence";

        confidence.textContent =
            `${formatConfidence(item.confidence)}%`;


        row.appendChild(character);

        row.appendChild(confidence);

        container.appendChild(row);

    });

}


// =========================================
// DISPLAY RESULTS
// =========================================

function displayResults(data) {

    document.getElementById("prediction").textContent =
        data.prediction ?? "--";


    document.getElementById("characterConfidence").textContent =
        `Confidence: ${formatConfidence(data.character_confidence)}%`;


    document.getElementById("viseme").textContent =
        data.viseme ?? "--";


    document.getElementById("visemeConfidence").textContent =
        `${formatConfidence(data.viseme_confidence)}%`;


    document.getElementById("framesProcessed").textContent =
        data.frames_processed ?? "--";


    document.getElementById("device").textContent =
        String(data.device ?? "Unknown").toUpperCase();


    displayTop5(data.top5);


    resultSection.style.display = "block";


    resultSection.scrollIntoView({
        behavior: "smooth",
        block: "start"
    });

}


// =========================================
// PREDICTION REQUEST
// =========================================

predictButton.addEventListener("click", async () => {

    if (!selectedVideo) {

        showError("Please select a video first.");

        return;

    }

    const formData = new FormData();

    formData.append("video", selectedVideo);


    // UI LOADING STATE

    loading.style.display = "block";

    predictButton.disabled = true;

    selectButton.disabled = true;

    videoInput.disabled = true;

    errorMessage.textContent = "";

    clearResults();


    try {

        // Send video to Flask backend

        const response = await fetch("/predict", {

            method: "POST",

            body: formData

        });


        // Handle invalid JSON responses

        let data;

        try {

            data = await response.json();

        } catch {

            throw new Error(
                "Server returned an invalid response. Please check Flask backend."
            );

        }


        // Handle backend errors

        if (!response.ok || !data.success) {

            throw new Error(
                data.error || "Video prediction failed."
            );

        }


        // Display recognition results

        displayResults(data);


    } catch (error) {

        console.error("Prediction Error:", error);

        showError(error.message || "Something went wrong.");


    } finally {

        // RESTORE UI

        loading.style.display = "none";

        predictButton.disabled = !selectedVideo;

        selectButton.disabled = false;

        videoInput.disabled = false;

    }

});