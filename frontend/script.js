function sendImage() {
    const fileInput = document.getElementById("imageUpload");
    const file = fileInput.files[0];

    if (!file) {
        alert("Please select an image first!");
        return;
    }

    // 1. SHOW ORIGINAL PREVIEW
    // This uses FileReader to show the image BEFORE sending it to the server
    const reader = new FileReader();
    reader.onload = (e) => {
        const img = document.getElementById("originalImage");
        img.src = e.target.result;
        img.style.display = "block"; // Make the image visible
        document.getElementById("origPlaceholder").style.display = "none"; // Hide "No Image" text
    };
    reader.readAsDataURL(file);

    const formData = new FormData();
    formData.append("image", file);

    console.log("Sending request to backend...");

    // 2. BACKEND COMMUNICATION
    fetch("http://127.0.0.1:5000/predict", {
        method: "POST",
        body: formData
    })
    .then(response => {
        if (!response.ok) throw new Error("Backend Error");
        return response.json();
    })
    .then(data => {
        console.log("Prediction received!");

        // 3. UPDATE PREDICTION MASK BOX
        const predImg = document.getElementById("predictionImage");
        predImg.src = data.prediction;
        predImg.style.display = "block";
        document.getElementById("predPlaceholder").style.display = "none";

        // 4. UPDATE OVERLAY VIEW BOX
        const overImg = document.getElementById("overlayImage");
        overImg.src = data.prediction; // Using prediction for overlay
        overImg.style.display = "block";
        document.getElementById("overPlaceholder").style.display = "none";

        // 5. UPDATE IOU SCORE
        document.getElementById("iouScoreDisplay").innerText = "IoU Score: " + data.iou;
    })
    .catch(error => {
        console.error("Error:", error);
        alert("Failed to connect to backend. Is app.py running?");
    });
}