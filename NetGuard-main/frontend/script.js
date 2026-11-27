
const API_URL = "http://127.0.0.1:5000";

let totalScans = 0;
let totalAttacks = 0;
let normalTraffic = 0;
let trafficChart;

// Initialize Dashboard
document.addEventListener("DOMContentLoaded", () => {
    checkAPI();
    initializeChart();
});

// Check Flask API Connection
async function checkAPI() {
    const status = document.getElementById("apiStatus");

    try {
        const response = await fetch(`${API_URL}/`);

        if (!response.ok) throw new Error("API unavailable");

        status.textContent = "Connected";
        status.style.color = "#22c55e";
    } catch (error) {
        status.textContent = "Disconnected";
        status.style.color = "#ef4444";
    }
}

// Initialize Chart
function initializeChart() {
    const ctx = document.getElementById("trafficChart");

    trafficChart = new Chart(ctx, {
        type: "doughnut",
        data: {
            labels: ["Normal Traffic", "Attacks"],
            datasets: [{
                data: [0, 0],
                backgroundColor: ["#22c55e", "#ef4444"],
                borderWidth: 0
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    labels: {
                        color: "#e5e7eb"
                    }
                }
            }
        }
    });
}

// Upload JSON File
document.getElementById("jsonFile").addEventListener("change", function () {
    const file = this.files[0];

    if (!file) return;

    const reader = new FileReader();

    reader.onload = function (event) {
        document.getElementById("jsonInput").value =
            event.target.result;
    };

    reader.readAsText(file);
});

// Predict Network Traffic
async function predictTraffic() {
    const input = document.getElementById("jsonInput");
    const errorMessage = document.getElementById("errorMessage");
    const predictBtn = document.getElementById("predictBtn");

    errorMessage.textContent = "";

    let trafficData;

    try {
        trafficData = JSON.parse(input.value);

        if (!trafficData || Array.isArray(trafficData) ||
            typeof trafficData !== "object") {
            throw new Error("Please enter a valid JSON object.");
        }

    } catch (error) {
        errorMessage.textContent = "Invalid JSON format: " + error.message;
        return;
    }

    predictBtn.disabled = true;
    predictBtn.textContent = "Analyzing...";

    try {
        const response = await fetch(`${API_URL}/predict`, {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify(trafficData)
        });

        const result = await response.json();

        if (!response.ok) {
            throw new Error(result.error || "Prediction failed");
        }

        displayResult(result);

    } catch (error) {
        errorMessage.textContent = error.message;

    } finally {
        predictBtn.disabled = false;
        predictBtn.textContent = "Analyze Network Traffic";
    }
}

// Display Prediction Result
function displayResult(result) {
    const prediction = document.getElementById("prediction");
    const probability = document.getElementById("probability");
    const probabilityBar = document.getElementById("probabilityBar");
    const resultCard = document.getElementById("resultCard");

    const isAttack = result.label === 1;
    const attackProbability = result.attack_probability * 100;

    prediction.textContent = isAttack
        ? "⚠ ATTACK DETECTED"
        : "✓ NORMAL TRAFFIC";

    prediction.style.color = isAttack ? "#ef4444" : "#22c55e";

    probability.textContent =
        `Attack Probability: ${attackProbability.toFixed(2)}%`;

    probabilityBar.style.width = `${attackProbability}%`;

    probabilityBar.style.background =
        isAttack ? "#ef4444" : "#22c55e";

    resultCard.style.borderColor =
        isAttack ? "#ef4444" : "#22c55e";

    updateStatistics(isAttack);
    updateHistory(result);
    updateChart();
}

// Update Dashboard Statistics
function updateStatistics(isAttack) {
    totalScans++;

    if (isAttack) {
        totalAttacks++;
    } else {
        normalTraffic++;
    }

    document.getElementById("totalScans").textContent = totalScans;
    document.getElementById("totalAttacks").textContent = totalAttacks;
    document.getElementById("normalTraffic").textContent = normalTraffic;

    const detectionRate = (totalAttacks / totalScans) * 100;

    document.getElementById("detectionRate").textContent =
        detectionRate.toFixed(2) + "%";
}

// Update Detection History
function updateHistory(result) {
    const historyBody = document.getElementById("historyBody");

    if (totalScans === 1) {
        historyBody.innerHTML = "";
    }

    const isAttack = result.label === 1;

    const row = document.createElement("tr");

    const values = [
        totalScans,
        result.prediction,
        (result.attack_probability * 100).toFixed(2) + "%",
        isAttack ? "Threat Detected" : "Safe"
    ];

    values.forEach((value, index) => {
        const cell = document.createElement("td");
        cell.textContent = value;

        if (index === 1 || index === 3) {
            cell.style.color = isAttack ? "#ef4444" : "#22c55e";
        }

        row.appendChild(cell);
    });

    historyBody.prepend(row);
}

// Update Analytics Chart
function updateChart() {
    trafficChart.data.datasets[0].data = [
        normalTraffic,
        totalAttacks
    ];

    trafficChart.update();
}
