
import os
import joblib
import numpy as np
import psycopg2
from flask import Flask, request, jsonify, render_template_string

app = Flask(__name__)

MODEL_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "models"
)

models = {
    15: joblib.load(os.path.join(MODEL_DIR, "ridge_3.joblib")),
    30: joblib.load(os.path.join(MODEL_DIR, "ridge_6.joblib")),
    60: joblib.load(os.path.join(MODEL_DIR, "ridge_12.joblib"))
}


def traffic_category(value):
    if value <= 109:
        return "Low"
    elif value <= 259:
        return "Medium"
    return "High"


HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">

<title>SmartFlow | Traffic Forecasting</title>

<script src="https://cdn.jsdelivr.net/npm/chart.js"></script>

<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Outfit:wght@400;500;600;700;800&display=swap" rel="stylesheet">

<style>
:root {
    --navy: #102b3f;
    --navy-dark: #0b2030;
    --teal: #13b8a6;
    --teal-dark: #0c9387;
    --blue: #2479db;
    --bg: #f3f7f9;
    --text: #173247;
    --muted: #718493;
    --border: #e5edf1;
    --white: #ffffff;
}

* {
    box-sizing: border-box;
    margin: 0;
    padding: 0;
}

body {
    font-family: 'DM Sans', sans-serif;
    background: var(--bg);
    color: var(--text);
}

html {
    scroll-behavior: smooth;
}

nav {
    background: var(--navy-dark);
    color: white;
    padding: 17px 6%;
    display: flex;
    justify-content: space-between;
    align-items: center;
    position: sticky;
    top: 0;
    z-index: 10;
    box-shadow: 0 3px 15px #06172535;
}

.brand {
    display: flex;
    align-items: center;
    gap: 12px;
}

.brand-icon {
    width: 43px;
    height: 43px;
    background: linear-gradient(135deg, #13b8a6, #2479db);
    border-radius: 13px;
    display: grid;
    place-items: center;
    font-size: 23px;
}

.brand h2 {
    font-family: 'Outfit', sans-serif;
    font-size: 22px;
    letter-spacing: .3px;
}

.brand span {
    color: #48d7c3;
}

.nav-links {
    display: flex;
    gap: 28px;
}

.nav-links a {
    text-decoration: none;
    color: #c3d4df;
    font-size: 13px;
    font-weight: 600;
    transition: .2s;
}

.nav-links a:hover {
    color: #49dbc8;
}

.hero {
    background:
        radial-gradient(circle at 85% 20%, #1a6570 0%, transparent 30%),
        linear-gradient(120deg, #102b3f, #12465a 65%, #126b6a);
    color: white;
    padding: 65px 7% 75px;
    position: relative;
    overflow: hidden;
}

.hero::after {
    content: "";
    position: absolute;
    width: 330px;
    height: 330px;
    border: 1px solid #ffffff15;
    border-radius: 50%;
    right: 5%;
    top: -130px;
    box-shadow: 0 0 0 35px #ffffff08,
                0 0 0 75px #ffffff05;
}

.hero-content {
    position: relative;
    z-index: 1;
    max-width: 850px;
}

.eyebrow {
    color: #65e1ce;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 2px;
    margin-bottom: 17px;
}

.hero h1 {
    font-family: 'Outfit', sans-serif;
    font-size: clamp(34px, 5vw, 51px);
    line-height: 1.15;
    max-width: 700px;
    margin-bottom: 17px;
}

.hero h1 span {
    color: #48d7c3;
}

.hero p {
    color: #c5d9e1;
    max-width: 590px;
    font-size: 15px;
    line-height: 1.8;
}

.hero-tag {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: #ffffff15;
    border: 1px solid #ffffff25;
    padding: 9px 14px;
    border-radius: 30px;
    margin-top: 25px;
    font-size: 12px;
    color: #d7f8f3;
}

.dot {
    width: 8px;
    height: 8px;
    background: #4ce0b7;
    border-radius: 50%;
}

.container {
    max-width: 1180px;
    padding: 0 22px;
    margin: -27px auto 60px;
    position: relative;
    z-index: 2;
}

.section-heading {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin: 37px 0 18px;
    gap: 12px;
}

.section-heading h2 {
    font-family: 'Outfit', sans-serif;
    font-size: 22px;
}

.section-heading p {
    color: var(--muted);
    font-size: 12px;
    margin-top: 5px;
}

.overview {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 17px;
}

.stat-card {
    background: white;
    border: 1px solid var(--border);
    border-radius: 15px;
    padding: 21px;
    display: flex;
    align-items: center;
    gap: 15px;
    box-shadow: 0 5px 20px #193a5010;
}

.stat-icon {
    width: 49px;
    height: 49px;
    border-radius: 13px;
    display: grid;
    place-items: center;
    font-size: 23px;
    flex-shrink: 0;
}

.stat-icon.teal { background: #e1f8f4; }
.stat-icon.blue { background: #e8f1ff; }
.stat-icon.orange { background: #fff1df; }

.stat-card h3 {
    font-size: 23px;
    font-family: 'Outfit', sans-serif;
}

.stat-card p {
    font-size: 12px;
    color: var(--muted);
    margin-top: 3px;
}

.panel {
    background: white;
    border: 1px solid var(--border);
    border-radius: 17px;
    padding: 27px;
    margin-top: 23px;
    box-shadow: 0 5px 22px #193a5009;
}

.panel-title {
    display: flex;
    align-items: center;
    gap: 12px;
    margin-bottom: 8px;
}

.panel-title .symbol {
    width: 40px;
    height: 40px;
    border-radius: 11px;
    background: #e3f7f4;
    display: grid;
    place-items: center;
    font-size: 20px;
}

.panel h2 {
    font-family: 'Outfit', sans-serif;
    font-size: 20px;
}

.note {
    font-size: 13px;
    color: var(--muted);
    line-height: 1.7;
}

.input-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
    margin: 18px 0 17px;
}

.input-top span {
    font-size: 12px;
    color: var(--muted);
}

.demo-btn {
    border: 1px solid #b8e9e2;
    background: #effbf9;
    color: #078b7d;
    padding: 9px 13px;
    border-radius: 8px;
    font-size: 12px;
    font-weight: 700;
    cursor: pointer;
}

.readings {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 15px;
}

.field label {
    display: block;
    font-size: 12px;
    font-weight: 600;
    color: #526b7a;
    margin-bottom: 7px;
}

.field input {
    width: 100%;
    padding: 13px;
    background: #f8fbfc;
    border: 1px solid #dce7ed;
    border-radius: 9px;
    font-family: inherit;
    font-size: 14px;
    color: var(--text);
    transition: .2s;
}

.field input:focus {
    outline: none;
    border-color: var(--teal);
    background: white;
    box-shadow: 0 0 0 3px #13b8a618;
}

.buttons {
    display: flex;
    gap: 12px;
    margin-top: 24px;
}

button {
    font-family: inherit;
}

.predict-btn {
    flex: 1;
    background: linear-gradient(110deg, #0c9f91, #167fc1);
    color: white;
    border: none;
    padding: 14px 20px;
    border-radius: 9px;
    font-size: 14px;
    font-weight: 700;
    cursor: pointer;
    box-shadow: 0 5px 13px #0b9c8d35;
    transition: .2s;
}

.predict-btn:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 17px #0b9c8d45;
}

.reset-btn {
    background: #edf2f5;
    color: #425b6b;
    border: none;
    padding: 14px 24px;
    border-radius: 9px;
    font-weight: 700;
    cursor: pointer;
}

button:disabled {
    opacity: .6;
    cursor: wait;
    transform: none;
}

.error {
    color: #c0392b;
    font-size: 13px;
    margin-top: 14px;
}

.results {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 17px;
    margin-top: 20px;
}

.result-card {
    padding: 24px 20px;
    border: 1px solid var(--border);
    border-radius: 14px;
    background: #fbfdfe;
    position: relative;
    overflow: hidden;
}

.result-card::before {
    content: "";
    position: absolute;
    left: 0;
    top: 0;
    height: 4px;
    width: 100%;
    background: linear-gradient(90deg, #12b7a5, #368ce1);
}

.result-card h3 {
    color: #607889;
    font-size: 13px;
    font-weight: 600;
}

.result-card .value {
    font-family: 'Outfit', sans-serif;
    font-size: 36px;
    font-weight: 800;
    color: #153f58;
    margin: 13px 0 14px;
}

.category {
    display: inline-block;
    padding: 7px 13px;
    border-radius: 30px;
    font-size: 11px;
    font-weight: 800;
}

.low {
    color: #13834d;
    background: #dff7e9;
}

.medium {
    color: #a36b0a;
    background: #fff1cc;
}

.high {
    color: #c33e46;
    background: #ffe5e5;
}

.chart-container {
    height: 330px;
    margin-top: 25px;
    position: relative;
}

.hidden {
    display: none;
}

.info-grid {
    display: grid;
    grid-template-columns: repeat(2, 1fr);
    gap: 13px;
    margin-top: 19px;
}

.info-item {
    padding: 15px;
    border-radius: 10px;
    background: #f6f9fa;
    border: 1px solid #edf2f4;
}

.info-item span {
    color: var(--muted);
    display: block;
    font-size: 11px;
    margin-bottom: 6px;
}

.info-item strong {
    font-size: 14px;
    color: #25475c;
}

footer {
    text-align: center;
    padding: 26px 15px;
    background: var(--navy-dark);
    color: #b7cbd5;
    font-size: 12px;
    line-height: 1.8;
}

footer strong {
    color: #51d8c4;
}

@media(max-width: 750px) {
    .nav-links { gap: 13px; }
    .nav-links a { font-size: 11px; }
    .overview { grid-template-columns: 1fr; }
    .readings { grid-template-columns: repeat(2, 1fr); }
    .results { grid-template-columns: 1fr; }
    .hero { padding: 48px 6% 65px; }
}

@media(max-width: 480px) {
    nav { padding: 13px 16px; }
    .brand h2 { font-size: 18px; }
    .nav-links { gap: 10px; }
    .nav-links a { font-size: 10px; }
    .container { padding: 0 13px; }
    .panel { padding: 19px; }
    .input-top { align-items: flex-start; flex-direction: column; }
    .buttons { flex-direction: column; }
    .info-grid { grid-template-columns: 1fr; }
    .chart-container { height: 270px; }
}
</style>
<script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
</head>

<body>

<nav>
    <div class="brand">
        <div class="brand-icon">🚦</div>
        <h2>Smart<span>Flow</span></h2>
    </div>

    <div class="nav-links">
        <a href="#home">Home</a>
        <a href="#forecast">Forecast</a>
        <a href="#about">About</a>
    </div>
</nav>

<section class="hero" id="home">
    <div class="hero-content">
        <div class="eyebrow">SMART CITY INTELLIGENCE</div>
        <h1>Smarter Roads.<br><span>Better Traffic Decisions.</span></h1>
        <p>
            An intelligent traffic volume forecasting system
            that uses machine learning to predict future traffic
            conditions at multiple time horizons.
        </p>
        <div class="hero-tag">
            <span class="dot"></span>
            Machine Learning Powered Forecasting
        </div>
    </div>
</section>

<main class="container">

    <div class="overview">
        <div class="stat-card">
            <div class="stat-icon teal">📡</div>
            <div>
                <h3>307</h3>
                <p>Traffic Sensors in Dataset</p>
            </div>
        </div>

        <div class="stat-card">
            <div class="stat-icon blue">⏱️</div>
            <div>
                <h3>60 Min</h3>
                <p>Historical Input Window</p>
            </div>
        </div>

        <div class="stat-card">
            <div class="stat-icon orange">📈</div>
            <div>
                <h3>3 Horizons</h3>
                <p>Future Forecast Intervals</p>
            </div>
        </div>
    </div>
    <section class="panel" id="liveTraffic">

    <div class="panel-title">
        <div class="symbol">🚦</div>
        <div>
            <h2>Live Traffic Monitoring</h2>
            <p class="note">
                Real-time traffic information collected using Google Maps.
            </p>
        </div>
    </div>

    <div class="info-grid">

        <div class="info-item">
            <span>Route</span>
            <strong>KC Circle → Unkal Lake</strong>
        </div>

        <div class="info-item">
            <span>Current Travel Time</span>
            <strong id="liveTravelTime">Loading...</strong>
        </div>

        <div class="info-item">
            <span>Normal Travel Time</span>
            <strong id="normalTravelTime">Loading...</strong>
        </div>

        <div class="info-item">
            <span>Traffic Delay</span>
            <strong id="trafficDelay">Loading...</strong>
        </div>

        <div class="info-item">
            <span>Distance</span>
            <strong id="liveDistance">Loading...</strong>
        </div>

        <div class="info-item">
            <span>Last Updated</span>
            <strong id="liveUpdated">Loading...</strong>
        </div>
        <div class="info-item">
    <span>Route Status</span>
    <strong id="routeStatus">Loading...</strong>
</div>
   <p class="note" id="liveStatus" style="margin-top:18px;">
    Connecting to live traffic server...
</p>

<div style="margin-top:30px;">
    <h3>Historical Traffic Trends</h3>
    <p class="note">
        Travel time changes based on collected traffic readings.
    </p>
    <p id="totalReadings" style="font-weight:bold; margin-top:10px;">
    Total Readings: Loading...
</p>
<div id="trafficSummary" style="margin-top:10px; font-weight:bold;">
    Faster: 0 | Slower: 0 | Normal: 0
</div>

    <div style="width:100%; height:350px; margin-top:15px;">
        <canvas id="trafficHistoryChart" style="width:100%; height:100%;"></canvas>
    </div>
</div>

</section>

    <section class="panel" id="forecast">
        <div class="panel-title">
            <div class="symbol">🛣️</div>
            <div>
                <h2>Traffic Data Input</h2>
                <p class="note">Enter the latest 12 traffic readings.</p>
            </div>
        </div>

        <div class="input-top">
            <span>Each reading represents a 5-minute interval.
            Enter values from oldest to newest.</span>
            <button class="demo-btn" onclick="loadDemo()">
                ✨ Load Sample Data
            </button>
        </div>

        <div class="readings" id="inputs"></div>

        <div class="buttons">
            <button class="predict-btn" id="predictButton"
                onclick="predictTraffic()">
                Generate Traffic Forecast →
            </button>
            <button class="reset-btn" onclick="resetPage()">
                Reset
            </button>
        </div>

        <p id="error" class="error"></p>
    </section>

    <section class="panel hidden" id="resultPanel">
        <div class="panel-title">
            <div class="symbol">📊</div>
            <div>
                <h2>Forecast Results</h2>
                <p class="note">Predicted traffic volume for future intervals.</p>
            </div>
        </div>

        <div class="results" id="results"></div>
    </section>

    <section class="panel hidden" id="chartPanel">
        <div class="panel-title">
            <div class="symbol">📉</div>
            <div>
                <h2>Traffic Forecast Analysis</h2>
                <p class="note">
                    Comparison of predictions across the three forecast horizons.
                </p>
            </div>
        </div>

        <div class="chart-container">
            <canvas id="trafficChart"></canvas>
        </div>
    </section>

    <section class="panel" id="about">
        <div class="panel-title">
            <div class="symbol">🏙️</div>
            <div>
                <h2>About SmartFlow</h2>
                <p class="note">Understanding the forecasting system.</p>
            </div>
        </div>

        <p class="note" style="margin-top:15px;">
            SmartFlow is a machine learning based traffic volume
            forecasting system. It uses historical traffic readings
            to estimate future traffic volume and classify traffic
            conditions into Low, Medium and High categories.
        </p>

        <div class="info-grid">
            <div class="info-item">
                <span>Dataset</span>
                <strong>PEMS04</strong>
            </div>
            <div class="info-item">
                <span>Machine Learning Algorithm</span>
                <strong>Ridge Regression</strong>
            </div>
            <div class="info-item">
                <span>Historical Input</span>
                <strong>60 Minutes / 12 Readings</strong>
            </div>
            <div class="info-item">
                <span>Forecasting Horizons</span>
                <strong>15, 30 and 60 Minutes</strong>
            </div>
            <div class="info-item">
                <span>Traffic Categories</span>
                <strong>Low, Medium and High</strong>
            </div>
            <div class="info-item">
                <span>Sampling Interval</span>
                <strong>5 Minutes</strong>
            </div>
        </div>
    </section>

</main>

<footer>
    <strong>SmartFlow – Traffic Volume Forecasting System</strong><br>
    Machine Learning Based Smart City Traffic Analysis
</footer>


<script>
const inputArea = document.getElementById("inputs");

for (let i = 1; i <= 12; i++) {
    const div = document.createElement("div");
    div.className = "field";

    div.innerHTML = `
        <label for="reading${i}">Reading ${i}</label>
        <input type="number" id="reading${i}"
        min="0" step="any" placeholder="Enter value">
    `;

    inputArea.appendChild(div);
}

let trafficChart = null;


function loadDemo() {
    const demoReadings = [
        310, 312, 315, 313, 316, 318,
        317, 319, 320, 318, 321, 322
    ];

    for (let i = 1; i <= 12; i++) {
        document.getElementById("reading" + i).value =
            demoReadings[i - 1];
    }

    document.getElementById("error").textContent = "";
}


async function predictTraffic() {
    const error = document.getElementById("error");
    const button = document.getElementById("predictButton");

    error.textContent = "";

    const readings = [];

    for (let i = 1; i <= 12; i++) {
        const field = document.getElementById("reading" + i);
        const value = field.value.trim();

        if (
            value === "" ||
            !Number.isFinite(Number(value)) ||
            Number(value) < 0
        ) {
            error.textContent =
                "Please enter all 12 valid, non-negative readings.";
            field.focus();
            return;
        }

        readings.push(Number(value));
    }

    button.disabled = true;
    button.textContent = "Generating Forecast...";

    try {
        const response = await fetch("/predict", {
            method: "POST",
            headers: {"Content-Type": "application/json"},
            body: JSON.stringify({readings: readings})
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || "Prediction failed.");
        }

        const results = document.getElementById("results");
        results.innerHTML = "";

        const values = [];

        for (const horizon of [15, 30, 60]) {
            const item = data.predictions[horizon];

            values.push(item.value);

            const card = document.createElement("div");
            card.className = "result-card";

            const heading = document.createElement("h3");
            heading.textContent = horizon + " Minute Forecast";

            const value = document.createElement("div");
            value.className = "value";
            value.textContent = item.value.toFixed(2);

            const category = document.createElement("span");
            category.className =
                "category " + item.category.toLowerCase();

            category.textContent = item.category + " Traffic";

            card.append(heading, value, category);
            results.appendChild(card);
        }

        document.getElementById("resultPanel")
            .classList.remove("hidden");

        document.getElementById("chartPanel")
            .classList.remove("hidden");

        drawChart(values);

        document.getElementById("resultPanel")
            .scrollIntoView({behavior: "smooth"});

    } catch (err) {
        error.textContent = err.message;
    } finally {
        button.disabled = false;
        button.textContent = "Generate Traffic Forecast →";
    }
}


function drawChart(values) {
    const ctx = document.getElementById("trafficChart");

    if (trafficChart) {
        trafficChart.destroy();
    }

    trafficChart = new Chart(ctx, {
        type: "line",

        data: {
            labels: ["15 Minutes", "30 Minutes", "60 Minutes"],

            datasets: [{
                label: "Predicted Traffic Volume",
                data: values,
                borderColor: "#10a99a",
                backgroundColor: "rgba(16,169,154,0.12)",
                pointBackgroundColor: "#167fc1",
                pointBorderColor: "#ffffff",
                pointBorderWidth: 3,
                pointRadius: 6,
                pointHoverRadius: 9,
                borderWidth: 3,
                tension: 0.35,
                fill: true
            }]
        },

        options: {
            responsive: true,
            maintainAspectRatio: false,

            plugins: {
                legend: {
                    display: true,
                    labels: {
                        usePointStyle: true,
                        padding: 20
                    }
                }
            },

            scales: {
                y: {
                    beginAtZero: true,
                    grid: {
                        color: "#edf2f5"
                    },
                    title: {
                        display: true,
                        text: "Traffic Volume"
                    }
                },

                x: {
                    grid: {
                        display: false
                    }
                }
            }
        }
    });
}


function resetPage() {
    for (let i = 1; i <= 12; i++) {
        document.getElementById("reading" + i).value = "";
    }

    document.getElementById("results").innerHTML = "";

    document.getElementById("resultPanel")
        .classList.add("hidden");

    document.getElementById("chartPanel")
        .classList.add("hidden");

    document.getElementById("error").textContent = "";

    if (trafficChart) {
        trafficChart.destroy();
        trafficChart = null;
    }
}
function formatLiveDuration(value) {
    const seconds = parseInt(String(value).replace("s", ""), 10);

    if (!Number.isFinite(seconds)) return "Unavailable";

    const minutes = Math.floor(seconds / 60);
    const remaining = seconds % 60;

    return `${minutes} min ${remaining} sec`;
}

async function loadLiveTraffic() {
    const status = document.getElementById("liveStatus");

    try {
        const response = await fetch("/api/live-traffic");
        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || "Unable to load data");
        }

        if (!data.readings || data.readings.length === 0) {
            status.textContent = "No live traffic readings available yet.";
            return;
        }

        const latest = data.readings[data.readings.length - 1];

        const travel = parseInt(String(latest.travel_duration).replace("s", ""), 10);
        const normal = parseInt(String(latest.normal_duration).replace("s", ""), 10);

        const delay = travel - normal;
        const routeStatus = document.getElementById("routeStatus");

if (delay > 0) {
    routeStatus.textContent = "Slower than normal";
    routeStatus.style.color = "#e74c3c";
} else if (delay < 0) {
    routeStatus.textContent = "Faster than normal";
    routeStatus.style.color = "#27ae60";
} else {
    routeStatus.textContent = "Normal traffic";
    routeStatus.style.color = "#3498db";
}

        document.getElementById("liveTravelTime").textContent =
            formatLiveDuration(latest.travel_duration);

        document.getElementById("normalTravelTime").textContent =
            formatLiveDuration(latest.normal_duration);

        document.getElementById("trafficDelay").textContent =
            delay > 0
                ? formatLiveDuration(`${delay}s`) + " extra"
                : formatLiveDuration(`${Math.abs(delay)}s`) + " faster than normal";

        document.getElementById("liveDistance").textContent =
            (Number(latest.distance_metres) / 1000).toFixed(2) + " km";

        document.getElementById("liveUpdated").textContent =
            new Date(latest.timestamp).toLocaleString();

        status.textContent =
            "Live traffic data loaded successfully. Refreshes every 60 seconds.";

    } catch (error) {
        status.textContent = "Could not load live traffic: " + error.message;

    }
    }

// Historical Traffic Graph
let trafficHistoryChart = null;

async function loadTrafficHistory() {
    try {
        const response = await fetch("/api/live-traffic/history");
        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || "Unable to load history");
        }

        const history = data.history || [];
     document.getElementById("totalReadings").textContent =
    "Total Readings: " + history.length;

        const labels = history.map(item =>
            new Date(item.timestamp).toLocaleTimeString()
        );

        const travelTimes = history.map(item =>
            parseInt(String(item.travel_duration).replace("s", ""), 10) / 60
        );

        const normalTimes = history.map(item =>
            parseInt(String(item.normal_duration).replace("s", ""), 10) / 60
        );
        const fasterCount = history.filter(item =>
    parseInt(item.travel_duration) < parseInt(item.normal_duration)
).length;

const slowerCount = history.filter(item =>
    parseInt(item.travel_duration) > parseInt(item.normal_duration)
).length;

const normalCount = history.length - fasterCount - slowerCount;
document.getElementById("trafficSummary").textContent =
    "Faster: " + fasterCount +
    " | Slower: " + slowerCount +
    " | Normal: " + normalCount;
        const ctx = document.getElementById("trafficHistoryChart");

        if (trafficHistoryChart) {
            trafficHistoryChart.destroy();
        }

        trafficHistoryChart = new Chart(ctx, {
            type: "line",
            data: {
                labels: labels,
                datasets: [
                    {
                        label: "Actual Travel Time (minutes)",
                        data: travelTimes,
                        borderColor: "#3498db",
                        backgroundColor: "rgba(52, 152, 219, 0.15)",
                        tension: 0.3
                    },
                    {
                        label: "Normal Travel Time (minutes)",
                        data: normalTimes,
                        borderColor: "#e67e22",
                        backgroundColor: "rgba(230, 126, 34, 0.15)",
                        tension: 0.3
                    }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                scales: {
                    x: {
                        title: {
                            display: true,
                            text: "Collection Time"
                        }
                    },
                    y: {
                        beginAtZero: true,
                        title: {
                            display: true,
                            text: "Travel Time (minutes)"
                        }
                    }
                }
            }
        });

    } catch (error) {
        console.error("Historical graph error:", error);
    }
}

loadLiveTraffic();
loadTrafficHistory();

setInterval(loadTrafficHistory, 60000);
setInterval(loadLiveTraffic, 60000);
</script>

</body>
</html>
"""


@app.route("/")
def home():
    return render_template_string(HTML)


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(silent=True) or {}

        readings = np.asarray(
            data.get("readings", []),
            dtype=float
        )

        if readings.shape != (12,):
            return jsonify({
                "error": "Exactly 12 readings are required."
            }), 400

        if not np.all(np.isfinite(readings)) or np.any(readings < 0):
            return jsonify({"error": "Invalid readings."}), 400

        X = readings.reshape(1, 12)
        predictions = {}

        for horizon, model in models.items():
            value = float(model.predict(X)[0])

            predictions[horizon] = {
                "value": value,
                "category": traffic_category(value)
            }

        return jsonify({"predictions": predictions})

    except Exception as e:
        return jsonify({"error": str(e)}), 500
        # ==========================================
# LIVE TRAFFIC DATA RECEIVING API
# ==========================================

import csv

LIVE_TRAFFIC_FILE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "live_traffic.csv"
)

SMARTFLOW_API_TOKEN = os.getenv("SMARTFLOW_API_TOKEN")
def get_db_connection():
    return psycopg2.connect(os.getenv("DATABASE_URL"))


def init_database():
    connection = get_db_connection()
    cursor = connection.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS live_traffic (
            id SERIAL PRIMARY KEY,
            timestamp TEXT,
            origin TEXT,
            destination TEXT,
            travel_duration TEXT,
            normal_duration TEXT,
            distance_metres TEXT
        )
    """)

    connection.commit()
    cursor.close()
    connection.close()


@app.route("/api/live-traffic", methods=["POST"])
def receive_live_traffic():

    auth_header = request.headers.get("Authorization", "")

    if not SMARTFLOW_API_TOKEN:
        return jsonify({
            "error": "Server API token is not configured."
        }), 500

    if auth_header != f"Bearer {SMARTFLOW_API_TOKEN}":
        return jsonify({
            "error": "Unauthorized access."
        }), 401

    try:
        data = request.get_json(silent=True) or {}

        required_fields = [
            "timestamp",
            "origin",
            "destination",
            "travel_duration",
            "normal_duration",
            "distance_metres"
        ]

        for field in required_fields:
            if field not in data:
                return jsonify({
                    "error": f"Missing field: {field}"
                }), 400

        connection = get_db_connection()
        cursor = connection.cursor()

        cursor.execute("""
            INSERT INTO live_traffic (
                timestamp,
                origin,
                destination,
                travel_duration,
                normal_duration,
                distance_metres
            )
            VALUES (%s, %s, %s, %s, %s, %s)
        """, tuple(str(data[field]) for field in required_fields))

        connection.commit()
        cursor.close()
        connection.close()

        return jsonify({
            "message": "Live traffic reading saved to PostgreSQL successfully."
        }), 201

    except Exception as error:
        return jsonify({"error": str(error)}), 500


@app.route("/api/live-traffic", methods=["GET"])
def get_live_traffic():

    try:
        connection = get_db_connection()
        cursor = connection.cursor()

        cursor.execute("""
            SELECT
                timestamp,
                origin,
                destination,
                travel_duration,
                normal_duration,
                distance_metres
            FROM live_traffic
            ORDER BY id DESC
            LIMIT 20
        """)

        rows = cursor.fetchall()

        cursor.close()
        connection.close()

        readings = [
            dict(zip([
                "timestamp",
                "origin",
                "destination",
                "travel_duration",
                "normal_duration",
                "distance_metres"
            ], row))
            for row in reversed(rows)
        ]

        return jsonify({
            "total_readings": len(readings),
            "readings": readings
        }), 200

    except Exception as error:
        return jsonify({"error": str(error)}), 500
@app.route("/api/live-traffic/history", methods=["GET"])
def get_live_traffic_history():

    try:
        connection = get_db_connection()
        cursor = connection.cursor()

        cursor.execute("""
            SELECT
                timestamp,
                travel_duration,
                normal_duration
            FROM live_traffic
            ORDER BY id ASC
        """)

        rows = cursor.fetchall()

        cursor.close()
        connection.close()

        history = [
            {
                "timestamp": row[0],
                "travel_duration": row[1],
                "normal_duration": row[2]
            }
            for row in rows
        ]

        return jsonify({
            "total_readings": len(history),
            "history": history
        }), 200

    except Exception as error:
        return jsonify({"error": str(error)}), 500

init_database()
if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False
    )
