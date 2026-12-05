"""Local prediction API with schema validation and lightweight monitoring."""

from __future__ import annotations

import csv
import html
import json
import math
import numbers
import os
import threading
import time
import traceback
import uuid
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
MODEL_PATH = ARTIFACTS / "tnr_chosen_model_v2.joblib"
MONITOR_PATH = ARTIFACTS / "monitoring_log.csv"
LOG_FIELDS = [
    "timestamp",
    "request_id",
    "model_version",
    "incident_probability",
    "prediction",
    "latency_ms",
    "dwell_time",
    "total_bookings",
    "location",
    "location_hour",
    "train_route_id",
]
LOG_LOCK = threading.Lock()
HOST = os.environ.get("HOST", "127.0.0.1")
PORT = int(os.environ.get("PORT", "8081"))

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model artifact not found at {MODEL_PATH}. Run main.ipynb first."
    )

bundle = joblib.load(MODEL_PATH)
model = bundle["pipeline"]
FEATURE_COLUMNS = list(bundle["feature_columns"])
EXPECTED_DTYPES = bundle["expected_dtypes"]
MONITOR_REFERENCE = bundle["training_reference_stats"]
MODEL_VERSION = bundle["model_version"]
THRESHOLD = float(bundle["decision_threshold"])


def _web_page():
    fields = []
    example = {}
    for name in FEATURE_COLUMNS:
        dtype = EXPECTED_DTYPES[name]
        escaped_name = html.escape(name, quote=True)
        label = html.escape(name.replace("_", " ").title())
        if dtype.startswith("int"):
            kind, input_type = "integer", "number"
            example[name] = 0
        elif dtype.startswith("float"):
            kind, input_type = "number", "number"
            example[name] = None if name == "dwell_time" else 0.0
        else:
            kind, input_type = "text", "text"
            example[name] = "Unknown"

        optional = name == "dwell_time"
        required = "" if optional else "required"
        step = 'step="1"' if kind == "integer" else 'step="any"'
        hint = "Optional; leave blank if unknown" if optional else ""
        fields.append(
            f'<label class="field" for="{escaped_name}">'
            f"<span>{label}</span>"
            f'<input id="{escaped_name}" name="{escaped_name}" '
            f'type="{input_type}" data-kind="{kind}" {step} {required} '
            f'placeholder="{hint}">'
            "</label>"
        )

    demo_json = json.dumps(example, ensure_ascii=True).replace("<", "\\u003c")
    field_markup = "\n".join(fields)
    safe_version = html.escape(MODEL_VERSION)
    page = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Train Incident Prediction | TNR</title>
  <style>
    :root { color-scheme: light; --ink:#14213d; --muted:#607086; --line:#dce4ec;
      --paper:#f3f6fa; --card:#fff; --blue:#1455a3; --teal:#087f8c; }
    * { box-sizing:border-box; }
    body { margin:0; background:var(--paper); color:var(--ink);
      font:16px/1.5 system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; }
    header { background:#102a43; color:#fff; padding:28px max(22px,calc((100vw - 1100px)/2)); }
    header p { margin:6px 0 0; color:#d5e4f2; }
    main { max-width:1100px; margin:28px auto; padding:0 20px 40px; }
    .card { background:var(--card); border:1px solid var(--line); border-radius:14px;
      padding:22px; margin-bottom:18px; box-shadow:0 5px 18px #102a4310; }
    h1 { margin:0; font-size:clamp(1.5rem,3vw,2.1rem); }
    h2 { margin:0 0 8px; font-size:1.2rem; }
    .meta,.hint { color:var(--muted); font-size:.92rem; }
    .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(230px,1fr)); gap:14px; }
    .field { display:grid; gap:5px; font-size:.9rem; font-weight:600; }
    input { width:100%; min-height:42px; border:1px solid #b9c7d5; border-radius:8px;
      padding:9px 11px; color:var(--ink); background:#fff; font:inherit; }
    input:focus,button:focus { outline:3px solid #85c9f2; outline-offset:2px; }
    .actions { display:flex; flex-wrap:wrap; gap:10px; margin-top:18px; }
    button { border:0; border-radius:8px; background:var(--blue); color:white;
      padding:10px 16px; font:inherit; font-weight:600; cursor:pointer; }
    button.secondary { background:#e5edf5; color:var(--ink); }
    button:disabled { opacity:.6; cursor:wait; }
    .result { display:none; border-left:5px solid var(--teal); }
    .result.show { display:block; }
    .prediction { font-size:1.45rem; font-weight:750; }
    .error { color:#a61b1b; white-space:pre-wrap; }
    .metrics { display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr)); gap:12px; }
    .metric { padding:12px; border-radius:9px; background:#f3f7fb; }
    .metric strong { display:block; font-size:1.12rem; }
    footer { color:var(--muted); font-size:.85rem; padding:4px 2px; }
    @media (max-width:600px) { main { margin-top:16px; padding:0 12px 28px; }
      .card { padding:16px; } }
  </style>
</head>
<body>
  <header>
    <h1>Train Incident Prediction</h1>
    <p>Local TNR coursework model · <span id="model-version">__MODEL_VERSION__</span></p>
  </header>
  <main>
    <section class="card">
      <h2>Enter one observation</h2>
      <p class="hint">Complete the required fields. Dwell time is optional.
        The synthetic example is only for checking the interface.</p>
      <form id="prediction-form">
        <div class="grid">__FIELDS__</div>
        <div class="actions">
          <button type="submit" id="predict-button">Predict incident</button>
          <button type="button" class="secondary" id="example-button">Fill demo values</button>
          <button type="reset" class="secondary">Clear</button>
        </div>
      </form>
      <p id="form-error" class="error" role="alert"></p>
    </section>

    <section id="result" class="card result" aria-live="polite">
      <h2>Prediction result</h2>
      <div id="prediction-label" class="prediction"></div>
      <p id="prediction-details" class="meta"></p>
    </section>

    <section class="card">
      <h2>Monitoring</h2>
      <p class="hint">Live summary from predictions made by this model version.</p>
      <div id="metrics" class="metrics"><div class="metric">Loading metrics…</div></div>
      <div class="actions">
        <button type="button" class="secondary" id="refresh-metrics">Refresh metrics</button>
      </div>
    </section>
    <footer>Decision support only. Validate inputs and review incidents using operational procedures.</footer>
  </main>
  <script>
    const demoRecord = __DEMO_RECORD__;
    const form = document.getElementById("prediction-form");
    const errorBox = document.getElementById("form-error");
    const predictButton = document.getElementById("predict-button");

    document.getElementById("example-button").addEventListener("click", () => {
      for (const input of form.querySelectorAll("[data-kind]")) {
        const value = demoRecord[input.name];
        input.value = value === null ? "" : String(value);
      }
      errorBox.textContent = "";
    });

    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      errorBox.textContent = "";
      const record = {};
      for (const input of form.querySelectorAll("[data-kind]")) {
        const raw = input.value.trim();
        if (input.name === "dwell_time" && raw === "") {
          record[input.name] = null;
        } else if (input.dataset.kind === "text") {
          record[input.name] = raw;
        } else {
          const value = Number(raw);
          if (!Number.isFinite(value) ||
              (input.dataset.kind === "integer" && !Number.isInteger(value))) {
            errorBox.textContent = `Enter a valid ${input.dataset.kind} for ${input.name}.`;
            input.focus();
            return;
          }
          record[input.name] = value;
        }
      }

      predictButton.disabled = true;
      predictButton.textContent = "Predicting…";
      try {
        const response = await fetch("/predict", {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify(record),
        });
        const result = await response.json();
        if (!response.ok) throw new Error(result.error || "Prediction failed.");
        document.getElementById("prediction-label").textContent =
          result.prediction === 1 ? "Incident predicted" : "No incident predicted";
        document.getElementById("prediction-details").textContent =
          `Probability: ${(result.incident_probability * 100).toFixed(1)}% · ` +
          `Threshold: ${(result.decision_threshold * 100).toFixed(1)}% · ` +
          `Model: ${result.model_version}`;
        document.getElementById("result").classList.add("show");
        await loadMetrics();
      } catch (error) {
        errorBox.textContent = error.message;
      } finally {
        predictButton.disabled = false;
        predictButton.textContent = "Predict incident";
      }
    });

    async function loadMetrics() {
      const container = document.getElementById("metrics");
      try {
        const response = await fetch("/metrics");
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || "Could not load metrics.");
        const drift = data.drift_score || {};
        const entries = [
          ["Requests", data.request_count],
          ["Records scored", data.record_count],
          ["Mean probability", data.mean_predicted_probability === null
            ? "—" : `${(data.mean_predicted_probability * 100).toFixed(1)}%`],
          ["Positive prediction rate", data.positive_rate === null
            ? "—" : `${(data.positive_rate * 100).toFixed(1)}%`],
          ["Probability PSI", drift.incident_probability ?? "—"],
          ["Dwell-time PSI", drift.dwell_time ?? "—"],
          ["Bookings PSI", drift.total_bookings ?? "—"],
        ];
        container.replaceChildren(...entries.map(([label, value]) => {
          const item = document.createElement("div");
          item.className = "metric";
          const title = document.createElement("span");
          title.textContent = label;
          const reading = document.createElement("strong");
          reading.textContent = typeof value === "number" ? value.toFixed(3) : value;
          item.append(title, reading);
          return item;
        }));
      } catch (error) {
        container.textContent = error.message;
      }
    }

    document.getElementById("refresh-metrics").addEventListener("click", loadMetrics);
    loadMetrics();
  </script>
</body>
</html>"""
    return (
        page.replace("__MODEL_VERSION__", safe_version)
        .replace("__FIELDS__", field_markup)
        .replace("__DEMO_RECORD__", demo_json)
    )


def _is_number(value):
    return isinstance(value, numbers.Real) and not isinstance(value, bool)


def validate_record(record, record_index=None):
    """Validate one record and report actionable client errors."""
    prefix = f"Record {record_index}: " if record_index is not None else ""
    if not isinstance(record, dict):
        raise ValueError(f"{prefix}each record must be a JSON object")

    fields = set(record)
    required = set(FEATURE_COLUMNS)
    missing = sorted(required - fields)
    extra = sorted(fields - required)
    if missing:
        raise ValueError(f"{prefix}missing required field(s): {', '.join(missing)}")
    if extra:
        raise ValueError(f"{prefix}unexpected field(s): {', '.join(extra)}")

    for name in FEATURE_COLUMNS:
        value = record[name]
        dtype = EXPECTED_DTYPES[name]
        if value is None:
            if name == "dwell_time":
                continue
            raise ValueError(f"{prefix}{name} cannot be null")
        if dtype.startswith("int"):
            if not isinstance(value, numbers.Integral) or isinstance(value, bool):
                raise ValueError(f"{prefix}{name} must be an integer")
        elif dtype.startswith("float"):
            if not _is_number(value) or not math.isfinite(float(value)):
                raise ValueError(f"{prefix}{name} must be a finite number")
        else:
            if not isinstance(value, str):
                raise ValueError(f"{prefix}{name} must be a string")
    return record


def _population_stability_index(values, reference):
    parsed = []
    for value in values:
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if np.isfinite(number):
            parsed.append(number)
    values = np.asarray(parsed, dtype=float)
    if values.size == 0:
        return None
    expected = np.asarray(reference["proportions"], dtype=float)
    observed = np.histogram(values, bins=np.asarray(reference["edges"], dtype=float))[0]
    observed = observed / observed.sum()
    epsilon = 1e-6
    expected = np.clip(expected, epsilon, None)
    observed = np.clip(observed, epsilon, None)
    expected /= expected.sum()
    observed /= observed.sum()
    return float(np.sum((observed - expected) * np.log(observed / expected)))


def _ensure_log_schema():
    if not MONITOR_PATH.exists() or MONITOR_PATH.stat().st_size == 0:
        return
    with MONITOR_PATH.open("r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames == LOG_FIELDS:
            return
        previous_rows = list(reader)
    migrated = []
    for row in previous_rows:
        migrated.append(
            {
                "timestamp": row.get("timestamp", ""),
                "request_id": row.get("request_id", f"legacy-{len(migrated)}"),
                "model_version": row.get("model_version", "legacy"),
                "incident_probability": row.get("incident_probability", ""),
                "prediction": row.get("prediction", ""),
                "latency_ms": row.get("latency_ms", ""),
                "dwell_time": row.get("dwell_time", ""),
                "total_bookings": row.get("total_bookings", ""),
                "location": row.get("location", ""),
                "location_hour": row.get("location_hour", ""),
                "train_route_id": row.get("train_route_id", ""),
            }
        )
    with MONITOR_PATH.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=LOG_FIELDS)
        writer.writeheader()
        writer.writerows(migrated)


_ensure_log_schema()


def _read_monitor_rows():
    if not MONITOR_PATH.exists():
        return []
    with MONITOR_PATH.open("r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def _metrics_payload():
    with LOG_LOCK:
        rows = [
            row
            for row in _read_monitor_rows()
            if row.get("model_version") == MODEL_VERSION
        ]
    if not rows:
        return {
            "request_count": 0,
            "record_count": 0,
            "mean_predicted_probability": None,
            "positive_rate": None,
            "drift_score": {
                "incident_probability": None,
                "dwell_time": None,
                "total_bookings": None,
            },
        }

    probabilities = [float(row["incident_probability"]) for row in rows]
    predictions = [int(row["prediction"]) for row in rows]
    drift = {
        "incident_probability": _population_stability_index(
            probabilities, MONITOR_REFERENCE["incident_probability"]
        ),
        "dwell_time": _population_stability_index(
            [row.get("dwell_time", "") for row in rows],
            MONITOR_REFERENCE["dwell_time"],
        ),
        "total_bookings": _population_stability_index(
            [row.get("total_bookings", "") for row in rows],
            MONITOR_REFERENCE["total_bookings"],
        ),
    }
    return {
        "request_count": len(
            {row.get("request_id") or f"record-{index}" for index, row in enumerate(rows)}
        ),
        "record_count": len(rows),
        "mean_predicted_probability": float(np.mean(probabilities)),
        "positive_rate": float(np.mean(predictions)),
        "drift_score": drift,
    }


class Handler(BaseHTTPRequestHandler):
    def _send_json(self, status, payload):
        body = json.dumps(payload, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, status, content):
        body = content.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in {"/", "/index.html"}:
            self._send_html(200, _web_page())
        elif self.path == "/health":
            self._send_json(
                200,
                {"status": "healthy", "model_version": MODEL_VERSION},
            )
        elif self.path == "/metrics":
            self._send_json(200, _metrics_payload())
        else:
            self._send_json(404, {"error": "Not found"})

    def do_POST(self):
        if self.path != "/predict":
            self._send_json(404, {"error": "Not found"})
            return

        started = time.perf_counter()
        try:
            content_length = int(self.headers.get("Content-Length", "0"))
            if content_length <= 0:
                raise ValueError("Request body must contain a JSON object or list")
            payload = json.loads(self.rfile.read(content_length))
            is_batch = isinstance(payload, list)
            records = payload if is_batch else [payload]
            if not records:
                raise ValueError("Request list must contain at least one record")
            records = [
                validate_record(record, index if is_batch else None)
                for index, record in enumerate(records)
            ]
            frame = pd.DataFrame(records, columns=FEATURE_COLUMNS)
            probabilities = model.predict_proba(frame)[:, 1]
            predictions = (probabilities >= THRESHOLD).astype(int)
            latency_ms = (time.perf_counter() - started) * 1000
            timestamp = datetime.now(timezone.utc).isoformat()
            request_id = uuid.uuid4().hex

            responses = []
            log_rows = []
            for record, probability, prediction in zip(
                records, probabilities, predictions
            ):
                total_bookings = float(record["on_train_bookings"]) + float(
                    record["off_train_bookings"]
                )
                response = {
                    "prediction": int(prediction),
                    "incident_probability": float(probability),
                    "decision_threshold": THRESHOLD,
                    "model_version": MODEL_VERSION,
                }
                responses.append(response)
                log_rows.append(
                    {
                        "timestamp": timestamp,
                        "request_id": request_id,
                        "model_version": MODEL_VERSION,
                        "incident_probability": float(probability),
                        "prediction": int(prediction),
                        "latency_ms": round(latency_ms, 3),
                        "dwell_time": record["dwell_time"],
                        "total_bookings": total_bookings,
                        "location": record["location"],
                        "location_hour": record["location_hour"],
                        "train_route_id": record["train_route_id"],
                    }
                )

            with LOG_LOCK:
                write_header = not MONITOR_PATH.exists() or MONITOR_PATH.stat().st_size == 0
                with MONITOR_PATH.open("a", newline="", encoding="utf-8") as file:
                    writer = csv.DictWriter(file, fieldnames=LOG_FIELDS)
                    if write_header:
                        writer.writeheader()
                    writer.writerows(log_rows)

            self._send_json(200, responses if is_batch else responses[0])
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_json(400, {"error": str(exc)})
        except Exception as exc:
            print(f"Prediction server error: {exc}")
            traceback.print_exc()
            self._send_json(500, {"error": "Prediction service failed"})

    def log_message(self, format, *args):
        print(f"{self.address_string()} - {format % args}")


if __name__ == "__main__":
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"TNR model web app listening on http://{HOST}:{PORT}")
    print(f"Model: {MODEL_VERSION}; threshold: {THRESHOLD:.4f}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Shutting down TNR model API")
    finally:
        server.server_close()
