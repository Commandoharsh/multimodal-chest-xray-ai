import { useState } from "react";
import "./App.css";
import {
  predictChestXray,
  type PredictionResponse,
} from "./services/api";

const diseases = [
  {
    key: "atelectasis",
    name: "Atelectasis",
  },
  {
    key: "cardiomegaly",
    name: "Cardiomegaly",
  },
  {
    key: "consolidation",
    name: "Consolidation",
  },
  {
    key: "edema",
    name: "Edema",
  },
  {
    key: "pleural_effusion",
    name: "Pleural Effusion",
  },
  {
    key: "pneumonia",
    name: "Pneumonia",
  },
  {
    key: "pneumothorax",
    name: "Pneumothorax",
  },
] as const;

function App() {
  const [image, setImage] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);

  const [report, setReport] = useState("");

  const [result, setResult] =
    useState<PredictionResponse | null>(null);

  const [loading, setLoading] = useState(false);

  const [error, setError] = useState<string | null>(null);

  const handleImageChange = (
    event: React.ChangeEvent<HTMLInputElement>
  ) => {
    const file = event.target.files?.[0];

    if (!file) {
      return;
    }

    setImage(file);
    setPreview(URL.createObjectURL(file));

    // Clear previous results
    setResult(null);
    setError(null);
  };

  const handleAnalyze = async () => {
    if (!image) {
      setError("Please upload a chest X-ray.");
      return;
    }

    if (!report.trim()) {
      setError("Please enter a radiology report.");
      return;
    }

    try {
      setLoading(true);
      setError(null);
      setResult(null);

      const response = await predictChestXray(
        image,
        report
      );

      setResult(response);
    } catch (err) {
      console.error(err);

      setError(
        "Unable to connect to the AI backend. Please make sure FastAPI is running."
      );
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="app">

      {/* HEADER */}

      <header className="header">
        <div>
          <h1>Multimodal Chest X-ray AI</h1>

          <p>
            Chest X-ray and radiology report analysis
          </p>
        </div>

        <div className="status">
          <span className="status-dot" />

          System Ready
        </div>
      </header>


      {/* MAIN DASHBOARD */}

      <main className="dashboard">

        {/* LEFT COLUMN */}

        <section className="input-section">

          {/* X-RAY */}

          <div className="card">

            <div className="card-header">

              <h2>Chest X-ray</h2>

              <span>
                Image Input
              </span>

            </div>


            <label className="upload-area">

              {preview ? (
                <img
                  src={preview}
                  alt="Chest X-ray preview"
                  className="xray-preview"
                />
              ) : (
                <div className="upload-placeholder">

                  <div className="upload-icon">
                    +
                  </div>

                  <h3>
                    Upload Chest X-ray
                  </h3>

                  <p>
                    PNG, JPG or JPEG
                  </p>

                </div>
              )}

              <input
                type="file"
                accept="image/png,image/jpeg,image/jpg"
                onChange={handleImageChange}
                hidden
              />

            </label>


            {image && (
              <div className="file-info">

                <strong>
                  {image.name}
                </strong>

                <span>
                  {(image.size / 1024).toFixed(1)} KB
                </span>

              </div>
            )}

          </div>


          {/* RADIOLOGY REPORT */}

          <div className="card">

            <div className="card-header">

              <h2>
                Radiology Report
              </h2>

              <span>
                Text Input
              </span>

            </div>


            <textarea
              value={report}
              onChange={(event) =>
                setReport(event.target.value)
              }
              placeholder="Enter or paste the radiology report here..."
              className="report-input"
            />


            <div className="character-count">
              {report.length} characters
            </div>

          </div>


          {/* ERROR */}

          {error && (
            <div className="error-message">
              {error}
            </div>
          )}


          {/* ANALYZE */}

          <button
            className="analyze-button"
            onClick={handleAnalyze}
            disabled={
              !image ||
              !report.trim() ||
              loading
            }
          >

            {loading
              ? "Analyzing..."
              : "Analyze X-ray"}

          </button>

        </section>


        {/* RIGHT COLUMN */}

        <section className="results-section">

          <div className="card results-card">

            <div className="card-header">

              <div>

                <h2>
                  Analysis Results
                </h2>

                <p className="subtitle">
                  AI prediction probabilities
                </p>

              </div>


              <span className="model-badge">
                Multimodal AI
              </span>

            </div>


            {!result && !loading && (
              <div className="results-empty">

                <div className="empty-icon">
                  ✦
                </div>

                <h3>
                  No analysis yet
                </h3>

                <p>
                  Upload a chest X-ray and enter a
                  radiology report to begin analysis.
                </p>

              </div>
            )}


            {loading && (
              <div className="results-empty">

                <div className="empty-icon">
                  ...
                </div>

                <h3>
                  Analyzing...
                </h3>

                <p>
                  The AI model is processing the
                  chest X-ray and report.
                </p>

              </div>
            )}


            {result && (
              <div className="prediction-list">

                {diseases.map((disease) => {

                  const probability =
                    result.predictions[
                      disease.key
                    ];

                  const percentage =
                    probability * 100;

                  return (
                    <div
                      className="prediction-item"
                      key={disease.key}
                    >

                      <div className="prediction-header">

                        <span>
                          {disease.name}
                        </span>

                        <strong>
                          {percentage.toFixed(1)}%
                        </strong>

                      </div>


                      <div className="prediction-track">

                        <div
                          className="prediction-fill"
                          style={{
                            width: `${percentage}%`,
                          }}
                        />

                      </div>

                    </div>
                  );
                })}

              </div>
            )}

          </div>


          {/* CONDITIONS */}

          <div className="card">

            <div className="card-header">

              <h2>
                Conditions Analyzed
              </h2>

              <span>
                7 classes
              </span>

            </div>


            <div className="disease-list">

              {diseases.map((disease) => {

                let value = null;

                if (result) {
                  value =
                    result.predictions[
                      disease.key
                    ];
                }

                return (
                  <div
                    className="disease-row"
                    key={disease.key}
                  >

                    <span>
                      {disease.name}
                    </span>

                    <span className="not-analyzed">

                      {value === null
                        ? "—"
                        : `${(
                            value * 100
                          ).toFixed(1)}%`}

                    </span>

                  </div>
                );
              })}

            </div>

          </div>

        </section>

      </main>


      {/* FOOTER */}

      <footer>

        <p>
          Research prototype • Not for clinical diagnosis
        </p>

      </footer>

    </div>
  );
}

export default App;