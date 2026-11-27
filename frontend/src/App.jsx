import { useState } from "react";

const API_URL = "http://127.0.0.1:5002";

function App() {
  const [image, setImage] = useState(null);
  const [preview, setPreview] = useState(null);
  const [results, setResults] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  function handleImageChange(event) {
    const file = event.target.files?.[0];

    if (!file) return;

    if (!file.type.startsWith("image/")) {
      setError("Please select a valid image.");
      return;
    }

    setImage(file);
    setPreview(URL.createObjectURL(file));
    setResults([]);
    setError("");
  }

  async function handleMatch() {
    if (!image) {
      setError("Please upload a Gold jewellery image.");
      return;
    }

    setLoading(true);
    setError("");
    setResults([]);

    try {
      const formData = new FormData();

      formData.append("image", image);

      const response = await fetch(`${API_URL}/api/match`, {
        method: "POST",
        body: formData,
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.error || `Matching failed (${response.status}).`);
      }

      setResults(data.results || []);
    } catch (err) {
      setError(
        err.message ||
          "Unable to connect to Model 3 backend. Check that Flask is running.",
      );
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="app">
      <header className="header">
        <div className="brand">
          <span className="brand-icon">✦</span>

          <div>
            <h1>Jewellery Model 3</h1>
            <p>AI Jewellery Similarity Search</p>
          </div>
        </div>

        <span className="model-status">DINOv2 · 512D</span>
      </header>

      <main className="container">
        <section className="intro">
          <p className="eyebrow">JEWELLERY MATCHING</p>

          <h2>Find similar jewellery designs</h2>

          <p>
            Upload a Gold jewellery image and discover visually similar
            Prototype designs using your trained model.
          </p>
        </section>

        <section className="workspace">
          <div className="upload-panel">
            <h3>Upload Image</h3>

            <label className="upload-box">
              {preview ? (
                <img
                  src={preview}
                  alt="Uploaded jewellery"
                  className="uploaded-image"
                />
              ) : (
                <div className="upload-placeholder">
                  <span className="upload-icon">↑</span>

                  <strong>Choose jewellery image</strong>

                  <span>JPG, PNG, WEBP</span>
                </div>
              )}

              <input
                type="file"
                accept="image/*"
                onChange={handleImageChange}
              />
            </label>

            {image && <p className="file-name">{image.name}</p>}

            <button
              className="match-button"
              onClick={handleMatch}
              disabled={!image || loading}
            >
              {loading ? "Finding Matches..." : "Find Similar Designs"}
            </button>

            {error && <div className="error-message">{error}</div>}
          </div>

          <div className="results-panel">
            <div className="results-heading">
              <div>
                <h3>Matching Prototypes</h3>

                <p>Top visually similar catalogue designs</p>
              </div>

              {results.length > 0 && (
                <span className="result-count">{results.length} results</span>
              )}
            </div>

            {loading ? (
              <div className="empty-state">
                <div className="loader"></div>

                <p>Analyzing jewellery design...</p>

                <span>Comparing against Prototype catalogue</span>
              </div>
            ) : results.length > 0 ? (
              <div className="results-grid">
                {results.map((item, index) => (
                  <article className="result-card" key={item.id}>
                    <div className="result-image-container">
                      <img
                        src={
                          item.image?.startsWith("http")
                            ? item.image
                            : `${API_URL}${item.image}`
                        }
                        alt={item.name}
                      />

                      <span className="rank">#{index + 1}</span>
                    </div>

                    <div className="result-info">
                      <h4>{item.name}</h4>
                    </div>
                  </article>
                ))}
              </div>
            ) : (
              <div className="empty-state">
                <div className="empty-icon">◇</div>

                <p>No matching results yet</p>

                <span>
                  Upload a jewellery image and click Find Similar Designs.
                </span>
              </div>
            )}
          </div>
        </section>
      </main>

      <footer>Jewellery Model 3 · DINOv2 Base · Prototype Retrieval</footer>
    </div>
  );
}

export default App;
