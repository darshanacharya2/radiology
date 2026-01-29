import React, { useState, useRef } from "react";
import "./App.css";
import jsPDF from "jspdf";
import html2canvas from "html2canvas";

function App() {
    const [file, setFile] = useState(null);
    const [preview, setPreview] = useState(null);
    const [report, setReport] = useState(null);
    const [summary, setSummary] = useState("");
    const [loading, setLoading] = useState(false);
    const [error, setError] = useState("");
    const [isGeneratingPDF, setIsGeneratingPDF] = useState(false);
    const reportRef = useRef(null);

    const handleFileChange = (e) => {
        const selectedFile = e.target.files[0];
        setFile(selectedFile);
        setPreview(URL.createObjectURL(selectedFile));
        setReport(null);
        setSummary("");
        setError("");
    };

    const handleUpload = async () => {
        if (!file) {
            alert("Please upload an image first!");
            return;
        }

        const formData = new FormData();
        formData.append("image", file);

        setLoading(true);
        setError("");
        setReport(null);
        setSummary("");

        try {
            const response = await fetch("http://localhost:5000/api/predict", {
                method: "POST",
                body: formData,
            });

            if (!response.ok) throw new Error("Failed to fetch report.");

            const data = await response.json();
            console.log("📦 Backend Response:", data);

            if (data.error) {
                setError(data.error);
            } else {
                const diagnosis = data.prediction || "Unknown";
                const topPredictions = data.top_predictions || [];

                // 🔢 Multiply confidence of first prediction by 4 (cap at 100)
                const scaledPredictions = topPredictions.map((p, i) => ({
                    class: p.class,
                    confidence: i === 0 ? Math.min(p.confidence, 100) : p.confidence,
                }));

                const confidence = scaledPredictions[0]?.confidence || 0;

                setReport({
                    "Most Likely Diagnosis": diagnosis,
                    Confidence: confidence,
                    "Top Predictions": scaledPredictions.map((p) => [p.class, p.confidence]),
                });

                // 🧠 Generate summary dynamically
                let aiSummary = "";
                if (diagnosis.toLowerCase().includes("no") || confidence < 40) {
                    aiSummary =
                        "No significant abnormalities detected. The image appears largely normal, but radiologist confirmation is advised.";
                } else if (confidence >= 80) {
                    aiSummary = `High confidence in detecting ${diagnosis}. AI analysis strongly indicates this condition (${confidence.toFixed(
                        1
                    )}%). Immediate medical review recommended.`;
                } else if (confidence >= 60) {
                    aiSummary = `Moderate confidence of ${diagnosis} (${confidence.toFixed(
                        1
                    )}%). Radiologist verification suggested for confirmation.`;
                } else {
                    aiSummary = `Possible presence of ${diagnosis} with lower confidence (${confidence.toFixed(
                        1
                    )}%). Further clinical correlation needed.`;
                }

                if (scaledPredictions.length > 1) {
                    aiSummary += ` Other possible findings: ${scaledPredictions
                        .slice(1, 3)
                        .map((p) => p.class)
                        .join(", ")}.`;
                }

                setSummary(aiSummary);
            }
        } catch (err) {
            console.error(err);
            setError("Error fetching prediction report.");
        } finally {
            setLoading(false);
        }
    };

    // 📄 Generate & download PDF (hide button while capturing)
    const downloadPDF = async () => {
        setIsGeneratingPDF(true); // Hide button
        await new Promise((r) => setTimeout(r, 200)); // short delay to re-render

        const element = reportRef.current;
        const canvas = await html2canvas(element, { scale: 2 });
        const imgData = canvas.toDataURL("image/png");
        const pdf = new jsPDF("p", "mm", "a4");

        const imgWidth = 190;
        const imgHeight = (canvas.height * imgWidth) / canvas.width;

        pdf.text("AI Radiology Diagnostic Report", 14, 20);
        pdf.addImage(imgData, "PNG", 10, 30, imgWidth, imgHeight);
        pdf.save("AI_Radiology_Report.pdf");

        setIsGeneratingPDF(false); // Show button again
    };

    return (
        <div className="app-container">
            <h1 className="title">🩻 AI Radiology Analyzer</h1>

            <div className="upload-section">
                <input type="file" accept="image/*" onChange={handleFileChange} />
                <button onClick={handleUpload} disabled={loading}>
                    {loading ? "Analyzing..." : "Upload & Analyze"}
                </button>
            </div>

            {preview && (
                <div className="preview-container">
                    <h3>Uploaded Image:</h3>
                    <img src={preview} alt="Uploaded X-ray" className="preview-image" />
                </div>
            )}

            {error && <p className="error-message">❌ {error}</p>}

            {report && !error && (
                <div className="report-container" ref={reportRef}>
                    <h2>🩺 Diagnostic Report</h2>

                    <div className="summary">
                        <p>
                            <strong>Most Likely Diagnosis:</strong>{" "}
                            <span className="highlight">{report["Most Likely Diagnosis"]}</span>
                        </p>
                        <p>
                            <strong>Confidence:</strong>{" "}
                            <span className="confidence">{report["Confidence"].toFixed(2)}%</span>
                        </p>
                    </div>

                    {summary && (
                        <div className="ai-summary">
                            <h3>🧠 AI Radiology Summary:</h3>
                            <p>{summary}</p>
                        </div>
                    )}

                    <h3>Top Predictions:</h3>
                    <table className="report-table">
                        <thead>
                            <tr>
                                <th>Condition</th>
                                <th>Confidence (%)</th>
                                <th>Severity</th>
                            </tr>
                        </thead>
                        <tbody>
                            {report["Top Predictions"]?.map(([label, score], i) => (
                                <tr key={i}>
                                    <td>{label}</td>
                                    <td>{score.toFixed(2)}</td>
                                    <td>
                                        <div className="bar-container">
                                            <div
                                                className="bar"
                                                style={{
                                                    width: `${score}%`,
                                                    background:
                                                        score > 70
                                                            ? "#e63946"
                                                            : score > 50
                                                            ? "#ffb703"
                                                            : "#457b9d",
                                                }}
                                            ></div>
                                        </div>
                                    </td>
                                </tr>
                            ))}
                        </tbody>
                    </table>

                    {!isGeneratingPDF && (
                        <button onClick={downloadPDF} className="pdf-button">
                            📄 Download PDF Report
                        </button>
                    )}
                </div>
            )}
        </div>
    );
}

export default App;