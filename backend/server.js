import express from "express";
import cors from "cors";
import multer from "multer";
import path from "path";
import { fileURLToPath } from "url";
import { execFile } from "child_process";
import fs from "fs";

// 🧩 Setup path utilities for ES modules
const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

// 🧩 Initialize express app
const app = express();
app.use(cors());
app.use(express.json());
app.use(express.urlencoded({ extended: true }));

// 🧩 Ensure uploads folder exists
const uploadDir = path.join(__dirname, "uploads");
if (!fs.existsSync(uploadDir)) {
    fs.mkdirSync(uploadDir, { recursive: true });
}

// 🧩 Multer setup for image uploads
const storage = multer.diskStorage({
    destination: (req, file, cb) => cb(null, uploadDir),
    filename: (req, file, cb) => {
        const uniqueName =
            Date.now() + "-" + Math.round(Math.random() * 1e9) + path.extname(file.originalname);
        cb(null, uniqueName);
    },
});
const upload = multer({ storage });

// 🧩 POST route for predictions
app.post("/api/predict", upload.single("image"), (req, res) => {
    if (!req.file) {
        return res.status(400).json({ error: "No image uploaded" });
    }

    const imagePath = req.file.path.replace(/\\/g, "/");
    console.log("📸 Image received:", imagePath);

    // Execute Python script
    execFile("python", ["predict.py", imagePath], (error, stdout, stderr) => {
        if (error) {
            console.error("🐍 Python execution error:", error);
            return res.status(500).json({ error: error.message });
        }

        if (stderr) console.warn("🐍 Python stderr:", stderr);

        // Clean up Python output
        const cleanOutput = stdout.trim().split("\n").pop(); // get last valid JSON line
        console.log("📦 Raw output from Python:", cleanOutput);

        try {
            const result = JSON.parse(cleanOutput);
            console.log("✅ Parsed result:", result);

            if (!result || Object.keys(result).length === 0) {
                return res.json({ message: "No abnormalities detected or empty response." });
            }

            res.json(result);
        } catch (parseErr) {
            console.error("❌ JSON Parse Error:", parseErr);
            return res.status(500).json({
                error: "Failed to parse Python output.",
                raw: cleanOutput,
            });
        } finally {
            // 🧹 Optional cleanup: delete the uploaded file after processing
            fs.unlink(imagePath, (err) => {
                if (err) console.warn("⚠️ Failed to delete uploaded file:", err.message);
            });
        }
    });
});

// 🧩 Start server
const PORT = 5000;
app.listen(PORT, () => console.log(`✅ Server running on port ${PORT}`));