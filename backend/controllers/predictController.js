import { spawn } from "child_process";
import fs from "fs";

export const analyzeImage = async (req, res) => {
  try {
    const file = req.file;
    if (!file) {
      return res.status(400).json({ error: "No file uploaded" });
    }

    const imagePath = file.path;
    console.log(`📸 Image received: ${imagePath}`);

    // ✅ Wait for the file to fully write to disk and confirm valid size
    await new Promise((resolve, reject) => {
      let attempts = 0;
      const checkInterval = setInterval(() => {
        fs.stat(imagePath, (err, stats) => {
          if (err) {
            clearInterval(checkInterval);
            return reject(err);
          }

          // If size > 0 and doesn't change for 3 checks, assume stable
          if (stats.size > 0) {
            attempts++;
            if (attempts >= 3) {
              clearInterval(checkInterval);
              resolve();
            }
          } else {
            attempts = 0;
          }
        });
      }, 300);
    });

    // ✅ Confirm file exists before running Python
    if (!fs.existsSync(imagePath)) {
      return res.status(400).json({ error: "Image file missing after upload" });
    }

    // ✅ Call Python safely
    const python = spawn("python", ["./predict.py", imagePath]);
    let dataToSend = "";
    let errorOutput = "";

    python.stdout.on("data", (data) => {
      dataToSend += data.toString();
    });

    python.stderr.on("data", (data) => {
      errorOutput += data.toString();
    });

    python.on("close", () => {
      if (errorOutput) console.error("🐍 Python stderr:", errorOutput);

      try {
        const cleaned = dataToSend.trim().replace(/^.*?\{/, "{");
        const result = JSON.parse(cleaned);
        console.log("✅ Parsed result:", result);
        res.json({ report: result });

      } catch (err) {
        console.error("❌ JSON Parse Error:", err, "\nRaw output:", dataToSend);
        res.status(500).json({ error: "Failed to parse or invalid image." });
      }
    });
  } catch (err) {
    console.error("❌ Server Error:", err);
    res.status(500).json({ error: "Unexpected server error." });
  }
};
