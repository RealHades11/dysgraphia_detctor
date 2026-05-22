const express = require("express");
const multer = require("multer");
const path = require("path");
const { spawn } = require("child_process");

const app = express();
const PORT = 3000;

app.use(express.static("public"));
app.use(express.urlencoded({ extended: true }));
app.use(express.json());

const storage = multer.diskStorage({
    destination: function (req, file, cb) {
        cb(null, "uploads/");
    },
    filename: function (req, file, cb) {
        const uniqueName = Date.now() + "-" + file.originalname.replace(/\s+/g, "_");
        cb(null, uniqueName);
    }
});

const upload = multer({ storage });

app.get("/", (req, res) => {
    res.sendFile(path.join(__dirname, "public", "index.html"));
});

app.post("/predict", upload.single("image"), (req, res) => {
    try {
        if (!req.file) {
            return res.status(400).json({ error: "No image uploaded" });
        }

        const model = req.body.model || "random_forest";
        const imagePath = req.file.path;

        const py = spawn("python", ["predictor.py", imagePath, model]);

        let result = "";
        let error = "";

        py.stdout.on("data", (data) => {
            result += data.toString();
        });

        py.stderr.on("data", (data) => {
            error += data.toString();
        });

        py.on("close", (code) => {
            if (code !== 0) {
                return res.status(500).json({
                    error: "Prediction failed",
                    details: error
                });
            }

            try {
                const parsed = JSON.parse(result);
                res.json(parsed);
            } catch (e) {
                res.status(500).json({
                    error: "Invalid response from Python",
                    raw: result,
                    details: e.message
                });
            }
        });
    } catch (err) {
        res.status(500).json({ error: err.message });
    }
});

app.listen(PORT, () => {
    console.log(`Server running on http://localhost:${PORT}`);
});