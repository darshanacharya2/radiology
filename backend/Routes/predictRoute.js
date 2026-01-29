import express from "express";
import multer from "multer";
import { runModel } from "../controllers/predictController.js";

const router = express.Router();
const upload = multer({ dest: "uploads/" });

router.post("/analyze", upload.single("image"), runModel);

export default router;
