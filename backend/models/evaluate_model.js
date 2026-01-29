import * as tf from "@tensorflow/tfjs-node"; // Use tfjs-node for backend (CPU/GPU)
import fs from "fs";

// Example model accuracy calculator
const evaluateModel = async (modelPath, testData, testLabels) => {
  try {
    const model = await tf.loadLayersModel(`file://${modelPath}`);
    const predictions = model.predict(testData);

    const accuracyTensor = tf.metrics.categoricalAccuracy(testLabels, predictions);
    const accuracy = accuracyTensor.mean().dataSync()[0];

    console.log(`✅ Model accuracy: ${(accuracy * 100).toFixed(2)}%`);
  } catch (error) {
    console.error("❌ Error evaluating model:", error);
  }
};

// 🔹 Example: Run evaluation
(async () => {
  // You must adjust the following paths and data shapes to match your model
  const modelPath = "./backend/models/model/my_model/model.json";

  // Example dummy data for testing (replace with real test data)
  const testData = tf.randomNormal([10, 224, 224, 3]);  // 10 sample images
  const testLabels = tf.oneHot(tf.tensor1d([0, 1, 0, 1, 0, 1, 0, 1, 0, 1], "int32"), 2);

  await evaluateModel(modelPath, testData, testLabels);
})();

