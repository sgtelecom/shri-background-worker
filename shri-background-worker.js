import { pipeline, env } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1";

env.allowLocalModels = false;
env.useBrowserCache = true;

let segmenter = null;

self.onmessage = async (event) => {
  try {
    const file = event.data.file;

    if (!file) {
      throw new Error("No image received.");
    }

    self.postMessage({ status: "loading" });

    if (!segmenter) {
      segmenter = await pipeline(
        "background-removal",
        "onnx-community/BEN2-ONNX"
      );
    }

    self.postMessage({ status: "processing" });

    const imageUrl = URL.createObjectURL(file);

    try {
      const output = await segmenter([imageUrl]);
      const blob = await output[0].toBlob();

      if (!blob) {
        throw new Error("Could not create output image.");
      }

      self.postMessage({
        status: "done",
        blob: blob
      });

    } finally {
      URL.revokeObjectURL(imageUrl);
    }

  } catch (error) {
    self.postMessage({
      status: "error",
      message: error.message || "Background removal failed."
    });
  }
};