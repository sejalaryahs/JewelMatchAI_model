const MODEL3_API_URL =
  import.meta.env.VITE_MODEL3_API_URL || "http://127.0.0.1:5002";

// ------------------------------------
// Model 3 - Jewellery Image Matching
// ------------------------------------

export async function findModel3Matches(file, source = "gold") {
  if (!file) {
    throw new Error("Please select a jewellery image.");
  }

  const formData = new FormData();

  // Uploaded jewellery image
  formData.append("image", file);

  // Backend expects query_type: gold or prototype
  formData.append("query_type", source.toLowerCase());

  try {
    const response = await fetch(`${MODEL3_API_URL}/api/match`, {
      method: "POST",
      body: formData,
    });

    const data = await response.json();

    if (!response.ok) {
      throw new Error(
        data.error || `Matching failed with status ${response.status}`,
      );
    }

    if (!data.success) {
      throw new Error(data.error || "Jewellery matching failed.");
    }

    return data;
  } catch (error) {
    console.error("Model 3 API Error:", error);
    throw error;
  }
}

// ------------------------------------
// Catalogue Image URL
// ------------------------------------

export function getCatalogueImageUrl(imageGridfsId) {
  if (!imageGridfsId) {
    return "";
  }

  return `${MODEL3_API_URL}/catalogue/image/${imageGridfsId}`;
}

// ------------------------------------
// Model 3 API URL
// ------------------------------------

export const MODEL3_API = MODEL3_API_URL;
