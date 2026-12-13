// Same-origin by default (works behind Nginx reverse proxy in Docker and under uvicorn locally).
// Override via window.PETFINDER_API_URL if hosting frontend & ML microservice on separate domains.
export const API_BASE = (window.PETFINDER_API_URL || "").replace(/\/$/, "");

async function requestJson(path, options = {}) {
  const res = await fetch(`${API_BASE}${path}`, options);
  const text = await res.text();
  let body = null;
  try {
    body = text ? JSON.parse(text) : null;
  } catch {
    body = { detail: text || `HTTP ${res.status}` };
  }
  if (!res.ok) {
    throw new Error(body?.detail || `Request failed (${res.status})`);
  }
  return body;
}

export const api = {
  getHealth: () => requestJson("/health"),
  getLookups: () => requestJson("/api/v1/lookups"),
  getSamples: () => requestJson("/api/v1/samples"),
  getModelInfo: () => requestJson("/api/v1/model-info"),
  getHistory: (limit = 30) => requestJson(`/api/v1/history?limit=${limit}`),
  clearHistory: () => requestJson("/api/v1/history", { method: "DELETE" }),
  predict: (formData) => requestJson("/api/v1/predict", { method: "POST", body: formData }),
  fetchImageFile: async (url, filename) => {
    const res = await fetch(`${API_BASE}${url}`);
    if (!res.ok) throw new Error(`Failed to fetch sample image (${res.status})`);
    const blob = await res.blob();
    return new File([blob], filename, { type: blob.type || "image/jpeg" });
  },
};
