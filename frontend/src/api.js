// Thin client for the FastAPI backend (all routes live under /api).
const BASE = "/api";

function errorMessage(body, fallback) {
  const detail = body && body.detail;
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) return detail.map((d) => d.msg).join("; "); // validation errors
  return fallback;
}

async function request(path, options = {}) {
  let response;
  try {
    response = await fetch(BASE + path, options);
  } catch {
    throw new Error("Cannot reach the backend. Start it with: uvicorn backend.main:app --reload");
  }
  if (!response.ok) {
    let body = null;
    try {
      body = await response.json();
    } catch {
      /* response had no JSON body */
    }
    throw new Error(errorMessage(body, `Request failed (${response.status})`));
  }
  return response.json();
}

export const getHealth = () => request("/health");
export const listDocuments = () => request("/documents");
export const deleteDocument = (id) => request(`/documents/${id}`, { method: "DELETE" });

export function uploadDocument(file) {
  const form = new FormData();
  form.append("file", file);
  return request("/documents", { method: "POST", body: form });
}

export const askQuestion = (payload) =>
  request("/query", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
