const API_BASE_URL = (
  import.meta.env?.VITE_API_BASE_URL || "http://127.0.0.1:8000"
).replace(/\/+$/, "");

async function requestJson(path, options = {}) {
  const url = `${API_BASE_URL}${path}`;
  let response;

  try {
    response = await fetch(url, {
      headers: {
        "Content-Type": "application/json",
        ...(options.headers || {}),
      },
      ...options,
    });
  } catch {
    throw new Error(
      `Cannot reach the backend server at ${API_BASE_URL}. Make sure FastAPI is running.`
    );
  }

  let data = null;
  try {
    data = await response.json();
  } catch {
    data = null;
  }

  if (!response.ok) {
    const detail =
      data && typeof data.detail === "string"
        ? data.detail
        : Array.isArray(data?.detail)
          ? data.detail.map((item) => item.msg).join(", ")
          : `Request failed with status ${response.status}.`;
    throw new Error(detail);
  }

  return data;
}

export function processVideo(videoUrl) {
  return requestJson("/api/video/process", {
    method: "POST",
    body: JSON.stringify({ video_url: videoUrl }),
  });
}

export function sendChatMessage(sessionId, question) {
  return requestJson("/api/chat", {
    method: "POST",
    body: JSON.stringify({ session_id: sessionId, question }),
  });
}

export function summarizeVideo(sessionId) {
  return requestJson("/api/video/summarize", {
    method: "POST",
    body: JSON.stringify({ session_id: sessionId }),
  });
}

export function getVideoStatus(sessionId) {
  return requestJson(`/api/video/status/${encodeURIComponent(sessionId)}`, {
    method: "GET",
  });
}

export { API_BASE_URL };
