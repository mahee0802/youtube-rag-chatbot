export function parseTimestampToSeconds(timestamp) {
  if (typeof timestamp !== "string") {
    return 0;
  }

  const parts = timestamp
    .trim()
    .split(":")
    .map((part) => Number.parseInt(part, 10));

  if (parts.some((num) => Number.isNaN(num) || num < 0)) {
    return 0;
  }

  if (parts.length === 2) {
    return parts[0] * 60 + parts[1];
  }

  if (parts.length === 3) {
    return parts[0] * 3600 + parts[1] * 60 + parts[2];
  }

  return 0;
}

export function buildYouTubeTimestampUrl(videoId, startTimestamp) {
  if (!videoId) {
    return "#";
  }

  const seconds = parseTimestampToSeconds(startTimestamp);
  return `https://www.youtube.com/watch?v=${encodeURIComponent(videoId)}&t=${seconds}s`;
}

export function buildYouTubeVideoUrl(videoId) {
  if (!videoId) {
    return "#";
  }
  return `https://www.youtube.com/watch?v=${encodeURIComponent(videoId)}`;
}
