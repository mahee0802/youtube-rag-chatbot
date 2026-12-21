import re
from urllib.parse import parse_qs, urlparse

from youtube_transcript_api import YouTubeTranscriptApi


def extract_video_id(video_url):

    video_url = video_url.strip()

    # Accept a video ID directly.
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", video_url):
        return video_url

    # Handle URLs entered without https://.
    if "://" not in video_url:
        video_url = "https://" + video_url

    parsed_url = urlparse(video_url)
    hostname = (parsed_url.hostname or "").lower()
    video_id = None

    if hostname in {"youtu.be", "www.youtu.be"}:
        video_id = parsed_url.path.lstrip("/").split("/")[0]

    elif hostname in {"youtube.com", "www.youtube.com", "m.youtube.com"}:
        if parsed_url.path == "/watch":
            video_id = parse_qs(parsed_url.query).get("v", [None])[0]

        elif parsed_url.path.startswith(("/embed/", "/shorts/", "/live/")):
            path_parts = parsed_url.path.strip("/").split("/")
            if len(path_parts) >= 2:
                video_id = path_parts[1]

    if not video_id or not re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id):
        raise ValueError("Invalid YouTube URL or video ID.")

    return video_id


def get_transcript(video_id):

    try:
        api = YouTubeTranscriptApi()
        transcript_data = api.fetch(video_id, languages=["en"])

        segments = []

        for item in transcript_data:
            text = item.text.strip()
            if text:
                segments.append({
                    "text": text,
                    "start": item.start,
                    "duration": item.duration
                })

        if not segments:
            raise ValueError("The transcript is empty.")

        print("\nTranscript fetched successfully!")
        print("Total transcript segments:", len(segments))

        return segments

    except Exception as e:
        raise RuntimeError(f"Could not retrieve transcript: {e}") from e
