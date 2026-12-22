import { useEffect, useRef, useState } from "react";
import {
  getVideoStatus,
  processVideo,
  sendChatMessage,
  summarizeVideo,
} from "./api";
import HeroVisual from "./components/HeroVisual";
import {
  buildYouTubeTimestampUrl,
  buildYouTubeVideoUrl,
} from "./utils/timestamps";

export default function App() {
  const [videoUrl, setVideoUrl] = useState("");
  const [sessionId, setSessionId] = useState("");
  const [videoId, setVideoId] = useState("");
  const [isVideoReady, setIsVideoReady] = useState(false);

  const [isProcessing, setIsProcessing] = useState(false);
  const [processError, setProcessError] = useState("");

  const [question, setQuestion] = useState("");
  const [messages, setMessages] = useState([]);
  const [isChatting, setIsChatting] = useState(false);
  const [chatError, setChatError] = useState("");

  const [summary, setSummary] = useState("");
  const [isSummarizing, setIsSummarizing] = useState(false);
  const [summaryError, setSummaryError] = useState("");

  const activeSessionEpochRef = useRef(0);
  const chatEndRef = useRef(null);

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, isChatting]);

  function resetVideoSessionState() {
    activeSessionEpochRef.current += 1;
    setSessionId("");
    setVideoId("");
    setIsVideoReady(false);
    setMessages([]);
    setQuestion("");
    setChatError("");
    setSummary("");
    setSummaryError("");
    setIsChatting(false);
    setIsSummarizing(false);
  }

  async function handleProcessVideo(event) {
    event.preventDefault();
    const trimmedUrl = videoUrl.trim();

    if (!trimmedUrl) {
      setProcessError("Please enter a YouTube video link.");
      return;
    }

    resetVideoSessionState();
    const currentEpoch = activeSessionEpochRef.current;

    setProcessError("");
    setIsProcessing(true);

    try {
      const result = await processVideo(trimmedUrl);
      if (activeSessionEpochRef.current !== currentEpoch) {
        return;
      }

      const status = await getVideoStatus(result.session_id);
      if (activeSessionEpochRef.current !== currentEpoch) {
        return;
      }

      setSessionId(result.session_id);
      setVideoId(result.video_id);
      setIsVideoReady(status.status === "processed");
    } catch (err) {
      if (activeSessionEpochRef.current === currentEpoch) {
        setProcessError(err.message);
      }
    } finally {
      if (activeSessionEpochRef.current === currentEpoch) {
        setIsProcessing(false);
      }
    }
  }

  async function handleSendQuestion(event) {
    event.preventDefault();
    const trimmedQuestion = question.trim();

    if (!sessionId) {
      setChatError("Please load a YouTube video first.");
      return;
    }

    if (!trimmedQuestion) {
      setChatError("Please enter a question.");
      return;
    }

    const currentEpoch = activeSessionEpochRef.current;
    const userMessage = {
      id: `${Date.now()}-user`,
      role: "user",
      text: trimmedQuestion,
      sources: [],
    };

    setChatError("");
    setMessages((prev) => [...prev, userMessage]);
    setQuestion("");
    setIsChatting(true);

    try {
      const result = await sendChatMessage(sessionId, trimmedQuestion);
      if (activeSessionEpochRef.current !== currentEpoch) {
        return;
      }

      const assistantMessage = {
        id: `${Date.now()}-assistant`,
        role: "assistant",
        text: result.answer,
        sources: result.sources || [],
      };
      setMessages((prev) => [...prev, assistantMessage]);
    } catch (err) {
      if (activeSessionEpochRef.current === currentEpoch) {
        setChatError(err.message);
      }
    } finally {
      if (activeSessionEpochRef.current === currentEpoch) {
        setIsChatting(false);
      }
    }
  }

  async function handleSummarize() {
    if (!sessionId || isSummarizing) {
      return;
    }

    const currentEpoch = activeSessionEpochRef.current;
    setSummaryError("");
    setIsSummarizing(true);

    try {
      const result = await summarizeVideo(sessionId);
      if (activeSessionEpochRef.current !== currentEpoch) {
        return;
      }

      setSummary(result.summary);
    } catch (err) {
      if (activeSessionEpochRef.current === currentEpoch) {
        setSummaryError(err.message);
      }
    } finally {
      if (activeSessionEpochRef.current === currentEpoch) {
        setIsSummarizing(false);
      }
    }
  }

  const hasActiveSession = Boolean(sessionId) && isVideoReady;
  const isAnyBusy = isProcessing || isChatting || isSummarizing;

  return (
    <div className="app-shell">
      <div className="ambient-backdrop" aria-hidden="true">
        <div className="ambient-orb orb-violet" />
        <div className="ambient-orb orb-cyan" />
        <div className="perspective-grid" />
      </div>

      <header className="app-header">
        <div className="header-glass">
          <div className="header-copy">
            <div className="brand-kicker">
              <span className={`status-dot ${hasActiveSession ? "ready" : ""}`} />
              <span>{hasActiveSession ? "Video ready" : "No video loaded"}</span>
            </div>
            <h1>YouTube RAG Chatbot</h1>
            <p className="subtitle">
              Ask questions about any YouTube video, explore key moments, and get a clear summary.
            </p>
          </div>

          <HeroVisual isActive={hasActiveSession} isBusy={isAnyBusy} />
        </div>
      </header>

      <main className="workspace">
        <section className="sidebar-column">
          <div className="glass-panel">
            <div className="panel-heading">
              <span className="step-chip">01</span>
              <h2>Load YouTube Video</h2>
            </div>

            <form onSubmit={handleProcessVideo} className="url-form">
              <label htmlFor="video-url-input" className="field-label">
                YouTube Video Link
              </label>
              <input
                id="video-url-input"
                type="text"
                value={videoUrl}
                onChange={(e) => setVideoUrl(e.target.value)}
                placeholder="https://www.youtube.com/watch?v=..."
                disabled={isProcessing}
              />
              <button
                type="submit"
                className="btn btn-primary"
                disabled={isProcessing}
              >
                {isProcessing ? (
                  <span className="btn-loading">
                    <span className="spinner" aria-hidden="true" />
                    Preparing Video...
                  </span>
                ) : hasActiveSession ? (
                  "Load New Video"
                ) : (
                  "Process Video"
                )}
              </button>
            </form>

            {isProcessing && (
              <div className="info-banner" role="status">
                Loading video transcript and preparing your assistant...
              </div>
            )}

            {processError && (
              <div className="error-banner" role="alert">
                {processError}
              </div>
            )}

            {hasActiveSession && !isProcessing && (
              <div className="video-ready-bar" role="status" aria-live="polite">
                <div className="video-ready-badge">
                  <span className="ready-pulse-dot" aria-hidden="true" />
                  <span>Video ready</span>
                </div>
                <a
                  className="btn-link"
                  href={buildYouTubeVideoUrl(videoId)}
                  target="_blank"
                  rel="noreferrer"
                >
                  Watch on YouTube ↗
                </a>
              </div>
            )}
          </div>

          <div className="glass-panel summary-card">
            <div className="summary-header">
              <div className="panel-heading">
                <span className="step-chip step-chip-cyan">02</span>
                <h2>Video Summary</h2>
              </div>
              <button
                type="button"
                className="btn btn-secondary"
                onClick={handleSummarize}
                disabled={!hasActiveSession || isProcessing || isSummarizing}
              >
                {isSummarizing ? (
                  <span className="btn-loading">
                    <span className="spinner" aria-hidden="true" />
                    Summarizing...
                  </span>
                ) : summary ? (
                  "View Summary"
                ) : (
                  "Summarize Video"
                )}
              </button>
            </div>

            {isSummarizing && (
              <div className="info-banner" role="status">
                Reading through the video to put together a clear summary...
              </div>
            )}

            {summaryError && (
              <div className="error-banner" role="alert">
                {summaryError}
              </div>
            )}

            {summary ? (
              <div className="summary-content">{summary}</div>
            ) : (
              <p className="muted-placeholder">
                {hasActiveSession
                  ? 'Click "Summarize Video" to get a clear overview of the entire video.'
                  : "Load a video first to generate a summary."}
              </p>
            )}
          </div>
        </section>

        <section className="chat-column glass-panel floating-chat">
          <div className="chat-header">
            <div className="panel-heading">
              <span className="step-chip">03</span>
              <h2>Ask Questions</h2>
            </div>
            {hasActiveSession && (
              <span className="chat-ready-tag">Video ready</span>
            )}
          </div>

          <div className="chat-messages" aria-live="polite">
            {messages.length === 0 ? (
              <div className="empty-chat">
                <div className="empty-chat-badge">
                  {hasActiveSession ? "Ready to Chat" : "YouTube Assistant"}
                </div>
                <p>
                  {hasActiveSession
                    ? "Your video is ready! Ask any question and jump straight to key moments."
                    : "Paste a YouTube link on the left to start asking questions about the video."}
                </p>
              </div>
            ) : (
              messages.map((msg) => (
                <article
                  key={msg.id}
                  className={`message-row ${
                    msg.role === "user" ? "message-user" : "message-assistant"
                  }`}
                >
                  <div className="message-bubble">
                    <div className="message-role">
                      {msg.role === "user" ? "You" : "Assistant"}
                    </div>
                    <div className="message-text">{msg.text}</div>

                    {msg.sources && msg.sources.length > 0 && (
                      <div className="sources-wrap">
                        <span className="sources-label">Key Moments</span>
                        <div className="sources-list">
                          {msg.sources.map((src, idx) => (
                            <a
                              key={`${msg.id}-src-${idx}`}
                              className="timestamp-link"
                              href={buildYouTubeTimestampUrl(videoId, src.start)}
                              target="_blank"
                              rel="noreferrer"
                              title={`Open YouTube at ${src.start}`}
                            >
                              <span className="timestamp-dot" aria-hidden="true" />
                              {src.start} - {src.end}
                              <span aria-hidden="true">↗</span>
                            </a>
                          ))}
                        </div>
                      </div>
                    )}
                  </div>
                </article>
              ))
            )}

            {isChatting && (
              <div className="message-row message-assistant">
                <div className="message-bubble typing-bubble">
                  <span className="typing-dots" aria-hidden="true">
                    <span />
                    <span />
                    <span />
                  </span>
                  <span>Finding the answer in the video...</span>
                </div>
              </div>
            )}
            <div ref={chatEndRef} />
          </div>

          {chatError && (
            <div className="error-banner" role="alert">
              {chatError}
            </div>
          )}

          <form onSubmit={handleSendQuestion} className="chat-form">
            <input
              type="text"
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              placeholder={
                hasActiveSession
                  ? "Ask a question about this video..."
                  : "Load a video first to ask questions..."
              }
              disabled={!hasActiveSession || isProcessing || isChatting}
            />
            <button
              type="submit"
              className="btn btn-primary btn-send"
              disabled={!hasActiveSession || isProcessing || isChatting}
            >
              {isChatting ? "Sending..." : "Send"}
            </button>
          </form>
        </section>
      </main>
    </div>
  );
}
