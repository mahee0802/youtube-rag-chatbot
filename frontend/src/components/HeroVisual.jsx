export default function HeroVisual({ isActive, isBusy }) {
  return (
    <div
      className={`hero-visual ${isActive ? "is-active" : ""} ${isBusy ? "is-busy" : ""}`}
      aria-hidden="true"
    >
      <svg
        viewBox="0 0 180 72"
        className="hero-svg"
        fill="none"
        xmlns="http://www.w3.org/2000/svg"
      >
        <defs>
          <radialGradient id="subtleAura" cx="50%" cy="50%" r="50%">
            <stop offset="0%" stopColor="#8b5cf6" stopOpacity="0.22" />
            <stop offset="65%" stopColor="#22d3ee" stopOpacity="0.08" />
            <stop offset="100%" stopColor="#050816" stopOpacity="0" />
          </radialGradient>

          <linearGradient id="tileDepth" x1="0%" y1="0%" x2="100%" y2="100%">
            <stop offset="0%" stopColor="#312e81" stopOpacity="0.7" />
            <stop offset="100%" stopColor="#0e7490" stopOpacity="0.45" />
          </linearGradient>

          <linearGradient id="tileGlass" x1="0%" y1="0%" x2="100%" y2="100%">
            <stop offset="0%" stopColor="#ffffff" stopOpacity="0.14" />
            <stop offset="55%" stopColor="#6366f1" stopOpacity="0.1" />
            <stop offset="100%" stopColor="#06b6d4" stopOpacity="0.12" />
          </linearGradient>

          <linearGradient id="tileRim" x1="0%" y1="0%" x2="100%" y2="100%">
            <stop offset="0%" stopColor="#c4b5fd" stopOpacity="0.55" />
            <stop offset="50%" stopColor="#94a3b8" stopOpacity="0.25" />
            <stop offset="100%" stopColor="#67e8f9" stopOpacity="0.5" />
          </linearGradient>

          <linearGradient id="playGlyph" x1="0%" y1="0%" x2="100%" y2="100%">
            <stop offset="0%" stopColor="#f8fafc" />
            <stop offset="100%" stopColor="#bae6fd" />
          </linearGradient>

          <linearGradient id="barSubtle" x1="0%" y1="0%" x2="0%" y2="100%">
            <stop offset="0%" stopColor="#a5f3fc" stopOpacity="0.75" />
            <stop offset="100%" stopColor="#8b5cf6" stopOpacity="0.45" />
          </linearGradient>
        </defs>

        {/* Soft ambient halo behind play icon */}
        <ellipse cx="40" cy="36" rx="36" ry="30" fill="url(#subtleAura)" />

        {/* Compact 3D Glass Play Tile */}
        <g className="prism-cluster">
          {/* Soft 3D extruded bevel */}
          <rect
            x="20"
            y="16"
            width="42"
            height="42"
            rx="12"
            fill="url(#tileDepth)"
          />

          {/* Main frosted front face */}
          <rect
            x="17"
            y="13"
            width="42"
            height="42"
            rx="12"
            fill="url(#tileGlass)"
            stroke="url(#tileRim)"
            strokeWidth="1.2"
          />

          {/* Delicate top-edge highlight */}
          <path
            d="M27 14.5 H49"
            stroke="#ffffff"
            strokeOpacity="0.28"
            strokeWidth="1"
            strokeLinecap="round"
          />

          {/* Subtle play glyph with soft depth shadow */}
          <path
            d="M34 27.5 L47 35 L34 42.5 Z"
            fill="#0f172a"
            opacity="0.45"
            transform="translate(1, 1.5)"
          />
          <path
            d="M33.5 27 L46.5 34.5 L33.5 42 Z"
            fill="url(#playGlyph)"
          />
        </g>

        {/* Understated minimal waveform */}
        <g className="waveform-bars">
          {[
            { x: 78, h: 12, d: "0s" },
            { x: 89, h: 22, d: "0.15s" },
            { x: 100, h: 32, d: "0.3s" },
            { x: 111, h: 20, d: "0.45s" },
            { x: 122, h: 28, d: "0.2s" },
            { x: 133, h: 18, d: "0.35s" },
            { x: 144, h: 10, d: "0.1s" },
          ].map((bar, idx) => {
            const y = 35 - bar.h / 2;
            return (
              <rect
                key={idx}
                className="wave-bar"
                style={{ animationDelay: bar.d }}
                x={bar.x}
                y={y}
                width="4"
                height={bar.h}
                rx="2"
                fill="url(#barSubtle)"
              />
            );
          })}
        </g>
      </svg>
    </div>
  );
}
