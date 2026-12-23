import { useEffect, useRef, useState } from "react";
import { Box, IconButton, Paper, Tooltip, Typography } from "@mui/material";
import ZoomInIcon from "@mui/icons-material/ZoomIn";
import ZoomOutIcon from "@mui/icons-material/ZoomOut";
import type { Box as TextBox } from "../api/ocrApi";

interface Props {
  url: string;
  name: string;
  boxes: TextBox[];
  /** Index of the highlighted box, shared with the list of lines. */
  active: number | null;
  onActiveChange: (index: number | null) => void;
  onLoadError: () => void;
}

const ZOOM_LEVELS = [1, 1.5, 2, 3, 4];

export default function ImageViewer({ url, name, boxes, active, onActiveChange, onLoadError }: Props) {
  const [size, setSize] = useState<{ width: number; height: number } | null>(null);
  const [level, setLevel] = useState(0);
  const zoom = ZOOM_LEVELS[level];

  const imageRef = useRef<HTMLImageElement>(null);
  const [shownWidth, setShownWidth] = useState(0);

  useEffect(() => {
    const observer = new ResizeObserver(([entry]) => setShownWidth(entry.contentRect.width));
    if (imageRef.current) observer.observe(imageRef.current);
    return () => observer.disconnect();
  }, []);

  // Image pixels per screen pixel, to keep the number badges a constant size
  const unit = size && shownWidth ? size.width / shownWidth : 1;

  return (
    <Paper variant="outlined" sx={{ overflow: "hidden" }}>
      <Box sx={{ display: "flex", alignItems: "center", px: 1.5, py: 0.5, borderBottom: 1, borderColor: "divider" }}>
        <Typography variant="body2" color="text.secondary" noWrap sx={{ flex: 1 }}>
          {name}
        </Typography>
        <Tooltip title="Zoom out">
          <span>
            <IconButton aria-label="Zoom out" size="small" disabled={level === 0} onClick={() => setLevel(level - 1)}>
              <ZoomOutIcon />
            </IconButton>
          </span>
        </Tooltip>
        <Typography variant="body2" sx={{ width: 48, textAlign: "center" }}>
          {Math.round(zoom * 100)}%
        </Typography>
        <Tooltip title="Zoom in">
          <span>
            <IconButton
              aria-label="Zoom in"
              size="small"
              disabled={level === ZOOM_LEVELS.length - 1}
              onClick={() => setLevel(level + 1)}
            >
              <ZoomInIcon />
            </IconButton>
          </span>
        </Tooltip>
      </Box>

      <Box sx={{ overflow: "auto", maxHeight: "72vh", bgcolor: "grey.100" }}>
        <Box
          sx={{
            position: "relative",
            mx: "auto",
            width: `${zoom * 100}%`,
            // At 100% small images keep their size and tall ones fit the panel
            maxWidth: size
              ? `calc(min(${size.width}px, 72vh * ${size.width / size.height}) * ${zoom})`
              : undefined,
          }}
        >
          <img
            ref={imageRef}
            src={url}
            alt={name}
            onLoad={(e) =>
              setSize({ width: e.currentTarget.naturalWidth, height: e.currentTarget.naturalHeight })
            }
            onError={onLoadError}
            style={{ display: "block", width: "100%" }}
          />
          {size && boxes.length > 0 && (
            // Decorative: the same lines are available as text in the list
            <svg
              aria-hidden
              viewBox={`0 0 ${size.width} ${size.height}`}
              style={{ position: "absolute", inset: 0, width: "100%", height: "100%", overflow: "visible" }}
              onMouseLeave={() => onActiveChange(null)}
            >
              {boxes.map((box, i) => {
                const highlighted = i === active;
                const label = String(i + 1);
                const badge = { width: (8 + label.length * 8) * unit, height: 16 * unit };
                // Left of the box, so it doesn't cover any text
                const x = Math.max(box[0][0] - badge.width, 0);
                const y = Math.max(box[0][1], 0);
                return (
                  <g key={i} data-line={i} onMouseEnter={() => onActiveChange(i)}>
                    <polygon
                      points={box.map((p) => p.join(",")).join(" ")}
                      fill={highlighted ? "rgba(21,101,192,0.25)" : "transparent"}
                      stroke="#1565c0"
                      strokeWidth={highlighted ? 3 : 1.5}
                      vectorEffect="non-scaling-stroke"
                    />
                    <rect x={x} y={y} {...badge} rx={3 * unit} fill="#1565c0" />
                    <text
                      x={x + badge.width / 2}
                      y={y + 12 * unit}
                      textAnchor="middle"
                      fontSize={12 * unit}
                      fontFamily="sans-serif"
                      fill="#fff"
                    >
                      {label}
                    </text>
                  </g>
                );
              })}
            </svg>
          )}
        </Box>
      </Box>
    </Paper>
  );
}
