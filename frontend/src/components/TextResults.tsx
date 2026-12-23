import { useEffect, useRef } from "react";
import { Alert, Box, Button, Chip, IconButton, Paper, Stack, Tooltip, Typography } from "@mui/material";
import ContentCopyIcon from "@mui/icons-material/ContentCopy";
import DownloadIcon from "@mui/icons-material/Download";
import type { ReadResponse } from "../api/ocrApi";

/** Below this, a line is marked as worth checking. */
const DOUBTFUL = 0.9;

interface Props {
  title: string;
  data: ReadResponse;
  fileName: string;
  active: number | null;
  onActiveChange: (index: number | null) => void;
  onCopy: (text: string) => void;
  /** Lines to mark as different from the other engine's. */
  different?: Set<number>;
}

function download(name: string, content: string, type: string) {
  const url = URL.createObjectURL(new Blob([content], { type }));
  const link = document.createElement("a");
  link.href = url;
  link.download = name;
  link.click();
  URL.revokeObjectURL(url);
}

export default function TextResults({
  title,
  data,
  fileName,
  active,
  onActiveChange,
  onCopy,
  different,
}: Props) {
  const listRef = useRef<HTMLUListElement>(null);
  const { results: lines, hidden_count: hidden, elapsed_ms: elapsed } = data;
  const allText = lines.map((line) => line.text).join("\n");
  const baseName = fileName.replace(/\.[^.]+$/, "") || "text";

  // Bring the line into view when its box is hovered. Scrolls only the list.
  useEffect(() => {
    const list = listRef.current;
    const row = active === null ? null : (list?.children[active] as HTMLElement | undefined);
    if (!list || !row) return;
    if (row.offsetTop < list.scrollTop) {
      list.scrollTop = row.offsetTop;
    } else if (row.offsetTop + row.offsetHeight > list.scrollTop + list.clientHeight) {
      list.scrollTop = row.offsetTop + row.offsetHeight - list.clientHeight;
    }
  }, [active]);

  const hiddenNote =
    hidden > 0 ? `${hidden} unclear ${hidden === 1 ? "line" : "lines"} hidden. A sharper or larger image may help.` : null;

  if (lines.length === 0) {
    return (
      <Alert severity="info">
        {hidden > 0
          ? "There seems to be text here, but it's too unclear to read. Try a sharper or larger image."
          : "No text found in this image."}
      </Alert>
    );
  }

  return (
    <Paper variant="outlined">
      <Box sx={{ p: 1.5, borderBottom: 1, borderColor: "divider" }}>
        <Stack direction="row" alignItems="baseline" spacing={1} mb={1}>
          <Typography variant="subtitle1" component="h2" fontWeight={600}>
            {title}
          </Typography>
          <Typography variant="body2" color="text.secondary">
            {lines.length} {lines.length === 1 ? "line" : "lines"} · {(elapsed / 1000).toFixed(2)} s
          </Typography>
        </Stack>
        <Stack direction="row" spacing={1} flexWrap="wrap" useFlexGap>
          <Button variant="outlined" size="small" startIcon={<ContentCopyIcon />} onClick={() => onCopy(allText)}>
            Copy all
          </Button>
          <Button
            size="small"
            startIcon={<DownloadIcon />}
            onClick={() => download(`${baseName}.txt`, allText + "\n", "text/plain;charset=utf-8")}
          >
            TXT
          </Button>
          <Button
            size="small"
            startIcon={<DownloadIcon />}
            onClick={() => download(`${baseName}.json`, JSON.stringify(lines, null, 2), "application/json")}
          >
            JSON
          </Button>
        </Stack>
      </Box>

      <Box
        component="ul"
        ref={listRef}
        onMouseLeave={() => onActiveChange(null)}
        sx={{ position: "relative", listStyle: "none", m: 0, p: 0, maxHeight: "56vh", overflow: "auto" }}
      >
        {lines.map((line, i) => (
          <Box
            component="li"
            key={i}
            onMouseEnter={() => onActiveChange(i)}
            onFocus={() => onActiveChange(i)}
            sx={{
              display: "flex",
              alignItems: "center",
              gap: 1,
              px: 1.5,
              py: 0.5,
              borderBottom: 1,
              borderColor: "divider",
              bgcolor: i === active ? "action.selected" : undefined,
            }}
          >
            <Typography variant="body2" color="text.secondary" sx={{ minWidth: 24 }}>
              {i + 1}
            </Typography>
            <Typography sx={{ flex: 1, overflowWrap: "anywhere" }}>
              {line.text}
            </Typography>
            {different?.has(i) && <Chip label="Differs" size="small" color="info" variant="outlined" />}
            {line.confidence < DOUBTFUL && (
              <Tooltip title={`The engine is only ${Math.round(line.confidence * 100)}% sure of this line`}>
                <Chip label="Check this" size="small" color="warning" variant="outlined" />
              </Tooltip>
            )}
            <Tooltip title="Copy line">
              <IconButton size="small" aria-label={`Copy line ${i + 1}`} onClick={() => onCopy(line.text)}>
                <ContentCopyIcon fontSize="inherit" />
              </IconButton>
            </Tooltip>
          </Box>
        ))}
      </Box>
      {hiddenNote && (
        <Typography variant="body2" color="text.secondary" sx={{ p: 1.5 }}>
          {hiddenNote}
        </Typography>
      )}
    </Paper>
  );
}
