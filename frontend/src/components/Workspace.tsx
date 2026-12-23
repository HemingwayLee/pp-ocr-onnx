import { useCallback, useEffect, useRef, useState } from "react";
import {
  Alert,
  Box,
  Button,
  CircularProgress,
  Collapse,
  Grid,
  Paper,
  Snackbar,
  Stack,
  ToggleButton,
  ToggleButtonGroup,
  Typography,
} from "@mui/material";
import ExpandMoreIcon from "@mui/icons-material/ExpandMore";
import TextFieldsIcon from "@mui/icons-material/TextFields";
import {
  ApiError,
  DetectResponse,
  ENGINE_NAMES,
  Engine,
  EnginesResponse,
  ReadResponse,
  detectText,
  getEngines,
  readText,
} from "../api/ocrApi";
import ImageUploadArea from "./ImageUploadArea";
import ImageViewer from "./ImageViewer";
import TextResults from "./TextResults";

type Task = "read" | "detect" | "compare";

type Result =
  | { task: "read"; engine: Engine; data: ReadResponse }
  | { task: "detect"; engine: Engine; data: DetectResponse }
  | { task: "compare"; tensorflow: ReadResponse; onnx: ReadResponse };

const MAX_MEGABYTES = 20; // matches client_max_body_size in nginx.conf

const LANGUAGE_NAMES: Record<string, string> = {
  japan: "Japanese",
  en: "English",
  ch: "Chinese",
  korean: "Korean",
};

/** Indexes of the lines whose text the other engine didn't return. */
function differences(own: ReadResponse, other: ReadResponse): Set<number> {
  const remaining = other.results.map((line) => line.text);
  const different = new Set<number>();
  own.results.forEach((line, i) => {
    const match = remaining.indexOf(line.text);
    if (match === -1) different.add(i);
    else remaining.splice(match, 1);
  });
  return different;
}

export default function Workspace() {
  const [image, setImage] = useState<{ file: File; url: string } | null>(null);
  const [engine, setEngine] = useState<Engine>("tensorflow");
  const [engines, setEngines] = useState<EnginesResponse | null>(null);
  const [running, setRunning] = useState<Task | null>(null);
  const [result, setResult] = useState<Result | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [active, setActive] = useState<number | null>(null);
  const [advanced, setAdvanced] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [toast, setToast] = useState<string | null>(null);

  const inputRef = useRef<HTMLInputElement>(null);
  const requestRef = useRef<AbortController | null>(null);

  useEffect(() => {
    // Only used for hints, so the page still works if this fails
    getEngines().then(setEngines, () => undefined);
    return () => requestRef.current?.abort();
  }, []);

  useEffect(() => {
    if (image) return () => URL.revokeObjectURL(image.url);
  }, [image]);

  const openFile = useCallback((file: File) => {
    if (!file.type.startsWith("image/")) {
      setError(`"${file.name}" isn't an image. Choose a PNG, JPEG or WebP file.`);
      return;
    }
    if (file.size > MAX_MEGABYTES * 1024 * 1024) {
      setError(`"${file.name}" is too large. The limit is ${MAX_MEGABYTES} MB.`);
      return;
    }
    // Drop any request for the previous image, so its result can't show up here
    requestRef.current?.abort();
    requestRef.current = null;
    setRunning(null);
    setResult(null);
    setError(null);
    setActive(null);
    setImage({ file, url: URL.createObjectURL(file) });
  }, []);

  // Dropping and pasting work anywhere on the page
  useEffect(() => {
    const hasFiles = (e: DragEvent) => e.dataTransfer?.types.includes("Files") ?? false;
    const onDragOver = (e: DragEvent) => {
      if (!hasFiles(e)) return;
      e.preventDefault();
      setDragging(true);
    };
    const onDragLeave = (e: DragEvent) => {
      if (e.relatedTarget === null) setDragging(false);
    };
    const onDrop = (e: DragEvent) => {
      if (!hasFiles(e)) return;
      e.preventDefault();
      setDragging(false);
      const file = e.dataTransfer?.files[0];
      if (file) openFile(file);
    };
    const onPaste = (e: ClipboardEvent) => {
      const file = e.clipboardData?.files[0];
      if (file) openFile(file);
    };
    window.addEventListener("dragover", onDragOver);
    window.addEventListener("dragleave", onDragLeave);
    window.addEventListener("drop", onDrop);
    window.addEventListener("paste", onPaste);
    return () => {
      window.removeEventListener("dragover", onDragOver);
      window.removeEventListener("dragleave", onDragLeave);
      window.removeEventListener("drop", onDrop);
      window.removeEventListener("paste", onPaste);
    };
  }, [openFile]);

  const openSample = async () => {
    try {
      const res = await fetch("/sample.png");
      if (!res.ok) throw new Error();
      openFile(new File([await res.blob()], "sample.png", { type: "image/png" }));
    } catch {
      setError("The sample image couldn't be loaded.");
    }
  };

  const run = async (task: Task) => {
    if (!image) return;
    const controller = new AbortController();
    requestRef.current = controller;
    const { signal } = controller;
    setRunning(task);
    setError(null);
    setResult(null);
    setActive(null);
    try {
      let next: Result;
      if (task === "read") {
        next = { task, engine, data: await readText(engine, image.file, signal) };
      } else if (task === "detect") {
        next = { task, engine, data: await detectText(engine, image.file, signal) };
      } else {
        // One at a time, so the engines don't slow each other down
        const tensorflow = await readText("tensorflow", image.file, signal);
        const onnx = await readText("onnx", image.file, signal);
        next = { task, tensorflow, onnx };
      }
      if (!signal.aborted) setResult(next);
    } catch (e) {
      if (signal.aborted) return;
      setError(e instanceof ApiError ? e.message : "Something went wrong. Try again.");
    } finally {
      if (!signal.aborted) setRunning(null);
    }
  };

  const copy = async (text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setToast("Copied");
    } catch {
      setToast("Your browser blocked copying. Select the text and copy it instead.");
    }
  };

  const onnxAvailable = engines?.onnx.available ?? true;
  const lang = engines?.[engine].lang;
  const language = lang ? LANGUAGE_NAMES[lang] ?? lang : null;

  const boxes = !result
    ? []
    : result.task === "detect"
    ? result.data.boxes
    : (result.task === "read" ? result.data : result.tensorflow).results.map((line) => line.box);

  const buttonIcon = (task: Task, icon?: JSX.Element) =>
    running === task ? <CircularProgress size={18} color="inherit" /> : icon;

  return (
    <>
      <input
        ref={inputRef}
        type="file"
        accept="image/*"
        hidden
        onChange={(e) => {
          const file = e.target.files?.[0];
          if (file) openFile(file);
          e.target.value = ""; // so the same file can be chosen again
        }}
      />

      {error && (
        <Alert severity="error" onClose={() => setError(null)} sx={{ mb: 2 }}>
          {error}
        </Alert>
      )}

      {!image ? (
        <ImageUploadArea
          dragging={dragging}
          language={language}
          onBrowse={() => inputRef.current?.click()}
          onSample={openSample}
        />
      ) : (
        <>
          <Stack direction="row" spacing={1} alignItems="center" flexWrap="wrap" useFlexGap mb={2}>
            <Button
              variant="contained"
              size="large"
              disabled={running !== null}
              startIcon={buttonIcon("read", <TextFieldsIcon />)}
              onClick={() => run("read")}
            >
              {running === "read" ? "Reading…" : "Read text"}
            </Button>
            <Button size="large" onClick={() => inputRef.current?.click()}>
              Change image
            </Button>
            <Box sx={{ flex: 1 }} />
            <Button
              color="inherit"
              aria-expanded={advanced}
              onClick={() => setAdvanced(!advanced)}
              endIcon={<ExpandMoreIcon sx={{ transform: advanced ? "rotate(180deg)" : "none" }} />}
            >
              Advanced
            </Button>
          </Stack>

          <Collapse in={advanced} unmountOnExit>
            <Paper variant="outlined" sx={{ p: 2, mb: 2 }}>
              <Stack direction="row" spacing={2} alignItems="center" flexWrap="wrap" useFlexGap>
                <Typography id="engine-label" variant="body2">
                  Engine
                </Typography>
                <ToggleButtonGroup
                  exclusive
                  size="small"
                  color="primary"
                  aria-labelledby="engine-label"
                  value={engine}
                  disabled={running !== null}
                  onChange={(_, value: Engine | null) => value && setEngine(value)}
                >
                  <ToggleButton value="tensorflow">{ENGINE_NAMES.tensorflow}</ToggleButton>
                  <ToggleButton value="onnx" disabled={!onnxAvailable}>
                    {ENGINE_NAMES.onnx}
                  </ToggleButton>
                </ToggleButtonGroup>
                <Button
                  disabled={running !== null}
                  startIcon={buttonIcon("detect")}
                  onClick={() => run("detect")}
                >
                  Find text areas only
                </Button>
                <Button
                  disabled={running !== null || !onnxAvailable}
                  startIcon={buttonIcon("compare")}
                  onClick={() => run("compare")}
                >
                  Compare engines
                </Button>
              </Stack>
              <Typography variant="body2" color="text.secondary" mt={1}>
                {onnxAvailable
                  ? "Both engines run the same models, so their results should match."
                  : "ONNX Runtime isn't available on this server."}
              </Typography>
            </Paper>
          </Collapse>

          <Grid container spacing={2}>
            <Grid item xs={12} md={7}>
              <Box sx={dragging ? { outline: "3px dashed", outlineColor: "primary.main", borderRadius: 1 } : undefined}>
                <ImageViewer
                  key={image.url}
                  url={image.url}
                  name={image.file.name}
                  boxes={boxes}
                  active={active}
                  onActiveChange={setActive}
                  onLoadError={() => {
                    setImage(null);
                    setError(`Your browser can't open "${image.file.name}". Try saving it as a PNG or JPEG.`);
                  }}
                />
              </Box>
            </Grid>
            <Grid item xs={12} md={5} aria-live="polite" aria-busy={running !== null}>
              {!result && (
                <Typography color="text.secondary" sx={{ p: 2 }}>
                  {running ? "Working on it…" : "The text will appear here."}
                </Typography>
              )}
              {result?.task === "read" && (
                <TextResults
                  title="Text"
                  data={result.data}
                  fileName={image.file.name}
                  active={active}
                  onActiveChange={setActive}
                  onCopy={copy}
                />
              )}
              {result?.task === "detect" && (
                <Alert severity="info">
                  {result.data.count === 0
                    ? "No text areas found in this image."
                    : `Found ${result.data.count} text ${result.data.count === 1 ? "area" : "areas"} in ${(
                        result.data.elapsed_ms / 1000
                      ).toFixed(2)} s with ${ENGINE_NAMES[result.engine]}.`}
                </Alert>
              )}
              {result?.task === "compare" && (
                <Comparison
                  tensorflow={result.tensorflow}
                  onnx={result.onnx}
                  fileName={image.file.name}
                  active={active}
                  onActiveChange={setActive}
                  onCopy={copy}
                />
              )}
            </Grid>
          </Grid>
        </>
      )}

      <Snackbar
        open={toast !== null}
        autoHideDuration={2500}
        onClose={() => setToast(null)}
        message={toast}
      />
    </>
  );
}

interface ComparisonProps {
  tensorflow: ReadResponse;
  onnx: ReadResponse;
  fileName: string;
  active: number | null;
  onActiveChange: (index: number | null) => void;
  onCopy: (text: string) => void;
}

function Comparison({ tensorflow, onnx, ...shared }: ComparisonProps) {
  const tfOnly = differences(tensorflow, onnx);
  const onnxOnly = differences(onnx, tensorflow);
  const count = Math.max(tfOnly.size, onnxOnly.size);
  const sameLines = tensorflow.count === onnx.count;
  return (
    <Stack spacing={2}>
      <Alert severity={count === 0 ? "success" : "warning"}>
        {count === 0
          ? "Both engines returned the same text."
          : `The engines disagree on ${count} ${count === 1 ? "line" : "lines"}.`}{" "}
        The boxes on the image are from TensorFlow.
      </Alert>
      <TextResults title={ENGINE_NAMES.tensorflow} data={tensorflow} different={tfOnly} {...shared} />
      <TextResults
        title={ENGINE_NAMES.onnx}
        data={onnx}
        different={onnxOnly}
        {...shared}
        // Line numbers only match the boxes if both engines found the same lines
        {...(sameLines ? {} : { active: null, onActiveChange: () => undefined })}
      />
    </Stack>
  );
}
