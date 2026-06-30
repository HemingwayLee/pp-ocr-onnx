import React, { useState } from "react";
import {
  Box,
  Button,
  ButtonGroup,
  CircularProgress,
  Alert,
  Typography,
  Stack,
  Chip,
  Paper,
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableRow,
  Grid,
} from "@mui/material";
import HubIcon from "@mui/icons-material/Hub";
import CropFreeIcon from "@mui/icons-material/CropFree";
import ImageUploadArea from "./ImageUploadArea";
import { runOnnxSegm, runOnnxSegmOCR, SegmResponse, SegmOCRResponse } from "../api/ocrApi";

type Mode = "segm" | "segm-ocr";

type Result =
  | { mode: "segm"; data: SegmResponse }
  | { mode: "segm-ocr"; data: SegmOCRResponse };

const confidenceColor = (c: number): "success" | "warning" | "error" =>
  c >= 0.9 ? "success" : c >= 0.7 ? "warning" : "error";

const OnnxTab: React.FC = () => {
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [result, setResult] = useState<Result | null>(null);
  const [loading, setLoading] = useState<Mode | false>(false);
  const [error, setError] = useState<string | null>(null);

  const handleFile = (f: File) => {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setFile(f);
    setPreviewUrl(URL.createObjectURL(f));
    setResult(null);
    setError(null);
  };

  const handleRun = async (mode: Mode) => {
    if (!file) return;
    setLoading(mode);
    setError(null);
    try {
      if (mode === "segm") {
        const data = await runOnnxSegm(file);
        setResult({ mode: "segm", data });
      } else {
        const data = await runOnnxSegmOCR(file);
        setResult({ mode: "segm-ocr", data });
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : "Request failed");
    } finally {
      setLoading(false);
    }
  };

  const annotatedImage =
    result?.mode === "segm"
      ? result.data.annotated_image
      : result?.mode === "segm-ocr"
      ? result.data.annotated_image
      : null;

  const count =
    result?.mode === "segm"
      ? result.data.count
      : result?.mode === "segm-ocr"
      ? result.data.count
      : null;

  const texts = result?.mode === "segm-ocr" ? result.data.results : null;

  return (
    <Box sx={{ display: "flex", flexDirection: "column", gap: 2 }}>
      {/* Header badge */}
      <Stack direction="row" spacing={1} alignItems="center">
        <Chip
          icon={<HubIcon />}
          label="ONNX Models"
          color="warning"
          variant="outlined"
          size="small"
        />
        <Chip label="TensorFlow Runtime" color="error" variant="outlined" size="small" />
      </Stack>

      <ImageUploadArea onFileSelected={handleFile} selectedFile={file} previewUrl={previewUrl} />

      <ButtonGroup variant="contained" disabled={!file || loading !== false} fullWidth>
        <Button
          color="warning"
          startIcon={
            loading === "segm" ? (
              <CircularProgress size={20} color="inherit" />
            ) : (
              <CropFreeIcon />
            )
          }
          onClick={() => handleRun("segm")}
        >
          {loading === "segm" ? "Detecting…" : "Detect Text"}
        </Button>
        <Button
          color="error"
          startIcon={
            loading === "segm-ocr" ? (
              <CircularProgress size={20} color="inherit" />
            ) : (
              <HubIcon />
            )
          }
          onClick={() => handleRun("segm-ocr")}
        >
          {loading === "segm-ocr" ? "Processing…" : "Detect + Recognize"}
        </Button>
      </ButtonGroup>

      {error && <Alert severity="error">{error}</Alert>}

      {result !== null && count === 0 && (
        <Alert severity="info">No text regions found.</Alert>
      )}

      {annotatedImage && count !== null && count > 0 && (
        <Grid container spacing={2}>
          {/* Annotated image */}
          <Grid item xs={12} md={texts ? 7 : 12}>
            <Stack direction="row" alignItems="center" spacing={1} mb={1}>
              <Typography variant="subtitle1" fontWeight={600}>
                Annotated Result
              </Typography>
              <Chip
                label={`${count} region${count !== 1 ? "s" : ""}`}
                color={result?.mode === "segm-ocr" ? "error" : "warning"}
                size="small"
              />
            </Stack>
            <Box
              component="img"
              src={`data:image/jpeg;base64,${annotatedImage}`}
              alt="ONNX result"
              sx={{
                maxWidth: "100%",
                borderRadius: 1,
                border: "1px solid",
                borderColor: "divider",
              }}
            />
          </Grid>

          {/* Recognition table — only shown for segm-ocr */}
          {texts && (
            <Grid item xs={12} md={5}>
              <Typography variant="subtitle1" fontWeight={600} mb={1}>
                Recognized Texts
              </Typography>
              <Paper variant="outlined">
                <Table size="small">
                  <TableHead>
                    <TableRow>
                      <TableCell width={40}>#</TableCell>
                      <TableCell>Text</TableCell>
                      <TableCell width={110} align="center">Confidence</TableCell>
                    </TableRow>
                  </TableHead>
                  <TableBody>
                    {texts.map((item, i) => (
                      <TableRow key={i} hover>
                        <TableCell>{i + 1}</TableCell>
                        <TableCell sx={{ fontFamily: "monospace", wordBreak: "break-word" }}>
                          {item.text || <em style={{ opacity: 0.4 }}>—</em>}
                        </TableCell>
                        <TableCell align="center">
                          <Chip
                            label={`${(item.confidence * 100).toFixed(1)}%`}
                            color={confidenceColor(item.confidence)}
                            size="small"
                          />
                        </TableCell>
                      </TableRow>
                    ))}
                  </TableBody>
                </Table>
              </Paper>
            </Grid>
          )}
        </Grid>
      )}
    </Box>
  );
};

export default OnnxTab;
