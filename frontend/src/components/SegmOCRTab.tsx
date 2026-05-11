import React, { useState } from "react";
import {
  Box,
  Button,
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
import DocumentScannerIcon from "@mui/icons-material/DocumentScanner";
import ImageUploadArea from "./ImageUploadArea";
import { runSegmOCR, SegmOCRResponse } from "../api/ocrApi";

const confidenceColor = (c: number): "success" | "warning" | "error" =>
  c >= 0.9 ? "success" : c >= 0.7 ? "warning" : "error";

const SegmOCRTab: React.FC = () => {
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [result, setResult] = useState<SegmOCRResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleFile = (f: File) => {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setFile(f);
    setPreviewUrl(URL.createObjectURL(f));
    setResult(null);
    setError(null);
  };

  const handleRun = async () => {
    if (!file) return;
    setLoading(true);
    setError(null);
    try {
      const res = await runSegmOCR(file);
      setResult(res);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Segm+OCR failed");
    } finally {
      setLoading(false);
    }
  };

  return (
    <Box sx={{ display: "flex", flexDirection: "column", gap: 2 }}>
      <ImageUploadArea onFileSelected={handleFile} selectedFile={file} previewUrl={previewUrl} />

      <Button
        variant="contained"
        size="large"
        color="secondary"
        startIcon={loading ? <CircularProgress size={20} color="inherit" /> : <DocumentScannerIcon />}
        onClick={handleRun}
        disabled={!file || loading}
      >
        {loading ? "Processing…" : "Run Detection + OCR"}
      </Button>

      {error && <Alert severity="error">{error}</Alert>}

      {result !== null && (
        result.count === 0 ? (
          <Alert severity="info">No text found in the image.</Alert>
        ) : (
          <Grid container spacing={2}>
            {/* Annotated image */}
            <Grid item xs={12} md={7}>
              <Stack direction="row" alignItems="center" spacing={1} mb={1}>
                <Typography variant="subtitle1" fontWeight={600}>
                  Annotated Result
                </Typography>
                <Chip
                  label={`${result.count} region${result.count !== 1 ? "s" : ""}`}
                  color="secondary"
                  size="small"
                />
              </Stack>
              <Box
                component="img"
                src={`data:image/jpeg;base64,${result.annotated_image}`}
                alt="Segm+OCR result"
                sx={{
                  maxWidth: "100%",
                  borderRadius: 1,
                  border: "1px solid",
                  borderColor: "divider",
                }}
              />
            </Grid>

            {/* Text table */}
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
                    {result.results.map((item, i) => (
                      <TableRow key={i} hover>
                        <TableCell>{i + 1}</TableCell>
                        <TableCell sx={{ fontFamily: "monospace", wordBreak: "break-word" }}>
                          {item.text}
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
          </Grid>
        )
      )}
    </Box>
  );
};

export default SegmOCRTab;
