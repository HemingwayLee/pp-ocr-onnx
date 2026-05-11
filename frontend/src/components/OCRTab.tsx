import React, { useState } from "react";
import {
  Box,
  Button,
  CircularProgress,
  Alert,
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableRow,
  Paper,
  Chip,
  Typography,
} from "@mui/material";
import TextFieldsIcon from "@mui/icons-material/TextFields";
import ImageUploadArea from "./ImageUploadArea";
import { runOCR, OCRText } from "../api/ocrApi";

const confidenceColor = (c: number): "success" | "warning" | "error" =>
  c >= 0.9 ? "success" : c >= 0.7 ? "warning" : "error";

const OCRTab: React.FC = () => {
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [results, setResults] = useState<OCRText[] | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleFile = (f: File) => {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setFile(f);
    setPreviewUrl(URL.createObjectURL(f));
    setResults(null);
    setError(null);
  };

  const handleRun = async () => {
    if (!file) return;
    setLoading(true);
    setError(null);
    try {
      const res = await runOCR(file);
      setResults(res.texts);
    } catch (e) {
      setError(e instanceof Error ? e.message : "OCR failed");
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
        startIcon={loading ? <CircularProgress size={20} color="inherit" /> : <TextFieldsIcon />}
        onClick={handleRun}
        disabled={!file || loading}
      >
        {loading ? "Recognizing…" : "Run OCR"}
      </Button>

      {error && <Alert severity="error">{error}</Alert>}

      {results !== null && (
        results.length === 0 ? (
          <Alert severity="info">No text found in the image.</Alert>
        ) : (
          <Paper variant="outlined">
            <Box sx={{ p: 2, borderBottom: 1, borderColor: "divider" }}>
              <Typography variant="subtitle1" fontWeight={600}>
                {results.length} text region{results.length !== 1 ? "s" : ""} recognized
              </Typography>
            </Box>
            <Table size="small">
              <TableHead>
                <TableRow>
                  <TableCell width={40}>#</TableCell>
                  <TableCell>Recognized Text</TableCell>
                  <TableCell width={110} align="center">Confidence</TableCell>
                </TableRow>
              </TableHead>
              <TableBody>
                {results.map((item, i) => (
                  <TableRow key={i} hover>
                    <TableCell>{i + 1}</TableCell>
                    <TableCell sx={{ fontFamily: "monospace" }}>{item.text}</TableCell>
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
        )
      )}
    </Box>
  );
};

export default OCRTab;
