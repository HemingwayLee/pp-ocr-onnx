import React, { useState } from "react";
import {
  Box,
  Button,
  CircularProgress,
  Alert,
  Typography,
  Stack,
  Chip,
} from "@mui/material";
import CropFreeIcon from "@mui/icons-material/CropFree";
import ImageUploadArea from "./ImageUploadArea";
import { runSegm, SegmResponse } from "../api/ocrApi";

const SegmTab: React.FC = () => {
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [result, setResult] = useState<SegmResponse | null>(null);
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
      const res = await runSegm(file);
      setResult(res);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Detection failed");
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
        startIcon={loading ? <CircularProgress size={20} color="inherit" /> : <CropFreeIcon />}
        onClick={handleRun}
        disabled={!file || loading}
      >
        {loading ? "Detecting…" : "Run Detection"}
      </Button>

      {error && <Alert severity="error">{error}</Alert>}

      {result !== null && (
        result.count === 0 ? (
          <Alert severity="info">No text regions detected.</Alert>
        ) : (
          <Box>
            <Stack direction="row" alignItems="center" spacing={1} mb={1}>
              <Typography variant="subtitle1" fontWeight={600}>
                Annotated Result
              </Typography>
              <Chip label={`${result.count} region${result.count !== 1 ? "s" : ""} detected`} color="primary" size="small" />
            </Stack>
            <Box
              component="img"
              src={`data:image/jpeg;base64,${result.annotated_image}`}
              alt="Detection result"
              sx={{ maxWidth: "100%", borderRadius: 1, border: "1px solid", borderColor: "divider" }}
            />
          </Box>
        )
      )}
    </Box>
  );
};

export default SegmTab;
