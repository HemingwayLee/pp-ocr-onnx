import React, { useCallback, useRef, useState } from "react";
import { Box, Typography, Paper } from "@mui/material";
import CloudUploadIcon from "@mui/icons-material/CloudUpload";

interface Props {
  onFileSelected: (file: File) => void;
  selectedFile: File | null;
  previewUrl: string | null;
}

const ImageUploadArea: React.FC<Props> = ({ onFileSelected, selectedFile, previewUrl }) => {
  const inputRef = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);

  const handleFile = useCallback(
    (file: File) => {
      if (file.type.startsWith("image/")) onFileSelected(file);
    },
    [onFileSelected]
  );

  const onDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setDragging(false);
    const file = e.dataTransfer.files[0];
    if (file) handleFile(file);
  };

  const onDragOver = (e: React.DragEvent) => {
    e.preventDefault();
    setDragging(true);
  };

  const onDragLeave = () => setDragging(false);

  const onChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) handleFile(file);
    e.target.value = "";
  };

  return (
    <Paper
      variant="outlined"
      onDrop={onDrop}
      onDragOver={onDragOver}
      onDragLeave={onDragLeave}
      onClick={() => inputRef.current?.click()}
      sx={{
        p: 3,
        textAlign: "center",
        cursor: "pointer",
        border: "2px dashed",
        borderColor: dragging ? "primary.dark" : "primary.main",
        bgcolor: dragging ? "action.selected" : "background.paper",
        transition: "all 0.2s",
        "&:hover": { bgcolor: "action.hover" },
        borderRadius: 2,
      }}
    >
      <input
        ref={inputRef}
        type="file"
        accept="image/*"
        style={{ display: "none" }}
        onChange={onChange}
      />

      {previewUrl ? (
        <Box>
          <img
            src={previewUrl}
            alt="Selected"
            style={{ maxHeight: 260, maxWidth: "100%", objectFit: "contain", borderRadius: 8 }}
          />
          <Typography variant="caption" display="block" color="text.secondary" mt={1}>
            {selectedFile?.name} — click or drag to replace
          </Typography>
        </Box>
      ) : (
        <Box sx={{ py: 3 }}>
          <CloudUploadIcon sx={{ fontSize: 56, color: "primary.main", mb: 1 }} />
          <Typography variant="h6" gutterBottom>
            Drag &amp; drop an image here
          </Typography>
          <Typography variant="body2" color="text.secondary">
            or click to browse
          </Typography>
        </Box>
      )}
    </Paper>
  );
};

export default ImageUploadArea;
