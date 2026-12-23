import { Box, Button, ButtonBase, Typography } from "@mui/material";
import CloudUploadIcon from "@mui/icons-material/CloudUpload";

interface Props {
  dragging: boolean;
  language: string | null;
  onBrowse: () => void;
  onSample: () => void;
}

/** Empty state. Dropping and pasting are handled by Workspace, page-wide. */
export default function ImageUploadArea({ dragging, language, onBrowse, onSample }: Props) {
  return (
    <Box sx={{ maxWidth: 760, mx: "auto", mt: { xs: 2, md: 6 }, textAlign: "center" }}>
      <ButtonBase
        onClick={onBrowse}
        focusRipple
        sx={{
          display: "block",
          width: "100%",
          px: 3,
          py: 7,
          border: "2px dashed",
          borderColor: "primary.main",
          borderRadius: 2,
          bgcolor: dragging ? "action.selected" : "background.paper",
          "&:hover": { bgcolor: "action.hover" },
          "&.Mui-focusVisible": { outline: "3px solid", outlineColor: "primary.light" },
        }}
      >
        <CloudUploadIcon sx={{ fontSize: 56, color: "primary.main", mb: 1 }} />
        <Typography variant="h6" component="span" display="block">
          Choose an image to read
        </Typography>
        <Typography variant="body2" component="span" display="block" color="text.secondary">
          You can also drop one here, or paste a screenshot
        </Typography>
      </ButtonBase>
      <Box sx={{ mt: 2 }}>
        {language && (
          <Typography variant="body2" color="text.secondary" gutterBottom>
            Set up to read {language} text.
          </Typography>
        )}
        <Button onClick={onSample}>Try a sample image</Button>
      </Box>
    </Box>
  );
}
