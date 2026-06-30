import React, { useState } from "react";
import {
  AppBar,
  Toolbar,
  Typography,
  Container,
  Tabs,
  Tab,
  Box,
  CssBaseline,
  ThemeProvider,
  createTheme,
} from "@mui/material";
import DocumentScannerIcon from "@mui/icons-material/DocumentScanner";
import OCRTab from "./components/OCRTab";
import SegmTab from "./components/SegmTab";
import SegmOCRTab from "./components/SegmOCRTab";
import OnnxTab from "./components/OnnxTab";

const theme = createTheme({
  palette: {
    primary: { main: "#1565c0" },
    secondary: { main: "#6a1b9a" },
    background: { default: "#f4f6f8" },
  },
  shape: { borderRadius: 10 },
});

interface TabPanelProps {
  children: React.ReactNode;
  value: number;
  index: number;
}

function TabPanel({ children, value, index }: TabPanelProps) {
  return (
    <Box role="tabpanel" hidden={value !== index} sx={{ pt: 3 }}>
      {value === index && children}
    </Box>
  );
}

export default function App() {
  const [tab, setTab] = useState(0);

  return (
    <ThemeProvider theme={theme}>
      <CssBaseline />
      <AppBar position="static" elevation={1}>
        <Toolbar>
          <DocumentScannerIcon sx={{ mr: 1.5 }} />
          <Typography variant="h6" component="div" fontWeight={700} letterSpacing={0.5}>
            PaddleOCR Demo
          </Typography>
        </Toolbar>
      </AppBar>

      <Container maxWidth="lg" sx={{ mt: 4, mb: 6 }}>
        <Box sx={{ borderBottom: 1, borderColor: "divider" }}>
          <Tabs
            value={tab}
            onChange={(_, v: number) => setTab(v)}
            textColor="primary"
            indicatorColor="primary"
          >
            <Tab label="Text Recognition (OCR)" />
            <Tab label="Text Detection (Segm)" />
            <Tab label="Detection + Recognition" />
            <Tab label="ONNX / TensorFlow" />
          </Tabs>
        </Box>

        <TabPanel value={tab} index={0}>
          <OCRTab />
        </TabPanel>
        <TabPanel value={tab} index={1}>
          <SegmTab />
        </TabPanel>
        <TabPanel value={tab} index={2}>
          <SegmOCRTab />
        </TabPanel>
        <TabPanel value={tab} index={3}>
          <OnnxTab />
        </TabPanel>
      </Container>
    </ThemeProvider>
  );
}
