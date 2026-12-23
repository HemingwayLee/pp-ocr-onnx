import {
  AppBar,
  Container,
  CssBaseline,
  ThemeProvider,
  Toolbar,
  Typography,
  createTheme,
} from "@mui/material";
import DocumentScannerIcon from "@mui/icons-material/DocumentScanner";
import Workspace from "./components/Workspace";

const theme = createTheme({
  palette: {
    primary: { main: "#1565c0" },
    background: { default: "#f4f6f8" },
  },
  shape: { borderRadius: 10 },
  components: {
    MuiButton: { styleOverrides: { root: { textTransform: "none" } } },
    MuiToggleButton: { styleOverrides: { root: { textTransform: "none" } } },
  },
});

export default function App() {
  return (
    <ThemeProvider theme={theme}>
      <CssBaseline />
      <AppBar position="static" elevation={1}>
        <Toolbar>
          <DocumentScannerIcon sx={{ mr: 1.5 }} />
          <Typography variant="h6" component="h1" fontWeight={700}>
            PP-OCR Demo
          </Typography>
        </Toolbar>
      </AppBar>
      <Container component="main" maxWidth="xl" sx={{ mt: 3, mb: 6 }}>
        <Workspace />
      </Container>
    </ThemeProvider>
  );
}
