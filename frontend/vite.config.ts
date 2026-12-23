import { defineConfig, loadEnv } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig(({ mode }) => {
  // Empty prefix: also read non-VITE_ vars and process env (set by docker-compose.dev.yml)
  const env = loadEnv(mode, ".", "");

  return {
    plugins: [react()],
    server: {
      port: 3333,
      // Bind-mounted files in Docker may not emit change events; poll instead
      watch: env.VITE_USE_POLLING === "true" ? { usePolling: true, interval: 300 } : undefined,
      proxy: {
        "/api": {
          target: env.VITE_PROXY_TARGET || "http://localhost:8123",
          changeOrigin: true,
        },
      },
    },
  };
});
