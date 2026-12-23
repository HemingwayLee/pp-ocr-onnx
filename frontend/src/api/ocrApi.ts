export type Engine = "tensorflow" | "onnx";

export const ENGINE_NAMES: Record<Engine, string> = {
  tensorflow: "TensorFlow",
  onnx: "ONNX Runtime",
};

/** Four [x, y] corners, in pixels of the original image. */
export type Box = number[][];

export interface TextLine {
  box: Box;
  text: string;
  confidence: number;
}

export interface DetectResponse {
  count: number;
  boxes: Box[];
  elapsed_ms: number;
}

export interface ReadResponse {
  count: number;
  results: TextLine[];
  /** Lines that were found but were too unclear to read. */
  hidden_count: number;
  elapsed_ms: number;
}

export type EnginesResponse = Record<Engine, { available: boolean; lang: string | null }>;

const PREFIX: Record<Engine, string> = { tensorflow: "/api", onnx: "/api/onnx" };

/** An error whose message can be shown to the user as is. */
export class ApiError extends Error {}

function errorFor(res: Response): ApiError {
  if (res.status === 400) {
    return new ApiError("This image can't be opened. Try saving it as a PNG or JPEG.");
  }
  if (res.status === 413) return new ApiError("This image is too large.");
  if (res.status === 503) {
    return new ApiError("This engine isn't available. Choose the other one in Advanced.");
  }
  if (res.status === 502 || res.status === 504) {
    return new ApiError("The OCR server isn't responding. It may still be starting; try again shortly.");
  }
  return new ApiError(`Something went wrong on the OCR server (error ${res.status}).`);
}

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(url, init);
  } catch (e) {
    if (e instanceof DOMException && e.name === "AbortError") throw e;
    throw new ApiError("Can't reach the OCR server. Check that it's running, then try again.");
  }
  if (!res.ok) throw errorFor(res);
  return res.json() as Promise<T>;
}

function postImage<T>(url: string, file: File, signal: AbortSignal): Promise<T> {
  const body = new FormData();
  body.append("file", file);
  // The page draws the boxes itself, so skip the server-side annotated image
  return request<T>(`${url}?annotate=false`, { method: "POST", body, signal });
}

export const readText = (engine: Engine, file: File, signal: AbortSignal) =>
  postImage<ReadResponse>(`${PREFIX[engine]}/segm-ocr`, file, signal);

export const detectText = (engine: Engine, file: File, signal: AbortSignal) =>
  postImage<DetectResponse>(`${PREFIX[engine]}/segm`, file, signal);

export const getEngines = () => request<EnginesResponse>("/api/engines");
