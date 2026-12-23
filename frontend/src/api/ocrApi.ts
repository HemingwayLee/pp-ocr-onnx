const BASE = "/api";

export interface OCRText {
  text: string;
  confidence: number;
}

export interface OCRResponse {
  texts: OCRText[];
}

export interface SegmResponse {
  count: number;
  boxes: number[][][];
  annotated_image: string;
}

export interface SegmOCRItem {
  box: number[][];
  text: string;
  confidence: number;
}

export interface SegmOCRResponse {
  count: number;
  results: SegmOCRItem[];
  annotated_image: string;
}

async function postImage<T>(endpoint: string, file: File): Promise<T> {
  const form = new FormData();
  form.append("file", file);
  const res = await fetch(`${BASE}${endpoint}`, { method: "POST", body: form });
  if (!res.ok) {
    const body = await res.text();
    throw new Error(body || `HTTP ${res.status}`);
  }
  return res.json() as Promise<T>;
}

export const runOCR = (file: File) => postImage<OCRResponse>("/ocr", file);
export const runSegm = (file: File) => postImage<SegmResponse>("/segm", file);
export const runSegmOCR = (file: File) => postImage<SegmOCRResponse>("/segm-ocr", file);

// ONNX Runtime endpoints (the ones above use TensorFlow)
export const runOnnxSegm = (file: File) => postImage<SegmResponse>("/onnx/segm", file);
export const runOnnxSegmOCR = (file: File) => postImage<SegmOCRResponse>("/onnx/segm-ocr", file);
