import axios from "axios";

const API_URL = "http://127.0.0.1:8000";

export interface PredictionResponse {
  message: string;
  filename: string;
  report_length: number;
  predictions: {
    atelectasis: number;
    cardiomegaly: number;
    consolidation: number;
    edema: number;
    pleural_effusion: number;
    pneumonia: number;
    pneumothorax: number;
  };
}

export async function predictChestXray(
  image: File,
  report: string
): Promise<PredictionResponse> {
  const formData = new FormData();

  formData.append("image", image);
  formData.append("report", report);

  const response = await axios.post<PredictionResponse>(
    `${API_URL}/predict`,
    formData
  );

  return response.data;
}