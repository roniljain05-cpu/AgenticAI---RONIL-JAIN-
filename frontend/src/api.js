import axios from "axios";

const configuredApiUrl = import.meta.env.VITE_API_URL?.trim();
const apiUrl = configuredApiUrl
  ? (/^https?:\/\//i.test(configuredApiUrl) ? configuredApiUrl : `https://${configuredApiUrl}`)
  : "http://localhost:8000";

export const API_BASE_URL = apiUrl.replace(/\/$/, "");

const api = axios.create({
  baseURL: API_BASE_URL,
});

export default api;
