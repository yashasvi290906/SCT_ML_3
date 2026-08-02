import axios, { type AxiosInstance, type AxiosError, type InternalAxiosRequestConfig } from "axios";
import type { ApiErrorBodyV1 } from "@/types/v1";

const BASE_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";
const TIMEOUT = 30_000;
const MAX_RETRIES = 2;
const RETRY_DELAY_MS = 500;

export type ApiErrorCode =
  | "validation_error"
  | "invalid_image"
  | "file_too_large"
  | "batch_too_large"
  | "bad_request"
  | "rate_limited"
  | "url_fetch_failed"
  | "model_unavailable"
  | "not_found"
  | "network"
  | "timeout"
  | "cancelled"
  | "unknown";

export class ApiError extends Error {
  constructor(
    message: string,
    public status: number | undefined,
    public data: unknown,
    public code: ApiErrorCode = "unknown",
  ) {
    super(message);
    this.name = "ApiError";
  }
}

export function isApiError(error: unknown): error is ApiError {
  return error instanceof ApiError;
}

/** Extract a stable error code from any thrown error. */
export function errorCode(error: unknown): ApiErrorCode {
  if (isApiError(error)) return error.code;
  if (axios.isCancel(error)) return "cancelled";
  return "network";
}

function parseErrorPayload(data: unknown): { message: string; code: ApiErrorCode } {
  const v1 = data as ApiErrorBodyV1 | undefined;
  if (v1?.error?.code && v1?.error?.message) {
    return { message: v1.error.message, code: mapCode(v1.error.code) };
  }
  const legacy = data as { detail?: string | { msg?: string }[] } | undefined;
  if (typeof legacy?.detail === "string" && legacy.detail) {
    return { message: legacy.detail, code: "validation_error" };
  }
  if (Array.isArray(legacy?.detail)) {
    const first = legacy.detail[0];
    const msg = typeof first === "object" && first ? (first as { msg?: string }).msg : undefined;
    return { message: msg ?? "Invalid request parameters", code: "validation_error" };
  }
  return { message: "An unexpected error occurred", code: "unknown" };
}

function mapCode(code: string): ApiErrorCode {
  const known: ApiErrorCode[] = [
    "validation_error",
    "invalid_image",
    "file_too_large",
    "batch_too_large",
    "bad_request",
    "rate_limited",
    "url_fetch_failed",
    "model_unavailable",
    "not_found",
  ];
  return known.includes(code as ApiErrorCode) ? (code as ApiErrorCode) : "unknown";
}

function toApiError(error: AxiosError): ApiError {
  if (axios.isCancel(error)) {
    return new ApiError("Request cancelled", undefined, undefined, "cancelled");
  }
  if (error.code === "ECONNABORTED") {
    return new ApiError(
      "The server took too long to respond. Please try again.",
      undefined,
      undefined,
      "timeout",
    );
  }
  if (error.response) {
    const { message, code } = parseErrorPayload(error.response.data);
    return new ApiError(message, error.response.status, error.response.data, code);
  }
  return new ApiError(
    "Unable to reach the backend. Check your connection and try again.",
    undefined,
    undefined,
    "network",
  );
}

interface RetryableConfig extends InternalAxiosRequestConfig {
  _retryCount?: number;
}

function isRetryable(status: number | undefined, method?: string): boolean {
  const idempotent = method === "GET" || method === "HEAD" || method === "OPTIONS";
  return idempotent && (status === undefined || status >= 500 || status === 429);
}

function createClient(): AxiosInstance {
  const client = axios.create({
    baseURL: BASE_URL,
    timeout: TIMEOUT,
    headers: { "Content-Type": "application/json", Accept: "application/json" },
  });

  client.interceptors.request.use(
    (config) => {
      const token = typeof window !== "undefined" ? localStorage.getItem("auth_token") : null;
      if (token) {
        config.headers.Authorization = `Bearer ${token}`;
      }
      return config;
    },
    (error) => Promise.reject(error),
  );

  client.interceptors.response.use(
    (response) => response,
    async (error: AxiosError) => {
      const config = error.config as RetryableConfig | undefined;
      const retryCount = config?._retryCount ?? 0;
      if (
        config &&
        retryCount < MAX_RETRIES &&
        isRetryable(error.response?.status, config.method) &&
        !error.config?.signal?.aborted
      ) {
        config._retryCount = retryCount + 1;
        await new Promise((resolve) => setTimeout(resolve, RETRY_DELAY_MS * 2 ** retryCount));
        return client(config);
      }
      return Promise.reject(toApiError(error));
    },
  );

  return client;
}

export const apiClient = createClient();
