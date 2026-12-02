// constants/errors.ts
export type ErrorCode =
  | "UNSUPPORTED_FORMAT"
  | "CORRUPT_FILE"
  | "FILE_TOO_LARGE"
  | "DURATION_TOO_SHORT"
  | "SILENT_AUDIO"
  | "NETWORK_ERROR"
  | "UNKNOWN_ERROR";

export interface ErrorInfo {
  title: string; // short heading, e.g. "Corrupt file"
  message: string; // what went wrong
  action: string; // what the user should do next
}

// Validation limits: one place for the numbers.
// Must match backend/utils/validation.py (MAX_SIZE) and config.py (DURATION).
export const LIMITS = {
  extension: ".wav",
  maxSizeMb: 10,
  durationS: 10, // minimum length, and how much of the start is classified
} as const;

export const ERRORS: Record<ErrorCode, ErrorInfo> = {
  UNSUPPORTED_FORMAT: {
    title: "Unsupported format",
    message: "The file is not a WAV recording.",
    action: "Convert the recording to WAV, then upload it again.",
  },
  CORRUPT_FILE: {
    title: "Corrupt file",
    message: "The WAV file is damaged or incomplete, so it could not be read.",
    action: "Make sure the file plays from start to end, then upload it again.",
  },
  FILE_TOO_LARGE: {
    title: "File too large",
    message: `The file is larger than the ${LIMITS.maxSizeMb} MB limit.`,
    action: `Trim the recording (only the first ${LIMITS.durationS} seconds are used), then upload it again.`,
  },
  DURATION_TOO_SHORT: {
    title: "Duration too short",
    message: `The recording is shorter than ${LIMITS.durationS} seconds.`,
    action: `Upload a recording of at least ${LIMITS.durationS} seconds.`,
  },
  SILENT_AUDIO: {
    title: "Only silence",
    message: `No sound was detected in the first ${LIMITS.durationS} seconds of the file.`,
    action: "Make sure the music can be heard in that part of the recording.",
  },
  NETWORK_ERROR: {
    title: "Could not connect",
    message: "The request did not reach the server.",
    action: "Make sure the backend is running, then try again.",
  },
  UNKNOWN_ERROR: {
    title: "Something went wrong",
    message: "The file could not be processed.",
    action: "Try again in a moment.",
  },
};

export function isErrorCode(value: unknown): value is ErrorCode {
  return typeof value === "string" && Object.hasOwn(ERRORS, value);
}

// Always returns something displayable, even for unexpected codes
export function getError(code: unknown): ErrorInfo {
  return isErrorCode(code) ? ERRORS[code] : ERRORS.UNKNOWN_ERROR;
}
