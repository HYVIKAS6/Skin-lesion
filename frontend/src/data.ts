export const classes: Record<string, string> = {
  akiec: "Actinic keratoses and intraepithelial carcinoma", bcc: "Basal cell carcinoma",
  bkl: "Benign keratosis-like lesions", df: "Dermatofibroma", mel: "Melanoma",
  nv: "Melanocytic nevi", vasc: "Vascular lesions",
};
export const percent = (value: number) => new Intl.NumberFormat(undefined, {style: "percent", maximumFractionDigits: 2}).format(value);
export interface Prediction {
  class_code: string; confidence_raw: number; confidence_calibrated: number;
  probabilities: Record<string, number>; heatmap_png: string; model_version: string;
  inference_ms: number; grad_cam_has_positive_signal: boolean;
}
export interface Demos {samples: string[]; attribution?: string; selected_from?: string}
export async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch(path, options);
  let payload;
  try { payload = await response.json(); } catch { throw new Error("The service returned an unreadable response."); }
  if (!response.ok) throw new Error(typeof payload.detail === "string" ? payload.detail : "The service could not complete this request.");
  return payload;
}
export const message = (error: unknown) => error instanceof Error ? error.message : "Unable to reach the research service.";
