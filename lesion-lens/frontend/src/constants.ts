// Frontend constants (mirrors backend constants)

export const CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"] as const;

export const CLASS_NAMES: Record<string, string> = {
  akiec: "Actinic keratoses and intraepithelial carcinoma (Bowen's disease)",
  bcc: "Basal cell carcinoma",
  bkl: "Benign keratosis-like lesions",
  df: "Dermatofibroma",
  mel: "Melanoma",
  nv: "Melanocytic nevi",
  vasc: "Vascular lesions",
};

export const REVIEW_GROUP = ["mel", "bcc", "akiec"] as const;

export const DISCLAIMER = 
  "Educational and research prototype. Not a medical device. " +
  "Not a diagnosis. It cannot rule disease in or out. " +
  "See a qualified clinician about any lesion that changes, bleeds, itches or worries you.";

export const RISK_TIER_LABELS: Record<string, string> = {
  benign_appearing: "Benign-appearing pattern",
  dermatologist_review: "Requires dermatologist review",
  inconclusive: "Inconclusive — retake recommended",
};