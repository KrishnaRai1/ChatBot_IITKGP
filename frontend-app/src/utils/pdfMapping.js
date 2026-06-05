/**
 * PDF Mapping Configuration
 * Maps source collection names and display names to their corresponding PDF files
 */

const PDF_MAPPING = {
  // UG Regulations
  "regulation_UG_corrected": "/data/regulation_UG_corrected.pdf",
  "regulation_UG_corrected__20260310": "/data/regulation_UG_corrected.pdf",
  "UG Regulations": "/data/regulation_UG_corrected.pdf",

  // M.Tech regulations
  "mtech": "/data/mtech_mcp.pdf",
  "mtech_mcp": "/data/mtech_mcp.pdf",
  "M Tech Regulations": "/data/mtech_mcp.pdf",
  "Mtech Regulations": "/data/mtech_mcp.pdf",

  // MS regulations
  "ms": "/data/msrules.pdf",
  "msrules": "/data/msrules.pdf",
  "Ms Regulations": "/data/msrules.pdf",

  // M.Sc regulations
  "msc": "/data/mmstrules.pdf",
  "mmstrules": "/data/mmstrules.pdf",
  "Msc Regulations": "/data/mmstrules.pdf",

  // Data Science regulations
  "dsc": "/data/dscrules.pdf",
  "dscrules": "/data/dscrules.pdf",
  "Dsc Regulations": "/data/dscrules.pdf",

  // MBA regulations
  "mbm": "/data/mbmrules.pdf",
  "mbmrules": "/data/mbmrules.pdf",
  "Mbm Regulations": "/data/mbmrules.pdf",

  // PG Diploma
  "pgdiploma": "/data/pgdiploma.pdf",
  "Pgdiploma Regulations": "/data/pgdiploma.pdf",

  // PhD regulations
  "phd": "/data/phdrules_revised.pdf",
  "phdrules_revised": "/data/phdrules_revised.pdf",
  "Phd Regulations": "/data/phdrules_revised.pdf",
};

/**
 * Get the PDF URL for a given source collection or display name
 * @param {string} collectionName - The collection name from the backend
 * @param {string} displayName - The display name of the source
 * @returns {string|null} The PDF URL if found, null otherwise
 */
export function getPdfUrl(collectionName, displayName) {
  // Try exact match with collection name first
  if (collectionName && PDF_MAPPING[collectionName]) {
    return PDF_MAPPING[collectionName];
  }

  // Try with collection name prefix (e.g., "regulation_UG_corrected__20260310" -> "regulation_UG_corrected")
  if (collectionName) {
    const baseCollectionName = collectionName.split("__")[0];
    if (PDF_MAPPING[baseCollectionName]) {
      return PDF_MAPPING[baseCollectionName];
    }
  }

  // Try exact match with display name
  if (displayName && PDF_MAPPING[displayName]) {
    return PDF_MAPPING[displayName];
  }

  // Try normalized display name (lowercase with underscores)
  if (displayName) {
    const normalized = displayName.toLowerCase().replace(/\s+/g, "_");
    if (PDF_MAPPING[normalized]) {
      return PDF_MAPPING[normalized];
    }
  }

  // Try to extract key from display name (e.g., "UG Regulations" -> "ug")
  if (displayName) {
    const parts = displayName.toLowerCase().split(/\s+/);
    for (const part of parts) {
      if (PDF_MAPPING[part]) {
        return PDF_MAPPING[part];
      }
    }
  }

  return null;
}

/**
 * Check if a source has a corresponding PDF
 * @param {string} collectionName - The collection name from the backend
 * @param {string} displayName - The display name of the source
 * @returns {boolean} True if a PDF exists for this source
 */
export function hasPdf(collectionName, displayName) {
  return getPdfUrl(collectionName, displayName) !== null;
}
