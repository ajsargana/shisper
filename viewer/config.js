// Derive the API host from whatever host the viewer itself was loaded from,
// rather than hardcoding localhost — otherwise a browser on a different
// machine tries to reach its own localhost:8001, not the server's.
window.API_BASE_URL = window.API_BASE_URL || `${window.location.protocol}//${window.location.hostname}:8001`;
window.DEFAULT_AOI_CODE = "badsawat_lake";
window.DEFAULT_CORRIDOR_CODE = "thakot_dasu_kkh";
