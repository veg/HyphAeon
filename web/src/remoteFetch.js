/**
 * CORS-Resilient 3-Tier Remote HTTPS Data Loader for Static Scientific Web Apps.
 *
 * Tier 1: Direct CORS-enabled fetch (`mode: 'cors', credentials: 'omit'`) after
 *         canonicalizing GitHub (blob|raw), Gist (raw|HTML API), GitLab, Zenodo,
 *         and HuggingFace URLs to their official CORS-enabled raw/API endpoints.
 * Tier 2: Strictly opt-in first-party CORS relay (`https://relay.slkp.info/?url={url}`
 *         or user-configured custom relay persisted in localStorage). Zero third-party
 *         public proxies.
 * Tier 3: Structured CORS failure diagnostics (`CorsBlockedError`) carrying origin,
 *         canonical URL, and shell-escaped curl command.
 */

export const DEFAULT_CORS_RELAY_URL = 'https://relay.slkp.info/?url={url}';
export const STORAGE_RELAY_OPTIN_KEY = 'hyphaeon_cors_relay_optin';
export const STORAGE_RELAY_URL_KEY = 'hyphaeon_cors_relay_url';

export class CorsBlockedError extends Error {
  constructor(message, { originalUrl, canonicalUrl, origin, relayAttempted = false, relayError = null } = {}) {
    super(message);
    this.name = 'CorsBlockedError';
    this.isCorsBlocked = true;
    this.originalUrl = originalUrl || canonicalUrl;
    this.canonicalUrl = canonicalUrl || originalUrl;
    this.origin = origin || '';
    this.relayAttempted = relayAttempted;
    this.relayError = relayError;
  }
}

export function isCorsOrNetworkError(err) {
  if (!err) return false;
  if (err.name === 'TypeError') return true;
  const msg = String(err.message || err);
  return /failed to fetch|networkerror|load failed|cors/i.test(msg);
}

export function getRelayOptIn() {
  try {
    return localStorage.getItem(STORAGE_RELAY_OPTIN_KEY) === 'true';
  } catch {
    return false;
  }
}

export function setRelayOptIn(enabled) {
  try {
    localStorage.setItem(STORAGE_RELAY_OPTIN_KEY, enabled ? 'true' : 'false');
  } catch {
    // ignore storage errors
  }
}

export function getRelayTemplate() {
  try {
    const custom = (localStorage.getItem(STORAGE_RELAY_URL_KEY) || '').trim();
    return custom || DEFAULT_CORS_RELAY_URL;
  } catch {
    return DEFAULT_CORS_RELAY_URL;
  }
}

export function setRelayTemplate(value) {
  const trimmed = (value || '').trim();
  try {
    if (!trimmed || trimmed === DEFAULT_CORS_RELAY_URL) {
      localStorage.removeItem(STORAGE_RELAY_URL_KEY);
    } else {
      localStorage.setItem(STORAGE_RELAY_URL_KEY, trimmed);
    }
  } catch {
    // ignore storage errors
  }
}

export function buildRelayRequestUrl(targetUrl, relayTemplate = getRelayTemplate()) {
  const tpl = (relayTemplate || DEFAULT_CORS_RELAY_URL).trim();
  const encoded = encodeURIComponent(targetUrl);
  if (tpl.includes('{url}')) {
    return tpl.replace(/\{url\}/g, encoded);
  }
  return `${tpl}${encoded}`;
}

export function relayHostLabel(relayTemplate = getRelayTemplate()) {
  try {
    const sample = buildRelayRequestUrl('https://example.org/data.fasta', relayTemplate);
    return new URL(sample).host;
  } catch {
    return 'relay.slkp.info';
  }
}

export function shellSingleQuoteEscape(str) {
  return `'${String(str).replace(/'/g, `'\\''`)}'`;
}

export function basenameFromUrl(urlStr, fallback = 'remote.fasta') {
  try {
    const u = new URL(urlStr);
    // Zenodo API endpoint /api/records/<id>/files/<name>/content
    const zen = u.pathname.match(/\/api\/records\/\d+\/files\/([^/]+)\/content$/);
    if (zen) return decodeURIComponent(zen[1]);
    // GitLab API endpoint /api/v4/projects/.../repository/files/<encodedPath>/raw
    const gl = u.pathname.match(/\/repository\/files\/([^/]+)\/raw$/);
    if (gl) {
      const fullPath = decodeURIComponent(gl[1]);
      return fullPath.split('/').filter(Boolean).pop() || fallback;
    }
    const seg = u.pathname.split('/').filter(Boolean).pop();
    return seg ? decodeURIComponent(seg) : fallback;
  } catch {
    return fallback;
  }
}

/**
 * Tier 1 URL canonicalization — rewrites known non-CORS/redirect web links
 * to their official CORS-enabled raw/API endpoints.
 * Async because HTML Gist pages (`gist.github.com/<owner>/<id>`) query api.github.com/gists/<id>.
 *
 * @param {string} rawInput
 * @returns {Promise<{url: string, rewrittenFrom: string|null, filename: string}>}
 */
export async function canonicalizeRemoteUrl(rawInput) {
  const trimmed = (rawInput || '').trim();
  if (!trimmed) throw new Error('URL is empty');

  const parsed = new URL(trimmed, typeof window !== 'undefined' ? window.location.href : undefined);
  if (parsed.protocol !== 'https:' && parsed.protocol !== 'http:') {
    throw new Error(`Unsupported URL protocol "${parsed.protocol}" (use https://)`);
  }
  if (parsed.username || parsed.password) {
    throw new Error('URLs with embedded credentials (username:password@) are not allowed');
  }

  let target = parsed.href;
  let rewrittenFrom = null;

  // 1. GitHub blob OR raw (note: /raw/ 302s without ACAO!) -> raw.githubusercontent.com
  if (parsed.hostname === 'github.com') {
    const m = parsed.pathname.match(/^\/([^/]+)\/([^/]+)\/(?:blob|raw)\/(.+)$/);
    if (m) {
      target = `https://raw.githubusercontent.com/${m[1]}/${m[2]}/${m[3]}`;
      rewrittenFrom = parsed.href;
    }
  }
  // 2. GitHub Gist raw (/raw or /raw/<path>) -> gist.githubusercontent.com
  else if (parsed.hostname === 'gist.github.com') {
    const rawMatch = parsed.pathname.match(/^\/([^/]+)\/([0-9a-fA-F]+)\/raw(\/.*)?$/);
    if (rawMatch) {
      target = `https://gist.githubusercontent.com/${rawMatch[1]}/${rawMatch[2]}/raw${rawMatch[3] || ''}`;
      rewrittenFrom = parsed.href;
    } else {
      // 3. GitHub Gist HTML page -> api.github.com/gists/<id> (ACAO: *) -> first file raw_url
      const pageMatch = parsed.pathname.match(/^\/(?:[^/]+\/)?([0-9a-fA-F]+)\/?$/);
      if (pageMatch) {
        const gistId = pageMatch[1];
        const apiResp = await fetch(`https://api.github.com/gists/${gistId}`, {
          mode: 'cors',
          credentials: 'omit'
        });
        if (!apiResp.ok) {
          throw new Error(`GitHub Gist API returned HTTP ${apiResp.status} ${apiResp.statusText || ''}`.trim());
        }
        const gistData = await apiResp.json();
        const files = Object.values(gistData?.files || {});
        const first = files.find((f) => f?.raw_url);
        if (!first) throw new Error(`No raw files found in Gist ${gistId}`);
        target = first.raw_url;
        rewrittenFrom = parsed.href;
      }
    }
  }
  // 4. GitLab blob/raw -> GitLab API v4 raw file endpoint
  else if (parsed.hostname === 'gitlab.com') {
    const m = parsed.pathname.match(/^\/(.+?)\/-\/(?:blob|raw)\/([^/]+)\/(.+)$/);
    if (m) {
      const projectPath = m[1];
      const ref = m[2];
      const filePath = m[3];
      target = `https://gitlab.com/api/v4/projects/${encodeURIComponent(projectPath)}/repository/files/${encodeURIComponent(filePath)}/raw?ref=${encodeURIComponent(ref)}`;
      rewrittenFrom = parsed.href;
    }
  }
  // 5. Zenodo web download (/record[s]/<id>/files/<name>) -> /api/records/<id>/files/<name>/content
  else if (parsed.hostname === 'zenodo.org' || parsed.hostname === 'www.zenodo.org') {
    const m = parsed.pathname.match(/^\/records?\/(\d+)\/files\/([^/]+)\/?$/);
    if (m) {
      target = `https://zenodo.org/api/records/${m[1]}/files/${m[2]}/content`;
      rewrittenFrom = parsed.href;
    }
  }
  // 6. HuggingFace blob -> resolve
  else if (parsed.hostname === 'huggingface.co') {
    const m = parsed.pathname.match(/^\/((?:datasets\/|spaces\/)?[^/]+\/[^/]+)\/blob\/(.+)$/);
    if (m) {
      target = `https://huggingface.co/${m[1]}/resolve/${m[2]}`;
      rewrittenFrom = parsed.href;
    }
  }

  return {
    url: target,
    rewrittenFrom,
    filename: basenameFromUrl(target)
  };
}

/**
 * Decode an ArrayBuffer payload to UTF-8 text, transparently gunzipping `.gz`
 * or gzip-magic (`0x1f 0x8b`) payloads via the browser DecompressionStream API.
 */
async function decodeBufferToText(buffer, filename = '') {
  const bytes = new Uint8Array(buffer);
  const isGzip =
    (bytes.length >= 2 && bytes[0] === 0x1f && bytes[1] === 0x8b) ||
    filename.toLowerCase().endsWith('.gz');

  if (isGzip && typeof DecompressionStream === 'function') {
    const ds = new DecompressionStream('gzip');
    const stream = new Blob([bytes]).stream().pipeThrough(ds);
    const outBuf = await new Response(stream).arrayBuffer();
    return { text: new TextDecoder('utf-8').decode(outBuf), bytes: outBuf.byteLength, gunzipped: true };
  }
  return { text: new TextDecoder('utf-8').decode(bytes), bytes: bytes.byteLength, gunzipped: false };
}

/**
 * Execute the 3-tier CORS-resilient remote fetch pipeline.
 *
 * @param {string} rawUrl
 * @param {{allowRelay?: boolean, relayTemplate?: string}} [options]
 * @returns {Promise<{text: string, buffer: ArrayBuffer, bytes: number, filename: string,
 *   canonicalUrl: string, rewrittenFrom: string|null, viaRelay: string|null, gunzipped: boolean}>}
 */
export async function fetchRemoteDataset(rawUrl, options = {}) {
  const allowRelay = Boolean(options.allowRelay);
  const relayTemplate = options.relayTemplate || getRelayTemplate();

  const { url: canonicalUrl, rewrittenFrom, filename } = await canonicalizeRemoteUrl(rawUrl);
  const targetOrigin = (() => {
    try { return new URL(canonicalUrl).origin; } catch { return canonicalUrl; }
  })();

  // ---- Tier 1: Direct CORS-enabled fetch (zero intermediary, 100% private) ----
  let directCorsErr = null;
  try {
    const resp = await fetch(canonicalUrl, { mode: 'cors', credentials: 'omit' });
    if (!resp.ok) {
      throw new Error(`HTTP ${resp.status} ${resp.statusText || ''}`.trim());
    }
    const buffer = await resp.arrayBuffer();
    const { text, bytes, gunzipped } = await decodeBufferToText(buffer, filename);
    return {
      text,
      buffer,
      bytes,
      filename: gunzipped ? filename.replace(/\.gz$/i, '') : filename,
      canonicalUrl,
      rewrittenFrom,
      viaRelay: null,
      gunzipped
    };
  } catch (err) {
    if (!isCorsOrNetworkError(err)) {
      // Surface HTTP 404/403/500 directly — never misclassify as CORS
      throw err;
    }
    directCorsErr = err;
  }

  // ---- Tier 2: Strictly opt-in first-party CORS relay ----
  if (!allowRelay) {
    throw new CorsBlockedError(
      `CORS Blocked by ${targetOrigin}`,
      { originalUrl: rawUrl.trim(), canonicalUrl, origin: targetOrigin, relayAttempted: false }
    );
  }

  const relayReqUrl = buildRelayRequestUrl(canonicalUrl, relayTemplate);
  const relayLabel = relayHostLabel(relayTemplate);
  try {
    const resp = await fetch(relayReqUrl, { mode: 'cors', credentials: 'omit' });
    if (!resp.ok) {
      throw new Error(`Relay ${relayLabel} returned HTTP ${resp.status} ${resp.statusText || ''}`.trim());
    }
    const buffer = await resp.arrayBuffer();
    const { text, bytes, gunzipped } = await decodeBufferToText(buffer, filename);
    return {
      text,
      buffer,
      bytes,
      filename: gunzipped ? filename.replace(/\.gz$/i, '') : filename,
      canonicalUrl,
      rewrittenFrom,
      viaRelay: relayLabel,
      gunzipped
    };
  } catch (relayErr) {
    throw new CorsBlockedError(
      `CORS Blocked by ${targetOrigin} (relay ${relayLabel} also failed: ${relayErr?.message || relayErr})`,
      {
        originalUrl: rawUrl.trim(),
        canonicalUrl,
        origin: targetOrigin,
        relayAttempted: true,
        relayError: relayErr?.message || String(relayErr)
      }
    );
  }
}
