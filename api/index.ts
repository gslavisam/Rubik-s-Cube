import express from 'express';
import { GoogleGenAI, Type, ThinkingLevel } from '@google/genai';

export type ProviderId = 'gemini' | 'anthropic' | 'groq' | 'openrouter';
export type RequestedProvider = 'auto' | ProviderId;

const PROVIDER_ORDER: readonly ProviderId[] = ['gemini', 'anthropic', 'groq', 'openrouter'];
const VALID_COLORS = new Set(['W', 'Y', 'G', 'B', 'R', 'O']);
const VALID_FACES = new Set(['U', 'D', 'F', 'B', 'R', 'L']);
const DATA_URL_REGEX = /^data:(image\/(?:png|jpeg|jpg|webp));base64,([A-Za-z0-9+/=]+)$/i;

const ENDPOINTS: Record<'groq' | 'openrouter', string> = {
  groq: 'https://api.groq.com/openai/v1/chat/completions',
  openrouter: 'https://openrouter.ai/api/v1/chat/completions',
};
const ANTHROPIC_ENDPOINT = 'https://api.anthropic.com/v1/messages';

const PROVIDER_LABELS: Record<ProviderId, string> = {
  gemini: 'Gemini',
  anthropic: 'Anthropic',
  groq: 'Groq',
  openrouter: 'OpenRouter',
};

export interface UploadedCubeImage {
  slot: string;
  dataUrl: string;
  faces: string[];
}

export interface ProviderStatus {
  id: ProviderId;
  label: string;
  model: string;
  configured: boolean;
  visionWarning?: string;
}

function cleanEnv(name: string): string {
  const raw = process.env[name];
  if (typeof raw !== 'string') return '';
  let val = raw.trim();
  if (
    val.length >= 2 &&
    ((val.startsWith('"') && val.endsWith('"')) || (val.startsWith("'") && val.endsWith("'")))
  ) {
    val = val.slice(1, -1).trim();
  }
  return val;
}

function getApiKey(provider: ProviderId): string {
  if (provider === 'gemini') return cleanEnv('GEMINI_API_KEY');
  if (provider === 'anthropic') return cleanEnv('ANTHROPIC_API_KEY');
  if (provider === 'groq') return cleanEnv('GROQ_API_KEY');
  return cleanEnv('OPENROUTER_API_KEY');
}

function getDefaultModel(provider: ProviderId): string {
  if (provider === 'gemini') {
    return cleanEnv('GEMINI_MODEL') || 'gemini-4-hydrogen';
  }
  if (provider === 'anthropic') {
    return cleanEnv('ANTHROPIC_MODEL') || 'claude-sonnet-5-5';
  }
  if (provider === 'groq') {
    return cleanEnv('GROQ_MODEL') || 'meta-llama/llama-4-scout-17b-16e-instruct';
  }
  return cleanEnv('OPENROUTER_MODEL') || 'google/gemini-2.5-flash';
}

function getVisionWarning(provider: ProviderId, model: string): string | undefined {
  if (
    provider === 'groq' &&
    /gpt-oss|llama-3\.[13]|mixtral|gemma2|deepseek/i.test(model) &&
    !/vision/i.test(model)
  ) {
    return 'Izabrani GROQ_MODEL je tekstualni i ne podržava slike (koristi meta-llama/llama-4-scout-17b-16e-instruct).';
  }
  if (provider === 'openrouter' && /llama-3\.3-70b-instruct/i.test(model) && !/vision/i.test(model)) {
    return 'Izabrani OPENROUTER_MODEL je tekstualni i ne podržava slike (koristi google/gemini-2.5-flash).';
  }
  return undefined;
}

function getDefaultProviderSetting(): RequestedProvider {
  const raw = (cleanEnv('AI_PROVIDER') || 'auto').toLowerCase();
  if (raw === 'gemini' || raw === 'anthropic' || raw === 'groq' || raw === 'openrouter') return raw;
  return 'auto';
}

export function getProvidersStatus(): {
  defaultProvider: RequestedProvider;
  providers: ProviderStatus[];
} {
  return {
    defaultProvider: getDefaultProviderSetting(),
    providers: PROVIDER_ORDER.map((id) => {
      const model = getDefaultModel(id);
      const visionWarning = getVisionWarning(id, model);
      return {
        id,
        label: PROVIDER_LABELS[id],
        model,
        configured: Boolean(getApiKey(id)),
        ...(visionWarning ? { visionWarning } : {}),
      };
    }),
  };
}

function parseDataUrl(dataUrl: string): { mimeType: string; data: string } | null {
  if (typeof dataUrl !== 'string' || dataUrl.length > 15_000_000) return null;
  const match = DATA_URL_REGEX.exec(dataUrl.trim());
  if (!match) return null;
  const mime = match[1].toLowerCase() === 'image/jpg' ? 'image/jpeg' : match[1].toLowerCase();
  return { mimeType: mime, data: match[2] };
}

function buildFacePrompt(slot: string, faces: string[]): string {
  const faceList = faces.join(', ');
  if (faces.length === 3 && faces[0] === 'U' && faces[1] === 'F' && faces[2] === 'R') {
    return [
      `This image (${slot}) shows 3 faces of a 3x3x3 Rubik's Cube from an isometric top-front-right angle:`,
      '- U (Top face): row-major order top-to-bottom (back edge to front edge), left-to-right (L side to R side). Row 2 (indices 6,7,8) touches the top edge of F; Col 2 (indices 2,5,8) touches the top edge of R.',
      '- F (Front-left face in image): row-major order top-to-bottom (touching U at row 0), left-to-right (touching R at col 2).',
      '- R (Front-right face in image): row-major order top-to-bottom (touching U at row 0), left-to-right (touching F at col 0, toward back at col 2).',
      `Return ONLY valid JSON matching {"faces": {${faces.map((f) => `"${f}": ["W", ...]`).join(', ')}}, "notes": "..."} where each face array has exactly 9 single-letter color codes from ["W","Y","G","B","R","O"] (W=White, Y=Yellow, G=Green, B=Blue, R=Red, O=Orange).`,
    ].join('\n');
  }

  if (faces.length === 3 && faces[0] === 'D' && faces[1] === 'B' && faces[2] === 'L') {
    return [
      `This image (${slot}) shows the remaining 3 faces of the same 3x3x3 Rubik's Cube (D=Bottom, B=Back, L=Left):`,
      '- Look carefully at which face is on top vs front-left vs front-right in this photo.',
      '- Return each face in its standard 3x3 row-major orientation (9 stickers, indices 0..8):',
      '  * D (Bottom face when viewed directly): row 0 touches F, row 2 touches B, col 0 touches L, col 2 touches R.',
      '  * B (Back face when viewed directly from behind): row 0 touches U, row 2 touches D, col 0 touches R, col 2 touches L.',
      '  * L (Left face when viewed directly from the left): row 0 touches U, row 2 touches D, col 0 touches B, col 2 touches F.',
      `Return ONLY valid JSON matching {"faces": {${faces.map((f) => `"${f}": ["W", ...]`).join(', ')}}, "notes": "..."} where each face array has exactly 9 single-letter color codes from ["W","Y","G","B","R","O"] (W=White, Y=Yellow, G=Green, B=Blue, R=Red, O=Orange).`,
    ].join('\n');
  }

  return [
    `This image (${slot}) shows faces [${faceList}] of a 3x3x3 Rubik's Cube.`,
    'For each requested face, read its 3x3 grid in row-major order (9 stickers, top-to-bottom, left-to-right) using codes ["W","Y","G","B","R","O"] (W=White, Y=Yellow, G=Green, B=Blue, R=Red, O=Orange).',
    `Return ONLY valid JSON matching {"faces": {${faces.map((f) => `"${f}": ["W", ...]`).join(', ')}}, "notes": "..."}.`,
  ].join('\n');
}

const SYSTEM_PROMPT =
  "You are a precision Rubik's cube computer vision parser. Carefully distinguish Orange (O) vs Red (R), White (W) vs Yellow (Y), and Green (G) vs Blue (B) accounting for shadows and reflections. Always output strict JSON with exactly 9 single-letter codes per requested face.";

function extractJsonObject(raw: string): { faces?: Record<string, unknown[]>; notes?: string } {
  let cleaned = raw.trim();
  const fenceMatch = /^```(?:json)?\s*([\s\S]*?)\s*```$/i.exec(cleaned);
  if (fenceMatch) cleaned = fenceMatch[1].trim();
  const firstBrace = cleaned.indexOf('{');
  const lastBrace = cleaned.lastIndexOf('}');
  if (firstBrace !== -1 && lastBrace > firstBrace) {
    cleaned = cleaned.slice(firstBrace, lastBrace + 1);
  }
  return JSON.parse(cleaned) as { faces?: Record<string, unknown[]>; notes?: string };
}

function normalizeFaceGrid(raw: unknown): unknown[] | null {
  if (Array.isArray(raw)) {
    const flat = raw.some((item) => Array.isArray(item)) ? raw.flat() : raw;
    return flat;
  }
  if (typeof raw === 'string') {
    const cleaned = raw.trim();
    if (cleaned.includes(',') || /\s+/.test(cleaned)) {
      return cleaned.split(/[\s,]+/).filter(Boolean);
    }
    const letters = cleaned.toUpperCase().replace(/[^WYGBRO]/g, '');
    if (letters.length === 9) {
      return letters.split('');
    }
  }
  return null;
}

function validateAndNormalizeFaces(
  decoded: { faces?: Record<string, unknown>; notes?: string } & Record<string, unknown>,
  requestedFaces: string[]
): { faces: Record<string, string[]>; notes: string } {
  const sourceObj =
    decoded?.faces && typeof decoded.faces === 'object' && !Array.isArray(decoded.faces)
      ? decoded.faces
      : decoded;

  const lookup = new Map<string, unknown>();
  if (sourceObj && typeof sourceObj === 'object') {
    for (const [k, v] of Object.entries(sourceObj)) {
      lookup.set(k.trim().toUpperCase()[0] || k, v);
    }
  }

  const outFaces: Record<string, string[]> = {};
  for (const f of requestedFaces) {
    const rawGrid = lookup.get(f);
    const arr = normalizeFaceGrid(rawGrid);
    if (!arr || arr.length !== 9) {
      const gotLen = arr ? arr.length : 0;
      const gotKeys = Array.from(lookup.keys()).filter((k) => VALID_FACES.has(k)).join(',') || 'nema';
      throw new Error(`Model nije očitao tačno 9 polja za stranu ${f} (dobijeno: ${gotLen}, strane: ${gotKeys}).`);
    }
    outFaces[f] = arr.map((c) => {
      const upper = String(c || '').trim().toUpperCase()[0] || 'W';
      return VALID_COLORS.has(upper) ? upper : 'W';
    });
  }
  return { faces: outFaces, notes: typeof decoded.notes === 'string' ? decoded.notes.trim() : '' };
}

async function analyzeWithGemini(
  apiKey: string,
  model: string,
  img: UploadedCubeImage,
  requestedFaces: string[],
  parsed: { mimeType: string; data: string }
) {
  const ai = new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build',
      },
    },
  });

  const faceProperties: Record<string, object> = {};
  for (const f of requestedFaces) {
    faceProperties[f] = {
      type: Type.ARRAY,
      description: `9 sticker color codes (row-major 3x3) for face ${f}: W, Y, G, B, R, or O.`,
      items: { type: Type.STRING },
    };
  }

  const config: Record<string, unknown> = {
    systemInstruction: SYSTEM_PROMPT,
    responseMimeType: 'application/json',
    responseSchema: {
      type: Type.OBJECT,
      properties: {
        faces: {
          type: Type.OBJECT,
          properties: faceProperties,
          required: requestedFaces,
        },
        notes: {
          type: Type.STRING,
          description: 'Optional short warning in Serbian if lighting or angle caused uncertainty.',
        },
      },
      required: ['faces'],
    },
  };
  if (/^gemini-[34]/i.test(model)) {
    config.thinkingConfig = { thinkingLevel: ThinkingLevel.LOW };
  }

  let lastErr: unknown;
  for (let attempt = 0; attempt < 2; attempt++) {
    try {
      const response = await ai.models.generateContent({
        model,
        contents: {
          parts: [
            {
              inlineData: {
                mimeType: parsed.mimeType,
                data: parsed.data,
              },
            },
            {
              text: buildFacePrompt(img.slot, requestedFaces),
            },
          ],
        },
        config,
      });
      const decoded = extractJsonObject(response.text ?? '{}');
      return validateAndNormalizeFaces(decoded, requestedFaces);
    } catch (err: unknown) {
      lastErr = err;
      const msg = err instanceof Error ? err.message : String(err);
      const transient = /503|429|UNAVAILABLE|RESOURCE_EXHAUSTED|high demand/i.test(msg);
      if (!transient || attempt === 1) throw err;
      await new Promise((r) => setTimeout(r, 500));
    }
  }
  throw lastErr;
}

async function callOpenAICompatibleVision(
  provider: 'groq' | 'openrouter',
  apiKey: string,
  model: string,
  img: UploadedCubeImage,
  requestedFaces: string[]
) {
  const endpoint = ENDPOINTS[provider];
  const extraHeaders: Record<string, string> =
    provider === 'openrouter'
      ? {
          'HTTP-Referer':
            process.env.APP_URL ||
            (process.env.VERCEL_URL ? `https://${process.env.VERCEL_URL}` : 'http://localhost:3000'),
          'X-Title': 'ChronoCube 3D',
        }
      : {};

  const messages = [
    { role: 'system', content: SYSTEM_PROMPT },
    {
      role: 'user',
      content: [
        { type: 'text', text: buildFacePrompt(img.slot, requestedFaces) },
        { type: 'image_url', image_url: { url: img.dataUrl } },
      ],
    },
  ];

  const doPost = async (useJsonFormat: boolean) => {
    const body: Record<string, unknown> = {
      model,
      messages,
      temperature: 0.1,
    };
    if (useJsonFormat) {
      body.response_format = { type: 'json_object' };
    }
    const res = await fetch(endpoint, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${apiKey}`,
        ...extraHeaders,
      },
      body: JSON.stringify(body),
    });
    if (!res.ok) {
      const errText = await res.text();
      const err = new Error(`(${res.status}) ${errText.slice(0, 260)}`) as Error & { status?: number };
      err.status = res.status;
      throw err;
    }
    const data = (await res.json()) as {
      choices?: Array<{ message?: { content?: string } }>;
    };
    const content = data?.choices?.[0]?.message?.content;
    if (!content || typeof content !== 'string') {
      throw new Error(`${PROVIDER_LABELS[provider]} nije vratio tekstualni odgovor.`);
    }
    const decoded = extractJsonObject(content);
    return validateAndNormalizeFaces(decoded, requestedFaces);
  };

  try {
    return await doPost(true);
  } catch (err: unknown) {
    const status = (err as { status?: number })?.status;
    if (
      (status === 400 || status === 422) &&
      /response_format|json_object|structured|unsupported/i.test(err instanceof Error ? err.message : '')
    ) {
      return await doPost(false);
    }
    throw err;
  }
}

async function analyzeWithAnthropic(
  apiKey: string,
  model: string,
  img: UploadedCubeImage,
  requestedFaces: string[],
  parsed: { mimeType: string; data: string }
) {
  const basePrompt = buildFacePrompt(img.slot, requestedFaces);
  let lastErr: unknown;

  for (let attempt = 0; attempt < 2; attempt++) {
    const promptText =
      attempt === 0
        ? basePrompt
        : `${basePrompt}\nCRITICAL: Your previous output did not have exactly 9 color codes for each of [${requestedFaces.join(', ')}]. Output ONLY raw JSON with {"faces": {${requestedFaces.map((f) => `"${f}": ["W","W","W","W","W","W","W","W","W"]`).join(', ')}}, "notes": ""}. Every requested face key MUST be present with exactly 9 single-letter codes from W,Y,G,B,R,O.`;

    const res = await fetch(ANTHROPIC_ENDPOINT, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'x-api-key': apiKey,
        'anthropic-version': '2023-06-01',
      },
      body: JSON.stringify({
        model,
        max_tokens: 1536,
        system: SYSTEM_PROMPT,
        messages: [
          {
            role: 'user',
            content: [
              {
                type: 'image',
                source: {
                  type: 'base64',
                  media_type: parsed.mimeType,
                  data: parsed.data,
                },
              },
              {
                type: 'text',
                text: promptText,
              },
            ],
          },
        ],
      }),
    });

    if (!res.ok) {
      const errText = await res.text();
      const err = new Error(`(${res.status}) ${errText.slice(0, 260)}`) as Error & { status?: number };
      err.status = res.status;
      throw err;
    }

    const data = (await res.json()) as {
      content?: Array<{ type?: string; text?: string }>;
    };
    const text = data?.content?.find((b) => b.type === 'text' && typeof b.text === 'string')?.text;
    if (!text) {
      lastErr = new Error('Anthropic nije vratio tekstualni odgovor.');
      continue;
    }
    try {
      const decoded = extractJsonObject(text);
      return validateAndNormalizeFaces(decoded, requestedFaces);
    } catch (err: unknown) {
      lastErr = err;
      if (attempt === 1) throw err;
    }
  }
  throw lastErr;
}

function sanitizeErrorMessage(raw: string): string {
  return raw
    .replace(/\b(AIza[0-9A-Za-z_-]{10,}|sk-[0-9A-Za-z_-]{10,}|gsk_[0-9A-Za-z_-]{10,})\b/g, '[redacted]')
    .replace(/Bearer\s+[A-Za-z0-9._-]+/gi, 'Bearer [redacted]')
    .replace(/\s+/g, ' ')
    .trim()
    .slice(0, 220);
}

async function runSingleProvider(
  provider: ProviderId,
  images: Array<{ img: UploadedCubeImage; requestedFaces: string[]; parsed: { mimeType: string; data: string } }>
) {
  const apiKey = getApiKey(provider);
  if (!apiKey) {
    throw new Error(`${PROVIDER_LABELS[provider]} API ključ nije podešen.`);
  }
  const model = getDefaultModel(provider);
  const mergedFaces: Record<string, string[]> = {};
  const notes: string[] = [];

  const results = await Promise.all(
    images.map(({ img, requestedFaces, parsed }) => {
      if (provider === 'gemini') {
        return analyzeWithGemini(apiKey, model, img, requestedFaces, parsed);
      }
      if (provider === 'anthropic') {
        return analyzeWithAnthropic(apiKey, model, img, requestedFaces, parsed);
      }
      return callOpenAICompatibleVision(provider, apiKey, model, img, requestedFaces);
    })
  );

  for (const r of results) {
    Object.assign(mergedFaces, r.faces);
    if (r.notes) notes.push(r.notes);
  }

  return {
    faces: mergedFaces,
    notes: notes.join(' ').trim(),
    providerUsed: provider,
    providerLabel: PROVIDER_LABELS[provider],
    modelUsed: model,
  };
}

function resolveAttemptOrder(requested: RequestedProvider): ProviderId[] {
  const configured = PROVIDER_ORDER.filter((p) => Boolean(getApiKey(p)));
  if (requested !== 'auto') {
    return configured.includes(requested) ? [requested] : [];
  }
  const envPref = getDefaultProviderSetting();
  if (envPref !== 'auto' && configured.includes(envPref)) {
    return [envPref, ...configured.filter((p) => p !== envPref)];
  }
  return configured;
}

const app = express();
app.use(express.json({ limit: '20mb' }));

// Normalize Vercel rewritten paths (e.g. /api/index?__path=/ai-providers or stripped /api prefix)
app.use((req, res, next) => {
  res.setHeader('Cache-Control', 'no-store, max-age=0');
  const rawPath = req.query?.__path;
  if (typeof rawPath === 'string' && rawPath.startsWith('/')) {
    const cleanPath = rawPath.split('?')[0];
    if (cleanPath === '/ai-providers' || cleanPath === '/cube/recognize') {
      req.url = `/api${cleanPath}`;
    }
  }
  next();
});

app.get(['/api/ai-providers', '/ai-providers'], (_req, res) => {
  res.json(getProvidersStatus());
});

app.post(['/api/cube/recognize', '/cube/recognize'], async (req, res) => {
  try {
    const body = req.body as { provider?: unknown; images?: UploadedCubeImage[] };
    const rawProvider = typeof body?.provider === 'string' ? body.provider.trim().toLowerCase() : 'auto';
    const requestedProvider: RequestedProvider =
      rawProvider === 'gemini' ||
      rawProvider === 'anthropic' ||
      rawProvider === 'groq' ||
      rawProvider === 'openrouter'
        ? rawProvider
        : 'auto';

    const rawImages = Array.isArray(body?.images) ? body.images : [];
    if (rawImages.length === 0 || rawImages.length > 2) {
      res.status(400).json({ error: 'Pošaljite 1 ili 2 slike kocke za prepoznavanje.' });
      return;
    }

    const preparedImages = rawImages.map((item, index) => {
      const slot = typeof item?.slot === 'string' && item.slot.trim() ? item.slot.trim().slice(0, 40) : `Slika ${index + 1}`;
      const parsed = parseDataUrl(item?.dataUrl);
      if (!parsed) {
        throw new Error('Neispravan format slike. Podržani su PNG, JPEG i WEBP.');
      }
      const requestedFaces = Array.isArray(item?.faces)
        ? item.faces.filter((f): f is string => typeof f === 'string' && VALID_FACES.has(f))
        : [];
      if (requestedFaces.length === 0) {
        throw new Error('Nije izabrana nijedna validna strana kocke za očitavanje.');
      }
      return {
        img: { slot, dataUrl: item.dataUrl, faces: requestedFaces },
        requestedFaces,
        parsed,
      };
    });

    const attemptOrder = resolveAttemptOrder(requestedProvider);
    if (attemptOrder.length === 0) {
      const msg =
        requestedProvider === 'auto'
          ? 'Nijedan AI provajder nije podešen na serveru (dodajte GEMINI_API_KEY, ANTHROPIC_API_KEY, GROQ_API_KEY ili OPENROUTER_API_KEY u Environment Variables / Secrets).'
          : `Izabrani provajder (${PROVIDER_LABELS[requestedProvider]}) nije podešen na serveru.`;
      res.status(503).json({ error: msg });
      return;
    }

    const errors: string[] = [];
    for (const provider of attemptOrder) {
      const model = getDefaultModel(provider);
      try {
        const result = await runSingleProvider(provider, preparedImages);
        res.json({
          ...result,
          fallbackUsed: errors.length > 0,
        });
        return;
      } catch (err: unknown) {
        const msg = sanitizeErrorMessage(err instanceof Error ? err.message : 'Nepoznata greška.');
        console.warn(`[AI fallback] Provider "${provider}" (${model}) failed:`, msg);
        errors.push(`${PROVIDER_LABELS[provider]} (${model}): ${msg}`);
      }
    }

    const combined = errors.join(' | ');
    const isRateLimit = /\((429|503)\)|UNAVAILABLE|RESOURCE_EXHAUSTED|high demand|rate limit/i.test(combined);
    res.status(isRateLimit ? 503 : 502).json({
      error: `Nijedan AI provajder nije uspeo — ${combined}`,
      details: errors,
    });
  } catch (err: unknown) {
    const raw = err instanceof Error ? err.message : 'Greška pri analizi slike.';
    res.status(400).json({ error: raw });
  }
});

export default app;
