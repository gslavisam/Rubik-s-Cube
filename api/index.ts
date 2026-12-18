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

interface PreparedCubeImage {
  img: UploadedCubeImage;
  requestedFaces: string[];
  parsed: { mimeType: string; data: string };
}

function hasFaceSet(faces: string[], target: readonly string[]): boolean {
  if (faces.length !== target.length) return false;
  const set = new Set(faces);
  return target.every((f) => set.has(f));
}

const STANDARD_FACE_ORIENTATION: Record<string, string> = {
  U: 'U (Top face, center W): row 0 [0,1,2] touches B top, row 2 [6,7,8] touches F top, col 0 [0,3,6] touches L top, col 2 [2,5,8] touches R top.',
  F: 'F (Front face, center G): row 0 [0,1,2] touches U, row 2 [6,7,8] touches D, col 0 [0,3,6] touches L, col 2 [2,5,8] touches R.',
  R: 'R (Right face, center R): row 0 [0,1,2] touches U, row 2 [6,7,8] touches D, col 0 [0,3,6] touches F, col 2 [2,5,8] touches B.',
  L: 'L (Left face, center O): row 0 [0,1,2] touches U, row 2 [6,7,8] touches D, col 0 [0,3,6] touches B, col 2 [2,5,8] touches F.',
  B: 'B (Back face, center B): row 0 [0,1,2] touches U, row 2 [6,7,8] touches D, col 0 [0,3,6] touches R, col 2 [2,5,8] touches L.',
  D: 'D (Bottom face, center Y): row 0 [0,1,2] touches F, row 2 [6,7,8] touches B, col 0 [0,3,6] touches L, col 2 [2,5,8] touches R.',
};

function buildCombinedCubePrompt(images: PreparedCubeImage[], uniqueFaces: string[]): string {
  const lines: string[] = [
    `Analyze the ${images.length === 1 ? 'attached photo' : `${images.length} attached photos`} of the SAME 3x3x3 Rubik's Cube together in one pass:`,
    ...images.map(
      (item, idx) => `- Image ${idx + 1} (${item.img.slot}): expected faces [${item.requestedFaces.join(', ')}].`
    ),
    '',
    'Color codes: W=White, Y=Yellow, G=Green, B=Blue, R=Red, O=Orange.',
    'Standard Western center colors (index 4 of each 3x3 face): U=W, D=Y, F=G, B=B, R=R, L=O.',
    'Use the center stickers to confirm which physical face is which and how the cube is rotated. If the physical cube uses a different color scheme, still return the exact visible sticker colors and add a short warning in Serbian in "notes".',
    '',
    'Exact 3x3 row-major index mapping (indices 0..8: top row [0,1,2], mid row [3,4,5], bottom row [6,7,8]):',
  ];

  let addedUFR = false;
  let addedDLB = false;
  const coveredStandard = new Set<string>();

  for (const item of images) {
    if (hasFaceSet(item.requestedFaces, ['U', 'F', 'R']) && !addedUFR) {
      addedUFR = true;
      coveredStandard.add('U');
      coveredStandard.add('F');
      coveredStandard.add('R');
      lines.push(
        '',
        'For the {U, F, R} isometric photo (U on top, F front-left, R front-right):',
        '- U (top diamond): furthest corner = U[0] (B-L), left corner = U[6] (F-L), right corner = U[2] (B-R), closest corner touching F & R = U[8]. Row 2 [6,7,8] touches F top [0,1,2]; Col 2 [2,5,8] touches R top [0,1,2] (U[8]=R[0], U[5]=R[1], U[2]=R[2]).',
        '- F (front-left face): row 0 [0,1,2] touches U ([6,7,8]), row 2 [6,7,8] is bottom (D), col 2 [2,5,8] touches R left [0,3,6].',
        '- R (front-right face): row 0 [0,1,2] touches U ([8,5,2]), row 2 [6,7,8] is bottom (D), col 0 [0,3,6] touches F right [2,5,8].'
      );
    } else if (hasFaceSet(item.requestedFaces, ['D', 'L', 'B']) && !addedDLB) {
      addedDLB = true;
      coveredStandard.add('D');
      coveredStandard.add('L');
      coveredStandard.add('B');
      lines.push(
        '',
        'For the {D, L, B} opposite-corner photo (cube flipped upside-down: D on top, L front-left, B front-right):',
        '- IMPORTANT: Because D is on top, both L and B appear UPSIDE-DOWN compared to standard U-up orientation. Map visual photo rows to standard indices as follows:',
        '  * L (front-left face in photo, center L[4]=O): photo TOP row (touching D) left-to-right = standard indices [8, 7, 6]; photo MIDDLE row = [5, 4, 3]; photo BOTTOM row (touching U) = [2, 1, 0].',
        '  * B (front-right face in photo, center B[4]=B): photo TOP row (touching D) left-to-right = standard indices [8, 7, 6]; photo MIDDLE row = [5, 4, 3]; photo BOTTOM row (touching U) = [2, 1, 0].',
        '  * D (top diamond, center D[4]=Y): CLOSEST corner (touching L & B) = D[6]; LEFT corner (touching L & F) = D[0]; RIGHT corner (touching B & R) = D[8]; FURTHEST corner (touching F & R) = D[2]. So D edge touching L (left -> closest) = [0, 3, 6] matching L photo top row [8, 7, 6]; D edge touching B (closest -> right) = [6, 7, 8] matching B photo top row [8, 7, 6]. Return D in standard row-major order: row 0 [0,1,2] touches F, row 1 [3,4,5], row 2 [6,7,8] touches B.',
        '- If the photo happens to hold the cube rotated differently (for example B on the left or U still up), identify each face by its center color and still return every face in its standard U-up row-major orientation (L: row 0=U, col 0=B, col 2=F; B: row 0=U, col 0=R, col 2=L; D: row 0=F, row 2=B, col 0=L, col 2=R).'
      );
    }
  }

  const remaining = uniqueFaces.filter((f) => !coveredStandard.has(f));
  if (remaining.length > 0) {
    lines.push('', 'Additional face orientation rules (standard U-up row-major 0..8):');
    for (const f of remaining) {
      if (STANDARD_FACE_ORIENTATION[f]) {
        lines.push(`- ${STANDARD_FACE_ORIENTATION[f]}`);
      }
    }
  }

  if (uniqueFaces.length === 6) {
    lines.push(
      '',
      'Cross-image consistency checks (all 6 faces visible across the photos):',
      '- Use the same white-balance judgment across both photos to accurately distinguish W vs Y, R vs O, and G vs B.',
      '- Total sticker counts across all 6 faces MUST be exactly 9 W, 9 Y, 9 G, 9 B, 9 R, and 9 O (54 stickers total).',
      '- Adjacent cube corners must match: U[0]-L[0]-B[2], U[2]-R[2]-B[0], U[6]-F[0]-L[2], U[8]-F[2]-R[0], D[0]-L[8]-F[6], D[2]-F[8]-R[6], D[6]-L[6]-B[8], D[8]-B[6]-R[8].'
    );
  } else if (images.length > 1) {
    lines.push(
      '',
      'Cross-image consistency: keep white-balance consistent across both photos to distinguish W vs Y, R vs O, and G vs B, and make sure shared edges/corners agree.'
    );
  }

  const templateObj = uniqueFaces
    .map((f) => `"${f}": ["W","W","W","W","W","W","W","W","W"]`)
    .join(', ');

  lines.push(
    '',
    `Return ONLY valid raw JSON (no markdown fences, no commentary) matching this exact structure and keys, with EXACTLY 9 single-letter color codes per face:`,
    `{"faces": {${templateObj}}, "notes": ""}`
  );

  return lines.join('\n');
}

const SYSTEM_PROMPT =
  "You are a precision 3D Rubik's cube computer vision parser. Carefully distinguish Orange (O) vs Red (R), White (W) vs Yellow (Y), and Green (G) vs Blue (B) across shadows and reflections. Verify face orientation using center stickers and shared edges/corners. Always output strict raw JSON with exactly 9 single-letter codes per requested face.";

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
  images: PreparedCubeImage[],
  uniqueFaces: string[]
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
  for (const f of uniqueFaces) {
    faceProperties[f] = {
      type: Type.ARRAY,
      description: `9 sticker color codes (standard row-major 3x3) for face ${f}: W, Y, G, B, R, or O.`,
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
          required: uniqueFaces,
        },
        notes: {
          type: Type.STRING,
          description: 'Optional short warning in Serbian if lighting, color scheme, or angle caused uncertainty.',
        },
      },
      required: ['faces'],
    },
  };
  if (/^gemini-[34]/i.test(model)) {
    config.thinkingConfig = { thinkingLevel: ThinkingLevel.LOW };
  }

  const parts: Array<{ text: string } | { inlineData: { mimeType: string; data: string } }> = [];
  images.forEach((item, idx) => {
    parts.push({
      text: `Image ${idx + 1} (${item.img.slot}) — faces [${item.requestedFaces.join(', ')}]:`,
    });
    parts.push({
      inlineData: {
        mimeType: item.parsed.mimeType,
        data: item.parsed.data,
      },
    });
  });
  parts.push({ text: buildCombinedCubePrompt(images, uniqueFaces) });

  let lastErr: unknown;
  for (let attempt = 0; attempt < 2; attempt++) {
    try {
      const response = await ai.models.generateContent({
        model,
        contents: { parts },
        config,
      });
      const decoded = extractJsonObject(response.text ?? '{}');
      return validateAndNormalizeFaces(decoded, uniqueFaces);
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
  images: PreparedCubeImage[],
  uniqueFaces: string[]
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

  const userContent: Array<{ type: 'text'; text: string } | { type: 'image_url'; image_url: { url: string } }> = [];
  images.forEach((item, idx) => {
    userContent.push({
      type: 'text',
      text: `Image ${idx + 1} (${item.img.slot}) — faces [${item.requestedFaces.join(', ')}]:`,
    });
    userContent.push({
      type: 'image_url',
      image_url: { url: item.img.dataUrl },
    });
  });
  userContent.push({
    type: 'text',
    text: buildCombinedCubePrompt(images, uniqueFaces),
  });

  const messages = [
    { role: 'system', content: SYSTEM_PROMPT },
    { role: 'user', content: userContent },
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
    return validateAndNormalizeFaces(decoded, uniqueFaces);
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
  images: PreparedCubeImage[],
  uniqueFaces: string[]
) {
  const basePrompt = buildCombinedCubePrompt(images, uniqueFaces);
  let lastErr: unknown;

  for (let attempt = 0; attempt < 2; attempt++) {
    const promptText =
      attempt === 0
        ? basePrompt
        : `${basePrompt}\nCRITICAL: Your previous output did not contain exactly 9 valid color codes for every requested face in [${uniqueFaces.join(', ')}]. Output ONLY raw JSON with {"faces": {${uniqueFaces.map((f) => `"${f}": ["W","W","W","W","W","W","W","W","W"]`).join(', ')}}, "notes": ""}. Every requested face key MUST be present with exactly 9 single-letter codes from W,Y,G,B,R,O.`;

    const contentBlocks: Array<
      | { type: 'text'; text: string }
      | { type: 'image'; source: { type: 'base64'; media_type: string; data: string } }
    > = [];
    images.forEach((item, idx) => {
      contentBlocks.push({
        type: 'text',
        text: `Image ${idx + 1} (${item.img.slot}) — faces [${item.requestedFaces.join(', ')}]:`,
      });
      contentBlocks.push({
        type: 'image',
        source: {
          type: 'base64',
          media_type: item.parsed.mimeType,
          data: item.parsed.data,
        },
      });
    });
    contentBlocks.push({ type: 'text', text: promptText });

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
            content: contentBlocks,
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
      return validateAndNormalizeFaces(decoded, uniqueFaces);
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

async function runSingleProvider(provider: ProviderId, images: PreparedCubeImage[]) {
  const apiKey = getApiKey(provider);
  if (!apiKey) {
    throw new Error(`${PROVIDER_LABELS[provider]} API ključ nije podešen.`);
  }
  const model = getDefaultModel(provider);
  const uniqueFaces = Array.from(new Set(images.flatMap((item) => item.requestedFaces)));

  let result: { faces: Record<string, string[]>; notes: string };
  if (provider === 'gemini') {
    result = await analyzeWithGemini(apiKey, model, images, uniqueFaces);
  } else if (provider === 'anthropic') {
    result = await analyzeWithAnthropic(apiKey, model, images, uniqueFaces);
  } else {
    result = await callOpenAICompatibleVision(provider, apiKey, model, images, uniqueFaces);
  }

  return {
    faces: result.faces,
    notes: result.notes,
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
