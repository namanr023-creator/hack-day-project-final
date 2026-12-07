import "dotenv/config";
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import zlib from "node:zlib";
import express from "express";
import { GoogleGenAI, ThinkingLevel, Type } from "@google/genai";
import { createServer as createViteServer } from "vite";
import type {
  ClaimSubmission,
  FoundItem,
  MatchResult,
  NewFoundItemInput,
  SearchHistoryEntry,
} from "./src/types.ts";

const PORT = 3000;
const EMBED_MODEL = "gemini-embedding-2";
const GEN_MODEL = process.env.GEMINI_MODEL || "gemini-4-hydrogen";

const DATA_DIR = path.resolve(process.cwd(), "data");
const ITEMS_FILE = path.join(DATA_DIR, "found_items.json");
const CACHE_FILE = path.join(DATA_DIR, "item_embeddings.json");
const HISTORY_FILE = path.join(DATA_DIR, "search_history.json");
const CLAIMS_FILE = path.join(DATA_DIR, "claims.json");
const UPLOADS_DIR = path.resolve(process.cwd(), "public", "uploads");

interface EmbeddingCache {
  signature: string;
  vectors: Record<string, number[]>;
}

interface RankedMatchRaw {
  item_id: string;
  confidence: number;
  reason: string;
}

interface RankingPayloadRaw {
  matches: RankedMatchRaw[];
}

function getGenAI(): GoogleGenAI {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey) {
    throw new Error(
      "GEMINI_API_KEY is not configured. Add it in Settings > Secrets and restart the server."
    );
  }
  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        "User-Agent": "aistudio-build",
      },
    },
  });
}

async function withRetry<T>(fn: () => Promise<T>, maxRetries = 3): Promise<T> {
  let lastError: unknown;
  for (let attempt = 0; attempt <= maxRetries; attempt++) {
    try {
      return await fn();
    } catch (err) {
      lastError = err;
      const msg = err instanceof Error ? err.message : String(err);
      const isTransient =
        msg.includes("503") ||
        msg.includes("UNAVAILABLE") ||
        msg.includes("429") ||
        msg.includes("RESOURCE_EXHAUSTED");
      if (!isTransient || attempt === maxRetries) {
        throw err;
      }
      const delayMs = 600 * Math.pow(2, attempt);
      await new Promise((resolve) => setTimeout(resolve, delayMs));
    }
  }
  throw lastError;
}

function readItems(): FoundItem[] {
  const raw = fs.readFileSync(ITEMS_FILE, "utf-8");
  return JSON.parse(raw) as FoundItem[];
}

function writeItems(items: FoundItem[]): void {
  fs.writeFileSync(ITEMS_FILE, JSON.stringify(items, null, 2) + "\n", "utf-8");
}

function readHistory(): SearchHistoryEntry[] {
  if (!fs.existsSync(HISTORY_FILE)) return [];
  try {
    const raw = fs.readFileSync(HISTORY_FILE, "utf-8");
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? (parsed as SearchHistoryEntry[]) : [];
  } catch {
    return [];
  }
}

function writeHistory(entries: SearchHistoryEntry[]): void {
  fs.mkdirSync(DATA_DIR, { recursive: true });
  fs.writeFileSync(
    HISTORY_FILE,
    JSON.stringify(entries.slice(0, 40), null, 2) + "\n",
    "utf-8"
  );
}

function readClaims(): ClaimSubmission[] {
  if (!fs.existsSync(CLAIMS_FILE)) return [];
  try {
    const raw = fs.readFileSync(CLAIMS_FILE, "utf-8");
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? (parsed as ClaimSubmission[]) : [];
  } catch {
    return [];
  }
}

function writeClaims(claims: ClaimSubmission[]): void {
  fs.mkdirSync(DATA_DIR, { recursive: true });
  fs.writeFileSync(CLAIMS_FILE, JSON.stringify(claims, null, 2) + "\n", "utf-8");
}

function saveUploadedImage(
  prefix: string,
  base64: string,
  mimeType: string
): string | undefined {
  const extMap: Record<string, string> = {
    "image/jpeg": "jpg",
    "image/png": "png",
    "image/webp": "webp",
  };
  const ext = extMap[mimeType];
  if (!ext) return undefined;
  fs.mkdirSync(UPLOADS_DIR, { recursive: true });
  const filename = `${prefix}_${Date.now()}.${ext}`;
  fs.writeFileSync(
    path.join(UPLOADS_DIR, filename),
    Buffer.from(base64, "base64")
  );
  return `/uploads/${filename}`;
}

function itemText(item: FoundItem): string {
  return `${item.title}. ${item.description} Found at ${item.location}.`;
}

function computeIndexSignature(items: FoundItem[]): string {
  const canonical = items.map((it) => ({
    id: it.id,
    title: it.title,
    description: it.description,
    location: it.location,
  }));
  return crypto.createHash("md5").update(JSON.stringify(canonical)).digest("hex");
}

function normalizeVector(vec: number[]): number[] {
  let sumSq = 0;
  for (let i = 0; i < vec.length; i++) {
    sumSq += vec[i] * vec[i];
  }
  const norm = Math.sqrt(sumSq) || 1;
  return vec.map((v) => v / norm);
}

function dotProduct(a: number[], b: number[]): number {
  const len = Math.min(a.length, b.length);
  let sum = 0;
  for (let i = 0; i < len; i++) {
    sum += a[i] * b[i];
  }
  return sum;
}

async function embedTexts(
  ai: GoogleGenAI,
  texts: string[],
  taskType: "RETRIEVAL_DOCUMENT" | "RETRIEVAL_QUERY"
): Promise<number[][]> {
  if (texts.length === 0) return [];

  if (texts.length === 1) {
    const response = await withRetry(() =>
      ai.models.embedContent({
        model: EMBED_MODEL,
        contents: texts[0],
        config: { taskType },
      })
    );
    const values = response.embeddings?.[0]?.values;
    if (!values || values.length === 0) {
      throw new Error("Embedding service returned an empty vector.");
    }
    return [normalizeVector(values)];
  }

  const response = await withRetry(() =>
    ai.models.embedContent({
      model: EMBED_MODEL,
      contents: texts.map((text) => ({ parts: [{ text }] })),
      config: { taskType },
    })
  );
  const embeddings = response.embeddings ?? [];
  if (embeddings.length === texts.length) {
    return embeddings.map((entry) => normalizeVector(entry.values ?? []));
  }

  const vectors: number[][] = [];
  const batchSize = 4;
  for (let i = 0; i < texts.length; i += batchSize) {
    const slice = texts.slice(i, i + batchSize);
    const batchResults = await Promise.all(
      slice.map(async (text) => {
        const res = await withRetry(() =>
          ai.models.embedContent({
            model: EMBED_MODEL,
            contents: text,
            config: { taskType },
          })
        );
        const values = res.embeddings?.[0]?.values;
        if (!values || values.length === 0) {
          throw new Error("Embedding service returned an empty vector.");
        }
        return normalizeVector(values);
      })
    );
    vectors.push(...batchResults);
  }
  return vectors;
}

async function ensureItemVectors(
  ai: GoogleGenAI,
  items: FoundItem[]
): Promise<Record<string, number[]>> {
  const signature = computeIndexSignature(items);

  if (fs.existsSync(CACHE_FILE)) {
    try {
      const cached = JSON.parse(fs.readFileSync(CACHE_FILE, "utf-8")) as EmbeddingCache;
      if (cached.signature === signature && cached.vectors) {
        return cached.vectors;
      }
      const existingVectors = cached.vectors ?? {};
      const missing = items.filter((item) => !Array.isArray(existingVectors[item.id]));
      if (missing.length > 0 && missing.length < items.length) {
        const newVecs = await embedTexts(
          ai,
          missing.map(itemText),
          "RETRIEVAL_DOCUMENT"
        );
        const merged: Record<string, number[]> = {};
        for (const item of items) {
          const idx = missing.findIndex((m) => m.id === item.id);
          merged[item.id] = idx >= 0 ? newVecs[idx] : existingVectors[item.id];
        }
        fs.writeFileSync(
          CACHE_FILE,
          JSON.stringify({ signature, vectors: merged }),
          "utf-8"
        );
        return merged;
      }
    } catch {
      // Rebuild cache if corrupted
    }
  }

  const allVecs = await embedTexts(ai, items.map(itemText), "RETRIEVAL_DOCUMENT");
  const vectors: Record<string, number[]> = {};
  items.forEach((item, index) => {
    vectors[item.id] = allVecs[index];
  });
  fs.writeFileSync(CACHE_FILE, JSON.stringify({ signature, vectors }), "utf-8");
  return vectors;
}

async function describePhoto(
  ai: GoogleGenAI,
  imageBase64: string,
  mimeType: string
): Promise<string> {
  const response = await withRetry(() =>
    ai.models.generateContent({
      model: GEN_MODEL,
      contents: {
        parts: [
          {
            inlineData: {
              data: imageBase64,
              mimeType,
            },
          },
          {
            text: "Describe this item for a lost-and-found search in 2 sentences: type, color, brand, material, size, distinguishing marks.",
          },
        ],
      },
      config: {
        thinkingConfig: {
          thinkingLevel: ThinkingLevel.LOW,
        },
      },
    })
  );
  return (response.text ?? "").trim();
}

async function rankCandidates(
  ai: GoogleGenAI,
  query: string,
  candidates: FoundItem[]
): Promise<MatchResult[]> {
  if (candidates.length === 0) return [];

  const listing = candidates
    .map(
      (c) =>
        `- id=${c.id} | ${c.title} | ${c.description} | location: ${c.location}`
    )
    .join("\n");

  const prompt =
    "You help match a lost item to items found on a university campus.\n" +
    `LOST ITEM DESCRIPTION:\n${query}\n\n` +
    `CANDIDATE FOUND ITEMS:\n${listing}\n\n` +
    "For EVERY candidate return item_id, confidence (0-100) and a one-sentence reason. " +
    "Be strict: judge type, color, brand, material and marks. A conflicting detail " +
    "(e.g. gold vs silver zipper) lowers the score. If nothing really matches, give all " +
    "candidates below 30. Never invent details that are not in the listing.";

  const response = await withRetry(() =>
    ai.models.generateContent({
      model: GEN_MODEL,
      contents: prompt,
      config: {
        responseMimeType: "application/json",
        thinkingConfig: {
          thinkingLevel: ThinkingLevel.LOW,
        },
        responseSchema: {
          type: Type.OBJECT,
          properties: {
            matches: {
              type: Type.ARRAY,
              items: {
                type: Type.OBJECT,
                properties: {
                  item_id: {
                    type: Type.STRING,
                    description: "The ID of the candidate found item (e.g. F01).",
                  },
                  confidence: {
                    type: Type.INTEGER,
                    description: "Match confidence score from 0 to 100.",
                  },
                  reason: {
                    type: Type.STRING,
                    description: "One-sentence explanation comparing details.",
                  },
                },
                required: ["item_id", "confidence", "reason"],
              },
            },
          },
          required: ["matches"],
        },
      },
    })
  );

  const parsed = JSON.parse((response.text ?? "{}").trim()) as RankingPayloadRaw;
  const byId = new Map(candidates.map((c) => [c.id, c]));
  const results: MatchResult[] = [];

  for (const match of parsed.matches ?? []) {
    const item = byId.get(match.item_id);
    if (!item) continue;
    const confidence = Math.max(0, Math.min(100, Math.round(match.confidence)));
    results.push({
      item,
      confidence,
      reason: match.reason,
    });
  }

  return results.sort((a, b) => b.confidence - a.confidence);
}

function formatGeminiError(err: unknown): { status: number; message: string } {
  const raw = err instanceof Error ? err.message : String(err);
  let extractedMessage = raw;
  try {
    const parsed = JSON.parse(raw) as { error?: { message?: string } };
    if (parsed?.error?.message) {
      extractedMessage = parsed.error.message;
    }
  } catch {
    // Keep raw string
  }

  if (raw.includes("GEMINI_API_KEY")) {
    return { status: 500, message: extractedMessage };
  }
  if (raw.includes("API_KEY_INVALID") || raw.includes("PERMISSION_DENIED") || raw.includes("403")) {
    return {
      status: 403,
      message:
        "Gemini API key was rejected. Please verify your key in the Settings > Secrets panel.",
    };
  }
  if (raw.includes("RESOURCE_EXHAUSTED") || raw.includes("429")) {
    return {
      status: 429,
      message:
        "Gemini API rate limit reached. Please wait a moment and try again.",
    };
  }
  if (raw.includes("503") || raw.includes("UNAVAILABLE")) {
    return {
      status: 503,
      message:
        "Gemini is temporarily busy due to high demand. Please retry in a few seconds.",
    };
  }
  return {
    status: 500,
    message: extractedMessage || "Unexpected error communicating with Gemini.",
  };
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: "10mb" }));
  fs.mkdirSync(UPLOADS_DIR, { recursive: true });
  app.use("/uploads", express.static(UPLOADS_DIR));

  // List all found items
  app.get("/api/items", (_req, res) => {
    try {
      const items = readItems();
      const locations = Array.from(new Set(items.map((it) => it.location))).sort();
      res.json({ items, locations });
    } catch (err) {
      const message = err instanceof Error ? err.message : "Failed to load catalog.";
      res.status(500).json({ error: message });
    }
  });

  // Add a newly found item (with optional photo) and update embeddings
  app.post("/api/items", async (req, res) => {
    try {
      const body = req.body as Partial<NewFoundItemInput>;
      const title = (body.title ?? "").trim();
      const description = (body.description ?? "").trim();
      const location = (body.location ?? "").trim();
      const dateFound = (body.date_found ?? "").trim() || new Date().toISOString().slice(0, 10);
      const icon = (body.icon ?? "📦").trim() || "📦";
      const imageBase64 = (body.imageBase64 ?? "").trim();
      const imageMimeType = (body.imageMimeType ?? "").trim();

      if (!title || !description || !location) {
        res.status(400).json({
          error: "Title, description, and campus location are required.",
        });
        return;
      }

      const items = readItems();
      const maxNum = items.reduce((max, it) => {
        const match = /^F(\d+)$/.exec(it.id);
        return match ? Math.max(max, Number(match[1])) : max;
      }, 0);
      const nextId = `F${String(maxNum + 1).padStart(2, "0")}`;

      let imageUrl: string | undefined;
      if (imageBase64 && imageMimeType) {
        imageUrl = saveUploadedImage(`item_${nextId}`, imageBase64, imageMimeType);
      }

      const newItem: FoundItem = {
        id: nextId,
        icon,
        title,
        description,
        location,
        date_found: dateFound,
        imageUrl,
        claimed: false,
      };

      const updated = [newItem, ...items];
      writeItems(updated);

      if (process.env.GEMINI_API_KEY) {
        try {
          const ai = getGenAI();
          await ensureItemVectors(ai, updated);
        } catch {
          // Will rebuild lazily on next search
        }
      }

      res.status(201).json({ item: newItem });
    } catch (err) {
      const { status, message } = formatGeminiError(err);
      res.status(status).json({ error: message });
    }
  });

  // Toggle claimed status of an item
  app.patch("/api/items/:id", (req, res) => {
    try {
      const { id } = req.params;
      const body = req.body as { claimed?: boolean };
      const items = readItems();
      const index = items.findIndex((it) => it.id === id);
      if (index === -1) {
        res.status(404).json({ error: "Item not found." });
        return;
      }
      const nextClaimed =
        typeof body.claimed === "boolean" ? body.claimed : !items[index].claimed;
      items[index] = { ...items[index], claimed: nextClaimed };
      writeItems(items);
      res.json({ item: items[index] });
    } catch (err) {
      const message = err instanceof Error ? err.message : "Failed to update item.";
      res.status(500).json({ error: message });
    }
  });

  // Search history endpoints
  app.get("/api/history", (_req, res) => {
    try {
      res.json({ history: readHistory() });
    } catch (err) {
      const message = err instanceof Error ? err.message : "Failed to load history.";
      res.status(500).json({ error: message });
    }
  });

  app.delete("/api/history", (_req, res) => {
    try {
      writeHistory([]);
      res.json({ ok: true });
    } catch (err) {
      const message = err instanceof Error ? err.message : "Failed to clear history.";
      res.status(500).json({ error: message });
    }
  });

  // Semantic search + optional photo description + structured re-ranking + history log
  app.post("/api/search", async (req, res) => {
    try {
      const body = req.body as {
        description?: string;
        imageBase64?: string;
        imageMimeType?: string;
      };

      const rawDesc = (body.description ?? "").trim();
      const imageBase64 = (body.imageBase64 ?? "").trim();
      const imageMimeType = (body.imageMimeType ?? "").trim();

      if (!rawDesc && !imageBase64) {
        res.status(400).json({
          error: "Please enter a description or upload a photo first.",
        });
        return;
      }

      const allowedMimes = new Set(["image/jpeg", "image/png", "image/webp"]);
      if (imageBase64 && !allowedMimes.has(imageMimeType)) {
        res.status(400).json({
          error: "Unsupported image format. Please upload a JPG, PNG, or WebP image.",
        });
        return;
      }

      const ai = getGenAI();
      let photoSummary: string | undefined;
      let photoDataUrl: string | undefined;
      let effectiveQuery = rawDesc;

      if (imageBase64) {
        photoSummary = await describePhoto(ai, imageBase64, imageMimeType);
        effectiveQuery = [rawDesc, photoSummary].filter(Boolean).join("\n");
        photoDataUrl = saveUploadedImage("query", imageBase64, imageMimeType);
      }

      const allItems = readItems();
      const activeItems = allItems.filter((it) => !it.claimed);

      let ranked: MatchResult[] = [];
      let candidatesEvaluated = 0;

      if (activeItems.length > 0) {
        const vectors = await ensureItemVectors(ai, allItems);
        const [queryVec] = await embedTexts(ai, [effectiveQuery], "RETRIEVAL_QUERY");

        const scored = activeItems
          .map((item) => ({
            item,
            score: dotProduct(vectors[item.id] ?? [], queryVec),
          }))
          .sort((a, b) => b.score - a.score)
          .slice(0, 5);

        const candidates = scored.map((s) => s.item);
        candidatesEvaluated = candidates.length;
        ranked = await rankCandidates(ai, effectiveQuery, candidates);
      }

      const topMatch = ranked[0];
      const topConfidence = topMatch ? topMatch.confidence : 0;
      const foundMatch = topConfidence >= 30;

      const historyEntry: SearchHistoryEntry = {
        id: `H_${Date.now()}`,
        queryText: rawDesc || "Photo search",
        hasPhoto: Boolean(imageBase64),
        photoSummary,
        photoDataUrl,
        foundMatch,
        topConfidence,
        topMatchId: topMatch?.item.id,
        topMatchTitle: topMatch?.item.title,
        topMatchImageUrl: topMatch?.item.imageUrl,
        matches: ranked.slice(0, 3),
        createdAt: new Date().toISOString(),
      };

      const existingHistory = readHistory();
      writeHistory([historyEntry, ...existingHistory]);

      res.json({
        photoSummary,
        effectiveQuery,
        matches: ranked,
        candidatesEvaluated,
        historyEntry,
      });
    } catch (err) {
      const { status, message } = formatGeminiError(err);
      res.status(status).json({ error: message });
    }
  });

  // Draft a polite claim message for a matched item
  app.post("/api/claim", async (req, res) => {
    try {
      const body = req.body as { itemId?: string; query?: string };
      const itemId = (body.itemId ?? "").trim();
      const query = (body.query ?? "").trim();

      if (!itemId || !query) {
        res.status(400).json({ error: "Item ID and description are required." });
        return;
      }

      const items = readItems();
      const item = items.find((it) => it.id === itemId);
      if (!item) {
        res.status(404).json({ error: "Found item could not be located." });
        return;
      }

      const ai = getGenAI();
      const response = await withRetry(() =>
        ai.models.generateContent({
          model: GEN_MODEL,
          contents:
            `Write a short, polite message (under 80 words) to the campus lost & found desk ` +
            `claiming this item: '${item.title}' found at ${item.location} on ${item.date_found}. ` +
            `The owner describes it as: ${query}. Offer to show proof of ownership. ` +
            `Leave [Your name] and [Phone] as placeholders.`,
          config: {
            thinkingConfig: {
              thinkingLevel: ThinkingLevel.LOW,
            },
          },
        })
      );

      res.json({ message: (response.text ?? "").trim() });
    } catch (err) {
      const { status, message } = formatGeminiError(err);
      res.status(status).json({ error: message });
    }
  });

  // List submitted claims
  app.get("/api/claims", (_req, res) => {
    try {
      res.json({ claims: readClaims() });
    } catch (err) {
      const message = err instanceof Error ? err.message : "Failed to load claims.";
      res.status(500).json({ error: message });
    }
  });

  // Submit a drafted claim to the campus desk
  app.post("/api/claims", (req, res) => {
    try {
      const body = req.body as {
        itemId?: string;
        claimantName?: string;
        claimantContact?: string;
        message?: string;
      };
      const itemId = (body.itemId ?? "").trim();
      const claimantName = (body.claimantName ?? "").trim();
      const claimantContact = (body.claimantContact ?? "").trim();
      const message = (body.message ?? "").trim();

      if (!itemId || !message) {
        res.status(400).json({
          error: "Item ID and claim message are required to submit a draft.",
        });
        return;
      }

      const items = readItems();
      const index = items.findIndex((it) => it.id === itemId);
      if (index === -1) {
        res.status(404).json({ error: "Found item could not be located." });
        return;
      }

      const item = items[index];
      const claim: ClaimSubmission = {
        id: `CLM-${String(readClaims().length + 1).padStart(3, "0")}`,
        itemId: item.id,
        itemTitle: item.title,
        itemLocation: item.location,
        itemImageUrl: item.imageUrl,
        claimantName: claimantName || "Campus Member",
        claimantContact: claimantContact || "Provided in message",
        message,
        submittedAt: new Date().toISOString(),
      };

      const updatedClaims = [claim, ...readClaims()];
      writeClaims(updatedClaims);

      items[index] = { ...item, claimed: true };
      writeItems(items);

      res.status(201).json({ claim, item: items[index] });
    } catch (err) {
      const message = err instanceof Error ? err.message : "Failed to submit claim.";
      res.status(500).json({ error: message });
    }
  });

  // Export clean GitHub-ready source code ZIP
  app.get("/api/export-zip", (_req, res) => {
    try {
      const rootDir = process.cwd();
      const filesToInclude: string[] = [
        "README.md",
        ".env.example",
        ".gitignore",
        "index.html",
        "metadata.json",
        "package.json",
        "tsconfig.json",
        "vite.config.ts",
        "server.ts",
        "data/found_items.json",
      ];

      const collectDir = (relDir: string) => {
        const absDir = path.join(rootDir, relDir);
        if (!fs.existsSync(absDir)) return;
        for (const entry of fs.readdirSync(absDir, { withFileTypes: true })) {
          const relPath = path.posix.join(relDir, entry.name);
          if (entry.isDirectory()) {
            collectDir(relPath);
          } else if (entry.isFile()) {
            filesToInclude.push(relPath);
          }
        }
      };

      collectDir("src");

      const entries: { name: string; data: Buffer }[] = [];
      for (const relPath of filesToInclude) {
        const absPath = path.join(rootDir, relPath);
        if (fs.existsSync(absPath) && fs.statSync(absPath).isFile()) {
          entries.push({
            name: relPath,
            data: fs.readFileSync(absPath),
          });
        }
      }

      const zipBuffer = buildZipBuffer(entries);
      res.setHeader("Content-Type", "application/zip");
      res.setHeader(
        "Content-Disposition",
        'attachment; filename="campus-lost-and-found.zip"'
      );
      res.setHeader("Content-Length", String(zipBuffer.length));
      res.send(zipBuffer);
    } catch (err) {
      const message =
        err instanceof Error ? err.message : "Failed to generate ZIP archive.";
      res.status(500).json({ error: message });
    }
  });

  if (process.env.NODE_ENV !== "production") {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(process.cwd(), "dist");
    app.use(express.static(distDir));
    app.get("*", (_req, res) => {
      res.sendFile(path.join(distDir, "index.html"));
    });
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`Campus Lost & Found server listening on http://0.0.0.0:${PORT}`);
  });
}

function crc32(buf: Buffer): number {
  let crc = 0xffffffff;
  for (let i = 0; i < buf.length; i++) {
    crc ^= buf[i];
    for (let j = 0; j < 8; j++) {
      crc = (crc >>> 1) ^ (crc & 1 ? 0xedb88320 : 0);
    }
  }
  return (crc ^ 0xffffffff) >>> 0;
}

function buildZipBuffer(files: { name: string; data: Buffer }[]): Buffer {
  const localChunks: Buffer[] = [];
  const centralChunks: Buffer[] = [];
  let offset = 0;

  for (const file of files) {
    const nameBuf = Buffer.from(file.name, "utf8");
    const crc = crc32(file.data);
    const compressed = zlib.deflateRawSync(file.data);

    const localHeader = Buffer.alloc(30);
    localHeader.writeUInt32LE(0x04034b50, 0);
    localHeader.writeUInt16LE(20, 4);
    localHeader.writeUInt16LE(0x0800, 6);
    localHeader.writeUInt16LE(8, 8);
    localHeader.writeUInt16LE(0, 10);
    localHeader.writeUInt16LE(0, 12);
    localHeader.writeUInt32LE(crc, 14);
    localHeader.writeUInt32LE(compressed.length, 18);
    localHeader.writeUInt32LE(file.data.length, 22);
    localHeader.writeUInt16LE(nameBuf.length, 26);
    localHeader.writeUInt16LE(0, 28);

    localChunks.push(localHeader, nameBuf, compressed);

    const centralHeader = Buffer.alloc(46);
    centralHeader.writeUInt32LE(0x02014b50, 0);
    centralHeader.writeUInt16LE(20, 4);
    centralHeader.writeUInt16LE(20, 6);
    centralHeader.writeUInt16LE(0x0800, 8);
    centralHeader.writeUInt16LE(8, 10);
    centralHeader.writeUInt16LE(0, 12);
    centralHeader.writeUInt16LE(0, 14);
    centralHeader.writeUInt32LE(crc, 16);
    centralHeader.writeUInt32LE(compressed.length, 20);
    centralHeader.writeUInt32LE(file.data.length, 24);
    centralHeader.writeUInt16LE(nameBuf.length, 28);
    centralHeader.writeUInt16LE(0, 30);
    centralHeader.writeUInt16LE(0, 32);
    centralHeader.writeUInt16LE(0, 34);
    centralHeader.writeUInt16LE(0, 36);
    centralHeader.writeUInt32LE(0, 38);
    centralHeader.writeUInt32LE(offset, 42);

    centralChunks.push(centralHeader, nameBuf);
    offset += localHeader.length + nameBuf.length + compressed.length;
  }

  const centralDir = Buffer.concat(centralChunks);
  const endRecord = Buffer.alloc(22);
  endRecord.writeUInt32LE(0x06054b50, 0);
  endRecord.writeUInt16LE(0, 4);
  endRecord.writeUInt16LE(0, 6);
  endRecord.writeUInt16LE(files.length, 8);
  endRecord.writeUInt16LE(files.length, 10);
  endRecord.writeUInt32LE(centralDir.length, 12);
  endRecord.writeUInt32LE(offset, 16);
  endRecord.writeUInt16LE(0, 20);

  return Buffer.concat([...localChunks, centralDir, endRecord]);
}

startServer().catch((err) => {
  console.error("Failed to start server:", err);
  process.exit(1);
});
