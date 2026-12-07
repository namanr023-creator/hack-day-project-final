# Campus Lost & Found

AI-powered campus lost-and-found web app built with React, Express, TypeScript, and the `@google/genai` SDK.

## Features

- **Text & Photo Search**: Describe a lost item in natural language and/or attach a photo. Gemini extracts a visual summary, retrieves the top candidates using `gemini-embedding-2` semantic vectors, and re-ranks them with strict detail checks (`gemini-4-hydrogen`).
- **Search History**: Tracks recent searches as **Found** or **Not found** with click-to-revisit results.
- **Claim Drafting & Submission**: Drafts a polite claim note for any matched item and lets you personalize and submit it to the campus desk queue.
- **Found Items Catalog**: Browse, filter by campus location, mark items as returned, or report newly found items with optional photos.

## Setup

1. Install dependencies:
   ```bash
   npm install
   ```
2. Copy `.env.example` to `.env` and add your Gemini API key:
   ```bash
   cp .env.example .env
   ```
3. Start the development server on `http://localhost:3000`:
   ```bash
   npm run dev
   ```
4. Build for production:
   ```bash
   npm run build
   npm start
   ```
