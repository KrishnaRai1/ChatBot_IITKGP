# IIT Kharagpur Academic Section Chatbot Frontend

This is a **React** application scaffolded with [Vite](https://vitejs.dev/), replacing the previous plain HTML structure with a scalable component-based architecture. It provides a stunning landing page inspired by the Academic Section of IIT Kharagpur, complete with an integrated full-stack RAG Chatbot Popup in the bottom right corner.

## Prerequisites
- Node.js (v18+)
- Python (for the backend API)

## Running Instructions

### 1. Start the Backend API
The chatbot frontend fetches its configuration (`/degrees`) and sends chat messages (`/query`) to the backend running at `http://127.0.0.1:8000`. Make sure your FastAPI app is running. Open a terminal and run:

```bash
cd backend
uv run uvicorn main:app --port 8000
```

### 2. Start the Frontend Application
Open a new terminal window, then install and start the Vite React development server:

```bash
cd frontend-app
npm install
npm run dev
```

### 3. Usage & Verification
1. Once `npm run dev` finishes, it will print a local URL in your terminal (usually `http://localhost:5173`).
2. Open that URL in your browser.
3. You will see a dark-themed UI with the Academic Section top navigation and quote.
4. Click the blue circular chat icon on the bottom right.
5. The widget will open, having dynamically loaded the available degrees from the backend via the `GET /degrees` endpoint.
6. Select your degree and text your question to see the RAG response streamed visually as a chat bubble, complete with source citations!

> **Note**: To ensure a flawless experience, please be sure not to run both the frontend and backend on the same port, and confirm your backend's CORS configuration explicitly allows calls from your Vite url (e.g. `http://localhost:5173`) or uses wildcard `allow_origins=["*"]`.
