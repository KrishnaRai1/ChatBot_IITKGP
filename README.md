# IIT Kharagpur Academic Section Chatbot

This project is a full-stack web application featuring a highly responsive, modern React frontend interface and a FastAPI-based RAG (Retrieval-Augmented Generation) backend. It provides an intuitive platform for students to interact with a chatbot addressing university regulations based on their selected degree.

## Project Structure

- `/backend/`: FastAPI application containing the RAG logic, ChromaDB integration, and the exposed REST APIs.
- `/frontend-app/`: A complete React single-page application built with Vite, utilizing React Router, customized CSS variables, and communicating directly with the backend.

## Prerequisites

Before getting started, make sure you have the following installed on your machine:
- **Node.js** (v18 or higher) & **npm**
- **Python** (v3.9 or higher)
- **uv** (recommended for fast Python dependency management) or standard `pip`/`venv`.

---

## 1. Setting up the Backend

The backend runs on Python via FastAPI and serves the REST API on port `8000`.

### Step-by-step:
1. Open a new terminal.
2. Navigate to the `backend` directory:
   ```bash
   cd backend
   ```
3. Install the dependencies and start the API server. We recommend utilizing `uv` for this project based on the existing locks:
   ```bash
   uv run uvicorn main:app --port 8000 --reload
   ```
   *(Alternatively, configure your `venv` manually and use `pip install -r requirements.txt` followed by `uvicorn main:app --port 8000 --reload` if no `uv` is available).*

Once started, the backend API will be active at `http://127.0.0.1:8000`.
- Health Check: `http://127.0.0.1:8000/health`
- Degrees Config: `http://127.0.0.1:8000/degrees`

---

## 2. Setting up the Frontend

The frontend is a lightweight React application managed by Vite.

### Step-by-step:
1. Open a **second** terminal window.
2. Navigate to the frontend directory:
   ```bash
   cd frontend-app
   ```
3. Install the necessary NPM dependencies (including `react-router-dom`):
   ```bash
   npm install
   ```
4. Start the Vite development server:
   ```bash
   npm run dev
   ```

Vite will output a local URL (usually `http://localhost:5173/` or `5174`). Open this link in your web browser. 

## Development Flow

- Ensure **both** terminals remain running simultaneously to experience full functionality.
- The React application is configured to route all API calls (like fetching `VALID_DEGREES` and sending queries) dynamically to `http://127.0.0.1:8000/...`.
- **CORS Notice:** Ensure the backend `main.py` has CORS correctly set up if you intend to move this infrastructure from local `localhost` testing into production builds.

## Features Included
- **Dark/Light Mode:** Toggleable instantly. 
- **React Router System:** Clicking navbar connections shifts the view gracefully without pageloads.
- **RAG Chat Panel:** Located bottom-right, dynamically mapping responses with markdown arrays to provide explicit source citations for every RAG hit.
