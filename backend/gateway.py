from fastapi import FastAPI, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import httpx
import itertools
import logging
from ports_config import BACKEND_INSTANCES, GATEWAY_PORT, GATEWAY_HOST

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("Gateway")

app = FastAPI(title="Backend Gateway / Load Balancer")

# Enable CORS for the gateway
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Setup round-robin iterator for backends
backend_urls = [f"http://127.0.0.1:{inst['port']}" for inst in BACKEND_INSTANCES]
backend_cycle = itertools.cycle(backend_urls)

client = httpx.AsyncClient()

@app.on_event("shutdown")
async def shutdown_event():
    await client.aclose()

@app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"])
async def gateway_proxy(request: Request, path: str):
    """
    Proxies all requests to the next backend in the round-robin sequence.
    """
    target_url = next(backend_cycle)
    full_url = f"{target_url}/{path}"
    
    # Get the request body
    body = await request.body()
    
    # Forward the request
    try:
        logger.info(f"Forwarding {request.method} /{path} -> {full_url}")
        
        response = await client.request(
            method=request.method,
            url=full_url,
            content=body,
            headers=dict(request.headers),
            params=request.query_params,
            timeout=60.0 # LLM calls can be slow
        )
        
        return httpx_to_fastapi_response(response)
        
    except httpx.RequestError as exc:
        logger.error(f"Error forwarding request to {full_url}: {exc}")
        raise HTTPException(status_code=502, detail="Gateway error: Unable to reach worker backend.")

def httpx_to_fastapi_response(resp: httpx.Response):
    """Utility to convert httpx response to a FastAPI-friendly response."""
    from fastapi.responses import Response
    
    # Filter headers to avoid conflicts
    excluded_headers = ["content-encoding", "content-length", "transfer-encoding", "connection"]
    headers = {k: v for k, v in resp.headers.items() if k.lower() not in excluded_headers}
    
    return Response(
        content=resp.content,
        status_code=resp.status_code,
        headers=headers,
        media_type=resp.headers.get("content-type")
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=GATEWAY_HOST, port=GATEWAY_PORT)
