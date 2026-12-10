"""HTTP surface. The trading loop is a short sleep, not a model call."""

from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from nexttrade.config import load_settings
from nexttrade.engine import Desk

ROOT = Path(__file__).resolve().parents[2]
DIST = ROOT / "frontend" / "dist"


class PowerBody(BaseModel):
    level: str


def create_app(desk: Desk | None = None, start_loop: bool = True) -> FastAPI:
    settings = desk.settings if desk is not None else load_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.desk = desk or Desk(settings)
        if desk is None:
            app.state.desk.bootstrap()
        elif app.state.desk.result is None:
            app.state.desk.bootstrap()
        stop = asyncio.Event()
        app.state.stop = stop
        task = None
        if start_loop and settings.mode == "demo":

            async def _loop():
                while not stop.is_set():
                    started = time.perf_counter()
                    with app.state.desk.lock:
                        app.state.desk.step()
                    app.state.desk.monitor.loop_ms = (time.perf_counter() - started) * 1000.0
                    try:
                        await asyncio.wait_for(stop.wait(), timeout=settings.demo_poll_s)
                    except asyncio.TimeoutError:
                        pass

            task = asyncio.create_task(_loop())
        yield
        stop.set()
        if task is not None:
            await task

    app = FastAPI(title="NextTrade", version="0.1.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    def health():
        return {"ok": True, "live_trading": "hard_disabled", "mode": settings.mode}

    @app.get("/api/snapshot")
    def snapshot():
        with app.state.desk.lock:
            return app.state.desk.snapshot()

    @app.post("/api/control/kill")
    def kill():
        with app.state.desk.lock:
            app.state.desk.manual_kill()
        return {"ok": True}

    @app.post("/api/control/resume")
    def resume():
        with app.state.desk.lock:
            app.state.desk.manual_resume()
        return {"ok": True}

    @app.post("/api/control/power")
    def power(body: PowerBody):
        with app.state.desk.lock:
            app.state.desk.set_power(body.level)
            return {"ok": True, "power": app.state.desk.settings.power()}

    if DIST.exists():
        assets = DIST / "assets"
        if assets.exists():
            app.mount("/assets", StaticFiles(directory=assets), name="assets")

        @app.get("/")
        def index():
            return FileResponse(DIST / "index.html")
    else:

        @app.get("/")
        def index_missing():
            return {
                "message": "API is up. Build the dashboard with `cd frontend && npm install && npm run build`.",
                "snapshot": "/api/snapshot",
            }

    return app


app = create_app()
