from contextlib import asynccontextmanager
from fastapi import FastAPI
from mindsync.config import Settings
from mindsync.storage.migrations import migrate
from mindsync.storage.repository import Repository
from mindsync.simulator.seed import seed
from .context_service import SQLiteContextProvider
from .routes import router
from .backends import canonical_backend, invoke
from .evidence import router as evidence_router
from mindsync.mentor.routes import router as mentor_router


def create_app(settings=None, agent=None):
    settings = settings or Settings.from_env()
    backend = canonical_backend(settings.agent)
    injected_agent = agent
    if agent is None:

        async def agent(request, provider):
            return await invoke(request, provider, backend, settings.workflow)

    @asynccontextmanager
    async def lifespan(app):
        migrate(settings.db_path)
        if settings.seed_demo:
            seed(settings.db_path)
        # Readiness must not invoke the paid/remote provider or download models.
        from mindsync.rag.ingest import PROJECT_ROOT, KNOWLEDGE_DIR
        from mindsync.rag.index import MiniLMEncoder, load_index

        try:
            encoder = MiniLMEncoder(local_files_only=True)
            load_index(KNOWLEDGE_DIR, PROJECT_ROOT / "runtime/rag_index", encoder)
            model_dir = (
                encoder.cache_dir
                / "hub"
                / ("models--" + encoder.model_name.replace("/", "--"))
                / "snapshots"
                / encoder.model_revision
            )
            app.state.rag_ready = all(
                (model_dir / name).is_file()
                for name in ("model.safetensors", "tokenizer.json", "config.json")
            )
        except Exception:
            app.state.rag_ready = False
        app.state.mentor = None
        if __import__('os').getenv('MINDSYNC_MENTOR_ENABLED','true').lower() == 'true':
            from mindsync.mentor.store import MentorStore
            from mindsync.mentor.service import MentorService
            import os
            async def mentor_reply(request, provider):
                if injected_agent is not None:
                    return await injected_agent(request, provider)
                return await invoke(request, provider, backend, 'adaptive')
            try:
                mentor_path = settings.db_path.with_name(settings.db_path.stem+'-mentor.db')
                store = MentorStore(mentor_path, key=os.getenv('MINDSYNC_MENTOR_KEY'))
                push = None
                if os.getenv('MINDSYNC_VAPID_SUBJECT'):
                    try:
                        from mindsync.mentor.push import PushDelivery
                        push = PushDelivery(mentor_path.with_suffix('.vapid.pem'),os.environ['MINDSYNC_VAPID_SUBJECT'])
                    except (ImportError,ValueError,OSError):
                        pass  # State explicitly reports Web Push unavailable; in-app calls still work.
                app.state.mentor = MentorService(store,app.state.repository,app.state.context,mentor_reply,backend=backend,push=push)
                await app.state.mentor.start()
            except (ValueError, OSError, RuntimeError):
                # Preserve the existing app if the optional mentor store/key fails.
                app.state.mentor = None
        try:
            yield
        finally:
            if app.state.mentor:
                await app.state.mentor.close()

    app = FastAPI(
        title="MindSync AI — simulated wellbeing prototype", lifespan=lifespan
    )
    app.state.settings = settings
    app.state.repository = Repository(settings.db_path)
    app.state.context = SQLiteContextProvider(
        app.state.repository, settings.stale_after_minutes
    )
    app.state.agent = agent
    app.state.injected_agent = injected_agent is not None
    app.state.backend = backend
    app.state.rag_ready = False
    app.state.mentor = None
    @app.middleware('http')
    async def new_health_data(request, call_next):
        response = await call_next(request)
        if request.url.path.startswith('/api/mentor/'):
            response.headers['Cache-Control']='no-store'
            response.headers['Pragma']='no-cache'
        if request.method=='POST' and response.status_code < 400 and (request.url.path=='/telemetry' or request.url.path.endswith('/simulate')):
            if request.app.state.mentor:
                request.app.state.mentor.signal()
        return response
    app.include_router(router)
    app.include_router(evidence_router)
    app.include_router(mentor_router)
    return app


app = create_app()
