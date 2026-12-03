from contextvars import ContextVar

# Request-scoped only. Contains explicitly authorized memory, never credentials.
MENTOR_CONTEXT = ContextVar('mindsync_mentor_context', default=None)
