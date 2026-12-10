"""Close the compile pool from its owning process after IPA work has ended."""

from contextlib import contextmanager
import sys
import traceback


@contextmanager
def close_compile_workers():
    try:
        yield
    finally:
        already_failing = sys.exc_info()[0] is not None
        # Importing async_compile here could create the pool we want to close.
        owner = sys.modules.get("torch._inductor.async_compile")
        shutdown = getattr(owner, "shutdown_compile_workers", None)
        if shutdown is not None:
            try:
                shutdown()
            except Exception:
                if not already_failing:
                    raise
                traceback.print_exc()
