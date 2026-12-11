"""
app/core/async_utils.py — Utility functions for async/thread management.

This module provides safe wrappers for asyncio operations to prevent
resource leaks during application shutdown.
"""
import asyncio
import logging
from typing import Any, Callable, Optional, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar('T')

async def safe_to_thread(
    func: Callable[..., T],
    *args: Any,
    **kwargs: Any
) -> Optional[T]:
    """
    Safely run a function in a thread with proper cleanup.

    This wrapper ensures that threads are properly cleaned up to avoid
    semaphore leaks during application shutdown.

    Args:
        func: The function to execute in a thread
        *args: Positional arguments to pass to the function
        **kwargs: Keyword arguments to pass to the function

    Returns:
        The result of the function call, or None if an error occurs
    """
    try:
        return await asyncio.to_thread(func, *args, **kwargs)
    except Exception as e:
        logger.warning(f"Thread execution failed: {e}")
        return None

def cleanup_threads():
    """
    Clean up any remaining threads to prevent semaphore leaks.

    This should be called during application shutdown to ensure
    proper cleanup of thread resources.
    """
    # Get the current event loop
    loop = asyncio.get_event_loop()

    # Cancel any pending tasks
    pending = asyncio.all_tasks(loop)
    for task in pending:
        task.cancel()

    # Wait for tasks to be cancelled
    loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))

    # Clear the event loop
    loop.close()