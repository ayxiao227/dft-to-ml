"""Linux allocation preflights, scoped data-segment cap and peak RSS telemetry."""

import resource
import sys
from contextlib import contextmanager
from pathlib import Path

MIB = 1024**2


def _available_ram():
    """Read host availability and the tightest visible ancestor cgroup headroom."""
    bounds = []
    if sys.platform != "linux":
        return bounds
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                bounds.append(int(line.split()[1]) * 1024)
        for line in Path("/proc/self/cgroup").read_text().splitlines():
            _, controllers, group = line.split(":", 2)
            if not controllers:
                root = Path("/sys/fs/cgroup")
                limit, current = "memory.max", "memory.current"
            elif "memory" in controllers.split(","):
                root = Path("/sys/fs/cgroup/memory")
                limit, current = "memory.limit_in_bytes", "memory.usage_in_bytes"
            else:
                continue
            path = (root / group.lstrip("/")).resolve()
            while path.is_relative_to(root):
                if (path / limit).is_file():
                    maximum = (path / limit).read_text().strip()
                    if maximum != "max":
                        bounds.append(
                            max(0, int(maximum) - int((path / current).read_text()))
                        )
                path = path.parent
    except (OSError, ValueError):
        pass  # Some containers expose only /proc/meminfo.
    return bounds


def check_allocation(size, memory_mb, purpose):
    if size > memory_mb * MIB:
        raise ValueError(
            f"{purpose} exceeds configured memory budget ({memory_mb} MiB)"
        )
    if any(size > available for available in _available_ram()):
        raise ValueError(f"{purpose} exceeds available host/cgroup memory")


@contextmanager
def memory_limit(settings):
    """Preserve the hard limit. RLIMIT_DATA leaves library address reservations alone."""
    if sys.platform != "linux" or not settings.get("enforce_os_limit", False):
        yield
        return
    soft, hard = resource.getrlimit(resource.RLIMIT_DATA)
    limits = [settings["memory_mb"] * MIB]
    limits.extend(v for v in (soft, hard) if v != resource.RLIM_INFINITY)
    resource.setrlimit(resource.RLIMIT_DATA, (min(limits), hard))
    try:
        yield
    finally:
        resource.setrlimit(resource.RLIMIT_DATA, (soft, hard))


def peak_rss_kib():
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value // 1024 if sys.platform == "darwin" else value
