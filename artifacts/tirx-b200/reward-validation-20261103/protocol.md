Before collecting fresh timings: validate on the two held-out implementations
per task listed in fresh.py (odd first SHA byte, excluded from calibration).
Use six interleaved, separately judged executions per source; compare medians
of rounds 1–3 and 4–6. Test same-source stability within a 5% target resolution
and the ordering of clearly different implementations. Also compare against
archived measurements to detect protocol drift. A baseline is not portable
across task/device/benchmark versions; an unexplained change across sessions
must not be silently accepted. No model calls, updates or training here.
