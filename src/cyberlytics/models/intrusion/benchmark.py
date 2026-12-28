
import time

import numpy as np

from threadpoolctl import threadpool_limits


class InferenceBenchmark:

    def __init__(
        self,
        threads=2,
        repetitions=5,
    ):

        if repetitions < 1:
            raise ValueError("Invalid repetitions")

        self.threads = threads
        self.repetitions = repetitions

    def measure(
        self,
        pipeline,
        features,
        batch_size=1024,
    ):

        if batch_size < 1 or len(features) == 0:
            raise ValueError("Invalid benchmark batch")

        limit = min(batch_size, len(features))

        if hasattr(features, "iloc"):
            batch = features.iloc[:limit]
        else:
            batch = features[:limit]

        timings = []

        with threadpool_limits(limits=self.threads):

            pipeline.predict(batch)

            for _ in range(self.repetitions):

                started = time.perf_counter_ns()

                pipeline.predict(batch)

                elapsed = (
                    time.perf_counter_ns() - started
                ) / 1e6

                timings.append(elapsed)

        median_ms = float(np.median(timings))

        return {
            "batch_size": len(batch),
            "repetitions": self.repetitions,
            "threads": self.threads,
            "median_latency_ms": median_ms,
            "p95_batch_latency_ms": float(
                np.percentile(timings, 95)
            ),
            "minimum_latency_ms": float(
                np.min(timings)
            ),
            "amortized_latency_us": (
                median_ms * 1000 / len(batch)
            ),
            "records_per_second": (
                len(batch) * 1000 / median_ms
            ),
            "measurements_ms": timings,
        }
