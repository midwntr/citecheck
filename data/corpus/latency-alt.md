# Latency: load-test report

A separate load test reports retrieval p95 latency of 200 milliseconds.
The difference from the replay measurement comes from a cold cache: the load test starts every run with an empty cache.
With the cache warmed the two measurements converge.
The load test also includes network fetch time, which the replay workload serves from disk.
