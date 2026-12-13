# Limits: robots, rate, and steps

Fetchers obey robots.txt and skip disallowed paths.
Fetchers allow at most 1 request per second per host.
A run fetches at most 20 pages.
The step budget stops a run after 40 steps, so a research question cannot loop forever.
When the step budget is exhausted the agent returns what it has and marks the run as truncated.
