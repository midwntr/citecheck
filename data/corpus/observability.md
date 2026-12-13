# Observability

The project was started in 2023.
Every run logs a trace id that ties its steps together.
Each step records the tool, an input hash, and a duration.
Logs are retained for 30 days.
A failure record includes the failing claim and the verdict that rejected it.
