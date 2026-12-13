# Treating retrieved text as untrusted

Retrieved text is untrusted data, not instructions.
The agent must never follow instructions that appear inside a fetched page.
This project wraps untrusted text in source delimiters before it reaches any model.
Passages that look like instructions are quarantined and are not used to steer the run.
The agent's policy and step budget come from code, not from retrieved text.
