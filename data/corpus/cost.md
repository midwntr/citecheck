# Cost

Each question uses about 6000 tokens across planning, writing, and verification.
The spending cap for one evaluation run is 2 dollars.
The deterministic mock model costs nothing because it makes no network calls.
A real model is priced per million tokens, so cost per question is tokens times the price.
Budget accounting multiplies token counts by a configurable price and stops a run at the cap.
