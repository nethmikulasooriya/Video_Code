

\# VideoCode



VideoCode is a Python-based desktop tool that extracts and reconstructs source code from programming tutorial videos using OCR and screen capture.



\## Features



\- Select a specific screen area to capture.

\- Automatically capture screen frames.

\- Detect stable code states.

\- Extract code using OCR.

\- Reconstruct code from captured frames.

\- Copy or save the extracted code.



\## Technologies Used



\- Python

\- OpenCV

\- Tesseract OCR

\- MSS

\- Tkinter



\## Project Status

Currently under development (Milestone 4b).

## OCR Filtering & Heuristic Thresholds

The reconstruction pipeline uses heuristic thresholds to filter OCR noise and flag uncertain lines:
- **Ephemeral Low-Confidence Filter (`0.35` / `0.70`)**: Lines observed in only a single snapshot with an average OCR confidence below `0.35` are discarded as ephemeral blur or transient rendering artifacts, unless they appear in the final snapshot with confidence `>= 0.70` (preserved as the last typed line).
- **Symbol Soup Filter (`40%`)**: Lines where alphanumeric characters make up less than `40%` of all non-whitespace characters are removed as OCR noise. An explicit whitelist protects valid standalone code punctuation and JSX tokens (e.g., `+`, `-`, `>`, `<`, `/`, `=>`, `/>`, `</>`, `*/`, `{/*`, `*/}`, `==`, `!=`, `::`).
- **Calibration & Tuning Note**: These thresholds (`0.35`, `0.70`, and `40%`) were tuned directly on these same recorded sessions. On real-world video frames (`session1`), completely correct lines of code have confidence scores as low as `0.23` (e.g., `import express from 'express';`), while some wrong lines receive confidence scores up to `1.00`.
- **Dropped Lines Tracking (`removed.txt`)**: Any line removed by the noise filter or sideways scrolling deduction is saved to `removed.txt` in the session directory with its text, confidence score, and discard rule. The GUI status bar notifies the user whenever lines are removed.
- **Known Side-Effects**: Normalization rules such as dot cleanup turn `"a . b"` into `"a.b"`.




