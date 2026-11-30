AI Tool Usage Log (AI_USAGE.md)

Tools Used

Gemini: Used throughout the project to brainstorm architecture, draft initial Python scripts, set up the Streamlit dashboard, and debug runtime errors.
-------------
Where AI Helped Most

Drafting Boilerplate and UI Layout: Writing the 9-tab Streamlit app (app/streamlit_app.py), CLI argument parsers, and Plotly charts saved a lot of repetitive coding time so I could spend more time checking the model logic and constraints.

Writing Unit Test Templates: Helped quickly structure pytest files (tests/test_simulator.py and tests/test_optimiser.py) to verify seed determinism, daily labour minute limits, and locked-case restrictions.

Debugging Local Errors: Helped trace and fix a few practical issues during local runs, such as pandas Parquet metadata serialization errors, index alignment after dropping rows in demand forecasting, and sys.path imports when launching Streamlit.
-------------------------
Where AI Was Less Helpful

Heavy External Packages on Python 3.14: Early suggestions relied on external forecasting libraries that do not install cleanly on Python 3.14 on Windows. I had to replace them with clean, self-contained PyTorch implementations for the GRU, Temporal Fusion Transformer, and DLinear models.

Generic Text and Over-Complicated Math: Initial documentation drafts were wordy and filled with heavy mathematical notation. I had to strip them down into plain English bullet points that are practical to read and explain.
-----------------------------
Specific AI Suggestion Rejected (and Why)

What was suggested: In the first draft of the demand forecasting script (src/forecast/demand_model.py), Croston SBA predictions were written back into a NumPy array using raw DataFrame index positions after dropping missing target rows without resetting the index.

Why I rejected and fixed it: Dropping rows left gaps in the index labels up to 1,167,999 on a 1,166,400-row array, which caused an out-of-bounds IndexError. I rejected positional array indexing and replaced it with a safer groupby transform and explicit index resets.

Second rejection: For the Temporal Fusion Transformer (Module 04), instead of pulling in heavy third-party wrapper libraries, I chose a native PyTorch module with explicit variable selection gating, LSTM encoding, and multi-head attention so the entire repo runs reliably with standard dependencies.
--------------------
Verification and Ownership

I ran every module locally on Windows, verified all unit tests with pytest, inspected the generated CSV and Parquet outputs, and checked every metric and claim in the writeups directly against the code outputs.