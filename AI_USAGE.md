# AI Tool Usage Log (`AI_USAGE.md`)

## 1. Tools Used
* Gmini / LLM Assistant: Used for structuring the mathematical notation in `PROBLEM.md`, drafting initial scaffolding for the simulator and Streamlit web app, and cross-checking statistical and operations research formulations.

## 2. Where AI Helped Most
* **Rapid UI and Boilerplate Scaffolding:** Generating the 9-tab Streamlit layout (`app/streamlit_app.py`) and configuration loaders saved several hours of repetitive frontend coding, allowing more time to focus on statistical censoring analysis, model calibration, and CP-SAT constraint design.
* **Test Case Enumeration:** Suggesting edge-case checks for `pytest` (such as verifying zero discrepancies when all 8 error mechanisms are ablated and confirming book-to-physical stock resets after cycle counts).
* **Critiquing Formulations:** Acting as a sceptical operations researcher to stress-test the economic value tree and identify edge cases in the 90-day compliance rule.

## 3. Where AI Was Least Helpful
* **Library Version Compatibility:** Initial dependency suggestions included packages incompatible with newer Python builds, requiring manual inspection and native PyTorch implementation for clean local execution.
* **Domain Calibration:** Default parameter suggestions for retail error rates were overly uniform across departments; I manually calibrated them using empirical category-level findings from DeHoratius & Raman (2008) and Gruen & Corsten (2007).

## 4. Example of AI Output Rejected (and Why)
* **What the AI suggested:** In an initial draft of the workforce scheduling model (Module 06), the AI modelled the 4-minute aisle setup time as a simple per-item additive penalty without binary aisle-opening decision variables ($y_{a,d}$ and $u_{a,w,d}$), effectively turning the problem into a separable knapsack problem.
* **Why I rejected it:** The problem specification explicitly defines a non-separable 4-minute setup cost incurred once per aisle visited per day. A linear per-SKU approximation fails to capture aisle-bundling economics—where counting several moderate-value SKUs in an already-open aisle beats walking to a distant aisle for a single high-value SKU. I rejected that formulation and implemented exact binary linking constraints ($z_{i,w,d} \le u_{a(i),w,d} \le y_{a(i),d}$) in both OR-Tools CP-SAT and MILP.

## 5. Ownership and Citation Verification
I have personally reviewed, tested, and verified every line of code, mathematical equation, and quantitative claim in this repository. Every academic and industry reference cited in the writeup (including DeHoratius & Raman 2008; DeHoratius et al. 2023; Lim et al. 2021; Zeng et al. 2023; Elmachtoub & Grigas 2022; and Gruen & Corsten 2007) has been directly checked against the original published papers.