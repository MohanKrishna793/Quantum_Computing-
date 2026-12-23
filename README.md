# Quantum Coin Flip / Random Bit Generator

A Streamlit dashboard that generates random bits by measuring a qubit in superposition, using the Qiskit Aer simulator, and checks them with statistical tests.

Quantum Computing Virtual Internship, Project 2 (Beginner). Author: Mohan Krishna Reddy Uppathi.

## How it works

1. A qubit starts in |0⟩.
2. A Hadamard gate puts it into superposition: (|0⟩ + |1⟩)/√2.
3. Measurement gives 0 or 1, each with probability 0.5.
4. The circuit is run once per requested bit, and every 8 bits form a number from 0 to 255.

## Features

- Choose any number of bits from 8 to 1,000,000
- Shannon entropy, chi-square test and runs test
- Bit distribution chart
- Preview of the first 50 numbers and CSV download of all of them

## Project files

| File | Purpose |
|---|---|
| `app.py` | Application code |
| `requirements.txt` | Pinned dependencies |
| `README.md` | Documentation |

## Run locally

Python 3.12 is recommended.

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then open the address shown in the terminal (usually http://localhost:8501).

## Deploy on Streamlit Cloud

1. Push the three files to a GitHub repository.
2. Create a new app and select `app.py` as the main file.
3. Under **Advanced settings**, choose Python 3.12.
4. Deploy.

Keep the pinned versions: newer Qiskit and Aer releases caused a segmentation fault in testing.

## Reading the results

- Entropy close to 1 means 0s and 1s are nearly balanced.
- A p-value above 0.05 is shown as "Passed": no significant imbalance or pattern was found. This does not prove randomness, and a fair source fails about 5% of the time.

## Limitations

- The simulator produces pseudo-random results, not physical quantum randomness.
- Hardware noise and readout bias are not modelled.
- Do not use the output for cryptography.

## Acknowledgements

- Quantum Computing Internship Projects Handbook, Project 2
- Reference notebook named in the handbook: Qiskit Community Tutorials, `random_number_generation.ipynb`
- AI assistance: Claude was used for deployment troubleshooting, the custom bit-count input, the presentation and this README
