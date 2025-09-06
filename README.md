# 🚆 Auditory Looming & Time-to-Collision (TTC) Simulation

This project implements a **train-approach simulation** using auditory looming cues and time-to-collision (TTC) estimates.  
It demonstrates how changes in sound intensity and frequency can be used to classify approaching threats without requiring direct distance measurements.

---

## 🚀 Features

- Distance-free auditory looming calculation (based on decibels)  
- Ground-truth looming for validation (when distance is available)  
- Threat scoring system (0–5 scale)  
- Categorization: **NONE**, **LOW**, **MEDIUM**, **HIGH**  
- Full 1D train simulation with acceleration, deceleration, and visualization  

---

## 📐 Mathematical Formulation

### 1. Auditory Looming  
We approximate looming from the derivative of the logarithm of intensity. Since decibels are already a log scale, the formula becomes:

\[
L = 0.2303 \cdot \frac{\Delta dB}{\Delta t}
\]

where:
- \( \Delta dB \) is the change in sound level over time  
- \( 0.2303 = \ln(10)/10 \), the conversion factor from dB slope to natural log intensity slope  

---

### 2. Time-to-Collision (TTC)  
TTC is derived from looming as:

\[
TTC = \frac{2}{L}
\]

Special cases:
- If \( L \approx 0 \), then \( TTC \to \infty \) (no collision risk).  
- If \( L < 0 \), the object is receding.  

---

### 3. Threat Scoring  
TTC is mapped to a baseline threat level:

- \( TTC \leq 1 \) → Level 5 (**Critical**)  
- \( TTC \leq 2 \) → Level 4  
- \( TTC \leq 3 \) → Level 3  
- \( TTC \leq 5 \) → Level 2  
- \( TTC \leq 8 \) → Level 1  
- Otherwise → Level 0 (**Safe**)  

The score is then adjusted by frequency change to account for acceleration/deceleration.

---

## 📊 Visual Outputs

- Real-time track view of train position  
- Threat badge showing TTC and frequency change  
- Time series plots of TTC and threat score  

---

## 🔧 How to Run

1. Clone the repository:
   ```bash
   git clone https://github.com/adambrown06/Auditory-Looming-Sim.git
   cd Auditory-Looming-Sim

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Run the main script:
   ```bash
   python auditory_looming.py
   ```
---

## 🤖 Future Additions

- Multi-sensor fusion (visual + auditory looming)
- Variable train types and speed profiles
- Integration with machine learning classifiers

---

## 📚 References

- Daniel Raviv "Visual looming", Proc. SPIE 1825, Intelligent Robots and Computer Vision XI: Algorithms, Techniques, and Active Vision, (1 November 1992); https://doi.org/10.1117/12.131574
- Daniel Raviv "A Quantitive Approach to Looming", (April 1992); https://nvlpubs.nist.gov/nistpubs/Legacy/IR/nistir4808.pdf


## 👤 Author

Developed by Adam Brown
[LinkedIn](https://www.linkedin.com/in/adam-brown-007a70234/) • [GitHub](https://github.com/adambrown06)

---
