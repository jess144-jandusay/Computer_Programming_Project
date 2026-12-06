
# REN-02 Turbulence Load Stress Research Project

## Project Information

**Project Title:** Analysis of Wind Variability and Structural Vibration and Loads in a 45 kW Wind Turbine

**Student Number:** TUPM-26-4304

**Topic:** REN-02 Turbulence Load Stress

**Course:** Computer Programming 1

## Project Description

This project is a Flask-based research dashboard for examining associations between wind speed, tower bending moments, and nacelle acceleration measurements in a wind turbine.

It includes user registration, login, dataset inspection, statistical analysis, visualizations, and interactive animations.

## Dataset

Björkö Wind Turbine Version 1 (45 kW) Structural Health Monitoring Dataset.

Source:
https://zenodo.org/records/8229534

License:
Creative Commons Attribution 4.0 International, subject to the dataset record.

## Main Research Variables

- WS30: Wind speed at 30 m
- WSN: Nacelle wind speed
- TMBNS: Tower base moment, North-South
- TMBEW: Tower base moment, East-West
- NAX1: Nacelle acceleration, X direction
- NAZ1: Nacelle acceleration, vertical direction

Verify channel definitions and units against the sensor metadata before interpreting results.

## Technologies

- Python
- Flask
- Flask-SQLAlchemy
- Flask-Login
- Flask-WTF
- Pandas
- NumPy
- SciPy
- Matplotlib
- Seaborn
- Plotly
- SQLite
- HTML
- CSS
- JavaScript

## Installation

1. Clone or download this repository.
2. Open the project folder in VS Code.
3. Create a virtual environment:

   python -m venv venv

4. Activate it on Windows:

   .\venv\Scripts\Activate

5. Install dependencies:

   pip install -r requirements.txt

6. Obtain the dataset from the official Zenodo record.
7. Place the required CSV files in the data folder.
8. Configure the Flask secret key.
9. Run:

   python app.py

10. Open:

    http://127.0.0.1:5000

## Project Features

- User registration and authentication
- Protected research dashboard
- Dataset preview and inspection
- Descriptive statistics
- Correlation analysis
- Wind-condition comparison
- Three static graphs
- Two interactive animations
- CSV export

## Research Limitations

The dataset represents one turbine. Statistical associations do not prove causation. Structural fatigue conclusions require suitable load measurements and an appropriate engineering model.

## Author

TUPM-26-4304