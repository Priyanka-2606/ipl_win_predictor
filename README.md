# IPL Win Predictor

A Streamlit app that shows the win probability of the chasing team in an IPL match, ball by ball. An XGBoost model predicts the probability, and a live graph, the key numbers and a table update as the innings progresses.

## Features
- Select any match from the test data
- Drag the **Ball step** slider or press **Play live** to watch the win probability change ball by ball
- Live matplotlib graph, metrics (balls bowled, runs left, wickets left, win probability) and a ball-by-ball table

## Files
- `app.py` - the Streamlit app
- `win_pipeline.pkl` - the trained XGBoost model
- `test_matches.csv` - ball-by-ball data for the test matches
- `requirements.txt` - Python libraries and exact versions

## Run it on your computer
1. Install Python 3.13
2. Install the libraries:
   ```
   pip install -r requirements.txt
   ```
3. Start the app:
   ```
   python -m streamlit run app.py
   ```

## Note
The model file is saved with the library versions in `requirements.txt`. Use those exact versions, otherwise loading the model can fail with an "input stream corrupted" error.
