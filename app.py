from flask import Flask, render_template
import csv

app = Flask(__name__)

@app.route("/")
def index():
    records = []

    try:
        with open("Attendance.csv", "r") as f:
            reader = csv.reader(f)
            next(reader)  # skip header
            for row in reader:
                records.append(row)
    except FileNotFoundError:
        pass

    return render_template("index.html", records=records)

if __name__ == "__main__":
    app.run(debug=True)
