"""The live check of the model typed on reservations' booking form."""

from flask import render_template


def checker():
    return render_template("model_memory/checker.html")
