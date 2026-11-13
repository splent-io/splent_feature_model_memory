from flask import render_template
from splent_io.splent_feature_model_memory import model_memory_bp


@model_memory_bp.route("/model_memory", methods=["GET"])
def index():
    return render_template("model_memory/index.html")
