# config.py
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_FOLDER = os.path.join(BASE_DIR, "static", "inputImages")
OUTPUT_FOLDER = os.path.join(BASE_DIR, "static", "outputImages")

PIXEL_SPACING_MM = 0.5
SLICE_THICKNESS_MM = 5.0