import os
import sys
from pathlib import Path

import streamlit as st
from dotenv import dotenv_values


ROOT = Path(__file__).resolve().parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from phoenix.ui.chat import render_chat


st.set_page_config(page_title="Phoenix · Stock research", page_icon="🔥", layout="wide")

if "PHOENIX_MODE" not in os.environ:
    settings = dotenv_values(ROOT / ".env", interpolate=False)
    if settings.get("PHOENIX_MODE") == "development":
        for key, value in settings.items():
            if value and (key.startswith("PHOENIX_") or key in ("GEMINI_API_KEY", "GROQ_API_KEY", "SEC_CONTACT_EMAIL")):
                os.environ.setdefault(key, value)

st.html(ROOT / "src" / "phoenix" / "ui" / "styles.css")
render_chat()
