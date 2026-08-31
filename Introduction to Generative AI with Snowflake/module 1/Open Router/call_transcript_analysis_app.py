import json

import streamlit as st
import pandas as pd

import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from utils import complete


transcript = """
Customer: Hello

Agent: Hi there, I hope you're having a great day! To better assist you, could you please provide your first and last name and the company you are calling from?

Customer: Sure, my name is Jessica Turner and I'm calling from Mountain Ski Adventures.

Agent: Thanks, Jessica. What can I help you with today?

Customer: Well, we recently ordered a batch of XtremeX helmets, and upon inspection, we noticed that the buckles on several helmets are broken and won't secure the helmet properly.

Agent: I apologize for the inconvenience this has caused you. To confirm, is your order number 68910?

Customer: Yes, that's correct.

Agent: Thank you for confirming. I'm going to look into this issue and see what we can do to correct it. Would you prefer a refund or a replacement for the damaged helmets?

Customer: A replacement would be ideal, as we still need the helmets for our customers.

Agent: I understand. I will start the process to send out replacements for the damaged helmets as soon as possible. Can you please specify the quantity of helmets with broken buckles?

Customer: There are ten helmets with broken buckles in total.

Agent: Thank you for providing me with the quantity. We will expedite a new shipment of ten XtremeX helmets with functioning buckles to your location. You should expect them to arrive within 3-5 business days.

Customer: Thank you for your assistance, I appreciate it.

"""

prompt = """
    Summarize this transcript in less than 200 words. 
Put the product name, defect and summary in JSON format. 
"""


full_prompt = (
    prompt + transcript
)





def summarize():
    with st.container():
        st.header("JSON Summary")
        entered_text = st.text_area("Enter text",label_visibility="hidden",height=400,placeholder='Enter text. For example, a call transcript.')
        btn_summarize = st.button("Summarize",type="primary")
        if entered_text and btn_summarize:
            entered_text = entered_text.replace("'", "\\'")
            prompt = f"Summarize this transcript in less than 200 words. Put the product name, defect if any, and summary in JSON format: {entered_text}"
            cortex_prompt = "'[INST] " + prompt + " [/INST]'"
            cortex_response = complete("openai/gpt-oss-20b:free", cortex_prompt + transcript)
            st.json(cortex_response)
        # Safely parse the LLM text response into a JSON/dict object for Streamlit
            try:
                # Clean up code blocks if the model wrapped it in ```json ... ```
                clean_json_str = (
                    cortex_response.replace("```json", "")
                    .replace("```", "")
                    .strip()
                )
                json_data = json.loads(clean_json_str)
                st.json(json_data)
            except Exception:
            # Fallback if the model didn't return strict JSON
                st.write(cortex_response)

# Sidebar routing configuration
page_names_to_funcs = {"JSON Summary": summarize}

selected_page = st.sidebar.selectbox("Select", page_names_to_funcs.keys())
page_names_to_funcs[selected_page]()