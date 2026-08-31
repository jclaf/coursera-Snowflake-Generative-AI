import json

import streamlit as st
import pandas as pd

import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from utils import complete

st.set_page_config(layout='wide')

transcript_example = f"""Agent: Hello, how can I assist you today? 
Customer: Hi, I recently bought the XYZ-2000 vacuum cleaner and it's not working properly. 
Agent: I'm sorry to hear that. Could you please describe the issue? 
Customer: Sure, when I turn it on, it makes a strange noise and doesn't suck up dirt like it should. 
Agent: It sounds like a motor issue. Have you checked if there's any blockage in the vacuum? 
Customer: Yes, I've checked and there's no blockage. 
Agent: Alright, it seems like the motor might be defective. 
I'll arrange for a replacement motor to be sent to you. 
Customer: Thank you, that would be great. 
Agent: You're welcome. It should arrive within the next few days. 
If you have any other issues, feel free to contact us. 
Customer: Okay, thanks for your help. 
Agent: You're welcome. Have a great day!"""




def summarize(model_name):
    with st.container():
        st.header("JSON Summary")
        entered_text = st.text_area("Enter text",label_visibility="hidden",height=400,placeholder='Enter text. For example, a call transcript.')
        btn_summarize = st.button("Summarize",type="primary")
        if entered_text and btn_summarize:
            entered_text = entered_text.replace("'", "\\'")
            prompt = f"Summarize this transcript in less than 200 words. Put the product name, defect if any, and summary in JSON format: {entered_text}"
            cortex_prompt = "'[INST] " + prompt + " [/INST]'"
            cortex_response = complete(model_name, cortex_prompt)
            st.write(cortex_response)
        # # Safely parse the LLM text response into a JSON/dict object for Streamlit
        #     try:
        #         # Clean up code blocks if the model wrapped it in ```json ... ```
        #         clean_json_str = (
        #             cortex_response.replace("```json", "")
        #             .replace("```", "")
        #             .strip()
        #         )
        #         json_data = json.loads(clean_json_str)
        #         st.json(json_data)
        #     except Exception:
        #     # Fallback if the model didn't return strict JSON
        #         st.write(cortex_response)


def translate(model_name):
    supported_languages = {'German':'de','French':'fr','Korean':'ko','Portuguese':'pt','English':'en','Italian':'it','Russian':'ru','Swedish':'sv','Spanish':'es','Japanese':'ja','Polish':'pl'}
    
    sorted_langs = dict(sorted(supported_languages.items()))
    lang_keys = list(sorted_langs.keys())
    
    default_from = "English"
    default_from_index = (
        lang_keys.index(default_from) if default_from in lang_keys else 0
    )
    
    with st.container():
        st.header("Translate with OpenRouter")
        col1,col2 = st.columns(2)
        with col1:
            from_language = st.selectbox('From',lang_keys, index=default_from_index)
        with col2:
            to_language = st.selectbox('To',lang_keys)
        entered_text = st.text_area("Enter text",label_visibility="hidden",height=400,placeholder='Enter text. For example, a call transcript.')
        btn_translate = st.button("Translate",type="primary")
        if entered_text and btn_translate:
            entered_text = entered_text.replace("'", "\\'")
            prompt = f"Translate this transcript from {supported_languages[from_language]} to {supported_languages[to_language]} : {entered_text}"
            cortex_prompt = "'[INST] " + prompt + " [/INST]'"
            cortex_response = complete(model_name, cortex_prompt)
            st.write(cortex_response)

def sentiment_analysis(model_name):
    with st.container():
        st.header("Sentiment Analysis")
        entered_text = st.text_area("Enter text",label_visibility="hidden",height=400,placeholder='Enter text. For example, a call transcript.')
        btn_sentiment = st.button("Analyze Sentiment",type="primary")
        if entered_text and btn_sentiment:
            entered_text = entered_text.replace("'", "\\'")
            prompt = f"Analyze the sentiment of this transcript and return the result in JSON format: {entered_text}"
            cortex_prompt = "'[INST] " + prompt + " [/INST]'"
            cortex_response = complete(model_name, cortex_prompt)
            st.caption("Score is between -1 and 1; -1 = Most negative, 1 = Positive, 0 = Neutral")
            st.write(cortex_response)

# Sidebar routing configuration


def main():
    st.sidebar.title("Call Transcripts Analytics App")
    st.sidebar.markdown(
        "This app allows you to perform various analytics on call transcripts using OpenRouter."
    )
    
    # --- Sélecteur de modèle dans la barre latérale ---
    available_models = {
        "GPT OSS 20B (Free)": "openai/gpt-oss-20b:free",
        "LiquidAI: LFM2.5-2.6B (Free)": "liquid/lfm-2.5-2.6b:free",
        "Google: Gemma 4 31B (Free)": "google/gemma-4-31b-it:free",
    }

    selected_model_label = st.sidebar.selectbox(
        "Choose Model", list(available_models.keys())
    )
    active_model = available_models[selected_model_label]

    st.sidebar.markdown("---")  # Petite ligne de séparation
    
    page_names_to_funcs = {
        "JSON Summary": summarize,
        "Translate": translate,
        "Sentiment Analysis": sentiment_analysis,
    }

    selected_page = st.sidebar.selectbox("Select", page_names_to_funcs.keys())
    page_names_to_funcs[selected_page](active_model)

if __name__ == "__main__":
  main()