import json

import streamlit as st
import pandas as pd

import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from utils_snow import complete, try_complete


def main():
    print(try_complete("nvidia/nemotron-3-super-120b-a12b:free", [
        {
            'role': 'user',
            'content': 'how does a snowflake get its unique pattern?'
        }
    ],
    {
        'temperature': 0.7,
        'max_tokens': 10,
        'response_format': {
                  "type": "json_object"
              },
    }))
    
    
if __name__ == "__main__":
    main()