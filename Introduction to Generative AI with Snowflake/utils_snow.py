import os
from dotenv import load_dotenv
from openai import OpenAI
import json
import uuid

load_dotenv()

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
)

"""Simule SNOWFLAKE.CORTEX.COMPLETE localement via OpenRouter."""
def complete(model_name, text_prompt, options=None):
  # Mappe "mistral-7b" vers le nom exact requis par OpenRouter
  if options is None:
    options = {
        "temperature": 0,
        "top_p": 0,
        "max_tokens": 4096,
        # "guardrails": False,
        "response_format": None,
    }
  
  list_opt = {}
  for opt, val in options.items():
    if opt not in ["temperature", "max_tokens", "top_p", "guardrails", "response_format"]:
      raise ValueError(f"Invalid option: {opt}. Allowed options are: temperature, max_tokens, top_p, guardrails, response_format.")
    else:
      if opt == "temperature":
        if not (0 <= options[opt] <= 1):
          raise ValueError(f"Invalid value for temperature: {options[opt]}. Must be between 0 and 1.")
        list_opt[opt] = val
      elif opt == "max_tokens":
        if not (1 <= options[opt] <= 8192):
          raise ValueError(f"Invalid value for max_tokens: {options[opt]}. Must be between 1 and 8192.")
        list_opt[opt] = val
      elif opt == "top_p":
        if not (0 <= options[opt] <= 1):
          raise ValueError(f"Invalid value for top_p: {options[opt]}. Must be between 0 and 1.")
        list_opt[opt] = val
      # elif opt == "guardrails":
      #   if not isinstance(options[opt], bool):
      #     raise ValueError(f"Invalid value for guardrails: {options[opt]}. Must be TRUE or FALSE (boolean).")
      #   # Note: Cortex Guard est géré par Snowflake, on l'isole ou on l'ignore si non supporté par OpenRouter
      #   list_opt[opt] = val
      elif opt == "response_format":
        # Snowflake l'attend sous forme de schéma/objet
        list_opt[opt] = val
  try:
    api_options = list_opt.copy()
    if isinstance(text_prompt, list):
      messages = text_prompt  # Si c'est déjà une liste (avec system + user)
    else:
      messages = [{"role": "user", "content": text_prompt}]
    response = client.chat.completions.create(
        model=model_name,
        messages=messages,
        **(api_options or {})
    )
    return response.choices[0].message.content
  except Exception as e:
    return (
        f"API Error (possibly rate-limited): {e}\nTry waiting a moment or"
        " switching to another free model string."
    )
    
"""Simule SNOWFLAKE.CORTEX.TRY_COMPLETE localement via OpenRouter pour les gros modèles."""
def try_complete(model_name, messages, options=None):
  if options is None:
    options = {
        "temperature": 0,
        "top_p": 0,
        "max_tokens": 4096,
        "guardrails": False,
        "response_format": None,
    }
  
  list_opt = {}
  for opt, val in options.items():
    if opt not in ["temperature", "max_tokens", "top_p", "guardrails", "response_format"]:
      raise ValueError(f"Invalid option: {opt}. Allowed options are: temperature, max_tokens, top_p, guardrails, response_format.")
    else:
      if opt == "temperature":
        if not (0 <= options[opt] <= 1):
          raise ValueError(f"Invalid value for temperature: {options[opt]}. Must be between 0 and 1.")
        list_opt[opt] = val
      elif opt == "max_tokens":
        if not (1 <= options[opt] <= 8192):
          raise ValueError(f"Invalid value for max_tokens: {options[opt]}. Must be between 1 and 8192.")
        list_opt[opt] = val
      elif opt == "top_p":
        if not (0 <= options[opt] <= 1):
          raise ValueError(f"Invalid value for top_p: {options[opt]}. Must be between 0 and 1.")
        list_opt[opt] = val
      elif opt == "guardrails":
        if not isinstance(options[opt], bool):
          raise ValueError(f"Invalid value for guardrails: {options[opt]}. Must be TRUE or FALSE (boolean).")
        # Note: Cortex Guard est géré par Snowflake, on l'isole ou on l'ignore si non supporté par OpenRouter
        list_opt[opt] = val
      elif opt == "response_format":
        # Snowflake l'attend sous forme de schéma/objet
        list_opt[opt] = val
  
   
  try:
    api_options = list_opt.copy()
    # api_options.pop("guardrails", None)
    
    response = client.chat.completions.create(
        model=model_name,
        messages=messages,
        **(api_options or {}),
    )
    message_obj =response.choices[0].message
    raw_content = getattr(message_obj, "content", None)
    
    # Si content est None, on vérifie si le modèle a renvoyé autre chose (ex: function/tool calls)
    if raw_content is None and hasattr(message_obj, "function_call"):
        raw_content = str(message_obj.function_call)
    elif raw_content is None:
        raw_content = str(message_obj)
        
    if "response_format" in options and options["response_format"] is not None:
      try:
        return json.loads(raw_content)
      except json.JSONDecodeError:
        # Fallback si le modèle renvoie du texte non parsable malgré la consigne
        return {"response": raw_content}

    # 2. Si aucune option n'est spécifiée -> retourne une string simple
    if not options:
      return raw_content
    

    # 3. Si des options sont données mais pas response_format -> retourne l'objet structuré complet
    return {
        "choices": [{
            "messages": raw_content
        }],
        "created": response.created,
        "model": response.model,
        "usage": {
            "completion_tokens": response.usage.completion_tokens,
            "prompt_tokens": response.usage.prompt_tokens,
            "total_tokens": response.usage.total_tokens,
        },
    }
  except Exception as e:
      return (
          f"API Error (possibly rate-limited): {e}\nTry waiting a moment or"
          " switching to another free model string."
      )
      
      
"""Simule SNOWFLAKE.CORTEX.CLASSIFY_TEXT localement via OpenRouter."""
def classify_text(model_name, text_prompt, list_of_categories, options=None):
  if options is None:
      options = {}
  
  task_instruction = ""
  for key,val in options.items():   
    if key == "task_description":
      task_instruction = f"task_description:\n{val}\n\n"
  
  categories_desc = []
  for cat in list_of_categories:
    if isinstance(cat, dict):
      label = cat.get("label")
      description = cat.get("description", "")
      examples = cat.get("examples", [])
    else :
      label = cat  # Si c'est juste une string comme 'refund'
      description = ""
      examples=[]
      
    cat_str = f"- Category Label: {label}"
    if description:
      cat_str += f"\n  Description: {description}"
    if examples:
      cat_str += f"\n  Examples: {', '.join(examples)}"
     
    categories_desc.append(cat_str)

  categories_formatted = "\n".join(categories_desc)
    
  messages = [
      {
          "role": "system",
          "content": (
              f"{task_instruction}"
              "You are a text classification system. Classify the input text into one of the following categories, "
              "paying close attention to their labels, descriptions, and examples:\n\n"
              f"{categories_formatted}\n\n"
              "Return only the resulting label or a clean JSON response."
          ),
      },
      {"role": "user", "content": text_prompt},
  ]
  
  try:
    response = client.chat.completions.create(
      model=model_name,
      messages=messages,
      # **(options or {}),
    )
    return response.choices[0].message.content
  except Exception as e:
      return (
          f"API Error (possibly rate-limited): {e}\nTry waiting a moment or"
          " switching to another free model string."
      )

"""Simule SNOWFLAKE.CORTEX.CLASSIFY_TEXT localement via OpenRouter."""
def count_tokens(model_name, text_prompt):
    try:
        response = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": text_prompt}],
        )
        return response.usage.total_tokens
    except Exception as e:
        return (
            f"API Error (possibly rate-limited): {e}\nTry waiting a moment or"
            " switching to another free model string."
        )
        
        
def translate(model_name, text_prompt, from_lang, to_lang):
  if from_lang and from_lang not in [None,"en", "fr", "de", "es", "it", "pt", "ru", "ja", "ko", "sv", "pl"]:
    raise ValueError(f"Unsupported source language: {from_lang}. Supported languages are: en, fr, de, es, it, pt, ru, ja, ko, sv, pl.")
  if to_lang not in ["en", "fr", "de", "es", "it", "pt", "ru", "ja", "ko", "sv", "pl"]:
    raise ValueError(f"Unsupported source language: {to_lang}. Supported languages are: en, fr, de, es, it, pt, ru, ja, ko, sv, pl.")

  prompt=""
  if from_lang:
    prompt = f"Translate this transcript from {from_lang} to {to_lang} : {text_prompt}"
  else:
    prompt = f"Translate this transcript to {to_lang} : {text_prompt}"
  cortex_prompt = "'[INST] " + prompt + " [/INST]'"
  return complete(model_name, cortex_prompt)

def sentiment(model_name,text_prompt):
  prompt = f"Analyze the sentiment of this transcript and return a JSON object with the sentiment and a confidence score: {text_prompt}"
  cortex_prompt = "'[INST] " + prompt + " [/INST]'"
  return complete(model_name, cortex_prompt)

def summarize(model_name,text_prompt):
  prompt = f"Summarize this transcript in less than 200 words. Put the product name, defect if any, and summary in JSON format: {text_prompt}"
  cortex_prompt = "'[INST] " + prompt + " [/INST]'"
  return complete(model_name, cortex_prompt)



"""Limiter j'ai decider de simuler un finetuning snowflake localement. 
  On ne fait pas de vrai finetuning, on simule juste la création d'un job et le statut."""

"""Simule SNOWFLAKE.CORTEX.FINETUNE('CREATE', '<name>','<base_model>','<training_data_query>','<options>') localement."""
def finetune_create(name, model_name, train, eval=None,options=None):
  
  if eval is None:
    try:
      train, eval = train.random_split(weights=[0.8, 0.2], seed=42)
    except AttributeError:
      # Si c'est un DataFrame Pandas, on peut faire un sample
      eval = train.sample(frac=0.2, random_state=42)
      train = train.drop(eval.index)
    
  if options is None:
    options = {
      "max_epochs" : 10
    }
    
  list_opt = {}
  for opt, val in options.items():
    if opt not in ["max_epochs"]:
      raise ValueError(f"Invalid option: {opt}. Allowed options are: max_epochs.")
    else:
      if opt == "max_epochs":
        if not (1 <= options[opt] <= 10):
          raise ValueError(f"Invalid value for max_epochs: {options[opt]}. Must be between 1 and 10.")
        list_opt[opt] = val
        
  # Génération d'un faux Job ID unique (exactement comme Snowflake le fait)
  job_id = f"job_{uuid.uuid4().hex[:8]}"

  print(f"--- [MOCK SNOWFLAKE FINETUNE] ---")
  print(f"Model Name     : {name}")
  print(f"Base Model     : {model_name}")
  print(f"Options        : {list_opt}")
  print(f"Status         : PENDING / QUEUED")
  print(f"Generated ID   : {job_id}")
  print(f"--------------------------------")

  return {
      "job_id": job_id,
      "name": name,
      "base_model": model_name,
      "status": "PENDING",
      "options": list_opt,
  }

"""Simule SNOWFLAKE.CORTEX.FINETUNE('DESCRIBE', job_id) localement."""


def finetun_describe(job_id):
  return {
      "id": job_id,
      "status": "SUCCESS",  # Valeur officielle Snowflake (PENDING, IN_PROGRESS, SUCCESS, ERROR, CANCELLED)
      "progress": 1.0,
      "model": f"mock_schema.finetuned_model_{job_id[-8:]}",
      "base_model": "mistral-7b",
      "trained_tokens": 15000,
  }


"""Simule SNOWFLAKE.CORTEX.FINETUNE('SHOW') localement."""


def finetun_show():
  # Renvoie une liste simulant les jobs existants dans le compte
  return [{
      "id": "job_12345678",
      "status": "SUCCESS",
      "model": "mock_schema.support_messages_mistral",
      "created_on": 1710000000000,
  }]
