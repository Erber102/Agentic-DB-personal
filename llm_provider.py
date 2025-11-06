import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.chat_models import init_chat_model

load_dotenv()

USE_PROXY = os.getenv("USE_PROXY", "false").lower() == "true"
if USE_PROXY:
    os.environ["HTTP_PROXY"] = "http://127.0.0.1:7897"
    os.environ["HTTPS_PROXY"] = "http://127.0.0.1:7897"
    print("Proxy activated for OpenAI/Google")

# router_llm, we use gpt
router_llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)

# tool_llm, we can you a cheap model to save money :(
choosen_model = os.getenv("CHOSEN_MODEL")
if choosen_model == "1":
    tool_llm = init_chat_model("deepseek-chat", model_provider="deepseek")
    print("model = deepseek")
elif choosen_model == "2":
    os.environ["HTTP_PROXY"] = "http://127.0.0.1:7897"
    os.environ["HTTPS_PROXY"] = "http://127.0.0.1:7897"
    tool_llm = init_chat_model("gpt-4o-mini",model_provider="openai")
    print("model = openai-gpt")
elif choosen_model == "3":
    os.environ["HTTP_PROXY"] = "http://127.0.0.1:7897"
    os.environ["HTTPS_PROXY"] = "http://127.0.0.1:7897"
    tool_llm = init_chat_model("gemini-2.5-flash", model_provider="google_genai")
    print("model = gemni")
elif choosen_model == "4":
    model_name = os.getenv("CUSTOM_LLM_MODEL_NAME")
    tool_llm = ChatOpenAI(
        model=model_name,
        openai_api_base=os.getenv("CUSTOM_LLM_BASE_URL"),
        openai_api_key=os.getenv("CUSTOM_LLM_API_KEY")
    )
    print(f"model = {model_name}")
else:
    print("⚠️ WARNING: CHOOSEN_MODEL not recognized or not set.")
    print(">>> Defaulting to Model '1' (DeepSeek). <<<")
    tool_llm = init_chat_model("deepseek-chat", model_provider="deepseek")
    print("✅ Tool LLM = deepseek-chat (Default)")

# confidence_llm for V2.0 router (high temperature for sampling)
confidence_llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=float(os.getenv("CONFIDENCE_TEMPERATURE", "1.0"))
)
print(f"✅ Confidence LLM = gpt-4o-mini (temp={confidence_llm.temperature})")