from dotenv import load_dotenv
import os
from langchain_ollama import ChatOllama
from pathlib import Path

# Ensure that the .env file is loaded from the correct path
env_path = Path(__file__).resolve().parent.parent / "agents_lab" / ".env"
load_dotenv(dotenv_path=env_path)

# Loading Ollama configuration from environment variables
base_url = os.environ["OLLAMA_BASE_URL"]
api_key = os.environ["OLLAMA_API_KEY"]
model = os.environ["OLLAMA_MODEL"]
llm = ChatOllama(base_url=base_url, 
                 model=model,
                 temperature=1.0,
                 top_k = 15,
                 top_p = 1,
                 min_p = 0.3,
                 repeat_penalty = 1.5,
                 repeat_last_n = 64,
                 client_kwargs={"headers": {"Authorization": f"Bearer {api_key}"}})

# Function to handle chatbot interactions
def chatbot(user_input):
    response = llm.invoke(user_input)
    return response.content

print("ChatBot: Hello! I'm your friendly chatbot. What can I help you with today?\n")
# Main loop to interact with the chatbot
while True:
    user_input = input("You: ")
    if user_input.lower() in ["bye", "goodbye", "exit"]:
        print("ChatBot: Goodbye! Have a great day!")
        break
    response = chatbot(user_input)
    print(f"ChatBot: {response}")


# Problems with this chatbot:
# 1. The chatbot can allow inappropriate content in both user input and its own responses, which can lead to harmful interactions.
# 2. The chatbot has no memory of previous interactions, so it cannot maintain context over multiple turns.

#Improvements on the other files of this package.