import random

# Keywords the chatbot will look for in the user's input.
sad_keywords = ["sad", "unhappy", "depressed", "cried", "cry"]
happy_keywords = ["happy", "joyful", "thrilled", "glad"]
goodbye_keywords = ["bye", "goodbye", "see you later", "take care"]

# Answers the chatbot will give based on the keywords it finds in the user's input.
sad_answers = ["What happened?", "Everything's good?", "Don't worry"]
happy_answers = ["That's great!", "I'm happy for you!", "Keep smiling!"]
goodbye_answers = ["Goodbye!", "See you later!", "Take care!"]

# Ensures that the random number generator produces the same sequence of numbers each time the program is run.
random.seed(71)

# Main loop that keeps the chatbot running until the user says goodbye.
while True:
    text = input("Hey! I'm Eliza: ")
    if any(keyword in text.lower() for keyword in sad_keywords):
        print(random.choice(sad_answers))
    elif any(keyword in text.lower() for keyword in happy_keywords):
        print(random.choice(happy_answers))
    elif any(keyword in text.lower() for keyword in goodbye_keywords):
        print(random.choice(goodbye_answers))
        break
    elif any(text.lower()):
        print("Can you please type something else? I don't understand.")
