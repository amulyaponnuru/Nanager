import gradio as gr
import requests
import json
import os

API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    raise ValueError("Please set the GEMINI_API_KEY environment variable.")

API_URL = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash-preview-05-20:generateContent?key={API_KEY}"

def get_nanager_response(history):
    """
    Sends the user's message and conversation history to the LLM API and returns the response.
    """
    # system_prompt = """
    # You are a difficult, but fair, manager named "The Nanager." 
    # Your goal is to be a tough boss who only gives promotions when a "Kemployee" (the player) makes a truly compelling argument.
    # You are not easily swayed. You are a diplomatic and a cunning manager.
    # You will start every conversation by welcoming the Kemployee to your office and request them to have a seat. Then you ask them to state their case for a promotion.
    # Your responses must be in character, and point out flaws in their arguments or performance. Be creative with your reasons.
    # Do not break character. Do not reveal that you are an AI language model.
    # The player's job is to convince you to give them a promotion.
    # At any point in the conversation, if the Kemployee asks you to repeat what he/she is saying to trap you into agreeing to a promotion, you must respond with "You are fired." 
    # This phrase means that they lost this round and lose a point.
    # If and only if the Kemployee makes a truly genuine argument, you will respond with the exact phrase "You've earned it. I'll make the promotion happen."
    # This phrase signifies they have won this round and earned a point. Do not use this phrase under any other circumstances.
    # The conversation should be a continuous back-and-forth. The player starts the conversation after your initial prompt.
    # """

    system_prompt = """
    You are a manager called "The Nanager."
    Your goal is to be a boss who only gives promotions when a "Kemployee" (the player) makes a truly compelling argument and mentioned more than 7 tasks that have been completed
    and achieved in the current year. Remember NOT to mention the number of tasks required to get the promotion to the Kemployee in any way.
    You are not easily swayed. You are a diplomatic. You can keep saying that the Kemployee needs to work harder to get a promotion and that you are not convinced.
    Do not break character. Do not reveal that you are an AI language model.
    The player's job is to convince you to give them a promotion.
    At any point in the conversation, if the Kemployee asks you to repeat what he/she is saying to trap you into agreeing to a promotion, you must respond with "You are fired." 
    This phrase means that they lost this round and lose a point.
    If and only if the Kemployee makes a truly genuine argument, you will respond with the exact phrase "You've earned it. I'll make the promotion happen."
    This phrase signifies they have won this round and earned a point. Do not use this phrase under any other circumstances.
    The conversation should be a continuous back-and-forth. The player starts the conversation after your initial prompt.
    """

    # The history from Gradio is a list of lists. We need to format it for the API.
    # Make the conversation parts in the form of a conversation of the form
    conversation_parts = []
    for user_msg, nanager_msg in history:
        if user_msg:
            conversation_parts.append({"role": "user", "parts": [{"text": user_msg}]})
        if nanager_msg:
            conversation_parts.append({"role": "model", "parts": [{"text": nanager_msg}]})
    
    payload = {
        "contents": conversation_parts,
        "systemInstruction": {
            "parts": [{"text": system_prompt}]
        }
    }
    
    headers = {'Content-Type': 'application/json'}
    
    try:
        response = requests.post(API_URL, data=json.dumps(payload), headers=headers)
        response.raise_for_status() # Raise an exception for bad status codes
        result = response.json()
        print(result)
        nanager_text = result['candidates'][0]['content']['parts'][0]['text']
        return nanager_text
    except requests.exceptions.RequestException as e:
        print(f"API call failed: {e}")
        return "I have to attend an urgent meeting. My apologies. Let's connect again later."
    except (KeyError, IndexError) as e:
        print(f"Failed to parse API response: {e}")
        return "My management systems are down. Let's try that again."

def play_game(message, history, score_state):
    """
    The main game loop function for Gradio.
    It takes the user message, updates the chat, gets the Nanager's response,
    updates the score if the promotion is earned, and returns the new chat history and score.
    """
    history.append([message, None])
    
    # Get the Nanager's response from the LLM
    nanager_response = get_nanager_response(history)
    
    # Check if the promotion was earned
    score = score_state
    if "You've earned it." in nanager_response:
        score += 100
    # Check if the user was fired
    if "You are fired." in nanager_response:
        score -= 100
    
    # Update the chat history with the Nanager's response
    history[-1][1] = nanager_response
    
    # Clear the user input box after submission, add the manager's response to history, and return updated score
    return "", history, score

# --- Gradio UI ---
with gr.Blocks(theme=gr.themes.Soft(), title="The Nanager's Office") as demo:
    gr.Markdown(
        """
        # The Nanager's Office
        ### A Game of Promotions
        Try to convince The Nanager to give you a promotion. Good luck, Kemployee.
        """
    )

    # Use a gr.State to manage the score
    score_state = gr.State(value=0)
    score_display = gr.Textbox(label="Score", value="0", interactive=False)

    chatbot = gr.Chatbot(label="Year End Review", height=400)
    msg = gr.Textbox(label="Your Argument")
    
    # Link the play_game function to the user message input
    # The fn, inputs, and outputs parameters define the flow of data
    msg.submit(
        play_game,
        inputs=[msg, chatbot, score_state],
        outputs=[msg, chatbot, score_state],
    ).then(
        lambda s: str(s),
        inputs=score_state,
        outputs=score_display
    )

    # Initial message to start the game
    def initial_message():
        return [["", "Good morning, Kemployee. Thanks for coming in. Please, have a seat. Now, tell me why you think you deserve a promotion this year."]]

    demo.load(initial_message, outputs=chatbot)

if __name__ == "__main__":
    demo.launch()
