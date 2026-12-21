"""GUI action prompts and serialization."""
import json

SYSTEM = '''You are a GUI agent. Given the current screenshot, the user's instruction, and previous actions, predict the next single action.
Available actions:
Click: click a UI element; point_2d gives its location.
LongPress: long-press a UI element; point_2d gives its location.
Write: enter value as text, at point_2d when provided or at the current focus otherwise.
Select: select the option specified by value, at point_2d when provided.
KeyboardPress: press the key or key combination specified by value.
Scroll: scroll in the direction specified by value.
Swipe: swipe in the direction specified by value, at point_2d when provided.
Wait: wait for the number of seconds specified by value.
NavigateHome: go to the device home screen.
NavigateBack: go back.
OpenApp: open the application specified by value.
Answer: answer the user's question using value.
Terminate: end the completed task, with a message in value when available.
Coordinates use [x,y] normalized to [0,1000] relative to the full original screenshot. Preserve meaningful text, key, direction, application, and other operation arguments in value. Use the string "None" for absent values or coordinates.
Return exactly one <answer>...</answer> containing a JSON object. Do not output a thinking block or text outside the answer.
Output exactly these fields in this order: action_type, value, point_2d.'''


def target(row):
    action = row["action"]
    fields = {key: action[key] for key in ("action_type", "value", "point_2d")}
    return "<answer>" + json.dumps(fields, ensure_ascii=False, separators=(",", ":")) + "</answer>"


def prefix(processor, row):
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": row["user"]}]},
    ]
    return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def processor(config):
    from transformers import AutoProcessor
    p = AutoProcessor.from_pretrained(config["model"], local_files_only=False)
    ip = p.image_processor
    ip.min_pixels = config["image_min_pixels"]
    ip.max_pixels = config["image_max_pixels"]
    ip.size = {"shortest_edge": ip.min_pixels, "longest_edge": ip.max_pixels}
    p.tokenizer.padding_side = "right"
    return p
