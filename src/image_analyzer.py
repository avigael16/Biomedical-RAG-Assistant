import ollama

from config import VISION_MODEL


def analyze_image(image_path, question=None):
    """
    Analyze an uploaded image using a local vision-language model.
    """

    if question:
        prompt = f"""
You are analyzing an image in a biomedical research application.

User question:
{question}

Describe only what can reasonably be observed in the image.

Do not invent clinical information that is not visible.
Do not provide a medical diagnosis.

If something cannot be determined from the image alone,
say so clearly.
"""
    else:
        prompt = """
You are analyzing an image in a biomedical research application.

Describe the visible content of the image clearly and objectively.

If this appears to be a medical or biomedical image,
describe observable structures, patterns, labels, or abnormalities
without making a definitive diagnosis.

Do not invent information that cannot be observed.
"""

    response = ollama.chat(
        model=VISION_MODEL,
        messages=[
            {
                "role": "user",
                "content": prompt,
                "images": [image_path]
            }
        ]
    )

    return response["message"]["content"]