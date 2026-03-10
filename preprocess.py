

import json
import re
from llm_helper import llm
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.exceptions import OutputParserException

def remove_emoji(text):
    """Remove emoji and other non-ASCII characters that cause encoding issues"""
    # Remove emoji and other problematic characters
    emoji_pattern = re.compile(
        "["
        "\U0001F600-\U0001F64F"  # emoticons
        "\U0001F300-\U0001F5FF"  # symbols & pictographs
        "\U0001F680-\U0001F6FF"  # transport & map symbols
        "\U0001F1E0-\U0001F1FF"  # flags (iOS)
        "\U00002702-\U000027B0"
        "\U000024C2-\U0001F251"
        "\U0001f926-\U0001f937"
        "\U00010000-\U0010ffff"
        "\u2640-\u2642"
        "\u2600-\u2B55"
        "\u200d"
        "\u23cf"
        "\u23e9"
        "\u231a"
        "\ufe0f"  # dingbats
        "\u3030"
        "]+"
    )
    return emoji_pattern.sub(r'', text)

def process_posts(raw_file_path, processed_file_path="data/processed_posts.json"):
    enriched_posts = []
    with open(raw_file_path, encoding="utf-8") as file:
        posts = json.load(file)
        for post in posts:
            # Remove emoji before processing
            clean_text = remove_emoji(post['text'])
            metadata = extract_metadata(clean_text)
            post_with_metadata = post | metadata
            enriched_posts.append(post_with_metadata)

    unified_tags = get_unified_tags(enriched_posts)  
    for post in enriched_posts:
        current_tags = post['tags']
        new_tags = {unified_tags[tag] for tag in current_tags}
        post['tags'] = list(new_tags)

    with open(processed_file_path, encoding='utf-8', mode="w") as outfile:
        json.dump(enriched_posts, outfile, indent=4)  
    

def get_unified_tags(posts_with_metadata):
    unique_tags = set()
    for post in posts_with_metadata:
        unique_tags.update(post['tags'])
    unique_tags_list = ', '.join(unique_tags)
    template = """You are a tag unification expert. Consolidate and unify the following tags into cleaner categories.

Requirements:
1. Merge similar tags into single unified tags. Examples:
   - "Jobseekers" + "Job Hunting" → "Job Search"
   - "Motivation" + "Inspiration" + "Drive" → "Motivation"
   - "Personal Growth" + "Personal Development" → "Self Improvement"
2. Use Title Case for all tags (e.g., "Job Search", "Mental Health")
3. Return ONLY valid JSON with no markdown, code blocks, or preamble.
4. Format: {{"original_tag1": "unified_tag", "original_tag2": "unified_tag", ...}}

Tags to unify:
{tags}

JSON Output (mapping of original to unified tags):"""
    pt = PromptTemplate.from_template(template)
    chain = pt | llm
    response = chain.invoke(input={"tags": str(unique_tags_list)})
    try:
        json_parser = JsonOutputParser()
        res = json_parser.parse(response.content)
    except OutputParserException:
        raise OutputParserException("Context too big. Unable to parse jobs.")
    return res

def extract_metadata(post):
    template = """You are a JSON extraction expert. Extract metadata from the LinkedIn post below.

Instructions:
1. Return ONLY valid JSON, no markdown, no code blocks, no preamble.
2. Count the number of lines in the post and set as line_count.
3. Detect language: "English" or "Hinglish" (Hindi + English mix).
4. Extract 1-2 relevant tags as an array of strings.

Output format:
{{"line_count": <number>, "language": "<English or Hinglish>", "tags": ["<tag1>", "<tag2>"]}}

Post:
{post}

JSON Output:"""
    pt = PromptTemplate.from_template(template)
    chain = pt | llm
    response = chain.invoke(input={"post": post})

    try:
        json_parser = JsonOutputParser()
        res = json_parser.parse(response.content)
    except OutputParserException:
        raise OutputParserException("Context too big. Unable to parse jobs.")
    return res

if __name__ == "__main__":
    process_posts("data/raw_posts.json", "data/processed_posts.json")