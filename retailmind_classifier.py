"""
RetailMind MVP — Question Classifier (Step 6)
Classifies user questions into: sales | inventory | shrinkage | unknown
Uses OpenAI/Claude API with the classifier prompt.
"""

import json
import yaml
import os
from pathlib import Path
from dotenv import load_dotenv
from logger import logger

# Load environment variables
load_dotenv()


# --------------------------------------------------
# Load classifier prompt from YAML
# --------------------------------------------------
def load_classifier_prompt(yaml_path: str = None) -> dict:
    """Load the classifier system prompt and examples from YAML."""
    if yaml_path is None:
        yaml_path = Path(__file__).parent / "retailmind_classifier_prompt.yaml"
    
    logger.info(f"Loading classifier prompt from: {yaml_path}")
    with open(yaml_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# --------------------------------------------------
# Build messages for the LLM
# --------------------------------------------------
def build_classifier_messages(user_question: str, prompt_config: dict) -> list:
    """Build the chat messages array for the LLM API call."""
    messages = [
        {"role": "system", "content": prompt_config["system_prompt"]}
    ]
    
    # Add few-shot examples
    for example in prompt_config.get("examples", []):
        messages.append({"role": "user", "content": example["user"]})
        messages.append({"role": "assistant", "content": example["response"]})
    
    # Add the actual user question
    messages.append({"role": "user", "content": user_question})
    
    return messages


# --------------------------------------------------
# Classify using OpenAI
# --------------------------------------------------
def classify_with_openai(user_question: str, prompt_config: dict) -> dict:
    """Classify a question using OpenAI GPT-4o-mini."""
    from openai import OpenAI
    
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    messages = build_classifier_messages(user_question, prompt_config)
    
    logger.info(f"Classifying question with OpenAI: '{user_question}'")
    response = client.chat.completions.create(
        model="gpt-4o-mini",  # Fast & cheap for classification
        messages=messages,
        temperature=0,        # Deterministic output
        max_tokens=100,       # Classification is short
        response_format={"type": "json_object"}
    )
    
    result = json.loads(response.choices[0].message.content)
    logger.info(f"OpenAI Classification Result: {result}")
    return result


# --------------------------------------------------
# Classify using Anthropic Claude
# --------------------------------------------------
def classify_with_claude(user_question: str, prompt_config: dict) -> dict:
    """Classify a question using Anthropic Claude."""
    import anthropic
    
    client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
    messages = build_classifier_messages(user_question, prompt_config)
    
    # Claude uses system param separately
    system_msg = messages[0]["content"]
    chat_messages = messages[1:]
    
    logger.info(f"Classifying question with Claude: '{user_question}'")
    response = client.messages.create(
        model="claude-sonnet-4-20250514",
        system=system_msg,
        messages=chat_messages,
        temperature=0,
        max_tokens=100
    )
    
    result = json.loads(response.content[0].text)
    logger.info(f"Claude Classification Result: {result}")
    return result


# --------------------------------------------------
# Classify using Google Gemini
# --------------------------------------------------
def classify_with_gemini(user_question: str, prompt_config: dict) -> dict:
    """Classify a question using Google Gemini."""
    import google.generativeai as genai
    
    genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))
    model = genai.GenerativeModel("gemini-2.0-flash")
    
    # Combine system prompt + examples + question into single prompt
    full_prompt = prompt_config["system_prompt"] + "\n\n"
    for example in prompt_config.get("examples", []):
        full_prompt += f"User: {example['user']}\nAssistant: {example['response']}\n\n"
    full_prompt += f"User: {user_question}"
    
    logger.info(f"Classifying question with Gemini: '{user_question}'")
    response = model.generate_content(
        full_prompt,
        generation_config={"temperature": 0, "max_output_tokens": 100}
    )
    
    # Extract JSON from response
    text = response.text.strip()
    if text.startswith("```"):
        text = text.split("```")[1].replace("json", "").strip()
    
    result = json.loads(text)
    logger.info(f"Gemini Classification Result: {result}")
    return result


# --------------------------------------------------
# Main classifier function (provider-agnostic)
# --------------------------------------------------
def classify_question(user_question: str, provider: str = "openai") -> dict:
    """
    Classify a retail business question.
    
    Args:
        user_question: Natural language question from user
        provider: "openai" | "claude" | "gemini"
    
    Returns:
        {
            "category": "sales" | "inventory" | "shrinkage" | "unknown",
            "confidence": "high" | "medium" | "low",
            "reasoning": "short explanation"
        }
    """
    logger.info(f"Classify request received: question='{user_question}', provider='{provider}'")
    try:
        prompt_config = load_classifier_prompt()
        
        if provider == "openai":
            res = classify_with_openai(user_question, prompt_config)
        elif provider == "claude":
            res = classify_with_claude(user_question, prompt_config)
        elif provider == "gemini":
            res = classify_with_gemini(user_question, prompt_config)
        else:
            raise ValueError(f"Unknown provider: {provider}")
            
        logger.info(f"Classify request success: category='{res.get('category')}', confidence='{res.get('confidence')}'")
        return res
    except Exception as e:
        logger.error(f"Error during question classification: {e}", exc_info=True)
        raise


# --------------------------------------------------
# Test harness — validate against all 30 questions
# --------------------------------------------------
def run_test_suite(provider: str = "openai"):
    """Test the classifier against all 30 frozen questions."""
    
    test_cases = [
        # SALES (S1-S10)
        ("What are the total net sales for this week?", "sales"),
        ("Which branch had the highest sales last month?", "sales"),
        ("What is the sales growth percentage compared to last month?", "sales"),
        ("What is the average basket value today?", "sales"),
        ("What are the top 10 selling products this month?", "sales"),
        ("Which product category generated the most revenue this quarter?", "sales"),
        ("How many transactions were processed today across all branches?", "sales"),
        ("What is the return rate for this month?", "sales"),
        ("What are the bottom 5 performing branches by sales this month?", "sales"),
        ("What is the daily sales trend for the last 7 days?", "sales"),
        
        # INVENTORY (I1-I10)
        ("What is the current stock level for Wireless Earbuds Pro?", "inventory"),
        ("Which products are currently out of stock?", "inventory"),
        ("How many days of stock cover do we have for Olive Oil?", "inventory"),
        ("Which products are overstocked?", "inventory"),
        ("What is the total inventory value across all branches?", "inventory"),
        ("Which branch has the lowest stock levels?", "inventory"),
        ("What products need reordering?", "inventory"),
        ("What is the stock turnover ratio this month?", "inventory"),
        ("How much stock was received this week?", "inventory"),
        ("What is the out-of-stock rate across all branches?", "inventory"),
        
        # SHRINKAGE (K1-K10)
        ("What is the total shrinkage value this month?", "shrinkage"),
        ("What is the shrinkage percentage this month?", "shrinkage"),
        ("Which branch has the highest shrinkage?", "shrinkage"),
        ("Which product category has the most shrinkage?", "shrinkage"),
        ("What are the top 10 products by shrinkage value?", "shrinkage"),
        ("Is our shrinkage within acceptable limits?", "shrinkage"),
        ("What is the shrinkage trend over the last 3 months?", "shrinkage"),
        ("How much shrinkage occurred at Kolkata branch last month?", "shrinkage"),
        ("Which branches are above the 2% shrinkage warning threshold?", "shrinkage"),
        ("What is the estimated annual shrinkage loss based on current rates?", "shrinkage"),
    ]
    
    correct = 0
    total = len(test_cases)
    
    print(f"\n{'='*70}")
    print(f"RetailMind Classifier Test Suite — Provider: {provider}")
    print(f"{'='*70}\n")
    
    for i, (question, expected) in enumerate(test_cases, 1):
        try:
            result = classify_question(question, provider)
            actual = result.get("category", "error")
            confidence = result.get("confidence", "?")
            passed = actual == expected
            correct += passed
            
            status = "PASS" if passed else "FAIL"
            print(f"[{status}] {i:2d}. [{actual:10s}] (conf: {confidence:6s}) | {question[:60]}")
            if not passed:
                print(f"      Expected: {expected}, Got: {actual}")
                print(f"      Reason: {result.get('reasoning', 'N/A')}")
        except Exception as e:
            print(f"[ERROR] {i:2d}. ERROR: {str(e)[:50]} | {question[:50]}")
    
    accuracy = correct / total * 100
    print(f"\n{'='*70}")
    print(f"Results: {correct}/{total} correct ({accuracy:.1f}%)")
    print(f"Target:  24/30 (80.0%)")
    print(f"Status:  {'PASSED' if accuracy >= 80 else 'FAILED'}")
    print(f"{'='*70}\n")


# --------------------------------------------------
# CLI entry point
# --------------------------------------------------
if __name__ == "__main__":
    import sys
    
    provider = sys.argv[1] if len(sys.argv) > 1 else "openai"
    
    if len(sys.argv) > 2 and sys.argv[2] == "--test":
        # Run full test suite
        run_test_suite(provider)
    else:
        # Interactive mode
        print("RetailMind Question Classifier")
        print(f"Provider: {provider}")
        print("Type a question (or 'quit' to exit):\n")
        
        while True:
            question = input("Question? ").strip()
            if question.lower() in ("quit", "exit", "q"):
                break
            if not question:
                continue
            
            try:
                result = classify_question(question, provider)
                print(f"   Category:   {result['category']}")
                print(f"   Confidence: {result['confidence']}")
                print(f"   Reasoning:  {result['reasoning']}\n")
            except Exception as e:
                print(f"   Error: {e}\n")
