"""
RetailMind MVP — SQL Generator, Validator, Executor & Explainer (Steps 9-11)
Takes the built prompt → generates SQL → validates → executes → explains in business language.
"""

import json
import re
import os
import psycopg2
from typing import Optional
from dotenv import load_dotenv
from logger import logger

# Load environment variables
load_dotenv()



# --------------------------------------------------
# Step 9: SQL Generator + Validator
# --------------------------------------------------
class SQLGenerator:
    """Generates SQL from LLM and validates it for safety."""

    BLOCKED_KEYWORDS = [
        "INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "TRUNCATE",
        "CREATE", "GRANT", "REVOKE", "EXEC", "EXECUTE", "--", "/*",
    ]

    ALLOWED_TABLES = ["sales", "product", "branch", "inventory",
                      "v_current_stock", "v_monthly_shrinkage", "v_daily_sales"]

    def generate(self, messages: list, provider: str = "openai") -> dict:
        """Send prompt to LLM and get SQL + explanation back."""
        logger.info(f"Generating SQL query using provider='{provider}'")
        try:
            if provider == "openai":
                res = self._generate_openai(messages)
            elif provider == "claude":
                res = self._generate_claude(messages)
            elif provider == "gemini":
                res = self._generate_gemini(messages)
            else:
                raise ValueError(f"Unknown provider: {provider}")
            
            logger.info(f"SQL generation succeeded. Generated SQL: {res.get('sql')}")
            return res
        except Exception as e:
            logger.error(f"SQL generation failed for provider '{provider}': {e}", exc_info=True)
            raise

    def _generate_openai(self, messages: list) -> dict:
        from openai import OpenAI
        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        logger.info("Calling OpenAI Chat Completion (gpt-4o)...")
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=messages,
            temperature=0,
            max_tokens=1000,
            response_format={"type": "json_object"}
        )
        return json.loads(response.choices[0].message.content)

    def _generate_claude(self, messages: list) -> dict:
        import anthropic
        client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
        system_msg = messages[0]["content"]
        chat_msgs = messages[1:]
        logger.info("Calling Anthropic Claude API (claude-sonnet-4-20250514)...")
        response = client.messages.create(
            model="claude-sonnet-4-20250514",
            system=system_msg,
            messages=chat_msgs,
            temperature=0,
            max_tokens=1000
        )
        text = response.content[0].text.strip()
        if text.startswith("```"):
            text = text.split("```")[1].replace("json", "").strip()
        return json.loads(text)

    def _generate_gemini(self, messages: list) -> dict:
        import google.generativeai as genai
        genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))
        model = genai.GenerativeModel("gemini-2.0-flash")
        full_prompt = messages[0]["content"] + "\n\nUser: " + messages[1]["content"]
        logger.info("Calling Google Gemini API (gemini-2.0-flash)...")
        response = model.generate_content(
            full_prompt,
            generation_config={"temperature": 0, "max_output_tokens": 1000}
        )
        text = response.text.strip()
        if text.startswith("```"):
            text = text.split("```")[1].replace("json", "").strip()
        return json.loads(text)

    def validate(self, llm_response: dict) -> dict:
        """
        Validate the generated SQL for safety and correctness.
        Returns: {"valid": True/False, "errors": [...], "sql": "cleaned sql"}
        """
        sql = llm_response.get("sql", "")
        logger.info(f"Validating SQL query: {sql}")
        errors = []

        if not sql or sql.strip() == "":
            logger.warning("SQL validation failed: No SQL generated in LLM response.")
            return {"valid": False, "errors": ["No SQL generated"], "sql": ""}

        sql_upper = sql.upper().strip()

        # Check: must start with SELECT or WITH (CTE)
        if not (sql_upper.startswith("SELECT") or sql_upper.startswith("WITH")):
            errors.append(f"SQL must start with SELECT or WITH. Got: {sql_upper[:20]}")

        # Check: no blocked keywords as standalone statements
        for keyword in self.BLOCKED_KEYWORDS:
            # Match keyword as a standalone word (not part of column name)
            pattern = r'\b' + keyword + r'\b'
            if keyword in ("--", "/*"):
                if keyword in sql:
                    errors.append(f"SQL comments not allowed: {keyword}")
            elif re.search(pattern, sql_upper):
                # Allow "DELETE" only if part of a column name or alias
                if keyword in ("INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "TRUNCATE"):
                    errors.append(f"Blocked operation found: {keyword}")

        # Check: only allowed tables
        # Extract table names from FROM and JOIN clauses
        from_matches = re.findall(r'(?:FROM|JOIN)\s+(\w+)', sql_upper)
        for table in from_matches:
            if table.lower() not in self.ALLOWED_TABLES:
                errors.append(f"Unknown table: {table}. Allowed: {self.ALLOWED_TABLES}")

        # Check: has a reasonable LIMIT
        if "LIMIT" not in sql_upper:
            sql = sql.rstrip(";") + " LIMIT 100;"

        # Check: semicolon termination
        if not sql.strip().endswith(";"):
            sql = sql.strip() + ";"

        is_valid = len(errors) == 0
        if is_valid:
            logger.info(f"SQL query is VALID. Cleaned SQL: {sql}")
        else:
            logger.warning(f"SQL query is INVALID. Validation errors: {errors}")

        return {
            "valid": is_valid,
            "errors": errors,
            "sql": sql
        }


# --------------------------------------------------
# Step 10: Query Executor
# --------------------------------------------------
class QueryExecutor:
    """Executes validated SQL against PostgreSQL and returns results."""

    def __init__(self, db_config: dict = None):
        """
        db_config: {
            "host": "localhost",
            "port": 5432,
            "database": "retailmind",
            "user": "postgres",
            "password": "password"
        }
        """
        if db_config is None:
            db_config = {
                "host": os.getenv("DB_HOST", "localhost"),
                "port": int(os.getenv("DB_PORT", 5432)),
                "database": os.getenv("DB_NAME", "retailmind"),
                "user": os.getenv("DB_USER", "postgres"),
                "password": os.getenv("DB_PASSWORD", "password"),
            }
        self.db_config = db_config

    def execute(self, sql: str) -> dict:
        """
        Execute SQL and return results.
        Returns: {
            "success": True/False,
            "columns": ["col1", "col2"],
            "rows": [[val1, val2], ...],
            "row_count": 5,
            "error": None or "error message"
        }
        """
        logger.info(f"Executing SQL query: {sql}")
        conn = None
        import time
        start_time = time.time()
        try:
            conn = psycopg2.connect(**self.db_config)
            # Read-only transaction for safety
            conn.set_session(readonly=True, autocommit=True)
            cursor = conn.cursor()
            cursor.execute(sql)

            columns = [desc[0] for desc in cursor.description]
            rows = cursor.fetchall()

            # Convert Decimal/Date types to JSON-serializable
            clean_rows = []
            for row in rows:
                clean_row = []
                for val in row:
                    if hasattr(val, "isoformat"):
                        clean_row.append(val.isoformat())
                    elif hasattr(val, "__float__"):
                        clean_row.append(float(val))
                    else:
                        clean_row.append(val)
                clean_rows.append(clean_row)

            cursor.close()
            elapsed = time.time() - start_time
            logger.info(f"Query execution succeeded in {elapsed:.3f}s. Row count: {len(clean_rows)}")
            return {
                "success": True,
                "columns": columns,
                "rows": clean_rows,
                "row_count": len(clean_rows),
                "error": None
            }

        except psycopg2.Error as e:
            elapsed = time.time() - start_time
            logger.error(f"Query execution failed in {elapsed:.3f}s: {e}", exc_info=True)
            return {
                "success": False,
                "columns": [],
                "rows": [],
                "row_count": 0,
                "error": str(e).strip()
            }
        finally:
            if conn:
                conn.close()


# --------------------------------------------------
# Step 11: Business Explainer
# --------------------------------------------------
class BusinessExplainer:
    """Converts raw SQL results into business-language explanations."""

    SYSTEM_PROMPT = """You are RetailMind Business Analyst. 
You receive a retail business question, the SQL that was executed, and the raw query results.
Your job is to explain the results in simple, clear business language that a store manager can understand.

RULES:
- Use plain language. No technical jargon. No SQL references.
- Format numbers with commas (e.g., 12,45,000 for Indian format or 1,245,000).
- Use currency symbol ₹ for monetary values.
- For percentages, state whether the value is good, concerning, or critical based on business context.
- If results are empty, explain what that means (e.g., "No products are currently out of stock — all items have available inventory.").
- Keep the explanation to 2-4 sentences maximum.
- If there are thresholds (shrinkage > 2% = warning), mention them.
- Highlight the most important finding first.

RESPONSE FORMAT (strict JSON):
{
  "summary": "2-4 sentence business explanation",
  "highlight": "Single most important number or finding",
  "status": "good" | "warning" | "critical" | "neutral",
  "recommendation": "One actionable recommendation (optional)"
}"""

    def explain(self, question: str, sql: str, query_result: dict,
                llm_explanation: str, provider: str = "openai") -> dict:
        """Generate business explanation from query results."""
        logger.info(f"Generating business explanation using provider='{provider}' for question='{question}'")

        # Build the context for the explainer
        user_content = f"""
Question: {question}

SQL Executed: {sql}

Initial Explanation: {llm_explanation}

Query Results:
Columns: {query_result['columns']}
Data ({query_result['row_count']} rows): {json.dumps(query_result['rows'][:20])}

Please explain these results in business language."""

        messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {"role": "user", "content": user_content}
        ]

        try:
            if provider == "openai":
                res = self._explain_openai(messages)
            elif provider == "claude":
                res = self._explain_claude(messages)
            elif provider == "gemini":
                res = self._explain_gemini(messages)
            else:
                raise ValueError(f"Unknown provider: {provider}")

            logger.info(f"Generated business explanation: {res.get('summary')}")
            return res
        except Exception as e:
            logger.error(f"Failed to generate business explanation: {e}", exc_info=True)
            raise

    def _explain_openai(self, messages: list) -> dict:
        from openai import OpenAI
        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        logger.info("Calling OpenAI Explainer (gpt-4o-mini)...")
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            temperature=0.3,
            max_tokens=300,
            response_format={"type": "json_object"}
        )
        return json.loads(response.choices[0].message.content)

    def _explain_claude(self, messages: list) -> dict:
        import anthropic
        client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
        logger.info("Calling Anthropic Claude Explainer (claude-sonnet-4-20250514)...")
        response = client.messages.create(
            model="claude-sonnet-4-20250514",
            system=messages[0]["content"],
            messages=messages[1:],
            temperature=0.3,
            max_tokens=300
        )
        text = response.content[0].text.strip()
        if text.startswith("```"):
            text = text.split("```")[1].replace("json", "").strip()
        return json.loads(text)

    def _explain_gemini(self, messages: list) -> dict:
        import google.generativeai as genai
        genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))
        model = genai.GenerativeModel("gemini-2.0-flash")
        prompt = messages[0]["content"] + "\n\n" + messages[1]["content"]
        logger.info("Calling Google Gemini Explainer (gemini-2.0-flash)...")
        response = model.generate_content(
            prompt,
            generation_config={"temperature": 0.3, "max_output_tokens": 300}
        )
        text = response.text.strip()
        if text.startswith("```"):
            text = text.split("```")[1].replace("json", "").strip()
        return json.loads(text)


# --------------------------------------------------
# Full Pipeline: Ask → Classify → Retrieve → Build → Generate → Validate → Execute → Explain
# --------------------------------------------------
def ask_retailmind(question: str, provider: str = "openai",
                   db_config: dict = None, metadata_path: str = None) -> dict:
    """
    Complete end-to-end pipeline.
    
    Input:  "What are the total sales this week?"
    Output: {
        "question": "...",
        "category": "sales",
        "sql": "SELECT ...",
        "results": { columns, rows, row_count },
        "explanation": { summary, highlight, status, recommendation },
        "errors": []
    }
    """
    logger.info(f"Running ask_retailmind pipeline for question='{question}', provider='{provider}'")
    import time
    start_time = time.time()

    from retailmind_classifier import classify_question
    from retailmind_prompt_builder import MetadataRetriever, PromptBuilder

    errors = []

    try:
        # Step 6: Classify
        classification = classify_question(question, provider)
        category = classification.get("category", "unknown")

        if category == "unknown":
            logger.warning(f"Question classified as unknown retail category: '{question}'")
            res = {
                "question": question,
                "category": "unknown",
                "sql": None,
                "results": None,
                "explanation": {
                    "summary": "This question is not related to retail operations.",
                    "highlight": "N/A",
                    "status": "neutral",
                    "recommendation": "Please ask about sales, inventory, or shrinkage."
                },
                "errors": ["Question not recognized as retail-related"]
            }
            logger.info(f"ask_retailmind pipeline completed in {time.time() - start_time:.3f}s (category unknown)")
            return res

        # Step 7-8: Retrieve metadata + Build prompt
        logger.info(f"Retrieving metadata and building prompt for category='{category}'")
        retriever = MetadataRetriever(metadata_path)
        builder = PromptBuilder()
        context = retriever.retrieve(category)
        messages = builder.build(question, context)

        # Step 9: Generate SQL + Validate
        generator = SQLGenerator()
        llm_response = generator.generate(messages, provider)
        validation = generator.validate(llm_response)

        if not validation["valid"]:
            errors.extend(validation["errors"])
            res = {
                "question": question,
                "category": category,
                "sql": llm_response.get("sql"),
                "results": None,
                "explanation": {
                    "summary": f"SQL validation failed: {'; '.join(validation['errors'])}",
                    "highlight": "Error",
                    "status": "critical",
                    "recommendation": "The AI generated unsafe or incorrect SQL."
                },
                "errors": errors
            }
            logger.warning(f"ask_retailmind pipeline failed (SQL validation) in {time.time() - start_time:.3f}s: {errors}")
            return res

        clean_sql = validation["sql"]

        # Step 10: Execute
        executor = QueryExecutor(db_config)
        query_result = executor.execute(clean_sql)

        if not query_result["success"]:
            errors.append(f"Query execution failed: {query_result['error']}")
            res = {
                "question": question,
                "category": category,
                "sql": clean_sql,
                "results": query_result,
                "explanation": {
                    "summary": f"Database query failed: {query_result['error']}",
                    "highlight": "Error",
                    "status": "critical",
                    "recommendation": "Check SQL syntax or database connection."
                },
                "errors": errors
            }
            logger.error(f"ask_retailmind pipeline failed (Query execution) in {time.time() - start_time:.3f}s: {query_result['error']}")
            return res

        # Step 11: Explain
        explainer = BusinessExplainer()
        explanation = explainer.explain(
            question, clean_sql, query_result,
            llm_response.get("explanation", ""), provider
        )

        res = {
            "question": question,
            "category": category,
            "confidence": classification.get("confidence"),
            "sql": clean_sql,
            "results": query_result,
            "explanation": explanation,
            "errors": errors
        }
        logger.info(f"ask_retailmind pipeline successfully finished in {time.time() - start_time:.3f}s")
        return res
    except Exception as e:
        logger.error(f"Uncaught exception in ask_retailmind pipeline: {e}", exc_info=True)
        raise


# --------------------------------------------------
# CLI entry point
# --------------------------------------------------
if __name__ == "__main__":
    import sys

    provider = sys.argv[1] if len(sys.argv) > 1 else "openai"

    print("=" * 60)
    print("RetailMind MVP — Ask a Retail Question")
    print(f"Provider: {provider}")
    print("=" * 60)
    print("Type a question (or 'quit' to exit):\n")

    while True:
        question = input("❓ ").strip()
        if question.lower() in ("quit", "exit", "q"):
            break
        if not question:
            continue

        try:
            result = ask_retailmind(question, provider)

            print(f"\n📂 Category:  {result['category']}")
            print(f"🔍 SQL:       {result['sql']}")

            if result['results'] and result['results']['success']:
                print(f"📊 Rows:      {result['results']['row_count']}")
                # Show first 5 rows
                if result['results']['rows']:
                    print(f"   Columns:   {result['results']['columns']}")
                    for row in result['results']['rows'][:5]:
                        print(f"   →  {row}")

            exp = result.get('explanation', {})
            print(f"\n💬 Summary:   {exp.get('summary', 'N/A')}")
            print(f"⭐ Highlight: {exp.get('highlight', 'N/A')}")
            print(f"🚦 Status:    {exp.get('status', 'N/A')}")
            rec = exp.get('recommendation')
            if rec:
                print(f"💡 Action:    {rec}")

            if result['errors']:
                print(f"⚠️  Errors:   {result['errors']}")

            print()

        except Exception as e:
            print(f"❌ Error: {e}\n")
