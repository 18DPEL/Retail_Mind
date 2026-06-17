"""
RetailMind MVP — Metadata Retriever + Prompt Builder (Steps 7-8)
Reads retailmind_metadata.yaml, retrieves relevant context based on
classified category, and builds a dynamic LLM prompt for SQL generation.
"""

import yaml
import json
from pathlib import Path
from typing import Optional


# --------------------------------------------------
# Step 7: Metadata Retriever
# --------------------------------------------------
class MetadataRetriever:
    """Loads and retrieves relevant metadata based on question category."""

    def __init__(self, yaml_path: str = None):
        if yaml_path is None:
            yaml_path = Path(__file__).parent / "retailmind_metadata.yaml"
        with open(yaml_path, "r", encoding="utf-8") as f:
            self.metadata = yaml.safe_load(f)

    def get_category_config(self, category: str) -> dict:
        """Get the category config (tables, kpis, keywords, mandatory_filter)."""
        return self.metadata.get("categories", {}).get(category, {})

    def get_relevant_tables(self, category: str) -> list:
        """Get list of table names relevant to this category."""
        return self.get_category_config(category).get("tables", [])

    def get_table_schema(self, table_name: str) -> dict:
        """Get full schema definition for a table."""
        return self.metadata.get("schema", {}).get(table_name, {})

    def get_relevant_kpis(self, category: str) -> dict:
        """Get KPI definitions relevant to this category."""
        kpi_names = self.get_category_config(category).get("kpis", [])
        all_kpis = self.metadata.get("kpis", {})
        return {name: all_kpis[name] for name in kpi_names if name in all_kpis}

    def get_relevant_rules(self, category: str) -> dict:
        """Get business rules that apply to this category's KPIs."""
        kpi_names = self.get_category_config(category).get("kpis", [])
        all_rules = self.metadata.get("business_rules", {})
        relevant = {}
        for rule_name, rule_def in all_rules.items():
            applies_to = rule_def.get("applies_to", [])
            if any(kpi in kpi_names for kpi in applies_to):
                relevant[rule_name] = rule_def
        return relevant

    def get_sql_rules(self) -> dict:
        """Get SQL generation safety rules."""
        return self.metadata.get("sql_rules", {})

    def get_mandatory_filter(self, category: str) -> Optional[str]:
        """Get the mandatory WHERE clause for this category."""
        return self.get_category_config(category).get("mandatory_filter")

    def retrieve(self, category: str) -> dict:
        """
        Main retrieval method — returns everything the Prompt Builder needs.
        
        Returns:
            {
                "category": "sales",
                "tables": { table_name: {schema_definition} },
                "kpis": { kpi_name: {kpi_definition} },
                "business_rules": { rule_name: {rule_definition} },
                "sql_rules": { ... },
                "mandatory_filter": "void_flag = 'N'"
            }
        """
        table_names = self.get_relevant_tables(category)
        tables = {}
        for t in table_names:
            schema = self.get_table_schema(t)
            if schema:
                tables[t] = schema

        return {
            "category": category,
            "tables": tables,
            "kpis": self.get_relevant_kpis(category),
            "business_rules": self.get_relevant_rules(category),
            "sql_rules": self.get_sql_rules(),
            "mandatory_filter": self.get_mandatory_filter(category),
        }


# --------------------------------------------------
# Step 8: Prompt Builder
# --------------------------------------------------
class PromptBuilder:
    """Builds a dynamic LLM prompt for SQL generation from retrieved metadata."""

    SYSTEM_PROMPT = """You are RetailMind SQL Assistant — an AI that converts retail business questions into accurate PostgreSQL queries.

You have access to a PostgreSQL database with the following schema, KPIs, and business rules.
Your job is to:
1. Understand the user's question
2. Generate a correct PostgreSQL SQL query
3. Explain what the query does in simple business language

IMPORTANT RULES:
- Generate ONLY SELECT queries. Never INSERT, UPDATE, DELETE, DROP, or ALTER.
- Always use NULLIF(denominator, 0) to prevent division by zero.
- ROUND percentages and currency values to 2 decimal places.
- Use business-friendly column aliases (e.g., AS total_net_sales, AS branch_name).
- Include ORDER BY for ranking queries.
- Limit results to 100 rows maximum.
- NEVER use placeholders like 'YOUR_PRODUCT_ID', 'YOUR_BRANCH_ID', 'YOUR_STORE_ID', or '<product_id>' in the SQL. If the question mentions a specific product, branch, store, or region by name, apply filters to the corresponding name/string columns (e.g., p.product_name ILIKE '%Wireless Earbuds Pro%' or b.branch_name ILIKE '%Kolkata%') rather than using ID columns.
- Use CURRENT_DATE for "today", DATE_TRUNC('week', CURRENT_DATE) for "this week", etc.
- For "last month", use: transaction_date >= DATE_TRUNC('month', CURRENT_DATE - INTERVAL '1 month') AND transaction_date < DATE_TRUNC('month', CURRENT_DATE)

RESPONSE FORMAT (strict JSON):
{
  "sql": "SELECT ... FROM ... WHERE ...",
  "explanation": "Plain English explanation of what this query returns",
  "kpi_used": "Name of the KPI being calculated",
  "tables_used": ["table1", "table2"],
  "notes": "Any caveats or assumptions (optional)"
}"""

    def _format_table_schema(self, tables: dict) -> str:
        """Format table schemas into a readable string for the prompt."""
        lines = []
        for table_name, table_def in tables.items():
            biz_name = table_def.get("business_name", table_name)
            desc = table_def.get("description", "")
            lines.append(f"\n### Table: {table_name} ({biz_name})")
            lines.append(f"Description: {desc}")
            lines.append("Columns:")

            for col_name, col_def in table_def.get("columns", {}).items():
                col_biz = col_def.get("business_name", col_name)
                col_type = col_def.get("type", "")
                col_note = col_def.get("note", "")
                col_role = col_def.get("role", "")
                col_vals = col_def.get("values", [])

                line = f"  - {col_name} ({col_type}) → \"{col_biz}\""
                if col_role:
                    line += f" [{col_role}]"
                if col_vals:
                    line += f" values: {col_vals}"
                if col_note:
                    line += f" — {col_note}"
                lines.append(line)

        return "\n".join(lines)

    def _format_kpis(self, kpis: dict) -> str:
        """Format KPI definitions into a readable string."""
        lines = ["\n## KPI Definitions"]
        for kpi_name, kpi_def in kpis.items():
            biz_name = kpi_def.get("business_name", kpi_name)
            formula = kpi_def.get("formula", "")
            desc = kpi_def.get("description", "")
            unit = kpi_def.get("unit", "")
            note = kpi_def.get("note", "")

            lines.append(f"\n### {biz_name} ({kpi_name})")
            lines.append(f"  Formula: {formula}")
            lines.append(f"  Unit: {unit}")
            lines.append(f"  Description: {desc}")
            if note:
                lines.append(f"  Note: {note}")

            # Thresholds (for shrinkage)
            thresholds = kpi_def.get("thresholds", {})
            if thresholds:
                lines.append(f"  Thresholds: {thresholds}")

            # Components (for complex KPIs like turnover)
            components = kpi_def.get("components", {})
            if components:
                for comp_name, comp_formula in components.items():
                    lines.append(f"  Component — {comp_name}: {comp_formula}")

        return "\n".join(lines)

    def _format_rules(self, rules: dict) -> str:
        """Format business rules into a readable string."""
        lines = ["\n## Business Rules (MUST be applied)"]
        for rule_name, rule_def in rules.items():
            rule_text = rule_def.get("rule", "")
            sql_cond = rule_def.get("sql_condition", "")
            note = rule_def.get("note", "")

            lines.append(f"\n- **{rule_name}**: {rule_text}")
            if sql_cond:
                lines.append(f"  SQL: WHERE {sql_cond}")
            if note:
                lines.append(f"  Note: {note}")

        return "\n".join(lines)

    def _format_sql_rules(self, sql_rules: dict) -> str:
        """Format SQL safety rules."""
        lines = ["\n## SQL Safety Rules"]
        for key, value in sql_rules.items():
            lines.append(f"- {key}: {value}")
        return "\n".join(lines)

    def build(self, user_question: str, context: dict) -> list:
        """
        Build the complete chat messages for the SQL generation LLM call.
        
        Args:
            user_question: The user's natural language question
            context: Output from MetadataRetriever.retrieve()
        
        Returns:
            List of chat messages [{"role": "system", "content": ...}, ...]
        """
        # Build the context block
        context_parts = [
            f"## Question Category: {context['category'].upper()}",
            self._format_table_schema(context["tables"]),
            self._format_kpis(context["kpis"]),
            self._format_rules(context["business_rules"]),
            self._format_sql_rules(context["sql_rules"]),
        ]

        mandatory = context.get("mandatory_filter")
        if mandatory:
            context_parts.append(
                f"\n## Mandatory Filter\nALWAYS include this in WHERE clause: {mandatory}"
            )

        full_context = "\n".join(context_parts)

        # Combine system prompt + context
        system_message = f"{self.SYSTEM_PROMPT}\n\n---\n\n{full_context}"

        return [
            {"role": "system", "content": system_message},
            {"role": "user", "content": user_question},
        ]

    def build_prompt_text(self, user_question: str, context: dict) -> str:
        """
        Build a single text prompt (for providers that don't support chat format).
        """
        messages = self.build(user_question, context)
        return messages[0]["content"] + "\n\nUser Question: " + messages[1]["content"]


# --------------------------------------------------
# Convenience: One-call pipeline (Classify → Retrieve → Build)
# --------------------------------------------------
def prepare_sql_prompt(user_question: str, classification: dict, 
                       metadata_path: str = None) -> list:
    """
    End-to-end: takes a classified question and returns LLM-ready messages.
    
    Args:
        user_question: "What are total sales this week?"
        classification: {"category": "sales", "confidence": "high", ...}
        metadata_path: Path to retailmind_metadata.yaml
    
    Returns:
        Chat messages ready to send to OpenAI/Claude/Gemini
    """
    retriever = MetadataRetriever(metadata_path)
    builder = PromptBuilder()

    category = classification.get("category", "unknown")
    if category == "unknown":
        return [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": user_question},
            {"role": "assistant", "content": json.dumps({
                "sql": None,
                "explanation": "This question is not related to retail operations (sales, inventory, or shrinkage). Please ask a retail business question.",
                "kpi_used": None,
                "tables_used": [],
                "notes": "Question classified as unknown"
            })}
        ]

    context = retriever.retrieve(category)
    return builder.build(user_question, context)


# --------------------------------------------------
# Demo / Test
# --------------------------------------------------
if __name__ == "__main__":
    # Demo: show what prompt gets built for a sample question
    retriever = MetadataRetriever()
    builder = PromptBuilder()

    demo_questions = [
        ("What are the total net sales for this week?", "sales"),
        ("Which products are currently out of stock?", "inventory"),
        ("Which branch has the highest shrinkage?", "shrinkage"),
    ]

    for question, category in demo_questions:
        print(f"\n{'='*70}")
        print(f"Question:  {question}")
        print(f"Category:  {category}")
        print(f"{'='*70}")

        context = retriever.retrieve(category)

        print(f"\nRetrieved:")
        print(f"  Tables:         {list(context['tables'].keys())}")
        print(f"  KPIs:           {list(context['kpis'].keys())}")
        print(f"  Business Rules: {list(context['business_rules'].keys())}")
        print(f"  Mandatory:      {context['mandatory_filter']}")

        messages = builder.build(question, context)
        prompt_size = len(messages[0]["content"])
        print(f"  Prompt size:    {prompt_size} chars (~{prompt_size // 4} tokens)")
        print(f"\n--- SYSTEM PROMPT PREVIEW (first 500 chars) ---")
        print(messages[0]["content"][:500])
        print("...")
