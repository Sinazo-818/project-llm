from openai import OpenAI
from dotenv import load_dotenv
import os
import pandas as pd
import numpy as np


def get_embeddings(texts):
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=texts
    )
    return np.array([e.embedding for e in response.data])


# Load environment variables
load_dotenv()

# Initialize OpenAI client
client = OpenAI()

# Load financial data
df = pd.read_excel("financials_3yr.xlsx")


def get_company_stats(company):
    company_data = df[df["Company"] == company]
    return {
        "Revenue": company_data["Total Revenue (USD, millions)"].mean(),
        "Net Income": company_data["Net Income (USD, millions)"].mean(),
        "Cash Flow": company_data["Cash Flow from Ops (USD, millions)"].mean(),
        "Debt Ratio": company_data["Debt Ratio"].mean()
    }


# Pre-compute metrics
df["Debt Ratio"] = df["Total Liabilities (USD, millions)"] / \
    df["Total Assets (USD, millions)"]


def build_context():
    """
    Convert financial data into a text context for the LLM.
    """
    summary = df.groupby("Company").agg({
        "Total Revenue (USD, millions)": "mean",
        "Net Income (USD, millions)": "mean",
        "Cash Flow from Ops (USD, millions)": "mean",
        "Debt Ratio": "mean"
    }).round(2)

    return summary.to_string()


def is_future_question(question):
    future_keywords = [
        "will", "next year", "future", "forecast",
        "predict", "outperform", "expect", "projection"
    ]
    question_lower = question.lower()
    return any(word in question_lower for word in future_keywords)


def build_text_chunks():
    chunks = []

    for _, row in df.iterrows():
        text = (
            f"{row['Company']} financials for {row['Year']}: "
            f"Revenue {row['Total Revenue (USD, millions)']} million USD, "
            f"Net income {row['Net Income (USD, millions)']} million USD, "
            f"Operating cash flow {row['Cash Flow from Ops (USD, millions)']} million USD, "
            f"Total assets {row['Total Assets (USD, millions)']} million USD, "
            f"Total liabilities {row['Total Liabilities (USD, millions)']} million USD."
        )
        chunks.append(text)

    return chunks


def get_embeddings(texts):
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=texts
    )
    return np.array([e.embedding for e in response.data])


def retrieve_relevant_chunks(question, chunks, embeddings, top_k=3):
    question_embedding = client.embeddings.create(
        model="text-embedding-3-small",
        input=question
    ).data[0].embedding

    question_embedding = np.array(question_embedding)

    similarities = embeddings @ question_embedding
    top_indices = similarities.argsort()[-top_k:][::-1]

    return [chunks[i] for i in top_indices]


# Precompute embeddings once
text_chunks = build_text_chunks()
chunk_embeddings = get_embeddings(text_chunks)


def ask_llm(question):

    if is_future_question(question):
        return (
            "I do not have enough information to answer future-oriented questions. "
            "This analysis is based solely on historical financial data."
        )

    relevant_chunks = retrieve_relevant_chunks(
        question, text_chunks, chunk_embeddings
    )

    context = "\n".join(relevant_chunks)

    prompt = f"""
You are a financial analysis assistant.
Answer the question using ONLY the context below.
If the answer cannot be determined, say "I do not have enough information."

Context:
{context}

Question:
{question}

Answer clearly and concisely.
"""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2
    )

    return response.choices[0].message.content


# Interactive loop
print("LLM Financial Chatbot (type 'exit' to quit)")
while True:
    user_input = input("\nAsk a question: ")

    if user_input.lower() == "exit":
        break

    answer = ask_llm(user_input)
    print("\nAnswer:\n", answer)
