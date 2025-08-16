# main.py

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta

from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from langchain.chains import LLMChain
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Check if the API key is loaded
if os.getenv("OPENAI_API_KEY") is None:
    print("Error: OPENAI_API_KEY is not set.")
    exit()

# Initialize the LLM (Large Language Model)
# We use a temperature of 0.2 to make the responses more deterministic and less random
llm = ChatOpenAI(temperature=0.2, model_name="gpt-3.5-turbo")

# main.py (add this below the previous code)

def load_data(filepath):
    """Loads and preprocesses the restaurant review data from a CSV file."""
    df = pd.read_csv(filepath)
    # This is a crucial step. We need a 'date' column for Agent 2.
    # If your dataset has a timestamp column, you need to convert it.
    # Let's assume the dataset has a 'date' column in 'YYYY-MM-DD' format.
    # If not, you might need to generate random dates for this example.
    # For this example, let's create a dummy 'date' column if it doesn't exist.
    if 'date' not in df.columns:
        # Create a date range from today backwards
        end_date = datetime.now()
        start_date = end_date - timedelta(days=len(df) - 1)
        df['date'] = pd.to_datetime([start_date + timedelta(days=i) for i in range(len(df))])

    # Convert 'date' column to datetime objects
    df['date'] = pd.to_datetime(df['date'])
    return df

    # main.py (add this function)

def generate_feedback_response(customer_review):
    """
    Agent 1: Generates a polite, context-aware response to a customer review.
    """
    # 1. Define the instruction template for the LLM
    prompt_template = ChatPromptTemplate.from_template(
        """
        You are a helpful and polite restaurant manager for "SteamNoodles".
        Your task is to analyze the sentiment of the following customer review and write a short, personalized reply.

        - If the sentiment is positive, thank the customer and highlight something they mentioned.
        - If the sentiment is negative, apologize for the bad experience, show empathy, and gently promise to improve.
        - If the sentiment is neutral, thank them for their feedback and be polite.

        The response should be no more than 3 sentences.

        Customer Review: "{review}"
        Your Response:
        """
    )

    # 2. Create an LLMChain
    # This chain links the LLM with our prompt template.
    response_chain = LLMChain(llm=llm, prompt=prompt_template)

    # 3. Run the chain with the customer review
    response = response_chain.invoke({"review": customer_review})

    # The output is a dictionary, we just need the 'text' part
    return response['text']

    # main.py (add this function)

def generate_sentiment_visualization(data_df, date_prompt):
    """
    Agent 2: Generates a sentiment plot for a given date range.
    """
    # Part 1: Use an LLM to interpret the natural language date prompt
    # We create a simple chain to convert text like "last 7 days" into start and end dates.
    date_parser_prompt = ChatPromptTemplate.from_template(
        """
        Today's date is {today_date}.
        Given the user's request for a date range: "{user_prompt}", determine the exact start date and end date.
        Return the dates ONLY in the format: YYYY-MM-DD,YYYY-MM-DD
        
        Example:
        User prompt: "last 7 days"
        Output: 2023-10-20,2023-10-26

        User prompt: "the month of September"
        Output: 2023-09-01,2023-09-30
        """
    )
    date_parser_chain = LLMChain(llm=llm, prompt=date_parser_prompt)
    
    today = datetime.now().strftime('%Y-%m-%d')
    date_response = date_parser_chain.invoke({"today_date": today, "user_prompt": date_prompt})
    
    try:
        start_date_str, end_date_str = date_response['text'].strip().split(',')
        start_date = datetime.strptime(start_date_str, '%Y-%m-%d')
        end_date = datetime.strptime(end_date_str, '%Y-%m-%d')
    except Exception as e:
        print(f"Error parsing dates from LLM response: {e}")
        return None

    print(f"Interpreted date range: {start_date.date()} to {end_date.date()}")
    
    # Part 2: Filter the DataFrame to the selected date range
    mask = (data_df['date'] >= start_date) & (data_df['date'] <= end_date)
    filtered_df = data_df[mask].copy()

    if filtered_df.empty:
        print("No reviews found in the specified date range.")
        return None
    
    # Part 3: Analyze sentiment for each review in the filtered range
    # NOTE: To save costs and time, we are using a simplified sentiment logic here.
    # In a real-world app, you might call another LLM for each review.
    # For this project, we'll use a simple keyword-based approach for demonstration.
    def simple_sentiment(review):
        review_lower = review.lower()
        if any(word in review_lower for word in ['good', 'great', 'excellent', 'amazing', 'love']):
            return 'positive'
        elif any(word in review_lower for word in ['bad', 'terrible', 'awful', 'disappointed', 'poor']):
            return 'negative'
        else:
            return 'neutral'
            
    # Use the 'Review' column from your dataset, or 'Liked' if that's the text column.
    # Adjust 'Review' to match your CSV's column name for the review text.
    review_column_name = 'Review' if 'Review' in filtered_df.columns else 'Liked'
    filtered_df['sentiment'] = filtered_df[review_column_name].apply(simple_sentiment)

    # Part 4: Group data and plot it
    sentiment_counts = filtered_df.groupby([filtered_df['date'].dt.date, 'sentiment']).size().unstack(fill_value=0)
    
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, ax = plt.subplots(figsize=(12, 7))
    sentiment_counts.plot(kind='bar', stacked=True, ax=ax, colormap='viridis')
    
    ax.set_title(f'Sentiment Analysis for SteamNoodles: {date_prompt}', fontsize=16)
    ax.set_xlabel('Date', fontsize=12)
    ax.set_ylabel('Number of Reviews', fontsize=12)
    ax.tick_params(axis='x', rotation=45)
    ax.legend(title='Sentiment')
    
    plt.tight_layout()
    
    # Save the plot to the 'outputs' folder
    output_path = os.path.join('outputs', 'sentiment_plot.png')
    plt.savefig(output_path)
    print(f"Plot saved successfully to: {output_path}")
    
    return output_path

    # main.py (add this at the end)

if __name__ == "__main__":
    print("--- SteamNoodles AI Feedback System ---")

    # --- Test Agent 1: Customer Feedback Response Agent ---
    print("\n--- Testing Agent 1: Response Generation ---")
    sample_positive_review = "The pad thai was amazing, probably the best I've ever had! The service was quick and friendly."
    sample_negative_review = "Waited 45 minutes for our food, and it was cold when it arrived. Very disappointing experience."

    print(f"\nPositive Review: '{sample_positive_review}'")
    positive_response = generate_feedback_response(sample_positive_review)
    print(f"AI Response: {positive_response}")

    print(f"\nNegative Review: '{sample_negative_review}'")
    negative_response = generate_feedback_response(sample_negative_review)
    print(f"AI Response: {negative_response}")

    # --- Test Agent 2: Sentiment Visualization Agent ---
    print("\n\n--- Testing Agent 2: Sentiment Visualization ---")
    
    # Load the data
    # Make sure the path is correct for your setup
    data_filepath = os.path.join('data', 'restaurant_reviews.csv')
    restaurant_data = load_data(data_filepath)
    
    # Define a date prompt to test
    user_date_prompt = "the last 30 days"
    print(f"Generating plot for prompt: '{user_date_prompt}'")
    
    # Run the agent
    generate_sentiment_visualization(restaurant_data, user_date_prompt)