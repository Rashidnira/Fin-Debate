"""
PolitiFact data scraping script.

Searches PolitiFact fact-checks by keyword and saves, for each result: speaker, date,
claim, rating, full article text, and article link. One CSV file is written per search term.

Usage:
    python politifact_scraping.py                          # all search terms below
    python politifact_scraping.py --query tax --pages 5    # one term, first 5 pages

Requirements: pip install requests beautifulsoup4 pandas
"""

import argparse
import os
import time

import pandas as pd
import requests
from bs4 import BeautifulSoup

# Search term: number of result pages scraped
SEARCH_TERMS = {
    "amazon": 23,
    "apple": 126,
    "netflix": 10,
    "microsoft": 27,
    "alphabet": 10,
    "walmart": 25,
    "home depot": 3,
    "coca-cola": 18,
    "chevron": 18,
    "ibm": 18,
    "goldman": 18,
    "mcdonald's": 40,
    "disney": 20,
    "verizon": 7,
    "boeing": 18,
    "nike": 7,
    "meta": 506,
    "google": 164,
    "facebook": 1619,
    "berkshire": 6,
    "colgate": 3,
    "costco": 4,
    "cvs": 6,
    "dow": 10,
    "ebay": 7,
    "exelon": 3,
    "exxon": 12,
    "fedex": 6,
    "ford": 56,
    "gm": 25,
    "halliburton": 2,
    "hp": 17,
    "intel": 14,
    "lockheed": 6,
    "pfizer": 59,
    "starbucks": 14,
    "t mobile": 12,
    "walgreens": 5,
    "fed": 108,
    "inflation": 281,
    "market": 495,
    "tesla": 22,
    "dollar": 718,
    "tax": 1053,
    "stock": 141,
}


# Function to extract fact-check details from a single page
def scrape_website(page_number, query_term):
    page_num = str(page_number)
    URL = f"https://www.politifact.com/search/factcheck/?page={page_num}&q={query_term}"

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
    }

    response = requests.get(URL, headers=headers)
    soup = BeautifulSoup(response.text, "html.parser")

    source_posts = []
    dates = []
    claims = []
    meter_statuses = []
    full_texts = []
    article_links = []

    source_date = soup.find_all("div", class_="c-textgroup__author")
    claim_blocks = soup.find_all("div", class_="c-textgroup__title")
    rating_blocks = soup.find_all("div", class_="m-result__media")

    # Extract source and date
    for source in source_date:
        try:
            source_post = source.find('a').get_text(strip=True)
            full_text = source.get_text(strip=True)
            date_part = full_text.split('stated on')[-1].split('in')[0].strip()
        except AttributeError:
            source_post, date_part = None, None

        source_posts.append(source_post)
        dates.append(date_part)

    # Extract claim and article links
    for block in claim_blocks:
        try:
            statement = block.find('a').get_text(strip=True)
            link = "https://www.politifact.com" + block.find('a')['href']
        except AttributeError:
            statement, link = None, None

        claims.append(statement)
        article_links.append(link)

    # Extract truth meter rating
    for rating in rating_blocks:
        try:
            img_tag = rating.find('img', class_='c-image__thumb')
            meter_status = img_tag['src'].split('/')[-2].replace('-', ' ') if img_tag else None
        except AttributeError:
            meter_status = None

        meter_statuses.append(meter_status)

    # Extract full text from each article
    for link in article_links:
        full_texts.append(scrape_article_text(link) if link else None)
        time.sleep(1)  # Pause between requests

    # Ensure all lists are of the same length
    max_length = max(len(source_posts), len(dates), len(claims), len(meter_statuses), len(full_texts), len(article_links))
    source_posts.extend([None] * (max_length - len(source_posts)))
    dates.extend([None] * (max_length - len(dates)))
    claims.extend([None] * (max_length - len(claims)))
    meter_statuses.extend([None] * (max_length - len(meter_statuses)))
    full_texts.extend([None] * (max_length - len(full_texts)))
    article_links.extend([None] * (max_length - len(article_links)))

    df = pd.DataFrame({
        'Source Post': source_posts,
        'Date': dates,
        'Claim': claims,
        'Meter Status': meter_statuses,
        'Full Text': full_texts,
        'Article Link': article_links  # Add links to the DataFrame
    })

    return df

# Function to scrape full text from individual article pages
def scrape_article_text(url):
    try:
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
        }
        response = requests.get(url, headers=headers)
        soup = BeautifulSoup(response.text, "html.parser")

        # Find the main content block (Updated class: t-row__center)
        content_block = soup.find("div", class_="t-row__center")

        if content_block:
            paragraphs = content_block.find_all("p")
            full_text = " ".join(p.get_text(strip=True) for p in paragraphs)
            return full_text
        else:
            print(f"Warning: No content found for {url}")
            return None

    except Exception as e:
        print(f"Error scraping {url}: {e}")
        return None

# Function to scrape multiple pages
def scrape_multiple_pages(start_page, end_page, query_term):
    all_data = []

    for page_number in range(start_page, end_page + 1):
        print(f"Scraping page {page_number}...")
        df = scrape_website(page_number, query_term)
        all_data.append(df)

    final_df = pd.concat(all_data, ignore_index=True)

    return final_df


def main():
    parser = argparse.ArgumentParser(description="Scrape PolitiFact fact-checks by keyword")
    parser.add_argument("--query", help="scrape only this search term")
    parser.add_argument("--pages", type=int, help="number of result pages (default: value in SEARCH_TERMS, or 1)")
    parser.add_argument("--output-dir", default="politifact_raw")
    args = parser.parse_args()

    terms = {args.query: SEARCH_TERMS.get(args.query, 1)} if args.query else SEARCH_TERMS
    os.makedirs(args.output_dir, exist_ok=True)
    for term, pages in terms.items():
        final_df = scrape_multiple_pages(1, args.pages or pages, term)
        csv_file = os.path.join(args.output_dir, term.replace(" ", "_").replace("'", "") + ".csv")
        final_df.to_csv(csv_file, index=False)
        print(f"Saved {len(final_df)} rows to {csv_file}")


if __name__ == "__main__":
    main()
