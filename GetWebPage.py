# Get content from web pages

from dotenv import load_dotenv
from langchain_community.document_loaders import WebBaseLoader

load_dotenv()

# Always set a user agent to avoid errors
headers = {
    "User-Agent": "Mozilla/5.0 (ChatGPT Web Scraper Example)"
}

# Give a valid URL list
urls = [
    "https://lilianweng.github.io/posts/2023-06-23-agent/"
]

loader = WebBaseLoader(
    web_paths=urls,
    header_template=headers
)


'''
loader = WebBaseLoader(
    web_paths=("https://www.jetbrains.com/help/pycharm/github.html",),
    bs_kwargs=dict(
        parse_only=bs4.SoupStrainer(
            class_=("post_content","post_title", "post_header")
        )
    )
)
'''

docs = loader.load()

if __name__ == "__main__":
    print(docs)
