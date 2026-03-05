# ============================================================
#   PRODUCT REVIEW ANALYZER AI
#   Pure Python + NLP (Terminal based)
#   Install : pip install textblob nltk colorama
#   Run     : python review_analyzer.py
# ============================================================

import re
import sys
from collections import Counter

# ── Auto Install Libraries ─────────────────────────────────────
def install(pkg):
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", pkg, "-q"])

try:
    from textblob import TextBlob
except ImportError:
    print("Installing textblob...")
    install("textblob")
    from textblob import TextBlob

try:
    from colorama import init, Fore, Style
    init(autoreset=True)
except ImportError:
    print("Installing colorama...")
    install("colorama")
    from colorama import init, Fore, Style
    init(autoreset=True)

try:
    import nltk
except ImportError:
    print("Installing nltk...")
    install("nltk")
    import nltk

# ── Download NLTK Data ─────────────────────────────────────────
for pkg, path in [("punkt",     "tokenizers/punkt"),
                  ("punkt_tab", "tokenizers/punkt_tab"),
                  ("stopwords", "corpora/stopwords")]:
    try:
        nltk.data.find(path)
    except LookupError:
        nltk.download(pkg, quiet=True)

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# ── NLP Word Lists ─────────────────────────────────────────────
POSITIVE_WORDS = {
    "excellent","amazing","awesome","fantastic","outstanding","wonderful",
    "brilliant","superb","perfect","great","good","love","loved","best",
    "beautiful","nice","happy","satisfied","recommend","quality","fast",
    "quick","easy","comfortable","durable","reliable","impressive","smooth",
    "clean","fresh","stylish","elegant","powerful","strong","lightweight",
    "affordable","value","worth","helpful","efficient","effective","genuine",
    "premium","sturdy","solid","bright","clear","crisp","sharp","soft",
    "pleased","delightful","terrific","exceptional","magnificent","superfast"
}

NEGATIVE_WORDS = {
    "terrible","awful","horrible","worst","bad","poor","cheap","broken",
    "defective","damaged","useless","waste","disappointed","disappointing",
    "frustrating","slow","difficult","hard","uncomfortable","unreliable",
    "fake","fraud","scam","overpriced","expensive","heavy","bulky","noisy",
    "loud","weak","flimsy","fragile","rough","ugly","dull","blurry",
    "confusing","painful","annoying","faulty","stopped","returned","refund",
    "problem","issue","complaint","regret","avoid","never","pathetic","rubbish"
}

ASPECTS = {
    "Quality":          ["quality","build","material","made","sturdy","durable",
                         "solid","flimsy","cheap","construction","finish"],
    "Performance":      ["performance","speed","fast","slow","powerful","efficient",
                         "battery","processor","lag","works","running"],
    "Design":           ["design","look","style","color","size","shape",
                         "appearance","beautiful","ugly","compact","slim"],
    "Price / Value":    ["price","cost","value","worth","expensive","cheap",
                         "affordable","money","budget","overpriced","deal"],
    "Delivery":         ["delivery","shipping","arrived","packaging","packed",
                         "days","late","damaged","courier","dispatch"],
    "Customer Service": ["service","support","response","helpful","staff",
                         "team","customer","contact","replied","resolved"],
    "Ease of Use":      ["easy","simple","use","setup","instructions",
                         "complicated","difficult","intuitive","user","guide"],
}

# ── Helper Functions ───────────────────────────────────────────
def clean_text(text):
    text = re.sub(r"[^\w\s.,!?']", " ", text)
    return re.sub(r"\s+", " ", text).strip()

def get_label(polarity):
    if polarity >= 0.5:    return "Very Positive"
    elif polarity >= 0.1:  return "Positive"
    elif polarity >= -0.1: return "Neutral"
    elif polarity >= -0.5: return "Negative"
    else:                  return "Very Negative"

def get_color(label):
    return {
        "Very Positive": Fore.GREEN,
        "Positive":      Fore.LIGHTGREEN_EX,
        "Neutral":       Fore.YELLOW,
        "Negative":      Fore.LIGHTRED_EX,
        "Very Negative": Fore.RED,
    }.get(label, Fore.WHITE)

def get_emoji(label):
    return {
        "Very Positive": "🌟",
        "Positive":      "😊",
        "Neutral":       "😐",
        "Negative":      "😞",
        "Very Negative": "😡",
    }.get(label, "")

def get_stars(polarity):
    return max(1, min(5, round(((polarity + 1) / 2) * 4 + 1)))

def draw_bar(value, min_v=-1, max_v=1, length=30, color=Fore.GREEN):
    normalized = (value - min_v) / (max_v - min_v)
    filled = int(normalized * length)
    empty  = length - filled
    return color + "█" * filled + Fore.WHITE + Style.DIM + "░" * empty + Style.RESET_ALL

def draw_pct_bar(pct, length=20, color=Fore.CYAN):
    filled = int((pct / 100) * length)
    empty  = length - filled
    return color + "█" * filled + Fore.WHITE + Style.DIM + "░" * empty + Style.RESET_ALL

# ── NLP Core Functions ─────────────────────────────────────────

# 1. Sentiment Analysis using TextBlob NLP
def analyze_sentiment(text):
    blob = TextBlob(text)
    polarity    = round(blob.sentiment.polarity, 4)
    subjectivity = round(blob.sentiment.subjectivity, 4)
    return polarity, subjectivity

# 2. Keyword Extraction using NLTK stopword removal
def extract_keywords(text):
    try:
        stop_words = set(stopwords.words("english"))
    except:
        stop_words = {"the","a","an","is","it","in","on","at","to",
                      "for","of","and","or","but","this","that"}
    tokens   = word_tokenize(text.lower())
    keywords = [w for w in tokens if w.isalpha()
                and w not in stop_words and len(w) > 3]
    return Counter(keywords).most_common(8)

# 3. Aspect-level Sentiment using sentence tokenization
def analyze_aspects(text):
    blob    = TextBlob(text)
    results = {}
    for aspect, kws in ASPECTS.items():
        relevant = [s for s in blob.sentences
                    if any(k in str(s).lower() for k in kws)]
        if relevant:
            avg = sum(s.sentiment.polarity for s in relevant) / len(relevant)
            results[aspect] = {
                "polarity": round(avg, 3),
                "label":    get_label(avg)
            }
    return results

# 4. Opinion Word Detection
def detect_opinion_words(text):
    words = re.findall(r'\b\w+\b', text.lower())
    pos   = [w for w in words if w in POSITIVE_WORDS]
    neg   = [w for w in words if w in NEGATIVE_WORDS]
    return pos, neg

# 5. Sentence-level Sentiment Breakdown
def sentence_breakdown(text):
    blob    = TextBlob(text)
    results = []
    for sent in blob.sentences:
        pol = sent.sentiment.polarity
        results.append({
            "text":  str(sent).strip(),
            "pol":   round(pol, 3),
            "label": get_label(pol)
        })
    return results

# 6. AI Summary Generator
def generate_summary(polarity, subjectivity, pos_words,
                     neg_words, aspects, word_count):
    label = get_label(polarity)
    lines = []

    if label in ("Very Positive", "Positive"):
        lines.append("✅  This is a POSITIVE review.")
    elif label == "Neutral":
        lines.append("⚖️   This is a MIXED / NEUTRAL review.")
    else:
        lines.append("❌  This is a NEGATIVE review.")

    if subjectivity > 0.6:
        lines.append("💬  Highly opinionated — personal feelings expressed.")
    elif subjectivity < 0.3:
        lines.append("📋  Mostly factual — objective statements.")
    else:
        lines.append("📝  Mix of facts and personal opinions.")

    unique_pos = list(dict.fromkeys(pos_words))[:5]
    unique_neg = list(dict.fromkeys(neg_words))[:5]

    if unique_pos:
        lines.append(f"👍  Praised     : {', '.join(unique_pos)}")
    if unique_neg:
        lines.append(f"👎  Criticized  : {', '.join(unique_neg)}")

    if aspects:
        top = max(aspects.items(), key=lambda x: abs(x[1]["polarity"]))
        lines.append(f"🔍  Most discussed : {top[0]} ({top[1]['label']})")

    if word_count < 15:
        lines.append("⚠️   Short review — try more text for better accuracy.")
    elif word_count > 80:
        lines.append("📖  Detailed review — high accuracy result.")

    return lines

# ── Print Full Report ──────────────────────────────────────────
def print_report(review_text, product_name="Product"):
    text  = clean_text(review_text)
    W     = 58

    # Run all NLP
    polarity, subjectivity = analyze_sentiment(text)
    label      = get_label(polarity)
    color      = get_color(label)
    emoji      = get_emoji(label)
    stars      = get_stars(polarity)
    word_count = len(text.split())
    sentences  = sentence_breakdown(text)
    keywords   = extract_keywords(text)
    aspects    = analyze_aspects(text)
    pos_w, neg_w = detect_opinion_words(text)
    summary    = generate_summary(polarity, subjectivity,
                                  pos_w, neg_w, aspects, word_count)

    pol_pct  = int(((polarity + 1) / 2) * 100)
    subj_pct = int(subjectivity * 100)

    # ── Header ──
    print("\n" + Fore.CYAN + "═" * W)
    print(Fore.CYAN + Style.BRIGHT +
          "  🛍️   PRODUCT REVIEW ANALYZER AI" + Style.RESET_ALL)
    print(Fore.CYAN + "═" * W + Style.RESET_ALL)

    print(f"\n  {Style.BRIGHT}Product  :{Style.RESET_ALL}  {product_name}")
    print(f"  {Style.BRIGHT}Words    :{Style.RESET_ALL}  {word_count}   |   "
          f"Sentences: {len(sentences)}")

    # ── 1. Overall Sentiment ──
    print(f"\n{Fore.CYAN}  ── 1. OVERALL SENTIMENT {'─'*28}{Style.RESET_ALL}")
    print(f"\n     {color + Style.BRIGHT}{emoji}  {label}{Style.RESET_ALL}")

    star_str = "★" * stars + "☆" * (5 - stars)
    print(f"     {Fore.YELLOW}{star_str}  ({stars}/5 Stars){Style.RESET_ALL}")

    print(f"\n  Sentiment Score  :  {color}{polarity:+.4f}{Style.RESET_ALL}")
    print(f"  {draw_bar(polarity, color=color)}  {pol_pct}%")

    print(f"\n  Subjectivity     :  {Fore.MAGENTA}{subjectivity:.4f}{Style.RESET_ALL}")
    print(f"  {draw_bar(subjectivity, 0, 1, color=Fore.MAGENTA)}  {subj_pct}%")

    # ── 2. AI Summary ──
    print(f"\n{Fore.CYAN}  ── 2. AI SUMMARY {'─'*33}{Style.RESET_ALL}")
    for line in summary:
        print(f"  {line}")

    # ── 3. Opinion Words ──
    if pos_w or neg_w:
        print(f"\n{Fore.CYAN}  ── 3. OPINION WORDS {'─'*30}{Style.RESET_ALL}")
        if pos_w:
            print(f"  {Fore.GREEN}👍 Positive :{Style.RESET_ALL}  "
                  f"{', '.join(list(dict.fromkeys(pos_w))[:7])}")
        if neg_w:
            print(f"  {Fore.RED}👎 Negative :{Style.RESET_ALL}  "
                  f"{', '.join(list(dict.fromkeys(neg_w))[:7])}")

    # ── 4. Aspect Analysis ──
    if aspects:
        print(f"\n{Fore.CYAN}  ── 4. ASPECT ANALYSIS {'─'*28}{Style.RESET_ALL}")
        print(f"  {'Aspect':<22} {'Sentiment':<16} {'Score':<8} {'Bar'}")
        print(f"  {'─'*22} {'─'*15} {'─'*7} {'─'*18}")
        for asp, data in aspects.items():
            ac  = get_color(data["label"])
            bar = draw_bar(data["polarity"], color=ac, length=14)
            print(f"  {asp:<22} {ac}{data['label']:<16}{Style.RESET_ALL} "
                  f"{data['polarity']:+.3f}  {bar}")

    # ── 5. Top Keywords ──
    if keywords:
        print(f"\n{Fore.CYAN}  ── 5. TOP KEYWORDS {'─'*31}{Style.RESET_ALL}")
        max_freq = keywords[0][1]
        for word, freq in keywords:
            pct = int((freq / max_freq) * 100)
            bar = draw_pct_bar(pct, length=16)
            print(f"  {word:<20} {bar}  ({freq}x)")

    # ── 6. Sentence Breakdown ──
    if len(sentences) > 1:
        print(f"\n{Fore.CYAN}  ── 6. SENTENCE BREAKDOWN {'─'*25}{Style.RESET_ALL}")
        for i, s in enumerate(sentences[:6], 1):
            sc    = get_color(s["label"])
            short = (s["text"][:50] + "...") if len(s["text"]) > 53 else s["text"]
            print(f"  {i}. {sc}{s['label']:<16}{Style.RESET_ALL} "
                  f"({s['pol']:+.3f})  \"{short}\"")

    print("\n" + Fore.CYAN + "═" * W + Style.RESET_ALL)

# ── Demo Reviews ───────────────────────────────────────────────
DEMO = [
    {
        "product": "Wireless Headphones",
        "review":  "These headphones are absolutely amazing! Sound quality is crystal "
                   "clear and bass is powerful. Battery lasts 20+ hours which is "
                   "outstanding. Very comfortable for long use. Great value for money. "
                   "Highly recommend!"
    },
    {
        "product": "Laptop",
        "review":  "Very disappointed with this laptop. It runs extremely slow even "
                   "for basic tasks. Battery dies in 2 hours. Build quality feels "
                   "cheap and flimsy. Customer service was unhelpful. Complete waste "
                   "of money. I regret buying this."
    },
    {
        "product": "Running Shoes",
        "review":  "The shoes look nice and stylish. Delivery was fast and well packed. "
                   "However the size runs small so order one size up. Comfort is "
                   "average — okay for casual use but not ideal for long runs. "
                   "Price is reasonable."
    },
    {
        "product": "Coffee Maker",
        "review":  "Perfect coffee maker! Makes hot coffee in under 3 minutes. "
                   "Easy to clean and simple to use. Looks elegant on the counter. "
                   "Using it daily for 6 months with zero problems. Best purchase!"
    },
]

# ── Main Program ───────────────────────────────────────────────
def main():
    print("\n" + "=" * 58)
    print(Fore.CYAN + Style.BRIGHT +
          "   🛍️   PRODUCT REVIEW ANALYZER AI" + Style.RESET_ALL)
    print("   Powered by NLP  |  TextBlob + NLTK")
    print("   Sentiment · Stars · Aspects · Keywords")
    print("=" * 58)
    print("  Commands:")
    print("    demo   → Run 4 sample reviews")
    print("    quit   → Exit")
    print("=" * 58)

    while True:
        try:
            print()
            product = input("  Enter Product Name  : ").strip()

            if product.lower() == "quit":
                print("\n  👋 Goodbye!\n")
                break

            if product.lower() == "demo":
                print(f"\n  🎬 Running demo on {len(DEMO)} reviews...\n")
                for d in DEMO:
                    print(f"\n  Input: \"{d['review'][:60]}...\"")
                    print_report(d["review"], d["product"])
                    input("\n  Press Enter for next...")
                continue

            if not product:
                product = "Product"

            print()
            review = input("  Paste Your Review   : ").strip()

            if not review:
                print("  ⚠️  Please enter a review.")
                continue

            if review.lower() == "quit":
                print("\n  👋 Goodbye!\n")
                break

            if len(review.split()) < 3:
                print("  ⚠️  Please enter at least a few words.")
                continue

            print_report(review, product)

        except KeyboardInterrupt:
            print("\n\n  👋 Goodbye!\n")
            break

if __name__ == "__main__":
    main()
