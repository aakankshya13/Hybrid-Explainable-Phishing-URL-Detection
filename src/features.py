"""Feature extraction. DNS resolution is optional and never visits the website."""
import re, socket
from urllib.parse import urlparse
import numpy as np
import pandas as pd
import tldextract
from sklearn.feature_extraction.text import TfidfVectorizer

SUSPICIOUS_TOKENS = {"login", "verify", "update", "secure", "account", "bank", "password",
                     "confirm", "wallet", "signin", "support", "billing"}

def parsed(url):
    value = str(url).strip()
    if not value.lower().startswith(("http://", "https://")):
        value = "http://" + value
    try:
        p = urlparse(value)
        host = (p.hostname or "").lower()
        ext = tldextract.extract(host)
        return p, host, ext
    except Exception:
        return urlparse(""), "", tldextract.extract("")

def lexical_features(url):
    p, host, ext = parsed(url)
    s = str(url)
    tokens = re.findall(r"[a-zA-Z]+", s.lower())
    return {
        "url_length": len(s), "host_length": len(host),
        "path_length": len(p.path), "query_length": len(p.query),
        "dot_count": s.count("."), "hyphen_count": s.count("-"),
        "at_count": s.count("@"), "question_count": s.count("?"),
        "equals_count": s.count("="), "ampersand_count": s.count("&"),
        "digit_count": sum(c.isdigit() for c in s),
        "special_char_count": sum(not c.isalnum() for c in s),
        "https": int(p.scheme.lower() == "https"),
        "ip_in_host": int(bool(re.fullmatch(r"\d{1,3}(?:\.\d{1,3}){3}", host))),
        "subdomain_count": max(0, len(ext.subdomain.split(".")) if ext.subdomain else 0),
        "suspicious_token_count": sum(t in SUSPICIOUS_TOKENS for t in tokens),
        "has_punycode": int("xn--" in host),
        "has_port": int(p.port is not None) if p.netloc else 0,
    }

def domain_features(url, dns=True):
    p, host, ext = parsed(url)
    result = {
        "domain_length": len(ext.domain or ""),
        "suffix_length": len(ext.suffix or ""),
        "subdomain_count": max(0, len(ext.subdomain.split(".")) if ext.subdomain else 0),
        "https": int(p.scheme.lower() == "https"),
        "host_is_ip": int(bool(re.fullmatch(r"\d{1,3}(?:\.\d{1,3}){3}", host))),
        "dns_resolves": np.nan,
    }
    if dns and host and not result["host_is_ip"]:
        try:
            socket.setdefaulttimeout(2.0)
            socket.getaddrinfo(host, None)
            result["dns_resolves"] = 1
        except Exception:
            result["dns_resolves"] = 0
    return result

def build_features(urls, dns=True):
    lex = pd.DataFrame([lexical_features(u) for u in urls]).fillna(0)
    dom = pd.DataFrame([domain_features(u, dns=dns) for u in urls])
    # Keep missing DNS as missing; median imputation is fitted only on training data.
    return lex, dom

def make_vectorizer():
    return TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=2,
                           max_features=12000, sublinear_tf=True)
