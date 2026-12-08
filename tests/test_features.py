from src.features import lexical_features, domain_features, parsed

def test_lexical_features():
    f=lexical_features("https://example.com/login?user=1")
    assert f["https"] == 1
    assert f["path_length"] > 0
    assert f["suspicious_token_count"] >= 1

def test_domain_features_no_dns():
    f=domain_features("https://example.com",dns=False)
    assert f["domain_length"] == len("example")
    assert f["dns_resolves"] is None or str(f["dns_resolves"]) == "nan"

def test_parse_host():
    assert parsed("https://sub.example.com/path")[1] == "sub.example.com"
