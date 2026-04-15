from cache_middleware import get_response_with_cache

def test():
    prompt = "Explique le Big Data"

    print("\n--- TEST 1 ---")
    result = get_response_with_cache(prompt)
    print("Source:", result["source"])
    print("Temps:", result["latency"])
    print("Réponse:", result["response"][:100])

    print("\n--- TEST 2 (même prompt) ---")
    result = get_response_with_cache(prompt)
    print("Source:", result["source"])
    print("Temps:", result["latency"])

    print("\n--- TEST 3 (prompt similaire) ---")
    prompt2 = "C’est quoi le Big Data ?"
    result = get_response_with_cache(prompt2)
    print("Source:", result["source"])
    print("Temps:", result["latency"])

if __name__ == "__main__":
    test()
