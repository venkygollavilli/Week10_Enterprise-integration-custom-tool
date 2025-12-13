# import httpx, requests, socket, platform, ssl, traceback

# log = []

# log.append("=== SYSTEM INFO ===")
# log.append(f"Python Version: {platform.python_version()}")
# log.append(f"OS: {platform.platform()}")
# log.append("Netskope Installed: YES (user reported)")

# log.append("\n=== SSL LIBRARY INFO ===")
# log.append(f"OpenSSL Version: {ssl.OPENSSL_VERSION}")

# log.append("\n=== HTTPX TEST ===")
# try:
#     httpx.get("https://google.com")
#     log.append("HTTPX TEST: SUCCESS")
# except Exception as e:
#     log.append("HTTPX TEST: FAILED")
#     log.append(str(e))
#     log.append(traceback.format_exc())

# log.append("\n=== REQUESTS TEST ===")
# try:
#     requests.get("https://google.com")
#     log.append("REQUESTS TEST: SUCCESS")
# except Exception as e:
#     log.append("REQUESTS TEST: FAILED")
#     log.append(str(e))
#     log.append(traceback.format_exc())

# log.append("\n=== DNS TEST ===")
# try:
#     log.append("DNS result: " + socket.gethostbyname("google.com"))
# except Exception as e:
#     log.append("DNS TEST: FAILED")
#     log.append(str(e))
#     log.append(traceback.format_exc())

# log.append("\n=== SUMMARY ===")
# log.append("Python HTTPS requests are failing with SSL CERTIFICATE_VERIFY_FAILED. Likely due to Netskope intercepting traffic without trusted root certificate in Python's trust store.")

# with open("debug_log.txt", "w") as f:
#     f.write("\n".join(log))

# print("Debug log saved to debug_log.txt")



from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline

print("✅ Loading local FLAN-T5 model...")

# This model might already be cached from your previous runs
MODEL_ID = "google/flan-t5-small"   # smaller & faster for testing

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=False)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_ID, local_files_only=False)

pipe = pipeline(
    "text2text-generation",
    model=model,
    tokenizer=tokenizer,
    max_new_tokens=64
)

print("✅ Model loaded successfully!")

question = "What is 25 raised to the power 0.5?"
result = pipe(question)

print("\n✅ FINAL ANSWER:")
print(result[0]["generated_text"])
