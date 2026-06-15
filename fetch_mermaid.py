import base64
import urllib.request

mermaid_code = """graph TD
    classDef main fill:#2b5c8f,stroke:#fff,stroke-width:2px,color:#fff,font-weight:bold;
    classDef branch fill:#e2ecf5,stroke:#2b5c8f,stroke-width:2px,color:#333;

    A[1. Raw Learner Recall Metrics]:::main --> B[2. Preprocessing and State Encoding]:::main
    B --> C[3. Hybrid Cognitive & Deep Q-Learning Encoder]:::main
    C --> D[4. Forgetting Trajectories & Q-Value Embeddings]:::main
    D --> E[5. Adaptive Interval Selector]:::main
    E --> F[6. Explainable AI Layer]:::main
    F --> G[7. Review Interval Classification]:::main
    
    G --> H[Short Spacing Interval]:::branch
    G --> I[Long Spacing Interval]:::branch
"""

# Mermaid.ink expects base64 encoded string, but sometimes needs urlsafe. We'll use standard b64.
encoded_string = base64.urlsafe_b64encode(mermaid_code.encode('utf-8')).decode('utf-8')
url = f"https://mermaid.ink/img/{encoded_string}"

try:
    print(f"Fetching from {url}")
    urllib.request.urlretrieve(url, "architecture.png")
    print("Successfully downloaded architecture.png")
except Exception as e:
    print(f"Error: {e}")
