"""Locust load test for the contract intelligence API (Week 4, Day 6-7).

Usage:
    # start the API first (uvicorn or docker compose up), then:
    locust -f scripts/load_test.py --host http://localhost:8000

    # or headless, e.g. 20 users, spawning 5/sec, for 60 seconds:
    locust -f scripts/load_test.py --host http://localhost:8000 \
        --headless -u 20 -r 5 -t 60s --csv=logs/load_test
"""

from locust import HttpUser, between, task

SAMPLE_CLAUSE = (
    "This Agreement shall automatically renew for successive one-year terms "
    "unless either party provides 60 days' written notice of non-renewal."
)

SAMPLE_QUERY = "automatic renewal of the contract"


class ContractApiUser(HttpUser):
    wait_time = between(0.5, 2.0)

    @task(4)
    def predict(self):
        self.client.post("/predict", json={"text": SAMPLE_CLAUSE}, name="/predict")

    @task(4)
    def search(self):
        self.client.post("/search", json={"query": SAMPLE_QUERY}, name="/search")

    @task(1)
    def health(self):
        self.client.get("/health", name="/health")
