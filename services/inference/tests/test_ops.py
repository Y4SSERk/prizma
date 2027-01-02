import httpx

from inference_service.main import create_app


async def test_health_and_metrics():
    app = create_app()
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        health = await client.get("/health")
        assert health.status_code == 200
        assert health.json() == {"status": "ok"}
        metrics = await client.get("/metrics")
        assert metrics.status_code == 200
        assert (
            'http_requests_total{method="GET",route="/health",service="inference",status="200"}'
            in (metrics.text)
        )
